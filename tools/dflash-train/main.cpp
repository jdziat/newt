// DFlash head training tool
//
// Trains the DFlash draft head (fusion FC + N decoder transformer layers
// with non-causal attention and KV injection) from pre-extracted features
// produced by eagle3-extract.
//
// Usage:
//   dflash-train --features data.features --tokens data.tokens
//                --model target.gguf --output dflash-head.gguf
//                --epochs 3 --lr 1e-4 --batch-size 32
//                --n-decoder-layers 5 --block-size 8

#include "common.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-opt.h"
#include "gguf.h"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <cfloat>
#include <cinttypes>
#include <thread>
#include <filesystem>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#ifdef DFLASH_USE_NCCL
#include <nccl.h>
#include <cuda_runtime.h>
#include "adamw_kernel.h"
#endif

// Binary feature file format constants (must match eagle3-extract)
static constexpr uint32_t EA3F_MAGIC   = 0x45413346; // "EA3F"
static constexpr uint32_t EA3F_VERSION = 2;

static constexpr int DFLASH_MAX_LAYERS = 16;

// ---------------------------------------------------------------------------
// CLI Parameters
// ---------------------------------------------------------------------------

struct train_params {
    std::string features_path;
    std::string tokens_path;
    std::string model_path;      // target model GGUF (for tok_embd, output, vocab)
    std::string output_path = "dflash-head.gguf";

    int32_t n_epochs    = 3;
    int32_t batch_size  = 32;
    float   lr          = 1e-4f;
    float   grad_clip   = 1.0f;
    float   weight_decay = 0.01f;
    float   val_split   = 0.1f;
    int32_t seed        = 42;
    int32_t n_threads   = 0;  // 0 = auto
    int32_t block_size  = 16; // number of draft tokens per block (paper default: 16)
    int32_t n_decoder_layers = 5;  // number of decoder transformer layers
    int32_t n_gpu       = 1;  // number of GPUs for data-parallel training (0=auto)
    std::string resume_path;   // resume from a previously trained GGUF checkpoint

    // LR schedule
    float   warmup_ratio  = 0.1f;
    float   lr_min_ratio  = 0.01f;

    // Early stopping
    int32_t patience      = 5;

    // DFlash head architecture overrides (0 = use target model's params)
    int32_t override_n_head    = 0;
    int32_t override_n_head_kv = 0;
    int32_t override_n_ff      = 0;
    int32_t override_head_dim  = 0;
    float   override_rope_theta = 0.0f;

    // Context window
    int32_t ctx_len       = 16;   // number of preceding tokens' features to materialize as context KV (1=single token, 16+=recommended; defaults to block_size for position-conditional learning)

    // Data limiting / checkpointing
    int64_t max_examples  = 0;    // 0 = use all data, >0 = cap training examples
    int32_t save_every    = 500;  // save checkpoint every N steps (0 = epoch-only)
    int32_t keep_last     = 5;    // keep latest N mid-epoch checkpoints, prune older (0 = keep all)

    // Noise injection (block diffusion)
    float   noise_prob    = 0.0f;  // FINAL probability of replacing block tokens with noise; if curriculum, this is the end value
    // Curriculum-anneal noise_prob from `noise_prob_start` to `noise_prob` linearly
    // over training.  Useful when inference uses 100% masks but training would
    // collapse if started at 100% — anneal lets the head learn easy task first.
    // -1 = disabled (use constant noise_prob).
    float   noise_prob_start = -1.0f;
    bool    causal_block  = false; // causal masking within block (each position only sees prior + target)
    bool    zero_future_embs = false; // zero out token embeddings for positions 1+ (predict from features only)
    // Mask token used for noise injection AND fed by inference at masked block positions.
    // Must match between training and inference; stored in GGUF as `dflash.mask_token_id`.
    // Default = 0 (<pad>), a token that never appears in normal text so the head
    // can cleanly learn it as a "predict from features" signal.
    int32_t mask_token_id = 0;
    // Position-weighted CE loss gamma: w_p = exp(-p/gamma).  Lower gamma →
    // sharper weighting on early block positions (which is what spec-dec
    // accept-rate cares about most, since one wrong token kills the chain).
    // gamma=7 ≈ paper default for block_size=16.
    float   pos_weight_gamma = 7.0f;
};

static void print_usage(const char * argv0) {
    fprintf(stderr, "DFlash head training tool\n\n");
    fprintf(stderr, "Usage: %s [options]\n\n", argv0);
    fprintf(stderr, "Required:\n");
    fprintf(stderr, "  --features PATH        path to .features file from eagle3-extract\n");
    fprintf(stderr, "  --tokens PATH          path to .tokens file from eagle3-extract\n");
    fprintf(stderr, "  --model PATH           path to target model GGUF (for embeddings + vocab)\n");
    fprintf(stderr, "\nOptional:\n");
    fprintf(stderr, "  --output PATH          output GGUF path (default: dflash-head.gguf)\n");
    fprintf(stderr, "  --epochs N             number of training epochs (default: 3)\n");
    fprintf(stderr, "  --batch-size N         training batch size (default: 32)\n");
    fprintf(stderr, "  --lr F                 learning rate (default: 1e-4)\n");
    fprintf(stderr, "  --grad-clip F          gradient clipping threshold (default: 1.0)\n");
    fprintf(stderr, "  --weight-decay F       AdamW weight decay (default: 0.01)\n");
    fprintf(stderr, "  --val-split F          validation split fraction (default: 0.1)\n");
    fprintf(stderr, "  --seed N               random seed (default: 42)\n");
    fprintf(stderr, "  --threads N            CPU threads (default: auto)\n");
    fprintf(stderr, "  --block-size N         block size / number of draft tokens (default: 4)\n");
    fprintf(stderr, "  --n-decoder-layers N   number of decoder layers (default: 5)\n");
    fprintf(stderr, "  --ctx-len N            context window: number of preceding tokens to materialize as KV (default: 16)\n");
    fprintf(stderr, "  --keep-last N          keep latest N mid-epoch checkpoints, prune older (default: 5, 0 = keep all)\n");
    fprintf(stderr, "  --warmup-ratio F       fraction of total steps for LR warmup (default: 0.1)\n");
    fprintf(stderr, "  --lr-min-ratio F       min LR as fraction of peak LR (default: 0.01)\n");
    fprintf(stderr, "  --patience N           early stopping patience in epochs (default: 5)\n");
    fprintf(stderr, "  --n-gpu N              number of GPUs for data-parallel training (default: 1, 0=auto)\n");
    fprintf(stderr, "  --resume PATH          resume training from a previously trained DFlash GGUF checkpoint\n");
    fprintf(stderr, "  --noise-prob F         FINAL noise injection probability for block tokens (default: 0.0)\n");
    fprintf(stderr, "                         positions 1+ get replaced with mask_token_id at this rate\n");
    fprintf(stderr, "  --noise-prob-start F   linear anneal: noise_prob = start + (end-start)*step/total (default: -1 = disabled)\n");
    fprintf(stderr, "                         Use 0.0 → 1.0 to start from teacher-forcing and end at full masks (matches inference)\n");
    fprintf(stderr, "  --mask-token-id N      token ID used for masked block positions during training noise injection;\n");
    fprintf(stderr, "                         must match inference (default: 0 = <pad>, never appears in real text)\n");
    fprintf(stderr, "  --pos-weight-gamma F   per-position loss weight gamma (w_p = exp(-p/gamma), default: 7.0)\n");
    fprintf(stderr, "                         lower gamma sharpens focus on early block positions where spec-dec accept matters most\n");
    fprintf(stderr, "  --causal-block         causal masking within block (each position only sees prior positions + target)\n");
    fprintf(stderr, "  --zero-future-embs     zero out token embeddings for positions 1+ (predict from features only)\n");
    fprintf(stderr, "\n");
}

static bool parse_args(int argc, char ** argv, train_params & params) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return false;
        }

        if (arg == "--features" && i + 1 < argc) {
            params.features_path = argv[++i];
        } else if (arg == "--tokens" && i + 1 < argc) {
            params.tokens_path = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            params.model_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            params.output_path = argv[++i];
        } else if (arg == "--epochs" && i + 1 < argc) {
            params.n_epochs = std::atoi(argv[++i]);
        } else if (arg == "--batch-size" && i + 1 < argc) {
            params.batch_size = std::atoi(argv[++i]);
        } else if (arg == "--lr" && i + 1 < argc) {
            params.lr = (float)std::atof(argv[++i]);
        } else if (arg == "--grad-clip" && i + 1 < argc) {
            params.grad_clip = (float)std::atof(argv[++i]);
        } else if (arg == "--weight-decay" && i + 1 < argc) {
            params.weight_decay = (float)std::atof(argv[++i]);
        } else if (arg == "--val-split" && i + 1 < argc) {
            params.val_split = (float)std::atof(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            params.seed = std::atoi(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            params.n_threads = std::atoi(argv[++i]);
        } else if (arg == "--block-size" && i + 1 < argc) {
            params.block_size = std::atoi(argv[++i]);
        } else if (arg == "--n-decoder-layers" && i + 1 < argc) {
            params.n_decoder_layers = std::atoi(argv[++i]);
        } else if (arg == "--warmup-ratio" && i + 1 < argc) {
            params.warmup_ratio = (float)std::atof(argv[++i]);
        } else if (arg == "--lr-min-ratio" && i + 1 < argc) {
            params.lr_min_ratio = (float)std::atof(argv[++i]);
        } else if (arg == "--patience" && i + 1 < argc) {
            params.patience = std::atoi(argv[++i]);
        } else if (arg == "--n-gpu" && i + 1 < argc) {
            params.n_gpu = std::atoi(argv[++i]);
        } else if (arg == "--resume" && i + 1 < argc) {
            params.resume_path = argv[++i];
        } else if (arg == "--n-head" && i + 1 < argc) {
            params.override_n_head = std::atoi(argv[++i]);
        } else if (arg == "--n-head-kv" && i + 1 < argc) {
            params.override_n_head_kv = std::atoi(argv[++i]);
        } else if (arg == "--n-ff" && i + 1 < argc) {
            params.override_n_ff = std::atoi(argv[++i]);
        } else if (arg == "--head-dim" && i + 1 < argc) {
            params.override_head_dim = std::atoi(argv[++i]);
        } else if (arg == "--rope-theta" && i + 1 < argc) {
            params.override_rope_theta = (float)std::atof(argv[++i]);
        } else if (arg == "--ctx-len" && i + 1 < argc) {
            params.ctx_len = std::atoi(argv[++i]);
        } else if (arg == "--max-examples" && i + 1 < argc) {
            params.max_examples = std::atoll(argv[++i]);
        } else if (arg == "--save-every" && i + 1 < argc) {
            params.save_every = std::atoi(argv[++i]);
        } else if (arg == "--keep-last" && i + 1 < argc) {
            params.keep_last = std::atoi(argv[++i]);
        } else if (arg == "--noise-prob" && i + 1 < argc) {
            params.noise_prob = (float)std::atof(argv[++i]);
        } else if (arg == "--noise-prob-start" && i + 1 < argc) {
            params.noise_prob_start = (float)std::atof(argv[++i]);
        } else if (arg == "--mask-token-id" && i + 1 < argc) {
            params.mask_token_id = std::atoi(argv[++i]);
        } else if (arg == "--pos-weight-gamma" && i + 1 < argc) {
            params.pos_weight_gamma = (float) std::atof(argv[++i]);
        } else if (arg == "--causal-block") {
            params.causal_block = true;
        } else if (arg == "--zero-future-embs") {
            params.zero_future_embs = true;
        } else {
            fprintf(stderr, "error: unknown argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return false;
        }
    }

    if (params.features_path.empty()) {
        fprintf(stderr, "error: --features is required\n");
        return false;
    }
    if (params.tokens_path.empty()) {
        fprintf(stderr, "error: --tokens is required\n");
        return false;
    }
    if (params.model_path.empty()) {
        fprintf(stderr, "error: --model is required\n");
        return false;
    }
    if (params.n_decoder_layers < 1 || params.n_decoder_layers > DFLASH_MAX_LAYERS) {
        fprintf(stderr, "error: --n-decoder-layers must be 1-%d\n", DFLASH_MAX_LAYERS);
        return false;
    }
    if (params.block_size < 1 || params.block_size > 32) {
        fprintf(stderr, "error: --block-size must be 1-32\n");
        return false;
    }
    if (params.ctx_len < 1 || params.ctx_len > 128) {
        fprintf(stderr, "error: --ctx-len must be 1-128\n");
        return false;
    }

    return true;
}

// ---------------------------------------------------------------------------
// Feature/token data loading (identical to EAGLE3 trainer)
// ---------------------------------------------------------------------------

struct feature_header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_embd;
    uint32_t n_layers;
    int32_t  layer_indices[DFLASH_MAX_LAYERS];
    uint64_t n_tokens;
};

struct training_data {
    feature_header header;

    const float * features = nullptr;
    void *        features_mmap = MAP_FAILED;
    size_t        features_mmap_size = 0;
    int           features_fd = -1;

    std::vector<int32_t> tokens;
    uint64_t n_tokens = 0;

    ~training_data() {
        if (features_mmap != MAP_FAILED) {
            munmap(features_mmap, features_mmap_size);
        }
        if (features_fd >= 0) {
            close(features_fd);
        }
    }
};

static bool load_training_data(const std::string & features_path,
                               const std::string & tokens_path,
                               training_data & data) {
    data.features_fd = open(features_path.c_str(), O_RDONLY);
    if (data.features_fd < 0) {
        fprintf(stderr, "error: cannot open features file '%s'\n", features_path.c_str());
        return false;
    }

    struct stat st;
    if (fstat(data.features_fd, &st) != 0) {
        fprintf(stderr, "error: cannot stat features file\n");
        close(data.features_fd);
        data.features_fd = -1;
        return false;
    }
    data.features_mmap_size = st.st_size;

    if (data.features_mmap_size < sizeof(feature_header)) {
        fprintf(stderr, "error: features file too small\n");
        return false;
    }

    data.features_mmap = mmap(nullptr, data.features_mmap_size, PROT_READ, MAP_PRIVATE, data.features_fd, 0);
    if (data.features_mmap == MAP_FAILED) {
        fprintf(stderr, "error: mmap failed for features file (%.1f GB)\n",
                data.features_mmap_size / 1e9);
        return false;
    }

#ifdef MADV_RANDOM
    madvise(data.features_mmap, data.features_mmap_size, MADV_RANDOM);
#endif

    {
        const uint8_t * p = (const uint8_t *)data.features_mmap;
        memcpy(&data.header.magic,   p, 4); p += 4;
        memcpy(&data.header.version, p, 4); p += 4;
        memcpy(&data.header.n_embd,  p, 4); p += 4;
        memcpy(&data.header.n_layers, p, 4); p += 4;

        if (data.header.magic != EA3F_MAGIC) {
            fprintf(stderr, "error: invalid magic 0x%08X (expected 0x%08X)\n",
                    data.header.magic, EA3F_MAGIC);
            return false;
        }

        if (data.header.version != 1 && data.header.version != EA3F_VERSION) {
            fprintf(stderr, "error: unsupported version %u (expected 1 or %u)\n",
                    data.header.version, EA3F_VERSION);
            return false;
        }

        if (data.header.n_layers == 0 || data.header.n_layers > DFLASH_MAX_LAYERS) {
            fprintf(stderr, "error: invalid n_layers %u (expected 1-%d)\n",
                    data.header.n_layers, DFLASH_MAX_LAYERS);
            return false;
        }

        memset(data.header.layer_indices, -1, sizeof(data.header.layer_indices));

        if (data.header.version == 1) {
            memcpy(data.header.layer_indices, p, 3 * sizeof(int32_t));
            p += 3 * sizeof(int32_t) + 4; // v1: fixed 3 indices + padding
            memcpy(&data.header.n_tokens, p, 8); p += 8;
        } else {
            memcpy(data.header.layer_indices, p, data.header.n_layers * sizeof(int32_t));
            p += data.header.n_layers * sizeof(int32_t);
            memcpy(&data.header.n_tokens, p, 8); p += 8;
        }
    }

    data.n_tokens = data.header.n_tokens;
    const uint64_t feat_per_token = (uint64_t)data.header.n_layers * data.header.n_embd;
    const size_t header_bytes = (data.header.version == 1)
        ? 16 + 3 * 4 + 4 + 8  // v1: 40 bytes
        : 16 + data.header.n_layers * 4 + 8;

    fprintf(stderr, "Loading features: %" PRIu64 " tokens, n_embd=%u, n_layers=%u, layers=[",
            data.n_tokens, data.header.n_embd, data.header.n_layers);
    for (uint32_t i = 0; i < data.header.n_layers; i++) {
        fprintf(stderr, "%s%d", i ? "," : "", data.header.layer_indices[i]);
    }
    fprintf(stderr, "] (mmap %.1f GB)\n", data.features_mmap_size / 1e9);

    size_t expected_size = header_bytes + data.n_tokens * feat_per_token * sizeof(float);
    if (data.features_mmap_size < expected_size) {
        fprintf(stderr, "error: features file too small: %zu bytes, expected %zu\n",
                data.features_mmap_size, expected_size);
        return false;
    }

    data.features = (const float *)((const char *)data.features_mmap + header_bytes);

    // Load tokens into RAM
    FILE * ft = fopen(tokens_path.c_str(), "rb");
    if (!ft) {
        fprintf(stderr, "error: cannot open tokens file '%s'\n", tokens_path.c_str());
        return false;
    }

    uint64_t n_tok_file;
    if (fread(&n_tok_file, sizeof(uint64_t), 1, ft) != 1) {
        fprintf(stderr, "error: cannot read token count\n");
        fclose(ft);
        return false;
    }

    if (n_tok_file != data.n_tokens) {
        fprintf(stderr, "warning: token count mismatch: features=%" PRIu64
                " tokens=%" PRIu64 ", using min\n", data.n_tokens, n_tok_file);
        data.n_tokens = std::min(data.n_tokens, n_tok_file);
        data.header.n_tokens = data.n_tokens;
    }

    data.tokens.resize(data.n_tokens);
    size_t nread = fread(data.tokens.data(), sizeof(int32_t), data.n_tokens, ft);
    fclose(ft);

    if (nread != data.n_tokens) {
        fprintf(stderr, "error: expected %" PRIu64 " tokens, got %zu\n",
                data.n_tokens, nread);
        return false;
    }

    return true;
}

// ---------------------------------------------------------------------------
// Target model weight loading (same as EAGLE3 trainer)
// ---------------------------------------------------------------------------

struct target_model {
    int32_t n_embd    = 0;
    int32_t n_vocab   = 0;
    int32_t n_head    = 0;
    int32_t n_head_kv = 0;
    int32_t n_ff      = 0;
    int32_t head_dim  = 0;
    float   norm_eps  = 1e-5f;
    float   rope_theta = 10000.0f;

    std::vector<float> tok_embd_data;
    std::vector<float> output_data;
    std::vector<float> output_norm_data;
    bool has_output_norm = false;
    bool has_output      = false;
};

static bool load_target_model(const std::string & model_path, target_model & tgt, const train_params & params) {
    struct gguf_init_params gparams = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };

    struct gguf_context * guf = gguf_init_from_file(model_path.c_str(), gparams);
    if (!guf) {
        fprintf(stderr, "error: failed to open GGUF file: %s\n", model_path.c_str());
        return false;
    }

    auto get_u32 = [&](const char * key, uint32_t def) -> uint32_t {
        int64_t id = gguf_find_key(guf, key);
        if (id < 0) return def;
        // gemma4 stores per-layer arrays for some keys (e.g. head_count_kv).
        // Unwrap to the first element when we encounter an array value, matching
        // eagle3-train commit 0a64384a1.
        if (gguf_get_kv_type(guf, id) == GGUF_TYPE_ARRAY) {
            const void * arr = gguf_get_arr_data(guf, id);
            return ((const uint32_t *) arr)[0];
        }
        return (uint32_t) gguf_get_val_u32(guf, id);
    };
    auto get_f32 = [&](const char * key, float def) -> float {
        int64_t id = gguf_find_key(guf, key);
        return (id >= 0) ? gguf_get_val_f32(guf, id) : def;
    };

    // Try different key naming conventions
    const char * arch_prefixes[] = { "llama", "qwen2", "qwen3", "qwen35", "qwen3next", "gemma4", "gemma3", "gemma2", nullptr };
    for (const char ** pfx = arch_prefixes; *pfx && tgt.n_embd == 0; pfx++) {
        char key[128];
        snprintf(key, sizeof(key), "%s.embedding_length", *pfx);
        tgt.n_embd = (int32_t)get_u32(key, 0);
    }

    for (const char ** pfx = arch_prefixes; *pfx && tgt.n_head == 0; pfx++) {
        char key[128];
        snprintf(key, sizeof(key), "%s.attention.head_count", *pfx);
        tgt.n_head = (int32_t)get_u32(key, 0);
    }

    for (const char ** pfx = arch_prefixes; *pfx && tgt.n_head_kv == 0; pfx++) {
        char key[128];
        snprintf(key, sizeof(key), "%s.attention.head_count_kv", *pfx);
        tgt.n_head_kv = (int32_t)get_u32(key, 0);
    }
    if (tgt.n_head_kv == 0) tgt.n_head_kv = tgt.n_head;

    for (const char ** pfx = arch_prefixes; *pfx && tgt.n_ff == 0; pfx++) {
        char key[128];
        snprintf(key, sizeof(key), "%s.feed_forward_length", *pfx);
        tgt.n_ff = (int32_t)get_u32(key, 0);
    }

    for (const char ** pfx = arch_prefixes; *pfx; pfx++) {
        char key[128];
        snprintf(key, sizeof(key), "%s.attention.layer_norm_rms_epsilon", *pfx);
        float v = get_f32(key, -1.0f);
        if (v > 0) { tgt.norm_eps = v; break; }
    }

    // RoPE frequency base (rope_theta)
    for (const char ** pfx = arch_prefixes; *pfx; pfx++) {
        char key[128];
        snprintf(key, sizeof(key), "%s.rope.freq_base", *pfx);
        float v = get_f32(key, -1.0f);
        if (v > 0) { tgt.rope_theta = v; break; }
    }
    if (tgt.rope_theta == 10000.0f) {
        tgt.rope_theta = get_f32("qwen3next.rope.freq_base", 10000.0f);
    }

    if (tgt.n_embd == 0 || tgt.n_head == 0) {
        fprintf(stderr, "error: could not read model hyperparameters from GGUF\n");
        fprintf(stderr, "  n_embd=%d, n_head=%d, n_head_kv=%d, n_ff=%d\n",
                tgt.n_embd, tgt.n_head, tgt.n_head_kv, tgt.n_ff);
        gguf_free(guf);
        return false;
    }

    // Apply architecture overrides (needed for MoE models where GGUF reports
    // per-expert dimensions that differ from the DFlash architecture)
    if (params.override_n_head > 0) {
        fprintf(stderr, "  override: n_head %d -> %d\n", tgt.n_head, params.override_n_head);
        tgt.n_head = params.override_n_head;
    }
    if (params.override_n_head_kv > 0) {
        fprintf(stderr, "  override: n_head_kv %d -> %d\n", tgt.n_head_kv, params.override_n_head_kv);
        tgt.n_head_kv = params.override_n_head_kv;
    }
    if (params.override_n_ff > 0) {
        fprintf(stderr, "  override: n_ff %d -> %d\n", tgt.n_ff, params.override_n_ff);
        tgt.n_ff = params.override_n_ff;
    }

    tgt.head_dim = tgt.n_embd / tgt.n_head;

    gguf_free(guf);

    // Second pass: load tensor data
    ggml_context * ctx_data = nullptr;
    struct gguf_init_params gparams2 = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &ctx_data,
    };

    guf = gguf_init_from_file(model_path.c_str(), gparams2);
    if (!guf || !ctx_data) {
        fprintf(stderr, "error: failed to load GGUF tensors\n");
        if (guf) gguf_free(guf);
        return false;
    }

    auto load_tensor_f32 = [&](const char * name, std::vector<float> & out) -> bool {
        ggml_tensor * t = ggml_get_tensor(ctx_data, name);
        if (!t) return false;

        int64_t n = ggml_nelements(t);
        out.resize(n);

        if (t->type == GGML_TYPE_F32) {
            memcpy(out.data(), t->data, n * sizeof(float));
        } else if (t->type == GGML_TYPE_F16) {
            const ggml_fp16_t * src = (const ggml_fp16_t *)t->data;
            for (int64_t i = 0; i < n; i++) {
                out[i] = ggml_fp16_to_fp32(src[i]);
            }
        } else if (t->type == GGML_TYPE_BF16) {
            const ggml_bf16_t * src = (const ggml_bf16_t *)t->data;
            for (int64_t i = 0; i < n; i++) {
                out[i] = ggml_bf16_to_fp32(src[i]);
            }
        } else {
            const struct ggml_type_traits * traits = ggml_get_type_traits(t->type);
            if (!traits || !traits->to_float) {
                fprintf(stderr, "warning: cannot dequantize tensor '%s' (type %d)\n",
                        name, (int)t->type);
                return false;
            }
            const int64_t blck_size = ggml_blck_size(t->type);
            const size_t type_size = ggml_type_size(t->type);
            const int64_t n_blocks = n / blck_size;
            const uint8_t * src = (const uint8_t *)t->data;
            for (int64_t b = 0; b < n_blocks; b++) {
                traits->to_float(src + b * type_size, out.data() + b * blck_size, blck_size);
            }
        }
        return true;
    };

    if (!load_tensor_f32("token_embd.weight", tgt.tok_embd_data)) {
        fprintf(stderr, "error: missing token_embd.weight in target model\n");
        gguf_free(guf);
        ggml_free(ctx_data);
        return false;
    }

    tgt.n_vocab = (int32_t)(tgt.tok_embd_data.size() / tgt.n_embd);

    tgt.has_output = load_tensor_f32("output.weight", tgt.output_data);
    if (!tgt.has_output) {
        tgt.output_data = tgt.tok_embd_data;
        tgt.has_output = true;
        fprintf(stderr, "  Using tied output weights (same as tok_embd)\n");
    }

    tgt.has_output_norm = load_tensor_f32("output_norm.weight", tgt.output_norm_data);

    fprintf(stderr, "Target model loaded: n_embd=%d, n_vocab=%d, n_head=%d, n_head_kv=%d, n_ff=%d, norm_eps=%.2e, rope_theta=%.0f\n",
            tgt.n_embd, tgt.n_vocab, tgt.n_head, tgt.n_head_kv, tgt.n_ff, tgt.norm_eps, tgt.rope_theta);
    fprintf(stderr, "  tok_embd: %zu floats, output: %zu floats, output_norm: %s\n",
            tgt.tok_embd_data.size(), tgt.output_data.size(),
            tgt.has_output_norm ? "yes" : "no");

    gguf_free(guf);
    ggml_free(ctx_data);
    return true;
}

// ---------------------------------------------------------------------------
// Weight initialization
// ---------------------------------------------------------------------------

static void init_weights_xavier(ggml_tensor * t, std::mt19937 & rng) {
    const int64_t n_elements = ggml_nelements(t);
    std::vector<float> data(n_elements);

    int64_t fan_in  = t->ne[0];
    int64_t fan_out = (ggml_n_dims(t) >= 2) ? t->ne[1] : t->ne[0];
    float limit = sqrtf(6.0f / (float)(fan_in + fan_out));

    std::uniform_real_distribution<float> dist(-limit, limit);
    for (int64_t i = 0; i < n_elements; i++) {
        data[i] = dist(rng);
    }

    ggml_backend_tensor_set(t, data.data(), 0, n_elements * sizeof(float));
}

static void init_weights_ones(ggml_tensor * t) {
    const int64_t n_elements = ggml_nelements(t);
    std::vector<float> data(n_elements, 1.0f);
    ggml_backend_tensor_set(t, data.data(), 0, n_elements * sizeof(float));
}

// ---------------------------------------------------------------------------
// GGUF export — writes DFlash head with per-layer decoder weights
// ---------------------------------------------------------------------------

struct dflash_layer_tensors {
    ggml_tensor * attn_norm   = nullptr;
    ggml_tensor * attn_q      = nullptr;
    ggml_tensor * attn_k      = nullptr;
    ggml_tensor * attn_v      = nullptr;
    ggml_tensor * attn_out    = nullptr;
    ggml_tensor * attn_q_norm = nullptr;  // v2: per-head QK norm [head_dim]
    ggml_tensor * attn_k_norm = nullptr;
    ggml_tensor * ffn_norm    = nullptr;
    ggml_tensor * ffn_gate    = nullptr;
    ggml_tensor * ffn_up      = nullptr;
    ggml_tensor * ffn_down    = nullptr;
};

// Load trained weights from a checkpoint GGUF into already-allocated tensors
static bool load_checkpoint_weights(
        const char * path,
        ggml_tensor * fc_w,
        ggml_tensor * output_norm_w,
        dflash_layer_tensors * layers,
        int n_decoder_layers) {

    ggml_context * ctx = nullptr;
    struct gguf_init_params gguf_params = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx };
    struct gguf_context * guf = gguf_init_from_file(path, gguf_params);
    if (!guf) {
        fprintf(stderr, "error: failed to open checkpoint GGUF: %s\n", path);
        return false;
    }
    int n_loaded = 0;

    auto copy_tensor = [&](const char * name, ggml_tensor * dst) -> bool {
        ggml_tensor * src = ggml_get_tensor(ctx, name);
        if (!src) {
            fprintf(stderr, "  warning: tensor '%s' not found in checkpoint\n", name);
            return false;
        }
        if (ggml_nelements(src) != ggml_nelements(dst)) {
            fprintf(stderr, "  warning: tensor '%s' size mismatch (checkpoint=%" PRId64 " vs current=%" PRId64 ")\n",
                    name, ggml_nelements(src), ggml_nelements(dst));
            return false;
        }
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
        n_loaded++;
        return true;
    };

    copy_tensor("dflash.fc.weight", fc_w);
    if (output_norm_w) {
        copy_tensor("dflash.output_norm.weight", output_norm_w);
    }

    for (int i = 0; i < n_decoder_layers; i++) {
        char name[128];
        snprintf(name, sizeof(name), "dflash.decoder.blk.%d.attn_norm.weight", i);
        copy_tensor(name, layers[i].attn_norm);
        snprintf(name, sizeof(name), "dflash.decoder.blk.%d.attn_q.weight", i);
        copy_tensor(name, layers[i].attn_q);
        snprintf(name, sizeof(name), "dflash.decoder.blk.%d.attn_k.weight", i);
        copy_tensor(name, layers[i].attn_k);
        snprintf(name, sizeof(name), "dflash.decoder.blk.%d.attn_v.weight", i);
        copy_tensor(name, layers[i].attn_v);
        snprintf(name, sizeof(name), "dflash.decoder.blk.%d.attn_output.weight", i);
        copy_tensor(name, layers[i].attn_out);
        snprintf(name, sizeof(name), "dflash.decoder.blk.%d.ffn_norm.weight", i);
        copy_tensor(name, layers[i].ffn_norm);
        snprintf(name, sizeof(name), "dflash.decoder.blk.%d.ffn_gate.weight", i);
        copy_tensor(name, layers[i].ffn_gate);
        snprintf(name, sizeof(name), "dflash.decoder.blk.%d.ffn_up.weight", i);
        copy_tensor(name, layers[i].ffn_up);
        snprintf(name, sizeof(name), "dflash.decoder.blk.%d.ffn_down.weight", i);
        copy_tensor(name, layers[i].ffn_down);
    }

    fprintf(stderr, "Loaded %d tensors from checkpoint: %s\n", n_loaded, path);

    gguf_free(guf);
    ggml_free(ctx);
    return n_loaded > 0;
}

// Prune old mid-epoch checkpoints matching {output_path}.e{N}s{M}{ext}, keeping
// the latest `keep_last` by (epoch, step).  Called after each mid-epoch save so
// the disk doesn't fill up over a long run.  `.best` and `.epoch{N}` files are
// not matched and are preserved.
static void prune_old_checkpoints(const std::string & output_path, int keep_last) {
    if (keep_last <= 0) { return; }

    namespace fs = std::filesystem;

    const auto dot = output_path.rfind('.');
    const std::string ext  = (dot != std::string::npos) ? output_path.substr(dot) : std::string();
    const std::string base = (dot != std::string::npos) ? output_path.substr(0, dot) : output_path;

    fs::path full_path(base);
    fs::path dir = full_path.parent_path();
    if (dir.empty()) { dir = "."; }
    const std::string base_name = full_path.filename().string();
    const std::string prefix = base_name + ".e";

    struct ckpt { fs::path path; int epoch; int step; };
    std::vector<ckpt> ckpts;

    std::error_code ec;
    for (auto it = fs::directory_iterator(dir, ec); !ec && it != fs::directory_iterator(); ++it) {
        const std::string fname = it->path().filename().string();
        if (fname.size() < prefix.size() + ext.size()) { continue; }
        if (fname.compare(0, prefix.size(), prefix) != 0) { continue; }
        if (!ext.empty() && fname.compare(fname.size() - ext.size(), ext.size(), ext) != 0) { continue; }

        const size_t idx_e = prefix.size();           // first digit of {N}
        const size_t end_step = fname.size() - ext.size();
        const size_t idx_s = fname.find('s', idx_e);
        if (idx_s == std::string::npos || idx_s >= end_step) { continue; }

        try {
            const int ep = std::stoi(fname.substr(idx_e, idx_s - idx_e));
            const int st = std::stoi(fname.substr(idx_s + 1, end_step - idx_s - 1));
            ckpts.push_back({it->path(), ep, st});
        } catch (...) {
            continue;
        }
    }

    if ((int) ckpts.size() <= keep_last) { return; }

    std::sort(ckpts.begin(), ckpts.end(), [](const ckpt & a, const ckpt & b) {
        if (a.epoch != b.epoch) { return a.epoch > b.epoch; }
        return a.step > b.step;
    });

    int pruned = 0;
    for (size_t i = (size_t) keep_last; i < ckpts.size(); ++i) {
        std::error_code rm_ec;
        fs::remove(ckpts[i].path, rm_ec);
        if (!rm_ec) { ++pruned; }
    }
    if (pruned > 0) {
        fprintf(stderr, "  pruned %d old checkpoint(s), keeping latest %d\n", pruned, keep_last);
    }
}

static bool save_dflash_gguf(
        const char * output_path,
        const int32_t * layer_indices, int n_feature_layers,
        int n_embd, int n_head, int n_head_kv, int n_ff,
        float norm_eps, float rope_theta,
        int n_decoder_layers, int block_size, int ctx_len, float noise_prob,
        bool causal_block, bool zero_future_embs,
        int32_t mask_token_id,
        ggml_tensor * fc_w,
        ggml_tensor * output_norm_w,
        ggml_tensor * hidden_norm_w,
        const dflash_layer_tensors * layers) {

    struct gguf_context * guf = gguf_init_empty();
    if (!guf) {
        fprintf(stderr, "error: failed to create GGUF context\n");
        return false;
    }

    // Metadata
    gguf_set_arr_data(guf, "dflash.layer_indices", GGUF_TYPE_INT32, layer_indices, n_feature_layers);
    gguf_set_val_u32(guf, "dflash.n_feature_layers", (uint32_t)n_feature_layers);
    gguf_set_val_u32(guf, "dflash.hidden_size", (uint32_t)n_embd);
    gguf_set_val_u32(guf, "dflash.n_head", (uint32_t)n_head);
    gguf_set_val_u32(guf, "dflash.n_head_kv", (uint32_t)n_head_kv);
    gguf_set_val_u32(guf, "dflash.n_ff", (uint32_t)n_ff);
    gguf_set_val_f32(guf, "dflash.norm_eps", norm_eps);
    gguf_set_val_f32(guf, "dflash.rope_theta", rope_theta);
    gguf_set_val_u32(guf, "dflash.n_decoder_layers", (uint32_t)n_decoder_layers);
    gguf_set_val_u32(guf, "dflash.block_size", (uint32_t)block_size);
    gguf_set_val_f32(guf, "dflash.noise_prob", noise_prob);
    gguf_set_val_bool(guf, "dflash.causal_block", causal_block);
    gguf_set_val_u32(guf, "dflash.ctx_len", (uint32_t)ctx_len);
    gguf_set_val_bool(guf, "dflash.zero_future_embs", zero_future_embs);
    gguf_set_val_bool(guf, "dflash.has_qk_norm", true);
    gguf_set_val_bool(guf, "dflash.has_hidden_norm", true);
    gguf_set_val_u32(guf, "dflash.mask_token_id", (uint32_t) mask_token_id);
    gguf_set_val_bool(guf, "dflash.has_hidden_norm", true);

    // Keep tmp contexts alive until after gguf_write_to_file
    std::vector<ggml_context *> tmp_ctxs;

    auto add_tensor = [&](const char * name, ggml_tensor * t) {
        const size_t nbytes = ggml_nbytes(t);
        fprintf(stderr, "  saving %s [%zu bytes]...\n", name, nbytes);
        std::vector<uint8_t> buf(nbytes);
        ggml_backend_tensor_get(t, buf.data(), 0, nbytes);

        struct ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead() + nbytes,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ false,
        };
        ggml_context * tmp_ctx = ggml_init(params);
        tmp_ctxs.push_back(tmp_ctx);

        ggml_tensor * tmp;
        if (ggml_n_dims(t) == 1) {
            tmp = ggml_new_tensor_1d(tmp_ctx, GGML_TYPE_F32, t->ne[0]);
        } else {
            tmp = ggml_new_tensor_2d(tmp_ctx, GGML_TYPE_F32, t->ne[0], t->ne[1]);
        }
        ggml_set_name(tmp, name);
        memcpy(tmp->data, buf.data(), nbytes);

        gguf_add_tensor(guf, tmp);
    };

    add_tensor("dflash.fc.weight", fc_w);

    if (output_norm_w) {
        add_tensor("dflash.output_norm.weight", output_norm_w);
    }
    if (hidden_norm_w) {
        add_tensor("dflash.hidden_norm.weight", hidden_norm_w);
    }

    // Per-layer tensors
    for (int i = 0; i < n_decoder_layers; i++) {
        char name_buf[128];
        const auto & layer = layers[i];

        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_norm.weight", i);
        add_tensor(name_buf, layer.attn_norm);

        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_q.weight", i);
        add_tensor(name_buf, layer.attn_q);

        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_k.weight", i);
        add_tensor(name_buf, layer.attn_k);

        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_v.weight", i);
        add_tensor(name_buf, layer.attn_v);

        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_output.weight", i);
        add_tensor(name_buf, layer.attn_out);

        // v2: QK norm weights
        if (layer.attn_q_norm) {
            snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_q_norm.weight", i);
            add_tensor(name_buf, layer.attn_q_norm);
        }
        if (layer.attn_k_norm) {
            snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_k_norm.weight", i);
            add_tensor(name_buf, layer.attn_k_norm);
        }

        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.ffn_norm.weight", i);
        add_tensor(name_buf, layer.ffn_norm);

        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.ffn_gate.weight", i);
        add_tensor(name_buf, layer.ffn_gate);

        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.ffn_up.weight", i);
        add_tensor(name_buf, layer.ffn_up);

        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.ffn_down.weight", i);
        add_tensor(name_buf, layer.ffn_down);
    }

    fprintf(stderr, "  writing GGUF to '%s'...\n", output_path);
    gguf_write_to_file(guf, output_path, false);
    gguf_free(guf);

    for (auto * ctx : tmp_ctxs) {
        ggml_free(ctx);
    }

    fprintf(stderr, "Saved DFlash head to '%s'\n", output_path);
    return true;
}

// ---------------------------------------------------------------------------
// Multi-GPU data-parallel training
// ---------------------------------------------------------------------------

struct gpu_state {
    ggml_backend_t backend_gpu = nullptr;
    ggml_context * ctx_static  = nullptr;
    ggml_context * ctx_compute = nullptr;
    ggml_backend_buffer_t buf_static = nullptr;

    // Frozen
    ggml_tensor * t_tok_embd    = nullptr;
    ggml_tensor * t_output      = nullptr;
    ggml_tensor * t_output_norm = nullptr;

    // Trainable
    ggml_tensor * fc_w              = nullptr;
    ggml_tensor * train_output_norm = nullptr;
    ggml_tensor * train_hidden_norm = nullptr;  // v2: rms_norm after FC [n_embd]
    dflash_layer_tensors layers[DFLASH_MAX_LAYERS];

    // I/O
    ggml_tensor * inputs      = nullptr;
    ggml_tensor * causal_mask = nullptr;  // [kv_len, block_size] (only when causal_block)
    ggml_tensor * inp_pos_kv  = nullptr;  // [1 + block_size] int32 KV positions for RoPE
    ggml_tensor * inp_pos_q   = nullptr;  // [block_size] int32 Q positions for RoPE
    ggml_tensor * outputs     = nullptr;
    ggml_cgraph * gf          = nullptr;

    // Optimizer
    ggml_backend_sched_t backend_sched = nullptr;
    ggml_opt_context_t   opt_ctx       = nullptr;
    ggml_opt_result_t    result        = nullptr;

    // Per-GPU batch data
    std::vector<float>   batch_inputs;
    std::vector<float>   batch_labels;
    std::vector<int64_t> label_set_positions;
    std::mt19937 rng;  // per-GPU RNG for noise injection

#ifdef DFLASH_USE_NCCL
    std::vector<eagle3_adamw_param> adamw_states;
#endif

    std::vector<ggml_tensor *> params_list(int n_decoder_layers) {
        std::vector<ggml_tensor *> result;
        result.push_back(fc_w);
        result.push_back(train_output_norm);
        result.push_back(train_hidden_norm);
        for (int i = 0; i < n_decoder_layers; i++) {
            result.push_back(layers[i].attn_norm);
            result.push_back(layers[i].attn_q);
            result.push_back(layers[i].attn_k);
            result.push_back(layers[i].attn_v);
            result.push_back(layers[i].attn_out);
            result.push_back(layers[i].attn_q_norm);
            result.push_back(layers[i].attn_k_norm);
            result.push_back(layers[i].ffn_norm);
            result.push_back(layers[i].ffn_gate);
            result.push_back(layers[i].ffn_up);
            result.push_back(layers[i].ffn_down);
        }
        return result;
    }
};

static void adamw_step_cpu(
        float * param, const float * grad, float * m, float * v,
        int64_t n, float lr, float beta1, float beta2, float eps, float wd, int iter) {
    const float beta1h = 1.0f / (1.0f - powf(beta1, (float)iter));
    const float beta2h = 1.0f / (1.0f - powf(beta2, (float)iter));

    for (int64_t i = 0; i < n; i++) {
        m[i] = beta1 * m[i] + (1.0f - beta1) * grad[i];
        v[i] = beta2 * v[i] + (1.0f - beta2) * grad[i] * grad[i];
        const float m_hat = m[i] * beta1h;
        const float v_hat = v[i] * beta2h;
        param[i] = param[i] * (1.0f - lr * wd) - lr * m_hat / (sqrtf(v_hat) + eps);
    }
}

static bool init_gpu_state(
        gpu_state & gs,
        int gpu_id,
        int32_t feat_dim, int32_t block_size, int32_t batch_size,
        int32_t n_decoder_layers, int32_t ctx_len,
        int32_t n_embd, int32_t n_vocab, int32_t n_head, int32_t n_head_kv,
        int32_t n_ff, int32_t head_dim, float norm_eps, float rope_theta,
        bool has_output_norm,
        const std::vector<float> & tok_embd_data,
        const std::vector<float> & output_data,
        const std::vector<float> & output_norm_data,
        float grad_clip,
        bool causal_block, bool zero_future_embs,
        std::mt19937 & rng) {

#ifdef GGML_USE_CUDA
    gs.backend_gpu = ggml_backend_cuda_init(gpu_id);
#else
    gs.backend_gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
#endif
    if (!gs.backend_gpu) {
        fprintf(stderr, "error: failed to create GPU backend for device %d\n", gpu_id);
        return false;
    }
    fprintf(stderr, "GPU %d: %s\n", gpu_id, ggml_backend_name(gs.backend_gpu));

    ggml_backend_t backend = gs.backend_gpu;

    // Static tensors: FC + output_norm + hidden_norm + n_decoder_layers*11 + 3 frozen + 1 input + 1 optional causal_mask + 2 position tensors
    const int n_trainable = 3 + n_decoder_layers * 11;  // +1 hidden_norm, +2/layer for q_norm/k_norm
    const int n_static_tensors = n_trainable + 7;
    struct ggml_init_params ctx_static_params = {
        /*.mem_size   =*/ (size_t)(n_static_tensors + 8) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    gs.ctx_static = ggml_init(ctx_static_params);

    // Frozen weights
    gs.t_tok_embd = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(gs.t_tok_embd, "tok_embd");
    gs.t_output = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(gs.t_output, "output");
    if (has_output_norm) {
        gs.t_output_norm = ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_F32, n_embd);
        ggml_set_name(gs.t_output_norm, "output_norm");
    }

    // Trainable weights
    gs.fc_w = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, feat_dim, n_embd);
    ggml_set_name(gs.fc_w, "fc_w");
    ggml_set_param(gs.fc_w);

    gs.train_output_norm = ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_F32, n_embd);
    ggml_set_name(gs.train_output_norm, "train_output_norm");
    ggml_set_param(gs.train_output_norm);

    // v2: hidden_norm applied after FC projection (before per-layer KV materialization)
    gs.train_hidden_norm = ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_F32, n_embd);
    ggml_set_name(gs.train_hidden_norm, "train_hidden_norm");
    ggml_set_param(gs.train_hidden_norm);

    for (int i = 0; i < n_decoder_layers; i++) {
        char name[64];
        snprintf(name, sizeof(name), "l%d_attn_norm", i);
        gs.layers[i].attn_norm = ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_F32, n_embd);
        ggml_set_name(gs.layers[i].attn_norm, name); ggml_set_param(gs.layers[i].attn_norm);

        // Q/O use n_head * head_dim (may differ from n_embd when head_dim != n_embd/n_head)
        const int q_dim  = n_head * head_dim;      // e.g., 32 * 128 = 4096
        const int kv_dim = n_head_kv * head_dim;   // e.g., 4 * 128 = 512

        snprintf(name, sizeof(name), "l%d_attn_q", i);
        gs.layers[i].attn_q = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, q_dim);
        ggml_set_name(gs.layers[i].attn_q, name); ggml_set_param(gs.layers[i].attn_q);

        snprintf(name, sizeof(name), "l%d_attn_k", i);
        gs.layers[i].attn_k = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, kv_dim);
        ggml_set_name(gs.layers[i].attn_k, name); ggml_set_param(gs.layers[i].attn_k);

        snprintf(name, sizeof(name), "l%d_attn_v", i);
        gs.layers[i].attn_v = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, kv_dim);
        ggml_set_name(gs.layers[i].attn_v, name); ggml_set_param(gs.layers[i].attn_v);

        snprintf(name, sizeof(name), "l%d_attn_out", i);
        gs.layers[i].attn_out = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, q_dim, n_embd);
        ggml_set_name(gs.layers[i].attn_out, name); ggml_set_param(gs.layers[i].attn_out);

        // v2: per-head QK norm weights [head_dim]
        snprintf(name, sizeof(name), "l%d_q_norm", i);
        gs.layers[i].attn_q_norm = ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_F32, head_dim);
        ggml_set_name(gs.layers[i].attn_q_norm, name); ggml_set_param(gs.layers[i].attn_q_norm);
        snprintf(name, sizeof(name), "l%d_k_norm", i);
        gs.layers[i].attn_k_norm = ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_F32, head_dim);
        ggml_set_name(gs.layers[i].attn_k_norm, name); ggml_set_param(gs.layers[i].attn_k_norm);

        snprintf(name, sizeof(name), "l%d_ffn_norm", i);
        gs.layers[i].ffn_norm = ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_F32, n_embd);
        ggml_set_name(gs.layers[i].ffn_norm, name); ggml_set_param(gs.layers[i].ffn_norm);

        snprintf(name, sizeof(name), "l%d_ffn_gate", i);
        gs.layers[i].ffn_gate = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, n_ff);
        ggml_set_name(gs.layers[i].ffn_gate, name); ggml_set_param(gs.layers[i].ffn_gate);

        snprintf(name, sizeof(name), "l%d_ffn_up", i);
        gs.layers[i].ffn_up = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, n_ff);
        ggml_set_name(gs.layers[i].ffn_up, name); ggml_set_param(gs.layers[i].ffn_up);

        snprintf(name, sizeof(name), "l%d_ffn_down", i);
        gs.layers[i].ffn_down = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_ff, n_embd);
        ggml_set_name(gs.layers[i].ffn_down, name); ggml_set_param(gs.layers[i].ffn_down);
    }

    // Input tensor: [feat_dim * ctx_len + block_size, batch_size]
    const int32_t input_dim = feat_dim * ctx_len + block_size;
    gs.inputs = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, input_dim, batch_size);
    ggml_set_name(gs.inputs, "inputs");

    // Causal mask (optional, constant)
    if (causal_block) {
        const int32_t kv_len = ctx_len + block_size;
        gs.causal_mask = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, kv_len, block_size);
        ggml_set_name(gs.causal_mask, "causal_mask");
    }

    // Position tensors for RoPE (constant)
    // KV positions: [0, 1, ..., ctx_len-1, ctx_len, ..., ctx_len+block_size-1]
    gs.inp_pos_kv = ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_I32, ctx_len + block_size);
    ggml_set_name(gs.inp_pos_kv, "pos_kv");
    // Q positions: [ctx_len, ctx_len+1, ..., ctx_len+block_size-1]
    gs.inp_pos_q = ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_I32, block_size);
    ggml_set_name(gs.inp_pos_q, "pos_q");

    // Allocate on GPU
    gs.buf_static = ggml_backend_alloc_ctx_tensors(gs.ctx_static, backend);
    if (!gs.buf_static) {
        fprintf(stderr, "error: failed to allocate static tensors on GPU %d\n", gpu_id);
        return false;
    }

    // Set frozen weights
    ggml_backend_tensor_set(gs.t_tok_embd, tok_embd_data.data(), 0, tok_embd_data.size() * sizeof(float));
    ggml_backend_tensor_set(gs.t_output, output_data.data(), 0, output_data.size() * sizeof(float));
    if (gs.t_output_norm && !output_norm_data.empty()) {
        ggml_backend_tensor_set(gs.t_output_norm, output_norm_data.data(), 0, output_norm_data.size() * sizeof(float));
    }

    // Fill position IDs for RoPE
    // KV: [0, 1, ..., ctx_len-1, ctx_len, ..., ctx_len+block_size-1]
    // Q:  [ctx_len, ctx_len+1, ..., ctx_len+block_size-1]
    {
        std::vector<int32_t> kv_pos(ctx_len + block_size);
        for (int i = 0; i < ctx_len + block_size; i++) kv_pos[i] = i;
        ggml_backend_tensor_set(gs.inp_pos_kv, kv_pos.data(), 0, kv_pos.size() * sizeof(int32_t));

        std::vector<int32_t> q_pos(block_size);
        for (int i = 0; i < block_size; i++) q_pos[i] = ctx_len + i;
        ggml_backend_tensor_set(gs.inp_pos_q, q_pos.data(), 0, q_pos.size() * sizeof(int32_t));
    }

    // Fill causal mask (constant data)
    if (gs.causal_mask) {
        const int32_t kv_len = ctx_len + block_size;
        std::vector<float> mask_data((size_t)kv_len * block_size);
        for (int q_pos = 0; q_pos < block_size; q_pos++) {
            for (int kv_pos = 0; kv_pos < kv_len; kv_pos++) {
                // kv_pos 0..ctx_len-1 = context (always visible)
                // kv_pos ctx_len..ctx_len+block_size-1 = block positions 0..block_size-1
                // q_pos i can see all context + block positions 0..i
                float val = 0.0f;
                if (kv_pos >= ctx_len && kv_pos > ctx_len + q_pos) {
                    val = -INFINITY;
                }
                // Column-major: mask[kv_pos, q_pos] at index q_pos * kv_len + kv_pos
                mask_data[(size_t)q_pos * kv_len + kv_pos] = val;
            }
        }
        ggml_backend_tensor_set(gs.causal_mask, mask_data.data(), 0,
            mask_data.size() * sizeof(float));
    }

    // Initialize trainable weights
    init_weights_xavier(gs.fc_w, rng);
    init_weights_ones(gs.train_output_norm);
    init_weights_ones(gs.train_hidden_norm);
    for (int i = 0; i < n_decoder_layers; i++) {
        init_weights_ones(gs.layers[i].attn_norm);
        init_weights_xavier(gs.layers[i].attn_q, rng);
        init_weights_xavier(gs.layers[i].attn_k, rng);
        init_weights_xavier(gs.layers[i].attn_v, rng);
        init_weights_xavier(gs.layers[i].attn_out, rng);
        init_weights_ones(gs.layers[i].attn_q_norm);
        init_weights_ones(gs.layers[i].attn_k_norm);
        init_weights_ones(gs.layers[i].ffn_norm);
        init_weights_xavier(gs.layers[i].ffn_gate, rng);
        init_weights_xavier(gs.layers[i].ffn_up, rng);
        init_weights_xavier(gs.layers[i].ffn_down, rng);
    }

    // Build computation graph (same as single-GPU path)
    const size_t graph_size = (size_t)(16384 * n_decoder_layers);
    struct ggml_init_params ctx_compute_params = {
        /*.mem_size   =*/ graph_size * ggml_tensor_overhead() + 6 * ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    gs.ctx_compute = ggml_init(ctx_compute_params);

    // Extract features for ctx_len context tokens: [feat_dim * ctx_len, batch] → [feat_dim, ctx_len * batch]
    const int32_t feat_total = feat_dim * ctx_len;
    ggml_tensor * features_2d = ggml_view_2d(gs.ctx_compute, gs.inputs,
        feat_total, batch_size, input_dim * sizeof(float), 0);
    // Reshape to [feat_dim, ctx_len * batch] for FC projection
    ggml_tensor * features_flat = ggml_reshape_2d(gs.ctx_compute, features_2d, feat_dim, (int64_t)ctx_len * batch_size);
    ggml_tensor * fused = ggml_mul_mat(gs.ctx_compute, gs.fc_w, features_flat);
    // fused: [n_embd, ctx_len * batch_size]

    // v2: apply hidden_norm after FC projection (matches v2 inference materialization)
    fused = ggml_rms_norm(gs.ctx_compute, fused, norm_eps);
    fused = ggml_mul(gs.ctx_compute, fused, gs.train_hidden_norm);
    // fused: [n_embd, ctx_len * batch_size]

    // Build block token embeddings
    std::vector<ggml_tensor *> pos_embs;
    for (int p = 0; p < block_size; p++) {
        ggml_tensor * token_f = ggml_view_2d(gs.ctx_compute, gs.inputs,
            1, batch_size, input_dim * sizeof(float), (feat_total + p) * sizeof(float));
        ggml_tensor * token_ids_f = ggml_cont_1d(gs.ctx_compute, token_f, batch_size);
        ggml_tensor * token_ids = ggml_cast(gs.ctx_compute, token_ids_f, GGML_TYPE_I32);
        ggml_tensor * emb = ggml_get_rows(gs.ctx_compute, gs.t_tok_embd, token_ids);
        // zero-future-embs: zero out embeddings for positions 1+ (predict from features only)
        if (p > 0 && zero_future_embs) {
            emb = ggml_scale(gs.ctx_compute, emb, 0.0f);
        }
        pos_embs.push_back(emb);
    }

    ggml_tensor * block_embs = pos_embs[0];
    for (int p = 1; p < block_size; p++) {
        block_embs = ggml_concat(gs.ctx_compute, block_embs, pos_embs[p], 1);
    }

    // Context enters only through materialized KV per layer.
    ggml_tensor * x = block_embs;

    const float attn_scale = 1.0f / sqrtf((float)head_dim);

    for (int il = 0; il < n_decoder_layers; il++) {
        const auto & layer = gs.layers[il];

        // Pre-norm for block hidden states
        ggml_tensor * x_norm = ggml_rms_norm(gs.ctx_compute, x, norm_eps);
        x_norm = ggml_mul(gs.ctx_compute, x_norm, layer.attn_norm);

        // Context KV materialization: project fused through this layer's K/V weights
        // fused: [n_embd, ctx_len * batch_size]
        ggml_tensor * k_tgt = ggml_mul_mat(gs.ctx_compute, layer.attn_k, fused);
        ggml_tensor * v_tgt = ggml_mul_mat(gs.ctx_compute, layer.attn_v, fused);
        // k_tgt: [n_kv_dim, ctx_len * batch_size], v_tgt: same

        // Block Q/K/V from block hidden states
        ggml_tensor * q = ggml_mul_mat(gs.ctx_compute, layer.attn_q, x_norm);
        ggml_tensor * k_dft = ggml_mul_mat(gs.ctx_compute, layer.attn_k, x_norm);
        ggml_tensor * v_dft = ggml_mul_mat(gs.ctx_compute, layer.attn_v, x_norm);

        const int32_t n_kv_dim = head_dim * n_head_kv;
        const int32_t kv_len = ctx_len + block_size;

        // Apply per-head k_norm to context K
        // k_tgt: [n_kv_dim, ctx_len * batch] → [head_dim, n_head_kv, ctx_len * batch]
        {
            ggml_tensor * k_tgt_ph = ggml_reshape_3d(gs.ctx_compute, k_tgt, head_dim, n_head_kv, (int64_t)ctx_len * batch_size);
            k_tgt_ph = ggml_rms_norm(gs.ctx_compute, k_tgt_ph, norm_eps);
            k_tgt_ph = ggml_mul(gs.ctx_compute, k_tgt_ph, layer.attn_k_norm);
            k_tgt = ggml_reshape_2d(gs.ctx_compute, k_tgt_ph, n_kv_dim, (int64_t)ctx_len * batch_size);
        }
        // Apply k_norm to block K
        {
            ggml_tensor * k_dft_ph = ggml_reshape_3d(gs.ctx_compute, k_dft, head_dim, n_head_kv, (int64_t)block_size * batch_size);
            k_dft_ph = ggml_rms_norm(gs.ctx_compute, k_dft_ph, norm_eps);
            k_dft_ph = ggml_mul(gs.ctx_compute, k_dft_ph, layer.attn_k_norm);
            k_dft = ggml_reshape_2d(gs.ctx_compute, k_dft_ph, n_kv_dim, (int64_t)block_size * batch_size);
        }
        // Apply per-head q_norm to Q
        {
            ggml_tensor * q_ph = ggml_reshape_3d(gs.ctx_compute, q, head_dim, n_head, (int64_t)block_size * batch_size);
            q_ph = ggml_rms_norm(gs.ctx_compute, q_ph, norm_eps);
            q_ph = ggml_mul(gs.ctx_compute, q_ph, layer.attn_q_norm);
            q = ggml_reshape_2d(gs.ctx_compute, q_ph, (int64_t)n_head * head_dim, (int64_t)block_size * batch_size);
        }

        // Reshape for concat: context [n_kv_dim, ctx_len, batch], block [n_kv_dim, block_size, batch]
        ggml_tensor * k_tgt_3d = ggml_reshape_3d(gs.ctx_compute, k_tgt, n_kv_dim, ctx_len, batch_size);
        ggml_tensor * k_dft_3d = ggml_reshape_3d(gs.ctx_compute, k_dft, n_kv_dim, block_size, batch_size);
        ggml_tensor * k_cat = ggml_concat(gs.ctx_compute, k_tgt_3d, k_dft_3d, 1);

        ggml_tensor * v_tgt_3d = ggml_reshape_3d(gs.ctx_compute, v_tgt, n_kv_dim, ctx_len, batch_size);
        ggml_tensor * v_dft_3d = ggml_reshape_3d(gs.ctx_compute, v_dft, n_kv_dim, block_size, batch_size);
        ggml_tensor * v_cat = ggml_concat(gs.ctx_compute, v_tgt_3d, v_dft_3d, 1);

        // --- Apply RoPE to Q and K ---
        // Q: [n_head*head_dim, block_size * batch_size] -> [head_dim, n_head, block_size, batch_size]
        ggml_tensor * q_4d_rope = ggml_reshape_4d(gs.ctx_compute, q, head_dim, n_head, block_size, batch_size);
        q_4d_rope = ggml_rope_ext(gs.ctx_compute, q_4d_rope, gs.inp_pos_q, nullptr,
            head_dim, 0, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // K: k_cat is [n_kv_dim, kv_len, batch_size] -> [head_dim, n_head_kv, kv_len, batch_size]
        ggml_tensor * k_4d_rope = ggml_reshape_4d(gs.ctx_compute, k_cat, head_dim, n_head_kv, kv_len, batch_size);
        k_4d_rope = ggml_rope_ext(gs.ctx_compute, k_4d_rope, gs.inp_pos_kv, nullptr,
            head_dim, 0, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // Reshape back for attention computation
        ggml_tensor * q_3d = ggml_reshape_3d(gs.ctx_compute, q_4d_rope, n_head * head_dim, block_size, batch_size);
        k_cat = ggml_reshape_3d(gs.ctx_compute, k_4d_rope, n_kv_dim, kv_len, batch_size);

        ggml_tensor * attn_result;
        if (n_head_kv < n_head) {
            // GQA: pre-expand K/V from Hkv to H heads with the INTERLEAVED
            // pattern (h_q -> h_kv = h_q/r) to match inference.  The simpler
            // ggml_repeat(K_3d, [D, n_head, T, B]) used previously produces
            // the TILED pattern (h_q % Hkv) which silently disagrees with
            // llama-dflash.cpp's inference broadcast — same train/infer
            // mismatch that capped EAGLE3 at <10% accept (see eagle3-train
            // commit 6f3848a5d).  Fix: collapse T*B, insert size-1 dim before
            // Hkv, repeat that dim r times, reshape back to [D, n_head, T, B].
            const int rep = n_head / n_head_kv;
            ggml_tensor * k_3d = ggml_reshape_3d(gs.ctx_compute, k_cat, head_dim, n_head_kv, (int64_t) kv_len * batch_size);
            ggml_tensor * v_3d = ggml_reshape_3d(gs.ctx_compute, v_cat, head_dim, n_head_kv, (int64_t) kv_len * batch_size);
            ggml_tensor * k_4d_in = ggml_reshape_4d(gs.ctx_compute, k_3d, head_dim, 1, n_head_kv, (int64_t) kv_len * batch_size);
            ggml_tensor * v_4d_in = ggml_reshape_4d(gs.ctx_compute, v_3d, head_dim, 1, n_head_kv, (int64_t) kv_len * batch_size);
            ggml_tensor * k_rep_4d = ggml_repeat(gs.ctx_compute, k_4d_in,
                ggml_new_tensor_4d(gs.ctx_compute, GGML_TYPE_F32, head_dim, rep, n_head_kv, (int64_t) kv_len * batch_size));
            ggml_tensor * v_rep_4d = ggml_repeat(gs.ctx_compute, v_4d_in,
                ggml_new_tensor_4d(gs.ctx_compute, GGML_TYPE_F32, head_dim, rep, n_head_kv, (int64_t) kv_len * batch_size));
            ggml_tensor * k_rep = ggml_reshape_4d(gs.ctx_compute, k_rep_4d, head_dim, n_head, kv_len, batch_size);
            ggml_tensor * v_rep = ggml_reshape_4d(gs.ctx_compute, v_rep_4d, head_dim, n_head, kv_len, batch_size);
            ggml_tensor * q_4d_attn = ggml_reshape_4d(gs.ctx_compute, q_3d, head_dim, n_head, block_size, batch_size);

            q_4d_attn = ggml_cont(gs.ctx_compute, ggml_permute(gs.ctx_compute, q_4d_attn, 0, 2, 1, 3));
            k_rep = ggml_cont(gs.ctx_compute, ggml_permute(gs.ctx_compute, k_rep, 0, 2, 1, 3));
            v_rep = ggml_cont(gs.ctx_compute, ggml_permute(gs.ctx_compute, v_rep, 0, 2, 1, 3));

            q_4d_attn = ggml_reshape_3d(gs.ctx_compute, q_4d_attn, head_dim, block_size, (int64_t)n_head * batch_size);
            k_rep = ggml_reshape_3d(gs.ctx_compute, k_rep, head_dim, kv_len, (int64_t)n_head * batch_size);
            v_rep = ggml_reshape_3d(gs.ctx_compute, v_rep, head_dim, kv_len, (int64_t)n_head * batch_size);

            ggml_tensor * scores = ggml_mul_mat(gs.ctx_compute, k_rep, q_4d_attn);
            scores = ggml_scale(gs.ctx_compute, scores, attn_scale);
            // causal_block: add mask [kv_len, block_size] broadcasting over dim 2
            if (gs.causal_mask) {
                scores = ggml_add(gs.ctx_compute, scores, gs.causal_mask);
            }
            scores = ggml_soft_max(gs.ctx_compute, scores);

            ggml_tensor * v_t = ggml_cont(gs.ctx_compute, ggml_permute(gs.ctx_compute, v_rep, 1, 0, 2, 3));
            attn_result = ggml_mul_mat(gs.ctx_compute, v_t, scores);

            attn_result = ggml_reshape_4d(gs.ctx_compute, attn_result, head_dim, block_size, n_head, batch_size);
            attn_result = ggml_cont(gs.ctx_compute, ggml_permute(gs.ctx_compute, attn_result, 0, 2, 1, 3));
            attn_result = ggml_reshape_2d(gs.ctx_compute, attn_result, n_head * head_dim, (int64_t)block_size * batch_size);
        } else {
            ggml_tensor * scores = ggml_mul_mat(gs.ctx_compute, k_cat, q_3d);
            scores = ggml_scale(gs.ctx_compute, scores, attn_scale);
            // causal_block: add mask [kv_len, block_size] broadcasting over dim 2
            if (gs.causal_mask) {
                scores = ggml_add(gs.ctx_compute, scores, gs.causal_mask);
            }
            scores = ggml_soft_max(gs.ctx_compute, scores);
            ggml_tensor * v_3d_t = ggml_cont(gs.ctx_compute, ggml_permute(gs.ctx_compute, v_cat, 1, 0, 2, 3));
            attn_result = ggml_mul_mat(gs.ctx_compute, v_3d_t, scores);
            attn_result = ggml_reshape_2d(gs.ctx_compute, attn_result, n_head * head_dim, (int64_t)block_size * batch_size);
        }

        attn_result = ggml_mul_mat(gs.ctx_compute, layer.attn_out, attn_result);
        x = ggml_add(gs.ctx_compute, x, attn_result);

        ggml_tensor * x_ffn = ggml_rms_norm(gs.ctx_compute, x, norm_eps);
        x_ffn = ggml_mul(gs.ctx_compute, x_ffn, layer.ffn_norm);
        ggml_tensor * gate = ggml_silu(gs.ctx_compute, ggml_mul_mat(gs.ctx_compute, layer.ffn_gate, x_ffn));
        ggml_tensor * up = ggml_mul_mat(gs.ctx_compute, layer.ffn_up, x_ffn);
        gate = ggml_mul(gs.ctx_compute, gate, up);
        ggml_tensor * ffn_out = ggml_mul_mat(gs.ctx_compute, layer.ffn_down, gate);
        x = ggml_add(gs.ctx_compute, x, ffn_out);
    }

    ggml_tensor * x_normed = ggml_rms_norm(gs.ctx_compute, x, norm_eps);
    x_normed = ggml_mul(gs.ctx_compute, x_normed, gs.train_output_norm);
    gs.outputs = ggml_mul_mat(gs.ctx_compute, gs.t_output, x_normed);
    ggml_set_name(gs.outputs, "outputs");

    // Build graph
    gs.gf = ggml_new_graph_custom(gs.ctx_compute, graph_size, /*grads=*/ true);
    ggml_build_forward_expand(gs.gf, gs.outputs);

    // Create backend sched and optimizer
    std::vector<ggml_backend_t> backends = { backend };
    ggml_backend_t backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    backends.push_back(backend_cpu);

    gs.backend_sched = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), graph_size, false, true);

    ggml_opt_params opt_params = ggml_opt_default_params(gs.backend_sched, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period           = 1;
    opt_params.optimizer            = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    opt_params.max_grad_norm        = grad_clip;
    opt_params.force_non_chunked_ce = true;

    gs.opt_ctx = ggml_opt_init(opt_params);
    ggml_opt_set_reuse_graphs(gs.opt_ctx, true);
    gs.result = ggml_opt_result_init();

    if (!gs.opt_ctx) {
        fprintf(stderr, "error: failed to initialize optimizer on GPU %d\n", gpu_id);
        return false;
    }

    // Allocate batch buffers
    gs.batch_inputs.resize((int64_t)input_dim * batch_size);
    const int64_t n_labels = (int64_t)n_vocab * block_size * batch_size;
    gs.batch_labels.resize(n_labels, 0.0f);

    return true;
}

static void free_gpu_state(gpu_state & gs) {
    if (gs.result)       ggml_opt_result_free(gs.result);
    if (gs.opt_ctx)      ggml_opt_free(gs.opt_ctx);
    if (gs.backend_sched) ggml_backend_sched_free(gs.backend_sched);
    if (gs.ctx_compute)  ggml_free(gs.ctx_compute);
    if (gs.buf_static)   ggml_backend_buffer_free(gs.buf_static);
    if (gs.ctx_static)   ggml_free(gs.ctx_static);
    if (gs.backend_gpu)  ggml_backend_free(gs.backend_gpu);
}

static int train_multi_gpu(
        const train_params & params,
        training_data & data,
        target_model & tgt) {

    const int32_t n_gpu      = params.n_gpu;
    const int32_t batch_size = params.batch_size;
    const int32_t block_size = params.block_size;
    const int32_t n_decoder_layers = params.n_decoder_layers;
    const int32_t n_embd     = tgt.n_embd;
    const int32_t n_vocab    = tgt.n_vocab;
    const int32_t n_head     = tgt.n_head;
    const int32_t n_head_kv  = tgt.n_head_kv;
    const int32_t n_ff       = tgt.n_ff;
    const int32_t head_dim   = tgt.head_dim;
    const float   norm_eps   = tgt.norm_eps;
    const float   rope_theta = tgt.rope_theta;
    const int32_t ctx_len    = params.ctx_len;
    const int32_t n_embd_feat = (int32_t)data.header.n_embd;
    const int32_t feat_dim   = (int32_t)data.header.n_layers * n_embd_feat;
    const int32_t input_dim  = feat_dim * ctx_len + block_size;

    // Need ctx_len-1 preceding tokens + block_size+1 following tokens
    int64_t n_examples = (int64_t)(data.n_tokens - block_size - ctx_len);
    if (params.max_examples > 0 && n_examples > params.max_examples) {
        n_examples = params.max_examples;
    }
    int64_t n_train = (n_examples / batch_size) * batch_size;

    fprintf(stderr, "\n=== Multi-GPU data-parallel training (%d GPUs, ctx_len=%d) ===\n\n", n_gpu, ctx_len);

    // Initialize per-GPU state (same seed → same init weights)
    std::vector<gpu_state> gpus(n_gpu);
    for (int g = 0; g < n_gpu; g++) {
        std::mt19937 rng(params.seed);
        if (!init_gpu_state(gpus[g], g,
                            feat_dim, block_size, batch_size, n_decoder_layers, ctx_len,
                            n_embd, n_vocab, n_head, n_head_kv, n_ff, head_dim, norm_eps, rope_theta,
                            tgt.has_output_norm,
                            tgt.tok_embd_data, tgt.output_data, tgt.output_norm_data,
                            params.grad_clip, params.causal_block, params.zero_future_embs, rng)) {
            for (int j = 0; j <= g; j++) free_gpu_state(gpus[j]);
            return 1;
        }
        gpus[g].rng.seed(params.seed + 1000 * g);
    }

    tgt.tok_embd_data.clear();    tgt.tok_embd_data.shrink_to_fit();
    tgt.output_data.clear();      tgt.output_data.shrink_to_fit();
    tgt.output_norm_data.clear(); tgt.output_norm_data.shrink_to_fit();

    // Resume from checkpoint if requested (load on each GPU)
    if (!params.resume_path.empty()) {
        fprintf(stderr, "Resuming from checkpoint: %s\n", params.resume_path.c_str());
        for (int g = 0; g < n_gpu; g++) {
            if (!load_checkpoint_weights(params.resume_path.c_str(),
                                         gpus[g].fc_w, gpus[g].train_output_norm,
                                         gpus[g].layers, n_decoder_layers)) {
                fprintf(stderr, "warning: checkpoint loading failed for GPU %d\n", g);
            }
        }
    }

    // Collect trainable params
    const int n_params = 3 + n_decoder_layers * 11;  // FC + output_norm + hidden_norm + per-layer(9 + q_norm + k_norm)
    std::vector<std::vector<ggml_tensor *>> all_params(n_gpu);
    for (int g = 0; g < n_gpu; g++) {
        all_params[g] = gpus[g].params_list(n_decoder_layers);
    }

    // NCCL initialization
#ifdef DFLASH_USE_NCCL
    std::vector<ncclComm_t> nccl_comms(n_gpu);
    std::vector<cudaStream_t> nccl_streams(n_gpu);
    std::vector<int> gpu_devs(n_gpu);
    for (int g = 0; g < n_gpu; g++) gpu_devs[g] = g;

    bool use_nccl = (ncclCommInitAll(nccl_comms.data(), n_gpu, gpu_devs.data()) == ncclSuccess);
    if (use_nccl) {
        for (int g = 0; g < n_gpu; g++) {
            cudaSetDevice(g);
            cudaStreamCreate(&nccl_streams[g]);
        }
        for (int g = 0; g < n_gpu; g++) {
            gpus[g].adamw_states.resize(n_params);
            for (int p = 0; p < n_params; p++) {
                eagle3_adamw_init(&gpus[g].adamw_states[p],
                                  ggml_nelements(all_params[g][p]), g);
            }
        }
        fprintf(stderr, "NCCL + GPU AdamW enabled for %d GPUs\n", n_gpu);
    } else {
        fprintf(stderr, "warning: NCCL init failed, falling back to CPU gradient sync\n");
    }
#else
    const bool use_nccl = false;
#endif

    // CPU-side param copies + AdamW state (only needed without NCCL)
    std::vector<std::vector<float>> param_cpu(n_params);
    std::vector<std::vector<float>> grad_avg;
    std::vector<std::vector<float>> adam_m;
    std::vector<std::vector<float>> adam_v;
    std::vector<std::vector<std::vector<float>>> grad_per_gpu;

    if (!use_nccl) {
        grad_avg.resize(n_params);
        adam_m.resize(n_params);
        adam_v.resize(n_params);
        grad_per_gpu.resize(n_gpu);
        for (int g = 0; g < n_gpu; g++) {
            grad_per_gpu[g].resize(n_params);
            for (int p = 0; p < n_params; p++) {
                grad_per_gpu[g][p].resize(ggml_nelements(all_params[0][p]));
            }
        }
    }

    for (int p = 0; p < n_params; p++) {
        int64_t ne = ggml_nelements(all_params[0][p]);
        param_cpu[p].resize(ne);
        if (!use_nccl) {
            grad_avg[p].resize(ne);
            adam_m[p].resize(ne, 0.0f);
            adam_v[p].resize(ne, 0.0f);
        }
        ggml_backend_tensor_get(all_params[0][p], param_cpu[p].data(), 0, ne * sizeof(float));
    }

    // Validation split
    int64_t n_val = (int64_t)(n_train * params.val_split);
    n_val = (n_val / batch_size) * batch_size;
    int64_t n_train_actual = n_train - n_val;
    n_train_actual = (n_train_actual / batch_size) * batch_size;

    if (n_train_actual <= 0) {
        fprintf(stderr, "error: no training examples after validation split\n");
        for (int g = 0; g < n_gpu; g++) free_gpu_state(gpus[g]);
        return 1;
    }

    const int64_t examples_per_step = (int64_t)n_gpu * batch_size;
    int64_t n_steps_per_epoch = n_train_actual / examples_per_step;
    if (n_steps_per_epoch <= 0) {
        n_steps_per_epoch = n_train_actual / batch_size;
    }

    fprintf(stderr, "Train: %" PRId64 " examples, Val: %" PRId64 " examples\n", n_train_actual, n_val);
    fprintf(stderr, "Effective batch: %d (per GPU) x %d (GPUs) = %" PRId64 "\n",
            batch_size, n_gpu, examples_per_step);

    // LR schedule — scale by n_gpu (linear scaling rule)
    lr_opt lr_schedule;
    {
        int64_t total_steps = n_steps_per_epoch * params.n_epochs;
        // No LR scaling for multi-GPU — let the user set the right LR directly
        lr_schedule.lr0          = params.lr;
        lr_schedule.lr_min       = params.lr * params.lr_min_ratio;
        lr_schedule.wd           = params.weight_decay;
        lr_schedule.epochs       = (unsigned)params.n_epochs;
        lr_schedule.warmup_steps = (int)(total_steps * params.warmup_ratio);
        lr_schedule.total_steps  = (int)total_steps;
        lr_schedule.use_cosine   = true;
        lr_schedule.step         = 0;
        lr_schedule.epoch        = 0;
        lr_schedule.init();
    }

    float best_val_loss = FLT_MAX;
    int   patience_counter = 0;
    std::string best_output_path = params.output_path;
    {
        auto dot = best_output_path.rfind('.');
        if (dot != std::string::npos) {
            best_output_path.insert(dot, ".best");
        } else {
            best_output_path += ".best";
        }
    }

    std::vector<int64_t> indices(n_train);
    for (int64_t i = 0; i < n_train; i++) indices[i] = i;
    std::mt19937 rng(params.seed);
    int adam_iter = 1;

    const int64_t n_labels = (int64_t)n_vocab * block_size * batch_size;

    fprintf(stderr, "\nStarting multi-GPU DFlash training...\n");
    fprintf(stderr, "  lr_peak=%.2e (scaled by %d GPUs), lr_min=%.2e, warmup=%d steps, total=%d steps\n",
            lr_schedule.lr0, n_gpu, lr_schedule.lr_min, lr_schedule.warmup_steps, lr_schedule.total_steps);
    fprintf(stderr, "  block_size=%d, n_decoder_layers=%d, weight_decay=%.4f, grad_clip=%.1f, patience=%d, noise_prob=%.2f%s%s\n",
            block_size, n_decoder_layers, params.weight_decay, params.grad_clip, params.patience, params.noise_prob,
            params.causal_block ? ", causal_block" : "", params.zero_future_embs ? ", zero_future_embs" : "");

    const auto cleanup_training = [&]() {
#ifdef DFLASH_USE_NCCL
        if (use_nccl) {
            for (int g = 0; g < n_gpu; g++) {
                for (int p = 0; p < n_params; p++) {
                    eagle3_adamw_free(&gpus[g].adamw_states[p]);
                }
                cudaStreamDestroy(nccl_streams[g]);
                ncclCommDestroy(nccl_comms[g]);
            }
        }
#endif
        for (int g = 0; g < n_gpu; g++) free_gpu_state(gpus[g]);
    };

    int64_t t_total_start = ggml_time_us();

    for (int epoch = 0; epoch < params.n_epochs; epoch++) {
        int64_t t_epoch_start = ggml_time_us();
        lr_schedule.epoch = (unsigned)epoch;
        std::shuffle(indices.begin(), indices.begin() + n_train_actual, rng);

        for (int g = 0; g < n_gpu; g++) {
            ggml_opt_result_reset(gpus[g].result);
            ggml_opt_reset(gpus[g].opt_ctx, false);
        }

        double running_loss = 0.0;
        int64_t loss_count = 0;

        for (int64_t istep = 0; istep < n_steps_per_epoch; istep++) {
            // Curriculum noise_prob: linear anneal from start → end across all
            // epoch*step training steps.  Disabled when noise_prob_start < 0.
            float cur_noise_prob = params.noise_prob;
            if (params.noise_prob_start >= 0.0f) {
                int64_t total_train_steps = std::max((int64_t)1, n_steps_per_epoch * (int64_t) params.n_epochs);
                int64_t global_step = (int64_t) epoch * n_steps_per_epoch + istep;
                float t = (float) global_step / (float) std::max((int64_t)1, total_train_steps - 1);
                if (t > 1.0f) { t = 1.0f; }
                cur_noise_prob = params.noise_prob_start + (params.noise_prob - params.noise_prob_start) * t;
            }

            // 1. Fill per-GPU input data in parallel
            {
                std::vector<std::thread> fill_threads;
                fill_threads.reserve(n_gpu);
                for (int g = 0; g < n_gpu; g++) {
                    fill_threads.emplace_back([&, g]() {
                        for (int64_t pos : gpus[g].label_set_positions) {
                            gpus[g].batch_labels[pos] = 0.0f;
                        }
                        gpus[g].label_set_positions.clear();

                        std::uniform_real_distribution<float> noise_dist(0.0f, 1.0f);

                        for (int32_t b = 0; b < batch_size; b++) {
                            int64_t global_idx = istep * examples_per_step + g * batch_size + b;
                            if (global_idx >= n_train_actual) global_idx = global_idx % n_train_actual;
                            int64_t idx = indices[global_idx];
                            // idx is offset into the usable range; actual feature index needs ctx_len-1 preceding tokens
                            int64_t feat_idx = idx + ctx_len - 1;  // the "anchor" position

                            // Copy ctx_len consecutive feature vectors: features[(feat_idx-ctx_len+1)..feat_idx]
                            // = features[idx..idx+ctx_len-1], each feat_dim floats
                            memcpy(&gpus[g].batch_inputs[(int64_t)b * input_dim],
                                   &data.features[idx * feat_dim], (int64_t)feat_dim * ctx_len * sizeof(float));

                            // Noise injection: positions 1+ get replaced with mask_token at cur_noise_prob rate
                            const int32_t noise_token = params.mask_token_id;
                            const int32_t feat_total_dim = feat_dim * ctx_len;
                            for (int p = 0; p < block_size; p++) {
                                int32_t token = data.tokens[feat_idx + p + 1];
                                if (p > 0 && cur_noise_prob > 0.0f && noise_dist(gpus[g].rng) < cur_noise_prob) {
                                    token = noise_token;
                                }
                                gpus[g].batch_inputs[(int64_t)b * input_dim + feat_total_dim + p] = (float)token;
                            }
                            for (int p = 0; p < block_size; p++) {
                                int32_t target = data.tokens[feat_idx + p + 2];
                                if (target >= 0 && target < n_vocab) {
                                    int64_t label_pos = (int64_t)(p * batch_size + b) * n_vocab + target;
                                    // v2: Position-weighted loss per the paper: w_k = exp(-(k-1)/gamma)
                                    // Lower gamma → sharper weighting on early block positions (spec-dec
                                    // accept rate is dominated by first-position correctness).
                                    float w = expf(-(float)p / params.pos_weight_gamma);
                                    gpus[g].batch_labels[label_pos] = w;
                                    gpus[g].label_set_positions.push_back(label_pos);
                                }
                            }
                        }
                    });
                }
                for (auto & t : fill_threads) t.join();
            }

            // 2. Parallel forward+backward on all GPUs
            float total_loss = 0.0f;
            {
                std::vector<std::thread> threads;
                std::vector<float> gpu_losses(n_gpu, 0.0f);
                threads.reserve(n_gpu);
                for (int g = 0; g < n_gpu; g++) {
                    threads.emplace_back([&, g]() {
                        ggml_backend_tensor_set(gpus[g].inputs, gpus[g].batch_inputs.data(), 0,
                                                gpus[g].batch_inputs.size() * sizeof(float));
                        ggml_opt_prepare_alloc(gpus[g].opt_ctx, gpus[g].ctx_compute, gpus[g].gf,
                                               gpus[g].inputs, gpus[g].outputs);
                        ggml_opt_alloc(gpus[g].opt_ctx, true);

                        ggml_tensor * labels = ggml_opt_labels(gpus[g].opt_ctx);
                        if (labels) {
                            ggml_backend_tensor_set(labels, gpus[g].batch_labels.data(), 0,
                                                    n_labels * sizeof(float));
                        }
                        ggml_opt_eval(gpus[g].opt_ctx, gpus[g].result);
                        if (ggml_opt_last_compute_status(gpus[g].opt_ctx) != GGML_STATUS_SUCCESS) {
                            return;
                        }
                        gpu_losses[g] = ggml_opt_result_loss_last(gpus[g].result);
                    });
                }
                for (auto & t : threads) { t.join(); }
                for (int g = 0; g < n_gpu; g++) {
                    if (ggml_opt_last_compute_status(gpus[g].opt_ctx) != GGML_STATUS_SUCCESS) {
                        fprintf(stderr, "error: optimizer compute failed on GPU %d (%d)\n",
                                g, (int) ggml_opt_last_compute_status(gpus[g].opt_ctx));
                        cleanup_training();
                        return 1;
                    }
                }
                for (int g = 0; g < n_gpu; g++) { total_loss += gpu_losses[g]; }
            }

            // Apply step-level schedule (warmup + cosine) on top of epoch-level LR
            float lr = lr_schedule.get_lr();
            if (lr_schedule.warmup_steps > 0 && lr_schedule.step < lr_schedule.warmup_steps) {
                lr *= (float)(lr_schedule.step + 1) / (float)lr_schedule.warmup_steps;
            } else if (lr_schedule.use_cosine && lr_schedule.total_steps > lr_schedule.warmup_steps) {
                int decay_step  = lr_schedule.step - lr_schedule.warmup_steps;
                int decay_total = lr_schedule.total_steps - lr_schedule.warmup_steps;
                if (decay_step >= 0 && decay_step < decay_total) {
                    float lr_floor = lr_schedule.lr_min > 0 ? lr_schedule.lr_min : lr * 0.1f;
                    float progress = (float)decay_step / (float)decay_total;
                    lr = lr_floor + 0.5f * (lr - lr_floor) * (1.0f + cosf((float)M_PI * progress));
                }
            }
            lr_schedule.step++;

            // 3. Gradient sync + optimizer step
#ifdef DFLASH_USE_NCCL
            if (use_nccl) {
                ncclGroupStart();
                for (int g = 0; g < n_gpu; g++) {
                    cudaSetDevice(g);
                    for (int p = 0; p < n_params; p++) {
                        ggml_tensor * grad = ggml_opt_grad_acc(gpus[g].opt_ctx, all_params[g][p]);
                        if (!grad) continue;
                        ncclAllReduce(grad->data, grad->data, ggml_nelements(grad),
                                     ncclFloat32, ncclAvg, nccl_comms[g], nccl_streams[g]);
                    }
                }
                ncclGroupEnd();
                for (int g = 0; g < n_gpu; g++) {
                    cudaSetDevice(g);
                    cudaStreamSynchronize(nccl_streams[g]);
                }

                for (int g = 0; g < n_gpu; g++) {
                    cudaSetDevice(g);
                    for (int p = 0; p < n_params; p++) {
                        ggml_tensor * grad = ggml_opt_grad_acc(gpus[g].opt_ctx, all_params[g][p]);
                        if (!grad) continue;
                        eagle3_adamw_step(&gpus[g].adamw_states[p],
                                         (float *)all_params[g][p]->data, (float *)grad->data,
                                         lr, 0.9f, 0.999f, 1e-8f, params.weight_decay,
                                         2.0f, adam_iter, nccl_streams[g]);
                    }
                }
                for (int g = 0; g < n_gpu; g++) {
                    cudaSetDevice(g);
                    cudaStreamSynchronize(nccl_streams[g]);
                }
                adam_iter++;

                for (int g = 0; g < n_gpu; g++) {
                    ggml_opt_reset(gpus[g].opt_ctx, false);
                }
            } else
#endif
            {
                // CPU fallback: read grads, average, AdamW, broadcast
                {
                    std::vector<std::thread> sync_threads;
                    sync_threads.reserve(n_gpu);
                    for (int g = 0; g < n_gpu; g++) {
                        sync_threads.emplace_back([&, g]() {
                            for (int p = 0; p < n_params; p++) {
                                ggml_tensor * grad = ggml_opt_grad_acc(gpus[g].opt_ctx, all_params[g][p]);
                                if (grad) {
                                    ggml_backend_tensor_get(grad, grad_per_gpu[g][p].data(), 0,
                                                            ggml_nelements(all_params[g][p]) * sizeof(float));
                                }
                            }
                        });
                    }
                    for (auto & t : sync_threads) t.join();
                }

                // Average gradients
                {
                    std::vector<std::thread> avg_threads;
                    avg_threads.reserve(n_params);
                    for (int p = 0; p < n_params; p++) {
                        avg_threads.emplace_back([&, p]() {
                            const int64_t ne = ggml_nelements(all_params[0][p]);
                            const float scale = 2.0f / (float)n_gpu;
                            memcpy(grad_avg[p].data(), grad_per_gpu[0][p].data(), ne * sizeof(float));
                            for (int g = 1; g < n_gpu; g++) {
                                for (int64_t i = 0; i < ne; i++) {
                                    grad_avg[p][i] += grad_per_gpu[g][p][i];
                                }
                            }
                            for (int64_t i = 0; i < ne; i++) {
                                grad_avg[p][i] *= scale;
                            }
                        });
                    }
                    for (auto & t : avg_threads) t.join();
                }

                // CPU AdamW
                {
                    std::vector<std::thread> adamw_threads;
                    adamw_threads.reserve(n_params);
                    for (int p = 0; p < n_params; p++) {
                        adamw_threads.emplace_back([&, p]() {
                            const int64_t ne = ggml_nelements(all_params[0][p]);
                            adamw_step_cpu(param_cpu[p].data(), grad_avg[p].data(),
                                           adam_m[p].data(), adam_v[p].data(),
                                           ne, lr, 0.9f, 0.999f, 1e-8f, params.weight_decay, adam_iter);
                        });
                    }
                    for (auto & t : adamw_threads) t.join();
                }
                adam_iter++;

                // Broadcast to all GPUs
                {
                    std::vector<std::thread> bcast_threads;
                    bcast_threads.reserve(n_gpu);
                    for (int g = 0; g < n_gpu; g++) {
                        bcast_threads.emplace_back([&, g]() {
                            for (int p = 0; p < n_params; p++) {
                                const size_t nbytes = ggml_nelements(all_params[0][p]) * sizeof(float);
                                ggml_backend_tensor_set(all_params[g][p], param_cpu[p].data(), 0, nbytes);
                            }
                        });
                    }
                    for (auto & t : bcast_threads) t.join();
                }

                for (int g = 0; g < n_gpu; g++) {
                    ggml_opt_reset(gpus[g].opt_ctx, false);
                }
            }

            float avg_batch_loss = total_loss * 2.0f / (float)n_gpu;
            running_loss += (double)avg_batch_loss;
            loss_count++;

            if ((istep + 1) % 10 == 0 || istep == n_steps_per_epoch - 1) {
                double avg_loss = running_loss / (double)loss_count;
                double elapsed = (double)(ggml_time_us() - t_epoch_start) / 1e6;
                double ex_per_sec = (double)((istep + 1) * examples_per_step) / elapsed;
                fprintf(stderr, "\r  epoch %d/%d  step %" PRId64 "/%" PRId64
                        "  loss=%.4f  lr=%.2e  noise=%.2f  %.0f ex/s",
                        epoch + 1, params.n_epochs, istep + 1, n_steps_per_epoch,
                        avg_loss, lr, cur_noise_prob, ex_per_sec);
            }
            // Mid-epoch checkpoint every save_every steps
            if (params.save_every > 0 && (istep + 1) % params.save_every == 0 && istep + 1 < n_steps_per_epoch) {
                std::string mid_path = params.output_path;
                auto dot_mid = mid_path.rfind('.');
                std::string mid_suffix = ".step" + std::to_string(istep + 1);
                if (dot_mid != std::string::npos) {
                    mid_path.insert(dot_mid, mid_suffix);
                } else {
                    mid_path += mid_suffix;
                }
                fprintf(stderr, "\n  saving mid-epoch checkpoint to %s\n", mid_path.c_str());
                save_dflash_gguf(
                    mid_path.c_str(),
                    data.header.layer_indices, (int)data.header.n_layers,
                    n_embd, n_head, n_head_kv, n_ff, norm_eps, rope_theta,
                    n_decoder_layers, block_size, ctx_len, params.noise_prob,
                    params.causal_block, params.zero_future_embs,
                    params.mask_token_id,
                    gpus[0].fc_w, gpus[0].train_output_norm, gpus[0].train_hidden_norm, gpus[0].layers);
                prune_old_checkpoints(params.output_path, params.keep_last);
            }
        }
        fprintf(stderr, "\n");

        // Save epoch checkpoint BEFORE validation (so weights are never lost to slow val)
        {
            std::string epoch_path = params.output_path;
            auto dot = epoch_path.rfind('.');
            std::string suffix = ".epoch" + std::to_string(epoch + 1);
            if (dot != std::string::npos) {
                epoch_path.insert(dot, suffix);
            } else {
                epoch_path += suffix;
            }
            fprintf(stderr, "  saving epoch %d checkpoint to %s\n", epoch + 1, epoch_path.c_str());
            save_dflash_gguf(
                epoch_path.c_str(),
                data.header.layer_indices, (int)data.header.n_layers,
                n_embd, n_head, n_head_kv, n_ff, norm_eps, rope_theta,
                n_decoder_layers, block_size, ctx_len, params.noise_prob,
                params.causal_block, params.zero_future_embs,
                params.mask_token_id,
                gpus[0].fc_w, gpus[0].train_output_norm, gpus[0].train_hidden_norm, gpus[0].layers);
        }

        // Validation (GPU 0 only, capped to max 1000 batches for speed)
        if (n_val > 0) {
            int64_t n_val_batches = n_val / batch_size;
            const int64_t max_val_batches = 100;
            if (n_val_batches > max_val_batches) {
                fprintf(stderr, "  validation: sampling %d of %" PRId64 " batches\n",
                        (int)max_val_batches, n_val_batches);
                n_val_batches = max_val_batches;
            }
            double val_loss = 0.0;
            int64_t val_count = 0;

            ggml_opt_result_t result_val = ggml_opt_result_init();

            // Prepare graph allocation once before the val loop (not per-batch)
            ggml_opt_prepare_alloc(gpus[0].opt_ctx, gpus[0].ctx_compute, gpus[0].gf,
                                   gpus[0].inputs, gpus[0].outputs);
            ggml_opt_alloc(gpus[0].opt_ctx, false);

            for (int64_t ibatch = 0; ibatch < n_val_batches; ibatch++) {
                for (int64_t pos : gpus[0].label_set_positions) {
                    gpus[0].batch_labels[pos] = 0.0f;
                }
                gpus[0].label_set_positions.clear();

                // Use deterministic RNG for validation noise (reproducible)
                std::mt19937 val_rng(params.seed + 999999 + ibatch);
                std::uniform_real_distribution<float> val_noise_dist(0.0f, 1.0f);

                for (int32_t b = 0; b < batch_size; b++) {
                    int64_t idx = indices[n_train_actual + ibatch * batch_size + b];
                    int64_t feat_idx = idx + ctx_len - 1;
                    memcpy(&gpus[0].batch_inputs[(int64_t)b * input_dim],
                           &data.features[idx * feat_dim], (int64_t)feat_dim * ctx_len * sizeof(float));

                    const int32_t noise_token = params.mask_token_id;  // mask, NOT id_last
                    const int32_t feat_total_dim = feat_dim * ctx_len;
                    for (int p = 0; p < block_size; p++) {
                        int32_t token = data.tokens[feat_idx + p + 1];
                        if (p > 0 && params.noise_prob > 0.0f && val_noise_dist(val_rng) < params.noise_prob) {
                            token = noise_token;
                        }
                        gpus[0].batch_inputs[(int64_t)b * input_dim + feat_total_dim + p] = (float)token;
                    }
                    for (int p = 0; p < block_size; p++) {
                        int32_t target = data.tokens[feat_idx + p + 2];
                        if (target >= 0 && target < n_vocab) {
                            int64_t label_pos = (int64_t)(p * batch_size + b) * n_vocab + target;
                            gpus[0].batch_labels[label_pos] = 1.0f;
                            gpus[0].label_set_positions.push_back(label_pos);
                        }
                    }
                }

                ggml_backend_tensor_set(gpus[0].inputs, gpus[0].batch_inputs.data(), 0,
                                        gpus[0].batch_inputs.size() * sizeof(float));

                ggml_tensor * labels = ggml_opt_labels(gpus[0].opt_ctx);
                if (labels) {
                    ggml_backend_tensor_set(labels, gpus[0].batch_labels.data(), 0,
                                            n_labels * sizeof(float));
                }
                ggml_opt_eval(gpus[0].opt_ctx, result_val);
                if (ggml_opt_last_compute_status(gpus[0].opt_ctx) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "error: validation compute failed (%d)\n",
                            (int) ggml_opt_last_compute_status(gpus[0].opt_ctx));
                    ggml_opt_result_free(result_val);
                    cleanup_training();
                    return 1;
                }

                float batch_loss = ggml_opt_result_loss_last(result_val) * 2.0f;
                val_loss += (double)batch_loss;
                val_count++;
            }

            if (val_count > 0) {
                double avg_val_loss = val_loss / (double)val_count;
                fprintf(stderr, "  val_loss=%.4f  lr=%.2e\n", avg_val_loss, lr_schedule.get_lr());

                if ((float)avg_val_loss < best_val_loss) {
                    best_val_loss = (float)avg_val_loss;
                    patience_counter = 0;
                    fprintf(stderr, "  new best val_loss=%.4f, saving to %s\n",
                            best_val_loss, best_output_path.c_str());
                    save_dflash_gguf(
                        best_output_path.c_str(),
                        data.header.layer_indices, (int)data.header.n_layers,
                        n_embd, n_head, n_head_kv, n_ff, norm_eps, rope_theta,
                        n_decoder_layers, block_size, ctx_len, params.noise_prob,
                        params.causal_block, params.zero_future_embs,
                        params.mask_token_id,
                        gpus[0].fc_w, gpus[0].train_output_norm, gpus[0].train_hidden_norm, gpus[0].layers);
                } else {
                    patience_counter++;
                    fprintf(stderr, "  no improvement (%d/%d patience)\n",
                            patience_counter, params.patience);
                    if (patience_counter >= params.patience) {
                        fprintf(stderr, "  early stopping triggered\n");
                        break;
                    }
                }
            }

            ggml_opt_result_free(result_val);
            ggml_opt_reset(gpus[0].opt_ctx, false);
        }

        double epoch_time = (double)(ggml_time_us() - t_epoch_start) / 1e6;
        fprintf(stderr, "  epoch %d complete in %.1fs\n", epoch + 1, epoch_time);
    }

    double total_time = (double)(ggml_time_us() - t_total_start) / 1e6;
    fprintf(stderr, "\nTraining complete in %.1fs\n", total_time);

    // Export final model
    bool saved = save_dflash_gguf(
        params.output_path.c_str(),
        data.header.layer_indices, (int)data.header.n_layers,
        n_embd, n_head, n_head_kv, n_ff, norm_eps, rope_theta,
        n_decoder_layers, block_size, ctx_len, params.noise_prob,
        params.causal_block, params.zero_future_embs,
        params.mask_token_id,
        gpus[0].fc_w, gpus[0].train_output_norm, gpus[0].train_hidden_norm, gpus[0].layers);

    cleanup_training();

    return saved ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    train_params params;
    if (!parse_args(argc, argv, params)) {
        return 1;
    }

    if (params.n_threads <= 0) {
        params.n_threads = std::max(1, (int)std::thread::hardware_concurrency() / 2);
    }

    // -----------------------------------------------------------------------
    // 1. Load training data
    // -----------------------------------------------------------------------
    training_data data;
    if (!load_training_data(params.features_path, params.tokens_path, data)) {
        return 1;
    }

    const int32_t block_size = params.block_size;
    const int32_t n_decoder_layers = params.n_decoder_layers;
    const int32_t ctx_len = params.ctx_len;

    // DFlash block-parallel: features at position S, predict tokens S+1..S+block_size
    // Need: idx + ctx_len - 1 + block_size + 1 < n_tokens
    if (data.n_tokens < (uint64_t)(block_size + ctx_len + 1)) {
        fprintf(stderr, "error: need at least %d tokens for block_size=%d ctx_len=%d training\n",
                block_size + ctx_len + 1, block_size, ctx_len);
        return 1;
    }

    int64_t n_examples = (int64_t)(data.n_tokens - block_size - ctx_len);
    if (params.max_examples > 0 && n_examples > params.max_examples) {
        n_examples = params.max_examples;
    }
    const int32_t n_embd_feat = (int32_t)data.header.n_embd;
    const int32_t feat_dim = (int32_t)data.header.n_layers * n_embd_feat;

    fprintf(stderr, "Training examples: %" PRId64 " (block_size=%d, n_decoder_layers=%d, feat_dim=%d, ctx_len=%d)\n",
            n_examples, block_size, n_decoder_layers, feat_dim, ctx_len);

    // -----------------------------------------------------------------------
    // 2. Load target model weights from GGUF
    // -----------------------------------------------------------------------
    target_model tgt;
    if (!load_target_model(params.model_path, tgt, params)) {
        return 1;
    }

    // Apply architecture overrides for DFlash head (MoE models need this)
    if (params.override_n_head > 0)     { tgt.n_head    = params.override_n_head; }
    if (params.override_n_head_kv > 0)  { tgt.n_head_kv = params.override_n_head_kv; }
    if (params.override_n_ff > 0)       { tgt.n_ff      = params.override_n_ff; }
    if (params.override_rope_theta > 0) { tgt.rope_theta = params.override_rope_theta; }
    if (params.override_head_dim > 0)  { tgt.head_dim = params.override_head_dim; }
    else                               { tgt.head_dim = tgt.n_embd / tgt.n_head; }

    const int32_t n_embd    = tgt.n_embd;
    const int32_t n_head    = tgt.n_head;
    const int32_t n_head_kv = tgt.n_head_kv;
    const int32_t n_ff      = tgt.n_ff;
    const int32_t n_vocab   = tgt.n_vocab;
    const int32_t head_dim  = tgt.head_dim;
    const float   norm_eps  = tgt.norm_eps;
    const float   rope_theta = tgt.rope_theta;

    if (n_embd != n_embd_feat) {
        fprintf(stderr, "error: model n_embd=%d does not match features n_embd=%d\n",
                n_embd, n_embd_feat);
        return 1;
    }

    // -----------------------------------------------------------------------
    // Multi-GPU dispatch
    // -----------------------------------------------------------------------
    if (params.n_gpu != 1) {
        int n_gpu = params.n_gpu;
        if (n_gpu == 0) {
            // Auto-detect: count available CUDA devices
#ifdef GGML_USE_CUDA
            n_gpu = 0;
            for (int i = 0; i < 16; i++) {
                ggml_backend_t probe = ggml_backend_cuda_init(i);
                if (probe) {
                    n_gpu++;
                    ggml_backend_free(probe);
                } else {
                    break;
                }
            }
#else
            n_gpu = 1;
#endif
            if (n_gpu < 2) {
                fprintf(stderr, "Auto-detected %d GPU(s), falling through to single-GPU path\n", n_gpu);
            } else {
                fprintf(stderr, "Auto-detected %d GPUs\n", n_gpu);
            }
        }

        if (n_gpu >= 2) {
            train_params mp = params;
            mp.n_gpu = n_gpu;
            return train_multi_gpu(mp, data, tgt);
        }
    }

    // -----------------------------------------------------------------------
    // 3. Create backend and allocate tensors (single-GPU path)
    // -----------------------------------------------------------------------
    const int32_t batch_size = params.batch_size;

    int64_t n_train = n_examples;
    n_train = (n_train / batch_size) * batch_size;
    if (n_train == 0) {
        fprintf(stderr, "error: not enough examples for batch_size=%d\n", batch_size);
        return 1;
    }

    fprintf(stderr, "Using %" PRId64 " examples (batch_size=%d)\n", n_train, batch_size);

    ggml_backend_t backend_gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    ggml_backend_t backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend_cpu) {
        fprintf(stderr, "error: failed to create CPU backend\n");
        return 1;
    }

    {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto set_threads_fn = (ggml_backend_set_n_threads_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (set_threads_fn) {
            set_threads_fn(backend_cpu, params.n_threads);
        }
    }

    std::vector<ggml_backend_t> backends;
    if (backend_gpu) {
        backends.push_back(backend_gpu);
        fprintf(stderr, "Using GPU backend: %s\n", ggml_backend_name(backend_gpu));
    }
    backends.push_back(backend_cpu);
    fprintf(stderr, "Using CPU backend: %s\n", ggml_backend_name(backend_cpu));

    ggml_backend_t backend = backends[0];

    // Static tensors: 1 FC + n_decoder_layers * 9 (attn weights) + 1 output_norm
    //                 + 3 frozen (tok_embd, output, output_norm) + 1 inputs + 1 optional causal_mask + 2 position tensors
    const int n_trainable = 3 + n_decoder_layers * 11;  // FC + output_norm + hidden_norm + per-layer(9 + q_norm + k_norm)
    const int n_static_tensors = n_trainable + 7;
    struct ggml_init_params ctx_static_params = {
        /*.mem_size   =*/ (size_t)(n_static_tensors + 8) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_static = ggml_init(ctx_static_params);

    // --- Frozen target weights ---
    ggml_tensor * t_tok_embd = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(t_tok_embd, "tok_embd");

    ggml_tensor * t_output = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(t_output, "output");

    ggml_tensor * t_output_norm = nullptr;
    if (tgt.has_output_norm) {
        t_output_norm = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, n_embd);
        ggml_set_name(t_output_norm, "output_norm");
    }

    // --- Trainable DFlash weights ---

    // FC fusion: [feat_dim, n_embd]
    ggml_tensor * fc_w = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, feat_dim, n_embd);
    ggml_set_name(fc_w, "fc_w");
    ggml_set_param(fc_w);

    // Optional trainable output norm
    ggml_tensor * train_output_norm = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, n_embd);
    ggml_set_name(train_output_norm, "train_output_norm");
    ggml_set_param(train_output_norm);

    // v2: hidden norm applied after FC (before per-layer KV materialization)
    ggml_tensor * train_hidden_norm = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, n_embd);
    ggml_set_name(train_hidden_norm, "train_hidden_norm");
    ggml_set_param(train_hidden_norm);

    // Per-layer decoder weights
    dflash_layer_tensors layers[DFLASH_MAX_LAYERS];
    for (int i = 0; i < n_decoder_layers; i++) {
        char name[64];

        snprintf(name, sizeof(name), "l%d_attn_norm", i);
        layers[i].attn_norm = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, n_embd);
        ggml_set_name(layers[i].attn_norm, name);
        ggml_set_param(layers[i].attn_norm);

        snprintf(name, sizeof(name), "l%d_attn_q", i);
        layers[i].attn_q = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_embd);
        ggml_set_name(layers[i].attn_q, name);
        ggml_set_param(layers[i].attn_q);

        snprintf(name, sizeof(name), "l%d_attn_k", i);
        layers[i].attn_k = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, head_dim * n_head_kv);
        ggml_set_name(layers[i].attn_k, name);
        ggml_set_param(layers[i].attn_k);

        snprintf(name, sizeof(name), "l%d_attn_v", i);
        layers[i].attn_v = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, head_dim * n_head_kv);
        ggml_set_name(layers[i].attn_v, name);
        ggml_set_param(layers[i].attn_v);

        snprintf(name, sizeof(name), "l%d_attn_out", i);
        layers[i].attn_out = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_embd);
        ggml_set_name(layers[i].attn_out, name);
        ggml_set_param(layers[i].attn_out);

        // v2: per-head QK norm
        snprintf(name, sizeof(name), "l%d_q_norm", i);
        layers[i].attn_q_norm = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, head_dim);
        ggml_set_name(layers[i].attn_q_norm, name);
        ggml_set_param(layers[i].attn_q_norm);
        snprintf(name, sizeof(name), "l%d_k_norm", i);
        layers[i].attn_k_norm = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, head_dim);
        ggml_set_name(layers[i].attn_k_norm, name);
        ggml_set_param(layers[i].attn_k_norm);

        snprintf(name, sizeof(name), "l%d_ffn_norm", i);
        layers[i].ffn_norm = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, n_embd);
        ggml_set_name(layers[i].ffn_norm, name);
        ggml_set_param(layers[i].ffn_norm);

        snprintf(name, sizeof(name), "l%d_ffn_gate", i);
        layers[i].ffn_gate = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_ff);
        ggml_set_name(layers[i].ffn_gate, name);
        ggml_set_param(layers[i].ffn_gate);

        snprintf(name, sizeof(name), "l%d_ffn_up", i);
        layers[i].ffn_up = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_ff);
        ggml_set_name(layers[i].ffn_up, name);
        ggml_set_param(layers[i].ffn_up);

        snprintf(name, sizeof(name), "l%d_ffn_down", i);
        layers[i].ffn_down = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_ff, n_embd);
        ggml_set_name(layers[i].ffn_down, name);
        ggml_set_param(layers[i].ffn_down);
    }

    // --- Input tensor ---
    // Packed: [feat_dim * ctx_len + block_size, batch_size]
    const int32_t input_dim = feat_dim * ctx_len + block_size;
    ggml_tensor * inputs = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, input_dim, batch_size);
    ggml_set_name(inputs, "inputs");

    // Causal mask (optional, constant)
    ggml_tensor * causal_mask = nullptr;
    if (params.causal_block) {
        const int32_t kv_len_mask = ctx_len + block_size;
        causal_mask = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, kv_len_mask, block_size);
        ggml_set_name(causal_mask, "causal_mask");
    }

    // Position tensors for RoPE (constant)
    ggml_tensor * inp_pos_kv = ggml_new_tensor_1d(ctx_static, GGML_TYPE_I32, ctx_len + block_size);
    ggml_set_name(inp_pos_kv, "pos_kv");
    ggml_tensor * inp_pos_q = ggml_new_tensor_1d(ctx_static, GGML_TYPE_I32, block_size);
    ggml_set_name(inp_pos_q, "pos_q");

    // Allocate all static tensors
    ggml_backend_buffer_t buf_static = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    if (!buf_static) {
        fprintf(stderr, "error: failed to allocate static tensors\n");
        for (auto * b : backends) ggml_backend_free(b);
        ggml_free(ctx_static);
        return 1;
    }

    // Initialize frozen weights from target model
    ggml_backend_tensor_set(t_tok_embd, tgt.tok_embd_data.data(), 0,
                            tgt.tok_embd_data.size() * sizeof(float));
    ggml_backend_tensor_set(t_output, tgt.output_data.data(), 0,
                            tgt.output_data.size() * sizeof(float));
    if (t_output_norm && tgt.has_output_norm) {
        ggml_backend_tensor_set(t_output_norm, tgt.output_norm_data.data(), 0,
                                tgt.output_norm_data.size() * sizeof(float));
    }

    // Fill position IDs for RoPE
    // KV: [0, 1, ..., ctx_len-1, ctx_len, ..., ctx_len+block_size-1]
    // Q:  [ctx_len, ctx_len+1, ..., ctx_len+block_size-1]
    {
        std::vector<int32_t> kv_pos(ctx_len + block_size);
        for (int i = 0; i < ctx_len + block_size; i++) kv_pos[i] = i;
        ggml_backend_tensor_set(inp_pos_kv, kv_pos.data(), 0, kv_pos.size() * sizeof(int32_t));

        std::vector<int32_t> q_pos(block_size);
        for (int i = 0; i < block_size; i++) q_pos[i] = ctx_len + i;
        ggml_backend_tensor_set(inp_pos_q, q_pos.data(), 0, q_pos.size() * sizeof(int32_t));
    }

    // Fill causal mask (constant data)
    if (causal_mask) {
        const int32_t kv_len_mask = ctx_len + block_size;
        std::vector<float> mask_data((size_t)kv_len_mask * block_size);
        for (int q_pos = 0; q_pos < block_size; q_pos++) {
            for (int kv_pos = 0; kv_pos < kv_len_mask; kv_pos++) {
                float val = 0.0f;
                if (kv_pos >= ctx_len && kv_pos > ctx_len + q_pos) {
                    val = -INFINITY;
                }
                mask_data[(size_t)q_pos * kv_len_mask + kv_pos] = val;
            }
        }
        ggml_backend_tensor_set(causal_mask, mask_data.data(), 0,
            mask_data.size() * sizeof(float));
    }

    // Free loaded target data to save memory
    tgt.tok_embd_data.clear();    tgt.tok_embd_data.shrink_to_fit();
    tgt.output_data.clear();      tgt.output_data.shrink_to_fit();
    tgt.output_norm_data.clear(); tgt.output_norm_data.shrink_to_fit();

    // Initialize trainable weights
    std::mt19937 rng(params.seed);
    init_weights_xavier(fc_w, rng);
    init_weights_ones(train_output_norm);
    init_weights_ones(train_hidden_norm);
    for (int i = 0; i < n_decoder_layers; i++) {
        init_weights_ones(layers[i].attn_norm);
        init_weights_xavier(layers[i].attn_q, rng);
        init_weights_xavier(layers[i].attn_k, rng);
        init_weights_xavier(layers[i].attn_v, rng);
        init_weights_xavier(layers[i].attn_out, rng);
        init_weights_ones(layers[i].attn_q_norm);
        init_weights_ones(layers[i].attn_k_norm);
        init_weights_ones(layers[i].ffn_norm);
        init_weights_xavier(layers[i].ffn_gate, rng);
        init_weights_xavier(layers[i].ffn_up, rng);
        init_weights_xavier(layers[i].ffn_down, rng);
    }

    // Resume from checkpoint if requested
    if (!params.resume_path.empty()) {
        fprintf(stderr, "Resuming from checkpoint: %s\n", params.resume_path.c_str());
        if (!load_checkpoint_weights(params.resume_path.c_str(), fc_w, train_output_norm,
                                     layers, n_decoder_layers)) {
            fprintf(stderr, "warning: checkpoint loading failed, using xavier init\n");
        }
    }

    // -----------------------------------------------------------------------
    // 4. Build forward computation graph (block-parallel with KV injection)
    // -----------------------------------------------------------------------
    //
    // DFlash forward:
    //   fused = FC(features)                           [n_embd, batch_size]
    //   block_embs = embed(tokens[0..block_size-1])    [n_embd, block_size * batch_size]
    //
    //   x = block_embs + broadcast(fused)
    //   For each decoder layer:
    //     Q from rms_norm(x)                           [block_size * batch_size positions]
    //     K/V from concat(rms_norm(fused), rms_norm(x)) [1 + block_size positions per batch]
    //     Non-causal attention with KV injection
    //     FFN (SiLU-gated)
    //   logits = lm_head(output_norm(x))               [n_vocab, block_size * batch_size]
    //
    // Training uses ggml_get_rows for embedding lookup (supports backward).
    // Attention in training uses mul_mat-based attention (not flash_attn_ext)
    // because ggml_flash_attn_ext backward is not implemented for all shapes.

    const size_t graph_size = (size_t)(16384 * n_decoder_layers);
    struct ggml_init_params ctx_compute_params = {
        /*.mem_size   =*/ graph_size * ggml_tensor_overhead() + 6 * ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_compute = ggml_init(ctx_compute_params);

    // Extract features for ctx_len context tokens: [feat_dim * ctx_len, batch] → [feat_dim, ctx_len * batch]
    const int32_t feat_total = feat_dim * ctx_len;
    ggml_tensor * features_2d = ggml_view_2d(ctx_compute, inputs,
        feat_total, batch_size,
        input_dim * sizeof(float), 0);
    ggml_tensor * features_flat = ggml_reshape_2d(ctx_compute, ggml_cont(ctx_compute, features_2d), feat_dim, (int64_t)ctx_len * batch_size);
    ggml_set_name(features_flat, "features_flat");

    // FC projection: [n_embd, ctx_len * batch_size]
    ggml_tensor * fused = ggml_mul_mat(ctx_compute, fc_w, features_flat);
    ggml_set_name(fused, "fused");

    // Apply hidden_norm after FC (matches v2 inference materialization)
    fused = ggml_rms_norm(ctx_compute, fused, norm_eps);
    fused = ggml_mul(ctx_compute, fused, train_hidden_norm);

    // Embed all block tokens — iterate over block positions and concat
    std::vector<ggml_tensor *> pos_embs;
    for (int p = 0; p < block_size; p++) {
        ggml_tensor * token_f = ggml_view_2d(ctx_compute, inputs,
            1, batch_size,
            input_dim * sizeof(float),
            (feat_total + p) * sizeof(float));
        ggml_tensor * token_ids_f = ggml_cont_1d(ctx_compute, token_f, batch_size);
        ggml_tensor * token_ids = ggml_cast(ctx_compute, token_ids_f, GGML_TYPE_I32);
        ggml_tensor * emb = ggml_get_rows(ctx_compute, t_tok_embd, token_ids);
        if (p > 0 && params.zero_future_embs) {
            emb = ggml_scale(ctx_compute, emb, 0.0f);
        }
        pos_embs.push_back(emb);
    }

    ggml_tensor * block_embs = pos_embs[0];
    for (int p = 1; p < block_size; p++) {
        block_embs = ggml_concat(ctx_compute, block_embs, pos_embs[p], 1);
    }
    ggml_set_name(block_embs, "block_embs");

    // Context enters only through materialized KV per layer.
    ggml_tensor * x = block_embs;

    // --- Decoder layers with KV injection ---
    // For training, we use mul_mat-based dot-product attention (not flash_attn_ext)
    // because backward support for flash_attn_ext is limited.
    //
    // The non-causal attention with KV injection works as follows:
    //   Q from draft: [n_head*head_dim, block_size * batch_size]
    //   K from concat(target, draft): [n_head_kv*head_dim, (1+block_size) * batch_size]
    //   V from concat(target, draft): same shape
    //
    // For simplicity and backward compatibility in training, we process the
    // attention in a simplified manner: each sample's block_size Q positions
    // attend to 1+block_size KV positions. Since samples in the batch are
    // independent, we reshape to 3D/4D for batched matmul.

    const float attn_scale = 1.0f / sqrtf((float)head_dim);

    for (int il = 0; il < n_decoder_layers; il++) {
        const auto & layer = layers[il];

        // Pre-norm for block hidden states
        ggml_tensor * x_norm = ggml_rms_norm(ctx_compute, x, norm_eps);
        x_norm = ggml_mul(ctx_compute, x_norm, layer.attn_norm);

        // Context KV materialization: project fused through this layer's K/V weights
        ggml_tensor * k_tgt = ggml_mul_mat(ctx_compute, layer.attn_k, fused);
        ggml_tensor * v_tgt = ggml_mul_mat(ctx_compute, layer.attn_v, fused);

        // Q and block K/V from normed block hidden states
        ggml_tensor * q = ggml_mul_mat(ctx_compute, layer.attn_q, x_norm);
        ggml_tensor * k_dft = ggml_mul_mat(ctx_compute, layer.attn_k, x_norm);
        ggml_tensor * v_dft = ggml_mul_mat(ctx_compute, layer.attn_v, x_norm);

        const int32_t n_kv_dim = head_dim * n_head_kv;
        const int32_t kv_len = ctx_len + block_size;

        // Apply per-head k_norm to context K
        {
            ggml_tensor * k_tgt_ph = ggml_reshape_3d(ctx_compute, k_tgt, head_dim, n_head_kv, (int64_t)ctx_len * batch_size);
            k_tgt_ph = ggml_rms_norm(ctx_compute, k_tgt_ph, norm_eps);
            k_tgt_ph = ggml_mul(ctx_compute, k_tgt_ph, layer.attn_k_norm);
            k_tgt = ggml_reshape_2d(ctx_compute, k_tgt_ph, n_kv_dim, (int64_t)ctx_len * batch_size);
        }
        // Apply k_norm to block K
        {
            ggml_tensor * k_dft_ph = ggml_reshape_3d(ctx_compute, k_dft, head_dim, n_head_kv, (int64_t)block_size * batch_size);
            k_dft_ph = ggml_rms_norm(ctx_compute, k_dft_ph, norm_eps);
            k_dft_ph = ggml_mul(ctx_compute, k_dft_ph, layer.attn_k_norm);
            k_dft = ggml_reshape_2d(ctx_compute, k_dft_ph, n_kv_dim, (int64_t)block_size * batch_size);
        }
        // Apply per-head q_norm to Q
        {
            ggml_tensor * q_ph = ggml_reshape_3d(ctx_compute, q, head_dim, n_head, (int64_t)block_size * batch_size);
            q_ph = ggml_rms_norm(ctx_compute, q_ph, norm_eps);
            q_ph = ggml_mul(ctx_compute, q_ph, layer.attn_q_norm);
            q = ggml_reshape_2d(ctx_compute, q_ph, (int64_t)n_head * head_dim, (int64_t)block_size * batch_size);
        }

        // Reshape for concat: context [n_kv_dim, ctx_len, batch], block [n_kv_dim, block_size, batch]
        ggml_tensor * k_tgt_3d = ggml_reshape_3d(ctx_compute, k_tgt, n_kv_dim, ctx_len, batch_size);
        ggml_tensor * k_dft_3d = ggml_reshape_3d(ctx_compute, k_dft, n_kv_dim, block_size, batch_size);
        ggml_tensor * k_cat = ggml_concat(ctx_compute, k_tgt_3d, k_dft_3d, 1);

        ggml_tensor * v_tgt_3d = ggml_reshape_3d(ctx_compute, v_tgt, n_kv_dim, ctx_len, batch_size);
        ggml_tensor * v_dft_3d = ggml_reshape_3d(ctx_compute, v_dft, n_kv_dim, block_size, batch_size);
        ggml_tensor * v_cat = ggml_concat(ctx_compute, v_tgt_3d, v_dft_3d, 1);

        // --- Apply RoPE to Q and K ---
        ggml_tensor * q_4d_rope = ggml_reshape_4d(ctx_compute, q, head_dim, n_head, block_size, batch_size);
        q_4d_rope = ggml_rope_ext(ctx_compute, q_4d_rope, inp_pos_q, nullptr,
            head_dim, 0, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        ggml_tensor * k_4d_rope = ggml_reshape_4d(ctx_compute, k_cat, head_dim, n_head_kv, kv_len, batch_size);
        k_4d_rope = ggml_rope_ext(ctx_compute, k_4d_rope, inp_pos_kv, nullptr,
            head_dim, 0, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // Reshape back for attention computation
        ggml_tensor * q_3d = ggml_reshape_3d(ctx_compute, q_4d_rope, n_head * head_dim, block_size, batch_size);
        k_cat = ggml_reshape_3d(ctx_compute, k_4d_rope, n_kv_dim, kv_len, batch_size);

        // For GQA: expand K/V heads to match Q heads
        ggml_tensor * attn_result;
        if (n_head_kv < n_head) {
            // GQA: repeat K/V along head dimension
            // Reshape to separate heads: [head_dim, n_head_kv, kv_len, batch_size]
            ggml_tensor * k_4d = ggml_reshape_4d(ctx_compute, k_cat, head_dim, n_head_kv, kv_len, batch_size);
            ggml_tensor * v_4d = ggml_reshape_4d(ctx_compute, v_cat, head_dim, n_head_kv, kv_len, batch_size);

            // Repeat K/V to match n_head
            ggml_tensor * k_rep = ggml_repeat(ctx_compute, k_4d,
                ggml_new_tensor_4d(ctx_compute, GGML_TYPE_F32, head_dim, n_head, kv_len, batch_size));
            ggml_tensor * v_rep = ggml_repeat(ctx_compute, v_4d,
                ggml_new_tensor_4d(ctx_compute, GGML_TYPE_F32, head_dim, n_head, kv_len, batch_size));

            // Reshape Q: [head_dim, n_head, block_size, batch_size]
            ggml_tensor * q_4d_attn = ggml_reshape_4d(ctx_compute, q_3d, head_dim, n_head, block_size, batch_size);

            // Attention scores: Q^T @ K -> [kv_len, block_size] per head per batch
            // Permute Q: [head_dim, n_head, block_size, batch_size] -> [head_dim, block_size, n_head, batch_size]
            q_4d_attn = ggml_permute(ctx_compute, q_4d_attn, 0, 2, 1, 3);
            q_4d_attn = ggml_cont(ctx_compute, q_4d_attn);
            // Permute K: [head_dim, n_head, kv_len, batch_size] -> [head_dim, kv_len, n_head, batch_size]
            k_rep = ggml_permute(ctx_compute, k_rep, 0, 2, 1, 3);
            k_rep = ggml_cont(ctx_compute, k_rep);
            // Permute V: same as K
            v_rep = ggml_permute(ctx_compute, v_rep, 0, 2, 1, 3);
            v_rep = ggml_cont(ctx_compute, v_rep);

            // Reshape for batched matmul: merge n_head and batch_size into one dimension
            // Q: [head_dim, block_size, n_head * batch_size]
            q_4d_attn = ggml_reshape_3d(ctx_compute, q_4d_attn, head_dim, block_size, (int64_t)n_head * batch_size);
            // K: [head_dim, kv_len, n_head * batch_size]
            k_rep = ggml_reshape_3d(ctx_compute, k_rep, head_dim, kv_len, (int64_t)n_head * batch_size);
            // V: [head_dim, kv_len, n_head * batch_size]
            v_rep = ggml_reshape_3d(ctx_compute, v_rep, head_dim, kv_len, (int64_t)n_head * batch_size);

            // Scores: K^T @ Q * scale -> [kv_len, block_size, n_head * batch_size]
            ggml_tensor * scores = ggml_mul_mat(ctx_compute, k_rep, q_4d_attn);
            scores = ggml_scale(ctx_compute, scores, attn_scale);
            // causal_block: add mask [kv_len, block_size] broadcasting over dim 2
            if (causal_mask) {
                scores = ggml_add(ctx_compute, scores, causal_mask);
            }
            scores = ggml_soft_max(ctx_compute, scores);

            // Weighted values: V @ scores -> [head_dim, block_size, n_head * batch_size]
            ggml_tensor * v_t = ggml_permute(ctx_compute, v_rep, 1, 0, 2, 3);
            v_t = ggml_cont(ctx_compute, v_t);
            attn_result = ggml_mul_mat(ctx_compute, v_t, scores);

            // Reshape back: [head_dim, block_size, n_head, batch_size]
            attn_result = ggml_reshape_4d(ctx_compute, attn_result, head_dim, block_size, n_head, batch_size);
            // Permute: [head_dim, n_head, block_size, batch_size]
            attn_result = ggml_permute(ctx_compute, attn_result, 0, 2, 1, 3);
            attn_result = ggml_cont(ctx_compute, attn_result);
            // Merge: [n_head * head_dim, block_size * batch_size]
            attn_result = ggml_reshape_2d(ctx_compute, attn_result, n_head * head_dim, (int64_t)block_size * batch_size);
        } else {
            // No GQA -- direct computation
            // Q: [n_head*head_dim, block_size, batch_size]
            // K: [n_head*head_dim, kv_len, batch_size]  (n_head_kv == n_head here)
            // scores = K^T @ Q * scale = [kv_len, block_size, batch_size]
            ggml_tensor * k_3d = k_cat;  // already [n_kv_dim, kv_len, batch_size] and n_kv_dim == n_head*head_dim
            ggml_tensor * scores = ggml_mul_mat(ctx_compute, k_3d, q_3d);
            scores = ggml_scale(ctx_compute, scores, attn_scale);
            // causal_block: add mask [kv_len, block_size] broadcasting over dim 2
            if (causal_mask) {
                scores = ggml_add(ctx_compute, scores, causal_mask);
            }
            scores = ggml_soft_max(ctx_compute, scores);

            // V @ scores
            ggml_tensor * v_3d_t = ggml_permute(ctx_compute, v_cat, 1, 0, 2, 3);
            v_3d_t = ggml_cont(ctx_compute, v_3d_t);
            attn_result = ggml_mul_mat(ctx_compute, v_3d_t, scores);
            attn_result = ggml_reshape_2d(ctx_compute, attn_result, n_head * head_dim, (int64_t)block_size * batch_size);
        }

        // Output projection
        attn_result = ggml_mul_mat(ctx_compute, layer.attn_out, attn_result);

        // Residual
        x = ggml_add(ctx_compute, x, attn_result);

        // --- FFN (SiLU-gated) ---
        ggml_tensor * x_ffn = ggml_rms_norm(ctx_compute, x, norm_eps);
        x_ffn = ggml_mul(ctx_compute, x_ffn, layer.ffn_norm);

        ggml_tensor * gate = ggml_silu(ctx_compute, ggml_mul_mat(ctx_compute, layer.ffn_gate, x_ffn));
        ggml_tensor * up = ggml_mul_mat(ctx_compute, layer.ffn_up, x_ffn);
        gate = ggml_mul(ctx_compute, gate, up);
        ggml_tensor * ffn_out = ggml_mul_mat(ctx_compute, layer.ffn_down, gate);
        x = ggml_add(ctx_compute, x, ffn_out);
    }

    // --- Output: LM Head ---
    // Apply output norm (trainable) then project
    ggml_tensor * x_normed = ggml_rms_norm(ctx_compute, x, norm_eps);
    x_normed = ggml_mul(ctx_compute, x_normed, train_output_norm);
    ggml_tensor * outputs = ggml_mul_mat(ctx_compute, t_output, x_normed);
    ggml_set_name(outputs, "outputs");
    // outputs shape: [n_vocab, block_size * batch_size]

    // -----------------------------------------------------------------------
    // 5. Set up optimizer and train
    // -----------------------------------------------------------------------

    ggml_backend_sched_t backend_sched = ggml_backend_sched_new(
        backends.data(), nullptr, (int)backends.size(), graph_size, false, true);

    lr_opt lr_schedule;

    ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute, graph_size, /*grads=*/ true);
    ggml_build_forward_expand(gf, outputs);

    ggml_opt_params opt_params = ggml_opt_default_params(backend_sched, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period           = 1;
    opt_params.get_opt_pars         = common_opt_lr_pars;
    opt_params.get_opt_pars_ud      = &lr_schedule;
    opt_params.optimizer            = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    opt_params.max_grad_norm        = params.grad_clip;
    opt_params.force_non_chunked_ce = true;

    ggml_opt_context_t opt_ctx = ggml_opt_init(opt_params);
    ggml_opt_set_reuse_graphs(opt_ctx, true);
    if (!opt_ctx) {
        fprintf(stderr, "error: failed to initialize optimizer\n");
        ggml_backend_sched_free(backend_sched);
        ggml_free(ctx_compute);
        ggml_backend_buffer_free(buf_static);
        for (auto * b : backends) ggml_backend_free(b);
        ggml_free(ctx_static);
        return 1;
    }

    // Labels: [n_vocab, block_size * batch_size]
    const int64_t n_labels = (int64_t)n_vocab * block_size * batch_size;
    std::vector<float> batch_labels(n_labels, 0.0f);
    std::vector<float> batch_inputs((int64_t)input_dim * batch_size);
    std::vector<int64_t> label_set_positions;

    std::vector<int64_t> indices(n_train);
    for (int64_t i = 0; i < n_train; i++) {
        indices[i] = i;
    }

    // Validation split
    int64_t n_val = (int64_t)(n_train * params.val_split);
    n_val = (n_val / batch_size) * batch_size;
    int64_t n_train_actual = n_train - n_val;
    n_train_actual = (n_train_actual / batch_size) * batch_size;

    if (n_train_actual <= 0) {
        fprintf(stderr, "error: no training examples after validation split\n");
        ggml_opt_free(opt_ctx);
        ggml_backend_sched_free(backend_sched);
        ggml_free(ctx_compute);
        ggml_backend_buffer_free(buf_static);
        for (auto * b : backends) ggml_backend_free(b);
        ggml_free(ctx_static);
        return 1;
    }

    fprintf(stderr, "Train: %" PRId64 " examples, Val: %" PRId64 " examples\n",
            n_train_actual, n_val);

    // Initialize LR schedule
    {
        int64_t batches_per_epoch = n_train_actual / batch_size;
        int64_t total_steps       = batches_per_epoch * params.n_epochs;

        lr_schedule.lr0          = params.lr;
        lr_schedule.lr_min       = params.lr * params.lr_min_ratio;
        lr_schedule.wd           = params.weight_decay;
        lr_schedule.epochs       = (unsigned)params.n_epochs;
        lr_schedule.warmup_steps = (int)(total_steps * params.warmup_ratio);
        lr_schedule.total_steps  = (int)total_steps;
        lr_schedule.use_cosine   = true;
        lr_schedule.step         = 0;
        lr_schedule.epoch        = 0;
        lr_schedule.init();
    }

    // Best-model checkpointing + early stopping
    float best_val_loss = FLT_MAX;
    int   patience_counter = 0;
    std::string best_output_path = params.output_path;
    {
        auto dot = best_output_path.rfind('.');
        if (dot != std::string::npos) {
            best_output_path.insert(dot, ".best");
        } else {
            best_output_path += ".best";
        }
    }

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_val   = ggml_opt_result_init();

    // -----------------------------------------------------------------------
    // Training loop
    // -----------------------------------------------------------------------

    fprintf(stderr, "\nStarting DFlash training...\n");
    fprintf(stderr, "  block_size=%d, n_decoder_layers=%d, n_feature_layers=%u\n",
            block_size, n_decoder_layers, data.header.n_layers);
    fprintf(stderr, "  lr_peak=%.2e, lr_min=%.2e, warmup=%d steps, total=%d steps, cosine=yes\n",
            lr_schedule.lr0, lr_schedule.lr_min, lr_schedule.warmup_steps, lr_schedule.total_steps);
    fprintf(stderr, "  weight_decay=%.4f, grad_clip=%.1f, epochs=%d, patience=%d, noise_prob=%.2f%s%s\n",
            params.weight_decay, params.grad_clip, params.n_epochs, params.patience, params.noise_prob,
            params.causal_block ? ", causal_block" : "", params.zero_future_embs ? ", zero_future_embs" : "");

    const auto cleanup_training = [&]() {
        ggml_opt_result_free(result_train);
        ggml_opt_result_free(result_val);
        ggml_opt_free(opt_ctx);
        ggml_backend_sched_free(backend_sched);
        ggml_free(ctx_compute);
        ggml_backend_buffer_free(buf_static);
        for (auto * b : backends) { ggml_backend_free(b); }
        ggml_free(ctx_static);
    };

    int64_t t_total_start = ggml_time_us();

    for (int epoch = 0; epoch < params.n_epochs; epoch++) {
        int64_t t_epoch_start = ggml_time_us();
        lr_schedule.epoch = (unsigned)epoch;

        std::shuffle(indices.begin(), indices.begin() + n_train_actual, rng);

        ggml_opt_result_reset(result_train);
        ggml_opt_reset(opt_ctx, false);

        int64_t n_batches = n_train_actual / batch_size;
        double running_loss = 0.0;
        int64_t loss_count = 0;
        std::uniform_real_distribution<float> noise_dist(0.0f, 1.0f);

        for (int64_t ibatch = 0; ibatch < n_batches; ibatch++) {
            // Curriculum noise_prob: linear anneal from start → end across all
            // epoch*batch training steps.  Disabled when noise_prob_start < 0.
            float cur_noise_prob = params.noise_prob;
            if (params.noise_prob_start >= 0.0f) {
                int64_t total_train_steps = std::max((int64_t)1, n_batches * (int64_t) params.n_epochs);
                int64_t global_step = (int64_t) epoch * n_batches + ibatch;
                float t = (float) global_step / (float) std::max((int64_t)1, total_train_steps - 1);
                if (t > 1.0f) { t = 1.0f; }
                cur_noise_prob = params.noise_prob_start + (params.noise_prob - params.noise_prob_start) * t;
            }
            // Zero only previously-set label positions
            for (int64_t pos : label_set_positions) {
                batch_labels[pos] = 0.0f;
            }
            label_set_positions.clear();

            for (int32_t b = 0; b < batch_size; b++) {
                int64_t idx = indices[ibatch * batch_size + b];
                int64_t feat_idx = idx + ctx_len - 1;  // anchor position

                // Copy ctx_len consecutive feature vectors
                memcpy(&batch_inputs[(int64_t)b * input_dim],
                       &data.features[idx * feat_dim],
                       (int64_t)feat_dim * ctx_len * sizeof(float));

                // Block token IDs: tokens[feat_idx+1] through tokens[feat_idx+block_size]
                const int32_t feat_total_dim = feat_dim * ctx_len;
                const int32_t noise_token_sg = params.mask_token_id;
                for (int p = 0; p < block_size; p++) {
                    int32_t token = data.tokens[feat_idx + p + 1];
                    if (p > 0 && cur_noise_prob > 0.0f && noise_dist(rng) < cur_noise_prob) {
                        token = noise_token_sg;
                    }
                    batch_inputs[(int64_t)b * input_dim + feat_total_dim + p] = (float)token;
                }

                // Targets: tokens[feat_idx+2] through tokens[feat_idx+block_size+1]
                for (int p = 0; p < block_size; p++) {
                    int32_t target = data.tokens[feat_idx + p + 2];
                    if (target >= 0 && target < n_vocab) {
                        int64_t label_pos = (int64_t)(p * batch_size + b) * n_vocab + target;
                        batch_labels[label_pos] = 1.0f;
                        label_set_positions.push_back(label_pos);
                    }
                }
            }

            // Set inputs
            ggml_backend_tensor_set(inputs, batch_inputs.data(), 0,
                                    batch_inputs.size() * sizeof(float));

            // Allocate graph (forward + backward)
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, inputs, outputs);
            ggml_opt_alloc(opt_ctx, true);

            // Set labels
            ggml_tensor * labels = ggml_opt_labels(opt_ctx);
            if (labels) {
                ggml_backend_tensor_set(labels, batch_labels.data(), 0,
                                        n_labels * sizeof(float));
            }

            // Forward + backward + optimizer step
            ggml_opt_eval(opt_ctx, result_train);
            if (ggml_opt_last_compute_status(opt_ctx) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "error: optimizer compute failed (%d)\n",
                        (int) ggml_opt_last_compute_status(opt_ctx));
                cleanup_training();
                return 1;
            }

            float batch_loss = ggml_opt_result_loss_last(result_train);
            running_loss += (double)batch_loss;
            loss_count++;

            if ((ibatch + 1) % 10 == 0 || ibatch == n_batches - 1) {
                double avg_loss = running_loss / (double)loss_count;
                float grad_norm = ggml_opt_grad_norm(opt_ctx);
                double elapsed = (double)(ggml_time_us() - t_epoch_start) / 1e6;
                double examples_per_sec = (double)((ibatch + 1) * batch_size) / elapsed;

                fprintf(stderr, "\r  epoch %d/%d  batch %" PRId64 "/%" PRId64
                        "  loss=%.4f  grad_norm=%.4f  noise=%.2f  %.0f ex/s",
                        epoch + 1, params.n_epochs,
                        ibatch + 1, n_batches,
                        avg_loss, grad_norm, cur_noise_prob, examples_per_sec);
            }

            // Mid-epoch checkpoint
            if (params.save_every > 0 && (ibatch + 1) % params.save_every == 0 && ibatch + 1 < n_batches) {
                std::string mid_path = params.output_path;
                auto dot_mid = mid_path.rfind('.');
                std::string mid_suffix = ".e" + std::to_string(epoch + 1) + "s" + std::to_string(ibatch + 1);
                if (dot_mid != std::string::npos) {
                    mid_path.insert(dot_mid, mid_suffix);
                } else {
                    mid_path += mid_suffix;
                }
                fprintf(stderr, "\n  saving checkpoint to %s\n", mid_path.c_str());
                save_dflash_gguf(
                    mid_path.c_str(),
                    data.header.layer_indices, (int)data.header.n_layers,
                    n_embd, n_head, n_head_kv, n_ff, norm_eps, rope_theta,
                    n_decoder_layers, block_size, ctx_len, params.noise_prob,
                    params.causal_block, params.zero_future_embs,
                    params.mask_token_id,
                    fc_w, train_output_norm, train_hidden_norm, layers);
                prune_old_checkpoints(params.output_path, params.keep_last);
            }
        }
        fprintf(stderr, "\n");

        // Save epoch checkpoint BEFORE validation
        {
            fprintf(stderr, "  saving epoch %d checkpoint to %s\n", epoch + 1, params.output_path.c_str());
            save_dflash_gguf(
                params.output_path.c_str(),
                data.header.layer_indices, (int)data.header.n_layers,
                n_embd, n_head, n_head_kv, n_ff, norm_eps, rope_theta,
                n_decoder_layers, block_size, ctx_len, params.noise_prob,
                params.causal_block, params.zero_future_embs,
                params.mask_token_id,
                fc_w, train_output_norm, train_hidden_norm, layers);
        }

        // Validation
        if (n_val > 0) {
            ggml_opt_result_reset(result_val);
            int64_t n_val_batches = n_val / batch_size;
            if (n_val_batches > 100) {
                n_val_batches = 100;
            }
            double val_loss = 0.0;
            int64_t val_count = 0;

            for (int64_t ibatch = 0; ibatch < n_val_batches; ibatch++) {
                for (int64_t pos : label_set_positions) {
                    batch_labels[pos] = 0.0f;
                }
                label_set_positions.clear();

                std::mt19937 val_rng_sg(params.seed + 999999 + ibatch);
                std::uniform_real_distribution<float> val_noise_dist_sg(0.0f, 1.0f);

                for (int32_t b = 0; b < batch_size; b++) {
                    int64_t idx = indices[n_train_actual + ibatch * batch_size + b];
                    int64_t feat_idx = idx + ctx_len - 1;

                    memcpy(&batch_inputs[(int64_t)b * input_dim],
                           &data.features[idx * feat_dim],
                           (int64_t)feat_dim * ctx_len * sizeof(float));

                    const int32_t feat_total_dim = feat_dim * ctx_len;
                    const int32_t noise_token_val = params.mask_token_id;  // mask, NOT id_last
                    for (int p = 0; p < block_size; p++) {
                        int32_t token = data.tokens[feat_idx + p + 1];
                        if (p > 0 && params.noise_prob > 0.0f && val_noise_dist_sg(val_rng_sg) < params.noise_prob) {
                            token = noise_token_val;
                        }
                        batch_inputs[(int64_t)b * input_dim + feat_total_dim + p] = (float)token;
                    }

                    for (int p = 0; p < block_size; p++) {
                        int32_t target = data.tokens[feat_idx + p + 2];
                        if (target >= 0 && target < n_vocab) {
                            int64_t label_pos = (int64_t)(p * batch_size + b) * n_vocab + target;
                            batch_labels[label_pos] = 1.0f;
                            label_set_positions.push_back(label_pos);
                        }
                    }
                }

                ggml_backend_tensor_set(inputs, batch_inputs.data(), 0,
                                        batch_inputs.size() * sizeof(float));

                ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, inputs, outputs);
                ggml_opt_alloc(opt_ctx, false);  // forward only

                ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                if (labels) {
                    ggml_backend_tensor_set(labels, batch_labels.data(), 0,
                                            n_labels * sizeof(float));
                }

                ggml_opt_eval(opt_ctx, result_val);
                if (ggml_opt_last_compute_status(opt_ctx) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "error: optimizer compute failed (%d)\n",
                            (int) ggml_opt_last_compute_status(opt_ctx));
                    cleanup_training();
                    return 1;
                }

                float batch_loss = ggml_opt_result_loss_last(result_val);
                val_loss += (double)batch_loss;
                val_count++;
            }

            if (val_count > 0) {
                double avg_val_loss = val_loss / (double)val_count;
                fprintf(stderr, "  val_loss=%.4f  lr=%.2e\n", avg_val_loss, lr_schedule.get_lr());

                if ((float)avg_val_loss < best_val_loss) {
                    best_val_loss = (float)avg_val_loss;
                    patience_counter = 0;
                    fprintf(stderr, "  new best val_loss=%.4f, saving to %s\n",
                            best_val_loss, best_output_path.c_str());
                    save_dflash_gguf(
                        best_output_path.c_str(),
                        data.header.layer_indices, (int)data.header.n_layers,
                        n_embd, n_head, n_head_kv, n_ff, norm_eps, rope_theta,
                        n_decoder_layers, block_size, ctx_len, params.noise_prob,
                        params.causal_block, params.zero_future_embs,
                        params.mask_token_id,
                        fc_w, train_output_norm, train_hidden_norm, layers);
                } else {
                    patience_counter++;
                    fprintf(stderr, "  no improvement (%d/%d patience)\n",
                            patience_counter, params.patience);
                    if (patience_counter >= params.patience) {
                        fprintf(stderr, "  early stopping triggered\n");
                        double epoch_time = (double)(ggml_time_us() - t_epoch_start) / 1e6;
                        fprintf(stderr, "  epoch %d complete in %.1fs\n", epoch + 1, epoch_time);
                        break;
                    }
                }
            }
        }

        double epoch_time = (double)(ggml_time_us() - t_epoch_start) / 1e6;
        fprintf(stderr, "  epoch %d complete in %.1fs\n", epoch + 1, epoch_time);
    }

    double total_time = (double)(ggml_time_us() - t_total_start) / 1e6;
    fprintf(stderr, "\nTraining complete in %.1fs\n", total_time);

    // -----------------------------------------------------------------------
    // 6. Export to GGUF
    // -----------------------------------------------------------------------
    fprintf(stderr, "Exporting trained weights...\n");

    bool saved = save_dflash_gguf(
        params.output_path.c_str(),
        data.header.layer_indices, (int)data.header.n_layers,
        n_embd, n_head, n_head_kv, n_ff, norm_eps, rope_theta,
        n_decoder_layers, block_size, ctx_len, params.noise_prob,
        params.causal_block, params.zero_future_embs,
        params.mask_token_id,
        fc_w, train_output_norm, train_hidden_norm, layers);

    if (!saved) {
        fprintf(stderr, "error: failed to save GGUF output\n");
    }

    // -----------------------------------------------------------------------
    // Cleanup
    // -----------------------------------------------------------------------
    cleanup_training();

    fprintf(stderr, "Done!\n");
    return saved ? 0 : 1;
}
