// EAGLE3 head training tool
//
// Trains the EAGLE3 draft head (fusion FC + 1 decoder transformer layer)
// from pre-extracted features produced by eagle3-extract.
//
// Usage:
//   eagle3-train --features data.features --tokens data.tokens
//                --model target.gguf --output eagle3-head.gguf
//                --epochs 3 --lr 1e-4 --batch-size 32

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

#include <atomic>
#include <mutex>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#ifdef EAGLE3_USE_NCCL
#include <nccl.h>
#include <cuda_runtime.h>
#include "adamw_kernel.h"
#endif

// Binary feature file format constants (must match eagle3-extract)
static constexpr int MAX_EAGLE3_LAYERS = 8;
static constexpr uint32_t EA3F_MAGIC   = 0x45413346; // "EA3F"
static constexpr uint32_t EA3F_VERSION = 2;

// ---------------------------------------------------------------------------
// CLI Parameters
// ---------------------------------------------------------------------------

struct train_params {
    std::string features_path;
    std::string tokens_path;
    std::string model_path;      // target model GGUF (for tok_embd, output, vocab)
    std::string output_path = "eagle3-head.gguf";

    int32_t n_epochs    = 3;
    int32_t batch_size  = 32;
    float   lr          = 1e-4f;
    float   grad_clip   = 1.0f;
    float   weight_decay = 0.01f;
    float   val_split   = 0.1f;
    int32_t seed        = 42;
    int32_t n_threads   = 0;  // 0 = auto
    int32_t seq_len     = 4;  // multi-step sequence length for autoregressive training
    int32_t n_decoder_layers = 1;  // number of decoder transformer layers
    int32_t grad_accum  = 1;  // gradient accumulation steps (effective batch = batch_size * grad_accum)
    int32_t save_every  = 0;  // save checkpoint every N steps (0 = epoch-only)
    int32_t n_gpu       = 1;  // number of GPUs for data-parallel training (0=auto)
    std::string resume_path;  // resume from checkpoint

    // Sharded training
    std::string shard_manifest;   // path to manifest file listing shard paths (local or s3://)
    std::string shard_cache_dir = "/tmp/eagle3-shards";  // local cache for S3 downloads
    std::string s3_endpoint;      // S3 endpoint URL (for S3-compatible object stores)
    int32_t shard_window = 5;     // number of shards loaded simultaneously (rolling window)
    float   plateau_threshold = 0.005f;  // slide window when loss improves less than this over plateau_steps
    int32_t plateau_steps = 500;         // steps to measure plateau over

    // LR schedule
    float   warmup_ratio  = 0.1f;   // fraction of total steps for warmup
    float   lr_min_ratio  = 0.01f;  // min LR as fraction of peak LR

    // Early stopping
    int32_t patience      = 5;      // stop after N epochs without val_loss improvement
};

static void print_usage(const char * argv0) {
    fprintf(stderr, "EAGLE3 head training tool\n\n");
    fprintf(stderr, "Usage: %s [options]\n\n", argv0);
    fprintf(stderr, "Required:\n");
    fprintf(stderr, "  --features PATH      path to .features file from eagle3-extract\n");
    fprintf(stderr, "  --tokens PATH        path to .tokens file from eagle3-extract\n");
    fprintf(stderr, "  --model PATH         path to target model GGUF (for embeddings + vocab)\n");
    fprintf(stderr, "\nOptional:\n");
    fprintf(stderr, "  --output PATH        output GGUF path (default: eagle3-head.gguf)\n");
    fprintf(stderr, "  --epochs N           number of training epochs (default: 3)\n");
    fprintf(stderr, "  --batch-size N       training batch size (default: 32)\n");
    fprintf(stderr, "  --lr F               learning rate (default: 1e-4)\n");
    fprintf(stderr, "  --grad-clip F        gradient clipping threshold (default: 1.0)\n");
    fprintf(stderr, "  --weight-decay F     AdamW weight decay (default: 0.01)\n");
    fprintf(stderr, "  --val-split F        validation split fraction (default: 0.1)\n");
    fprintf(stderr, "  --seed N             random seed (default: 42)\n");
    fprintf(stderr, "  --threads N          CPU threads (default: auto)\n");
    fprintf(stderr, "  --seq-len N          multi-step sequence length (default: 4)\n");
    fprintf(stderr, "  --n-decoder-layers N number of decoder transformer layers (default: 1)\n");
    fprintf(stderr, "  --grad-accum N       gradient accumulation steps (default: 1, effective batch = batch*N)\n");
    fprintf(stderr, "  --save-every N       save checkpoint every N steps (default: 0 = epoch-only)\n");
    fprintf(stderr, "  --resume PATH        resume training from a previously trained EAGLE3 GGUF checkpoint\n");
    fprintf(stderr, "  --shard-manifest FILE  manifest file listing shard paths (local or s3://), one per line\n");
    fprintf(stderr, "  --shard-cache-dir DIR  local cache directory for S3 shard downloads (default: /tmp/eagle3-shards)\n");
    fprintf(stderr, "  --s3-endpoint URL    S3 endpoint URL (for S3-compatible object stores)\n");
    fprintf(stderr, "  --shard-window N     number of shards loaded simultaneously (default: 5)\n");
    fprintf(stderr, "  --plateau-threshold F  slide window when loss improves less than F (default: 0.005)\n");
    fprintf(stderr, "  --plateau-steps N    steps to measure plateau over (default: 500, 0=disable)\n");
    fprintf(stderr, "  --warmup-ratio F     fraction of total steps for LR warmup (default: 0.1)\n");
    fprintf(stderr, "  --lr-min-ratio F     min LR as fraction of peak LR (default: 0.01)\n");
    fprintf(stderr, "  --patience N         early stopping patience in epochs (default: 5)\n");
    fprintf(stderr, "  --n-gpu N            number of GPUs for data-parallel training (default: 1, 0=auto)\n");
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
        } else if (arg == "--seq-len" && i + 1 < argc) {
            params.seq_len = std::atoi(argv[++i]);
        } else if (arg == "--n-decoder-layers" && i + 1 < argc) {
            params.n_decoder_layers = std::atoi(argv[++i]);
        } else if (arg == "--grad-accum" && i + 1 < argc) {
            params.grad_accum = std::atoi(argv[++i]);
        } else if (arg == "--save-every" && i + 1 < argc) {
            params.save_every = std::atoi(argv[++i]);
        } else if (arg == "--resume" && i + 1 < argc) {
            params.resume_path = argv[++i];
        } else if (arg == "--shard-manifest" && i + 1 < argc) {
            params.shard_manifest = argv[++i];
        } else if (arg == "--shard-cache-dir" && i + 1 < argc) {
            params.shard_cache_dir = argv[++i];
        } else if (arg == "--s3-endpoint" && i + 1 < argc) {
            params.s3_endpoint = argv[++i];
        } else if (arg == "--shard-window" && i + 1 < argc) {
            params.shard_window = std::atoi(argv[++i]);
        } else if (arg == "--plateau-threshold" && i + 1 < argc) {
            params.plateau_threshold = (float)std::atof(argv[++i]);
        } else if (arg == "--plateau-steps" && i + 1 < argc) {
            params.plateau_steps = std::atoi(argv[++i]);
        } else if (arg == "--warmup-ratio" && i + 1 < argc) {
            params.warmup_ratio = (float)std::atof(argv[++i]);
        } else if (arg == "--lr-min-ratio" && i + 1 < argc) {
            params.lr_min_ratio = (float)std::atof(argv[++i]);
        } else if (arg == "--patience" && i + 1 < argc) {
            params.patience = std::atoi(argv[++i]);
        } else if (arg == "--n-gpu" && i + 1 < argc) {
            params.n_gpu = std::atoi(argv[++i]);
        } else {
            fprintf(stderr, "error: unknown argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return false;
        }
    }

    if (params.features_path.empty() && params.shard_manifest.empty()) {
        fprintf(stderr, "error: --features or --shard-manifest is required\n");
        return false;
    }
    if (params.tokens_path.empty() && params.shard_manifest.empty()) {
        fprintf(stderr, "error: --tokens or --shard-manifest is required\n");
        return false;
    }
    if (params.model_path.empty()) {
        fprintf(stderr, "error: --model is required\n");
        return false;
    }
    if (params.n_decoder_layers < 1 || params.n_decoder_layers > MAX_EAGLE3_LAYERS) {
        fprintf(stderr, "error: --n-decoder-layers must be between 1 and %d, got %d\n",
                MAX_EAGLE3_LAYERS, params.n_decoder_layers);
        return false;
    }

    return true;
}

// ---------------------------------------------------------------------------
// Feature/token data loading
// ---------------------------------------------------------------------------

static constexpr int EAGLE3_MAX_LAYERS = 8;

struct feature_header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_embd;
    uint32_t n_layers;
    int32_t  layer_indices[EAGLE3_MAX_LAYERS];
    uint64_t n_tokens;
};

struct training_data {
    feature_header header;

    // Features are memory-mapped (read-only) to avoid loading 60+ GB into RAM
    const float * features = nullptr;  // [n_tokens * n_layers * n_embd]
    void *        features_mmap = MAP_FAILED;
    size_t        features_mmap_size = 0;
    int           features_fd = -1;

    std::vector<int32_t> tokens;       // [n_tokens] — small, loaded into RAM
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
    // Memory-map the features file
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

    // Read header from the first bytes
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

    // Advise the kernel we'll access randomly
#ifdef MADV_RANDOM
    madvise(data.features_mmap, data.features_mmap_size, MADV_RANDOM);
#endif

    // Parse header fields from mmap'd data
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

        if (data.header.n_layers == 0 || data.header.n_layers > EAGLE3_MAX_LAYERS) {
            fprintf(stderr, "error: invalid n_layers %u (expected 1-%d)\n",
                    data.header.n_layers, EAGLE3_MAX_LAYERS);
            return false;
        }

        // Read N layer indices
        memset(data.header.layer_indices, -1, sizeof(data.header.layer_indices));

        if (data.header.version == 1) {
            // v1: fixed 3 layer indices + 4 bytes padding + 8 bytes n_tokens
            memcpy(data.header.layer_indices, p, 3 * sizeof(int32_t));
            p += 3 * sizeof(int32_t) + 4; // skip padding
            memcpy(&data.header.n_tokens, p, 8); p += 8;
        } else {
            // v2: variable n_layers indices + 8 bytes n_tokens
            memcpy(data.header.layer_indices, p, data.header.n_layers * sizeof(int32_t));
            p += data.header.n_layers * sizeof(int32_t);
            memcpy(&data.header.n_tokens, p, 8); p += 8;
        }
    }

    data.n_tokens = data.header.n_tokens;
    const uint64_t feat_per_token = (uint64_t)data.header.n_layers * data.header.n_embd;
    const size_t header_bytes = (data.header.version == 1)
        ? 16 + 3 * 4 + 4 + 8  // v1: 40 bytes
        : 16 + data.header.n_layers * 4 + 8;  // v2: variable

    fprintf(stderr, "Loading features: %" PRIu64 " tokens, n_embd=%u, n_layers=%u, layers=[",
            data.n_tokens, data.header.n_embd, data.header.n_layers);
    for (uint32_t i = 0; i < data.header.n_layers; i++) {
        fprintf(stderr, "%s%d", i ? "," : "", data.header.layer_indices[i]);
    }
    fprintf(stderr, "] (mmap %.1f GB)\n", data.features_mmap_size / 1e9);

    // Verify file size matches expected data
    size_t expected_size = header_bytes + data.n_tokens * feat_per_token * sizeof(float);
    if (data.features_mmap_size < expected_size) {
        fprintf(stderr, "error: features file too small: %zu bytes, expected %zu\n",
                data.features_mmap_size, expected_size);
        return false;
    }

    // Point features to the data after the header
    data.features = (const float *)((const char *)data.features_mmap + header_bytes);

    // Load tokens into RAM (small: ~10 MB for 2.6M tokens)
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
// Target model weight loading (direct GGUF, no llama context needed)
// ---------------------------------------------------------------------------

struct target_model {
    int32_t n_embd    = 0;
    int32_t n_vocab   = 0;
    int32_t n_head    = 0;
    int32_t n_head_kv = 0;
    int32_t n_ff      = 0;
    int32_t head_dim  = 0;
    float   norm_eps  = 1e-5f;

    // Weight data loaded from GGUF (stored as F32 copies)
    std::vector<float> tok_embd_data;     // [n_embd * n_vocab]
    std::vector<float> output_data;       // [n_embd * n_vocab]  (may be same as tok_embd for tied weights)
    std::vector<float> output_norm_data;  // [n_embd]
    bool has_output_norm = false;
    bool has_output      = false;
};

static bool load_target_model(const std::string & model_path, target_model & tgt) {
    // First pass: read metadata
    struct gguf_init_params gparams = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };

    struct gguf_context * guf = gguf_init_from_file(model_path.c_str(), gparams);
    if (!guf) {
        fprintf(stderr, "error: failed to open GGUF file: %s\n", model_path.c_str());
        return false;
    }

    // Read hyperparameters from GGUF metadata
    // Common key names used by llama.cpp / llama GGUF format
    auto get_u32 = [&](const char * key, uint32_t def) -> uint32_t {
        int64_t id = gguf_find_key(guf, key);
        if (id < 0) return def;
        // Some Gemma-family models store per-layer attention configs as
        // arrays (e.g. gemma4.attention.head_count_kv).  Take the first
        // element rather than asserting on ne != 1.
        if (gguf_get_kv_type(guf, id) == GGUF_TYPE_ARRAY) {
            if (gguf_get_arr_n(guf, id) == 0) return def;
            const void * arr = gguf_get_arr_data(guf, id);
            return ((const uint32_t *)arr)[0];
        }
        return (uint32_t)gguf_get_val_u32(guf, id);
    };
    auto get_f32 = [&](const char * key, float def) -> float {
        int64_t id = gguf_find_key(guf, key);
        return (id >= 0) ? gguf_get_val_f32(guf, id) : def;
    };

    // Try different key naming conventions by reading the architecture name
    // and probing all known prefixes.  Adds gemma4 (and gemma2/3 as fallbacks)
    // alongside the original llama/qwen2/qwen3next set.
    static const char * const PREFIXES[] = {
        "llama", "qwen2", "qwen3next", "gemma4", "gemma3", "gemma2",
    };
    auto try_u32 = [&](const char * suffix) -> uint32_t {
        for (const char * p : PREFIXES) {
            char key[128];
            snprintf(key, sizeof(key), "%s.%s", p, suffix);
            uint32_t v = get_u32(key, 0);
            if (v != 0) return v;
        }
        return 0;
    };
    auto try_f32 = [&](const char * suffix, float def) -> float {
        for (const char * p : PREFIXES) {
            char key[128];
            snprintf(key, sizeof(key), "%s.%s", p, suffix);
            int64_t id = gguf_find_key(guf, key);
            if (id >= 0) return gguf_get_val_f32(guf, id);
        }
        return def;
    };
    tgt.n_embd    = (int32_t)try_u32("embedding_length");
    tgt.n_head    = (int32_t)try_u32("attention.head_count");
    tgt.n_head_kv = (int32_t)try_u32("attention.head_count_kv");
    if (tgt.n_head_kv == 0) tgt.n_head_kv = tgt.n_head;
    tgt.n_ff      = (int32_t)try_u32("feed_forward_length");
    tgt.norm_eps  = try_f32("attention.layer_norm_rms_epsilon", 1e-5f);

    if (tgt.n_embd == 0 || tgt.n_head == 0) {
        fprintf(stderr, "error: could not read model hyperparameters from GGUF\n");
        fprintf(stderr, "  n_embd=%d, n_head=%d, n_head_kv=%d, n_ff=%d\n",
                tgt.n_embd, tgt.n_head, tgt.n_head_kv, tgt.n_ff);
        gguf_free(guf);
        return false;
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

    // Helper: find tensor, dequantize to F32 if needed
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
            // Use ggml dequantize for quantized types
            const struct ggml_type_traits * traits = ggml_get_type_traits(t->type);
            if (!traits || !traits->to_float) {
                fprintf(stderr, "warning: cannot dequantize tensor '%s' (type %d)\n",
                        name, (int)t->type);
                return false;
            }
            // Dequantize block by block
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

    // Load tok_embd
    if (!load_tensor_f32("token_embd.weight", tgt.tok_embd_data)) {
        fprintf(stderr, "error: missing token_embd.weight in target model\n");
        gguf_free(guf);
        ggml_free(ctx_data);
        return false;
    }

    tgt.n_vocab = (int32_t)(tgt.tok_embd_data.size() / tgt.n_embd);

    // Load output weights (may be tied to tok_embd)
    tgt.has_output = load_tensor_f32("output.weight", tgt.output_data);
    if (!tgt.has_output) {
        // Tied weights: output = tok_embd
        tgt.output_data = tgt.tok_embd_data;
        tgt.has_output = true;
        fprintf(stderr, "  Using tied output weights (same as tok_embd)\n");
    }

    // Load output norm
    tgt.has_output_norm = load_tensor_f32("output_norm.weight", tgt.output_norm_data);

    fprintf(stderr, "Target model loaded: n_embd=%d, n_vocab=%d, n_head=%d, n_head_kv=%d, n_ff=%d, norm_eps=%.2e\n",
            tgt.n_embd, tgt.n_vocab, tgt.n_head, tgt.n_head_kv, tgt.n_ff, tgt.norm_eps);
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
// GGUF export
// ---------------------------------------------------------------------------

struct eagle3_layer_weights {
    ggml_tensor * attn_norm = nullptr;
    ggml_tensor * attn_q    = nullptr;
    ggml_tensor * attn_k    = nullptr;
    ggml_tensor * attn_v    = nullptr;
    ggml_tensor * attn_out  = nullptr;
    ggml_tensor * ffn_norm  = nullptr;
    ggml_tensor * ffn_gate  = nullptr;
    ggml_tensor * ffn_up    = nullptr;
    ggml_tensor * ffn_down  = nullptr;
};

static bool save_eagle3_gguf(
        const char * output_path,
        const int32_t * layer_indices, int n_feature_layers,
        int n_embd, int n_head, int n_head_kv, int n_ff,
        float norm_eps, int n_decoder_layers,
        ggml_tensor * fc_w,
        const eagle3_layer_weights * layers) {

    struct gguf_context * guf = gguf_init_empty();
    if (!guf) {
        fprintf(stderr, "error: failed to create GGUF context\n");
        return false;
    }

    // Metadata (use u32 and array format to match converter + inference code)
    gguf_set_arr_data(guf, "eagle3.layer_indices", GGUF_TYPE_INT32, layer_indices, n_feature_layers);
    gguf_set_val_u32(guf, "eagle3.n_feature_layers", (uint32_t)n_feature_layers);
    gguf_set_val_u32(guf, "eagle3.hidden_size", (uint32_t)n_embd);
    gguf_set_val_u32(guf, "eagle3.n_head", (uint32_t)n_head);
    gguf_set_val_u32(guf, "eagle3.n_head_kv", (uint32_t)n_head_kv);
    gguf_set_val_u32(guf, "eagle3.n_ff", (uint32_t)n_ff);
    gguf_set_val_f32(guf, "eagle3.norm_eps", norm_eps);

    // Keep all tmp contexts alive until after gguf_write_to_file —
    // gguf_add_tensor only stores a pointer, so freeing the context before
    // writing causes a use-after-free crash.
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

    add_tensor("eagle3.fc.weight", fc_w);
    for (int il = 0; il < n_decoder_layers; il++) {
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "eagle3.decoder.blk.%d", il);
        char name[128];
        auto save_layer = [&](const char * suffix, ggml_tensor * t) {
            snprintf(name, sizeof(name), "%s.%s", prefix, suffix);
            add_tensor(name, t);
        };
        save_layer("attn_norm.weight",   layers[il].attn_norm);
        save_layer("attn_q.weight",      layers[il].attn_q);
        save_layer("attn_k.weight",      layers[il].attn_k);
        save_layer("attn_v.weight",      layers[il].attn_v);
        save_layer("attn_output.weight", layers[il].attn_out);
        save_layer("ffn_norm.weight",    layers[il].ffn_norm);
        save_layer("ffn_gate.weight",    layers[il].ffn_gate);
        save_layer("ffn_up.weight",      layers[il].ffn_up);
        save_layer("ffn_down.weight",    layers[il].ffn_down);
    }

    fprintf(stderr, "  writing GGUF to '%s'...\n", output_path);
    gguf_write_to_file(guf, output_path, false);
    gguf_free(guf);

    for (auto * ctx : tmp_ctxs) {
        ggml_free(ctx);
    }

    fprintf(stderr, "Saved EAGLE3 head to '%s'\n", output_path);
    return true;
}

// Backward-compatible overload for single-layer code paths
static bool save_eagle3_gguf(
        const char * output_path,
        const int32_t * layer_indices, int n_feature_layers,
        int n_embd, int n_head, int n_head_kv, int n_ff,
        float norm_eps,
        ggml_tensor * fc_w,
        ggml_tensor * attn_norm, ggml_tensor * attn_q,
        ggml_tensor * attn_k, ggml_tensor * attn_v,
        ggml_tensor * attn_out, ggml_tensor * ffn_norm,
        ggml_tensor * ffn_gate, ggml_tensor * ffn_up,
        ggml_tensor * ffn_down) {
    eagle3_layer_weights l0;
    l0.attn_norm = attn_norm; l0.attn_q = attn_q; l0.attn_k = attn_k;
    l0.attn_v = attn_v; l0.attn_out = attn_out; l0.ffn_norm = ffn_norm;
    l0.ffn_gate = ffn_gate; l0.ffn_up = ffn_up; l0.ffn_down = ffn_down;
    return save_eagle3_gguf(output_path, layer_indices, n_feature_layers,
        n_embd, n_head, n_head_kv, n_ff, norm_eps, 1, fc_w, &l0);
}

// ---------------------------------------------------------------------------
// Multi-GPU data-parallel training
// ---------------------------------------------------------------------------

struct gpu_state {
    ggml_backend_t        backend_gpu  = nullptr;
    ggml_backend_sched_t  backend_sched = nullptr;
    ggml_context *        ctx_static   = nullptr;
    ggml_context *        ctx_compute  = nullptr;
    ggml_backend_buffer_t buf_static   = nullptr;
    ggml_opt_context_t    opt_ctx      = nullptr;
    ggml_cgraph *         gf           = nullptr;
    ggml_opt_result_t     result       = nullptr;

    int n_decoder_layers = 1;

    // Single fusion FC (shared across decoder layers)
    ggml_tensor * fc_w = nullptr;

    // Per-decoder-layer trainable weights.  Size == n_decoder_layers.
    std::vector<ggml_tensor *> attn_norm_w;
    std::vector<ggml_tensor *> attn_q;
    std::vector<ggml_tensor *> attn_k;
    std::vector<ggml_tensor *> attn_v;
    std::vector<ggml_tensor *> attn_out;
    std::vector<ggml_tensor *> ffn_norm_w;
    std::vector<ggml_tensor *> ffn_gate;
    std::vector<ggml_tensor *> ffn_up;
    std::vector<ggml_tensor *> ffn_down;

    // Frozen weight tensors
    ggml_tensor * t_tok_embd    = nullptr;
    ggml_tensor * t_output      = nullptr;
    ggml_tensor * t_output_norm = nullptr;

    // Input/output tensors
    ggml_tensor * inputs  = nullptr;
    ggml_tensor * outputs = nullptr;

    // Per-GPU batch buffers
    std::vector<float> batch_inputs;
    std::vector<float> batch_labels;

    // Track which label positions were set (for targeted zeroing instead of memset)
    std::vector<int64_t> label_set_positions;

#ifdef EAGLE3_USE_NCCL
    // GPU-side AdamW optimizer state (m, v per trainable param)
    std::vector<eagle3_adamw_param> adamw_states;
#endif

    // Array of trainable param pointers for easy iteration
    std::vector<ggml_tensor *> params_list() {
        std::vector<ggml_tensor *> p;
        p.reserve(1 + (size_t) n_decoder_layers * 9);
        p.push_back(fc_w);
        for (int il = 0; il < n_decoder_layers; ++il) {
            p.push_back(attn_norm_w[il]);
            p.push_back(attn_q[il]);
            p.push_back(attn_k[il]);
            p.push_back(attn_v[il]);
            p.push_back(attn_out[il]);
            p.push_back(ffn_norm_w[il]);
            p.push_back(ffn_gate[il]);
            p.push_back(ffn_up[il]);
            p.push_back(ffn_down[il]);
        }
        return p;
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
        ggml_backend_t backend_cpu,
        int32_t feat_dim, int32_t seq_len, int32_t batch_size,
        int32_t n_embd, int32_t n_vocab, int32_t n_head, int32_t n_head_kv,
        int32_t n_ff, int32_t head_dim, float norm_eps,
        int32_t n_decoder_layers,
        bool has_output_norm,
        const std::vector<float> & tok_embd_data,
        const std::vector<float> & output_data,
        const std::vector<float> & output_norm_data,
        float grad_clip,
        std::mt19937 & rng) {
    gs.n_decoder_layers = n_decoder_layers;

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

    // Static context: fc_w + 9 trainables per decoder layer + 3 frozen + 1 input.
    // Pad with a few extra for safety.
    const int n_static_tensors = 1 + n_decoder_layers * 9 + 3 + 1 + 4;
    struct ggml_init_params ctx_static_params = {
        /*.mem_size   =*/ (size_t)n_static_tensors * ggml_tensor_overhead(),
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

    // Trainable: shared fc fusion + per-decoder-layer attention + FFN
    gs.fc_w = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, feat_dim, n_embd);
    ggml_set_name(gs.fc_w, "fc_w");
    ggml_set_param(gs.fc_w);

    gs.attn_norm_w.resize(n_decoder_layers);
    gs.attn_q.resize(n_decoder_layers);
    gs.attn_k.resize(n_decoder_layers);
    gs.attn_v.resize(n_decoder_layers);
    gs.attn_out.resize(n_decoder_layers);
    gs.ffn_norm_w.resize(n_decoder_layers);
    gs.ffn_gate.resize(n_decoder_layers);
    gs.ffn_up.resize(n_decoder_layers);
    gs.ffn_down.resize(n_decoder_layers);

    for (int il = 0; il < n_decoder_layers; il++) {
        char nm[64];
        gs.attn_norm_w[il] = ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_F32, n_embd);
        snprintf(nm, sizeof(nm), "attn_norm_w-%d", il);
        ggml_set_name(gs.attn_norm_w[il], nm);
        ggml_set_param(gs.attn_norm_w[il]);

        gs.attn_q[il] = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, n_embd);
        snprintf(nm, sizeof(nm), "attn_q-%d", il);
        ggml_set_name(gs.attn_q[il], nm);
        ggml_set_param(gs.attn_q[il]);

        gs.attn_k[il] = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, head_dim * n_head_kv);
        snprintf(nm, sizeof(nm), "attn_k-%d", il);
        ggml_set_name(gs.attn_k[il], nm);
        ggml_set_param(gs.attn_k[il]);

        gs.attn_v[il] = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, head_dim * n_head_kv);
        snprintf(nm, sizeof(nm), "attn_v-%d", il);
        ggml_set_name(gs.attn_v[il], nm);
        ggml_set_param(gs.attn_v[il]);

        gs.attn_out[il] = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, n_embd);
        snprintf(nm, sizeof(nm), "attn_out-%d", il);
        ggml_set_name(gs.attn_out[il], nm);
        ggml_set_param(gs.attn_out[il]);

        gs.ffn_norm_w[il] = ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_F32, n_embd);
        snprintf(nm, sizeof(nm), "ffn_norm_w-%d", il);
        ggml_set_name(gs.ffn_norm_w[il], nm);
        ggml_set_param(gs.ffn_norm_w[il]);

        gs.ffn_gate[il] = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, n_ff);
        snprintf(nm, sizeof(nm), "ffn_gate-%d", il);
        ggml_set_name(gs.ffn_gate[il], nm);
        ggml_set_param(gs.ffn_gate[il]);

        gs.ffn_up[il] = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, n_ff);
        snprintf(nm, sizeof(nm), "ffn_up-%d", il);
        ggml_set_name(gs.ffn_up[il], nm);
        ggml_set_param(gs.ffn_up[il]);

        gs.ffn_down[il] = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_ff, n_embd);
        snprintf(nm, sizeof(nm), "ffn_down-%d", il);
        ggml_set_name(gs.ffn_down[il], nm);
        ggml_set_param(gs.ffn_down[il]);
    }

    // Input tensor
    const int32_t input_dim = feat_dim + seq_len;
    gs.inputs = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, input_dim, batch_size);
    ggml_set_name(gs.inputs, "inputs");

    // Allocate on GPU
    gs.buf_static = ggml_backend_alloc_ctx_tensors(gs.ctx_static, backend);
    if (!gs.buf_static) {
        fprintf(stderr, "error: failed to allocate static tensors on GPU %d\n", gpu_id);
        return false;
    }

    // Set frozen weights
    ggml_backend_tensor_set(gs.t_tok_embd, tok_embd_data.data(), 0,
                            tok_embd_data.size() * sizeof(float));
    ggml_backend_tensor_set(gs.t_output, output_data.data(), 0,
                            output_data.size() * sizeof(float));
    if (gs.t_output_norm && !output_norm_data.empty()) {
        ggml_backend_tensor_set(gs.t_output_norm, output_norm_data.data(), 0,
                                output_norm_data.size() * sizeof(float));
    }

    // Initialize trainable weights
    init_weights_xavier(gs.fc_w, rng);
    for (int il = 0; il < n_decoder_layers; il++) {
        init_weights_ones(gs.attn_norm_w[il]);
        init_weights_xavier(gs.attn_q[il], rng);
        init_weights_xavier(gs.attn_k[il], rng);
        init_weights_xavier(gs.attn_v[il], rng);
        init_weights_xavier(gs.attn_out[il], rng);
        init_weights_ones(gs.ffn_norm_w[il]);
        init_weights_xavier(gs.ffn_gate[il], rng);
        init_weights_xavier(gs.ffn_up[il], rng);
        init_weights_xavier(gs.ffn_down[il], rng);
    }

    // Build forward computation graph (same as single-GPU)
    const size_t graph_size = 16384 * seq_len;
    struct ggml_init_params ctx_compute_params = {
        /*.mem_size   =*/ graph_size * ggml_tensor_overhead() + 6 * ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    gs.ctx_compute = ggml_init(ctx_compute_params);

    ggml_tensor * features_2d = ggml_view_2d(gs.ctx_compute, gs.inputs,
        feat_dim, batch_size, input_dim * sizeof(float), 0);
    ggml_set_name(features_2d, "features_2d");

    ggml_tensor * fused = ggml_mul_mat(gs.ctx_compute, gs.fc_w, features_2d);
    ggml_set_name(fused, "fused");

    // Per-layer KV history.  At step s of the unroll, k_history[il] holds
    // the concat of K projections from steps 0..s-1 with shape
    // [head_dim, n_head_kv, s, batch].  Same for V.  Real attention at
    // step s reads K/V over T_kv = s+1 positions, so Q·K^T is non-degenerate
    // for s >= 1 and the Q,K weights actually receive gradient signal.
    std::vector<ggml_tensor *> k_history(n_decoder_layers, nullptr);
    std::vector<ggml_tensor *> v_history(n_decoder_layers, nullptr);

    const float kq_scale = 1.0f / sqrtf((float) head_dim);

    ggml_tensor * h_prev = nullptr;
    std::vector<ggml_tensor *> step_logits;

    for (int s = 0; s < seq_len; s++) {
        ggml_tensor * token_f = ggml_view_2d(gs.ctx_compute, gs.inputs,
            1, batch_size, input_dim * sizeof(float), (feat_dim + s) * sizeof(float));
        ggml_tensor * token_ids_f = ggml_cont_1d(gs.ctx_compute, token_f, batch_size);
        ggml_tensor * token_ids = ggml_cast(gs.ctx_compute, token_ids_f, GGML_TYPE_I32);
        ggml_tensor * emb = ggml_get_rows(gs.ctx_compute, gs.t_tok_embd, token_ids);

        ggml_tensor * x = (s == 0)
            ? ggml_add(gs.ctx_compute, emb, fused)
            : ggml_add(gs.ctx_compute, emb, h_prev);

        for (int il = 0; il < n_decoder_layers; il++) {
            // pre-norm
            ggml_tensor * x_norm = ggml_rms_norm(gs.ctx_compute, x, norm_eps);
            x_norm = ggml_mul(gs.ctx_compute, x_norm, gs.attn_norm_w[il]);

            // QKV projections
            ggml_tensor * q_flat = ggml_mul_mat(gs.ctx_compute, gs.attn_q[il], x_norm);  // [H*D, B]
            ggml_tensor * k_flat = ggml_mul_mat(gs.ctx_compute, gs.attn_k[il], x_norm);  // [Hkv*D, B]
            ggml_tensor * v_flat = ggml_mul_mat(gs.ctx_compute, gs.attn_v[il], x_norm);  // [Hkv*D, B]

            // [D, H, 1, B] for Q (insert T=1)
            ggml_tensor * q = ggml_reshape_4d(gs.ctx_compute, q_flat, head_dim, n_head, 1, batch_size);
            // [D, Hkv, 1, B] for K, V
            ggml_tensor * k_step = ggml_reshape_4d(gs.ctx_compute, k_flat, head_dim, n_head_kv, 1, batch_size);
            ggml_tensor * v_step = ggml_reshape_4d(gs.ctx_compute, v_flat, head_dim, n_head_kv, 1, batch_size);

            // RoPE on Q and the current step's K at position s.  Matches the
            // inference path (NEOX, freq_base=10000, head_dim).  K is rotated
            // BEFORE appending to history, so the KV cache grows with
            // already-rotated keys — same accumulation semantics as
            // inference's rolling KV cache.  V is not rotated.
            //
            // Position tensor: a 1-element int32 [s], built via arange(s,s+1,1)
            // + cast(int32).  At T_q=T_k=1 the rotation broadcasts cleanly
            // across heads and batch.
            {
                ggml_tensor * pos_const = ggml_arange(gs.ctx_compute, (float) s, (float) (s + 1), 1.0f);
                pos_const = ggml_cast(gs.ctx_compute, pos_const, GGML_TYPE_I32);
                const int   rope_type = 2;       // NEOX (matches inference)
                const float freq_base = 10000.0f;
                q = ggml_rope_ext(gs.ctx_compute, q, pos_const, nullptr,
                                  head_dim, rope_type, 0,
                                  freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
                k_step = ggml_rope_ext(gs.ctx_compute, k_step, pos_const, nullptr,
                                       head_dim, rope_type, 0,
                                       freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            }

            // Append to history along axis 2 (T_kv).  ggml_concat is a real
            // copy on GPU — for seq_len=4 with 3 decoder layers that's at
            // most 12 small concats per forward pass, well under FFN cost.
            ggml_tensor * k_full = (s == 0) ? k_step : ggml_concat(gs.ctx_compute, k_history[il], k_step, 2);
            ggml_tensor * v_full = (s == 0) ? v_step : ggml_concat(gs.ctx_compute, v_history[il], v_step, 2);
            k_history[il] = k_full;  // for next step's concat
            v_history[il] = v_full;

            // Pre-expand K and V from Hkv to H heads with the INTERLEAVED GQA
            // pattern (h_q -> h_kv = h_q/r) before attention.  ggml's mul_mat
            // does support broadcasting ne[2] (heads) on the forward pass, but
            // its backward pass asserts ne[3]==1 when broadcasting (see
            // ggml.c::ggml_compute_backward at the BROADCAST branch), and our
            // training has ne[3]=batch_size > 1.  Pre-expanding sidesteps the
            // broadcast entirely so backward stays in the standard same-shape
            // path.
            const int T_kv = s + 1;
            ggml_tensor * k_expanded = k_full;  // shape [D, Hkv, T_kv, B]
            ggml_tensor * v_expanded = v_full;
            if (n_head_kv < n_head) {
                int rep = n_head / n_head_kv;
                // Collapse T_kv and B into one dim so we have room for the
                // size-1 axis we need to repeat over (ggml is 4D max).
                ggml_tensor * k_3d = ggml_reshape_3d(gs.ctx_compute, k_full, head_dim, n_head_kv, T_kv * batch_size);
                ggml_tensor * v_3d = ggml_reshape_3d(gs.ctx_compute, v_full, head_dim, n_head_kv, T_kv * batch_size);
                ggml_tensor * k_4d = ggml_reshape_4d(gs.ctx_compute, k_3d, head_dim, 1, n_head_kv, T_kv * batch_size);
                ggml_tensor * v_4d = ggml_reshape_4d(gs.ctx_compute, v_3d, head_dim, 1, n_head_kv, T_kv * batch_size);
                ggml_tensor * k_rep = ggml_repeat(gs.ctx_compute, k_4d,
                    ggml_new_tensor_4d(gs.ctx_compute, GGML_TYPE_F32, head_dim, rep, n_head_kv, T_kv * batch_size));
                ggml_tensor * v_rep = ggml_repeat(gs.ctx_compute, v_4d,
                    ggml_new_tensor_4d(gs.ctx_compute, GGML_TYPE_F32, head_dim, rep, n_head_kv, T_kv * batch_size));
                // Reshape back to 4D [D, H, T_kv, B] (interleaved: head h reads V from kv h/r)
                k_expanded = ggml_reshape_4d(gs.ctx_compute, k_rep, head_dim, n_head, T_kv, batch_size);
                v_expanded = ggml_reshape_4d(gs.ctx_compute, v_rep, head_dim, n_head, T_kv, batch_size);
            }

            // Q [D, H, 1, B], K_expanded [D, H, T_kv, B], V_expanded [D, H, T_kv, B]
            ggml_tensor * q_perm = ggml_cont(gs.ctx_compute,
                ggml_permute(gs.ctx_compute, q, 0, 2, 1, 3));            // [D, T_q=1, H, B]
            ggml_tensor * k_perm = ggml_cont(gs.ctx_compute,
                ggml_permute(gs.ctx_compute, k_expanded, 0, 2, 1, 3));   // [D, T_kv, H, B]

            ggml_tensor * kq = ggml_mul_mat(gs.ctx_compute, k_perm, q_perm); // [T_kv, T_q=1, H, B]
            ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
            ggml_tensor * kq_soft = ggml_soft_max_ext(gs.ctx_compute, kq, /*mask*/ nullptr, kq_scale, 0.0f);

            // V_perm permute: src v_expanded ne = [D, H, T_kv, B] -> want [T_kv, D, H, B]
            // ggml_permute axes that achieve this: (1, 2, 0, 3)
            ggml_tensor * v_perm = ggml_cont(gs.ctx_compute,
                ggml_permute(gs.ctx_compute, v_expanded, 1, 2, 0, 3));   // [T_kv, D, H, B]

            ggml_tensor * kqv = ggml_mul_mat(gs.ctx_compute, v_perm, kq_soft); // [D, T_q=1, H, B]
            ggml_tensor * kqv_perm = ggml_cont(gs.ctx_compute,
                ggml_permute(gs.ctx_compute, kqv, 0, 2, 1, 3));          // [D, H, T_q=1, B]
            ggml_tensor * attn = ggml_reshape_2d(gs.ctx_compute, kqv_perm, head_dim * n_head, batch_size);

            // Output projection + residual
            ggml_tensor * attn_out_proj = ggml_mul_mat(gs.ctx_compute, gs.attn_out[il], attn);
            x = ggml_add(gs.ctx_compute, x, attn_out_proj);

            // FFN
            ggml_tensor * x_ffn = ggml_rms_norm(gs.ctx_compute, x, norm_eps);
            x_ffn = ggml_mul(gs.ctx_compute, x_ffn, gs.ffn_norm_w[il]);
            ggml_tensor * g = ggml_silu(gs.ctx_compute,
                ggml_mul_mat(gs.ctx_compute, gs.ffn_gate[il], x_ffn));
            ggml_tensor * u = ggml_mul_mat(gs.ctx_compute, gs.ffn_up[il], x_ffn);
            g = ggml_mul(gs.ctx_compute, g, u);
            ggml_tensor * ffn_result = ggml_mul_mat(gs.ctx_compute, gs.ffn_down[il], g);
            x = ggml_add(gs.ctx_compute, x, ffn_result);
        }

        h_prev = x;

        ggml_tensor * logits;
        if (gs.t_output_norm) {
            ggml_tensor * normed = ggml_rms_norm(gs.ctx_compute, x, norm_eps);
            normed = ggml_mul(gs.ctx_compute, normed, gs.t_output_norm);
            logits = ggml_mul_mat(gs.ctx_compute, gs.t_output, normed);
        } else {
            logits = ggml_mul_mat(gs.ctx_compute, gs.t_output, x);
        }
        step_logits.push_back(logits);
    }

    gs.outputs = step_logits[0];
    for (int s = 1; s < seq_len; s++) {
        gs.outputs = ggml_concat(gs.ctx_compute, gs.outputs, step_logits[s], 1);
    }
    ggml_set_name(gs.outputs, "outputs");

    // Backend sched
    std::vector<ggml_backend_t> backends_vec = { gs.backend_gpu, backend_cpu };
    gs.backend_sched = ggml_backend_sched_new(
        backends_vec.data(), nullptr, (int)backends_vec.size(), graph_size, false, true);

    // Forward graph
    gs.gf = ggml_new_graph_custom(gs.ctx_compute, graph_size, /*grads=*/ true);
    ggml_build_forward_expand(gs.gf, gs.outputs);

    // Optimizer context — use opt_period=2 for GRAD-only mode.
    // After ggml_opt_reset(), opt_i=1 which is < opt_period=2, so only
    // forward+backward runs (no wasted GPU optimizer step).
    // Loss/gradients are scaled by 1/opt_period=0.5, compensated in gradient averaging.
    ggml_opt_params opt_params = ggml_opt_default_params(gs.backend_sched, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period           = 2;
    opt_params.optimizer            = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    opt_params.max_grad_norm        = grad_clip;
    opt_params.force_non_chunked_ce = true;

    gs.opt_ctx = ggml_opt_init(opt_params);
    ggml_opt_set_reuse_graphs(gs.opt_ctx, true);
    if (!gs.opt_ctx) {
        fprintf(stderr, "error: failed to initialize optimizer on GPU %d\n", gpu_id);
        return false;
    }

    gs.result = ggml_opt_result_init();

    // Allocate per-GPU batch buffers
    const int64_t n_labels = (int64_t)n_vocab * batch_size * seq_len;
    gs.batch_inputs.resize((int64_t)input_dim * batch_size);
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
    const int32_t seq_len    = params.seq_len;
    const int32_t n_embd     = tgt.n_embd;
    const int32_t n_vocab    = tgt.n_vocab;
    const int32_t n_head     = tgt.n_head;
    const int32_t n_head_kv  = tgt.n_head_kv;
    const int32_t n_ff       = tgt.n_ff;
    const int32_t head_dim   = tgt.head_dim;
    const float   norm_eps   = tgt.norm_eps;
    const int32_t n_embd_feat = (int32_t)data.header.n_embd;
    const int32_t feat_dim   = (int32_t)data.header.n_layers * n_embd_feat;
    const int32_t input_dim  = feat_dim + seq_len;

    const int64_t n_examples = (int64_t)(data.n_tokens - seq_len - 1);
    int64_t n_train = (n_examples / batch_size) * batch_size;

    // CPU backend (shared)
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

    fprintf(stderr, "\n=== Multi-GPU data-parallel training (%d GPUs) ===\n\n", n_gpu);

    // Initialize per-GPU state
    // Use the same seed for all GPUs so they start with identical weights
    std::vector<gpu_state> gpus(n_gpu);
    for (int g = 0; g < n_gpu; g++) {
        std::mt19937 rng(params.seed);  // same seed → same init on all GPUs
        if (!init_gpu_state(gpus[g], g, backend_cpu,
                            feat_dim, seq_len, batch_size,
                            n_embd, n_vocab, n_head, n_head_kv, n_ff, head_dim, norm_eps,
                            params.n_decoder_layers,
                            tgt.has_output_norm,
                            tgt.tok_embd_data, tgt.output_data, tgt.output_norm_data,
                            params.grad_clip, rng)) {
            for (int j = 0; j <= g; j++) free_gpu_state(gpus[j]);
            ggml_backend_free(backend_cpu);
            return 1;
        }
    }

    // Free target model data to save memory
    tgt.tok_embd_data.clear();    tgt.tok_embd_data.shrink_to_fit();
    tgt.output_data.clear();      tgt.output_data.shrink_to_fit();
    tgt.output_norm_data.clear(); tgt.output_norm_data.shrink_to_fit();

    // Collect trainable param arrays for easy iteration
    std::vector<std::vector<ggml_tensor *>> all_params(n_gpu);
    for (int g = 0; g < n_gpu; g++) {
        all_params[g] = gpus[g].params_list();
    }
    const int n_params = (int) all_params[0].size();

    // NCCL initialization (optional — falls back to CPU path if unavailable)
#ifdef EAGLE3_USE_NCCL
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
        // Per-GPU AdamW state (m, v on each GPU)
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
        // Read initial params from GPU 0 (needed for checkpointing)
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
        ggml_backend_free(backend_cpu);
        return 1;
    }

    // With N GPUs, each step processes n_gpu * batch_size examples
    const int64_t examples_per_step = (int64_t)n_gpu * batch_size;
    int64_t n_steps_per_epoch = n_train_actual / examples_per_step;
    if (n_steps_per_epoch <= 0) {
        n_steps_per_epoch = n_train_actual / batch_size;  // fallback to single-GPU steps
        fprintf(stderr, "warning: not enough data for %d GPUs, some GPUs may get duplicate data\n", n_gpu);
    }

    fprintf(stderr, "Train: %" PRId64 " examples, Val: %" PRId64 " examples\n", n_train_actual, n_val);
    fprintf(stderr, "Effective batch: %d (per GPU) x %d (GPUs) = %" PRId64 "\n",
            batch_size, n_gpu, examples_per_step);
    fprintf(stderr, "Steps per epoch: %" PRId64 "\n", n_steps_per_epoch);

    // LR schedule — scale lr by n_gpu (linear scaling rule)
    lr_opt lr_schedule;
    {
        int64_t total_steps = n_steps_per_epoch * params.n_epochs;
        lr_schedule.lr0          = params.lr * n_gpu;
        lr_schedule.lr_min       = params.lr * params.lr_min_ratio * n_gpu;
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

    // Example indices for shuffling
    std::vector<int64_t> indices(n_train);
    for (int64_t i = 0; i < n_train; i++) indices[i] = i;

    std::mt19937 rng(params.seed);
    int adam_iter = 1;

    const int64_t n_labels = (int64_t)n_vocab * batch_size * seq_len;

    fprintf(stderr, "\nStarting multi-GPU training...\n");
    fprintf(stderr, "  lr_peak=%.2e (scaled by %d GPUs), lr_min=%.2e, warmup=%d steps, total=%d steps\n",
            lr_schedule.lr0, n_gpu, lr_schedule.lr_min, lr_schedule.warmup_steps, lr_schedule.total_steps);
    fprintf(stderr, "  weight_decay=%.4f, grad_clip=%.1f, epochs=%d, seq_len=%d, patience=%d\n",
            params.weight_decay, params.grad_clip, params.n_epochs, seq_len, params.patience);

    const auto cleanup_training = [&]() {
#ifdef EAGLE3_USE_NCCL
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
        ggml_backend_free(backend_cpu);
    };

    int64_t t_total_start = ggml_time_us();

    for (int epoch = 0; epoch < params.n_epochs; epoch++) {
        int64_t t_epoch_start = ggml_time_us();
        lr_schedule.epoch = (unsigned)epoch;

        // Shuffle training portion
        std::shuffle(indices.begin(), indices.begin() + n_train_actual, rng);

        for (int g = 0; g < n_gpu; g++) {
            ggml_opt_result_reset(gpus[g].result);
            ggml_opt_reset(gpus[g].opt_ctx, false);
        }

        double running_loss = 0.0;
        int64_t loss_count = 0;

        for (int64_t istep = 0; istep < n_steps_per_epoch; istep++) {
            // 1. Fill per-GPU input data in parallel (different shards)
            int64_t t_batch_start = ggml_time_us();
            {
                std::vector<std::thread> fill_threads;
                fill_threads.reserve(n_gpu);
                for (int g = 0; g < n_gpu; g++) {
                    fill_threads.emplace_back([&, g]() {
                        // Zero only previously-set label positions (not the full 1.24GB buffer)
                        for (int64_t pos : gpus[g].label_set_positions) {
                            gpus[g].batch_labels[pos] = 0.0f;
                        }
                        gpus[g].label_set_positions.clear();

                        for (int32_t b = 0; b < batch_size; b++) {
                            int64_t global_idx = istep * examples_per_step + g * batch_size + b;
                            if (global_idx >= n_train_actual) {
                                global_idx = global_idx % n_train_actual;
                            }
                            int64_t idx = indices[global_idx];

                            memcpy(&gpus[g].batch_inputs[b * input_dim],
                                   &data.features[idx * feat_dim],
                                   feat_dim * sizeof(float));

                            for (int s = 0; s < seq_len; s++) {
                                gpus[g].batch_inputs[b * input_dim + feat_dim + s] = (float)data.tokens[idx + s + 1];
                            }

                            for (int s = 0; s < seq_len; s++) {
                                int32_t target = data.tokens[idx + s + 2];
                                if (target >= 0 && target < n_vocab) {
                                    int64_t label_pos = (int64_t)(s * batch_size + b) * n_vocab + target;
                                    gpus[g].batch_labels[label_pos] = 1.0f;
                                    gpus[g].label_set_positions.push_back(label_pos);
                                }
                            }
                        }
                    });
                }
                for (auto & t : fill_threads) t.join();
            }
            int64_t t_batch_end = ggml_time_us();

            // 2. Parallel forward+backward on all GPUs
            int64_t t_gpu_start = ggml_time_us();
            std::vector<std::thread> threads;
            threads.reserve(n_gpu);
            std::atomic<float> total_loss{0.0f};

            for (int g = 0; g < n_gpu; g++) {
                threads.emplace_back([&, g]() {
                    ggml_backend_tensor_set(gpus[g].inputs, gpus[g].batch_inputs.data(), 0,
                                            gpus[g].batch_inputs.size() * sizeof(float));

                    ggml_opt_prepare_alloc(gpus[g].opt_ctx, gpus[g].ctx_compute, gpus[g].gf,
                                           gpus[g].inputs, gpus[g].outputs);
                    ggml_opt_alloc(gpus[g].opt_ctx, /*backward=*/true);

                    ggml_tensor * labels = ggml_opt_labels(gpus[g].opt_ctx);
                    if (labels) {
                        ggml_backend_tensor_set(labels, gpus[g].batch_labels.data(), 0,
                                                n_labels * sizeof(float));
                    }

                    ggml_opt_eval(gpus[g].opt_ctx, gpus[g].result);
                    if (ggml_opt_last_compute_status(gpus[g].opt_ctx) != GGML_STATUS_SUCCESS) {
                        return;
                    }

                    float batch_loss = ggml_opt_result_loss_last(gpus[g].result);
                    // Atomic float add
                    float expected = total_loss.load();
                    while (!total_loss.compare_exchange_weak(expected, expected + batch_loss)) {}
                });
            }
            for (auto & t : threads) t.join();
            for (int g = 0; g < n_gpu; g++) {
                if (ggml_opt_last_compute_status(gpus[g].opt_ctx) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "error: optimizer compute failed on GPU %d (%d)\n",
                            g, (int) ggml_opt_last_compute_status(gpus[g].opt_ctx));
                    cleanup_training();
                    return 1;
                }
            }

            int64_t t_gpu_end = ggml_time_us();

            int64_t t_sync_start, t_sync_end, t_adamw_start, t_adamw_end, t_bcast_start, t_bcast_end;
            float lr = lr_schedule.get_lr();
            lr_schedule.step++;

#ifdef EAGLE3_USE_NCCL
            if (use_nccl) {
                // 3. NCCL AllReduce gradients in-place on all GPUs
                t_sync_start = ggml_time_us();

                ncclGroupStart();
                for (int g = 0; g < n_gpu; g++) {
                    cudaSetDevice(g);
                    for (int p = 0; p < n_params; p++) {
                        ggml_tensor * grad = ggml_opt_grad_acc(gpus[g].opt_ctx, all_params[g][p]);
                        if (!grad) { continue; }
                        ncclAllReduce(grad->data, grad->data, ggml_nelements(grad),
                                     ncclFloat32, ncclAvg, nccl_comms[g], nccl_streams[g]);
                    }
                }
                ncclGroupEnd();

                for (int g = 0; g < n_gpu; g++) {
                    cudaSetDevice(g);
                    cudaStreamSynchronize(nccl_streams[g]);
                }
                t_sync_end = ggml_time_us();

                // 4. GPU-side AdamW on all GPUs (all have identical averaged grads)
                t_adamw_start = ggml_time_us();

                for (int g = 0; g < n_gpu; g++) {
                    cudaSetDevice(g);
                    for (int p = 0; p < n_params; p++) {
                        ggml_tensor * grad = ggml_opt_grad_acc(gpus[g].opt_ctx, all_params[g][p]);
                        if (!grad) { continue; }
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

                t_adamw_end = ggml_time_us();
                t_bcast_start = t_bcast_end = t_adamw_end; // no broadcast needed

                // 5. Reset opt_i for next batch
                for (int g = 0; g < n_gpu; g++) {
                    ggml_opt_reset(gpus[g].opt_ctx, /*optimizer=*/false);
                }
            } else
#endif
            {
                // CPU fallback: read gradients, average, AdamW, broadcast
                t_sync_start = ggml_time_us();

                // 3. Read gradients from all GPUs in parallel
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

                // 4. Average gradients across GPUs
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
                t_sync_end = ggml_time_us();

                // 5. Manual AdamW step on CPU
                t_adamw_start = ggml_time_us();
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
                t_adamw_end = ggml_time_us();

                // 6. Broadcast updated params to all GPUs
                t_bcast_start = ggml_time_us();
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
                t_bcast_end = ggml_time_us();

                // 7. Reset opt_i for next batch
                for (int g = 0; g < n_gpu; g++) {
                    ggml_opt_reset(gpus[g].opt_ctx, /*optimizer=*/false);
                }
            }

            // Track loss — multiply by 2 to compensate for opt_period=2 scaling
            float avg_batch_loss = total_loss.load() * 2.0f / (float)n_gpu;
            running_loss += (double)avg_batch_loss;
            loss_count++;

            if ((istep + 1) % 10 == 0 || istep == n_steps_per_epoch - 1) {
                double avg_loss = running_loss / (double)loss_count;
                double elapsed = (double)(ggml_time_us() - t_epoch_start) / 1e6;
                double examples_per_sec = (double)((istep + 1) * examples_per_step) / elapsed;

                double t_batch_ms = (double)(t_batch_end - t_batch_start) / 1000.0;
                double t_gpu_ms  = (double)(t_gpu_end - t_gpu_start) / 1000.0;
                double t_sync_ms = (double)(t_sync_end - t_sync_start) / 1000.0;
                double t_adamw_ms = (double)(t_adamw_end - t_adamw_start) / 1000.0;
                double t_bcast_ms = (double)(t_bcast_end - t_bcast_start) / 1000.0;

                fprintf(stderr, "\r  epoch %d/%d  step %" PRId64 "/%" PRId64
                        "  loss=%.4f  lr=%.2e  %.0f ex/s [batch=%.0f gpu=%.0f sync=%.0f adamw=%.0f bcast=%.0f ms]",
                        epoch + 1, params.n_epochs,
                        istep + 1, n_steps_per_epoch,
                        avg_loss, lr, examples_per_sec,
                        t_batch_ms, t_gpu_ms, t_sync_ms, t_adamw_ms, t_bcast_ms);
            }
        }
        fprintf(stderr, "\n");

        // Save end-of-epoch checkpoint BEFORE running validation.  Validation
        // on a single GPU with the multi-layer real-attention graph can take
        // hours, and pulling a head before val finishes lets us calibrate the
        // architecture early.  We always overwrite output_path here; if val
        // afterwards shows improvement, best_output_path gets a separate copy.
        {
            fprintf(stderr, "  saving end-of-epoch checkpoint to %s\n", params.output_path.c_str());
            std::vector<eagle3_layer_weights> ep_layers(params.n_decoder_layers);
            for (int il = 0; il < params.n_decoder_layers; ++il) {
                ep_layers[il].attn_norm = gpus[0].attn_norm_w[il];
                ep_layers[il].attn_q    = gpus[0].attn_q[il];
                ep_layers[il].attn_k    = gpus[0].attn_k[il];
                ep_layers[il].attn_v    = gpus[0].attn_v[il];
                ep_layers[il].attn_out  = gpus[0].attn_out[il];
                ep_layers[il].ffn_norm  = gpus[0].ffn_norm_w[il];
                ep_layers[il].ffn_gate  = gpus[0].ffn_gate[il];
                ep_layers[il].ffn_up    = gpus[0].ffn_up[il];
                ep_layers[il].ffn_down  = gpus[0].ffn_down[il];
            }
            save_eagle3_gguf(
                params.output_path.c_str(),
                data.header.layer_indices, (int)data.header.n_layers,
                n_embd, n_head, n_head_kv, n_ff, norm_eps,
                params.n_decoder_layers,
                gpus[0].fc_w, ep_layers.data());
        }

        // Validation (GPU 0 only)
        if (n_val > 0) {
            int64_t n_val_batches = n_val / batch_size;
            double val_loss = 0.0;
            int64_t val_count = 0;

            ggml_opt_result_t result_val = ggml_opt_result_init();

            for (int64_t ibatch = 0; ibatch < n_val_batches; ibatch++) {
                // Zero only previously-set label positions
                for (int64_t pos : gpus[0].label_set_positions) {
                    gpus[0].batch_labels[pos] = 0.0f;
                }
                gpus[0].label_set_positions.clear();

                for (int32_t b = 0; b < batch_size; b++) {
                    int64_t idx = indices[n_train_actual + ibatch * batch_size + b];

                    memcpy(&gpus[0].batch_inputs[b * input_dim],
                           &data.features[idx * feat_dim],
                           feat_dim * sizeof(float));

                    for (int s = 0; s < seq_len; s++) {
                        gpus[0].batch_inputs[b * input_dim + feat_dim + s] = (float)data.tokens[idx + s + 1];
                    }

                    for (int s = 0; s < seq_len; s++) {
                        int32_t target = data.tokens[idx + s + 2];
                        if (target >= 0 && target < n_vocab) {
                            int64_t label_pos = (int64_t)(s * batch_size + b) * n_vocab + target;
                            gpus[0].batch_labels[label_pos] = 1.0f;
                            gpus[0].label_set_positions.push_back(label_pos);
                        }
                    }
                }

                ggml_backend_tensor_set(gpus[0].inputs, gpus[0].batch_inputs.data(), 0,
                                        gpus[0].batch_inputs.size() * sizeof(float));

                ggml_opt_prepare_alloc(gpus[0].opt_ctx, gpus[0].ctx_compute, gpus[0].gf,
                                       gpus[0].inputs, gpus[0].outputs);
                ggml_opt_alloc(gpus[0].opt_ctx, /*backward=*/false);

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

                // Multiply by 2 to compensate for opt_period=2 loss scaling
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
                    std::vector<eagle3_layer_weights> save_layers(params.n_decoder_layers);
                    for (int il = 0; il < params.n_decoder_layers; ++il) {
                        save_layers[il].attn_norm = gpus[0].attn_norm_w[il];
                        save_layers[il].attn_q    = gpus[0].attn_q[il];
                        save_layers[il].attn_k    = gpus[0].attn_k[il];
                        save_layers[il].attn_v    = gpus[0].attn_v[il];
                        save_layers[il].attn_out  = gpus[0].attn_out[il];
                        save_layers[il].ffn_norm  = gpus[0].ffn_norm_w[il];
                        save_layers[il].ffn_gate  = gpus[0].ffn_gate[il];
                        save_layers[il].ffn_up    = gpus[0].ffn_up[il];
                        save_layers[il].ffn_down  = gpus[0].ffn_down[il];
                    }
                    save_eagle3_gguf(
                        best_output_path.c_str(),
                        data.header.layer_indices, (int)data.header.n_layers,
                        n_embd, n_head, n_head_kv, n_ff, norm_eps,
                        params.n_decoder_layers,
                        gpus[0].fc_w, save_layers.data());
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

            ggml_opt_result_free(result_val);
            ggml_opt_reset(gpus[0].opt_ctx, false);
        }

        double epoch_time = (double)(ggml_time_us() - t_epoch_start) / 1e6;
        fprintf(stderr, "  epoch %d complete in %.1fs\n", epoch + 1, epoch_time);
    }

    double total_time = (double)(ggml_time_us() - t_total_start) / 1e6;
    fprintf(stderr, "\nTraining complete in %.1fs\n", total_time);

    // Export final model
    fprintf(stderr, "Exporting trained weights...\n");
    std::vector<eagle3_layer_weights> save_layers(params.n_decoder_layers);
    for (int il = 0; il < params.n_decoder_layers; ++il) {
        save_layers[il].attn_norm = gpus[0].attn_norm_w[il];
        save_layers[il].attn_q    = gpus[0].attn_q[il];
        save_layers[il].attn_k    = gpus[0].attn_k[il];
        save_layers[il].attn_v    = gpus[0].attn_v[il];
        save_layers[il].attn_out  = gpus[0].attn_out[il];
        save_layers[il].ffn_norm  = gpus[0].ffn_norm_w[il];
        save_layers[il].ffn_gate  = gpus[0].ffn_gate[il];
        save_layers[il].ffn_up    = gpus[0].ffn_up[il];
        save_layers[il].ffn_down  = gpus[0].ffn_down[il];
    }
    bool saved = save_eagle3_gguf(
        params.output_path.c_str(),
        data.header.layer_indices, (int)data.header.n_layers,
        n_embd, n_head, n_head_kv, n_ff, norm_eps,
        params.n_decoder_layers,
        gpus[0].fc_w, save_layers.data());

    if (!saved) {
        fprintf(stderr, "error: failed to save GGUF output\n");
    }

    // Cleanup
    cleanup_training();

    fprintf(stderr, "Done!\n");
    return saved ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shard Manager — downloads/caches shards from S3
// ---------------------------------------------------------------------------

struct shard_manager {
    std::vector<std::string> shard_paths;  // from manifest (local paths or s3:// URLs)
    std::string cache_dir;
    std::string s3_endpoint;
    std::thread prefetch_thread;
    std::atomic<bool> prefetch_done{true};

    bool load_manifest(const std::string & manifest_path) {
        FILE * f = fopen(manifest_path.c_str(), "r");
        if (!f) { return false; }
        char line[4096];
        while (fgets(line, sizeof(line), f)) {
            std::string s(line);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) { s.pop_back(); }
            if (!s.empty()) { shard_paths.push_back(s); }
        }
        fclose(f);
        return !shard_paths.empty();
    }

    bool is_s3(const std::string & path) { return path.substr(0, 5) == "s3://"; }

    std::string local_path(int idx) {
        if (!is_s3(shard_paths[idx])) { return shard_paths[idx]; }
        // Extract filename from S3 path
        auto slash = shard_paths[idx].rfind('/');
        std::string fname = (slash != std::string::npos) ? shard_paths[idx].substr(slash + 1) : shard_paths[idx];
        return cache_dir + "/" + fname;
    }

    std::string token_path(int idx) {
        std::string fp = shard_paths[idx];
        // Replace .features with .tokens
        auto dot = fp.rfind(".features");
        if (dot != std::string::npos) { fp.replace(dot, 9, ".tokens"); }
        else { fp += ".tokens"; }

        if (!is_s3(shard_paths[idx])) { return fp; }
        auto slash = fp.rfind('/');
        std::string fname = (slash != std::string::npos) ? fp.substr(slash + 1) : fp;
        return cache_dir + "/" + fname;
    }

    bool download(const std::string & s3_path, const std::string & local) {
        // Try full path first (pip install --user), fallback to PATH
        std::string aws_bin = std::string(getenv("HOME") ? getenv("HOME") : "") + "/.local/bin/aws";
        if (access(aws_bin.c_str(), X_OK) != 0) { aws_bin = "aws"; }
        std::string cmd = aws_bin + " s3 cp";
        if (!s3_endpoint.empty()) { cmd += " --endpoint-url " + s3_endpoint; }
        cmd += " " + s3_path + " " + local;
        fprintf(stderr, "    $ %s\n", cmd.c_str());
        return system(cmd.c_str()) == 0;
    }

    bool ensure_local(int idx) {
        if (!is_s3(shard_paths[idx])) { return true; }

        std::string feat_local = local_path(idx);
        std::string tok_s3 = shard_paths[idx];
        auto dot = tok_s3.rfind(".features");
        if (dot != std::string::npos) { tok_s3.replace(dot, 9, ".tokens"); }
        std::string tok_local = token_path(idx);

        if (access(feat_local.c_str(), F_OK) == 0 && access(tok_local.c_str(), F_OK) == 0) {
            return true;  // already cached
        }

        fprintf(stderr, "  Downloading shard %d from S3...\n", idx);
        if (!download(shard_paths[idx], feat_local)) { return false; }
        if (!download(tok_s3, tok_local)) { return false; }
        return true;
    }

    void prefetch(int idx) {
        if (prefetch_thread.joinable()) { prefetch_thread.join(); }
        prefetch_done = false;
        prefetch_thread = std::thread([this, idx]() {
            ensure_local(idx);
            prefetch_done = true;
        });
    }

    void wait_prefetch() {
        if (prefetch_thread.joinable()) { prefetch_thread.join(); }
    }

    void release(int idx) {
        if (!is_s3(shard_paths[idx])) { return; }
        std::string feat = local_path(idx);
        std::string tok = token_path(idx);
        unlink(feat.c_str());
        unlink(tok.c_str());
    }

    void shuffle(std::mt19937 & rng) {
        std::shuffle(shard_paths.begin(), shard_paths.end(), rng);
    }

    int n_shards() const { return (int)shard_paths.size(); }
};

// Forward declare shard training function
static int train_sharded(const train_params & params, target_model & tgt);

int main(int argc, char ** argv) {
    train_params params;
    if (!parse_args(argc, argv, params)) {
        return 1;
    }

    if (params.n_threads <= 0) {
        params.n_threads = std::max(1, (int)std::thread::hardware_concurrency() / 2);
    }

    // Dispatch to sharded training if manifest provided
    if (!params.shard_manifest.empty()) {
        target_model tgt;
        if (!load_target_model(params.model_path, tgt)) { return 1; }
        return train_sharded(params, tgt);
    }

    // -----------------------------------------------------------------------
    // 1. Load training data
    // -----------------------------------------------------------------------
    training_data data;
    if (!load_training_data(params.features_path, params.tokens_path, data)) {
        return 1;
    }

    const int32_t seq_len = params.seq_len;

    if (data.n_tokens < (uint64_t)(seq_len + 1)) {
        fprintf(stderr, "error: need at least %d tokens for seq_len=%d training\n",
                seq_len + 1, seq_len);
        return 1;
    }

    // Token index is shifted by 1 to match inference alignment:
    // In inference: features come from position S, but the input token is token[S+1]
    //   (the just-generated token). So EAGLE3 sees features[S] + token[S+1] → predict token[S+2].
    // In training: features[idx] + token[idx+1] → predict token[idx+2]
    //   Step 0: FC(features[idx]) + embed(token[idx+1]) → predict token[idx+2]
    //   Step k: h_{k-1} + embed(token[idx+k+1]) → predict token[idx+k+2]
    // Need: idx + seq_len + 1 < n_tokens, so n_examples = n_tokens - seq_len - 1
    const int64_t n_examples = (int64_t)(data.n_tokens - seq_len - 1);
    const int32_t n_embd_feat = (int32_t)data.header.n_embd;
    const int32_t feat_dim = (int32_t)data.header.n_layers * n_embd_feat;

    fprintf(stderr, "Training examples: %" PRId64 " (seq_len=%d, feat_dim=%d)\n", n_examples, seq_len, feat_dim);

    // -----------------------------------------------------------------------
    // 2. Load target model weights from GGUF
    // -----------------------------------------------------------------------
    target_model tgt;
    if (!load_target_model(params.model_path, tgt)) {
        return 1;
    }

    const int32_t n_embd    = tgt.n_embd;
    const int32_t n_head    = tgt.n_head;
    const int32_t n_head_kv = tgt.n_head_kv;
    const int32_t n_ff      = tgt.n_ff;
    const int32_t n_vocab   = tgt.n_vocab;
    const int32_t head_dim  = tgt.head_dim;
    const float   norm_eps  = tgt.norm_eps;

    if (n_embd != n_embd_feat) {
        fprintf(stderr, "error: model n_embd=%d does not match features n_embd=%d\n",
                n_embd, n_embd_feat);
        return 1;
    }

    // -----------------------------------------------------------------------
    // Multi-GPU dispatch
    // -----------------------------------------------------------------------
    // Always go through the multi-GPU code path — even at n_gpu=1 — because
    // the legacy single-GPU graph below uses the old V-passthrough attention
    // and ignores --n-decoder-layers.  At n_gpu=1, NCCL still initializes
    // (or falls back to CPU sync, which is a no-op when there's only one GPU).
    if (true) {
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

        if (n_gpu >= 1) {
            // Route through train_multi_gpu even at n_gpu=1.  The legacy
            // train_single_gpu path below uses an old V-passthrough graph
            // that doesn't exercise Q·K·softmax·V or honour --n-decoder-layers,
            // so single-GPU runs would silently train the wrong architecture.
            // train_multi_gpu's NCCL init falls back gracefully at n_gpu=1.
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

    // Initialize backends: GPU (primary) + CPU (fallback), or CPU-only
    ggml_backend_t backend_gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    ggml_backend_t backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend_cpu) {
        fprintf(stderr, "error: failed to create CPU backend\n");
        return 1;
    }

    // Set CPU thread count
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

    ggml_backend_t backend = backends[0]; // primary backend for tensor allocation

    // Static context: trainable EAGLE3 weights + frozen target weights + inputs
    // Count: 10 trainable + 3 frozen (tok_embd, output, output_norm) + 1 inputs = 14
    const int n_static_tensors = 16;
    struct ggml_init_params ctx_static_params = {
        /*.mem_size   =*/ (size_t)n_static_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_static = ggml_init(ctx_static_params);

    // --- Frozen target weights (not marked as param) ---
    ggml_tensor * t_tok_embd = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(t_tok_embd, "tok_embd");

    ggml_tensor * t_output = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(t_output, "output");

    ggml_tensor * t_output_norm = nullptr;
    if (tgt.has_output_norm) {
        t_output_norm = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, n_embd);
        ggml_set_name(t_output_norm, "output_norm");
    }

    // --- Trainable EAGLE3 weights ---
    ggml_tensor * fc_w = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, feat_dim, n_embd);
    ggml_set_name(fc_w, "fc_w");
    ggml_set_param(fc_w);

    ggml_tensor * attn_norm_w = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, n_embd);
    ggml_set_name(attn_norm_w, "attn_norm_w");
    ggml_set_param(attn_norm_w);

    ggml_tensor * attn_q = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_embd);
    ggml_set_name(attn_q, "attn_q");
    ggml_set_param(attn_q);

    ggml_tensor * attn_k = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, head_dim * n_head_kv);
    ggml_set_name(attn_k, "attn_k");
    ggml_set_param(attn_k);

    ggml_tensor * attn_v = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, head_dim * n_head_kv);
    ggml_set_name(attn_v, "attn_v");
    ggml_set_param(attn_v);

    ggml_tensor * attn_out = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_embd);
    ggml_set_name(attn_out, "attn_out");
    ggml_set_param(attn_out);

    ggml_tensor * ffn_norm_w = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, n_embd);
    ggml_set_name(ffn_norm_w, "ffn_norm_w");
    ggml_set_param(ffn_norm_w);

    ggml_tensor * ffn_gate = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_ff);
    ggml_set_name(ffn_gate, "ffn_gate");
    ggml_set_param(ffn_gate);

    ggml_tensor * ffn_up = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_ff);
    ggml_set_name(ffn_up, "ffn_up");
    ggml_set_param(ffn_up);

    ggml_tensor * ffn_down = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_ff, n_embd);
    ggml_set_name(ffn_down, "ffn_down");
    ggml_set_param(ffn_down);

    // --- Input tensor ---
    // Packed: [feat_dim + seq_len, batch_size]
    // First feat_dim floats = features, next seq_len floats = token IDs (as float, cast to i32)
    const int32_t input_dim = feat_dim + seq_len;
    ggml_tensor * inputs = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, input_dim, batch_size);
    ggml_set_name(inputs, "inputs");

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

    // Free the loaded target data to save memory
    tgt.tok_embd_data.clear();
    tgt.tok_embd_data.shrink_to_fit();
    tgt.output_data.clear();
    tgt.output_data.shrink_to_fit();
    tgt.output_norm_data.clear();
    tgt.output_norm_data.shrink_to_fit();

    // Initialize trainable weights
    std::mt19937 rng(params.seed);
    init_weights_xavier(fc_w, rng);
    init_weights_ones(attn_norm_w);
    init_weights_xavier(attn_q, rng);
    init_weights_xavier(attn_k, rng);
    init_weights_xavier(attn_v, rng);
    init_weights_xavier(attn_out, rng);
    init_weights_ones(ffn_norm_w);
    init_weights_xavier(ffn_gate, rng);
    init_weights_xavier(ffn_up, rng);
    init_weights_xavier(ffn_down, rng);

    // Resume from checkpoint if requested
    if (!params.resume_path.empty()) {
        fprintf(stderr, "Resuming from checkpoint: %s\n", params.resume_path.c_str());
        struct gguf_init_params gp = { /*.no_alloc =*/ false, /*.ctx =*/ nullptr };
        ggml_context * resume_ctx = nullptr;
        gp.ctx = &resume_ctx;
        struct gguf_context * guf = gguf_init_from_file(params.resume_path.c_str(), gp);
        if (guf && resume_ctx) {
            auto load_tensor = [&](ggml_tensor * dst, const char * name) {
                ggml_tensor * src = ggml_get_tensor(resume_ctx, name);
                if (src && ggml_nelements(src) == ggml_nelements(dst)) {
                    ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
                } else {
                    fprintf(stderr, "  warning: tensor '%s' not found or size mismatch in checkpoint\n", name);
                }
            };
            load_tensor(fc_w, "eagle3.fc.weight");
            load_tensor(attn_norm_w, "eagle3.decoder.blk.0.attn_norm.weight");
            load_tensor(attn_q, "eagle3.decoder.blk.0.attn_q.weight");
            load_tensor(attn_k, "eagle3.decoder.blk.0.attn_k.weight");
            load_tensor(attn_v, "eagle3.decoder.blk.0.attn_v.weight");
            load_tensor(attn_out, "eagle3.decoder.blk.0.attn_output.weight");
            load_tensor(ffn_norm_w, "eagle3.decoder.blk.0.ffn_norm.weight");
            load_tensor(ffn_gate, "eagle3.decoder.blk.0.ffn_gate.weight");
            load_tensor(ffn_up, "eagle3.decoder.blk.0.ffn_up.weight");
            load_tensor(ffn_down, "eagle3.decoder.blk.0.ffn_down.weight");
            gguf_free(guf);
            ggml_free(resume_ctx);
            fprintf(stderr, "  checkpoint loaded successfully\n");
        } else {
            fprintf(stderr, "  warning: failed to load checkpoint, using xavier init\n");
        }
    }

    // -----------------------------------------------------------------------
    // 4. Build forward computation graph (multi-step unrolled)
    // -----------------------------------------------------------------------
    // Each step shares decoder weights but produces separate logits.
    // Step 0: FC(features) + embed(token[0]) -> decoder -> logits[0], hidden h0
    // Step s: h_{s-1} + embed(token[s]) -> decoder -> logits[s], hidden h_s
    // Output: concat(logits[0..seq_len-1]) = [n_vocab, batch_size * seq_len]
    //
    // The optimizer builds forward + backward + optimizer graphs in ctx_compute.
    // With seq_len steps unrolled, we need more tensor slots.
    const size_t graph_size = 16384 * seq_len;
    struct ggml_init_params ctx_compute_params = {
        /*.mem_size   =*/ graph_size * ggml_tensor_overhead() + 6 * ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_compute = ggml_init(ctx_compute_params);

    // Extract features from packed input: [feat_dim, batch_size]
    ggml_tensor * features_2d = ggml_view_2d(ctx_compute, inputs,
        feat_dim, batch_size,
        input_dim * sizeof(float), 0);
    ggml_set_name(features_2d, "features_2d");

    // FC projection: [n_embd, batch_size]
    ggml_tensor * fused = ggml_mul_mat(ctx_compute, fc_w, features_2d);
    ggml_set_name(fused, "fused");

    // Build multi-step forward graph
    ggml_tensor * h_prev = nullptr;
    std::vector<ggml_tensor *> step_logits;

    for (int s = 0; s < seq_len; s++) {
        // Extract token ID for step s from packed input
        ggml_tensor * token_f = ggml_view_2d(ctx_compute, inputs,
            1, batch_size,
            input_dim * sizeof(float),
            (feat_dim + s) * sizeof(float));
        ggml_tensor * token_ids_f = ggml_cont_1d(ctx_compute, token_f, batch_size);
        ggml_tensor * token_ids = ggml_cast(ctx_compute, token_ids_f, GGML_TYPE_I32);

        // Embedding lookup: [n_embd, batch_size]
        ggml_tensor * emb = ggml_get_rows(ctx_compute, t_tok_embd, token_ids);

        // Combine: FC fused (step 0) or previous hidden state (steps 1+)
        ggml_tensor * x;
        if (s == 0) {
            x = ggml_add(ctx_compute, emb, fused);
        } else {
            x = ggml_add(ctx_compute, emb, h_prev);
        }

        // --- Transformer decoder block (shared weights) ---

        // Self-attention
        ggml_tensor * x_norm = ggml_rms_norm(ctx_compute, x, norm_eps);
        x_norm = ggml_mul(ctx_compute, x_norm, attn_norm_w);

        ggml_tensor * q = ggml_mul_mat(ctx_compute, attn_q, x_norm);
        ggml_tensor * k = ggml_mul_mat(ctx_compute, attn_k, x_norm);
        ggml_tensor * v = ggml_mul_mat(ctx_compute, attn_v, x_norm);

        // Single-token attention: softmax([1x1]) = 1.0, output = V with GQA
        // broadcast.  Use INTERLEAVED expansion (h_q -> h_kv = h_q/r) via 4D
        // reshape so trained out_proj weights match inference's mul_mat
        // broadcast layout.  ggml_repeat on a 3D V tiles instead.
        ggml_tensor * attn_result;
        if (n_head_kv < n_head) {
            int repeat_factor = n_head / n_head_kv;
            ggml_tensor * v_4d = ggml_reshape_4d(ctx_compute, v, head_dim, 1, n_head_kv, batch_size);
            ggml_tensor * v_rep = ggml_repeat(ctx_compute, v_4d,
                ggml_new_tensor_4d(ctx_compute, GGML_TYPE_F32, head_dim, repeat_factor, n_head_kv, batch_size));
            attn_result = ggml_reshape_2d(ctx_compute, v_rep, head_dim * n_head, batch_size);
        } else {
            attn_result = v;
        }
        attn_result = ggml_mul_mat(ctx_compute, attn_out, attn_result);
        x = ggml_add(ctx_compute, x, attn_result);

        // FFN
        ggml_tensor * x_ffn = ggml_rms_norm(ctx_compute, x, norm_eps);
        x_ffn = ggml_mul(ctx_compute, x_ffn, ffn_norm_w);

        ggml_tensor * g = ggml_silu(ctx_compute, ggml_mul_mat(ctx_compute, ffn_gate, x_ffn));
        ggml_tensor * u = ggml_mul_mat(ctx_compute, ffn_up, x_ffn);
        g = ggml_mul(ctx_compute, g, u);
        ggml_tensor * ffn_result = ggml_mul_mat(ctx_compute, ffn_down, g);
        x = ggml_add(ctx_compute, x, ffn_result);

        // Save hidden state for next step
        h_prev = x;

        // LM Head -> logits for this step: [n_vocab, batch_size]
        ggml_tensor * logits;
        if (t_output_norm) {
            ggml_tensor * normed = ggml_rms_norm(ctx_compute, x, norm_eps);
            normed = ggml_mul(ctx_compute, normed, t_output_norm);
            logits = ggml_mul_mat(ctx_compute, t_output, normed);
        } else {
            logits = ggml_mul_mat(ctx_compute, t_output, x);
        }

        step_logits.push_back(logits);

        // Q, K are dead in single-token attention but keep refs for graph inclusion
        (void)q;
        (void)k;
    }

    // Concatenate logits from all steps: [n_vocab, batch_size * seq_len]
    ggml_tensor * outputs = step_logits[0];
    for (int s = 1; s < seq_len; s++) {
        outputs = ggml_concat(ctx_compute, outputs, step_logits[s], 1);
    }
    ggml_set_name(outputs, "outputs");
    // outputs shape: [n_vocab, batch_size * seq_len]

    // -----------------------------------------------------------------------
    // 5. Set up optimizer and train
    // -----------------------------------------------------------------------

    ggml_backend_sched_t backend_sched = ggml_backend_sched_new(
        backends.data(), nullptr, (int)backends.size(), graph_size, false, true);

    lr_opt lr_schedule;  // initialized after train/val split (needs batches_per_epoch)

    // Build forward graph
    ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute, graph_size, /*grads=*/ true);
    ggml_build_forward_expand(gf, outputs);

    ggml_opt_params opt_params = ggml_opt_default_params(backend_sched, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    // Use dynamic graphs (don't set ctx_compute/inputs/outputs here)
    // — provide them via ggml_opt_prepare_alloc per-batch instead
    const int32_t grad_accum = params.grad_accum;
    opt_params.opt_period           = grad_accum;  // accumulate gradients over N evals before optimizer step
    opt_params.get_opt_pars         = common_opt_lr_pars;
    opt_params.get_opt_pars_ud      = &lr_schedule;
    opt_params.optimizer            = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    opt_params.max_grad_norm        = params.grad_clip;
    opt_params.force_non_chunked_ce = true; // chunked CE backward graph too large for 151K vocab

    ggml_opt_context_t opt_ctx = ggml_opt_init(opt_params);
    ggml_opt_set_reuse_graphs(opt_ctx, true);  // build backward graph once, reuse across batches
    if (!opt_ctx) {
        fprintf(stderr, "error: failed to initialize optimizer\n");
        ggml_backend_sched_free(backend_sched);
        ggml_free(ctx_compute);
        ggml_backend_buffer_free(buf_static);
        for (auto * b : backends) ggml_backend_free(b);
        ggml_free(ctx_static);
        return 1;
    }

    // Prepare batch buffers — dense one-hot labels for non-chunked cross-entropy
    // Labels: [n_vocab, batch_size * seq_len] — one target per step per sample
    const int64_t n_labels = (int64_t)n_vocab * batch_size * seq_len;
    std::vector<float> batch_labels(n_labels, 0.0f);
    std::vector<float> batch_inputs((int64_t)input_dim * batch_size);
    std::vector<int64_t> label_set_positions;

    // Example indices for shuffling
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

    // Initialize LR schedule — steps count optimizer updates, not forward passes
    {
        int64_t batches_per_epoch = n_train_actual / batch_size;
        int64_t steps_per_epoch   = batches_per_epoch / grad_accum;
        int64_t total_steps       = steps_per_epoch * params.n_epochs;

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
    // Insert ".best" before extension for best checkpoint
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

    fprintf(stderr, "\nStarting training...\n");
    fprintf(stderr, "  lr_peak=%.2e, lr_min=%.2e, warmup=%d steps, total=%d steps, cosine=yes\n",
            lr_schedule.lr0, lr_schedule.lr_min, lr_schedule.warmup_steps, lr_schedule.total_steps);
    fprintf(stderr, "  weight_decay=%.4f, grad_clip=%.1f, epochs=%d, seq_len=%d, patience=%d, grad_accum=%d (eff_batch=%d)\n",
            params.weight_decay, params.grad_clip, params.n_epochs, seq_len, params.patience, grad_accum, batch_size * grad_accum);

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

        // Shuffle training portion
        std::shuffle(indices.begin(), indices.begin() + n_train_actual, rng);

        ggml_opt_result_reset(result_train);
        ggml_opt_reset(opt_ctx, false);

        int64_t n_batches = n_train_actual / batch_size;
        double running_loss = 0.0;
        int64_t loss_count = 0;

        for (int64_t ibatch = 0; ibatch < n_batches; ibatch++) {
            // Zero only previously-set label positions (not the full 1.24GB buffer)
            for (int64_t pos : label_set_positions) {
                batch_labels[pos] = 0.0f;
            }
            label_set_positions.clear();

            for (int32_t b = 0; b < batch_size; b++) {
                int64_t idx = indices[ibatch * batch_size + b];

                // Features at position idx (layer outputs from target model at position idx)
                memcpy(&batch_inputs[b * input_dim],
                       &data.features[idx * feat_dim],
                       feat_dim * sizeof(float));

                // Token IDs shifted by 1: tokens[idx+1], ..., tokens[idx+seq_len]
                // This matches inference where features are from position S but
                // the input token is token[S+1] (the just-generated token)
                for (int s = 0; s < seq_len; s++) {
                    batch_inputs[b * input_dim + feat_dim + s] = (float)data.tokens[idx + s + 1];
                }

                // Targets shifted by 1: tokens[idx+2], ..., tokens[idx+seq_len+1]
                // Step s predicts token[idx+s+2]
                // Label layout: step s, sample b → column (s * batch_size + b) in [n_vocab, batch_size * seq_len]
                for (int s = 0; s < seq_len; s++) {
                    int32_t target = data.tokens[idx + s + 2];
                    if (target >= 0 && target < n_vocab) {
                        int64_t label_pos = (int64_t)(s * batch_size + b) * n_vocab + target;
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

            // Set labels (dense one-hot, [n_vocab, batch_size * seq_len])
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
                        "  loss=%.4f  grad_norm=%.4f  %.0f ex/s",
                        epoch + 1, params.n_epochs,
                        ibatch + 1, n_batches,
                        avg_loss, grad_norm, examples_per_sec);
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
                save_eagle3_gguf(mid_path.c_str(),
                    data.header.layer_indices, (int)data.header.n_layers,
                    n_embd, n_head, n_head_kv, n_ff, norm_eps,
                    fc_w, attn_norm_w, attn_q, attn_k, attn_v, attn_out,
                    ffn_norm_w, ffn_gate, ffn_up, ffn_down);
            }
        }
        fprintf(stderr, "\n");

        // Save epoch checkpoint BEFORE validation
        {
            fprintf(stderr, "  saving epoch %d checkpoint to %s\n", epoch + 1, params.output_path.c_str());
            save_eagle3_gguf(params.output_path.c_str(),
                data.header.layer_indices, (int)data.header.n_layers,
                n_embd, n_head, n_head_kv, n_ff, norm_eps,
                fc_w, attn_norm_w, attn_q, attn_k, attn_v, attn_out,
                ffn_norm_w, ffn_gate, ffn_up, ffn_down);
        }

        // Validation
        if (n_val > 0) {
            ggml_opt_result_reset(result_val);
            int64_t n_val_batches = n_val / batch_size;
            double val_loss = 0.0;
            int64_t val_count = 0;

            for (int64_t ibatch = 0; ibatch < n_val_batches; ibatch++) {
                // Zero only previously-set label positions
                for (int64_t pos : label_set_positions) {
                    batch_labels[pos] = 0.0f;
                }
                label_set_positions.clear();

                for (int32_t b = 0; b < batch_size; b++) {
                    int64_t idx = indices[n_train_actual + ibatch * batch_size + b];

                    memcpy(&batch_inputs[b * input_dim],
                           &data.features[idx * feat_dim],
                           feat_dim * sizeof(float));

                    for (int s = 0; s < seq_len; s++) {
                        batch_inputs[b * input_dim + feat_dim + s] = (float)data.tokens[idx + s + 1];
                    }

                    for (int s = 0; s < seq_len; s++) {
                        int32_t target = data.tokens[idx + s + 2];
                        if (target >= 0 && target < n_vocab) {
                            int64_t label_pos = (int64_t)(s * batch_size + b) * n_vocab + target;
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

                // Best-model checkpointing
                if ((float)avg_val_loss < best_val_loss) {
                    best_val_loss = (float)avg_val_loss;
                    patience_counter = 0;
                    fprintf(stderr, "  new best val_loss=%.4f, saving to %s\n",
                            best_val_loss, best_output_path.c_str());
                    save_eagle3_gguf(
                        best_output_path.c_str(),
                        data.header.layer_indices, (int)data.header.n_layers,
                        n_embd, n_head, n_head_kv, n_ff, norm_eps,
                        fc_w, attn_norm_w, attn_q, attn_k, attn_v, attn_out,
                        ffn_norm_w, ffn_gate, ffn_up, ffn_down);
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

    bool saved = save_eagle3_gguf(
        params.output_path.c_str(),
        data.header.layer_indices, (int)data.header.n_layers,
        n_embd, n_head, n_head_kv, n_ff, norm_eps,
        fc_w, attn_norm_w, attn_q, attn_k, attn_v, attn_out,
        ffn_norm_w, ffn_gate, ffn_up, ffn_down);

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

// ---------------------------------------------------------------------------
// Sharded training — loads shards one at a time from manifest (local/S3)
// ---------------------------------------------------------------------------
static int train_sharded(const train_params & params, target_model & tgt) {
    shard_manager shards;
    shards.cache_dir = params.shard_cache_dir;
    shards.s3_endpoint = params.s3_endpoint;

    if (!shards.load_manifest(params.shard_manifest)) {
        fprintf(stderr, "error: cannot load shard manifest '%s'\n", params.shard_manifest.c_str());
        return 1;
    }

    std::string mkdir_cmd = "mkdir -p " + shards.cache_dir;
    system(mkdir_cmd.c_str());

    const int n_shards = shards.n_shards();
    const int32_t seq_len = params.seq_len;
    const int32_t batch_size = params.batch_size;
    const int32_t grad_accum = params.grad_accum;
    const int32_t n_embd = tgt.n_embd;
    const int32_t n_vocab = tgt.n_vocab;
    const int32_t n_head = tgt.n_head;
    const int32_t n_head_kv = tgt.n_head_kv;
    const int32_t n_ff = tgt.n_ff;
    const int32_t head_dim = tgt.head_dim;
    const float norm_eps = tgt.norm_eps;

    fprintf(stderr, "\n=== Sharded Training ===\n");
    fprintf(stderr, "  Shards: %d, seq_len=%d, batch=%d, grad_accum=%d (eff_batch=%d)\n",
            n_shards, seq_len, batch_size, grad_accum, batch_size * grad_accum);

    // Load first shard to get feature dimensions
    if (!shards.ensure_local(0)) {
        fprintf(stderr, "error: cannot load first shard\n");
        return 1;
    }
    training_data probe;
    if (!load_training_data(shards.local_path(0), shards.token_path(0), probe)) {
        return 1;
    }
    const int32_t feat_dim = (int32_t)probe.header.n_layers * (int32_t)probe.header.n_embd;
    const int32_t input_dim = feat_dim + seq_len;
    // Save header info for checkpoint saving
    feature_header saved_header = probe.header;
    probe = training_data();  // unload

    fprintf(stderr, "  feat_dim=%d\n", feat_dim);

    // --- GPU + weights setup ---
    ggml_backend_t backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto fn = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (fn) { fn(backend_cpu, params.n_threads); }
    }
    ggml_backend_t backend_gpu = nullptr;
#ifdef GGML_USE_CUDA
    backend_gpu = ggml_backend_cuda_init(0);
#else
    backend_gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
#endif
    if (!backend_gpu) { fprintf(stderr, "error: no GPU\n"); return 1; }

    const int n_st = 4 + params.n_decoder_layers * 9 + 4;  // frozen + per-layer weights + inputs/misc
    struct ggml_init_params sp = { (size_t)(n_st + 8) * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_static = ggml_init(sp);

    ggml_tensor * t_tok_embd = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(t_tok_embd, "tok_embd");
    ggml_tensor * t_output = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(t_output, "output");
    ggml_tensor * t_output_norm = nullptr;
    if (tgt.has_output_norm) {
        t_output_norm = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, n_embd);
        ggml_set_name(t_output_norm, "output_norm");
    }

    const int n_dec_layers = params.n_decoder_layers;
    ggml_tensor * fc_w = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, feat_dim, n_embd);
    ggml_set_name(fc_w, "fc_w"); ggml_set_param(fc_w);

    eagle3_layer_weights dec_layers[MAX_EAGLE3_LAYERS];
    for (int il = 0; il < n_dec_layers; il++) {
        char name[64];
        auto mk = [&](const char * suffix, int64_t d0, int64_t d1) -> ggml_tensor * {
            snprintf(name, sizeof(name), "l%d_%s", il, suffix);
            ggml_tensor * t = (d1 > 0) ? ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, d0, d1)
                                        : ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, d0);
            ggml_set_name(t, name); ggml_set_param(t);
            return t;
        };
        dec_layers[il].attn_norm = mk("an", n_embd, 0);
        dec_layers[il].attn_q    = mk("aq", n_embd, n_embd);
        dec_layers[il].attn_k    = mk("ak", n_embd, head_dim * n_head_kv);
        dec_layers[il].attn_v    = mk("av", n_embd, head_dim * n_head_kv);
        dec_layers[il].attn_out  = mk("ao", n_embd, n_embd);
        dec_layers[il].ffn_norm  = mk("fn", n_embd, 0);
        dec_layers[il].ffn_gate  = mk("fg", n_embd, n_ff);
        dec_layers[il].ffn_up    = mk("fu", n_embd, n_ff);
        dec_layers[il].ffn_down  = mk("fd", n_ff, n_embd);
    }

    ggml_tensor * inputs = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, input_dim, batch_size);
    ggml_set_name(inputs, "inputs");

    ggml_backend_buffer_t buf_static = ggml_backend_alloc_ctx_tensors(ctx_static, backend_gpu);
    if (!buf_static) { fprintf(stderr, "error: GPU alloc\n"); return 1; }

    ggml_backend_tensor_set(t_tok_embd, tgt.tok_embd_data.data(), 0, tgt.tok_embd_data.size() * sizeof(float));
    ggml_backend_tensor_set(t_output, tgt.output_data.data(), 0, tgt.output_data.size() * sizeof(float));
    if (t_output_norm && tgt.has_output_norm) {
        ggml_backend_tensor_set(t_output_norm, tgt.output_norm_data.data(), 0, tgt.output_norm_data.size() * sizeof(float));
    }
    tgt.tok_embd_data.clear(); tgt.tok_embd_data.shrink_to_fit();
    tgt.output_data.clear(); tgt.output_data.shrink_to_fit();

    std::mt19937 rng(params.seed);
    init_weights_xavier(fc_w, rng);
    for (int il = 0; il < n_dec_layers; il++) {
        init_weights_ones(dec_layers[il].attn_norm);
        init_weights_xavier(dec_layers[il].attn_q, rng);
        init_weights_xavier(dec_layers[il].attn_k, rng);
        init_weights_xavier(dec_layers[il].attn_v, rng);
        init_weights_xavier(dec_layers[il].attn_out, rng);
        init_weights_ones(dec_layers[il].ffn_norm);
        init_weights_xavier(dec_layers[il].ffn_gate, rng);
        init_weights_xavier(dec_layers[il].ffn_up, rng);
        init_weights_xavier(dec_layers[il].ffn_down, rng);
    }

    if (!params.resume_path.empty()) {
        fprintf(stderr, "Resuming from: %s\n", params.resume_path.c_str());
        struct gguf_init_params gp = { false, nullptr };
        ggml_context * rctx = nullptr; gp.ctx = &rctx;
        struct gguf_context * guf = gguf_init_from_file(params.resume_path.c_str(), gp);
        if (guf && rctx) {
            auto ld = [&](ggml_tensor * d, const char * n) {
                ggml_tensor * s = ggml_get_tensor(rctx, n);
                if (s && ggml_nelements(s) == ggml_nelements(d)) { ggml_backend_tensor_set(d, s->data, 0, ggml_nbytes(s)); }
            };
            ld(fc_w, "eagle3.fc.weight");
            for (int il = 0; il < n_dec_layers; il++) {
                char prefix[64];
                snprintf(prefix, sizeof(prefix), "eagle3.decoder.blk.%d", il);
                char name[128];
                auto ldl = [&](ggml_tensor * d, const char * suffix) {
                    snprintf(name, sizeof(name), "%s.%s", prefix, suffix);
                    ld(d, name);
                };
                ldl(dec_layers[il].attn_norm, "attn_norm.weight");
                ldl(dec_layers[il].attn_q,    "attn_q.weight");
                ldl(dec_layers[il].attn_k,    "attn_k.weight");
                ldl(dec_layers[il].attn_v,    "attn_v.weight");
                ldl(dec_layers[il].attn_out,  "attn_output.weight");
                ldl(dec_layers[il].ffn_norm,  "ffn_norm.weight");
                ldl(dec_layers[il].ffn_gate,  "ffn_gate.weight");
                ldl(dec_layers[il].ffn_up,    "ffn_up.weight");
                ldl(dec_layers[il].ffn_down,  "ffn_down.weight");
            }
            gguf_free(guf); ggml_free(rctx);
            fprintf(stderr, "  checkpoint loaded (%d layers)\n", n_dec_layers);
        }
    }

    // Build forward graph (reused across all shards)
    const size_t graph_size = 16384 * seq_len * n_dec_layers;
    struct ggml_init_params cp = { graph_size * ggml_tensor_overhead() + 6 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_compute = ggml_init(cp);

    ggml_tensor * features_2d = ggml_view_2d(ctx_compute, inputs, feat_dim, batch_size, input_dim * sizeof(float), 0);
    ggml_tensor * fused = ggml_mul_mat(ctx_compute, fc_w, features_2d);
    ggml_tensor * outputs = nullptr;
    ggml_tensor * h_prev = nullptr;

    for (int step = 0; step < seq_len; step++) {
        ggml_tensor * tok_f = ggml_view_2d(ctx_compute, inputs, 1, batch_size, input_dim * sizeof(float), (feat_dim + step) * sizeof(float));
        ggml_tensor * tok_ids = ggml_cast(ctx_compute, ggml_cont_1d(ctx_compute, tok_f, batch_size), GGML_TYPE_I32);
        ggml_tensor * emb = ggml_get_rows(ctx_compute, t_tok_embd, tok_ids);
        ggml_tensor * x = ggml_add(ctx_compute, emb, (step == 0) ? fused : h_prev);

        for (int il = 0; il < n_dec_layers; il++) {
            const auto & ly = dec_layers[il];
            ggml_tensor * xn = ggml_rms_norm(ctx_compute, x, norm_eps);
            xn = ggml_mul(ctx_compute, xn, ly.attn_norm);
            ggml_tensor * q = ggml_mul_mat(ctx_compute, ly.attn_q, xn);
            ggml_tensor * k = ggml_mul_mat(ctx_compute, ly.attn_k, xn);
            ggml_tensor * v = ggml_mul_mat(ctx_compute, ly.attn_v, xn);
            q = ggml_reshape_3d(ctx_compute, q, head_dim, n_head, batch_size);
            k = ggml_reshape_3d(ctx_compute, k, head_dim, n_head_kv, batch_size);
            v = ggml_reshape_3d(ctx_compute, v, head_dim, n_head_kv, batch_size);
            if (n_head_kv < n_head) {
                // INTERLEAVED GQA broadcast (h_q -> h_kv = h_q/r) via 4D
                // reshape, matching inference.  ggml_repeat on the 3D
                // [D, Hkv, B] tiles heads instead, which is the wrong pattern.
                int repeat_factor = n_head / n_head_kv;
                ggml_tensor * k4 = ggml_reshape_4d(ctx_compute, k, head_dim, 1, n_head_kv, batch_size);
                ggml_tensor * v4 = ggml_reshape_4d(ctx_compute, v, head_dim, 1, n_head_kv, batch_size);
                k4 = ggml_repeat(ctx_compute, k4,
                    ggml_new_tensor_4d(ctx_compute, GGML_TYPE_F32, head_dim, repeat_factor, n_head_kv, batch_size));
                v4 = ggml_repeat(ctx_compute, v4,
                    ggml_new_tensor_4d(ctx_compute, GGML_TYPE_F32, head_dim, repeat_factor, n_head_kv, batch_size));
                k = ggml_reshape_3d(ctx_compute, k4, head_dim, n_head, batch_size);
                v = ggml_reshape_3d(ctx_compute, v4, head_dim, n_head, batch_size);
            }
            float scale = 1.0f / sqrtf((float)head_dim);
            // This is single-query, single-key attention per batch element.
            // Use the standard [D, 1, H, B] layout so softmax runs over the
            // key axis (size one) rather than over heads or batch elements.
            ggml_tensor * k4 = ggml_reshape_4d(ctx_compute, k, head_dim, 1, n_head, batch_size);
            ggml_tensor * q4 = ggml_reshape_4d(ctx_compute, q, head_dim, 1, n_head, batch_size);
            ggml_tensor * kq = ggml_mul_mat(ctx_compute, k4, q4);  // [1, 1, H, B]
            kq = ggml_scale(ctx_compute, kq, scale);
            kq = ggml_soft_max(ctx_compute, kq);
            ggml_tensor * v4 = ggml_reshape_4d(ctx_compute, v, 1, head_dim, n_head, batch_size);
            ggml_tensor * attn = ggml_mul_mat(ctx_compute, v4, kq);  // [D, 1, H, B]
            attn = ggml_reshape_2d(ctx_compute, attn, n_head * head_dim, batch_size);
            attn = ggml_mul_mat(ctx_compute, ly.attn_out, attn);
            x = ggml_add(ctx_compute, x, attn);

            ggml_tensor * xf = ggml_rms_norm(ctx_compute, x, norm_eps);
            xf = ggml_mul(ctx_compute, xf, ly.ffn_norm);
            ggml_tensor * g = ggml_silu(ctx_compute, ggml_mul_mat(ctx_compute, ly.ffn_gate, xf));
            ggml_tensor * u = ggml_mul_mat(ctx_compute, ly.ffn_up, xf);
            g = ggml_mul(ctx_compute, g, u);
            x = ggml_add(ctx_compute, x, ggml_mul_mat(ctx_compute, ly.ffn_down, g));
        }
        h_prev = x;

        ggml_tensor * logits;
        if (t_output_norm) {
            ggml_tensor * normed = ggml_rms_norm(ctx_compute, x, norm_eps);
            normed = ggml_mul(ctx_compute, normed, t_output_norm);
            logits = ggml_mul_mat(ctx_compute, t_output, normed);
        } else {
            logits = ggml_mul_mat(ctx_compute, t_output, x);
        }
        outputs = (step == 0) ? logits : ggml_concat(ctx_compute, outputs, logits, 1);
    }
    ggml_set_name(outputs, "outputs");

    ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute, graph_size, true);
    ggml_build_forward_expand(gf, outputs);

    std::vector<ggml_backend_t> backends = { backend_gpu, backend_cpu };
    ggml_backend_sched_t backend_sched = ggml_backend_sched_new(
        backends.data(), nullptr, (int)backends.size(), graph_size, false, true);

    lr_opt lr_schedule;
    ggml_opt_params opt_params = ggml_opt_default_params(backend_sched, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period = grad_accum;
    opt_params.get_opt_pars = common_opt_lr_pars;
    opt_params.get_opt_pars_ud = &lr_schedule;
    opt_params.optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    opt_params.max_grad_norm = params.grad_clip;
    opt_params.force_non_chunked_ce = true;

    ggml_opt_context_t opt_ctx = ggml_opt_init(opt_params);
    ggml_opt_set_reuse_graphs(opt_ctx, true);
    if (!opt_ctx) { fprintf(stderr, "error: opt init\n"); return 1; }

    // Placeholder LR schedule (updated after first shard loaded)
    lr_schedule.lr0 = params.lr;
    lr_schedule.lr_min = params.lr * params.lr_min_ratio;
    lr_schedule.wd = params.weight_decay;
    lr_schedule.epochs = (unsigned)params.n_epochs;
    lr_schedule.use_cosine = true;
    lr_schedule.step = 0;
    lr_schedule.epoch = 0;

    ggml_opt_result_t result = ggml_opt_result_init();

    const int64_t n_labels = (int64_t)n_vocab * batch_size * seq_len;
    std::vector<float> batch_inputs_buf((int64_t)input_dim * batch_size);
    std::vector<float> batch_labels_buf(n_labels, 0.0f);
    std::vector<int64_t> label_set_positions;

    float best_val_loss = FLT_MAX;
    int patience_counter = 0;
    std::string best_path = params.output_path;
    { auto d = best_path.rfind('.'); if (d != std::string::npos) { best_path.insert(d, ".best"); } else { best_path += ".best"; } }

    bool lr_initialized = false;

    const int window = std::min(params.shard_window, n_shards);

    fprintf(stderr, "\nStarting sharded training (%d shards, window=%d, %d epochs)...\n\n",
            n_shards, window, params.n_epochs);

    const auto cleanup_training = [&]() {
        shards.wait_prefetch();
        ggml_opt_result_free(result);
        ggml_opt_free(opt_ctx);
        ggml_backend_sched_free(backend_sched);
        ggml_free(ctx_compute);
        ggml_backend_buffer_free(buf_static);
        for (auto * b : backends) { ggml_backend_free(b); }
        ggml_free(ctx_static);
    };

    for (int epoch = 0; epoch < params.n_epochs; epoch++) {
        lr_schedule.epoch = (unsigned)epoch;
        shards.shuffle(rng);

        // Slide window across all shards: load W shards, train on combined data, slide by 1
        // First window: load shards 0..W-1
        // After training on window: drop shard 0, load shard W → window is now 1..W
        // Continue until all shards have been in the window

        std::vector<training_data> window_data(window);
        std::vector<int> window_shard_idx(window);
        int window_loaded = 0;

        // Download all window shards in parallel using background threads
        fprintf(stderr, "  Downloading %d shards for initial window...\n", std::min(window, n_shards));
        {
            std::vector<std::thread> dl_threads;
            for (int w = 0; w < window && w < n_shards; w++) {
                dl_threads.emplace_back([&shards, w]() { shards.ensure_local(w); });
            }
            for (auto & t : dl_threads) { t.join(); }
        }
        // Load downloaded shards
        for (int w = 0; w < window && w < n_shards; w++) {
            if (load_training_data(shards.local_path(w), shards.token_path(w), window_data[w])) {
                window_shard_idx[w] = w;
                window_loaded++;
            }
        }
        fprintf(stderr, "  %d shards loaded\n", window_loaded);
        // Prefetch next shard after window
        if (window < n_shards) { shards.prefetch(window); }

        int n_slides = n_shards - window + 1;  // number of training rounds
        if (n_slides < 1) { n_slides = 1; }

        for (int slide = 0; slide < n_slides; slide++) {
            // Build combined index across all loaded shards
            // Each index is (shard_slot, local_idx) encoded as shard_slot * MAX_TOKENS + local_idx
            struct combined_idx {
                int slot;
                int64_t idx;
            };
            std::vector<combined_idx> all_indices;
            int64_t total_tokens = 0;

            for (int w = 0; w < window_loaded; w++) {
                int64_t n_ex = (int64_t)(window_data[w].n_tokens - seq_len - 1);
                int64_t n_train_w = (n_ex * 9 / 10 / batch_size) * batch_size;
                for (int64_t i = 0; i < n_train_w; i++) {
                    all_indices.push_back({w, i});
                }
                total_tokens += window_data[w].n_tokens;
            }

            std::shuffle(all_indices.begin(), all_indices.end(), rng);
            int64_t n_batches = (int64_t)all_indices.size() / batch_size;

            if (!lr_initialized && n_batches > 0) {
                int64_t total = (n_batches * n_slides * params.n_epochs) / grad_accum;
                lr_schedule.warmup_steps = std::max(1, (int)(total * params.warmup_ratio));
                lr_schedule.total_steps = (int)total;
                lr_schedule.init();
                lr_initialized = true;
                fprintf(stderr, "  LR: total=%d warmup=%d\n", lr_schedule.total_steps, lr_schedule.warmup_steps);
            }

            fprintf(stderr, "  e%d win %d/%d: %d shards, %" PRId64 " tok, %" PRId64 " batches\n",
                    epoch + 1, slide + 1, n_slides, window_loaded, total_tokens, n_batches);

            ggml_opt_result_reset(result);
            ggml_opt_reset(opt_ctx, false);

            double running_loss = 0.0;
            double prev_plateau_loss = 0.0;
            int64_t loss_count = 0;
            int64_t t0 = ggml_time_us();

            for (int64_t ib = 0; ib < n_batches; ib++) {
                for (int64_t pos : label_set_positions) { batch_labels_buf[pos] = 0.0f; }
                label_set_positions.clear();

                for (int32_t b = 0; b < batch_size; b++) {
                    const auto & ci = all_indices[ib * batch_size + b];
                    const auto & d = window_data[ci.slot];
                    int64_t idx = ci.idx;

                    memcpy(&batch_inputs_buf[(int64_t)b * input_dim],
                           &d.features[idx * feat_dim], feat_dim * sizeof(float));
                    for (int s = 0; s < seq_len; s++) {
                        batch_inputs_buf[(int64_t)b * input_dim + feat_dim + s] = (float)d.tokens[idx + s + 1];
                    }
                    for (int s = 0; s < seq_len; s++) {
                        int32_t target = d.tokens[idx + s + 2];
                        if (target >= 0 && target < n_vocab) {
                            int64_t lp = (int64_t)(s * batch_size + b) * n_vocab + target;
                            batch_labels_buf[lp] = 1.0f;
                            label_set_positions.push_back(lp);
                        }
                    }
                }

                ggml_backend_tensor_set(inputs, batch_inputs_buf.data(), 0, batch_inputs_buf.size() * sizeof(float));
                ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, inputs, outputs);
                ggml_opt_alloc(opt_ctx, true);
                ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                if (labels) { ggml_backend_tensor_set(labels, batch_labels_buf.data(), 0, n_labels * sizeof(float)); }
                ggml_opt_eval(opt_ctx, result);
                if (ggml_opt_last_compute_status(opt_ctx) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "error: optimizer compute failed (%d)\n",
                            (int) ggml_opt_last_compute_status(opt_ctx));
                    cleanup_training();
                    return 1;
                }

                running_loss += (double)ggml_opt_result_loss_last(result);
                loss_count++;

                if ((ib + 1) % 10 == 0 || ib == n_batches - 1) {
                    double avg = running_loss / (double)loss_count;
                    double elapsed = (double)(ggml_time_us() - t0) / 1e6;
                    double exps = (double)((ib + 1) * batch_size) / elapsed;
                    fprintf(stderr, "\r  e%d w%d/%d  batch %" PRId64 "/%" PRId64 "  loss=%.4f  %.0f ex/s",
                            epoch + 1, slide + 1, n_slides, ib + 1, n_batches, avg, exps);
                }

                if (params.save_every > 0 && (ib + 1) % params.save_every == 0 && ib + 1 < n_batches) {
                    std::string mid = params.output_path;
                    auto dot = mid.rfind('.');
                    std::string suf = ".e" + std::to_string(epoch+1) + "w" + std::to_string(slide+1) + "b" + std::to_string(ib+1);
                    if (dot != std::string::npos) { mid.insert(dot, suf); } else { mid += suf; }
                    fprintf(stderr, "\n  saving %s\n", mid.c_str());
                    save_eagle3_gguf(mid.c_str(), saved_header.layer_indices, (int)saved_header.n_layers,
                        n_embd, n_head, n_head_kv, n_ff, norm_eps,
                        n_dec_layers, fc_w, dec_layers);
                }

                // Plateau detection: compare last batch loss to loss plateau_steps ago
                {
                    double batch_loss_val = (double)ggml_opt_result_loss_last(result);
                    if (params.plateau_steps > 0 && ib >= params.plateau_steps && (ib + 1) % params.plateau_steps == 0) {
                        if (prev_plateau_loss > 0.0) {
                            double improvement = prev_plateau_loss - batch_loss_val;
                            if (improvement < params.plateau_threshold) {
                                fprintf(stderr, "\n  plateau detected (loss %.4f → %.4f, delta=%.5f < %.5f over %d steps), sliding window\n",
                                        prev_plateau_loss, batch_loss_val, improvement, (double)params.plateau_threshold, params.plateau_steps);
                                prev_plateau_loss = 0.0;
                                break;
                            }
                        }
                        prev_plateau_loss = batch_loss_val;
                    }
                }
            }
            fprintf(stderr, "\n");

            // Validation (use last 10% of last shard in window)
            {
                int val_slot = window_loaded - 1;
                const auto & vd = window_data[val_slot];
                int64_t n_ex = (int64_t)(vd.n_tokens - seq_len - 1);
                int64_t n_train_v = (n_ex * 9 / 10 / batch_size) * batch_size;
                int64_t n_val = std::min((n_ex - n_train_v) / batch_size, (int64_t)100) * batch_size;
                if (n_val > 0) {
                    double vl = 0.0; int64_t vc = 0;
                    std::vector<int64_t> val_idx(n_ex);
                    for (int64_t i = 0; i < n_ex; i++) { val_idx[i] = i; }
                    for (int64_t vb = 0; vb < n_val / batch_size; vb++) {
                        for (int64_t pos : label_set_positions) { batch_labels_buf[pos] = 0.0f; }
                        label_set_positions.clear();
                        for (int32_t b = 0; b < batch_size; b++) {
                            int64_t idx = val_idx[n_train_v + vb * batch_size + b];
                            memcpy(&batch_inputs_buf[(int64_t)b * input_dim],
                                   &vd.features[idx * feat_dim], feat_dim * sizeof(float));
                            for (int s = 0; s < seq_len; s++) {
                                batch_inputs_buf[(int64_t)b * input_dim + feat_dim + s] = (float)vd.tokens[idx + s + 1];
                            }
                            for (int s = 0; s < seq_len; s++) {
                                int32_t target = vd.tokens[idx + s + 2];
                                if (target >= 0 && target < n_vocab) {
                                    int64_t lp = (int64_t)(s * batch_size + b) * n_vocab + target;
                                    batch_labels_buf[lp] = 1.0f;
                                    label_set_positions.push_back(lp);
                                }
                            }
                        }
                        ggml_backend_tensor_set(inputs, batch_inputs_buf.data(), 0, batch_inputs_buf.size() * sizeof(float));
                        ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, inputs, outputs);
                        ggml_opt_alloc(opt_ctx, false);
                        ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                        if (labels) { ggml_backend_tensor_set(labels, batch_labels_buf.data(), 0, n_labels * sizeof(float)); }
                        ggml_opt_eval(opt_ctx, result);
                        if (ggml_opt_last_compute_status(opt_ctx) != GGML_STATUS_SUCCESS) {
                            fprintf(stderr, "error: optimizer compute failed (%d)\n",
                                    (int) ggml_opt_last_compute_status(opt_ctx));
                            cleanup_training();
                            return 1;
                        }
                        vl += (double)ggml_opt_result_loss_last(result);
                        vc++;
                    }
                    double avg_val = vl / (double)vc;
                    fprintf(stderr, "  val_loss=%.4f", avg_val);
                    if (avg_val < best_val_loss) {
                        best_val_loss = (float)avg_val;
                        patience_counter = 0;
                        fprintf(stderr, " (new best)");
                        save_eagle3_gguf(best_path.c_str(), saved_header.layer_indices, (int)saved_header.n_layers,
                            n_embd, n_head, n_head_kv, n_ff, norm_eps,
                            n_dec_layers, fc_w, dec_layers);
                    }
                    fprintf(stderr, "\n");
                }
            }

            // Save checkpoint
            save_eagle3_gguf(params.output_path.c_str(), saved_header.layer_indices, (int)saved_header.n_layers,
                n_embd, n_head, n_head_kv, n_ff, norm_eps,
                n_dec_layers, fc_w, dec_layers);

            // Slide window: drop oldest shard, load next
            if (slide + window < n_shards) {
                int drop_slot = slide % window;
                int next_shard = slide + window;

                // Release oldest
                shards.wait_prefetch();
                shards.release(window_shard_idx[drop_slot]);
                window_data[drop_slot] = training_data();  // unload mmap

                // Load next
                if (!shards.ensure_local(next_shard)) {
                    fprintf(stderr, "warning: cannot load shard %d\n", next_shard);
                } else if (!load_training_data(shards.local_path(next_shard), shards.token_path(next_shard), window_data[drop_slot])) {
                    fprintf(stderr, "warning: cannot parse shard %d\n", next_shard);
                }
                window_shard_idx[drop_slot] = next_shard;

                // Prefetch the one after
                if (next_shard + 1 < n_shards) { shards.prefetch(next_shard + 1); }
            }
        }

        patience_counter++;
        if (patience_counter >= params.patience) {
            fprintf(stderr, "Early stopping after %d epochs\n", params.patience);
            break;
        }
    }

    cleanup_training();

    fprintf(stderr, "Sharded training complete. Best val=%.4f\n", best_val_loss);
    return 0;
}
