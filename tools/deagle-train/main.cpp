// DEagle head training tool
//
// Trains the DEagle block-parallel decoder (FC + N transformer decoder layers)
// from pre-extracted features produced by eagle3-extract.
//
// Usage:
//   deagle-train --features data.features --tokens data.tokens
//                --model target.gguf --output deagle-head.gguf
//                --epochs 6 --lr 6e-4 --batch-size 32
//                --n-decoder-layers 5 --block-size 16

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
static constexpr uint32_t EA3F_MAGIC   = 0x45413346; // "EA3F"
static constexpr uint32_t EA3F_VERSION = 2;

static constexpr int MAX_LAYERS = 8;
static constexpr int MAX_DECODER_LAYERS = 16;

// ---------------------------------------------------------------------------
// CLI Parameters
// ---------------------------------------------------------------------------

struct train_params {
    std::string features_path;
    std::string tokens_path;
    std::string model_path;      // target model GGUF (for tok_embd, output, vocab)
    std::string output_path = "deagle-head.gguf";

    int32_t n_epochs         = 6;
    int32_t batch_size       = 32;
    float   lr               = 6e-4f;
    float   grad_clip        = 1.0f;
    float   weight_decay     = 0.01f;
    float   val_split        = 0.1f;
    int32_t seed             = 42;
    int32_t n_threads        = 0;  // 0 = auto
    int32_t n_decoder_layers = 1;  // 1=variant C, 2-3=variant B, 5=variant A
    int32_t block_size       = 8;  // block_size for parallel prediction
    int32_t mask_token       = 0;  // token ID for masked block positions (0 = use token ID 0)
    float   loss_gamma       = -1.0f;  // position decay for loss (<0 = auto)

    // LR schedule
    float   warmup_ratio  = 0.04f;
    float   lr_min_ratio  = 0.01f;

    // Early stopping
    int32_t patience      = 5;
};

static void print_usage(const char * argv0) {
    fprintf(stderr, "DEagle block-parallel head training tool\n\n");
    fprintf(stderr, "Usage: %s [options]\n\n", argv0);
    fprintf(stderr, "Required:\n");
    fprintf(stderr, "  --features PATH          path to .features file from eagle3-extract\n");
    fprintf(stderr, "  --tokens PATH            path to .tokens file from eagle3-extract\n");
    fprintf(stderr, "  --model PATH             path to target model GGUF (for embeddings + vocab)\n");
    fprintf(stderr, "\nOptional:\n");
    fprintf(stderr, "  --output PATH            output GGUF path (default: deagle-head.gguf)\n");
    fprintf(stderr, "  --epochs N               number of training epochs (default: 6)\n");
    fprintf(stderr, "  --batch-size N           training batch size (default: 32)\n");
    fprintf(stderr, "  --lr F                   learning rate (default: 6e-4)\n");
    fprintf(stderr, "  --grad-clip F            gradient clipping threshold (default: 1.0)\n");
    fprintf(stderr, "  --weight-decay F         AdamW weight decay (default: 0.01)\n");
    fprintf(stderr, "  --val-split F            validation split fraction (default: 0.1)\n");
    fprintf(stderr, "  --seed N                 random seed (default: 42)\n");
    fprintf(stderr, "  --threads N              CPU threads (default: auto)\n");
    fprintf(stderr, "  --n-decoder-layers N     number of transformer decoder layers (default: 1)\n");
    fprintf(stderr, "  --block-size N           block size for parallel prediction (default: 8)\n");
    fprintf(stderr, "  --loss-gamma F           position decay for CE loss (default: auto)\n");
    fprintf(stderr, "  --warmup-ratio F         fraction of total steps for warmup (default: 0.04)\n");
    fprintf(stderr, "  --lr-min-ratio F         min LR as fraction of peak LR (default: 0.01)\n");
    fprintf(stderr, "  --patience N             early stopping patience in epochs (default: 5)\n");
    fprintf(stderr, "\n");
}

static bool parse_args(int argc, char ** argv, train_params & params) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") { print_usage(argv[0]); return false; }
        if (arg == "--features" && i + 1 < argc) { params.features_path = argv[++i]; }
        else if (arg == "--tokens" && i + 1 < argc) { params.tokens_path = argv[++i]; }
        else if (arg == "--model" && i + 1 < argc) { params.model_path = argv[++i]; }
        else if (arg == "--output" && i + 1 < argc) { params.output_path = argv[++i]; }
        else if (arg == "--epochs" && i + 1 < argc) { params.n_epochs = std::atoi(argv[++i]); }
        else if (arg == "--batch-size" && i + 1 < argc) { params.batch_size = std::atoi(argv[++i]); }
        else if (arg == "--lr" && i + 1 < argc) { params.lr = (float)std::atof(argv[++i]); }
        else if (arg == "--grad-clip" && i + 1 < argc) { params.grad_clip = (float)std::atof(argv[++i]); }
        else if (arg == "--weight-decay" && i + 1 < argc) { params.weight_decay = (float)std::atof(argv[++i]); }
        else if (arg == "--val-split" && i + 1 < argc) { params.val_split = (float)std::atof(argv[++i]); }
        else if (arg == "--seed" && i + 1 < argc) { params.seed = std::atoi(argv[++i]); }
        else if (arg == "--threads" && i + 1 < argc) { params.n_threads = std::atoi(argv[++i]); }
        else if (arg == "--n-decoder-layers" && i + 1 < argc) { params.n_decoder_layers = std::atoi(argv[++i]); }
        else if (arg == "--block-size" && i + 1 < argc) { params.block_size = std::atoi(argv[++i]); }
        else if (arg == "--mask-token" && i + 1 < argc) { params.mask_token = std::atoi(argv[++i]); }
        else if (arg == "--loss-gamma" && i + 1 < argc) { params.loss_gamma = (float)std::atof(argv[++i]); }
        else if (arg == "--warmup-ratio" && i + 1 < argc) { params.warmup_ratio = (float)std::atof(argv[++i]); }
        else if (arg == "--lr-min-ratio" && i + 1 < argc) { params.lr_min_ratio = (float)std::atof(argv[++i]); }
        else if (arg == "--patience" && i + 1 < argc) { params.patience = std::atoi(argv[++i]); }
        else { fprintf(stderr, "error: unknown argument '%s'\n", arg.c_str()); print_usage(argv[0]); return false; }
    }
    if (params.features_path.empty()) { fprintf(stderr, "error: --features is required\n"); return false; }
    if (params.tokens_path.empty()) { fprintf(stderr, "error: --tokens is required\n"); return false; }
    if (params.model_path.empty()) { fprintf(stderr, "error: --model is required\n"); return false; }
    if (params.n_decoder_layers < 1 || params.n_decoder_layers > MAX_DECODER_LAYERS) {
        fprintf(stderr, "error: --n-decoder-layers must be 1-%d\n", MAX_DECODER_LAYERS); return false;
    }
    if (params.block_size < 2 || params.block_size > 32) {
        fprintf(stderr, "error: --block-size must be 2-32\n"); return false;
    }
    // Auto loss gamma from DFlash paper
    if (params.loss_gamma < 0) {
        if (params.block_size >= 16) { params.loss_gamma = 7.0f; }
        else if (params.block_size >= 10) { params.loss_gamma = 5.0f; }
        else { params.loss_gamma = 4.0f; }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Feature/token data loading (same as eagle3-train)
// ---------------------------------------------------------------------------

struct feature_header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_embd;
    uint32_t n_layers;
    int32_t  layer_indices[MAX_LAYERS];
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
        if (features_mmap != MAP_FAILED) { munmap(features_mmap, features_mmap_size); }
        if (features_fd >= 0) { close(features_fd); }
    }
};

static bool load_training_data(const std::string & features_path,
                               const std::string & tokens_path,
                               training_data & data) {
    data.features_fd = open(features_path.c_str(), O_RDONLY);
    if (data.features_fd < 0) { fprintf(stderr, "error: cannot open features file '%s'\n", features_path.c_str()); return false; }

    struct stat st;
    if (fstat(data.features_fd, &st) != 0) { close(data.features_fd); data.features_fd = -1; return false; }
    data.features_mmap_size = st.st_size;

    data.features_mmap = mmap(nullptr, data.features_mmap_size, PROT_READ, MAP_PRIVATE, data.features_fd, 0);
    if (data.features_mmap == MAP_FAILED) { fprintf(stderr, "error: mmap failed (%.1f GB)\n", data.features_mmap_size / 1e9); return false; }
#ifdef MADV_RANDOM
    madvise(data.features_mmap, data.features_mmap_size, MADV_RANDOM);
#endif

    const uint8_t * p = (const uint8_t *)data.features_mmap;
    memcpy(&data.header.magic,   p, 4); p += 4;
    memcpy(&data.header.version, p, 4); p += 4;
    memcpy(&data.header.n_embd,  p, 4); p += 4;
    memcpy(&data.header.n_layers, p, 4); p += 4;

    if (data.header.magic != EA3F_MAGIC) {
        fprintf(stderr, "error: invalid magic 0x%08X\n", data.header.magic); return false;
    }
    if (data.header.version != 1 && data.header.version != 2) {
        fprintf(stderr, "error: unsupported version %u (expected 1 or 2)\n", data.header.version); return false;
    }
    if (data.header.n_layers == 0 || data.header.n_layers > (uint32_t)MAX_LAYERS) {
        fprintf(stderr, "error: invalid n_layers %u\n", data.header.n_layers); return false;
    }

    memset(data.header.layer_indices, -1, sizeof(data.header.layer_indices));

    if (data.header.version == 1) {
        memcpy(data.header.layer_indices, p, 3 * sizeof(int32_t));
        p += 3 * sizeof(int32_t) + 4; // v1: fixed 3 indices + padding
        memcpy(&data.header.n_tokens, p, 8);
    } else {
        memcpy(data.header.layer_indices, p, data.header.n_layers * sizeof(int32_t));
        p += data.header.n_layers * sizeof(int32_t);
        memcpy(&data.header.n_tokens, p, 8);
    }

    data.n_tokens = data.header.n_tokens;
    const size_t feat_per_token = (size_t)data.header.n_layers * data.header.n_embd;
    const size_t header_bytes = (data.header.version == 1)
        ? 16 + 3 * 4 + 4 + 8  // v1: 40 bytes
        : 16 + data.header.n_layers * 4 + 8;

    fprintf(stderr, "Features: %" PRIu64 " tokens, n_embd=%u, n_layers=%u, layers=[",
            data.n_tokens, data.header.n_embd, data.header.n_layers);
    for (uint32_t i = 0; i < data.header.n_layers; i++) {
        fprintf(stderr, "%s%d", i ? "," : "", data.header.layer_indices[i]);
    }
    fprintf(stderr, "] (mmap %.1f GB)\n", data.features_mmap_size / 1e9);

    size_t expected_size = header_bytes + data.n_tokens * feat_per_token * sizeof(float);
    if (data.features_mmap_size < expected_size) {
        fprintf(stderr, "error: file too small: %zu < %zu\n", data.features_mmap_size, expected_size); return false;
    }
    data.features = (const float *)((const char *)data.features_mmap + header_bytes);

    // Load tokens
    FILE * ft = fopen(tokens_path.c_str(), "rb");
    if (!ft) { fprintf(stderr, "error: cannot open tokens '%s'\n", tokens_path.c_str()); return false; }
    uint64_t n_tok;
    if (fread(&n_tok, 8, 1, ft) != 1) { fclose(ft); fprintf(stderr, "error: cannot read token count\n"); return false; }
    if (n_tok != data.n_tokens) {
        fprintf(stderr, "warning: token count mismatch: features=%" PRIu64 " tokens=%" PRIu64 ", using min\n", data.n_tokens, n_tok);
        data.n_tokens = std::min(data.n_tokens, n_tok);
        data.header.n_tokens = data.n_tokens;
    }
    data.tokens.resize(data.n_tokens);
    size_t nread = fread(data.tokens.data(), sizeof(int32_t), data.n_tokens, ft);
    fclose(ft);
    if (nread != data.n_tokens) { return false; }
    return true;
}

// ---------------------------------------------------------------------------
// Target model loading (same as eagle3-train)
// ---------------------------------------------------------------------------

struct target_model {
    int32_t n_embd = 0, n_vocab = 0, n_head = 0, n_head_kv = 0, n_ff = 0, head_dim = 0;
    float norm_eps = 1e-5f;
    std::vector<float> tok_embd_data, output_data, output_norm_data;
    bool has_output_norm = false, has_output = false;
};

static bool load_target_model(const std::string & model_path, target_model & tgt) {
    struct gguf_init_params gp = { true, nullptr };
    struct gguf_context * guf = gguf_init_from_file(model_path.c_str(), gp);
    if (!guf) { fprintf(stderr, "error: cannot open GGUF: %s\n", model_path.c_str()); return false; }

    auto get_u32 = [&](const char * k, uint32_t d) -> uint32_t { int64_t id = gguf_find_key(guf, k); return id >= 0 ? (uint32_t)gguf_get_val_u32(guf, id) : d; };
    auto get_f32 = [&](const char * k, float d) -> float { int64_t id = gguf_find_key(guf, k); return id >= 0 ? gguf_get_val_f32(guf, id) : d; };

    // Try multiple key prefixes
    const char * prefixes[] = { "llama", "qwen2", "qwen3next", nullptr };
    for (const char ** pfx = prefixes; *pfx && tgt.n_embd == 0; pfx++) {
        char key[128];
        snprintf(key, sizeof(key), "%s.embedding_length", *pfx);
        tgt.n_embd = (int32_t)get_u32(key, 0);
        snprintf(key, sizeof(key), "%s.attention.head_count", *pfx);
        tgt.n_head = (int32_t)get_u32(key, 0);
        snprintf(key, sizeof(key), "%s.attention.head_count_kv", *pfx);
        tgt.n_head_kv = (int32_t)get_u32(key, 0);
        snprintf(key, sizeof(key), "%s.feed_forward_length", *pfx);
        tgt.n_ff = (int32_t)get_u32(key, 0);
        snprintf(key, sizeof(key), "%s.attention.layer_norm_rms_epsilon", *pfx);
        tgt.norm_eps = get_f32(key, tgt.norm_eps);
    }
    if (!tgt.n_head_kv) { tgt.n_head_kv = tgt.n_head; }
    gguf_free(guf);

    if (tgt.n_embd == 0 || tgt.n_head == 0) {
        fprintf(stderr, "error: cannot read model hparams\n"); return false;
    }
    tgt.head_dim = tgt.n_embd / tgt.n_head;

    // Load tensors
    ggml_context * ctx_data = nullptr;
    struct gguf_init_params gp2 = { false, &ctx_data };
    guf = gguf_init_from_file(model_path.c_str(), gp2);
    if (!guf || !ctx_data) { if (guf) gguf_free(guf); return false; }

    auto load_f32 = [&](const char * name, std::vector<float> & out) -> bool {
        ggml_tensor * t = ggml_get_tensor(ctx_data, name);
        if (!t) { return false; }
        int64_t n = ggml_nelements(t);
        out.resize(n);
        if (t->type == GGML_TYPE_F32) { memcpy(out.data(), t->data, n * sizeof(float)); }
        else if (t->type == GGML_TYPE_F16) {
            auto * s = (const ggml_fp16_t *)t->data;
            for (int64_t i = 0; i < n; i++) { out[i] = ggml_fp16_to_fp32(s[i]); }
        } else if (t->type == GGML_TYPE_BF16) {
            auto * s = (const ggml_bf16_t *)t->data;
            for (int64_t i = 0; i < n; i++) { out[i] = ggml_bf16_to_fp32(s[i]); }
        } else {
            const auto * tr = ggml_get_type_traits(t->type);
            if (!tr || !tr->to_float) { return false; }
            int64_t bs = ggml_blck_size(t->type);
            size_t ts = ggml_type_size(t->type);
            auto * src = (const uint8_t *)t->data;
            for (int64_t b = 0; b < n / bs; b++) { tr->to_float(src + b * ts, out.data() + b * bs, bs); }
        }
        return true;
    };

    if (!load_f32("token_embd.weight", tgt.tok_embd_data)) { gguf_free(guf); ggml_free(ctx_data); return false; }
    tgt.n_vocab = (int32_t)(tgt.tok_embd_data.size() / tgt.n_embd);
    tgt.has_output = load_f32("output.weight", tgt.output_data);
    if (!tgt.has_output) { tgt.output_data = tgt.tok_embd_data; tgt.has_output = true; }
    tgt.has_output_norm = load_f32("output_norm.weight", tgt.output_norm_data);

    fprintf(stderr, "Target: n_embd=%d, n_vocab=%d, n_head=%d/%d, n_ff=%d, eps=%.2e\n",
            tgt.n_embd, tgt.n_vocab, tgt.n_head, tgt.n_head_kv, tgt.n_ff, tgt.norm_eps);
    gguf_free(guf); ggml_free(ctx_data);
    return true;
}

// ---------------------------------------------------------------------------
// Weight init
// ---------------------------------------------------------------------------
static void init_xavier(ggml_tensor * t, std::mt19937 & rng) {
    int64_t n = ggml_nelements(t);
    std::vector<float> d(n);
    int64_t fi = t->ne[0], fo = ggml_n_dims(t) >= 2 ? t->ne[1] : t->ne[0];
    float lim = sqrtf(6.0f / (float)(fi + fo));
    std::uniform_real_distribution<float> dist(-lim, lim);
    for (int64_t i = 0; i < n; i++) { d[i] = dist(rng); }
    ggml_backend_tensor_set(t, d.data(), 0, n * sizeof(float));
}

static void init_ones(ggml_tensor * t) {
    int64_t n = ggml_nelements(t);
    std::vector<float> d(n, 1.0f);
    ggml_backend_tensor_set(t, d.data(), 0, n * sizeof(float));
}

// ---------------------------------------------------------------------------
// GGUF export
// ---------------------------------------------------------------------------
static bool save_deagle_gguf(
        const char * output_path,
        const int32_t * layer_indices, int n_feature_layers,
        int n_embd, int n_head, int n_head_kv, int n_ff,
        float norm_eps, int n_decoder_layers, int block_size, int mask_token_id,
        const std::vector<std::vector<ggml_tensor *>> & layer_weights,
        ggml_tensor * fc_w, ggml_tensor * pos_embd) {

    struct gguf_context * guf = gguf_init_empty();
    if (!guf) { return false; }

    gguf_set_arr_data(guf, "deagle.layer_indices", GGUF_TYPE_INT32, layer_indices, n_feature_layers);
    gguf_set_val_u32(guf, "deagle.n_feature_layers", (uint32_t)n_feature_layers);
    gguf_set_val_u32(guf, "deagle.hidden_size", (uint32_t)n_embd);
    gguf_set_val_u32(guf, "deagle.n_head", (uint32_t)n_head);
    gguf_set_val_u32(guf, "deagle.n_head_kv", (uint32_t)n_head_kv);
    gguf_set_val_u32(guf, "deagle.n_ff", (uint32_t)n_ff);
    gguf_set_val_f32(guf, "deagle.norm_eps", norm_eps);
    gguf_set_val_u32(guf, "deagle.n_decoder_layers", (uint32_t)n_decoder_layers);
    gguf_set_val_u32(guf, "deagle.block_size", (uint32_t)block_size);
    gguf_set_val_u32(guf, "deagle.mask_token_id", (uint32_t)mask_token_id);

    std::vector<ggml_context *> tmp_ctxs;

    auto add_tensor = [&](const char * name, ggml_tensor * t) {
        size_t nb = ggml_nbytes(t);
        std::vector<uint8_t> buf(nb);
        ggml_backend_tensor_get(t, buf.data(), 0, nb);
        struct ggml_init_params p = { ggml_tensor_overhead() + nb, nullptr, false };
        ggml_context * ctx = ggml_init(p);
        tmp_ctxs.push_back(ctx);
        ggml_tensor * tmp = ggml_n_dims(t) == 1
            ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, t->ne[0])
            : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, t->ne[0], t->ne[1]);
        ggml_set_name(tmp, name);
        memcpy(tmp->data, buf.data(), nb);
        gguf_add_tensor(guf, tmp);
    };

    add_tensor("deagle.fc.weight", fc_w);
    add_tensor("deagle.pos_embd.weight", pos_embd);

    const char * layer_tensor_names[] = {
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
    };

    for (int l = 0; l < n_decoder_layers; l++) {
        for (int t = 0; t < 9; t++) {
            char name[128];
            snprintf(name, sizeof(name), "deagle.decoder.blk.%d.%s", l, layer_tensor_names[t]);
            add_tensor(name, layer_weights[l][t]);
        }
    }

    fprintf(stderr, "Writing GGUF to '%s'...\n", output_path);
    gguf_write_to_file(guf, output_path, false);
    gguf_free(guf);
    for (auto * c : tmp_ctxs) { ggml_free(c); }
    fprintf(stderr, "Saved DEagle head to '%s'\n", output_path);
    return true;
}

// lr_opt is defined in common/common.h — reuse it

// ---------------------------------------------------------------------------
// AdamW CPU step
// ---------------------------------------------------------------------------
static void adamw_step(float * param, const float * grad, float * m, float * v,
                       int64_t n, float lr, float b1, float b2, float eps, float wd, int iter) {
    float bc1 = 1.0f / (1.0f - powf(b1, (float)iter));
    float bc2 = 1.0f / (1.0f - powf(b2, (float)iter));
    for (int64_t i = 0; i < n; i++) {
        m[i] = b1 * m[i] + (1 - b1) * grad[i];
        v[i] = b2 * v[i] + (1 - b2) * grad[i] * grad[i];
        param[i] = param[i] * (1 - lr * wd) - lr * (m[i] * bc1) / (sqrtf(v[i] * bc2) + eps);
    }
}

// ---------------------------------------------------------------------------
// GPU state: per-layer trainable weights + graph
// ---------------------------------------------------------------------------
struct gpu_state {
    ggml_backend_t        backend_gpu  = nullptr;
    ggml_backend_sched_t  sched        = nullptr;
    ggml_context *        ctx_static   = nullptr;
    ggml_context *        ctx_compute  = nullptr;
    ggml_backend_buffer_t buf_static   = nullptr;
    ggml_opt_context_t    opt_ctx      = nullptr;
    ggml_cgraph *         gf           = nullptr;
    ggml_opt_result_t     result       = nullptr;

    // FC weight + position embeddings
    ggml_tensor * fc_w = nullptr;
    ggml_tensor * pos_embd = nullptr;  // [n_embd, block_size]

    // Per-decoder-layer trainable weights
    struct layer_weights {
        ggml_tensor * attn_norm = nullptr;
        ggml_tensor * attn_q   = nullptr;
        ggml_tensor * attn_k   = nullptr;
        ggml_tensor * attn_v   = nullptr;
        ggml_tensor * attn_out = nullptr;
        ggml_tensor * ffn_norm = nullptr;
        ggml_tensor * ffn_gate = nullptr;
        ggml_tensor * ffn_up   = nullptr;
        ggml_tensor * ffn_down = nullptr;
    };
    layer_weights layers[MAX_DECODER_LAYERS];
    int n_layers = 0;

    // Frozen weights
    ggml_tensor * t_tok_embd    = nullptr;
    ggml_tensor * t_output      = nullptr;
    ggml_tensor * t_output_norm = nullptr;

    // Input/output
    ggml_tensor * inputs  = nullptr;
    ggml_tensor * outputs = nullptr;

    std::vector<float>   batch_inputs;
    std::vector<float>   batch_labels;
    std::vector<int64_t> label_set_positions;

    // All trainable param pointers (fc + pos_embd + per-layer)
    std::vector<ggml_tensor *> all_params() {
        std::vector<ggml_tensor *> p;
        p.push_back(fc_w);
        p.push_back(pos_embd);
        for (int l = 0; l < n_layers; l++) {
            p.push_back(layers[l].attn_norm);
            p.push_back(layers[l].attn_q);
            p.push_back(layers[l].attn_k);
            p.push_back(layers[l].attn_v);
            p.push_back(layers[l].attn_out);
            p.push_back(layers[l].ffn_norm);
            p.push_back(layers[l].ffn_gate);
            p.push_back(layers[l].ffn_up);
            p.push_back(layers[l].ffn_down);
        }
        return p;
    }

    // Per-layer weights for GGUF export
    std::vector<std::vector<ggml_tensor *>> layer_tensors_for_export() {
        std::vector<std::vector<ggml_tensor *>> out(n_layers);
        for (int l = 0; l < n_layers; l++) {
            out[l] = {
                layers[l].attn_norm, layers[l].attn_q, layers[l].attn_k, layers[l].attn_v,
                layers[l].attn_out, layers[l].ffn_norm, layers[l].ffn_gate, layers[l].ffn_up,
                layers[l].ffn_down
            };
        }
        return out;
    }
};

static void free_gpu_state(gpu_state & gs) {
    if (gs.result)     ggml_opt_result_free(gs.result);
    if (gs.opt_ctx)    ggml_opt_free(gs.opt_ctx);
    if (gs.sched)      ggml_backend_sched_free(gs.sched);
    if (gs.ctx_compute) ggml_free(gs.ctx_compute);
    if (gs.buf_static)  ggml_backend_buffer_free(gs.buf_static);
    if (gs.ctx_static)  ggml_free(gs.ctx_static);
    if (gs.backend_gpu) ggml_backend_free(gs.backend_gpu);
}

// ---------------------------------------------------------------------------
// Build the block-parallel forward graph
// ---------------------------------------------------------------------------
static bool init_gpu(gpu_state & gs, int gpu_id, ggml_backend_t backend_cpu,
                     int feat_dim, int block_size, int n_decoder_layers,
                     int n_embd, int n_vocab, int n_head, int n_head_kv, int n_ff,
                     int head_dim, float norm_eps, int batch_size, bool has_output_norm,
                     const target_model & tgt, float grad_clip, std::mt19937 & rng) {

    gs.n_layers = n_decoder_layers;

#ifdef GGML_USE_CUDA
    gs.backend_gpu = ggml_backend_cuda_init(gpu_id);
#else
    gs.backend_gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
#endif
    if (!gs.backend_gpu) { fprintf(stderr, "error: no GPU backend\n"); return false; }

    // Static tensors: tok_embd + output + output_norm + fc_w + pos_embd + inputs + per-layer(9)
    int n_static = 10 + 9 * n_decoder_layers;  // pad generously
    ggml_init_params sp = { (size_t)n_static * ggml_tensor_overhead(), nullptr, true };
    gs.ctx_static = ggml_init(sp);

    // Frozen weights
    gs.t_tok_embd = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(gs.t_tok_embd, "tok_embd");
    gs.t_output = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(gs.t_output, "output");
    if (has_output_norm) {
        gs.t_output_norm = ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_F32, n_embd);
        ggml_set_name(gs.t_output_norm, "output_norm");
    }

    // FC weight
    gs.fc_w = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, feat_dim, n_embd);
    ggml_set_name(gs.fc_w, "fc_w"); ggml_set_param(gs.fc_w);

    // Learned position embeddings [n_embd, block_size]
    gs.pos_embd = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, n_embd, block_size);
    ggml_set_name(gs.pos_embd, "pos_embd"); ggml_set_param(gs.pos_embd);

    // Per-layer weights
    for (int l = 0; l < n_decoder_layers; l++) {
        auto & lw = gs.layers[l];
        char name[64];
        auto mk = [&](const char * suffix, int64_t d0, int64_t d1) -> ggml_tensor * {
            snprintf(name, sizeof(name), "l%d_%s", l, suffix);
            ggml_tensor * t = (d1 > 0) ? ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, d0, d1)
                                        : ggml_new_tensor_1d(gs.ctx_static, GGML_TYPE_F32, d0);
            ggml_set_name(t, name); ggml_set_param(t);
            return t;
        };
        lw.attn_norm = mk("an", n_embd, 0);
        lw.attn_q    = mk("aq", n_embd, n_embd);
        lw.attn_k    = mk("ak", n_embd, head_dim * n_head_kv);
        lw.attn_v    = mk("av", n_embd, head_dim * n_head_kv);
        lw.attn_out  = mk("ao", n_embd, n_embd);
        lw.ffn_norm  = mk("fn", n_embd, 0);
        lw.ffn_gate  = mk("fg", n_embd, n_ff);
        lw.ffn_up    = mk("fu", n_embd, n_ff);
        lw.ffn_down  = mk("fd", n_ff, n_embd);
    }

    // Input: features [feat_dim] + block_size token IDs (as float for embedding lookup)
    int input_dim = feat_dim + block_size;
    gs.inputs = ggml_new_tensor_2d(gs.ctx_static, GGML_TYPE_F32, input_dim, batch_size);
    ggml_set_name(gs.inputs, "inputs");

    // Allocate on GPU
    gs.buf_static = ggml_backend_alloc_ctx_tensors(gs.ctx_static, gs.backend_gpu);
    if (!gs.buf_static) { fprintf(stderr, "error: GPU alloc failed\n"); return false; }

    // Set frozen weights
    ggml_backend_tensor_set(gs.t_tok_embd, tgt.tok_embd_data.data(), 0, tgt.tok_embd_data.size() * sizeof(float));
    ggml_backend_tensor_set(gs.t_output, tgt.output_data.data(), 0, tgt.output_data.size() * sizeof(float));
    if (gs.t_output_norm) {
        ggml_backend_tensor_set(gs.t_output_norm, tgt.output_norm_data.data(), 0, tgt.output_norm_data.size() * sizeof(float));
    }

    // Init trainable weights
    init_xavier(gs.fc_w, rng);
    init_xavier(gs.pos_embd, rng);
    for (int l = 0; l < n_decoder_layers; l++) {
        auto & lw = gs.layers[l];
        init_ones(lw.attn_norm);
        init_xavier(lw.attn_q, rng);
        init_xavier(lw.attn_k, rng);
        init_xavier(lw.attn_v, rng);
        init_xavier(lw.attn_out, rng);
        init_ones(lw.ffn_norm);
        init_xavier(lw.ffn_gate, rng);
        init_xavier(lw.ffn_up, rng);
        init_xavier(lw.ffn_down, rng);
    }

    // Build forward graph — must match inference decoder exactly:
    //   Full block-parallel attention with RoPE + context cross-attention
    //
    // Input layout per batch example: [features(feat_dim), tok0, tok1, ..., tok_{block_size-1}]
    // Each example processes block_size tokens through full attention together.
    //
    // To handle batching with full block attention: we process each example independently
    // using ne[2] batch dimension (block tokens in ne[1], batch in ne[2]).
    //
    // Output: [n_vocab, block_size * batch_size] (positions interleaved with batch for CE loss)

    const size_t graph_size = 16384;
    const int kv_len = 1 + block_size;  // 1 context + block_size tokens
    const float attn_scale = 1.0f / sqrtf((float)head_dim);

    ggml_init_params cp = { graph_size * ggml_tensor_overhead() + 6 * ggml_graph_overhead(), nullptr, true };
    gs.ctx_compute = ggml_init(cp);
    ggml_context * c = gs.ctx_compute;

    // Extract features -> FC -> fused [n_embd, batch_size]
    ggml_tensor * features = ggml_view_2d(c, gs.inputs,
        feat_dim, batch_size, input_dim * sizeof(float), 0);
    ggml_tensor * fused = ggml_mul_mat(c, gs.fc_w, features);
    // fused: [n_embd, batch_size]

    // Build block token embeddings [n_embd, block_size, batch_size]
    // We look up each block position's token and stack them
    std::vector<ggml_tensor *> emb_list;
    for (int pos = 0; pos < block_size; pos++) {
        ggml_tensor * tok_f = ggml_view_2d(c, gs.inputs,
            1, batch_size, input_dim * sizeof(float), (feat_dim + pos) * sizeof(float));
        ggml_tensor * tok_ids = ggml_cast(c, ggml_cont_1d(c, tok_f, batch_size), GGML_TYPE_I32);
        ggml_tensor * emb = ggml_get_rows(c, gs.t_tok_embd, tok_ids);
        // emb: [n_embd, batch_size] -> reshape to [n_embd, 1, batch_size]
        emb = ggml_reshape_3d(c, emb, n_embd, 1, batch_size);
        emb_list.push_back(emb);
    }
    // Concat along dim 1 -> [n_embd, block_size, batch_size]
    ggml_tensor * block_embs = emb_list[0];
    for (int p = 1; p < block_size; p++) {
        block_embs = ggml_concat(c, block_embs, emb_list[p], 1);
    }

    // Block positions [block_size] — static, created as constant
    // RoPE positions: 1, 2, ..., block_size (context at 0)
    ggml_tensor * block_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, block_size);
    ggml_set_name(block_pos, "block_pos");
    ggml_set_input(block_pos);

    // Context position [1] — always 0
    ggml_tensor * ctx_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    ggml_set_name(ctx_pos, "ctx_pos");
    ggml_set_input(ctx_pos);

    // Causal mask [kv_len, block_size] — context always visible, block causal
    ggml_tensor * causal_mask = ggml_new_tensor_2d(c, GGML_TYPE_F32, kv_len, block_size);
    ggml_set_name(causal_mask, "causal_mask");
    ggml_set_input(causal_mask);

    // Reshape fused for 3D ops: [n_embd, 1, batch_size]
    ggml_tensor * fused_3d = ggml_reshape_3d(c, fused, n_embd, 1, batch_size);

    // --- Add learned position embeddings to block tokens ---
    // x = emb(token) + pos_embd[position]
    // Context comes purely through cross-attention (K/V from fused), not added to embeddings
    ggml_tensor * x = ggml_add(c, block_embs, gs.pos_embd);  // pos_embd broadcasts across batch

    for (int l = 0; l < n_decoder_layers; l++) {
        auto & lw = gs.layers[l];

        // Pre-norm: [n_embd, block_size, batch_size]
        ggml_tensor * x_norm = ggml_rms_norm(c, x, norm_eps);
        x_norm = ggml_mul(c, x_norm, lw.attn_norm);

        // Q from block tokens: [n_embd, block_size, batch_size] -> [head_dim, n_head, block_size, batch_size]
        ggml_tensor * q = ggml_mul_mat(c, lw.attn_q, x_norm);
        q = ggml_reshape_4d(c, q, head_dim, n_head, block_size, batch_size);
        q = ggml_rope_ext(c, q, block_pos, nullptr,
            head_dim, 0, 0, 10000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // K/V from block tokens
        ggml_tensor * k_block = ggml_mul_mat(c, lw.attn_k, x_norm);
        k_block = ggml_reshape_4d(c, k_block, head_dim, n_head_kv, block_size, batch_size);
        k_block = ggml_rope_ext(c, k_block, block_pos, nullptr,
            head_dim, 0, 0, 10000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        ggml_tensor * v_block = ggml_mul_mat(c, lw.attn_v, x_norm);
        v_block = ggml_reshape_4d(c, v_block, head_dim, n_head_kv, block_size, batch_size);

        // K/V from context (fused): [n_embd, 1, batch_size] -> project
        ggml_tensor * k_ctx = ggml_mul_mat(c, lw.attn_k, fused_3d);
        k_ctx = ggml_reshape_4d(c, k_ctx, head_dim, n_head_kv, 1, batch_size);
        k_ctx = ggml_rope_ext(c, k_ctx, ctx_pos, nullptr,
            head_dim, 0, 0, 10000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        ggml_tensor * v_ctx = ggml_mul_mat(c, lw.attn_v, fused_3d);
        v_ctx = ggml_reshape_4d(c, v_ctx, head_dim, n_head_kv, 1, batch_size);

        // Concat K/V: [head_dim, n_head_kv, kv_len, batch_size]
        ggml_tensor * k_full = ggml_concat(c, k_ctx, k_block, 2);
        ggml_tensor * v_full = ggml_concat(c, v_ctx, v_block, 2);

        // GQA: repeat K/V heads
        if (n_head_kv < n_head) {
            int n_rep = n_head / n_head_kv;
            // Repeat each KV head n_rep times adjacent in the head dimension:
            // [head_dim, n_head_kv, kv_len, batch] -> [head_dim, n_head_kv, 1, kv_len*batch]
            // -> repeat ne[2] -> [head_dim, n_head_kv, n_rep, kv_len*batch]
            // -> [head_dim, n_head_kv*n_rep, kv_len, batch].
            // The merged head index is kv_head*n_rep + rep, matching how query
            // head h maps to KV head h / n_rep.
            ggml_tensor * k_r = ggml_reshape_4d(c, k_full, head_dim, n_head_kv, 1, kv_len * batch_size);
            ggml_tensor * k_rep = ggml_repeat(c, k_r,
                ggml_new_tensor_4d(c, GGML_TYPE_F32, head_dim, n_head_kv, n_rep, kv_len * batch_size));
            k_full = ggml_reshape_4d(c, k_rep, head_dim, n_head, kv_len, batch_size);

            ggml_tensor * v_r = ggml_reshape_4d(c, v_full, head_dim, n_head_kv, 1, kv_len * batch_size);
            ggml_tensor * v_rep = ggml_repeat(c, v_r,
                ggml_new_tensor_4d(c, GGML_TYPE_F32, head_dim, n_head_kv, n_rep, kv_len * batch_size));
            v_full = ggml_reshape_4d(c, v_rep, head_dim, n_head, kv_len, batch_size);
        }

        // Attention: Q [hd, nh, bs, B] x K [hd, nh, kv, B] -> [kv, bs, nh, B]
        // Permute to [head_dim, seq, n_head, batch]
        ggml_tensor * q4 = ggml_permute(c, q, 0, 2, 1, 3);        // [hd, bs, nh, B]
        ggml_tensor * k4 = ggml_permute(c, k_full, 0, 2, 1, 3);   // [hd, kv, nh, B]
        ggml_tensor * v4 = ggml_permute(c, v_full, 0, 2, 1, 3);   // [hd, kv, nh, B]

        ggml_tensor * kq = ggml_mul_mat(c, k4, q4);  // [kv, bs, nh, B]
        ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
        kq = ggml_scale(c, kq, attn_scale);
        kq = ggml_add(c, kq, causal_mask);  // causal within block
        kq = ggml_soft_max(c, kq);

        v4 = ggml_cont(c, ggml_transpose(c, v4));  // [kv, hd, nh, B]
        ggml_tensor * kqv = ggml_mul_mat(c, v4, kq);  // [hd, bs, nh, B]

        // Permute back: [hd, nh, bs, B]
        ggml_tensor * attn = ggml_permute(c, kqv, 0, 2, 1, 3);
        attn = ggml_cont(c, attn);
        attn = ggml_reshape_3d(c, attn, n_head * head_dim, block_size, batch_size);

        // Output projection + residual
        attn = ggml_mul_mat(c, lw.attn_out, attn);
        x = ggml_add(c, x, attn);

        // FFN
        ggml_tensor * xf = ggml_rms_norm(c, x, norm_eps);
        xf = ggml_mul(c, xf, lw.ffn_norm);
        ggml_tensor * gate = ggml_silu(c, ggml_mul_mat(c, lw.ffn_gate, xf));
        ggml_tensor * up = ggml_mul_mat(c, lw.ffn_up, xf);
        gate = ggml_mul(c, gate, up);
        ggml_tensor * fo = ggml_mul_mat(c, lw.ffn_down, gate);
        x = ggml_add(c, x, fo);
    }

    // LM head: x is [n_embd, block_size, batch_size]
    ggml_tensor * logits;
    if (gs.t_output_norm) {
        ggml_tensor * normed = ggml_rms_norm(c, x, norm_eps);
        normed = ggml_mul(c, normed, gs.t_output_norm);
        logits = ggml_mul_mat(c, gs.t_output, normed);
    } else {
        logits = ggml_mul_mat(c, gs.t_output, x);
    }
    // logits: [n_vocab, block_size, batch_size]
    // Reshape to [n_vocab, block_size * batch_size] for CE loss
    gs.outputs = ggml_reshape_2d(c, logits, n_vocab, block_size * batch_size);
    ggml_set_name(gs.outputs, "outputs");

    // Backend sched
    std::vector<ggml_backend_t> bv = { gs.backend_gpu, backend_cpu };
    gs.sched = ggml_backend_sched_new(bv.data(), nullptr, (int)bv.size(), graph_size, false, true);

    gs.gf = ggml_new_graph_custom(gs.ctx_compute, graph_size, true);
    ggml_build_forward_expand(gs.gf, gs.outputs);

    // Optimizer
    ggml_opt_params op = ggml_opt_default_params(gs.sched, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    op.opt_period           = 2;
    op.optimizer            = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    op.max_grad_norm        = grad_clip;
    op.force_non_chunked_ce = true;
    gs.opt_ctx = ggml_opt_init(op);
    if (!gs.opt_ctx) { return false; }
    ggml_opt_set_reuse_graphs(gs.opt_ctx, true);
    gs.result = ggml_opt_result_init();

    // Batch buffers
    gs.batch_inputs.resize((int64_t)input_dim * batch_size);
    gs.batch_labels.resize((int64_t)n_vocab * batch_size * block_size, 0.0f);

    return true;
}

// ---------------------------------------------------------------------------
// Main training loop
// ---------------------------------------------------------------------------
int main(int argc, char ** argv) {
    train_params params;
    if (!parse_args(argc, argv, params)) { return 1; }

    if (params.n_threads <= 0) {
        params.n_threads = std::max(1, (int)std::thread::hardware_concurrency());
    }

    training_data data;
    if (!load_training_data(params.features_path, params.tokens_path, data)) { return 1; }

    target_model tgt;
    if (!load_target_model(params.model_path, tgt)) { return 1; }

    const int n_embd    = tgt.n_embd;
    const int n_vocab   = tgt.n_vocab;
    const int n_head    = tgt.n_head;
    const int n_head_kv = tgt.n_head_kv;
    const int n_ff      = tgt.n_ff;
    const int head_dim  = tgt.head_dim;
    const int feat_dim  = (int)data.header.n_layers * (int)data.header.n_embd;
    const int block_size = params.block_size;
    const int batch_size = params.batch_size;
    const int input_dim  = feat_dim + block_size;

    // Need block_size + 1 tokens after each feature position for training
    const int64_t n_examples = (int64_t)(data.n_tokens - block_size - 1);
    int64_t n_train = (n_examples / batch_size) * batch_size;

    if (n_train <= 0) {
        fprintf(stderr, "error: not enough training data\n"); return 1;
    }

    ggml_backend_t backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto fn = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (fn) { fn(backend_cpu, params.n_threads); }
    }

    gpu_state gs;
    std::mt19937 rng(params.seed);
    if (!init_gpu(gs, 0, backend_cpu, feat_dim, block_size, params.n_decoder_layers,
                  n_embd, n_vocab, n_head, n_head_kv, n_ff, head_dim, tgt.norm_eps,
                  batch_size, tgt.has_output_norm, tgt, params.grad_clip, rng)) {
        ggml_backend_free(backend_cpu);
        return 1;
    }

    // Free target model data
    tgt.tok_embd_data.clear(); tgt.tok_embd_data.shrink_to_fit();
    tgt.output_data.clear();   tgt.output_data.shrink_to_fit();
    tgt.output_norm_data.clear(); tgt.output_norm_data.shrink_to_fit();

    // Validation split
    int64_t n_val = (int64_t)(n_train * params.val_split);
    n_val = (n_val / batch_size) * batch_size;
    int64_t n_train_actual = n_train - n_val;
    int64_t n_steps = n_train_actual / batch_size;

    // Collect params for AdamW
    auto param_list = gs.all_params();
    int n_params = (int)param_list.size();

    // CPU AdamW state
    std::vector<std::vector<float>> param_cpu(n_params), grad_cpu(n_params);
    std::vector<std::vector<float>> adam_m(n_params), adam_v(n_params);
    for (int p = 0; p < n_params; p++) {
        int64_t ne = ggml_nelements(param_list[p]);
        param_cpu[p].resize(ne); grad_cpu[p].resize(ne);
        adam_m[p].resize(ne, 0.0f); adam_v[p].resize(ne, 0.0f);
        ggml_backend_tensor_get(param_list[p], param_cpu[p].data(), 0, ne * sizeof(float));
    }

    // Position-weighted loss factors
    std::vector<float> pos_weights(block_size);
    float wsum = 0.0f;
    for (int k = 0; k < block_size; k++) {
        pos_weights[k] = expf(-(float)k / params.loss_gamma);
        wsum += pos_weights[k];
    }
    for (int k = 0; k < block_size; k++) { pos_weights[k] /= wsum; }

    // LR schedule
    lr_opt lr;
    int64_t total_steps = n_steps * params.n_epochs;
    lr.lr0 = params.lr;
    lr.lr_min = params.lr * params.lr_min_ratio;
    lr.wd = params.weight_decay;
    lr.epochs = (unsigned)params.n_epochs;
    lr.warmup_steps = (int)(total_steps * params.warmup_ratio);
    lr.total_steps = (int)total_steps;
    lr.use_cosine = true;
    lr.step = 0;
    lr.epoch = 0;
    lr.init();

    // Indices for shuffling
    std::vector<int64_t> indices(n_train);
    for (int64_t i = 0; i < n_train; i++) { indices[i] = i; }

    float best_val_loss = FLT_MAX;
    int patience_counter = 0;
    int adam_iter = 1;
    const int64_t n_labels = (int64_t)n_vocab * batch_size * block_size;

    fprintf(stderr, "\n=== DEagle Training ===\n");
    fprintf(stderr, "  n_decoder_layers=%d, block_size=%d, loss_gamma=%.1f\n",
            params.n_decoder_layers, block_size, params.loss_gamma);
    fprintf(stderr, "  train=%" PRId64 ", val=%" PRId64 ", steps/epoch=%" PRId64 "\n",
            n_train_actual, n_val, n_steps);
    fprintf(stderr, "  lr=%.2e, warmup=%d steps, total=%" PRId64 " steps\n",
            params.lr, lr.warmup_steps, total_steps);
    fprintf(stderr, "  trainable params: %d tensors\n\n", n_params);

    for (int epoch = 0; epoch < params.n_epochs; epoch++) {
        int64_t t0 = ggml_time_us();
        lr.epoch = (unsigned)epoch;
        std::shuffle(indices.begin(), indices.begin() + n_train_actual, rng);
        ggml_opt_result_reset(gs.result);
        ggml_opt_reset(gs.opt_ctx, false);
        double running_loss = 0.0;

        for (int64_t istep = 0; istep < n_steps; istep++) {
            // Fill batch
            for (int64_t pos : gs.label_set_positions) { gs.batch_labels[pos] = 0.0f; }
            gs.label_set_positions.clear();

            for (int b = 0; b < batch_size; b++) {
                int64_t idx = indices[istep * batch_size + b];

                // Features
                memcpy(&gs.batch_inputs[b * input_dim],
                       &data.features[idx * feat_dim], feat_dim * sizeof(float));

                // Block token IDs: position 0 = anchor (real token), positions 1+ = mask token
                // This matches inference where only the anchor is known and the rest are masked
                gs.batch_inputs[b * input_dim + feat_dim] = (float)data.tokens[idx + 1];  // anchor
                for (int p = 1; p < block_size; p++) {
                    gs.batch_inputs[b * input_dim + feat_dim + p] = (float)params.mask_token;
                }

                // Labels: position k predicts token[idx + k + 2]
                for (int p = 0; p < block_size; p++) {
                    int32_t target = data.tokens[idx + p + 2];
                    if (target >= 0 && target < n_vocab) {
                        int64_t lpos = (int64_t)(p + block_size * b) * n_vocab + target;
                        gs.batch_labels[lpos] = pos_weights[p];  // position-weighted
                        gs.label_set_positions.push_back(lpos);
                    }
                }
            }

            // Forward + backward
            ggml_backend_tensor_set(gs.inputs, gs.batch_inputs.data(), 0, gs.batch_inputs.size() * sizeof(float));
            ggml_opt_prepare_alloc(gs.opt_ctx, gs.ctx_compute, gs.gf, gs.inputs, gs.outputs);
            ggml_opt_alloc(gs.opt_ctx, true);

            // Set position + mask tensors (constant but must be set after alloc)
            {
                std::vector<int32_t> bp(block_size);
                for (int i = 0; i < block_size; i++) bp[i] = 1 + i;
                int32_t cp_val = 0;
                ggml_tensor * bp_t = ggml_graph_get_tensor(gs.gf, "block_pos");
                ggml_tensor * cp_t = ggml_graph_get_tensor(gs.gf, "ctx_pos");
                ggml_tensor * cm_t = ggml_graph_get_tensor(gs.gf, "causal_mask");
                if (bp_t) ggml_backend_tensor_set(bp_t, bp.data(), 0, block_size * sizeof(int32_t));
                if (cp_t) ggml_backend_tensor_set(cp_t, &cp_val, 0, sizeof(int32_t));
                if (cm_t) {
                    const int kvl = 1 + block_size;
                    std::vector<float> mask((size_t)kvl * block_size);
                    for (int q = 0; q < block_size; q++) {
                        for (int kv = 0; kv < kvl; kv++) {
                            mask[q * kvl + kv] = (kv == 0 || (kv - 1) <= q) ? 0.0f : -INFINITY;
                        }
                    }
                    ggml_backend_tensor_set(cm_t, mask.data(), 0, mask.size() * sizeof(float));
                }
            }

            ggml_tensor * labels = ggml_opt_labels(gs.opt_ctx);
            if (labels) {
                ggml_backend_tensor_set(labels, gs.batch_labels.data(), 0, n_labels * sizeof(float));
            }
            ggml_opt_eval(gs.opt_ctx, gs.result);
            if (ggml_opt_last_compute_status(gs.opt_ctx) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "error: optimizer compute failed (%d)\n",
                        (int) ggml_opt_last_compute_status(gs.opt_ctx));
                free_gpu_state(gs);
                ggml_backend_free(backend_cpu);
                return 1;
            }

            float batch_loss = ggml_opt_result_loss_last(gs.result);
            running_loss += batch_loss;

            // Read gradients, AdamW step, write back
            float cur_lr = lr.get_lr();
            lr.step++;

            for (int p = 0; p < n_params; p++) {
                int64_t ne = ggml_nelements(param_list[p]);
                ggml_tensor * grad_t = ggml_opt_grad_acc(gs.opt_ctx, param_list[p]);
                if (!grad_t) { continue; }
                ggml_backend_tensor_get(grad_t, grad_cpu[p].data(), 0, ne * sizeof(float));
                // Scale grads by 2.0 (opt_period=2 scales by 0.5)
                for (int64_t i = 0; i < ne; i++) { grad_cpu[p][i] *= 2.0f; }

                adamw_step(param_cpu[p].data(), grad_cpu[p].data(),
                          adam_m[p].data(), adam_v[p].data(), ne,
                          cur_lr, 0.9f, 0.999f, 1e-8f, params.weight_decay, adam_iter);
                ggml_backend_tensor_set(param_list[p], param_cpu[p].data(), 0, ne * sizeof(float));
            }
            adam_iter++;
            ggml_opt_reset(gs.opt_ctx, false);

            if ((istep + 1) % 50 == 0 || istep == n_steps - 1) {
                fprintf(stderr, "  epoch %d step %" PRId64 "/%" PRId64 " loss=%.4f lr=%.2e\n",
                        epoch + 1, istep + 1, n_steps, running_loss / (istep + 1), cur_lr);
            }
        }

        double avg_loss = running_loss / n_steps;
        int64_t t1 = ggml_time_us();

        // Validation
        double val_loss = 0.0;
        int64_t val_steps = n_val / batch_size;
        if (val_steps > 0) {
            for (int64_t vs = 0; vs < val_steps; vs++) {
                for (int64_t pos : gs.label_set_positions) { gs.batch_labels[pos] = 0.0f; }
                gs.label_set_positions.clear();

                for (int b = 0; b < batch_size; b++) {
                    int64_t idx = n_train_actual + vs * batch_size + b;
                    memcpy(&gs.batch_inputs[b * input_dim], &data.features[idx * feat_dim], feat_dim * sizeof(float));
                    for (int p = 0; p < block_size; p++) {
                        gs.batch_inputs[b * input_dim + feat_dim + p] = (float)data.tokens[idx + p + 1];
                    }
                    for (int p = 0; p < block_size; p++) {
                        int32_t target = data.tokens[idx + p + 2];
                        if (target >= 0 && target < n_vocab) {
                            int64_t lpos = (int64_t)(p + block_size * b) * n_vocab + target;
                            gs.batch_labels[lpos] = pos_weights[p];
                            gs.label_set_positions.push_back(lpos);
                        }
                    }
                }

                ggml_backend_tensor_set(gs.inputs, gs.batch_inputs.data(), 0, gs.batch_inputs.size() * sizeof(float));
                ggml_opt_prepare_alloc(gs.opt_ctx, gs.ctx_compute, gs.gf, gs.inputs, gs.outputs);
                ggml_opt_alloc(gs.opt_ctx, false);  // no backward
                {
                    std::vector<int32_t> bp(block_size);
                    for (int i = 0; i < block_size; i++) bp[i] = 1 + i;
                    int32_t cp_val = 0;
                    ggml_tensor * bp_t = ggml_graph_get_tensor(gs.gf, "block_pos");
                    ggml_tensor * cp_t = ggml_graph_get_tensor(gs.gf, "ctx_pos");
                    ggml_tensor * cm_t = ggml_graph_get_tensor(gs.gf, "causal_mask");
                    if (bp_t) ggml_backend_tensor_set(bp_t, bp.data(), 0, block_size * sizeof(int32_t));
                    if (cp_t) ggml_backend_tensor_set(cp_t, &cp_val, 0, sizeof(int32_t));
                    if (cm_t) {
                        const int kvl = 1 + block_size;
                        std::vector<float> mask((size_t)kvl * block_size);
                        for (int q = 0; q < block_size; q++) {
                            for (int kv = 0; kv < kvl; kv++) {
                                mask[q * kvl + kv] = (kv == 0 || (kv - 1) <= q) ? 0.0f : -INFINITY;
                            }
                        }
                        ggml_backend_tensor_set(cm_t, mask.data(), 0, mask.size() * sizeof(float));
                    }
                }
                ggml_tensor * labels = ggml_opt_labels(gs.opt_ctx);
                if (labels) { ggml_backend_tensor_set(labels, gs.batch_labels.data(), 0, n_labels * sizeof(float)); }
                ggml_opt_eval(gs.opt_ctx, gs.result);
                if (ggml_opt_last_compute_status(gs.opt_ctx) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "error: optimizer compute failed (%d)\n",
                            (int) ggml_opt_last_compute_status(gs.opt_ctx));
                    free_gpu_state(gs);
                    ggml_backend_free(backend_cpu);
                    return 1;
                }
                val_loss += ggml_opt_result_loss_last(gs.result);
                ggml_opt_reset(gs.opt_ctx, false);
            }
            val_loss /= val_steps;
        }

        fprintf(stderr, "Epoch %d: train_loss=%.4f val_loss=%.4f (%.1fs)\n",
                epoch + 1, avg_loss, val_loss, (t1 - t0) / 1e6);

        // Checkpoint best
        if (val_loss < best_val_loss) {
            best_val_loss = (float)val_loss;
            patience_counter = 0;
            auto lw = gs.layer_tensors_for_export();
            save_deagle_gguf(params.output_path.c_str(),
                data.header.layer_indices, (int)data.header.n_layers,
                n_embd, n_head, n_head_kv, n_ff, tgt.norm_eps,
                params.n_decoder_layers, block_size, params.mask_token,
                lw, gs.fc_w, gs.pos_embd);
        } else {
            patience_counter++;
            if (patience_counter >= params.patience) {
                fprintf(stderr, "Early stopping at epoch %d (patience=%d)\n", epoch + 1, params.patience);
                break;
            }
        }
    }

    free_gpu_state(gs);
    ggml_backend_free(backend_cpu);
    fprintf(stderr, "\nDone. Best val_loss=%.4f\n", best_val_loss);
    return 0;
}
