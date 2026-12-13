// Medusa head training tool
//
// Trains Medusa-style draft heads (classic MLP / hydra / eagle_lite)
// from pre-extracted features produced by eagle3-extract (with 1 or 3 layers).
//
// The feature file uses the same format as eagle3-extract but only the first
// n_embd floats per token are used (final hidden state).
//
// Usage:
//   medusa-train --features data.features --tokens data.tokens
//                --model target.gguf --output medusa.gguf
//                --mode classic --n-heads 4 --epochs 10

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

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

static constexpr uint32_t EA3F_MAGIC   = 0x45413346; // "EA3F" — shared with eagle3-extract
static constexpr uint32_t EA3F_VERSION = 1;

#define MAX_MEDUSA_HEADS 8

enum medusa_mode {
    MODE_CLASSIC    = 0,
    MODE_HYDRA      = 1,
    MODE_EAGLE_LITE = 2,
    // Early-exit shortcut head: predicts token[p+1] from the captured
    // mid-layer hidden state.  Used at inference time to skip target
    // layers above the capture point when confidence is high.  Same
    // two-matrix MLP shape as a single hydra head, but loss targets
    // offset +1 instead of +2 and n_heads is conventionally 1.
    MODE_SHORTCUT   = 3,
    // Multi-checkpoint shortcut heads (Magic.dev-style per-layer token
    // skipping).  One head per captured feature layer — each predicts
    // token[p+1] from its own mid-layer hidden.  At inference, the
    // decode loop checks each head's confidence in order and exits at
    // the first one above threshold, skipping all target layers beyond
    // that checkpoint.  Feature layers are determined by the features
    // file (up to EAGLE3_MAX_LAYERS = 8); --n-heads caps the number
    // trained.
    MODE_MULTISKIP  = 4,
    // Attentive hydra: single-layer transformer decoder with real causal
    // attention + KV cache.  Same as EAGLE-lite but with actual attention
    // computation (not just V passthrough), giving temporal context across
    // the draft rollout.  Dramatically improves acceptance over MLP-only hydra.
    MODE_HYDRA_ATTN = 5,
};

// ---------------------------------------------------------------------------
// CLI Parameters
// ---------------------------------------------------------------------------

struct train_params {
    std::string features_path;
    std::string tokens_path;
    std::string model_path;
    std::string output_path = "medusa.gguf";

    medusa_mode mode     = MODE_CLASSIC;
    int32_t n_heads      = 4;
    int32_t n_epochs     = 10;
    int32_t batch_size   = 512;
    float   lr           = 3e-4f;
    float   grad_clip    = 1.0f;
    float   weight_decay = 0.01f;
    float   val_split    = 0.1f;
    int32_t seed         = 42;
    int32_t n_threads    = 0;
    int32_t seq_len      = 4;

    float   warmup_ratio  = 0.05f;
    float   lr_min_ratio  = 0.01f;
    int32_t patience      = 3;
};

static void print_usage(const char * argv0) {
    fprintf(stderr, "Medusa head training tool\n\n");
    fprintf(stderr, "Usage: %s [options]\n\n", argv0);
    fprintf(stderr, "Required:\n");
    fprintf(stderr, "  --features PATH      path to .features file\n");
    fprintf(stderr, "  --tokens PATH        path to .tokens file\n");
    fprintf(stderr, "  --model PATH         path to target model GGUF\n");
    fprintf(stderr, "\nOptional:\n");
    fprintf(stderr, "  --output PATH        output GGUF (default: medusa.gguf)\n");
    fprintf(stderr, "  --mode MODE          classic|hydra|eagle_lite|shortcut|multiskip (default: classic)\n");
    fprintf(stderr, "                       shortcut:  single early-exit head on mid-layer features\n");
    fprintf(stderr, "                                  (predicts token[p+1] directly)\n");
    fprintf(stderr, "                       multiskip: Magic.dev-style N-checkpoint early-exit heads\n");
    fprintf(stderr, "                                  (one per captured feature layer, n_heads auto-capped)\n");
    fprintf(stderr, "  --n-heads N          number of prediction heads (default: 4)\n");
    fprintf(stderr, "  --epochs N           training epochs (default: 10)\n");
    fprintf(stderr, "  --batch-size N       batch size (default: 512)\n");
    fprintf(stderr, "  --lr F               learning rate (default: 3e-4)\n");
    fprintf(stderr, "  --grad-clip F        gradient clipping (default: 1.0)\n");
    fprintf(stderr, "  --val-split F        validation split (default: 0.1)\n");
    fprintf(stderr, "  --seed N             random seed (default: 42)\n");
    fprintf(stderr, "  --threads N          CPU threads (default: auto)\n");
    fprintf(stderr, "  --seq-len N          prediction depth (default: 4)\n");
    fprintf(stderr, "  --warmup-ratio F     LR warmup fraction (default: 0.05)\n");
    fprintf(stderr, "  --lr-min-ratio F     min LR fraction (default: 0.01)\n");
    fprintf(stderr, "  --patience N         early stopping patience (default: 3)\n");
    fprintf(stderr, "\n");
}

static bool parse_args(int argc, char ** argv, train_params & params) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") { print_usage(argv[0]); return false; }

        if      (arg == "--features"    && i + 1 < argc) { params.features_path = argv[++i]; }
        else if (arg == "--tokens"      && i + 1 < argc) { params.tokens_path = argv[++i]; }
        else if (arg == "--model"       && i + 1 < argc) { params.model_path = argv[++i]; }
        else if (arg == "--output"      && i + 1 < argc) { params.output_path = argv[++i]; }
        else if (arg == "--mode"        && i + 1 < argc) {
            std::string m = argv[++i];
            if      (m == "classic")    { params.mode = MODE_CLASSIC; }
            else if (m == "hydra")      { params.mode = MODE_HYDRA; }
            else if (m == "eagle_lite") { params.mode = MODE_EAGLE_LITE; }
            else if (m == "shortcut")   { params.mode = MODE_SHORTCUT; }
            else if (m == "multiskip")  { params.mode = MODE_MULTISKIP; }
            else if (m == "hydra_attn") { params.mode = MODE_HYDRA_ATTN; }
            else { fprintf(stderr, "error: unknown mode '%s'\n", m.c_str()); return false; }
        }
        else if (arg == "--n-heads"     && i + 1 < argc) { params.n_heads = std::atoi(argv[++i]); }
        else if (arg == "--epochs"      && i + 1 < argc) { params.n_epochs = std::atoi(argv[++i]); }
        else if (arg == "--batch-size"  && i + 1 < argc) { params.batch_size = std::atoi(argv[++i]); }
        else if (arg == "--lr"          && i + 1 < argc) { params.lr = (float)std::atof(argv[++i]); }
        else if (arg == "--grad-clip"   && i + 1 < argc) { params.grad_clip = (float)std::atof(argv[++i]); }
        else if (arg == "--weight-decay" && i + 1 < argc) { params.weight_decay = (float)std::atof(argv[++i]); }
        else if (arg == "--val-split"   && i + 1 < argc) { params.val_split = (float)std::atof(argv[++i]); }
        else if (arg == "--seed"        && i + 1 < argc) { params.seed = std::atoi(argv[++i]); }
        else if (arg == "--threads"     && i + 1 < argc) { params.n_threads = std::atoi(argv[++i]); }
        else if (arg == "--seq-len"     && i + 1 < argc) { params.seq_len = std::atoi(argv[++i]); }
        else if (arg == "--warmup-ratio" && i + 1 < argc) { params.warmup_ratio = (float)std::atof(argv[++i]); }
        else if (arg == "--lr-min-ratio" && i + 1 < argc) { params.lr_min_ratio = (float)std::atof(argv[++i]); }
        else if (arg == "--patience"    && i + 1 < argc) { params.patience = std::atoi(argv[++i]); }
        else { fprintf(stderr, "error: unknown argument '%s'\n", arg.c_str()); print_usage(argv[0]); return false; }
    }

    if (params.features_path.empty()) { fprintf(stderr, "error: --features required\n"); return false; }
    if (params.tokens_path.empty())   { fprintf(stderr, "error: --tokens required\n"); return false; }
    if (params.model_path.empty())    { fprintf(stderr, "error: --model required\n"); return false; }
    if (params.seq_len < 1) {
        fprintf(stderr, "error: --seq-len must be at least 1\n"); return false;
    }
    if (params.n_heads < 1 || params.n_heads > MAX_MEDUSA_HEADS) {
        fprintf(stderr, "error: --n-heads must be 1-%d\n", MAX_MEDUSA_HEADS); return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Feature/token data (same format as eagle3-extract)
// ---------------------------------------------------------------------------

// Packed to match eagle3-extract's on-disk layout (no padding between
// Variable-length header: layer_indices has n_layers entries (1-8).
// Read dynamically — don't use a fixed struct.
struct feature_header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_embd;
    uint32_t n_layers;
    int32_t  layer_indices[8];  // up to 8, only first n_layers are valid
    uint64_t n_tokens;
    size_t   header_size;       // actual bytes consumed (for features offset)
};

struct training_data {
    feature_header header;
    const float * features = nullptr;
    void *        features_mmap = MAP_FAILED;
    size_t        features_mmap_size = 0;
    int           features_fd = -1;
    std::vector<int32_t> tokens;
    uint64_t n_tokens = 0;
    int32_t  feat_dim = 0; // floats per token in file (3*n_embd for eagle3, 1*n_embd for final-hidden)

    ~training_data() {
        if (features_mmap != MAP_FAILED) munmap(features_mmap, features_mmap_size);
        if (features_fd >= 0) close(features_fd);
    }
};

static bool load_training_data(const std::string & feat_path, const std::string & tok_path, training_data & data) {
    data.features_fd = open(feat_path.c_str(), O_RDONLY);
    if (data.features_fd < 0) { fprintf(stderr, "error: cannot open '%s'\n", feat_path.c_str()); return false; }

    struct stat st;
    if (fstat(data.features_fd, &st) != 0) { fprintf(stderr, "error: cannot stat '%s'\n", feat_path.c_str()); return false; }
    data.features_mmap_size = st.st_size;

    if (data.features_mmap_size < 28) { fprintf(stderr, "error: file too small\n"); return false; }  // minimum: 16 + 4 (1 layer) + 8

    data.features_mmap = mmap(nullptr, data.features_mmap_size, PROT_READ, MAP_PRIVATE, data.features_fd, 0);
    if (data.features_mmap == MAP_FAILED) { fprintf(stderr, "error: mmap failed\n"); return false; }
#ifdef MADV_RANDOM
    madvise(data.features_mmap, data.features_mmap_size, MADV_RANDOM);
#endif

    // Parse variable-length header: magic + version + n_embd + n_layers + layer_indices[n_layers] + n_tokens
    {
        const uint8_t * p = (const uint8_t *) data.features_mmap;
        memcpy(&data.header.magic,    p +  0, 4);
        memcpy(&data.header.version,  p +  4, 4);
        memcpy(&data.header.n_embd,   p +  8, 4);
        memcpy(&data.header.n_layers, p + 12, 4);
        if (data.header.n_layers > 8) { fprintf(stderr, "error: too many layers (%u)\n", data.header.n_layers); return false; }
        size_t off = 16;
        memset(data.header.layer_indices, 0, sizeof(data.header.layer_indices));
        memcpy(data.header.layer_indices, p + off, data.header.n_layers * 4);
        off += data.header.n_layers * 4;
        memcpy(&data.header.n_tokens, p + off, 8);
        off += 8;
        data.header.header_size = off;
    }
    if (data.header.magic != EA3F_MAGIC) { fprintf(stderr, "error: bad magic\n"); return false; }

    data.n_tokens = data.header.n_tokens;
    // Feature file may contain 1 or 3 layers — detect from file
    data.feat_dim = (int32_t)(data.header.n_layers * data.header.n_embd);
    if (data.feat_dim == 0) {
        // Fallback: assume 3 layers (standard eagle3 format)
        data.feat_dim = 3 * (int32_t)data.header.n_embd;
    }

    fprintf(stderr, "Features: %" PRIu64 " tokens, n_embd=%u, n_layers=%u, feat_dim=%d (%.1f GB)\n",
            data.n_tokens, data.header.n_embd, data.header.n_layers,
            data.feat_dim, data.features_mmap_size / 1e9);

    size_t expected = data.header.header_size + (size_t)data.n_tokens * data.feat_dim * sizeof(float);
    if (data.features_mmap_size < expected) {
        fprintf(stderr, "error: features file too small: %zu < %zu\n", data.features_mmap_size, expected);
        return false;
    }
    data.features = (const float *)((const char *)data.features_mmap + data.header.header_size);

    // Load tokens
    FILE * ft = fopen(tok_path.c_str(), "rb");
    if (!ft) { fprintf(stderr, "error: cannot open '%s'\n", tok_path.c_str()); return false; }
    uint64_t n_tok;
    if (fread(&n_tok, 8, 1, ft) != 1) { fclose(ft); return false; }
    if (n_tok != data.n_tokens) {
        fprintf(stderr, "error: token count mismatch\n"); fclose(ft); return false;
    }
    data.tokens.resize(data.n_tokens);
    size_t nread = fread(data.tokens.data(), 4, data.n_tokens, ft);
    fclose(ft);
    if (nread != data.n_tokens) { fprintf(stderr, "error: short read\n"); return false; }
    return true;
}

// ---------------------------------------------------------------------------
// Target model weights (same as eagle3-train)
// ---------------------------------------------------------------------------

struct target_model {
    int32_t n_embd = 0, n_vocab = 0, n_head = 0, n_head_kv = 0, n_ff = 0, head_dim = 0;
    float norm_eps = 1e-5f;
    std::vector<float> tok_embd_data, output_data, output_norm_data;
    bool has_output_norm = false, has_output = false;
};

static bool load_target_model(const std::string & path, target_model & tgt) {
    struct gguf_init_params gp = { true, nullptr };
    struct gguf_context * guf = gguf_init_from_file(path.c_str(), gp);
    if (!guf) { fprintf(stderr, "error: cannot open '%s'\n", path.c_str()); return false; }

    auto get_u32 = [&](const char * key, uint32_t def) -> uint32_t {
        int64_t id = gguf_find_key(guf, key);
        if (id < 0) return def;
        // Some architectures (Gemma-4 ISWA) store hparams as per-layer arrays.
        // Accept either scalar or array; for array, return the first element
        // (they're typically uniform across layers except for sliding-window
        // pattern, which we handle elsewhere).
        if (gguf_get_kv_type(guf, id) == GGUF_TYPE_ARRAY) {
            if (gguf_get_arr_n(guf, id) == 0) return def;
            const void * arr = gguf_get_arr_data(guf, id);
            return ((const uint32_t *)arr)[0];
        }
        return gguf_get_val_u32(guf, id);
    };
    auto get_f32 = [&](const char * key, float def) -> float {
        int64_t id = gguf_find_key(guf, key); return (id >= 0) ? gguf_get_val_f32(guf, id) : def;
    };

    // Try different key prefixes
    const char * prefixes[] = { "llama", "qwen2", "qwen3next", "gemma", "gemma2", "gemma3", "gemma4" };
    for (auto * p : prefixes) {
        char key[128];
        if (tgt.n_embd == 0)    { snprintf(key, sizeof(key), "%s.embedding_length", p);              tgt.n_embd    = (int32_t)get_u32(key, 0); }
        if (tgt.n_head == 0)    { snprintf(key, sizeof(key), "%s.attention.head_count", p);           tgt.n_head    = (int32_t)get_u32(key, 0); }
        if (tgt.n_head_kv == 0) { snprintf(key, sizeof(key), "%s.attention.head_count_kv", p);        tgt.n_head_kv = (int32_t)get_u32(key, 0); }
        if (tgt.n_ff == 0)      { snprintf(key, sizeof(key), "%s.feed_forward_length", p);            tgt.n_ff      = (int32_t)get_u32(key, 0); }
        if (tgt.norm_eps == 1e-5f) { snprintf(key, sizeof(key), "%s.attention.layer_norm_rms_epsilon", p); tgt.norm_eps = get_f32(key, 1e-5f); }
    }
    if (tgt.n_head_kv == 0) tgt.n_head_kv = tgt.n_head;
    if (tgt.n_embd == 0 || tgt.n_head == 0) { fprintf(stderr, "error: cannot read hparams\n"); gguf_free(guf); return false; }
    tgt.head_dim = tgt.n_embd / tgt.n_head;
    gguf_free(guf);

    // Load tensors
    ggml_context * ctx = nullptr;
    struct gguf_init_params gp2 = { false, &ctx };
    guf = gguf_init_from_file(path.c_str(), gp2);
    if (!guf || !ctx) { if (guf) gguf_free(guf); return false; }

    auto load_f32 = [&](const char * name, std::vector<float> & out) -> bool {
        ggml_tensor * t = ggml_get_tensor(ctx, name);
        if (!t) return false;
        int64_t n = ggml_nelements(t);
        out.resize(n);
        if (t->type == GGML_TYPE_F32) { memcpy(out.data(), t->data, n * sizeof(float)); }
        else if (t->type == GGML_TYPE_F16) {
            auto * s = (const ggml_fp16_t *)t->data;
            for (int64_t i = 0; i < n; i++) out[i] = ggml_fp16_to_fp32(s[i]);
        } else if (t->type == GGML_TYPE_BF16) {
            auto * s = (const ggml_bf16_t *)t->data;
            for (int64_t i = 0; i < n; i++) out[i] = ggml_bf16_to_fp32(s[i]);
        } else {
            auto * traits = ggml_get_type_traits(t->type);
            if (!traits || !traits->to_float) return false;
            int64_t bs = ggml_blck_size(t->type);
            size_t ts = ggml_type_size(t->type);
            auto * src = (const uint8_t *)t->data;
            for (int64_t b = 0; b < n / bs; b++) traits->to_float(src + b * ts, out.data() + b * bs, bs);
        }
        return true;
    };

    if (!load_f32("token_embd.weight", tgt.tok_embd_data)) { fprintf(stderr, "error: missing tok_embd\n"); gguf_free(guf); ggml_free(ctx); return false; }
    tgt.n_vocab = (int32_t)(tgt.tok_embd_data.size() / tgt.n_embd);
    tgt.has_output = load_f32("output.weight", tgt.output_data);
    if (!tgt.has_output) { tgt.output_data = tgt.tok_embd_data; tgt.has_output = true; }
    tgt.has_output_norm = load_f32("output_norm.weight", tgt.output_norm_data);

    fprintf(stderr, "Target: n_embd=%d n_vocab=%d n_head=%d n_head_kv=%d n_ff=%d\n",
            tgt.n_embd, tgt.n_vocab, tgt.n_head, tgt.n_head_kv, tgt.n_ff);
    gguf_free(guf); ggml_free(ctx);
    return true;
}

// ---------------------------------------------------------------------------
// Weight initialization
// ---------------------------------------------------------------------------

static void init_xavier(ggml_tensor * t, std::mt19937 & rng) {
    int64_t n = ggml_nelements(t);
    std::vector<float> d(n);
    int64_t fi = t->ne[0], fo = (ggml_n_dims(t) >= 2) ? t->ne[1] : t->ne[0];
    float lim = sqrtf(6.0f / (float)(fi + fo));
    std::uniform_real_distribution<float> dist(-lim, lim);
    for (int64_t i = 0; i < n; i++) d[i] = dist(rng);
    ggml_backend_tensor_set(t, d.data(), 0, n * sizeof(float));
}

static void init_ones(ggml_tensor * t) {
    int64_t n = ggml_nelements(t);
    std::vector<float> d(n, 1.0f);
    ggml_backend_tensor_set(t, d.data(), 0, n * sizeof(float));
}

// Init feat_fuse to an "identity on layer k" matrix: the selected layer slice
// passes through untouched; other layers start at zero.  Matches the single-
// layer baseline activation statistics at step 0, then feat_fuse can learn to
// blend in the other layers.
// feat_fuse shape (ggml convention): [in_dim, out_dim] = [n_layers*n_embd, n_embd]
// Column j of the effective matrix corresponds to output dim j.  For identity
// on layer k, the (k*n_embd + j, j) entries are 1 and the rest are 0.
static void init_feat_fuse_identity(ggml_tensor * t, int32_t n_embd, int32_t n_layers, int32_t identity_layer) {
    int64_t n = ggml_nelements(t);
    std::vector<float> d(n, 0.0f);
    const int64_t in_dim = t->ne[0];
    GGML_ASSERT(in_dim == (int64_t)n_layers * n_embd);
    GGML_ASSERT(t->ne[1] == n_embd);
    GGML_ASSERT(identity_layer >= 0 && identity_layer < n_layers);
    // Element (i, j) where i in [0, in_dim), j in [0, n_embd). Flat offset = i + j*in_dim.
    for (int32_t j = 0; j < n_embd; j++) {
        const int64_t i = (int64_t)identity_layer * n_embd + j;
        d[i + (int64_t)j * in_dim] = 1.0f;
    }
    ggml_backend_tensor_set(t, d.data(), 0, n * sizeof(float));
}

// ---------------------------------------------------------------------------
// GGUF export
// ---------------------------------------------------------------------------

static bool save_medusa_gguf(
        const char * path, medusa_mode mode, int n_heads,
        int n_embd, int n_head, int n_head_kv, int n_ff, float norm_eps,
        ggml_tensor ** head_up, ggml_tensor ** head_down,
        ggml_tensor * attn_norm_w, ggml_tensor * attn_q, ggml_tensor * attn_k,
        ggml_tensor * attn_v, ggml_tensor * attn_out,
        ggml_tensor * ffn_norm_w, ggml_tensor * ffn_gate, ggml_tensor * ffn_up, ggml_tensor * ffn_down,
        ggml_tensor * feat_fuse,
        const int32_t * layer_indices, int n_layer_indices) {

    struct gguf_context * guf = gguf_init_empty();
    if (!guf) return false;

    const char * mode_str = (mode == MODE_CLASSIC)    ? "classic"
                          : (mode == MODE_HYDRA)      ? "hydra"
                          : (mode == MODE_SHORTCUT)   ? "shortcut"
                          : (mode == MODE_MULTISKIP)  ? "multiskip"
                          : (mode == MODE_HYDRA_ATTN) ? "hydra_attn"
                          :                             "eagle_lite";
    gguf_set_val_str(guf, "medusa.mode", mode_str);
    gguf_set_val_u32(guf, "medusa.n_heads", (uint32_t)n_heads);
    gguf_set_val_u32(guf, "medusa.hidden_size", (uint32_t)n_embd);
    gguf_set_val_f32(guf, "medusa.norm_eps", norm_eps);

    if (mode == MODE_EAGLE_LITE || mode == MODE_HYDRA_ATTN) {
        gguf_set_val_u32(guf, "medusa.n_head", (uint32_t)n_head);
        gguf_set_val_u32(guf, "medusa.n_head_kv", (uint32_t)n_head_kv);
        gguf_set_val_u32(guf, "medusa.n_ff", (uint32_t)n_ff);
    }

    // Record per-head feature-layer indices. Inference uses these to know
    // where in the target's forward pass to tap off the hidden state(s) for
    // each head (e.g. layer 15 → head 0 checkpoint). Needed by MULTISKIP,
    // HYDRA, SHORTCUT, HYDRA_ATTN — all of which read layer-specific features.
    if ((mode == MODE_MULTISKIP || mode == MODE_HYDRA || mode == MODE_SHORTCUT || mode == MODE_HYDRA_ATTN) && layer_indices && n_layer_indices > 0) {
        gguf_set_arr_data(guf, "medusa.layer_indices",
                          GGUF_TYPE_INT32, layer_indices, (size_t) n_layer_indices);
    }

    std::vector<ggml_context *> tmp_ctxs;

    auto add = [&](const char * name, ggml_tensor * t) {
        size_t nb = ggml_nbytes(t);
        std::vector<uint8_t> buf(nb);
        ggml_backend_tensor_get(t, buf.data(), 0, nb);
        ggml_init_params p = { ggml_tensor_overhead() + nb, nullptr, false };
        ggml_context * c = ggml_init(p);
        tmp_ctxs.push_back(c);
        ggml_tensor * tmp = (ggml_n_dims(t) == 1)
            ? ggml_new_tensor_1d(c, GGML_TYPE_F32, t->ne[0])
            : ggml_new_tensor_2d(c, GGML_TYPE_F32, t->ne[0], t->ne[1]);
        ggml_set_name(tmp, name);
        memcpy(tmp->data, buf.data(), nb);
        gguf_add_tensor(guf, tmp);
    };

    if (mode == MODE_CLASSIC || mode == MODE_HYDRA || mode == MODE_SHORTCUT ||
        mode == MODE_MULTISKIP) {
        for (int k = 0; k < n_heads; k++) {
            char name[64];
            snprintf(name, sizeof(name), "medusa.head.%d.up.weight", k);
            add(name, head_up[k]);
            snprintf(name, sizeof(name), "medusa.head.%d.down.weight", k);
            add(name, head_down[k]);
        }
    } else {
        add("medusa.decoder.blk.0.attn_norm.weight",   attn_norm_w);
        add("medusa.decoder.blk.0.attn_q.weight",      attn_q);
        add("medusa.decoder.blk.0.attn_k.weight",      attn_k);
        add("medusa.decoder.blk.0.attn_v.weight",       attn_v);
        add("medusa.decoder.blk.0.attn_output.weight",  attn_out);
        add("medusa.decoder.blk.0.ffn_norm.weight",     ffn_norm_w);
        add("medusa.decoder.blk.0.ffn_gate.weight",     ffn_gate);
        add("medusa.decoder.blk.0.ffn_up.weight",       ffn_up);
        add("medusa.decoder.blk.0.ffn_down.weight",     ffn_down);
        if (feat_fuse) {
            gguf_set_val_u32(guf, "medusa.n_layers_in", (uint32_t)(feat_fuse->ne[0] / n_embd));
            add("medusa.feat_fuse.weight", feat_fuse);
        }
    }

    gguf_write_to_file(guf, path, false);
    gguf_free(guf);
    for (auto * c : tmp_ctxs) ggml_free(c);
    fprintf(stderr, "Saved Medusa (%s, %d heads) to '%s'\n", mode_str, n_heads, path);
    return true;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    train_params params;
    if (!parse_args(argc, argv, params)) return 1;

    if (params.n_threads <= 0) {
        params.n_threads = std::max(1, (int)std::thread::hardware_concurrency() / 2);
    }

    // For classic mode, seq_len = n_heads (each head predicts one position)
    // For hydra/eagle_lite, seq_len controls autoregressive depth
    const int32_t seq_len = params.seq_len;
    int32_t       n_heads = params.n_heads;  // may be capped after data load

    // -----------------------------------------------------------------------
    // 1. Load data
    // -----------------------------------------------------------------------
    training_data data;
    if (!load_training_data(params.features_path, params.tokens_path, data)) return 1;

    if (data.n_tokens < (uint64_t)(seq_len + 1)) {
        fprintf(stderr, "error: too few tokens for seq_len=%d\n", seq_len);
        return 1;
    }

    // We only use the first n_embd floats from each feature vector (final hidden state)
    const int32_t n_embd_feat = (int32_t)data.header.n_embd;
    // feat_dim in file may be 3*n_embd (eagle3 format) — we just take first n_embd
    const int32_t file_feat_dim = data.feat_dim;

    // For MODE_MULTISKIP we cap n_heads to the number of captured layers in
    // the feature file — one shortcut head per checkpoint layer.  Each head
    // reads `n_embd` floats starting at `k * n_embd` within the per-token
    // feature vector.
    if (params.mode == MODE_MULTISKIP) {
        const int32_t n_file_layers = (int32_t) data.header.n_layers;
        if (n_file_layers < 1) {
            fprintf(stderr, "error: multiskip requires >=1 feature layer, file has %d\n", n_file_layers);
            return 1;
        }
        if (n_heads > n_file_layers) {
            fprintf(stderr, "note: capping n_heads from %d to %d (feature-file layer count)\n",
                    n_heads, n_file_layers);
            n_heads = n_file_layers;
        }
    }

    const int64_t n_examples = (int64_t)(data.n_tokens - seq_len - 1);

    // -----------------------------------------------------------------------
    // 2. Load target model
    // -----------------------------------------------------------------------
    target_model tgt;
    if (!load_target_model(params.model_path, tgt)) return 1;

    const int32_t n_embd    = tgt.n_embd;
    const int32_t n_head    = tgt.n_head;
    const int32_t n_head_kv = tgt.n_head_kv;
    const int32_t n_ff      = tgt.n_ff;
    const int32_t n_vocab   = tgt.n_vocab;
    const int32_t head_dim  = tgt.head_dim;
    const float   norm_eps  = tgt.norm_eps;

    if (n_embd != n_embd_feat) {
        fprintf(stderr, "error: n_embd mismatch: model=%d features=%d\n", n_embd, n_embd_feat);
        return 1;
    }

    // -----------------------------------------------------------------------
    // 3. Create backend + allocate tensors
    // -----------------------------------------------------------------------
    const int32_t batch_size = params.batch_size;
    int64_t n_train = (n_examples / batch_size) * batch_size;
    if (n_train == 0) { fprintf(stderr, "error: not enough examples\n"); return 1; }

    ggml_backend_t backend_gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    ggml_backend_t backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend_cpu) { fprintf(stderr, "error: no CPU backend\n"); return 1; }

    {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto fn = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (fn) fn(backend_cpu, params.n_threads);
    }

    std::vector<ggml_backend_t> backends;
    if (backend_gpu) { backends.push_back(backend_gpu); fprintf(stderr, "GPU: %s\n", ggml_backend_name(backend_gpu)); }
    backends.push_back(backend_cpu);
    ggml_backend_t backend = backends[0];

    // Count static tensors based on mode
    int n_static = 4; // tok_embd, output, output_norm, inputs
    if (params.mode == MODE_CLASSIC  || params.mode == MODE_HYDRA    ||
        params.mode == MODE_SHORTCUT || params.mode == MODE_MULTISKIP) {
        n_static += 2 * n_heads; // up + down per head
    } else {
        n_static += 10; // attn_norm, q, k, v, out, ffn_norm, gate, up, down
        if (params.mode == MODE_HYDRA_ATTN && (int32_t)data.header.n_layers > 1) {
            n_static += 1; // feat_fuse
        }
    }

    ggml_init_params ctx_sp = { (size_t)(n_static + 4) * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_static = ggml_init(ctx_sp);

    // Frozen target weights
    ggml_tensor * t_tok_embd = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(t_tok_embd, "tok_embd");
    ggml_tensor * t_output = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(t_output, "output");
    ggml_tensor * t_output_norm = nullptr;
    if (tgt.has_output_norm) {
        t_output_norm = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, n_embd);
        ggml_set_name(t_output_norm, "output_norm");
    }

    // Trainable weights
    ggml_tensor * head_up_t[MAX_MEDUSA_HEADS] = {};
    ggml_tensor * head_down_t[MAX_MEDUSA_HEADS] = {};
    ggml_tensor * attn_norm_w = nullptr, * attn_q = nullptr, * attn_k = nullptr;
    ggml_tensor * attn_v = nullptr, * attn_out = nullptr;
    ggml_tensor * ffn_norm_w = nullptr, * ffn_gate = nullptr, * ffn_up_t = nullptr, * ffn_down_t = nullptr;
    // Multi-layer fusion projection for hydra_attn when features include >1 layer.
    ggml_tensor * feat_fuse = nullptr;

    if (params.mode == MODE_CLASSIC  || params.mode == MODE_HYDRA    ||
        params.mode == MODE_SHORTCUT || params.mode == MODE_MULTISKIP) {
        for (int k = 0; k < n_heads; k++) {
            char name[32];
            snprintf(name, sizeof(name), "head%d_up", k);
            head_up_t[k] = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_embd);
            ggml_set_name(head_up_t[k], name);
            ggml_set_param(head_up_t[k]);

            snprintf(name, sizeof(name), "head%d_down", k);
            head_down_t[k] = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_embd);
            ggml_set_name(head_down_t[k], name);
            ggml_set_param(head_down_t[k]);
        }
    } else {
        attn_norm_w = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, n_embd);
        ggml_set_name(attn_norm_w, "attn_norm"); ggml_set_param(attn_norm_w);
        attn_q = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_embd);
        ggml_set_name(attn_q, "attn_q"); ggml_set_param(attn_q);
        attn_k = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, head_dim * n_head_kv);
        ggml_set_name(attn_k, "attn_k"); ggml_set_param(attn_k);
        attn_v = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, head_dim * n_head_kv);
        ggml_set_name(attn_v, "attn_v"); ggml_set_param(attn_v);
        attn_out = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_embd);
        ggml_set_name(attn_out, "attn_out"); ggml_set_param(attn_out);
        ffn_norm_w = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, n_embd);
        ggml_set_name(ffn_norm_w, "ffn_norm"); ggml_set_param(ffn_norm_w);
        ffn_gate = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_ff);
        ggml_set_name(ffn_gate, "ffn_gate"); ggml_set_param(ffn_gate);
        ffn_up_t = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_ff);
        ggml_set_name(ffn_up_t, "ffn_up"); ggml_set_param(ffn_up_t);
        ffn_down_t = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_ff, n_embd);
        ggml_set_name(ffn_down_t, "ffn_down"); ggml_set_param(ffn_down_t);
        // Multi-layer fusion: for hydra_attn with n_layers > 1 captured features,
        // learn a projection from [n_layers*n_embd] -> [n_embd] (EAGLE3 FC style).
        // LLAMA_FEAT_FUSE_FROZEN=1 keeps the fusion matrix frozen at the
        // identity-init (useful for debugging; seq_len>2 training still crashes
        // when feat_fuse is trainable, investigation pending).
        if (params.mode == MODE_HYDRA_ATTN && (int32_t)data.header.n_layers > 1) {
            feat_fuse = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32,
                (int32_t)data.header.n_layers * n_embd, n_embd);
            ggml_set_name(feat_fuse, "feat_fuse");
            if (!getenv("LLAMA_FEAT_FUSE_FROZEN")) {
                ggml_set_param(feat_fuse);
            }
        }
    }

    // Input: [feat_dim_in + seq_len, batch_size] — hidden state(s) + token IDs.
    //   single-layer modes (classic/hydra/eagle_lite/shortcut): feat_dim_in = n_embd
    //   multiskip:  feat_dim_in = n_heads * n_embd       (one layer per head)
    //   hydra_attn: feat_dim_in = file_n_layers * n_embd (concat of captured layers;
    //               projected to n_embd by a learned feat_fuse matrix if n_layers > 1)
    const int32_t file_n_layers = (int32_t)data.header.n_layers;
    const int32_t feat_dim_in =
        (params.mode == MODE_MULTISKIP)  ? n_heads * n_embd :
        (params.mode == MODE_HYDRA_ATTN) ? file_n_layers * n_embd :
                                           n_embd;
    const int32_t input_dim   = feat_dim_in + seq_len;
    ggml_tensor * inputs = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, input_dim, batch_size);
    ggml_set_name(inputs, "inputs");

    // Allocate
    ggml_backend_buffer_t buf_static = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    if (!buf_static) { fprintf(stderr, "error: alloc failed\n"); return 1; }

    // Init frozen weights
    ggml_backend_tensor_set(t_tok_embd, tgt.tok_embd_data.data(), 0, tgt.tok_embd_data.size() * sizeof(float));
    ggml_backend_tensor_set(t_output, tgt.output_data.data(), 0, tgt.output_data.size() * sizeof(float));
    if (t_output_norm) ggml_backend_tensor_set(t_output_norm, tgt.output_norm_data.data(), 0, tgt.output_norm_data.size() * sizeof(float));
    tgt.tok_embd_data.clear(); tgt.tok_embd_data.shrink_to_fit();
    tgt.output_data.clear(); tgt.output_data.shrink_to_fit();
    tgt.output_norm_data.clear(); tgt.output_norm_data.shrink_to_fit();

    // Init trainable weights
    std::mt19937 rng(params.seed);
    if (params.mode == MODE_CLASSIC  || params.mode == MODE_HYDRA    ||
        params.mode == MODE_SHORTCUT || params.mode == MODE_MULTISKIP) {
        for (int k = 0; k < n_heads; k++) {
            init_xavier(head_up_t[k], rng);
            init_xavier(head_down_t[k], rng);
        }
    } else {
        init_ones(attn_norm_w);
        init_xavier(attn_q, rng);
        init_xavier(attn_k, rng);
        init_xavier(attn_v, rng);
        init_xavier(attn_out, rng);
        init_ones(ffn_norm_w);
        init_xavier(ffn_gate, rng);
        init_xavier(ffn_up_t, rng);
        init_xavier(ffn_down_t, rng);
        if (feat_fuse) {
            // Init as identity on the last captured layer (typically L45 / 3n/4).
            // This matches the single-layer baseline behavior at init so loss
            // starts in a reasonable range (~12) instead of exploding (~400).
            const int32_t identity_layer = (int32_t)data.header.n_layers - 1;
            init_feat_fuse_identity(feat_fuse, n_embd, (int32_t)data.header.n_layers, identity_layer);
        }
    }

    // -----------------------------------------------------------------------
    // 4. Build forward graph
    // -----------------------------------------------------------------------
    const size_t graph_size = (params.mode == MODE_HYDRA_ATTN ? 32768 : 16384) * seq_len;
    ggml_init_params ctx_cp = { graph_size * ggml_tensor_overhead() + 6 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_compute = ggml_init(ctx_cp);

    // Extract hidden state from packed input: first n_embd floats
    ggml_tensor * h_input = ggml_view_2d(ctx_compute, inputs, n_embd, batch_size,
                                          input_dim * sizeof(float), 0);
    ggml_set_name(h_input, "h_input");

    std::vector<ggml_tensor *> step_logits;

    if (params.mode == MODE_CLASSIC || params.mode == MODE_SHORTCUT) {
        // Classic:  each head predicts token[idx + k + 2] given hidden[idx]
        // Shortcut: head  k  predicts token[idx + k + 1] given hidden[idx]
        // The graph is identical — only the label offset in the training
        // loop changes (s+2 for classic, s+1 for shortcut).
        for (int k = 0; k < n_heads && k < seq_len; k++) {
            // MLP: h → up → SiLU → down → +residual
            ggml_tensor * up = ggml_mul_mat(ctx_compute, head_up_t[k], h_input);
            up = ggml_silu(ctx_compute, up);
            ggml_tensor * down = ggml_mul_mat(ctx_compute, head_down_t[k], up);
            ggml_tensor * h_out = ggml_add(ctx_compute, down, h_input);

            // norm → lm_head
            ggml_tensor * logits;
            if (t_output_norm) {
                ggml_tensor * normed = ggml_rms_norm(ctx_compute, h_out, norm_eps);
                normed = ggml_mul(ctx_compute, normed, t_output_norm);
                logits = ggml_mul_mat(ctx_compute, t_output, normed);
            } else {
                logits = ggml_mul_mat(ctx_compute, t_output, h_out);
            }
            step_logits.push_back(logits);
        }
    } else if (params.mode == MODE_MULTISKIP) {
        // Multi-checkpoint early-exit: one independent shortcut head per
        // captured feature layer.  Head k reads n_embd floats at offset
        // k * n_embd within the packed input tensor and predicts
        // token[idx + 1] via its own MLP + tied lm_head.
        for (int k = 0; k < n_heads; k++) {
            ggml_tensor * h_k = ggml_view_2d(ctx_compute, inputs,
                n_embd, batch_size,
                input_dim * sizeof(float),
                (size_t) k * n_embd * sizeof(float));

            ggml_tensor * up = ggml_mul_mat(ctx_compute, head_up_t[k], h_k);
            up = ggml_silu(ctx_compute, up);
            ggml_tensor * down = ggml_mul_mat(ctx_compute, head_down_t[k], up);
            ggml_tensor * h_out = ggml_add(ctx_compute, down, h_k);

            ggml_tensor * logits;
            if (t_output_norm) {
                ggml_tensor * normed = ggml_rms_norm(ctx_compute, h_out, norm_eps);
                normed = ggml_mul(ctx_compute, normed, t_output_norm);
                logits = ggml_mul_mat(ctx_compute, t_output, normed);
            } else {
                logits = ggml_mul_mat(ctx_compute, t_output, h_out);
            }
            step_logits.push_back(logits);
        }
    } else if (params.mode == MODE_HYDRA) {
        // Hydra: chained MLP heads with token embedding
        ggml_tensor * h_prev = h_input;

        for (int s = 0; s < seq_len && s < n_heads; s++) {
            // Extract token ID for step s
            ggml_tensor * tok_f = ggml_view_2d(ctx_compute, inputs, 1, batch_size,
                input_dim * sizeof(float), (feat_dim_in + s) * sizeof(float));
            ggml_tensor * tok_ids_f = ggml_cont_1d(ctx_compute, tok_f, batch_size);
            ggml_tensor * tok_ids = ggml_cast(ctx_compute, tok_ids_f, GGML_TYPE_I32);
            ggml_tensor * emb = ggml_get_rows(ctx_compute, t_tok_embd, tok_ids);

            // x = h_prev + emb
            ggml_tensor * x = ggml_add(ctx_compute, h_prev, emb);

            // MLP: x → up → SiLU → down → +residual
            ggml_tensor * up = ggml_mul_mat(ctx_compute, head_up_t[s], x);
            up = ggml_silu(ctx_compute, up);
            ggml_tensor * down = ggml_mul_mat(ctx_compute, head_down_t[s], up);
            ggml_tensor * h_out = ggml_add(ctx_compute, down, x);

            // norm → lm_head
            ggml_tensor * logits;
            if (t_output_norm) {
                ggml_tensor * normed = ggml_rms_norm(ctx_compute, h_out, norm_eps);
                normed = ggml_mul(ctx_compute, normed, t_output_norm);
                logits = ggml_mul_mat(ctx_compute, t_output, normed);
            } else {
                logits = ggml_mul_mat(ctx_compute, t_output, h_out);
            }
            step_logits.push_back(logits);
            h_prev = h_out;
        }
    } else {
        // EAGLE-lite: transformer decoder (same as eagle3 but no FC fusion)
        ggml_tensor * h_prev = h_input;

        for (int s = 0; s < seq_len; s++) {
            ggml_tensor * tok_f = ggml_view_2d(ctx_compute, inputs, 1, batch_size,
                input_dim * sizeof(float), (feat_dim_in + s) * sizeof(float));
            ggml_tensor * tok_ids_f = ggml_cont_1d(ctx_compute, tok_f, batch_size);
            ggml_tensor * tok_ids = ggml_cast(ctx_compute, tok_ids_f, GGML_TYPE_I32);
            ggml_tensor * emb = ggml_get_rows(ctx_compute, t_tok_embd, tok_ids);

            ggml_tensor * x = ggml_add(ctx_compute, emb, h_prev);

            // Self-attention
            ggml_tensor * x_norm = ggml_rms_norm(ctx_compute, x, norm_eps);
            x_norm = ggml_mul(ctx_compute, x_norm, attn_norm_w);

            ggml_tensor * q = ggml_mul_mat(ctx_compute, attn_q, x_norm);
            ggml_tensor * k = ggml_mul_mat(ctx_compute, attn_k, x_norm);
            ggml_tensor * v = ggml_mul_mat(ctx_compute, attn_v, x_norm);

            // Single-token attn: output = V (with GQA repeat)
            ggml_tensor * attn_result;
            if (n_head_kv < n_head) {
                int rep = n_head / n_head_kv;
                ggml_tensor * v3 = ggml_reshape_3d(ctx_compute, v, head_dim, n_head_kv, batch_size);
                ggml_tensor * vrep = ggml_repeat(ctx_compute, v3,
                    ggml_new_tensor_3d(ctx_compute, GGML_TYPE_F32, head_dim, n_head_kv * rep, batch_size));
                attn_result = ggml_reshape_2d(ctx_compute, vrep, head_dim * n_head, batch_size);
            } else {
                attn_result = v;
            }
            attn_result = ggml_mul_mat(ctx_compute, attn_out, attn_result);
            x = ggml_add(ctx_compute, x, attn_result);

            // FFN
            ggml_tensor * xf = ggml_rms_norm(ctx_compute, x, norm_eps);
            xf = ggml_mul(ctx_compute, xf, ffn_norm_w);
            ggml_tensor * g = ggml_silu(ctx_compute, ggml_mul_mat(ctx_compute, ffn_gate, xf));
            ggml_tensor * u = ggml_mul_mat(ctx_compute, ffn_up_t, xf);
            g = ggml_mul(ctx_compute, g, u);
            ggml_tensor * ffn_out = ggml_mul_mat(ctx_compute, ffn_down_t, g);
            x = ggml_add(ctx_compute, x, ffn_out);

            h_prev = x;

            // LM head
            ggml_tensor * logits;
            if (t_output_norm) {
                ggml_tensor * normed = ggml_rms_norm(ctx_compute, x, norm_eps);
                normed = ggml_mul(ctx_compute, normed, t_output_norm);
                logits = ggml_mul_mat(ctx_compute, t_output, normed);
            } else {
                logits = ggml_mul_mat(ctx_compute, t_output, x);
            }
            step_logits.push_back(logits);

            (void)q; (void)k;
        }
    }

    if (params.mode == MODE_HYDRA_ATTN) {
        // Hydra with causal attention across the rollout sequence, using
        // ggml_flash_attn_ext. Each step s computes Q from the current
        // position and attends over accumulated K/V from positions 0..s.
        // With n_q=1 per step, no explicit mask is needed — the accumulation
        // bound provides the causal structure.
        step_logits.clear();
        ggml_tensor * h_prev;
        if (feat_fuse) {
            // Multi-layer input: view full feat_dim_in = n_layers*n_embd floats,
            // project through feat_fuse to n_embd.  feat_fuse shape is
            // [n_layers*n_embd, n_embd] (ggml convention: in_dim, out_dim), so
            // mul_mat with feat_view yields [n_embd, batch_size].
            ggml_tensor * feat_view = ggml_view_2d(ctx_compute, inputs,
                feat_dim_in, batch_size,
                input_dim * sizeof(float), 0);
            ggml_tensor * feat_contig = ggml_cont(ctx_compute, feat_view);
            h_prev = ggml_mul_mat(ctx_compute, feat_fuse, feat_contig);
        } else {
            h_prev = h_input;
        }
        const float attn_scale = 1.0f / sqrtf((float) head_dim);

        // Accumulated K/V tensors reshaped to 4D for FA: [head_dim, n_head_kv, 1, batch].
        // Concat along dim 2 (seq_len) to grow the KV span per step.
        std::vector<ggml_tensor *> all_k, all_v;

        for (int s = 0; s < seq_len; s++) {
            ggml_tensor * tok_f = ggml_view_2d(ctx_compute, inputs, 1, batch_size,
                input_dim * sizeof(float), (feat_dim_in + s) * sizeof(float));
            ggml_tensor * tok_ids_f = ggml_cont_1d(ctx_compute, tok_f, batch_size);
            ggml_tensor * tok_ids = ggml_cast(ctx_compute, tok_ids_f, GGML_TYPE_I32);
            ggml_tensor * emb = ggml_get_rows(ctx_compute, t_tok_embd, tok_ids);

            ggml_tensor * x = ggml_add(ctx_compute, emb, h_prev);

            // Self-attention with causal history
            ggml_tensor * x_norm = ggml_rms_norm(ctx_compute, x, norm_eps);
            x_norm = ggml_mul(ctx_compute, x_norm, attn_norm_w);

            ggml_tensor * q_cur = ggml_mul_mat(ctx_compute, attn_q, x_norm);  // [n_embd, batch]
            ggml_tensor * k_cur = ggml_mul_mat(ctx_compute, attn_k, x_norm);  // [head_dim*n_head_kv, batch]
            ggml_tensor * v_cur = ggml_mul_mat(ctx_compute, attn_v, x_norm);  // [head_dim*n_head_kv, batch]

            // flash_attn_ext expects shapes:
            //   Q: [head_dim, n_tokens, n_head,    batch]
            //   K: [head_dim, n_kv,    n_head_kv, batch]
            //   V: [head_dim, n_kv,    n_head_kv, batch]
            // Both ggml_can_mul_mat(k, q) and the per-step output layout rely
            // on that ordering. We permute q_cur/k_cur/v_cur from the natural
            // matmul layout [head_dim, n_head(_kv), 1, batch] accordingly.
            ggml_tensor * Q   = ggml_reshape_4d(ctx_compute, q_cur, head_dim, n_head,    1, batch_size);
            ggml_tensor * K_s = ggml_reshape_4d(ctx_compute, k_cur, head_dim, n_head_kv, 1, batch_size);
            ggml_tensor * V_s = ggml_reshape_4d(ctx_compute, v_cur, head_dim, n_head_kv, 1, batch_size);
            // Permute axes 1 and 2 → [head_dim, 1, n_head(_kv), batch]
            Q   = ggml_cont(ctx_compute, ggml_permute(ctx_compute, Q,   0, 2, 1, 3));
            K_s = ggml_cont(ctx_compute, ggml_permute(ctx_compute, K_s, 0, 2, 1, 3));
            V_s = ggml_cont(ctx_compute, ggml_permute(ctx_compute, V_s, 0, 2, 1, 3));

            all_k.push_back(K_s);
            all_v.push_back(V_s);

            // Accumulate K/V along sequence dim (ne[1] after permute)
            ggml_tensor * K_accum = all_k[0];
            ggml_tensor * V_accum = all_v[0];
            for (int p = 1; p <= s; p++) {
                K_accum = ggml_concat(ctx_compute, K_accum, all_k[p], 1);
                V_accum = ggml_concat(ctx_compute, V_accum, all_v[p], 1);
            }
            // K_accum, V_accum: [head_dim, s+1, n_head_kv, batch]

            // No mask: Q has n_tokens=1 attending to all s+1 keys; the
            // per-step accumulation provides causal structure. Keep F32
            // so backward falls through to the scalar f32 kernel (only
            // use_opt head dims get the MMA backward; 168 goes to fallback).
            ggml_tensor * attn_fa = ggml_flash_attn_ext(ctx_compute, Q, K_accum, V_accum,
                                                         nullptr, attn_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(attn_fa, GGML_PREC_F32);
            // attn_fa: [head_dim, n_head, n_tokens=1, batch]. n_tokens=1 means
            // memory is already packed (d, h, b) so reshape_2d is safe.
            ggml_tensor * attn_result = ggml_reshape_2d(ctx_compute, attn_fa,
                                                         head_dim * n_head, batch_size);

            attn_result = ggml_mul_mat(ctx_compute, attn_out, attn_result);
            x = ggml_add(ctx_compute, x, attn_result);

            // FFN
            ggml_tensor * xf = ggml_rms_norm(ctx_compute, x, norm_eps);
            xf = ggml_mul(ctx_compute, xf, ffn_norm_w);
            ggml_tensor * g = ggml_silu(ctx_compute, ggml_mul_mat(ctx_compute, ffn_gate, xf));
            ggml_tensor * u = ggml_mul_mat(ctx_compute, ffn_up_t, xf);
            g = ggml_mul(ctx_compute, g, u);
            ggml_tensor * ffn_out = ggml_mul_mat(ctx_compute, ffn_down_t, g);
            x = ggml_add(ctx_compute, x, ffn_out);

            h_prev = x;

            // LM head
            ggml_tensor * logits;
            if (t_output_norm) {
                ggml_tensor * normed = ggml_rms_norm(ctx_compute, x, norm_eps);
                normed = ggml_mul(ctx_compute, normed, t_output_norm);
                logits = ggml_mul_mat(ctx_compute, t_output, normed);
            } else {
                logits = ggml_mul_mat(ctx_compute, t_output, x);
            }
            step_logits.push_back(logits);
        }
    }

    // Concat logits: [n_vocab, batch_size * n_steps]
    const int n_steps = (int)step_logits.size();
    ggml_tensor * outputs = step_logits[0];
    for (int s = 1; s < n_steps; s++) {
        outputs = ggml_concat(ctx_compute, outputs, step_logits[s], 1);
    }
    ggml_set_name(outputs, "outputs");

    // -----------------------------------------------------------------------
    // 5. Train
    // -----------------------------------------------------------------------
    ggml_backend_sched_t sched = ggml_backend_sched_new(
        backends.data(), nullptr, (int)backends.size(), graph_size, false, true);

    lr_opt lr_schedule;

    ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute, graph_size, true);
    ggml_build_forward_expand(gf, outputs);

    ggml_opt_params opt_params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period           = 1;
    opt_params.get_opt_pars         = common_opt_lr_pars;
    opt_params.get_opt_pars_ud      = &lr_schedule;
    opt_params.optimizer            = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    opt_params.max_grad_norm        = params.grad_clip;
    // force_non_chunked_ce makes CE a single launch on the full [n_vocab, batch*n_steps]
    // logits tensor — fine for small n_steps, but for hydra_attn with seq_len=4 and
    // large vocab (262k) the kernel seems to hit memory issues during replay.  Let
    // ggml_opt chunk the CE loss by default unless we have evidence it's needed.
    opt_params.force_non_chunked_ce = (params.mode != MODE_HYDRA_ATTN) || (seq_len <= 2);

    ggml_opt_context_t opt = ggml_opt_init(opt_params);
    if (!opt) { fprintf(stderr, "error: optimizer init failed\n"); return 1; }
    ggml_opt_set_reuse_graphs(opt, true);

    const int64_t n_labels = (int64_t)n_vocab * batch_size * n_steps;
    std::vector<float> batch_labels(n_labels, 0.0f);
    std::vector<float> batch_inputs((int64_t)input_dim * batch_size);
    std::vector<int64_t> indices(n_train);
    for (int64_t i = 0; i < n_train; i++) indices[i] = i;

    int64_t n_val = (int64_t)(n_train * params.val_split);
    n_val = (n_val / batch_size) * batch_size;
    int64_t n_train_actual = ((n_train - n_val) / batch_size) * batch_size;
    if (n_train_actual <= 0) { fprintf(stderr, "error: no training data\n"); return 1; }

    fprintf(stderr, "Train: %" PRId64 " Val: %" PRId64 " (batch=%d, n_steps=%d)\n",
            n_train_actual, n_val, batch_size, n_steps);

    {
        int64_t bpe = n_train_actual / batch_size;
        int64_t total = bpe * params.n_epochs;
        lr_schedule.lr0 = params.lr;
        lr_schedule.lr_min = params.lr * params.lr_min_ratio;
        lr_schedule.wd = params.weight_decay;
        lr_schedule.epochs = (unsigned)params.n_epochs;
        lr_schedule.warmup_steps = (int)(total * params.warmup_ratio);
        lr_schedule.total_steps = (int)total;
        lr_schedule.use_cosine = true;
        lr_schedule.step = 0;
        lr_schedule.epoch = 0;
        lr_schedule.init();
    }

    float best_val_loss = FLT_MAX;
    int patience_counter = 0;
    std::string best_path = params.output_path;
    { auto dot = best_path.rfind('.'); if (dot != std::string::npos) best_path.insert(dot, ".best"); else best_path += ".best"; }

    ggml_opt_result_t res_train = ggml_opt_result_init();
    ggml_opt_result_t res_val   = ggml_opt_result_init();

    const char * mode_names[] = { "classic", "hydra", "eagle_lite", "shortcut", "multiskip", "hydra_attn" };
    fprintf(stderr, "\nTraining Medusa (%s, %d heads, seq_len=%d)...\n",
            mode_names[params.mode], n_heads, seq_len);
    fprintf(stderr, "  lr=%.2e→%.2e, warmup=%d, total=%d steps\n",
            lr_schedule.lr0, lr_schedule.lr_min, lr_schedule.warmup_steps, lr_schedule.total_steps);

    int64_t t_start = ggml_time_us();

    for (int epoch = 0; epoch < params.n_epochs; epoch++) {
        int64_t t_ep = ggml_time_us();
        lr_schedule.epoch = (unsigned)epoch;
        std::shuffle(indices.begin(), indices.begin() + n_train_actual, rng);

        ggml_opt_result_reset(res_train);
        ggml_opt_reset(opt, false);

        int64_t n_batches = n_train_actual / batch_size;
        double running_loss = 0.0;
        int64_t loss_count = 0;

        for (int64_t ib = 0; ib < n_batches; ib++) {
            memset(batch_labels.data(), 0, n_labels * sizeof(float));

            for (int32_t b = 0; b < batch_size; b++) {
                int64_t idx = indices[ib * batch_size + b];

                // Copy features from file.
                //   single-layer modes: first n_embd floats (final hidden)
                //   multiskip:          first n_heads*n_embd floats (one layer per head,
                //                       packed contiguously in the feature file)
                memcpy(&batch_inputs[b * input_dim],
                       &data.features[idx * file_feat_dim],
                       feat_dim_in * sizeof(float));

                // Token IDs shifted by 1 (same alignment as EAGLE3).  Offset
                // lives immediately after the feature block, which now
                // depends on feat_dim_in rather than a plain n_embd.
                for (int s = 0; s < seq_len; s++) {
                    batch_inputs[b * input_dim + feat_dim_in + s] = (float)data.tokens[idx + s + 1];
                }

                // Targets: classic/hydra/eagle_lite chain forward one position
                // per head (head k predicts token[idx + k + 2]).  Shortcut /
                // multiskip are early-exit: every head predicts the SAME
                // token[idx + 1] (the token the full model would emit at this
                // position), just from a different mid-layer hidden.
                const bool same_target_all_heads =
                    (params.mode == MODE_SHORTCUT || params.mode == MODE_MULTISKIP);
                const int base_offset = same_target_all_heads ? 1 : 2;
                for (int s = 0; s < n_steps; s++) {
                    const int target_pos_offset = same_target_all_heads ? base_offset : (base_offset + s);
                    int32_t target = data.tokens[idx + target_pos_offset];
                    if (target >= 0 && target < n_vocab) {
                        batch_labels[(int64_t)(s * batch_size + b) * n_vocab + target] = 1.0f;
                    }
                }
            }

            ggml_backend_tensor_set(inputs, batch_inputs.data(), 0, batch_inputs.size() * sizeof(float));
            ggml_opt_prepare_alloc(opt, ctx_compute, gf, inputs, outputs);
            ggml_opt_alloc(opt, true);

            ggml_tensor * labels = ggml_opt_labels(opt);
            if (labels) ggml_backend_tensor_set(labels, batch_labels.data(), 0, n_labels * sizeof(float));

            ggml_opt_eval(opt, res_train);
            if (ggml_opt_last_compute_status(opt) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "error: optimizer compute failed (%d)\n",
                        (int) ggml_opt_last_compute_status(opt));
                ggml_opt_result_free(res_train);
                ggml_opt_result_free(res_val);
                ggml_opt_free(opt);
                ggml_backend_sched_free(sched);
                ggml_free(ctx_compute);
                ggml_backend_buffer_free(buf_static);
                for (auto * b : backends) ggml_backend_free(b);
                ggml_free(ctx_static);
                return 1;
            }

            float bl = ggml_opt_result_loss_last(res_train);
            running_loss += bl;
            loss_count++;

            if ((ib + 1) % 10 == 0 || ib == n_batches - 1) {
                double avg = running_loss / loss_count;
                float gn = ggml_opt_grad_norm(opt);
                double el = (double)(ggml_time_us() - t_ep) / 1e6;
                fprintf(stderr, "\r  epoch %d/%d  [%" PRId64 "/%" PRId64 "]  loss=%.4f  gn=%.4f  %.0f ex/s",
                        epoch + 1, params.n_epochs, ib + 1, n_batches, avg, gn,
                        (double)((ib + 1) * batch_size) / el);
            }
        }
        fprintf(stderr, "\n");

        // Validation
        if (n_val > 0) {
            ggml_opt_result_reset(res_val);
            int64_t n_vb = n_val / batch_size;
            double vl = 0.0;
            int64_t vc = 0;

            for (int64_t ib = 0; ib < n_vb; ib++) {
                memset(batch_labels.data(), 0, n_labels * sizeof(float));
                for (int32_t b = 0; b < batch_size; b++) {
                    int64_t idx = indices[n_train_actual + ib * batch_size + b];
                    memcpy(&batch_inputs[b * input_dim], &data.features[idx * file_feat_dim], feat_dim_in * sizeof(float));
                    for (int s = 0; s < seq_len; s++)
                        batch_inputs[b * input_dim + feat_dim_in + s] = (float)data.tokens[idx + s + 1];
                    const bool val_same_target =
                        (params.mode == MODE_SHORTCUT || params.mode == MODE_MULTISKIP);
                    const int val_base = val_same_target ? 1 : 2;
                    for (int s = 0; s < n_steps; s++) {
                        const int off = val_same_target ? val_base : (val_base + s);
                        int32_t t = data.tokens[idx + off];
                        if (t >= 0 && t < n_vocab) batch_labels[(int64_t)(s * batch_size + b) * n_vocab + t] = 1.0f;
                    }
                }
                ggml_backend_tensor_set(inputs, batch_inputs.data(), 0, batch_inputs.size() * sizeof(float));
                ggml_opt_prepare_alloc(opt, ctx_compute, gf, inputs, outputs);
                ggml_opt_alloc(opt, false);
                ggml_tensor * labels = ggml_opt_labels(opt);
                if (labels) ggml_backend_tensor_set(labels, batch_labels.data(), 0, n_labels * sizeof(float));
                ggml_opt_eval(opt, res_val);
                if (ggml_opt_last_compute_status(opt) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "error: optimizer compute failed (%d)\n",
                            (int) ggml_opt_last_compute_status(opt));
                    ggml_opt_result_free(res_train);
                    ggml_opt_result_free(res_val);
                    ggml_opt_free(opt);
                    ggml_backend_sched_free(sched);
                    ggml_free(ctx_compute);
                    ggml_backend_buffer_free(buf_static);
                    for (auto * b : backends) ggml_backend_free(b);
                    ggml_free(ctx_static);
                    return 1;
                }
                vl += ggml_opt_result_loss_last(res_val);
                vc++;
            }

            if (vc > 0) {
                double avg_vl = vl / vc;
                fprintf(stderr, "  val_loss=%.4f  lr=%.2e\n", avg_vl, lr_schedule.get_lr());

                if ((float)avg_vl < best_val_loss) {
                    best_val_loss = (float)avg_vl;
                    patience_counter = 0;
                    fprintf(stderr, "  best! saving to %s\n", best_path.c_str());
                    save_medusa_gguf(best_path.c_str(), params.mode, n_heads,
                                     n_embd, n_head, n_head_kv, n_ff, norm_eps,
                                     head_up_t, head_down_t,
                                     attn_norm_w, attn_q, attn_k, attn_v, attn_out,
                                     ffn_norm_w, ffn_gate, ffn_up_t, ffn_down_t,
                                     feat_fuse,
                                     data.header.layer_indices,
                                     (int) data.header.n_layers);
                } else {
                    patience_counter++;
                    fprintf(stderr, "  no improvement (%d/%d)\n", patience_counter, params.patience);
                    if (patience_counter >= params.patience) {
                        fprintf(stderr, "  early stopping\n");
                        break;
                    }
                }
            }
        }

        fprintf(stderr, "  epoch %d in %.1fs\n", epoch + 1, (double)(ggml_time_us() - t_ep) / 1e6);
    }

    fprintf(stderr, "\nDone in %.1fs\n", (double)(ggml_time_us() - t_start) / 1e6);

    // Final save
    {
        save_medusa_gguf(params.output_path.c_str(), params.mode, n_heads,
                         n_embd, n_head, n_head_kv, n_ff, norm_eps,
                         head_up_t, head_down_t,
                         attn_norm_w, attn_q, attn_k, attn_v, attn_out,
                         ffn_norm_w, ffn_gate, ffn_up_t, ffn_down_t,
                         feat_fuse,
                         data.header.layer_indices,
                         (int) data.header.n_layers);
    }

    // Cleanup
    ggml_opt_result_free(res_train);
    ggml_opt_result_free(res_val);
    ggml_opt_free(opt);
    ggml_backend_sched_free(sched);
    ggml_free(ctx_compute);
    ggml_backend_buffer_free(buf_static);
    for (auto * b : backends) ggml_backend_free(b);
    ggml_free(ctx_static);

    return 0;
}
