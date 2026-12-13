// Sketch attention head training tool
//
// Trains lightweight sketch projections (sketch_wq, sketch_wk) that predict
// which key positions will be in the oracle top-K set, without materializing
// the full QK matrix.  The teacher signal comes from SK3F files produced by
// sketch-extract.
//
// Per global layer, per head group:
//   sketch_wq: [n_embd_head_k, d_sketch] — one per query head
//   sketch_wk: [n_embd_head_k, d_sketch] — one per KV head
//
// Forward:  score(t,j) = dot(sketch_wq^T @ q_t, sketch_wk^T @ k_j)
// Loss:     weighted BCE vs oracle top-K mask
//
// Usage:
//   sketch-train --features targets.sk3f --model gemma-4-e4b.gguf
//                --output sketch.gguf --d-sketch 16 --epochs 20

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

static constexpr uint32_t SK3F_MAGIC    = 0x534B3346; // "SK3F"
static constexpr uint32_t SK3F_VERSION_V1 = 1;
static constexpr uint32_t SK3F_VERSION_V2 = 2;

static constexpr int MAX_GLOBAL_LAYERS = 16;

// ---------------------------------------------------------------------------
// CLI parameters
// ---------------------------------------------------------------------------

enum class loss_kind { AUTO, BCE, MSE, KL };

struct train_params {
    std::string features_path;   // .sk3f file
    std::string output_path = "sketch.gguf";
    std::string init_from;       // optional sketch GGUF to warm-start from

    int32_t d_sketch     = 16;
    int32_t n_epochs     = 20;
    int32_t batch_size   = 64;    // number of query positions per batch
    float   lr           = 1e-3f;
    float   grad_clip    = 1.0f;
    float   weight_decay = 0.01f;
    float   val_split    = 0.1f;
    int32_t seed         = 42;
    int32_t n_threads    = 0;
    float   warmup_ratio = 0.05f;
    float   lr_min_ratio = 0.01f;
    int32_t patience     = 5;
    float   pos_weight   = 0.0f;  // 0 = auto (n_ctx/K - 1)
    loss_kind loss       = loss_kind::AUTO; // AUTO: BCE for v1, MSE for v2
    float   kl_temperature = 1.0f; // <1.0 sharpens target distribution
};

static void print_usage(const char * argv0) {
    fprintf(stderr, "Sketch attention head training tool\n\n");
    fprintf(stderr, "Usage: %s [options]\n\n", argv0);
    fprintf(stderr, "Required:\n");
    fprintf(stderr, "  --features PATH      path to .sk3f file from sketch-extract\n");
    fprintf(stderr, "\nOptional:\n");
    fprintf(stderr, "  --output PATH        output GGUF (default: sketch.gguf)\n");
    fprintf(stderr, "  --d-sketch N         sketch projection dimension (default: 16)\n");
    fprintf(stderr, "  --epochs N           training epochs (default: 20)\n");
    fprintf(stderr, "  --batch-size N       query positions per batch (default: 64)\n");
    fprintf(stderr, "  --lr F               learning rate (default: 1e-3)\n");
    fprintf(stderr, "  --grad-clip F        gradient clipping (default: 1.0)\n");
    fprintf(stderr, "  --weight-decay F     AdamW weight decay (default: 0.01)\n");
    fprintf(stderr, "  --val-split F        validation split (default: 0.1)\n");
    fprintf(stderr, "  --seed N             random seed (default: 42)\n");
    fprintf(stderr, "  --threads N          CPU threads (default: auto)\n");
    fprintf(stderr, "  --warmup-ratio F     LR warmup fraction (default: 0.05)\n");
    fprintf(stderr, "  --lr-min-ratio F     min LR fraction (default: 0.01)\n");
    fprintf(stderr, "  --patience N         early stopping patience (default: 5)\n");
    fprintf(stderr, "  --pos-weight F       positive class weight, 0=auto (default: 0)\n");
    fprintf(stderr, "  --loss STR           bce|mse|kl|auto (default: auto = bce for v1, mse for v2)\n");
    fprintf(stderr, "  --init-from PATH     warm-start from existing sketch GGUF (skips Xavier init)\n");
    fprintf(stderr, "  --kl-temperature F   KL target softmax temperature, <1 sharpens (default: 1.0)\n");
    fprintf(stderr, "\n");
}

static bool parse_args(int argc, char ** argv, train_params & params) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") { print_usage(argv[0]); return false; }

        if      (arg == "--features"     && i + 1 < argc) { params.features_path = argv[++i]; }
        else if (arg == "--output"       && i + 1 < argc) { params.output_path = argv[++i]; }
        else if (arg == "--d-sketch"     && i + 1 < argc) { params.d_sketch = std::atoi(argv[++i]); }
        else if (arg == "--epochs"       && i + 1 < argc) { params.n_epochs = std::atoi(argv[++i]); }
        else if (arg == "--batch-size"   && i + 1 < argc) { params.batch_size = std::atoi(argv[++i]); }
        else if (arg == "--lr"          && i + 1 < argc) { params.lr = (float)std::atof(argv[++i]); }
        else if (arg == "--grad-clip"   && i + 1 < argc) { params.grad_clip = (float)std::atof(argv[++i]); }
        else if (arg == "--weight-decay" && i + 1 < argc) { params.weight_decay = (float)std::atof(argv[++i]); }
        else if (arg == "--val-split"   && i + 1 < argc) { params.val_split = (float)std::atof(argv[++i]); }
        else if (arg == "--seed"        && i + 1 < argc) { params.seed = std::atoi(argv[++i]); }
        else if (arg == "--threads"     && i + 1 < argc) { params.n_threads = std::atoi(argv[++i]); }
        else if (arg == "--warmup-ratio" && i + 1 < argc) { params.warmup_ratio = (float)std::atof(argv[++i]); }
        else if (arg == "--lr-min-ratio" && i + 1 < argc) { params.lr_min_ratio = (float)std::atof(argv[++i]); }
        else if (arg == "--patience"    && i + 1 < argc) { params.patience = std::atoi(argv[++i]); }
        else if (arg == "--pos-weight"  && i + 1 < argc) { params.pos_weight = (float)std::atof(argv[++i]); }
        else if (arg == "--loss"        && i + 1 < argc) {
            std::string v = argv[++i];
            if      (v == "bce")  params.loss = loss_kind::BCE;
            else if (v == "mse")  params.loss = loss_kind::MSE;
            else if (v == "kl")   params.loss = loss_kind::KL;
            else if (v == "auto") params.loss = loss_kind::AUTO;
            else { fprintf(stderr, "error: --loss must be bce|mse|kl|auto\n"); return false; }
        }
        else if (arg == "--init-from"   && i + 1 < argc) { params.init_from = argv[++i]; }
        else if (arg == "--kl-temperature" && i + 1 < argc) { params.kl_temperature = (float)std::atof(argv[++i]); }
        else { fprintf(stderr, "error: unknown argument '%s'\n", arg.c_str()); print_usage(argv[0]); return false; }
    }

    if (params.features_path.empty()) { fprintf(stderr, "error: --features required\n"); return false; }
    if (params.d_sketch < 1 || params.d_sketch > 256) {
        fprintf(stderr, "error: --d-sketch must be 1-256\n"); return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// SK3F file reader
// ---------------------------------------------------------------------------

struct sk3f_header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_ctx;
    uint32_t K;
    uint32_t n_global_layers;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_embd_head_k;
    // followed by: int32_t global_layer_ids[n_global_layers]
    // followed by: uint32_t n_chunks
};

struct sk3f_data {
    sk3f_header header;
    std::vector<int32_t> global_layer_ids;
    uint32_t n_chunks = 0;

    // mmapped file
    void *  mmap_ptr  = MAP_FAILED;
    size_t  mmap_size = 0;
    int     fd        = -1;

    // Pointers to chunk data (computed after mmap)
    // v1 per-chunk layout: uint32_t n_tokens, then per-layer [Q, K, indices(int16)]
    // v2 per-chunk layout: uint32_t n_tokens, then per-layer [Q, K, kq_f16]
    std::vector<const uint8_t *> chunk_offsets;

    ~sk3f_data() {
        if (mmap_ptr != MAP_FAILED) munmap(mmap_ptr, mmap_size);
        if (fd >= 0) close(fd);
    }

    // Byte sizes for the common Q, K, and (version-dependent) scoring tensors
    size_t q_bytes()  const { return (size_t)header.n_embd_head_k * header.n_head    * header.n_ctx * sizeof(float); }
    size_t k_bytes()  const { return (size_t)header.n_embd_head_k * header.n_head_kv * header.n_ctx * sizeof(float); }
    size_t idx_bytes() const { return (size_t)header.n_ctx * header.n_head * header.K * sizeof(int16_t); }
    size_t kq_bytes() const { return (size_t)header.n_ctx * header.n_head * header.n_ctx * sizeof(ggml_fp16_t); }
    size_t bytes_per_layer() const {
        return q_bytes() + k_bytes() +
               (header.version == SK3F_VERSION_V2 ? kq_bytes() : idx_bytes());
    }

    // Get Q data for chunk c, layer index li (index into global_layers array)
    const float * get_q(int c, int li) const {
        const uint8_t * base = chunk_offsets[c] + 4; // skip n_tokens
        return (const float *)(base + li * bytes_per_layer());
    }

    // Get K data for chunk c, layer index li
    const float * get_k(int c, int li) const {
        const uint8_t * base = chunk_offsets[c] + 4 + li * bytes_per_layer();
        return (const float *)(base + q_bytes());
    }

    // v1: Get top-K indices for chunk c, layer index li
    const int16_t * get_indices(int c, int li) const {
        const uint8_t * base = chunk_offsets[c] + 4 + li * bytes_per_layer();
        return (const int16_t *)(base + q_bytes() + k_bytes());
    }

    // v2: Get full scaled+masked Q·K score matrix (F16).
    //     Shape: [n_kv == n_ctx, n_tokens == n_ctx, n_head]
    const ggml_fp16_t * get_kq_f16(int c, int li) const {
        const uint8_t * base = chunk_offsets[c] + 4 + li * bytes_per_layer();
        return (const ggml_fp16_t *)(base + q_bytes() + k_bytes());
    }
};

static bool load_sk3f(const std::string & path, sk3f_data & data) {
    data.fd = open(path.c_str(), O_RDONLY);
    if (data.fd < 0) { fprintf(stderr, "error: cannot open '%s'\n", path.c_str()); return false; }

    struct stat st;
    if (fstat(data.fd, &st) != 0) { fprintf(stderr, "error: cannot stat '%s'\n", path.c_str()); return false; }
    data.mmap_size = st.st_size;

    if (data.mmap_size < sizeof(sk3f_header)) { fprintf(stderr, "error: file too small\n"); return false; }

    data.mmap_ptr = mmap(nullptr, data.mmap_size, PROT_READ, MAP_PRIVATE, data.fd, 0);
    if (data.mmap_ptr == MAP_FAILED) { fprintf(stderr, "error: mmap failed\n"); return false; }
#ifdef MADV_SEQUENTIAL
    madvise(data.mmap_ptr, data.mmap_size, MADV_SEQUENTIAL);
#endif

    // Read header
    memcpy(&data.header, data.mmap_ptr, sizeof(sk3f_header));
    if (data.header.magic != SK3F_MAGIC) { fprintf(stderr, "error: bad SK3F magic\n"); return false; }
    if (data.header.version != SK3F_VERSION_V1 &&
        data.header.version != SK3F_VERSION_V2) {
        fprintf(stderr, "error: unsupported SK3F version %u (supported: 1, 2)\n", data.header.version);
        return false;
    }
    if (data.header.n_global_layers > MAX_GLOBAL_LAYERS) { fprintf(stderr, "error: too many global layers\n"); return false; }

    // Read layer IDs
    const uint8_t * ptr = (const uint8_t *)data.mmap_ptr + sizeof(sk3f_header);
    data.global_layer_ids.resize(data.header.n_global_layers);
    memcpy(data.global_layer_ids.data(), ptr, data.header.n_global_layers * sizeof(int32_t));
    ptr += data.header.n_global_layers * sizeof(int32_t);

    // Read n_chunks
    memcpy(&data.n_chunks, ptr, sizeof(uint32_t));
    ptr += sizeof(uint32_t);

    // Compute chunk offsets
    size_t chunk_bytes = 4 + data.header.n_global_layers * data.bytes_per_layer();
    data.chunk_offsets.resize(data.n_chunks);
    for (uint32_t c = 0; c < data.n_chunks; c++) {
        data.chunk_offsets[c] = ptr;
        ptr += chunk_bytes;
    }

    // Verify file size
    size_t expected = (ptr - (const uint8_t *)data.mmap_ptr);
    if (expected > data.mmap_size) {
        fprintf(stderr, "error: file truncated (expected %zu, got %zu)\n", expected, data.mmap_size);
        return false;
    }

    fprintf(stderr, "SK3F v%u: %u chunks, n_ctx=%u, K=%u, %u global layers, n_head=%u, n_head_kv=%u, n_embd_head_k=%u\n",
        data.header.version,
        data.n_chunks, data.header.n_ctx, data.header.K,
        data.header.n_global_layers, data.header.n_head, data.header.n_head_kv,
        data.header.n_embd_head_k);
    fprintf(stderr, "  layers: [");
    for (uint32_t i = 0; i < data.header.n_global_layers; i++) {
        fprintf(stderr, "%s%d", i ? ", " : "", data.global_layer_ids[i]);
    }
    fprintf(stderr, "]\n");
    fprintf(stderr, "  file size: %.1f MB\n", data.mmap_size / 1e6);

    return true;
}

// ---------------------------------------------------------------------------
// Build binary label matrix from top-K indices
// ---------------------------------------------------------------------------

// For a given chunk, layer, and head: build a dense binary label matrix
// [n_ctx, batch_size] where label[j, b] = 1 if key position j is in the
// oracle top-K for query position query_positions[b].
//
// indices layout: [n_head, n_ctx, K] (head-major, then query-major)
static void build_labels(
        const int16_t * indices,  // [n_ctx * n_head * K]
        int n_ctx, int K, int head,
        const int * query_positions, int batch_size,
        float * labels,           // output: [n_ctx, batch_size]
        float pos_weight) {
    memset(labels, 0, (size_t)n_ctx * batch_size * sizeof(float));

    for (int b = 0; b < batch_size; b++) {
        int qpos = query_positions[b];
        // Index into the indices array for this head and query position
        // indices layout: [n_head, n_ctx, K]
        const int16_t * idx = indices + (int64_t)head * n_ctx * K + (int64_t)qpos * K;
        // Layout: labels tensor is ggml_new_tensor_2d(F32, n_ctx, batch_size)
        // → ne=[n_ctx, batch_size]. Memory offset for element [j, b] is b*n_ctx + j.
        float * row_out = labels + (int64_t)b * n_ctx;
        for (int k = 0; k < K; k++) {
            int16_t j = idx[k];
            if (j < 0) break; // -1 padding
            if (j < n_ctx) {
                row_out[j] = pos_weight;
            }
        }
    }
}

// v2 KL: build the per-query softmax distribution over key positions.
// Masked positions (target=-INF) become probability 0 naturally; valid
// positions sum to 1 per query. Stable: subtract row max before exp.
//
// `temperature` < 1.0 sharpens the target distribution (scores are scaled by
// 1/tau before softmax). With Gemma4's low-variance Q·K (std≈1.4), the raw
// softmax is mildly peaked (H ≈ 8.7 vs log(8192)=9.01), giving KL only ~0.3
// nats of dynamic range. Sharpening the target expands that range and makes
// the gradient signal usable for top-K precision.
//
// Output shape: [n_ctx, batch_size].
static void build_kl_target_dist(
        const ggml_fp16_t * kq_f16,
        int n_ctx, int head,
        const int * query_positions, int batch_size,
        float * target_dist,
        float temperature) {
    const float inv_tau = 1.0f / temperature;
    for (int b = 0; b < batch_size; b++) {
        int qpos = query_positions[b];
        const ggml_fp16_t * row = kq_f16 + (int64_t)head * n_ctx * n_ctx
                                         + (int64_t)qpos * n_ctx;

        // Pass 1: find max of finite values
        float row_max = -INFINITY;
        for (int j = 0; j < n_ctx; j++) {
            float v = ggml_fp16_to_fp32(row[j]);
            if (std::isfinite(v) && v > row_max) row_max = v;
        }

        // Pass 2: exp((v - max) / tau) and sum (clamp -inf → 0)
        // Layout: target_dist tensor is ggml_new_tensor_2d(F32, n_ctx, batch_size)
        // → ne=[n_ctx, batch_size], so memory offset for element [j, b] is
        // b*n_ctx + j (n_ctx is the innermost / contiguous dim).
        double sum = 0.0;
        float * row_out = target_dist + (int64_t)b * n_ctx;
        for (int j = 0; j < n_ctx; j++) {
            float v = ggml_fp16_to_fp32(row[j]);
            float e = std::isfinite(v) ? std::exp((v - row_max) * inv_tau) : 0.0f;
            row_out[j] = e;
            sum += e;
        }

        // Pass 3: normalize.
        const float inv = (sum > 0.0) ? (float)(1.0 / sum) : (1.0f / (float)n_ctx);
        for (int j = 0; j < n_ctx; j++) {
            row_out[j] *= inv;
        }
    }
}

// v2: for a given chunk, layer, head: pull the full scaled+masked Q·K score
// row for each sampled query position. Produces two dense [n_ctx, batch_size]
// tensors:
//   target[j, b] = scaled+masked Q·K score (F32) if finite, else 0 (placeholder)
//   mask[j, b]   = 1.0 if target is finite (causally valid position), else 0.0
//
// The mask zeros out the MSE contribution at masked positions so the sketch
// is only supervised where inference will actually use it.
//
// kq layout: [n_kv, n_tokens, n_head] row-major (n_kv varies fastest)
static void build_mse_target_mask(
        const ggml_fp16_t * kq_f16,   // [n_ctx * n_ctx * n_head]
        int n_ctx, int head,
        const int * query_positions, int batch_size,
        float * target,               // output: [n_ctx, batch_size]
        float * mask) {                // output: [n_ctx, batch_size]
    const int64_t N = (int64_t)n_ctx * batch_size;
    for (int64_t i = 0; i < N; i++) { target[i] = 0.0f; mask[i] = 0.0f; }

    for (int b = 0; b < batch_size; b++) {
        int qpos = query_positions[b];
        // Offset for (head, qpos, :) in [n_kv, n_tokens, n_head] row-major layout
        // where the address formula is ih*n_tokens*n_kv + it*n_kv + ik, with n_kv==n_tokens==n_ctx.
        const ggml_fp16_t * row = kq_f16 + (int64_t)head * n_ctx * n_ctx
                                         + (int64_t)qpos * n_ctx;
        // Layout: target/mask tensors are ggml_new_tensor_2d(F32, n_ctx, batch_size)
        // → ne=[n_ctx, batch_size]. Memory offset for element [j, b] is b*n_ctx + j.
        float * t_row = target + (int64_t)b * n_ctx;
        float * m_row = mask   + (int64_t)b * n_ctx;
        for (int j = 0; j < n_ctx; j++) {
            float v = ggml_fp16_to_fp32(row[j]);
            if (std::isfinite(v)) {
                t_row[j] = v;
                m_row[j] = 1.0f;
            }
            // else: leave target=0, mask=0 (position is causally masked)
        }
    }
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

// ---------------------------------------------------------------------------
// GGUF export
// ---------------------------------------------------------------------------

static bool save_sketch_gguf(
        const char * path,
        int d_sketch, int n_embd_head_k,
        int n_head, int n_head_kv,
        int n_global_layers,
        const int32_t * global_layer_ids,
        // sketch_wq[layer][head]: [n_embd_head_k, d_sketch]
        // sketch_wk[layer][kv_head]: [n_embd_head_k, d_sketch]
        ggml_tensor ** all_wq,  // [n_global_layers * n_head]
        ggml_tensor ** all_wk)  // [n_global_layers * n_head_kv]
{
    struct gguf_context * guf = gguf_init_empty();
    if (!guf) return false;

    gguf_set_val_u32(guf, "sketch.d_sketch", (uint32_t)d_sketch);
    gguf_set_val_u32(guf, "sketch.n_embd_head_k", (uint32_t)n_embd_head_k);
    gguf_set_val_u32(guf, "sketch.n_head", (uint32_t)n_head);
    gguf_set_val_u32(guf, "sketch.n_head_kv", (uint32_t)n_head_kv);
    gguf_set_val_u32(guf, "sketch.n_layers", (uint32_t)n_global_layers);
    gguf_set_arr_data(guf, "sketch.layer_ids", GGUF_TYPE_INT32,
                      global_layer_ids, (size_t)n_global_layers);

    std::vector<ggml_context *> tmp_ctxs;

    auto add = [&](const char * name, ggml_tensor * t) {
        size_t nb = ggml_nbytes(t);
        std::vector<uint8_t> buf(nb);
        ggml_backend_tensor_get(t, buf.data(), 0, nb);
        ggml_init_params p = { ggml_tensor_overhead() + nb, nullptr, false };
        ggml_context * c = ggml_init(p);
        tmp_ctxs.push_back(c);
        ggml_tensor * tmp = ggml_new_tensor_2d(c, GGML_TYPE_F32, t->ne[0], t->ne[1]);
        ggml_set_name(tmp, name);
        memcpy(tmp->data, buf.data(), nb);
        gguf_add_tensor(guf, tmp);
    };

    for (int li = 0; li < n_global_layers; li++) {
        int layer_id = global_layer_ids[li];
        for (int h = 0; h < n_head; h++) {
            char name[64];
            snprintf(name, sizeof(name), "sketch.blk.%d.wq.%d.weight", layer_id, h);
            add(name, all_wq[li * n_head + h]);
        }
        for (int h = 0; h < n_head_kv; h++) {
            char name[64];
            snprintf(name, sizeof(name), "sketch.blk.%d.wk.%d.weight", layer_id, h);
            add(name, all_wk[li * n_head_kv + h]);
        }
    }

    gguf_write_to_file(guf, path, false);
    gguf_free(guf);
    for (auto * c : tmp_ctxs) ggml_free(c);
    fprintf(stderr, "Saved sketch weights to '%s'\n", path);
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

    // -----------------------------------------------------------------------
    // 1. Load SK3F data
    // -----------------------------------------------------------------------
    sk3f_data data;
    if (!load_sk3f(params.features_path, data)) return 1;

    const int n_ctx          = (int)data.header.n_ctx;
    const int K              = (int)data.header.K;
    const int n_global       = (int)data.header.n_global_layers;
    const int n_head         = (int)data.header.n_head;
    const int n_head_kv      = (int)data.header.n_head_kv;
    const int n_embd_head_k  = (int)data.header.n_embd_head_k;
    const int d_sketch       = params.d_sketch;
    const int batch_size     = params.batch_size;
    const int gqa_ratio      = n_head / n_head_kv;

    // Auto-compute positive weight if not set
    float pos_weight = params.pos_weight;
    if (pos_weight <= 0.0f) {
        pos_weight = (float)n_ctx / (float)K - 1.0f;
        fprintf(stderr, "Auto pos_weight = %.1f (n_ctx=%d, K=%d)\n", pos_weight, n_ctx, K);
    }

    fprintf(stderr, "d_sketch=%d, batch_size=%d, gqa_ratio=%d\n", d_sketch, batch_size, gqa_ratio);

    // Total trainable parameters
    int64_t n_params = (int64_t)n_global * (n_head + n_head_kv) * n_embd_head_k * d_sketch;
    fprintf(stderr, "Trainable parameters: %" PRId64 " (%.1f KB)\n", n_params, n_params * 4.0f / 1024);

    // Training examples: (chunk, layer, head, query_position) tuples
    // Per chunk: n_global layers × n_head heads × n_ctx query positions
    int64_t examples_per_chunk = (int64_t)n_global * n_head * n_ctx;
    int64_t total_examples     = examples_per_chunk * data.n_chunks;
    fprintf(stderr, "Total training examples: %" PRId64 " (%" PRId64 " per chunk)\n",
        total_examples, examples_per_chunk);

    // -----------------------------------------------------------------------
    // 2. Create backend + allocate trainable weights
    // -----------------------------------------------------------------------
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

    // Allocate trainable weight tensors
    // Per global layer: n_head sketch_wq + n_head_kv sketch_wk
    int n_weight_tensors = n_global * (n_head + n_head_kv);
    int n_static = n_weight_tensors + 5; // +2 for inputs and keys, +3 for scalar constants

    ggml_init_params ctx_sp = { (size_t)(n_static + 4) * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_static = ggml_init(ctx_sp);

    // Trainable sketch weights
    std::vector<ggml_tensor *> all_wq(n_global * n_head);
    std::vector<ggml_tensor *> all_wk(n_global * n_head_kv);

    for (int li = 0; li < n_global; li++) {
        for (int h = 0; h < n_head; h++) {
            char name[64];
            snprintf(name, sizeof(name), "wq_%d_%d", data.global_layer_ids[li], h);
            all_wq[li * n_head + h] = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd_head_k, d_sketch);
            ggml_set_name(all_wq[li * n_head + h], name);
            ggml_set_param(all_wq[li * n_head + h]);
        }
        for (int h = 0; h < n_head_kv; h++) {
            char name[64];
            snprintf(name, sizeof(name), "wk_%d_%d", data.global_layer_ids[li], h);
            all_wk[li * n_head_kv + h] = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd_head_k, d_sketch);
            ggml_set_name(all_wk[li * n_head_kv + h], name);
            ggml_set_param(all_wk[li * n_head_kv + h]);
        }
    }

    // Input tensor: Q batch [n_embd_head_k, batch_size]
    ggml_tensor * t_q_input = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd_head_k, batch_size);
    ggml_set_name(t_q_input, "q_input");

    // K tensor: all keys for this chunk [n_embd_head_k, n_ctx]
    ggml_tensor * t_k_input = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd_head_k, n_ctx);
    ggml_set_name(t_k_input, "k_input");

    // Scalar constants (can't use ggml_new_f32 in no_alloc compute contexts)
    ggml_tensor * t_eps = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
    ggml_set_name(t_eps, "eps");
    ggml_tensor * t_one_plus_eps = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
    ggml_set_name(t_one_plus_eps, "one_plus_eps");
    ggml_tensor * t_one = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
    ggml_set_name(t_one, "one");

    // Allocate static tensors
    ggml_backend_buffer_t buf_static = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    if (!buf_static) { fprintf(stderr, "error: alloc failed\n"); return 1; }

    // Set scalar constant values
    { float v = 1e-7f; ggml_backend_tensor_set(t_eps, &v, 0, sizeof(float)); }
    { float v = 1.0f + 1e-7f; ggml_backend_tensor_set(t_one_plus_eps, &v, 0, sizeof(float)); }
    { float v = 1.0f; ggml_backend_tensor_set(t_one, &v, 0, sizeof(float)); }

    // Initialize weights — Xavier by default, or load from a checkpoint via --init-from
    std::mt19937 rng(params.seed);
    if (params.init_from.empty()) {
        for (int li = 0; li < n_global; li++) {
            for (int h = 0; h < n_head; h++) init_xavier(all_wq[li * n_head + h], rng);
            for (int h = 0; h < n_head_kv; h++) init_xavier(all_wk[li * n_head_kv + h], rng);
        }
    } else {
        // Load previously-trained sketch weights as a warm start. Useful for
        // curriculum training (e.g. start at ctx=2K, fine-tune at ctx=8K) or
        // for switching loss types without losing the prior fit.
        fprintf(stderr, "Warm-starting from '%s'...\n", params.init_from.c_str());
        struct ggml_context * gguf_data_ctx = nullptr;
        gguf_init_params gp = { /*.no_alloc=*/false, /*.ctx=*/&gguf_data_ctx };
        struct gguf_context * gctx = gguf_init_from_file(params.init_from.c_str(), gp);
        if (!gctx) { fprintf(stderr, "error: failed to open '%s'\n", params.init_from.c_str()); return 1; }

        const int n_embd_head_k_w = n_embd_head_k;  // alias for clarity in copy below
        const size_t head_bytes   = (size_t)n_embd_head_k_w * d_sketch * sizeof(float);
        int loaded_wq = 0, loaded_wk = 0;
        for (int li = 0; li < n_global; li++) {
            int layer_id = data.global_layer_ids[li];
            for (int h = 0; h < n_head; h++) {
                char tname[128];
                snprintf(tname, sizeof(tname), "sketch.blk.%d.wq.%d.weight", layer_id, h);
                ggml_tensor * src = ggml_get_tensor(gguf_data_ctx, tname);
                if (!src) { fprintf(stderr, "warn: missing tensor '%s' (using Xavier init for it)\n", tname);
                    init_xavier(all_wq[li * n_head + h], rng); continue; }
                if (ggml_nbytes(src) != head_bytes) {
                    fprintf(stderr, "error: shape mismatch for '%s' (expect %zu bytes, got %zu)\n",
                            tname, head_bytes, ggml_nbytes(src));
                    return 1;
                }
                ggml_backend_tensor_set(all_wq[li * n_head + h], src->data, 0, head_bytes);
                loaded_wq++;
            }
            for (int h = 0; h < n_head_kv; h++) {
                char tname[128];
                snprintf(tname, sizeof(tname), "sketch.blk.%d.wk.%d.weight", layer_id, h);
                ggml_tensor * src = ggml_get_tensor(gguf_data_ctx, tname);
                if (!src) { fprintf(stderr, "warn: missing tensor '%s' (using Xavier init for it)\n", tname);
                    init_xavier(all_wk[li * n_head_kv + h], rng); continue; }
                if (ggml_nbytes(src) != head_bytes) {
                    fprintf(stderr, "error: shape mismatch for '%s'\n", tname);
                    return 1;
                }
                ggml_backend_tensor_set(all_wk[li * n_head_kv + h], src->data, 0, head_bytes);
                loaded_wk++;
            }
        }
        fprintf(stderr, "Loaded %d wq + %d wk tensors\n", loaded_wq, loaded_wk);
        gguf_free(gctx);
        if (gguf_data_ctx) ggml_free(gguf_data_ctx);
    }

    // -----------------------------------------------------------------------
    // 3. Training loop
    // -----------------------------------------------------------------------
    //
    // Each (layer, query_head) pair trains independently with its own AdamW
    // optimizer to preserve momentum across batches.  Per pair:
    //   1. Build forward graph once (wq, wk are fixed for the pair)
    //   2. Create optimizer, enable graph reuse
    //   3. Iterate over chunks, sampling batch_size query positions each
    //   4. Destroy optimizer
    //
    // Forward graph for one (layer, query_head):
    //   sq = sketch_wq^T @ Q  →  [d_sketch, batch_size]
    //   sk = sketch_wk^T @ K  →  [d_sketch, n_ctx]
    //   scores = sk^T @ sq    →  [n_ctx, batch_size]
    //   loss = weighted_bce(scores, labels)
    //
    // ggml-opt with LOSS_TYPE_MEAN takes mean(outputs) as the scalar loss.

    // Split chunks into train/val
    int n_val_chunks   = (params.val_split > 0.0f)
                       ? std::max(1, (int)(data.n_chunks * params.val_split))
                       : 0;
    int n_train_chunks = (int)data.n_chunks - n_val_chunks;
    if (n_train_chunks < 1) { fprintf(stderr, "error: not enough chunks for training\n"); return 1; }

    fprintf(stderr, "Train chunks: %d, Val chunks: %d\n", n_train_chunks, n_val_chunks);

    // Total (layer, head) pairs to train
    int n_pairs = n_global * n_head;
    // Batches per pair per epoch: one batch per training chunk
    int batches_per_pair = n_train_chunks;
    int64_t total_steps = (int64_t)n_pairs * batches_per_pair * params.n_epochs;

    ggml_backend_sched_t sched = ggml_backend_sched_new(
        backends.data(), nullptr, (int)backends.size(), 4096, false, true);

    lr_opt lr_schedule;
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

    fprintf(stderr, "\nTraining sketch heads (d_sketch=%d)...\n", d_sketch);
    fprintf(stderr, "  %d (layer, head) pairs × %d chunks/pair × %d epochs = %" PRId64 " total steps\n",
        n_pairs, batches_per_pair, params.n_epochs, total_steps);
    fprintf(stderr, "  lr=%.2e→%.2e, warmup=%d\n",
        lr_schedule.lr0, lr_schedule.lr_min, lr_schedule.warmup_steps);

    // Allocate host buffers
    std::vector<float> q_buf((int64_t)n_embd_head_k * batch_size);
    std::vector<float> k_buf((int64_t)n_embd_head_k * n_ctx);
    // Shared buffer: v1 uses it for BCE labels; v2 uses it for the MSE target.
    std::vector<float> label_buf((int64_t)n_ctx * batch_size);
    // v2 only: valid-position mask (1.0 where supervised, 0.0 where causally masked).
    std::vector<float> mask_buf((int64_t)n_ctx * batch_size);
    std::vector<int>   qpos_buf(batch_size);

    // Resolve effective loss kind from CLI + format version.
    loss_kind loss = params.loss;
    const bool is_v2 = (data.header.version == SK3F_VERSION_V2);
    if (loss == loss_kind::AUTO) {
        loss = is_v2 ? loss_kind::MSE : loss_kind::BCE;
    }
    if (loss == loss_kind::BCE && is_v2) {
        fprintf(stderr, "error: --loss bce requires v1 .sk3f (binary labels)\n"); return 1;
    }
    if ((loss == loss_kind::MSE || loss == loss_kind::KL) && !is_v2) {
        fprintf(stderr, "error: --loss %s requires v2 .sk3f (full Q·K scores)\n",
                loss == loss_kind::MSE ? "mse" : "kl"); return 1;
    }
    const bool use_mse = (loss == loss_kind::MSE);
    const bool use_kl  = (loss == loss_kind::KL);
    switch (loss) {
        case loss_kind::BCE:
            fprintf(stderr, "  loss: weighted BCE on oracle top-K labels (SK3F v1, pos_weight=%.1f)\n", pos_weight);
            break;
        case loss_kind::MSE:
            fprintf(stderr, "  loss: MSE on scaled+masked Q·K scores (SK3F v2)\n");
            break;
        case loss_kind::KL:
            fprintf(stderr, "  loss: KL divergence on softmax(Q·K) attention distribution (SK3F v2)\n");
            break;
        default: break;
    }

    float best_val_loss = FLT_MAX;
    int patience_counter = 0;
    std::string best_path = params.output_path;
    { auto dot = best_path.rfind('.'); if (dot != std::string::npos) best_path.insert(dot, ".best"); else best_path += ".best"; }

    // Helper: build the BCE forward graph for a (wq, wk) pair
    // Uses pre-allocated scalar constants (t_eps, t_one_plus_eps, t_one)
    auto build_bce_graph = [&](ggml_context * ctx, ggml_tensor * wq, ggml_tensor * wk,
                               ggml_tensor ** out_labels) -> ggml_tensor * {
        // sq = wq^T @ Q  →  [d_sketch, batch_size]
        ggml_tensor * sq = ggml_mul_mat(ctx, wq, t_q_input);
        // sk = wk^T @ K  →  [d_sketch, n_ctx]
        ggml_tensor * sk = ggml_mul_mat(ctx, wk, t_k_input);
        // scores = sk^T @ sq  →  [n_ctx, batch_size]
        ggml_tensor * scores = ggml_mul_mat(ctx, sk, sq);

        ggml_tensor * p = ggml_sigmoid(ctx, scores);
        // p + eps (avoid log(0))
        ggml_tensor * p_eps = ggml_add1(ctx, p, t_eps);
        // (1 - p) + eps = -(p) + (1 + eps)
        ggml_tensor * one_minus_p_eps = ggml_add1(ctx,
            ggml_neg(ctx, p), t_one_plus_eps);

        ggml_tensor * log_p  = ggml_log(ctx, p_eps);
        ggml_tensor * log_1mp = ggml_log(ctx, one_minus_p_eps);

        // Labels: pos_weight for positives, 0 for negatives
        ggml_tensor * t_lbl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ctx, batch_size);
        ggml_set_name(t_lbl, "bce_labels");
        ggml_set_input(t_lbl);
        *out_labels = t_lbl;

        // loss_pos = -labels * log(p + eps)
        ggml_tensor * loss_pos = ggml_neg(ctx, ggml_mul(ctx, t_lbl, log_p));
        // neg_weight = 1 - labels / pos_weight = -(labels / pos_weight) + 1
        ggml_tensor * neg_weight = ggml_add1(ctx,
            ggml_scale(ctx, t_lbl, -1.0f / pos_weight),
            t_one);
        // loss_neg = -neg_weight * log(1 - p + eps)
        ggml_tensor * loss_neg = ggml_neg(ctx, ggml_mul(ctx, neg_weight, log_1mp));

        ggml_tensor * loss = ggml_add(ctx, loss_pos, loss_neg);
        ggml_set_name(loss, "bce_loss");
        return loss;
    };

    // Helper: build the MSE-on-scores forward graph for a (wq, wk) pair.
    // Per batch element:
    //   sq = wq^T @ Q    →  [d_sketch, batch_size]
    //   sk = wk^T @ K    →  [d_sketch, n_ctx]
    //   scores = sk^T @ sq → [n_ctx, batch_size]
    //   target = teacher scaled+masked Q·K (from .sk3f v2), with 0 at masked pos
    //   mask   = 1 where target is valid, 0 at masked (future/padding)
    //   loss   = ((scores - target) * mask)^2
    // LOSS_TYPE_MEAN averages over all [n_ctx * batch_size] elements, which
    // scales the effective learning rate by ~valid_density but is stable
    // because the ratio is similar across batches.
    auto build_mse_graph = [&](ggml_context * ctx, ggml_tensor * wq, ggml_tensor * wk,
                               ggml_tensor ** out_target, ggml_tensor ** out_mask) -> ggml_tensor * {
        ggml_tensor * sq = ggml_mul_mat(ctx, wq, t_q_input);
        ggml_tensor * sk = ggml_mul_mat(ctx, wk, t_k_input);
        ggml_tensor * scores = ggml_mul_mat(ctx, sk, sq);

        ggml_tensor * t_target = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ctx, batch_size);
        ggml_set_name(t_target, "mse_target");
        ggml_set_input(t_target);
        *out_target = t_target;

        ggml_tensor * t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ctx, batch_size);
        ggml_set_name(t_mask, "mse_mask");
        ggml_set_input(t_mask);
        *out_mask = t_mask;

        ggml_tensor * diff        = ggml_sub(ctx, scores, t_target);
        ggml_tensor * diff_masked = ggml_mul(ctx, diff, t_mask);
        ggml_tensor * loss        = ggml_mul(ctx, diff_masked, diff_masked);
        ggml_set_name(loss, "mse_loss");
        return loss;
    };

    // Helper: build the KL-divergence forward graph for a (wq, wk) pair.
    // Target distribution = softmax of teacher Q·K, computed on the host
    // (so masked positions get probability 0 — won't contribute to CE).
    // Loss = cross_entropy(sketch_scores, target_dist) — since CE = KL + H(target)
    // and H(target) is constant w.r.t. weights, this gradient = KL gradient.
    // ggml_cross_entropy_loss applies log_softmax internally to scores and
    // returns scalar mean over (n_ctx * batch). Concentrates learning on
    // high-attention positions, which is exactly where top-K cares about ranking.
    auto build_kl_graph = [&](ggml_context * ctx, ggml_tensor * wq, ggml_tensor * wk,
                              ggml_tensor ** out_target_dist) -> ggml_tensor * {
        ggml_tensor * sq = ggml_mul_mat(ctx, wq, t_q_input);
        ggml_tensor * sk = ggml_mul_mat(ctx, wk, t_k_input);
        ggml_tensor * scores = ggml_mul_mat(ctx, sk, sq);

        ggml_tensor * t_target_dist = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ctx, batch_size);
        ggml_set_name(t_target_dist, "kl_target_dist");
        ggml_set_input(t_target_dist);
        *out_target_dist = t_target_dist;

        ggml_tensor * loss = ggml_cross_entropy_loss(ctx, scores, t_target_dist);
        ggml_set_name(loss, "kl_loss");
        return loss;
    };

    // Helper: load Q batch for a given chunk, layer, head
    auto load_q_batch = [&](int chunk, int layer_idx, int head) {
        const float * q_data = data.get_q(chunk, layer_idx);
        for (int b = 0; b < batch_size; b++) {
            int qpos = qpos_buf[b];
            const float * q_src = q_data + (int64_t)qpos * n_embd_head_k * n_head
                                + (int64_t)head * n_embd_head_k;
            memcpy(&q_buf[(int64_t)b * n_embd_head_k], q_src, n_embd_head_k * sizeof(float));
        }
        ggml_backend_tensor_set(t_q_input, q_buf.data(), 0, q_buf.size() * sizeof(float));
    };

    // Helper: load K for a given chunk, layer, kv_head
    auto load_k = [&](int chunk, int layer_idx, int kv_head) {
        const float * k_data = data.get_k(chunk, layer_idx);
        for (int j = 0; j < n_ctx; j++) {
            const float * k_src = k_data + (int64_t)j * n_embd_head_k * n_head_kv
                                + (int64_t)kv_head * n_embd_head_k;
            memcpy(&k_buf[(int64_t)j * n_embd_head_k], k_src, n_embd_head_k * sizeof(float));
        }
        ggml_backend_tensor_set(t_k_input, k_buf.data(), 0, k_buf.size() * sizeof(float));
    };

    // Chunk order for shuffling within each pair's training
    std::vector<int> chunk_order(n_train_chunks);
    for (int i = 0; i < n_train_chunks; i++) chunk_order[i] = i;

    // (layer_idx, head) pair order for shuffling across epochs
    struct pair_id { int layer_idx; int head; };
    std::vector<pair_id> pair_order;
    for (int li = 0; li < n_global; li++) {
        for (int h = 0; h < n_head; h++) {
            pair_order.push_back({li, h});
        }
    }

    int64_t t_start = ggml_time_us();

    for (int epoch = 0; epoch < params.n_epochs; epoch++) {
        int64_t t_ep = ggml_time_us();
        lr_schedule.epoch = (unsigned)epoch;
        std::shuffle(pair_order.begin(), pair_order.end(), rng);

        double epoch_loss = 0.0;
        int64_t epoch_batches = 0;

        for (int pi = 0; pi < n_pairs; pi++) {
            const auto & pr = pair_order[pi];
            int kv_head = pr.head / gqa_ratio;

            ggml_tensor * wq = all_wq[pr.layer_idx * n_head + pr.head];
            ggml_tensor * wk = all_wk[pr.layer_idx * n_head_kv + kv_head];

            // Build forward graph for this pair
            const size_t graph_size = 4096;
            ggml_init_params ctx_cp = {
                graph_size * ggml_tensor_overhead() + ggml_graph_overhead(),
                nullptr, true
            };
            ggml_context * ctx_compute = ggml_init(ctx_cp);

            ggml_tensor * t_labels = nullptr;       // v1: labels | v2 MSE: target | v2 KL: target_dist
            ggml_tensor * t_mse_mask = nullptr;     // v2 MSE only: valid mask
            ggml_tensor * loss_t = nullptr;
            if (use_mse) {
                loss_t = build_mse_graph(ctx_compute, wq, wk, &t_labels, &t_mse_mask);
            } else if (use_kl) {
                loss_t = build_kl_graph(ctx_compute, wq, wk, &t_labels);
            } else {
                loss_t = build_bce_graph(ctx_compute, wq, wk, &t_labels);
            }
            ggml_tensor * loss = loss_t;

            ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute, graph_size, true);
            ggml_build_forward_expand(gf, loss);

            // Create optimizer for this pair (preserves Adam momentum across chunks)
            ggml_opt_params opt_params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN);
            opt_params.opt_period      = 1;
            opt_params.get_opt_pars    = common_opt_lr_pars;
            opt_params.get_opt_pars_ud = &lr_schedule;
            opt_params.optimizer       = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
            opt_params.max_grad_norm   = params.grad_clip;

            ggml_opt_context_t opt = ggml_opt_init(opt_params);
            if (!opt) { fprintf(stderr, "error: optimizer init failed\n"); ggml_free(ctx_compute); return 1; }
            ggml_opt_set_reuse_graphs(opt, true);

            ggml_opt_result_t res = ggml_opt_result_init();

            // Train on all chunks (shuffled order)
            std::shuffle(chunk_order.begin(), chunk_order.end(), rng);
            double pair_loss = 0.0;
            int pair_batches = 0;

            for (int ci = 0; ci < n_train_chunks; ci++) {
                int chunk = chunk_order[ci];

                // Sample random query positions
                for (int b = 0; b < batch_size; b++) {
                    qpos_buf[b] = rng() % n_ctx;
                }

                load_q_batch(chunk, pr.layer_idx, pr.head);
                load_k(chunk, pr.layer_idx, kv_head);

                if (use_mse) {
                    const ggml_fp16_t * kq = data.get_kq_f16(chunk, pr.layer_idx);
                    build_mse_target_mask(kq, n_ctx, pr.head, qpos_buf.data(),
                                          batch_size, label_buf.data(), mask_buf.data());
                } else if (use_kl) {
                    const ggml_fp16_t * kq = data.get_kq_f16(chunk, pr.layer_idx);
                    build_kl_target_dist(kq, n_ctx, pr.head, qpos_buf.data(),
                                         batch_size, label_buf.data(),
                                         params.kl_temperature);
                } else {
                    const int16_t * indices = data.get_indices(chunk, pr.layer_idx);
                    build_labels(indices, n_ctx, K, pr.head, qpos_buf.data(),
                                 batch_size, label_buf.data(), pos_weight);
                }

                ggml_opt_prepare_alloc(opt, ctx_compute, gf, t_q_input, loss);
                ggml_opt_alloc(opt, true);

                ggml_backend_tensor_set(t_labels, label_buf.data(), 0,
                                        label_buf.size() * sizeof(float));
                if (use_mse) {
                    ggml_backend_tensor_set(t_mse_mask, mask_buf.data(), 0,
                                            mask_buf.size() * sizeof(float));
                }

                ggml_opt_eval(opt, res);
                if (ggml_opt_last_compute_status(opt) != GGML_STATUS_SUCCESS) {
                    fprintf(stderr, "error: optimizer compute failed (%d)\n",
                            (int) ggml_opt_last_compute_status(opt));
                    ggml_opt_result_free(res);
                    ggml_opt_free(opt);
                    ggml_free(ctx_compute);
                    ggml_backend_sched_free(sched);
                    ggml_backend_buffer_free(buf_static);
                    for (auto * b : backends) ggml_backend_free(b);
                    ggml_free(ctx_static);
                    return 1;
                }

                pair_loss += ggml_opt_result_loss_last(res);
                pair_batches++;
            }

            epoch_loss += pair_loss;
            epoch_batches += pair_batches;

            ggml_opt_result_free(res);
            ggml_opt_free(opt);
            ggml_free(ctx_compute);

            // Progress
            if ((pi + 1) % 4 == 0 || pi == n_pairs - 1) {
                double avg = epoch_loss / std::max(epoch_batches, (int64_t)1);
                double el = (double)(ggml_time_us() - t_ep) / 1e6;
                fprintf(stderr, "\r  epoch %d/%d  pair [%d/%d] (L%d H%d)  loss=%.6f  lr=%.2e  %.0f bat/s",
                    epoch + 1, params.n_epochs, pi + 1, n_pairs,
                    data.global_layer_ids[pr.layer_idx], pr.head,
                    avg, lr_schedule.get_lr(),
                    (double)epoch_batches / std::max(el, 1e-9));
            }
        }

        double avg_loss = epoch_loss / std::max(epoch_batches, (int64_t)1);
        fprintf(stderr, "\n  epoch %d train_loss=%.6f", epoch + 1, avg_loss);

        // Validation: evaluate on held-out chunks
        if (n_val_chunks > 0) {
            double vl = 0.0;
            int64_t vc = 0;

            for (int li = 0; li < n_global; li++) {
                for (int h = 0; h < n_head; h++) {
                    int kv_head = h / gqa_ratio;
                    ggml_tensor * wq = all_wq[li * n_head + h];
                    ggml_tensor * wk = all_wk[li * n_head_kv + kv_head];

                    const size_t graph_size = 4096;
                    ggml_init_params ctx_cp = {
                        graph_size * ggml_tensor_overhead() + ggml_graph_overhead(),
                        nullptr, true
                    };
                    ggml_context * ctx_compute = ggml_init(ctx_cp);

                    ggml_tensor * t_labels = nullptr;
                    ggml_tensor * t_mse_mask = nullptr;
                    ggml_tensor * loss = nullptr;
                    if (use_mse) {
                        loss = build_mse_graph(ctx_compute, wq, wk, &t_labels, &t_mse_mask);
                    } else if (use_kl) {
                        loss = build_kl_graph(ctx_compute, wq, wk, &t_labels);
                    } else {
                        loss = build_bce_graph(ctx_compute, wq, wk, &t_labels);
                    }

                    ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute, graph_size, true);
                    ggml_build_forward_expand(gf, loss);

                    ggml_opt_params opt_params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN);
                    opt_params.opt_period      = 1;
                    opt_params.get_opt_pars    = common_opt_lr_pars;
                    opt_params.get_opt_pars_ud = &lr_schedule;
                    opt_params.optimizer       = GGML_OPT_OPTIMIZER_TYPE_ADAMW;

                    ggml_opt_context_t opt = ggml_opt_init(opt_params);
                    ggml_opt_set_reuse_graphs(opt, true);
                    ggml_opt_result_t res = ggml_opt_result_init();

                    // Sample a subset of val chunks
                    int n_val_sample = std::min(n_val_chunks, 5);
                    for (int ci = 0; ci < n_val_sample; ci++) {
                        int chunk = n_train_chunks + ci;

                        for (int b = 0; b < batch_size; b++) {
                            qpos_buf[b] = rng() % n_ctx;
                        }

                        load_q_batch(chunk, li, h);
                        load_k(chunk, li, kv_head);

                        if (use_mse) {
                            const ggml_fp16_t * kq = data.get_kq_f16(chunk, li);
                            build_mse_target_mask(kq, n_ctx, h, qpos_buf.data(),
                                                  batch_size, label_buf.data(), mask_buf.data());
                        } else if (use_kl) {
                            const ggml_fp16_t * kq = data.get_kq_f16(chunk, li);
                            build_kl_target_dist(kq, n_ctx, h, qpos_buf.data(),
                                                 batch_size, label_buf.data(),
                                                 params.kl_temperature);
                        } else {
                            const int16_t * indices = data.get_indices(chunk, li);
                            build_labels(indices, n_ctx, K, h, qpos_buf.data(),
                                         batch_size, label_buf.data(), pos_weight);
                        }

                        ggml_opt_prepare_alloc(opt, ctx_compute, gf, t_q_input, loss);
                        ggml_opt_alloc(opt, false);

                        ggml_backend_tensor_set(t_labels, label_buf.data(), 0,
                                                label_buf.size() * sizeof(float));
                        if (use_mse) {
                            ggml_backend_tensor_set(t_mse_mask, mask_buf.data(), 0,
                                                    mask_buf.size() * sizeof(float));
                        }

                        ggml_opt_eval(opt, res);
                        if (ggml_opt_last_compute_status(opt) != GGML_STATUS_SUCCESS) {
                            fprintf(stderr, "error: optimizer compute failed (%d)\n",
                                    (int) ggml_opt_last_compute_status(opt));
                            ggml_opt_result_free(res);
                            ggml_opt_free(opt);
                            ggml_free(ctx_compute);
                            ggml_backend_sched_free(sched);
                            ggml_backend_buffer_free(buf_static);
                            for (auto * b : backends) ggml_backend_free(b);
                            ggml_free(ctx_static);
                            return 1;
                        }

                        vl += ggml_opt_result_loss_last(res);
                        vc++;
                    }

                    ggml_opt_result_free(res);
                    ggml_opt_free(opt);
                    ggml_free(ctx_compute);
                }
            }

            if (vc > 0) {
                double avg_vl = vl / vc;
                fprintf(stderr, "  val_loss=%.6f", avg_vl);

                if ((float)avg_vl < best_val_loss) {
                    best_val_loss = (float)avg_vl;
                    patience_counter = 0;
                    fprintf(stderr, "  best!");
                    save_sketch_gguf(best_path.c_str(), d_sketch, n_embd_head_k,
                        n_head, n_head_kv, n_global, data.global_layer_ids.data(),
                        all_wq.data(), all_wk.data());
                } else {
                    patience_counter++;
                    fprintf(stderr, "  no improve (%d/%d)", patience_counter, params.patience);
                    if (patience_counter >= params.patience) {
                        fprintf(stderr, "\n  early stopping\n");
                        break;
                    }
                }
            }
        }

        fprintf(stderr, "  [%.1fs]\n", (double)(ggml_time_us() - t_ep) / 1e6);
    }

    fprintf(stderr, "\nDone in %.1fs\n", (double)(ggml_time_us() - t_start) / 1e6);

    // Final save
    save_sketch_gguf(params.output_path.c_str(), d_sketch, n_embd_head_k,
        n_head, n_head_kv, n_global, data.global_layer_ids.data(),
        all_wq.data(), all_wk.data());

    // Cleanup
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf_static);
    for (auto * b : backends) ggml_backend_free(b);
    ggml_free(ctx_static);

    return 0;
}
