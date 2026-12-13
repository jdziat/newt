// Sketch attention target extractor
//
// Runs the model with oracle top-K attention enabled and captures the tensors
// needed for sketch-head training:
//   - Qcur_pos (post-RoPE query vectors) at each global layer
//   - Kcur_pos (post-RoPE key vectors) at each global layer
//   - kq_topk_masked (oracle-masked KQ matrix) → converted to top-K index lists
//
// Input: raw text file (one document, like wikitext-2 test split)
// Output: SK3F binary file with Q, K, and top-K indices per chunk per layer
//
// Usage:
//   sketch-extract --model model.gguf --data wiki.test.raw --output targets.sk3f
//                  --attn-topk-global 256 --ctx-size 2048

#include "llama.h"
#include "common.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <climits>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>
#include <cfloat>
#include <cinttypes>

// SK3F file format magic and version.
//
// v1 (legacy):
//   Per layer per chunk, stores q[hk,nh,T] + k[hk,nhkv,T] + indices[T,nh,K] (int16,
//   padded with -1). Trainer uses BCE on binary "is position in oracle top-K?" labels.
//
// v2 (current):
//   Replaces the index tensor with the FULL scaled+masked Q·K scores —
//   stored as F16 [n_tok, nh, n_tok] per layer per chunk. Trainer can do
//   direct score regression (MSE/KL) instead of binary classification, which
//   gives much richer gradients per-position. Masked (future/pad) positions
//   are stored as -INF F16 (i.e., the half value that decodes to -inf).
static constexpr uint32_t SK3F_MAGIC   = 0x534B3346; // "SK3F"
static constexpr uint32_t SK3F_VERSION = 2;

static constexpr int MAX_GLOBAL_LAYERS = 16;

// ---------------------------------------------------------------------------
// CLI parameters
// ---------------------------------------------------------------------------

struct extract_params {
    std::string model_path;
    std::string data_path;      // raw text file
    std::string output_path;    // .sk3f output

    int32_t n_ctx          = 2048;
    int32_t attn_topk      = 256;   // oracle top-K value
    int32_t n_gpu_layers   = 0;     // GPU layers to offload (0 = CPU only)
    int32_t max_chunks     = 0;     // 0 = all chunks
};

static void print_usage(const char * argv0) {
    fprintf(stderr, "Sketch attention target extraction tool\n\n");
    fprintf(stderr, "Usage: %s [options]\n\n", argv0);
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  --model PATH           path to model GGUF (required)\n");
    fprintf(stderr, "  --data PATH            path to raw text file (required)\n");
    fprintf(stderr, "  --output PATH          path for output .sk3f file (required)\n");
    fprintf(stderr, "  --ctx-size N           context size (default: 2048)\n");
    fprintf(stderr, "  --attn-topk-global N   oracle top-K value (default: 256)\n");
    fprintf(stderr, "  --n-gpu-layers N       GPU layers to offload (default: 0)\n");
    fprintf(stderr, "  --max-chunks N         max chunks to process, 0=all (default: 0)\n");
}

static bool parse_args(int argc, char ** argv, extract_params & params) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return false;
        }

        if (arg == "--model" && i + 1 < argc) {
            params.model_path = argv[++i];
        } else if (arg == "--data" && i + 1 < argc) {
            params.data_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            params.output_path = argv[++i];
        } else if (arg == "--ctx-size" && i + 1 < argc) {
            params.n_ctx = std::atoi(argv[++i]);
        } else if (arg == "--attn-topk-global" && i + 1 < argc) {
            params.attn_topk = std::atoi(argv[++i]);
        } else if (arg == "--n-gpu-layers" && i + 1 < argc) {
            params.n_gpu_layers = std::atoi(argv[++i]);
        } else if (arg == "--max-chunks" && i + 1 < argc) {
            params.max_chunks = std::atoi(argv[++i]);
        } else {
            fprintf(stderr, "error: unknown argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return false;
        }
    }

    if (params.model_path.empty() || params.data_path.empty() || params.output_path.empty()) {
        fprintf(stderr, "error: --model, --data, and --output are required\n");
        return false;
    }

    return true;
}

// ---------------------------------------------------------------------------
// Eval callback capture state
// ---------------------------------------------------------------------------

struct capture_state {
    // Which global layer indices to capture
    int global_layers[MAX_GLOBAL_LAYERS];
    int n_global_layers = 0;

    // Q-only layer tracking: layers without own KV share K from a source layer
    bool layer_has_kv[MAX_GLOBAL_LAYERS] = {};  // true if layer has own KV projections
    int  k_source[MAX_GLOBAL_LAYERS]     = {};  // index into global_layers for K data source

    // Model dimensions
    int n_head       = 0;
    int n_head_kv    = 0;
    int n_embd_head_k = 0;

    // Per-layer captured data (indexed by position in global_layers array)
    struct layer_data {
        std::vector<float> q;     // [n_embd_head_k * n_head * n_tokens]
        std::vector<float> k;     // [n_embd_head_k * n_head_kv * n_tokens]
        std::vector<float> kq;    // [n_kv * n_head * n_tokens] — raw masked KQ
        int64_t n_tokens = 0;
        int64_t n_kv     = 0;
        bool has_q  = false;
        bool has_k  = false;
        bool has_kq = false;
    };

    layer_data layers[MAX_GLOBAL_LAYERS];

    void reset() {
        for (int i = 0; i < n_global_layers; i++) {
            layers[i].q.clear();
            layers[i].k.clear();
            layers[i].kq.clear();
            layers[i].has_q = layers[i].has_k = layers[i].has_kq = false;
            layers[i].n_tokens = 0;
            layers[i].n_kv = 0;
        }
    }

    // Find index in global_layers array, returns -1 if not found
    int find_layer(int il) const {
        for (int i = 0; i < n_global_layers; i++) {
            if (global_layers[i] == il) return i;
        }
        return -1;
    }
};

// Parse layer index from tensor name like "Qcur_pos-5".
// Matches exactly "prefix-N" where N is a number, rejecting suffixed
// names like "Qcur_pos-5 (view)" or "Qcur_pos-5 (view) (permuted)".
static int parse_layer_id(const char * name, const char * prefix) {
    size_t plen = strlen(prefix);
    if (strncmp(name, prefix, plen) != 0) return -1;
    if (name[plen] != '-') return -1;
    const char * numstart = name + plen + 1;
    char * end = nullptr;
    long val = strtol(numstart, &end, 10);
    if (end == numstart) return -1; // no digits
    if (*end != '\0') return -1;    // trailing chars (view, permuted, etc.)
    return (int)val;
}

static bool eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * state = (capture_state *)user_data;
    const char * name = ggml_get_name(t);
    if (!name) return false;

    // Match tensor names: "Qcur_pos-{il}", "Kcur_pos-{il}", "kq_topk_masked-{il}"
    int il = -1;
    enum { NONE, Q, K, KQ } kind = NONE;

    il = parse_layer_id(name, "Qcur_pos");
    if (il >= 0) { kind = Q; }

    if (kind == NONE) {
        il = parse_layer_id(name, "Kcur_pos");
        if (il >= 0) { kind = K; }
    }

    if (kind == NONE) {
        // v2: capture the FULL scaled+masked Q·K matrix (pre top-K mask).
        // This has finite scores for valid positions and -INF for
        // causally-masked positions — exactly the supervision signal the
        // sketch needs to regress against.
        il = parse_layer_id(name, "kq_masked_for_topk");
        if (il >= 0) { kind = KQ; }
    }

    if (kind == NONE) return false;

    // Check if this is a global layer we care about
    int li = state->find_layer(il);
    if (li < 0) return false;

    if (ask) return true; // yes, we want this tensor's data

    // Copy tensor data to host
    auto & ld = state->layers[li];
    const int64_t n_bytes = ggml_nbytes(t);

    switch (kind) {
        case Q: {
            ld.n_tokens = t->ne[2]; // [n_embd_head_k, n_head, n_tokens]
            ld.q.resize(n_bytes / sizeof(float));
            ggml_backend_tensor_get(t, ld.q.data(), 0, n_bytes);
            ld.has_q = true;
            break;
        }
        case K: {
            ld.k.resize(n_bytes / sizeof(float));
            ggml_backend_tensor_get(t, ld.k.data(), 0, n_bytes);
            ld.has_k = true;
            break;
        }
        case KQ: {
            // kq shape: [n_kv, n_tokens, n_head, 1] from ggml_mul_mat
            // After scale+mask+topk: same shape
            ld.n_kv = t->ne[0];
            ld.kq.resize(n_bytes / sizeof(float));
            ggml_backend_tensor_get(t, ld.kq.data(), 0, n_bytes);
            ld.has_kq = true;
            break;
        }
        default:
            break;
    }

    return true;
}

// Convert F32 KQ matrix to F16 for storage. Saturates -INF to the half -inf.
// kq layout: [n_kv, n_tokens, n_head] row-major (n_kv varies fastest).
// Returned buffer is the same layout, F16 elements.
static std::vector<ggml_fp16_t> kq_f32_to_f16(
        const float * kq, int64_t n_kv, int64_t n_tokens, int64_t n_head) {
    const int64_t n = n_kv * n_tokens * n_head;
    std::vector<ggml_fp16_t> out((size_t)n);
    for (int64_t i = 0; i < n; i++) {
        float v = kq[i];
        // Clamp finite underflow to the representable F16 range; -INF and
        // +INF pass through ggml_fp32_to_fp16 correctly.
        if (v != v) v = 0.0f;                          // NaN → 0 (shouldn't happen)
        else if (v > 0 && v > 65504.0f)  v = 65504.0f; // saturate max normal
        else if (v < 0 && v < -1e30f && !std::isinf(v)) v = -65504.0f;
        out[(size_t)i] = ggml_fp32_to_fp16(v);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    extract_params params;
    if (!parse_args(argc, argv, params)) {
        return 1;
    }

    // Load model
    fprintf(stderr, "Loading model from '%s'...\n", params.model_path.c_str());

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = params.n_gpu_layers;

    llama_model * model = llama_model_load_from_file(params.model_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "error: failed to load model\n");
        return 1;
    }

    const int n_layers = llama_model_n_layer(model);
    const int n_embd   = llama_model_n_embd(model);
    (void)n_embd;

    // Determine global layer indices by checking which layers are NOT SWA.
    // We use the hparams accessible through the model.
    // For Gemma-4 E4B: layers 5, 11, 17, 23, 29, 35, 41 are global.
    capture_state state;
    state.n_head        = llama_model_n_head(model);
    state.n_head_kv     = llama_model_n_head_kv(model);
    state.n_embd_head_k = llama_model_n_embd_head_k(model);

    fprintf(stderr, "Model: %d layers, n_head=%d, n_head_kv=%d, n_embd_head_k=%d\n",
        n_layers, state.n_head, state.n_head_kv, state.n_embd_head_k);

    // Identify ALL global (non-SWA) layers, including Q-only layers that
    // reuse KV from earlier layers. Q-only layers capture Q normally but
    // get K data from their source (last full-KV global) layer.
    for (int il = 0; il < n_layers && state.n_global_layers < MAX_GLOBAL_LAYERS; il++) {
        if (!llama_model_is_swa(model, il)) {
            int idx = state.n_global_layers++;
            state.global_layers[idx] = il;
            state.layer_has_kv[idx]  = llama_model_has_kv(model, il);
        }
    }

    // Compute K source for each layer: Q-only layers use K from the last full-KV layer
    {
        int last_kv_idx = -1;
        for (int i = 0; i < state.n_global_layers; i++) {
            if (state.layer_has_kv[i]) {
                last_kv_idx = i;
            }
            state.k_source[i] = state.layer_has_kv[i] ? i : last_kv_idx;
        }
    }

    fprintf(stderr, "Global layers (%d): [", state.n_global_layers);
    for (int i = 0; i < state.n_global_layers; i++) {
        fprintf(stderr, "%s%d%s", i ? ", " : "", state.global_layers[i],
                state.layer_has_kv[i] ? "" : "(Q-only)");
    }
    fprintf(stderr, "]\n");

    if (state.n_global_layers == 0) {
        fprintf(stderr, "error: no global layers found\n");
        llama_model_free(model);
        return 1;
    }

    // Create context with oracle top-K enabled
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = params.n_ctx;
    cparams.n_batch         = params.n_ctx; // process full context in one batch
    cparams.n_ubatch        = params.n_ctx; // ensure single micro-batch (no splitting)
    cparams.attn_topk_global = params.attn_topk;
    cparams.flash_attn_type  = LLAMA_FLASH_ATTN_TYPE_DISABLED; // top-K forces explicit path anyway

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "error: failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    // Install eval callback
    llama_set_eval_callback(ctx, eval_callback, &state);

    // Read input text
    fprintf(stderr, "Reading data from '%s'...\n", params.data_path.c_str());
    std::string text;
    {
        std::ifstream fin(params.data_path);
        if (!fin.is_open()) {
            fprintf(stderr, "error: cannot open data file\n");
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
        text.assign(std::istreambuf_iterator<char>(fin), std::istreambuf_iterator<char>());
    }
    fprintf(stderr, "Text size: %zu bytes\n", text.size());

    // Tokenize
    const llama_vocab * vocab = llama_model_get_vocab(model);
    auto all_tokens = common_tokenize(vocab, text, true, true);
    fprintf(stderr, "Total tokens: %zu\n", all_tokens.size());

    const int n_ctx = params.n_ctx;
    const int K     = params.attn_topk;
    int n_chunks = (int)(all_tokens.size() / n_ctx);
    if (params.max_chunks > 0 && n_chunks > params.max_chunks) {
        n_chunks = params.max_chunks;
    }

    fprintf(stderr, "Chunks: %d (n_ctx=%d, K=%d)\n", n_chunks, n_ctx, K);

    if (n_chunks == 0) {
        fprintf(stderr, "error: not enough tokens for a single chunk\n");
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    // Open output file and write header
    FILE * fout = fopen(params.output_path.c_str(), "wb");
    if (!fout) {
        fprintf(stderr, "error: cannot open output file '%s'\n", params.output_path.c_str());
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    // Header
    {
        uint32_t magic   = SK3F_MAGIC;
        uint32_t version = SK3F_VERSION;
        uint32_t ctx_sz  = (uint32_t)n_ctx;
        uint32_t topk    = (uint32_t)K;
        uint32_t n_gl    = (uint32_t)state.n_global_layers;
        uint32_t nh      = (uint32_t)state.n_head;
        uint32_t nhkv    = (uint32_t)state.n_head_kv;
        uint32_t hk      = (uint32_t)state.n_embd_head_k;

        fwrite(&magic,   4, 1, fout);
        fwrite(&version, 4, 1, fout);
        fwrite(&ctx_sz,  4, 1, fout);
        fwrite(&topk,    4, 1, fout);
        fwrite(&n_gl,    4, 1, fout);
        fwrite(&nh,      4, 1, fout);
        fwrite(&nhkv,    4, 1, fout);
        fwrite(&hk,      4, 1, fout);

        // Global layer IDs
        for (int i = 0; i < state.n_global_layers; i++) {
            int32_t lid = state.global_layers[i];
            fwrite(&lid, 4, 1, fout);
        }

        // Number of chunks (placeholder, rewrite at end)
        uint32_t n_chunks_u32 = 0;
        fwrite(&n_chunks_u32, 4, 1, fout);
    }

    const size_t header_size = 4*8 + 4*state.n_global_layers + 4; // magic..hk + layer_ids + n_chunks
    const size_t n_chunks_offset = header_size - 4;

    // Process chunks
    int64_t t_start = ggml_time_us();
    int chunks_done = 0;

    for (int chunk = 0; chunk < n_chunks; chunk++) {
        state.reset();

        // Clear KV cache
        llama_memory_clear(llama_get_memory(ctx), true);

        // Prepare batch: full context window
        llama_batch batch = llama_batch_get_one(
            &all_tokens[chunk * n_ctx], n_ctx);

        int ret = llama_decode(ctx, batch);
        if (ret != 0) {
            fprintf(stderr, "\nerror: decode failed at chunk %d (ret=%d)\n", chunk, ret);
            break;
        }

        // Verify all captures succeeded
        // Q-only layers don't emit Kcur_pos, so has_k will be false — that's OK,
        // we'll copy K from the source layer during writing.
        bool ok = true;
        for (int i = 0; i < state.n_global_layers; i++) {
            auto & ld = state.layers[i];
            const bool needs_k = state.layer_has_kv[i];
            if (!ld.has_q || (needs_k && !ld.has_k) || !ld.has_kq) {
                fprintf(stderr, "\nerror: missing capture for layer %d (q=%d k=%d kq=%d, has_kv=%d)\n",
                    state.global_layers[i], ld.has_q, ld.has_k, ld.has_kq, needs_k);
                ok = false;
                break;
            }
            // Also verify K source exists for Q-only layers
            if (!needs_k && state.k_source[i] >= 0 && !state.layers[state.k_source[i]].has_k) {
                fprintf(stderr, "\nerror: K source layer %d not captured for Q-only layer %d\n",
                    state.global_layers[state.k_source[i]], state.global_layers[i]);
                ok = false;
                break;
            }
        }
        if (!ok) break;

        // Write chunk data
        uint32_t n_tok = (uint32_t)state.layers[0].n_tokens;
        fwrite(&n_tok, 4, 1, fout);

        for (int i = 0; i < state.n_global_layers; i++) {
            auto & ld = state.layers[i];

            // Q data: float[n_embd_head_k * n_head * n_tokens]
            fwrite(ld.q.data(), sizeof(float), ld.q.size(), fout);

            // K data: float[n_embd_head_k * n_head_kv * n_tokens]
            // Q-only layers use K from their source (last full-KV) layer
            if (state.layer_has_kv[i]) {
                fwrite(ld.k.data(), sizeof(float), ld.k.size(), fout);
            } else {
                auto & kd = state.layers[state.k_source[i]];
                fwrite(kd.k.data(), sizeof(float), kd.k.size(), fout);
            }

            // v2: write the full scaled+masked KQ scores in F16.
            // Shape: [n_kv, n_tokens, n_head] (n_kv == n_tokens for a full chunk).
            auto kq_f16 = kq_f32_to_f16(
                ld.kq.data(), ld.n_kv, ld.n_tokens, state.n_head);
            fwrite(kq_f16.data(), sizeof(ggml_fp16_t), kq_f16.size(), fout);
        }

        chunks_done++;

        // Checkpoint n_chunks into the header after every chunk and fflush —
        // HIP drivers occasionally crash mid-extraction (unspecified launch
        // failure etc.), and without a running checkpoint we'd lose the whole
        // run. With this, the partial file is always a valid .sk3f.
        {
            long save_pos = ftell(fout);
            fseek(fout, (long)n_chunks_offset, SEEK_SET);
            uint32_t n_done_so_far = (uint32_t)chunks_done;
            fwrite(&n_done_so_far, 4, 1, fout);
            fseek(fout, save_pos, SEEK_SET);
            fflush(fout);
        }

        // Progress
        int64_t t_now = ggml_time_us();
        double elapsed = (t_now - t_start) / 1e6;
        double chunk_per_sec = (chunk + 1) / std::max(elapsed, 1e-9);
        double eta = (n_chunks - chunk - 1) / std::max(chunk_per_sec, 1e-9);
        fprintf(stderr, "\r[%d/%d] %.1f chunks/s, %.0fs elapsed, ETA %.0fs",
            chunk + 1, n_chunks, chunk_per_sec, elapsed, eta);
    }
    fprintf(stderr, "\n");

    // Rewrite chunk count
    fseek(fout, (long)n_chunks_offset, SEEK_SET);
    uint32_t n_done = (uint32_t)chunks_done;
    fwrite(&n_done, 4, 1, fout);
    fclose(fout);

    // Compute file stats
    int q_per_layer  = state.n_embd_head_k * state.n_head * n_ctx;
    int k_per_layer  = state.n_embd_head_k * state.n_head_kv * n_ctx;
    int kq_per_layer = n_ctx * state.n_head * n_ctx;  // v2: full matrix [n_kv=n_ctx, n_tok, n_head]
    size_t chunk_bytes = 4 + state.n_global_layers * (
        q_per_layer * sizeof(float) +
        k_per_layer * sizeof(float) +
        kq_per_layer * sizeof(ggml_fp16_t));

    int64_t t_end = ggml_time_us();
    double total_time = (t_end - t_start) / 1e6;

    fprintf(stderr, "\nDone!\n");
    fprintf(stderr, "  Chunks extracted: %d / %d\n", chunks_done, n_chunks);
    fprintf(stderr, "  Output file:      %s\n", params.output_path.c_str());
    fprintf(stderr, "  File size:        %.1f MB\n",
        (header_size + chunks_done * chunk_bytes) / 1e6);
    fprintf(stderr, "  Per chunk:        %.1f MB (Q=%.1f K=%.1f kq_f16=%.1f per layer)\n",
        chunk_bytes / 1e6,
        q_per_layer * sizeof(float) / 1e6,
        k_per_layer * sizeof(float) / 1e6,
        kq_per_layer * sizeof(ggml_fp16_t) / 1e6);
    fprintf(stderr, "  Global layers:    %d\n", state.n_global_layers);
    fprintf(stderr, "  Time:             %.1fs (%.2f chunks/s)\n",
        total_time, chunks_done / std::max(total_time, 1e-9));

    llama_free(ctx);
    llama_model_free(model);

    return 0;
}
