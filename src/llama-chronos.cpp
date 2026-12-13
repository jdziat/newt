// Llama Chronos-2 Inference Engine
// Phase 2 Task 1: GGUF load + hparam read + tensor binding
// Phase 2 Task 2: Host preprocessing + dump infrastructure

#include "llama-chronos-internal.h"  // chronos_ctx, chronos_block, preproc_dims
#include "llama-chronos-quantile.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static struct ggml_tensor * ctx_get(chronos_ctx * ctx, const char * name) {
    auto it = ctx->tensors.find(name);
    return (it != ctx->tensors.end()) ? it->second : nullptr;
}

// ---------------------------------------------------------------------------
// ggml graph helpers (Tasks 3–10)
// ---------------------------------------------------------------------------

struct chronos_resblock_weights {
    struct ggml_tensor * hidden_w;
    struct ggml_tensor * hidden_b;
    struct ggml_tensor * output_w;
    struct ggml_tensor * output_b;
    struct ggml_tensor * residual_w;
    struct ggml_tensor * residual_b;
};

// All Chronos-2 matmuls request GGML_PREC_F32. The precision hint is a no-op on
// CPU/Vulkan/ROCm, but on CUDA the default F32 GEMM paths run TF32 tensor cores
// (~10-bit mantissa); the accumulated drift is tolerable for inference yet
// corrupts fine-tuning gradients (~10% rel error at the earliest layers →
// holdout quality DEGRADES). ggml_compute_backward propagates this hint to the
// backward matmuls/out_prods. Model is 120M params — the sgemm cost is noise.
static struct ggml_tensor * chronos_mul_mat(
        struct ggml_context * gctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    struct ggml_tensor * t = ggml_mul_mat(gctx, a, b);
    ggml_mul_mat_set_prec(t, GGML_PREC_F32);
    return t;
}

// RMSNorm: y = (x / rms(x, eps)) * w
// eps is taken from hp.layer_norm_epsilon (default 1e-6); always pass hp.layer_norm_epsilon.
static struct ggml_tensor * chronos_rmsnorm(
        struct ggml_context * gctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * w,
        float                 eps)
{
    return ggml_mul(gctx, ggml_rms_norm(gctx, x, eps), w);
}

// ResidualBlock (no layer norm): out = relu(x@Wh+bh)@Wo+bo + x@Wr+br
static struct ggml_tensor * chronos_resblock(
        struct ggml_context                   * gctx,
        struct ggml_tensor                    * x,
        const struct chronos_resblock_weights & rb)
{
    struct ggml_tensor * hid = ggml_relu(gctx,
        ggml_add(gctx, chronos_mul_mat(gctx, rb.hidden_w, x), rb.hidden_b));
    struct ggml_tensor * out = ggml_add(gctx,
        chronos_mul_mat(gctx, rb.output_w, hid), rb.output_b);
    struct ggml_tensor * res = ggml_add(gctx,
        chronos_mul_mat(gctx, rb.residual_w, x), rb.residual_b);
    return ggml_add(gctx, out, res);
}

// ---------------------------------------------------------------------------
// Encoder block helper (Tasks 7+8)
// Builds the three sub-layers for one transformer block and returns the three
// post-residual hidden states so the caller can name / mark_output / download
// each stage independently for parity dumping.
// ---------------------------------------------------------------------------

struct chronos_encoder_block_out {
    struct ggml_tensor * h_time;   // h after TimeSelfAttention residual
    struct ggml_tensor * h_group;  // h after GroupSelfAttention residual
    struct ggml_tensor * h_ffn;    // h after FeedForward residual
};

// Build one encoder block.  `h` is the incoming hidden state [d_model, L, B].
// Returns three tensors: h_time, h_group, h_ffn (h_ffn is the new `h`).
// All RoPE/mask/cont rules from Tasks 5–6 apply identically for every layer.
static chronos_encoder_block_out chronos_build_encoder_block(
        struct ggml_context    * gctx,
        struct ggml_tensor     * h,
        const chronos_block    & blk,         // layers[i] — caller must index correctly
        struct ggml_tensor     * l_pos,        // [L] int32 — same leaf reused every layer
        struct ggml_tensor     * l_time_mask,  // [L,L,1,B] additive key-pad mask
        struct ggml_tensor     * l_group_mask, // [B,B,1,L] additive group mask
        int64_t                  L,
        int64_t                  B,
        const chronos_hparams  & hp)
{
    const int64_t d_kv = (int64_t)hp.d_kv;       // 64
    const int64_t n_h  = (int64_t)hp.n_heads;     // 12
    const int64_t d_m  = (int64_t)hp.d_model;     // 768
    const int64_t d_ff = (int64_t)hp.d_ff;        // 3072  (used implicitly via ffn_wi shape)
    (void)d_ff;  // shape is inferred from the weight tensor

    // ---- A) TimeSelfAttention (RoPE, scale=1.0, key-pad mask, residual) ----
    {
        struct ggml_tensor * n0 = chronos_rmsnorm(gctx, h, blk.time_attn_norm, hp.layer_norm_epsilon);

        // Q, K, V (bias-free): [d_m, L, B] → mul_mat → reshape [d_kv, n_h, L, B]
        struct ggml_tensor * Q = ggml_reshape_4d(gctx,
            chronos_mul_mat(gctx, blk.time_attn_q, n0), d_kv, n_h, L, B);
        struct ggml_tensor * K = ggml_reshape_4d(gctx,
            chronos_mul_mat(gctx, blk.time_attn_k, n0), d_kv, n_h, L, B);
        struct ggml_tensor * V = ggml_reshape_4d(gctx,
            chronos_mul_mat(gctx, blk.time_attn_v, n0), d_kv, n_h, L, B);

        // RoPE NeoX on Q and K (not V): n_dims=d_kv, theta=rope_theta, scale=1.0
        Q = ggml_rope_ext(gctx, Q, l_pos, nullptr,
            (int)d_kv, GGML_ROPE_TYPE_NEOX,
            /*n_ctx_orig*/0, /*freq_base*/hp.rope_theta,
            /*freq_scale*/1.0f, /*ext_factor*/0.0f,
            /*attn_factor*/1.0f, /*beta_fast*/32.0f, /*beta_slow*/1.0f);
        K = ggml_rope_ext(gctx, K, l_pos, nullptr,
            (int)d_kv, GGML_ROPE_TYPE_NEOX,
            0, hp.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

        // Permute Q,K: [d_kv,n_h,L,B] → [d_kv,L,n_h,B]  (cont MANDATORY: ne==1 hides bug at B=1)
        Q = ggml_cont(gctx, ggml_permute(gctx, Q, 0, 2, 1, 3));
        K = ggml_cont(gctx, ggml_permute(gctx, K, 0, 2, 1, 3));
        V = ggml_permute(gctx, V, 0, 2, 1, 3);  // view only; cont before transpose below

        // Attention: [L_kv, L_q, n_h, B], softmax scale=1.0 (NO 1/sqrt(d))
        struct ggml_tensor * att = ggml_soft_max_ext(gctx,
            chronos_mul_mat(gctx, K, Q), l_time_mask, 1.0f, 0.0f);

        // Weighted sum: V^T * att → [d_kv, L_q, n_h, B]
        struct ggml_tensor * x = chronos_mul_mat(gctx,
            ggml_cont(gctx, ggml_transpose(gctx, V)), att);

        // Permute back: [d_kv,L_q,n_h,B] → [d_kv,n_h,L,B]  (cont MANDATORY before reshape)
        x = ggml_cont(gctx, ggml_permute(gctx, x, 0, 2, 1, 3));

        // Output projection: reshape [d_kv,n_h,L,B]→[d_m,L,B] then mul_mat
        x = chronos_mul_mat(gctx, blk.time_attn_o,
            ggml_reshape_3d(gctx, x, d_m, L, B));

        h = ggml_add(gctx, x, h);  // residual
    }
    struct ggml_tensor * h_time = h;

    // ---- B) GroupSelfAttention (NO RoPE, across B axis, scale=1.0, residual) ----
    {
        struct ggml_tensor * n0 = chronos_rmsnorm(gctx, h, blk.group_attn_norm, hp.layer_norm_epsilon);

        struct ggml_tensor * Q = ggml_reshape_4d(gctx,
            chronos_mul_mat(gctx, blk.group_attn_q, n0), d_kv, n_h, L, B);
        struct ggml_tensor * K = ggml_reshape_4d(gctx,
            chronos_mul_mat(gctx, blk.group_attn_k, n0), d_kv, n_h, L, B);
        struct ggml_tensor * V = ggml_reshape_4d(gctx,
            chronos_mul_mat(gctx, blk.group_attn_v, n0), d_kv, n_h, L, B);

        // NO RoPE — group attention is orderless across the series axis.

        // Forward permute: [d_kv,n_h,L,B] → [d_kv,B,n_h,L]  via axes (0,2,3,1)
        // permute(0,2,3,1): axis0→pos0(d_kv), axis1→pos2(n_h), axis2→pos3(L), axis3→pos1(B)
        Q = ggml_cont(gctx, ggml_permute(gctx, Q, 0, 2, 3, 1));
        K = ggml_cont(gctx, ggml_permute(gctx, K, 0, 2, 3, 1));
        V = ggml_permute(gctx, V, 0, 2, 3, 1);  // view only; cont before transpose below

        // Attention across B: [B_kv, B_q, n_h, L], scale=1.0
        struct ggml_tensor * att = ggml_soft_max_ext(gctx,
            chronos_mul_mat(gctx, K, Q), l_group_mask, 1.0f, 0.0f);

        // Weighted sum: [d_kv, B_q, n_h, L]
        struct ggml_tensor * xg = chronos_mul_mat(gctx,
            ggml_cont(gctx, ggml_transpose(gctx, V)), att);

        // Back permute: [d_kv,B,n_h,L] → [d_kv,n_h,L,B]  via axes (0,3,1,2)
        // permute(0,3,1,2): axis0→pos0(d_kv), axis1→pos3(B), axis2→pos1(n_h), axis3→pos2(L)
        // cont MANDATORY before the reshape that follows
        xg = ggml_cont(gctx, ggml_permute(gctx, xg, 0, 3, 1, 2));

        xg = chronos_mul_mat(gctx, blk.group_attn_o,
            ggml_reshape_3d(gctx, xg, d_m, L, B));

        h = ggml_add(gctx, xg, h);  // residual
    }
    struct ggml_tensor * h_group = h;

    // ---- C) FeedForward (RMSNorm → wi 768→3072 → ReLU → wo 3072→768 → residual) ----
    {
        struct ggml_tensor * nf = chronos_rmsnorm(gctx, h, blk.ffn_norm, hp.layer_norm_epsilon);
        h = ggml_add(gctx,
            chronos_mul_mat(gctx, blk.ffn_wo,
                ggml_relu(gctx, chronos_mul_mat(gctx, blk.ffn_wi, nf))),
            h);  // residual
    }
    struct ggml_tensor * h_ffn = h;

    return {h_time, h_group, h_ffn};
}

// ---------------------------------------------------------------------------
// Backend resolver (T1)
// ---------------------------------------------------------------------------

// Case-insensitive ASCII comparison (for backend name matching).
static bool backend_name_eq(const char * a, const char * b) {
    for (; *a && *b; ++a, ++b) {
        char ca = (*a >= 'A' && *a <= 'Z') ? (char)(*a | 32) : *a;
        char cb = (*b >= 'A' && *b <= 'Z') ? (char)(*b | 32) : *b;
        if (ca != cb) { return false; }
    }
    return *a == '\0' && *b == '\0';
}

// Resolve a backend string to a ggml_backend_t.
//   NULL / "auto" -> ggml_backend_init_best()  (GPU -> iGPU -> CPU fallback)
//   "cpu"         -> ggml_backend_init_by_type(CPU, NULL)
//   named GPU     -> walk dev list, match reg name case-insensitively, init via dev_init
//   no match      -> log error listing available backends, return NULL (HARD-FAIL)
static ggml_backend_t chronos_resolve_backend(const char * backend) {
    if (!backend || backend_name_eq(backend, "auto")) {
        return ggml_backend_init_best();
    }
    if (backend_name_eq(backend, "cpu")) {
        return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    }
    // Named GPU backend: walk device registry for a case-insensitive reg name match.
    const size_t n_devs = ggml_backend_dev_count();
    for (size_t i = 0; i < n_devs; ++i) {
        ggml_backend_dev_t  dev = ggml_backend_dev_get(i);
        ggml_backend_reg_t  reg = ggml_backend_dev_backend_reg(dev);
        const char        * reg_name = ggml_backend_reg_name(reg);
        if (backend_name_eq(backend, reg_name)) {
            return ggml_backend_dev_init(dev, NULL);
        }
    }
    // HARD-FAIL: never silently downgrade a parity run to CPU.
    fprintf(stderr, "chronos_resolve_backend: no backend matching '%s'. Available:\n", backend);
    for (size_t i = 0; i < n_devs; ++i) {
        ggml_backend_dev_t  dev = ggml_backend_dev_get(i);
        ggml_backend_reg_t  reg = ggml_backend_dev_backend_reg(dev);
        fprintf(stderr, "  %s\n", ggml_backend_reg_name(reg));
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

chronos_ctx * llama_chronos_load_dev(const char * gguf_path, const char * backend) {
    if (!gguf_path) {
        fprintf(stderr, "%s: gguf_path is NULL\n", __func__);
        return nullptr;
    }

    fprintf(stderr, "%s: loading Chronos-2 from '%s'\n", __func__, gguf_path);

    // ------------------------------------------------------------------
    // 1. Open GGUF — metadata-only pass
    // ------------------------------------------------------------------
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta,
    };

    struct gguf_context * ctx_gguf = gguf_init_from_file(gguf_path, gguf_params);
    if (!ctx_gguf) {
        fprintf(stderr, "%s: failed to open GGUF '%s'\n", __func__, gguf_path);
        return nullptr;
    }

    const int n_tensors_gguf = gguf_get_n_tensors(ctx_gguf);
    fprintf(stderr, "%s: GGUF contains %d tensors\n", __func__, n_tensors_gguf);

    // ------------------------------------------------------------------
    // 2. Read hparams from metadata
    // ------------------------------------------------------------------
    chronos_hparams hp = {};

    auto read_u32 = [&](const char * key, int32_t def) -> int32_t {
        int idx = gguf_find_key(ctx_gguf, key);
        return (idx >= 0) ? (int32_t)gguf_get_val_u32(ctx_gguf, idx) : def;
    };
    auto read_f32 = [&](const char * key, float def) -> float {
        int idx = gguf_find_key(ctx_gguf, key);
        return (idx >= 0) ? gguf_get_val_f32(ctx_gguf, idx) : def;
    };
    auto read_bool = [&](const char * key, bool def) -> bool {
        int idx = gguf_find_key(ctx_gguf, key);
        return (idx >= 0) ? (bool)gguf_get_val_bool(ctx_gguf, idx) : def;
    };

    hp.d_model             = read_u32("chronos.d_model",             768);
    hp.n_layers            = read_u32("chronos.block_count",         12);
    hp.n_heads             = read_u32("chronos.head_count",          12);
    hp.d_kv                = read_u32("chronos.d_kv",                64);
    hp.d_ff                = read_u32("chronos.d_ff",                3072);
    hp.input_patch_size    = read_u32("chronos.input_patch_size",    16);
    hp.input_patch_stride  = read_u32("chronos.input_patch_stride",  16);
    hp.output_patch_size   = read_u32("chronos.output_patch_size",   16);
    hp.max_output_patches  = read_u32("chronos.max_output_patches",  64);
    hp.context_length      = read_u32("chronos.context_length",      8192);
    hp.time_encoding_scale = read_u32("chronos.time_encoding_scale", 8192);
    hp.num_quantiles       = read_u32("chronos.num_quantiles",       21);

    if (hp.num_quantiles < 1 || hp.num_quantiles > CHRONOS_MAX_QUANTILES) {
        fprintf(stderr, "%s: num_quantiles=%d is out of range [1, %d]\n",
                __func__, hp.num_quantiles, CHRONOS_MAX_QUANTILES);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        return nullptr;
    }

    hp.layer_norm_epsilon  = read_f32("chronos.layer_norm_epsilon",  1e-6f);
    hp.instance_norm_eps   = read_f32("chronos.instance_norm_eps",   1e-5f);
    hp.rope_theta          = read_f32("chronos.rope_theta",          10000.0f);
    hp.use_arcsinh         = read_bool("chronos.use_arcsinh",        true);
    hp.use_reg_token       = read_bool("chronos.use_reg_token",      true);
    hp.reg_token_id        = read_u32("chronos.reg_token_id",        1);

    // quantiles array — required; length must match num_quantiles exactly
    {
        int idx = gguf_find_key(ctx_gguf, "chronos.quantiles");
        if (idx < 0) {
            fprintf(stderr, "%s: required metadata key 'chronos.quantiles' is missing\n",
                    __func__);
            gguf_free(ctx_gguf);
            ggml_free(ctx_meta);
            return nullptr;
        }
        int n = gguf_get_arr_n(ctx_gguf, idx);
        if (n != hp.num_quantiles) {
            fprintf(stderr, "%s: chronos.quantiles has %d elements but num_quantiles=%d\n",
                    __func__, n, hp.num_quantiles);
            gguf_free(ctx_gguf);
            ggml_free(ctx_meta);
            return nullptr;
        }
        const float * arr = (const float *)gguf_get_arr_data(ctx_gguf, idx);
        for (int i = 0; i < n; i++) {
            hp.quantiles[i] = arr[i];
        }
    }

    if (hp.n_layers > CHRONOS_MAX_LAYERS) {
        fprintf(stderr, "%s: n_layers=%d exceeds CHRONOS_MAX_LAYERS=%d\n",
                __func__, hp.n_layers, CHRONOS_MAX_LAYERS);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        return nullptr;
    }

    // ------------------------------------------------------------------
    // 3. Allocate context
    // ------------------------------------------------------------------
    chronos_ctx * ctx = new chronos_ctx();
    ctx->hparams = hp;

    // Allocate ggml context for weight tensors (metadata tensors only)
    {
        size_t overhead = (size_t)(n_tensors_gguf + 10) * ggml_tensor_overhead();
        struct ggml_init_params init_params = {
            /*.mem_size   = */ overhead,
            /*.mem_buffer = */ nullptr,
            /*.no_alloc   = */ true,
        };
        ctx->ctx_weights = ggml_init(init_params);
        if (!ctx->ctx_weights) {
            fprintf(stderr, "%s: failed to allocate ggml context\n", __func__);
            gguf_free(ctx_gguf);
            ggml_free(ctx_meta);
            delete ctx;
            return nullptr;
        }
    }

    // ------------------------------------------------------------------
    // 4. Duplicate all tensors from metadata context → weight context
    //    and build offset map for file reading
    // ------------------------------------------------------------------
    std::map<std::string, size_t> tensor_offsets;
    std::vector<struct ggml_tensor *> tensors_to_load;
    size_t data_offset = gguf_get_data_offset(ctx_gguf);

    for (int i = 0; i < n_tensors_gguf; i++) {
        const char * name   = gguf_get_tensor_name(ctx_gguf, i);
        size_t       offset = data_offset + gguf_get_tensor_offset(ctx_gguf, i);
        tensor_offsets[name] = offset;

        struct ggml_tensor * meta_t = ggml_get_tensor(ctx_meta, name);
        if (meta_t) {
            struct ggml_tensor * data_t = ggml_dup_tensor(ctx->ctx_weights, meta_t);
            ggml_set_name(data_t, name);
            ctx->tensors[name] = data_t;
            tensors_to_load.push_back(data_t);
        }
    }

    // ------------------------------------------------------------------
    // 5. Allocate backend buffer and load weights from file
    // ------------------------------------------------------------------
    ctx->backend = chronos_resolve_backend(backend);
    if (!ctx->backend) {
        fprintf(stderr, "%s: failed to init backend '%s'\n", __func__, backend ? backend : "auto");
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_chronos_free(ctx);
        return nullptr;
    }
    fprintf(stderr, "%s: using backend: %s\n", __func__, ggml_backend_name(ctx->backend));

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx->backend);
    ctx->buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_weights, buft);
    if (!ctx->buffer) {
        fprintf(stderr, "%s: failed to allocate tensor buffer\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_chronos_free(ctx);
        return nullptr;
    }
    ggml_backend_buffer_set_usage(ctx->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // Read tensor data from file
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "%s: failed to open file for reading\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_chronos_free(ctx);
        return nullptr;
    }

    std::vector<uint8_t> read_buf;
    int loaded_count = 0;

    for (auto * tensor : tensors_to_load) {
        auto it = tensor_offsets.find(tensor->name);
        if (it == tensor_offsets.end()) {
            continue;
        }
        size_t offset = it->second;
        size_t nbytes = ggml_nbytes(tensor);

        fin.seekg((std::streamoff)offset, std::ios::beg);
        if (!fin) {
            fprintf(stderr, "%s: failed to seek to tensor '%s' at offset %zu\n",
                    __func__, tensor->name, offset);
            gguf_free(ctx_gguf);
            ggml_free(ctx_meta);
            llama_chronos_free(ctx);
            return nullptr;
        }

        if (ggml_backend_buft_is_host(buft)) {
            fin.read(reinterpret_cast<char *>(tensor->data), (std::streamsize)nbytes);
        } else {
            read_buf.resize(nbytes);
            fin.read(reinterpret_cast<char *>(read_buf.data()), (std::streamsize)nbytes);
            ggml_backend_tensor_set(tensor, read_buf.data(), 0, nbytes);
        }
        if (!fin) {
            fprintf(stderr, "%s: failed to read tensor '%s' at offset %zu (%zu bytes)\n",
                    __func__, tensor->name, offset, nbytes);
            gguf_free(ctx_gguf);
            ggml_free(ctx_meta);
            llama_chronos_free(ctx);
            return nullptr;
        }
        loaded_count++;
    }

    fprintf(stderr, "%s: loaded %d tensors from file\n", __func__, loaded_count);

    // ------------------------------------------------------------------
    // 6. Bind tensors by name — strict (error if any missing)
    // ------------------------------------------------------------------
    int bound = 0;
    bool missing = false;
    std::set<std::string> bound_names;

    const char * fn = __func__;
    auto require = [&](struct ggml_tensor *& dst, const char * name) {
        dst = ctx_get(ctx, name);
        if (!dst) {
            fprintf(stderr, "%s: MISSING tensor '%s'\n", fn, name);
            missing = true;
        } else {
            bound++;
            bound_names.insert(name);
        }
    };

    // reg token embedding
    require(ctx->reg_embd_weight, "reg_embd.weight");

    // input embed
    require(ctx->input_embed_hidden_weight,   "input_embed.hidden.weight");
    require(ctx->input_embed_hidden_bias,     "input_embed.hidden.bias");
    require(ctx->input_embed_output_weight,   "input_embed.output.weight");
    require(ctx->input_embed_output_bias,     "input_embed.output.bias");
    require(ctx->input_embed_residual_weight, "input_embed.residual.weight");
    require(ctx->input_embed_residual_bias,   "input_embed.residual.bias");

    // output embed
    require(ctx->output_embed_hidden_weight,   "output_embed.hidden.weight");
    require(ctx->output_embed_hidden_bias,     "output_embed.hidden.bias");
    require(ctx->output_embed_output_weight,   "output_embed.output.weight");
    require(ctx->output_embed_output_bias,     "output_embed.output.bias");
    require(ctx->output_embed_residual_weight, "output_embed.residual.weight");
    require(ctx->output_embed_residual_bias,   "output_embed.residual.bias");

    // transformer blocks
    char name_buf[128];
    for (int i = 0; i < hp.n_layers; i++) {
        chronos_block & blk = ctx->blocks[i];

#define BIND_BLK(field, suffix) \
        snprintf(name_buf, sizeof(name_buf), "blk.%d." suffix, i); \
        require(blk.field, name_buf);

        BIND_BLK(time_attn_norm,  "time_attn.norm.weight")
        BIND_BLK(time_attn_q,     "time_attn.q.weight")
        BIND_BLK(time_attn_k,     "time_attn.k.weight")
        BIND_BLK(time_attn_v,     "time_attn.v.weight")
        BIND_BLK(time_attn_o,     "time_attn.o.weight")

        BIND_BLK(group_attn_norm, "group_attn.norm.weight")
        BIND_BLK(group_attn_q,    "group_attn.q.weight")
        BIND_BLK(group_attn_k,    "group_attn.k.weight")
        BIND_BLK(group_attn_v,    "group_attn.v.weight")
        BIND_BLK(group_attn_o,    "group_attn.o.weight")

        BIND_BLK(ffn_norm,        "ffn.norm.weight")
        BIND_BLK(ffn_wi,          "ffn.wi.weight")
        BIND_BLK(ffn_wo,          "ffn.wo.weight")

#undef BIND_BLK
    }

    // output norm
    require(ctx->output_norm_weight, "output_norm.weight");

    ctx->tensors_bound = bound;

    // Warn about tensors present in the GGUF but not bound to any model field.
    // This catches future model revisions that add new weight tensors.
    if (n_tensors_gguf > bound) {
        for (auto & kv : ctx->tensors) {
            if (bound_names.find(kv.first) == bound_names.end()) {
                fprintf(stderr, "%s: WARNING: unexpected tensor '%s' (not required by this engine)\n",
                        __func__, kv.first.c_str());
            }
        }
    }

    if (missing) {
        fprintf(stderr, "%s: one or more required tensors are missing — aborting\n", __func__);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        llama_chronos_free(ctx);
        return nullptr;
    }

    fprintf(stderr, "%s: bound %d/170 tensors\n", __func__, bound);
    fprintf(stderr, "%s: d_model=%d n_layers=%d n_heads=%d d_kv=%d d_ff=%d\n",
            __func__, hp.d_model, hp.n_layers, hp.n_heads, hp.d_kv, hp.d_ff);

    // Retain ctx_gguf so the weight saver can reuse it (needed for GGUF array
    // fields such as chronos.quantiles which have no setter in gguf.h).
    ctx->ctx_gguf  = ctx_gguf;
    ctx->gguf_path = gguf_path;   // P3-T3: needed by chronos_gradparity to reload on a different backend
    ggml_free(ctx_meta);

    return ctx;
}

// ---------------------------------------------------------------------------
// Dump infrastructure (reused by all later tasks)
// ---------------------------------------------------------------------------

struct dump_stage {
    std::string key;
    std::string file;                // relative filename within dump_dir
    std::vector<int32_t> shape;      // [ne0, ne1, ne2, ...]  (ggml ne0-fastest)
    std::string dtype;
};

// Write a single f32 stage to disk as little-endian binary.
// Returns false on error.
static bool dump_write_bin(
        const std::string & dump_dir,
        const std::string & filename,
        const float       * data,
        size_t              n_elems)
{
    std::string path = dump_dir + "/" + filename;
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        fprintf(stderr, "dump_write_bin: failed to open '%s' for writing\n", path.c_str());
        return false;
    }
    // Write as little-endian f32.  On any little-endian host (x86, arm) this
    // is a plain bulk write.  We do a byte-by-byte swap only if needed.
    for (size_t i = 0; i < n_elems; i++) {
        float v = data[i];
        uint32_t u;
        memcpy(&u, &v, sizeof(u));
        // write 4 bytes in little-endian order
        unsigned char buf[4] = {
            (unsigned char)(u & 0xFF),
            (unsigned char)((u >> 8)  & 0xFF),
            (unsigned char)((u >> 16) & 0xFF),
            (unsigned char)((u >> 24) & 0xFF),
        };
        ofs.write(reinterpret_cast<const char *>(buf), 4);
    }
    return ofs.good();
}

// Write manifest.json from a list of stages.
static bool dump_write_manifest(
        const std::string            & dump_dir,
        const std::vector<dump_stage>& stages)
{
    std::string path = dump_dir + "/manifest.json";
    std::ofstream ofs(path);
    if (!ofs) {
        fprintf(stderr, "dump_write_manifest: failed to open '%s'\n", path.c_str());
        return false;
    }
    ofs << "{\n  \"stages\": [\n";
    for (size_t i = 0; i < stages.size(); i++) {
        const dump_stage & s = stages[i];
        ofs << "    {\"key\": \"" << s.key << "\", "
            << "\"file\": \"" << s.file << "\", "
            << "\"shape\": [";
        for (size_t j = 0; j < s.shape.size(); j++) {
            if (j) { ofs << ", "; }
            ofs << s.shape[j];
        }
        ofs << "], \"dtype\": \"" << s.dtype << "\"}";
        if (i + 1 < stages.size()) { ofs << ","; }
        ofs << "\n";
    }
    ofs << "  ]\n}\n";
    return ofs.good();
}

// ---------------------------------------------------------------------------
// Host preprocessing helpers (fp64 accumulation for instance-norm)
// ---------------------------------------------------------------------------

static preproc_dims derive_dims(
        const chronos_hparams & hp,
        int                     N,
        int                     horizon,
        int                     ctx_len)
{
    preproc_dims d;
    d.N_eff = std::min(N, ctx_len);  // NOLINT(readability-suspicious-call-argument) — commutative
    int ps  = hp.input_patch_size;
    d.ncp   = (d.N_eff + ps - 1) / ps;
    int ops = hp.output_patch_size;
    int nop_raw = (horizon + ops - 1) / ops;
    d.nop   = std::min(hp.max_output_patches, nop_raw);
    d.L     = d.ncp + 1 + d.nop;   // +1 for REG token
    return d;
}

// Compute instance-norm parameters (fp64 accumulation, population std).
// Sets loc=0, scale=1 when all-NaN; sets scale=eps when scale==0.
static void instance_norm_forward(
        const float * x,
        int           N,
        float         eps,
        double      & out_loc,
        double      & out_scale)
{
    // fp64 accumulation
    double sum = 0.0;
    int    cnt = 0;
    for (int i = 0; i < N; i++) {
        if (!std::isnan(x[i])) {
            sum += (double)x[i];
            cnt++;
        }
    }
    if (cnt == 0) {
        out_loc   = 0.0;
        out_scale = 1.0;
        return;
    }
    double loc = sum / cnt;
    double var = 0.0;
    for (int i = 0; i < N; i++) {
        if (!std::isnan(x[i])) {
            double d = (double)x[i] - loc;
            var += d * d;
        }
    }
    // Population std: divide by #observed (NOT N-1)
    double scale = std::sqrt(var / (double)cnt);
    if (scale == 0.0) {
        scale = (double)eps;   // where-substitution, not scale+eps
    }
    out_loc   = loc;
    out_scale = scale;
}

chronos_ctx * llama_chronos_load(const char * gguf_path) {
    return llama_chronos_load_dev(gguf_path, "cpu");
}

// ---------------------------------------------------------------------------
// chronos_build_forward — shared input builder (T2: host prep + graph).
// The chronos_graph_inputs result struct + this function's declaration now live
// in llama-chronos-internal.h (exported in T6 so the training TU can build
// the same forward graph).  The definition below is unchanged from T2 apart from
// dropping the `static` qualifier.
// ---------------------------------------------------------------------------

// Builds host buffers (instance-norm, features, masks, positions) and the forward
// graph leaves+ops onto an already-created gctx/gf.  Does NOT alloc/compute/free.
// chronos_build_forward — shared graph builder for inference and training.
//
// Preconditions (caller must have validated):
//   - horizon in [1, max_output_patches * output_patch_size]
//   - output_patch_size (ops) <= input_patch_size (ps)   [buffer-sizing invariant]
//
// fixed_ctx_len/fixed_horizon: if > 0, use directly (static shape for training);
// if 0, derive per-call from req (current inference behaviour).
chronos_graph_inputs chronos_build_forward(
        struct ggml_context   * gctx,
        struct ggml_cgraph    * gf,
        chronos_ctx           * ctx,
        const chronos_request * req,
        int                     fixed_ctx_len,
        int                     fixed_horizon)
{
    chronos_graph_inputs gi;
    const chronos_hparams & hp = ctx->hparams;
    const bool do_dump = (req->dump_dir != nullptr);

    // Resolve context length and horizon.
    const int ctx_len = (fixed_ctx_len > 0) ? fixed_ctx_len
                      : ((req->context_length > 0) ? req->context_length : hp.context_length);
    const int horizon = (fixed_horizon > 0) ? fixed_horizon : req->horizon;

    const int B = (int)req->n_series;
    gi.loc  .assign(B, 0.0);
    gi.scale.assign(B, 1.0);

    // ------------------------------------------------------------------
    // 1. derive_dims — common grid computed from N_max across all B series.
    //    ncp / nop / L are shared; each row gets its own left-pad (final_ctx_len - N_eff_b).
    // ------------------------------------------------------------------
    int N_max = 0;
    for (int b = 0; b < B; b++) {
        N_max = std::max(N_max, (int)req->series[b].n_values);
    }
    // Static-graph training (fixed_ctx_len>0): pin N_max so derive_dims yields a fixed ncp/L
    // regardless of the actual (possibly shorter) window data; short series are left-padded
    // by the existing final_ctx_len path.
    if (fixed_ctx_len > 0) { N_max = std::max(N_max, fixed_ctx_len); }
    gi.pd = derive_dims(hp, N_max, horizon, ctx_len);
    const int ps  = hp.input_patch_size;
    const int ops = hp.output_patch_size;
    // ops<=ps is a buffer-sizing invariant (future-patch feat buf is feat_dim=3*ps;
    // value/mask slots at [ps..2ps-1] and [2ps..3ps-1] overflow if ops>ps).
    GGML_ASSERT(ops <= ps);

    // ------------------------------------------------------------------
    // 2–8. Per-series preprocessing: obs_mask, instance_norm, arcsinh-scale,
    //      left-pad, zero_unobserved, shared context_time_enc, then assemble
    //      multi-row patch_feature_context [feat_dim,ncp,B] and
    //      patch_feature_future [feat_dim,nop,B]  (ne0=feat_dim fastest).
    // ------------------------------------------------------------------
    const int    final_ctx_len = gi.pd.ncp * ps;   // shared left-pad boundary (>= all N_eff_b)
    const double tes           = (double)hp.time_encoding_scale;

    // Shared context time encoding: arange(-final_ctx_len, 0) / tes
    std::vector<float> cte(final_ctx_len);
    for (int i = 0; i < final_ctx_len; i++) {
        cte[i] = (float)(((double)(i - final_ctx_len)) / tes);
    }

    const int feat_dim = 3 * ps;  // 48
    const int ncp      = gi.pd.ncp;
    const int nop      = gi.pd.nop;

    // Multi-row feature buffers: layout [feat_dim, ncp, B] / [feat_dim, nop, B]
    gi.pfc.assign((size_t)feat_dim * ncp * B, 0.0f);  // patch_feature_context
    gi.pff.assign((size_t)feat_dim * nop * B, 0.0f);  // patch_feature_future

    for (int b = 0; b < B; b++) {
        const chronos_series & ser_b = req->series[b];
        const int   N_b     = (int)ser_b.n_values;
        const int   N_eff_b = std::min(N_b, ctx_len);  // NOLINT(readability-suspicious-call-argument) — commutative
        const float * x_b   = ser_b.values + (N_b - N_eff_b);
        const int   pad_b   = final_ctx_len - N_eff_b;

        // obs mask
        std::vector<float> mask_b(N_eff_b);
        for (int i = 0; i < N_eff_b; i++) {
            mask_b[i] = std::isnan(x_b[i]) ? 0.0f : 1.0f;
        }

        // instance norm (fp64 accumulation, population std)
        instance_norm_forward(x_b, N_eff_b, hp.instance_norm_eps, gi.loc[b], gi.scale[b]);

        // arcsinh-normalised values: NaN stays NaN for masked positions
        std::vector<float> scaled_b(N_eff_b);
        for (int i = 0; i < N_eff_b; i++) {
            if (std::isnan(x_b[i])) {
                scaled_b[i] = std::numeric_limits<float>::quiet_NaN();
            } else {
                double v = ((double)x_b[i] - gi.loc[b]) / gi.scale[b];
                if (hp.use_arcsinh) { v = std::asinh(v); }
                scaled_b[i] = (float)v;
            }
        }

        // left-pad: pad_b NaN/0 positions followed by N_eff_b real samples
        std::vector<float> padded_scaled(final_ctx_len, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> padded_mask  (final_ctx_len, 0.0f);
        for (int i = 0; i < N_eff_b; i++) {
            padded_scaled[pad_b + i] = scaled_b[i];
            padded_mask  [pad_b + i] = mask_b[i];
        }

        // zero-unobserved: replace NaN with 0 where mask == 0
        std::vector<float> patch_values(final_ctx_len, 0.0f);
        std::vector<float> patch_mask  (final_ctx_len, 0.0f);
        for (int i = 0; i < final_ctx_len; i++) {
            patch_mask  [i] = padded_mask[i];
            patch_values[i] = (padded_mask[i] > 0.0f) ? padded_scaled[i] : 0.0f;
        }

        // assemble context patches for row b: base offset b*feat_dim*ncp
        float * pfc_b = gi.pfc.data() + (size_t)b * feat_dim * ncp;
        for (int p = 0; p < ncp; p++) {
            float * feat = pfc_b + p * feat_dim;
            for (int k = 0; k < ps; k++) {
                feat[k]          = cte[p * ps + k];           // time_enc (shared across rows)
                feat[ps + k]     = patch_values[p * ps + k];  // row-b values
                feat[2 * ps + k] = patch_mask  [p * ps + k];  // row-b mask
            }
        }

        // Assemble future patches for row b.
        // Time encoding is identical across all rows.
        // Role-aware value/mask fill:
        //   TARGET / PAST_COVARIATE:  value=0, mask=0  (context-only series)
        //   FUTURE_COVARIATE:         value = arcsinh((fut_val − loc[b]) / scale[b])
        //                             using this row's OWN past loc/scale (instance-norm reuse);
        //                             mask=1 where future value is present (non-NaN / in range).
        // All future-patch attention entries are 1 regardless of role (set by attn_mask init).
        float * pff_b = gi.pff.data() + (size_t)b * feat_dim * nop;
        const bool is_future_cov = (ser_b.role == CHRONOS_ROLE_FUTURE_COVARIATE);
        for (int p = 0; p < nop; p++) {
            float * feat = pff_b + p * feat_dim;
            for (int k = 0; k < ops; k++) {
                feat[k] = (float)(((double)(p * ops + k)) / tes);  // future time-enc (shared)
                if (is_future_cov) {
                    const int t = p * ops + k;
                    if (t < (int)ser_b.n_future && !std::isnan(ser_b.future_values[t])) {
                        double fv = ((double)ser_b.future_values[t] - gi.loc[b]) / gi.scale[b];
                        if (hp.use_arcsinh) { fv = std::asinh(fv); }
                        feat[ps + k]     = (float)fv;  // normalised value
                        feat[2 * ps + k] = 1.0f;        // mask=1 (observed)
                    }
                    // else: out-of-range or NaN → value=0, mask=0 (zero-initialised)
                }
                // TARGET / PAST_COVARIATE: value=0, mask=0 (zero-initialised, unchanged)
            }
        }
    }

    // ------------------------------------------------------------------
    // 9. build_time_mask  [L, L, 1, B]
    //    Task 5: per-row attn_mask derived from each series' pfc data.
    //    A context patch is observed if at least one mask sample in it is > 0.
    //    REG (index ncp) and future patches: always 1.
    // ------------------------------------------------------------------
    const float MASK_SENTINEL = std::numeric_limits<float>::lowest();

    // Per-row observation mask: attn_mask[b*L + t]
    // Context patches: observed iff sum of their ps mask samples > 0.
    // REG (index ncp) and all future patches: always 1.
    std::vector<float> attn_mask((size_t)B * gi.pd.L, 1.0f);
    {
        for (int b = 0; b < B; b++) {
            const float * pfc_b = gi.pfc.data() + (size_t)b * feat_dim * ncp;
            for (int p = 0; p < ncp; p++) {
                float sum = 0.0f;
                for (int k = 0; k < ps; k++) {
                    sum += pfc_b[p * feat_dim + 2 * ps + k];
                }
                attn_mask[b * gi.pd.L + p] = (sum > 0.0f) ? 1.0f : 0.0f;
            }
            // REG (index ncp) and future patches already 1.0f (initialised above)
        }
    }

    // host_time_mask [L, L, 1, B]: flat index kv + L*q + L*L*b
    // Key-padding mask: additive, 0 if key position kv is observed, SENTINEL otherwise.
    // Same across all q (applied to KV axis). Per-row: each series has its own observation mask.
    gi.host_time_mask.assign((size_t)gi.pd.L * gi.pd.L * B, 0.0f);
    for (int b = 0; b < B; b++) {
        size_t base = (size_t)b * gi.pd.L * gi.pd.L;
        for (int q = 0; q < gi.pd.L; q++) {
            for (int kv = 0; kv < gi.pd.L; kv++) {
                gi.host_time_mask[base + kv + gi.pd.L * q] =
                    (attn_mask[b * gi.pd.L + kv] > 0.5f) ? 0.0f : MASK_SENTINEL;
            }
        }
    }

    // ------------------------------------------------------------------
    // 10. build_group_mask  [B, B, 1, L]
    //     Flat index: kv + B*q + B*B*l  (ne0=B fastest).
    //     Task 5: real cross-series key-padding mask.
    //     group_ids from request (NULL => arange, each series its own group, no cross-attention).
    // ------------------------------------------------------------------
    std::vector<int32_t> grp_ids(B);
    if (req->group_ids != nullptr) {
        for (int b = 0; b < B; b++) { grp_ids[b] = req->group_ids[b]; }
    } else {
        for (int b = 0; b < B; b++) { grp_ids[b] = b; }  // arange: no cross-attention
    }

    gi.host_group_mask.assign((size_t)B * B * gi.pd.L, MASK_SENTINEL);
    for (int l = 0; l < gi.pd.L; l++) {
        size_t base_l = (size_t)l * B * B;
        for (int q = 0; q < B; q++) {
            for (int kv = 0; kv < B; kv++) {
                if (grp_ids[kv] == grp_ids[q] && attn_mask[(size_t)kv * gi.pd.L + l] > 0.5f) {
                    gi.host_group_mask[base_l + kv + (size_t)B * q] = 0.0f;
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // 11. build_positions: pos[i] = i for i in 0..L-1
    // ------------------------------------------------------------------
    gi.host_pos.resize(gi.pd.L);
    for (int i = 0; i < gi.pd.L; i++) { gi.host_pos[i] = i; }

    // ------------------------------------------------------------------
    // Graph build: input leaves + forward ops.
    // ------------------------------------------------------------------
    // B is the outer int req->n_series; promotes to int64_t in ggml calls.
    struct ggml_tensor * l_feat_ctx = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, feat_dim, ncp, B);
    ggml_set_input(l_feat_ctx);
    ggml_set_name(l_feat_ctx, "feat_ctx");
    gi.l_feat_ctx = l_feat_ctx;

    struct ggml_tensor * l_feat_fut = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, feat_dim, nop, B);
    ggml_set_input(l_feat_fut);
    ggml_set_name(l_feat_fut, "feat_fut");
    gi.l_feat_fut = l_feat_fut;

    // Task 5: l_time_mask and l_pos are now wired into the graph via block 0
    // time attention, so gallocr allocates real buffers for them.
    // l_group_mask remains a stub (wired in Task 6).
    struct ggml_tensor * l_time_mask = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        gi.pd.L, gi.pd.L, 1, B);
    ggml_set_input(l_time_mask);
    ggml_set_name(l_time_mask, "time_mask");
    // Guard: the finite-sentinel (FLT_LOWEST) in masked-softmax requires F32.
    // A future F16 cast would silently convert FLT_LOWEST → -inf, reintroducing
    // all-masked-row NaN.  This assert fires at graph-build time before any compute.
    GGML_ASSERT(l_time_mask->type == GGML_TYPE_F32);
    gi.l_time_mask = l_time_mask;

    struct ggml_tensor * l_group_mask = ggml_new_tensor_4d(gctx, GGML_TYPE_F32,
        B, B, 1, gi.pd.L);
    ggml_set_input(l_group_mask);
    ggml_set_name(l_group_mask, "group_mask");
    // Same finite-sentinel guarantee for the group (cross-series) mask.
    GGML_ASSERT(l_group_mask->type == GGML_TYPE_F32);
    gi.l_group_mask = l_group_mask;

    struct ggml_tensor * l_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, gi.pd.L);
    ggml_set_input(l_pos);
    ggml_set_name(l_pos, "pos");
    gi.l_pos = l_pos;

    // ---- build resblock for context and future patches ----
    chronos_resblock_weights ie = {
        ctx->input_embed_hidden_weight,   ctx->input_embed_hidden_bias,
        ctx->input_embed_output_weight,   ctx->input_embed_output_bias,
        ctx->input_embed_residual_weight, ctx->input_embed_residual_bias,
    };

    struct ggml_tensor * emb_ctx = chronos_resblock(gctx, l_feat_ctx, ie);
    // Item 3: only keep alive for host download when dumping; otherwise gallocr may reuse buffer
    if (do_dump) { ggml_set_output(emb_ctx); }
    ggml_set_name(emb_ctx, "emb_ctx");
    gi.t_emb_ctx = emb_ctx;

    struct ggml_tensor * emb_fut = chronos_resblock(gctx, l_feat_fut, ie);
    if (do_dump) { ggml_set_output(emb_fut); }
    ggml_set_name(emb_fut, "emb_fut");
    gi.t_emb_fut = emb_fut;

    // REG token: column reg_token_id(=1) of reg_embd [d_model, 2]
    // ggml_view_2d selects one token (ne1=1) via byte offset into the weight buffer.
    struct ggml_tensor * reg = ggml_view_2d(gctx,
        ctx->reg_embd_weight,
        (int64_t)hp.d_model, 1,
        ctx->reg_embd_weight->nb[1],
        (size_t)hp.reg_token_id * ctx->reg_embd_weight->nb[1]);
    ggml_set_name(reg, "reg");

    // Repeat REG to [d_model, 1, B] so concat is valid for any B >= 1.
    // cont the 2-D view first: ggml_repeat requires a contiguous source.
    // B64 is declared below; use (int64_t)B here (same value).
    struct ggml_tensor * reg3 = ggml_repeat(gctx,
        ggml_reshape_3d(gctx, ggml_cont(gctx, reg), (int64_t)hp.d_model, 1, 1),
        ggml_new_tensor_3d(gctx, GGML_TYPE_F32, (int64_t)hp.d_model, 1, (int64_t)B));
    ggml_set_name(reg3, "reg3");

    // Assemble full encoder input: h = [emb_ctx | reg3 | emb_fut] along dim 1
    // Result shape: [d_model=768, L=ncp+1+nop, B]
    struct ggml_tensor * h = ggml_concat(gctx,
        ggml_concat(gctx, emb_ctx, reg3, 1), emb_fut, 1);
    // Item 3: only keep alive for host download when dumping
    if (do_dump) { ggml_set_output(h); }
    ggml_set_name(h, "assembled_h");
    struct ggml_tensor * h_assembled = h;  // save for optional download
    gi.t_assembled_h = h_assembled;

    // ----------------------------------------------------------------
    // Tasks 7+8: Full encoder stack — all n_layers blocks, then final RMSNorm
    //
    // Each block (TimeSelfAttention → GroupSelfAttention → FeedForward) is
    // built by chronos_build_encoder_block.  The same l_pos / l_time_mask /
    // l_group_mask leaves are reused for every layer — they are built once
    // above and share their ggml_tensor* across the loop.
    //
    // When do_dump is true, each sub-layer tensor is marked ggml_set_output
    // so gallocr keeps its buffer alive through compute; after compute each
    // buffer is downloaded into host_block_{time,group,ffn}[i].
    //
    // A non-dump run (do_dump==false) skips set_output and download, leaving
    // gallocr free to reuse intermediate buffers.  The forward result is
    // identical in both paths.
    // ----------------------------------------------------------------
    const int64_t n_layers_i = (int64_t)hp.n_layers;   // 12
    const int64_t L64        = (int64_t)gi.pd.L;
    const int64_t B64        = (int64_t)B;

    // Collect per-block output tensors for optional download/dump
    gi.t_block_time .assign((size_t)n_layers_i, nullptr);
    gi.t_block_group.assign((size_t)n_layers_i, nullptr);
    gi.t_block_ffn  .assign((size_t)n_layers_i, nullptr);

    for (int i = 0; i < (int)n_layers_i; i++) {
        // Build all three sub-layers for block i.  CRITICAL: index ctx->blocks[i]
        // directly — any other index passes shapes but fails parity at wrong layer.
        chronos_encoder_block_out bo = chronos_build_encoder_block(
            gctx, h,
            ctx->blocks[i],
            l_pos, l_time_mask, l_group_mask,
            L64, B64, hp);

        h                    = bo.h_ffn;   // running hidden state advances to FFN output
        gi.t_block_time [i]  = bo.h_time;
        gi.t_block_group[i]  = bo.h_group;
        gi.t_block_ffn  [i]  = bo.h_ffn;

        // Name each sub-layer tensor for debugging ("block_NN_{time,group,ffn}")
        char nmbuf[32];
        snprintf(nmbuf, sizeof(nmbuf), "block_%02d_time",  i); ggml_set_name(gi.t_block_time [i], nmbuf);
        snprintf(nmbuf, sizeof(nmbuf), "block_%02d_group", i); ggml_set_name(gi.t_block_group[i], nmbuf);
        snprintf(nmbuf, sizeof(nmbuf), "block_%02d_ffn",   i); ggml_set_name(gi.t_block_ffn  [i], nmbuf);

        // Mark outputs only when dumping (preserves gallocr's ability to reuse
        // intermediate buffers in non-dump runs)
        if (do_dump) {
            ggml_set_output(gi.t_block_time [i]);
            ggml_set_output(gi.t_block_group[i]);
            ggml_set_output(gi.t_block_ffn  [i]);
        }
    }

    // Final RMSNorm (output_norm weight applied after all 12 blocks) — dump "final_norm"
    // Item 4: use hp.layer_norm_epsilon instead of hardcoded 1e-6
    h = chronos_rmsnorm(gctx, h, ctx->output_norm_weight, hp.layer_norm_epsilon);
    ggml_set_name(h, "final_norm");
    gi.t_final_norm = h;
    if (do_dump) { ggml_set_output(gi.t_final_norm); }

    // ----------------------------------------------------------------
    // Task 9: Output ResidualBlock head + 336→(21,horizon) reshape
    //
    // 1. Slice last nop tokens from h [768, L, B] → forecast [768, nop, B]
    // 2. output_embed ResidualBlock (768→3072→336): qp [336, nop, B]
    // 3. Reshape 336=21q×16p via 'b n (q p) -> b q (n p)':
    //    reshape4d [p=16, q=21, n=nop, B] → permute(0,2,1,3) → cont
    //    → [p=16, n=nop, q=21, B] → reshape3d [horizon=16*nop, 21, B]
    // ----------------------------------------------------------------
    const int64_t nop64 = (int64_t)nop;
    const int64_t d_p   = (int64_t)hp.output_patch_size;   // 16
    const int64_t d_q   = (int64_t)hp.num_quantiles;       // 21

    // Slice last nop tokens: h[768,L,B] → forecast[768,nop,B]
    struct ggml_tensor * forecast = ggml_cont(gctx,
        ggml_view_3d(gctx, h,
            (int64_t)hp.d_model, nop64, B64,
            h->nb[1], h->nb[2],
            (size_t)(L64 - nop64) * h->nb[1]));
    ggml_set_name(forecast, "forecast");

    // Output ResidualBlock: forecast [768,nop,B] → qp [336,nop,B]
    chronos_resblock_weights oe = {
        ctx->output_embed_hidden_weight,   ctx->output_embed_hidden_bias,
        ctx->output_embed_output_weight,   ctx->output_embed_output_bias,
        ctx->output_embed_residual_weight, ctx->output_embed_residual_bias,
    };
    struct ggml_tensor * qp = chronos_resblock(gctx, forecast, oe);
    ggml_set_name(qp, "output_embed");
    gi.t_output_embed = qp;
    // Item 3: only mark output when dumping; gallocr may reuse buffer in production runs
    if (do_dump) { ggml_set_output(gi.t_output_embed); }

    // Reshape: 336=21q*16p, 'b n (q p) -> b q (n p)'
    // Step 1: reshape [d_out=336, nop, B] → [p=16, q=21, nop, B]
    struct ggml_tensor * qp4 = ggml_reshape_4d(gctx, qp, d_p, d_q, nop64, B64);
    // Step 2: permute (0,2,1,3): [p,q,n,B] → [p,n,q,B]   (cont MANDATORY before reshape)
    qp4 = ggml_cont(gctx, ggml_permute(gctx, qp4, 0, 2, 1, 3));
    // Step 3: reshape [p=16, n=nop, q=21, B] → [horizon=16*nop, 21, B]
    gi.out_pred = ggml_reshape_3d(gctx, qp4, d_p * nop64, d_q, B64);
    ggml_set_output(gi.out_pred);
    ggml_set_name(gi.out_pred, "prediction_scaled");

    ggml_build_forward_expand(gf, gi.out_pred);  // subsumes all ops

    return gi;
}

// ---------------------------------------------------------------------------
// llama_chronos_forecast  — Phase 2 Task 2
// ---------------------------------------------------------------------------

int llama_chronos_forecast(chronos_ctx * ctx,
                                const struct chronos_request * req,
                                struct chronos_result * out)
{
    if (!ctx || !req || !out) {
        fprintf(stderr, "llama_chronos_forecast: null argument\n");
        return 1;
    }
    // Item 5: library-level input guards — Phase 3: allow N>=1 series.
    if (req->n_series < 1) {
        fprintf(stderr, "llama_chronos_forecast: req->n_series must be >= 1 (got %zu)\n",
                req->n_series);
        return 1;
    }
    // Validate every series: must have non-NULL values with at least 1 sample.
    for (size_t bi = 0; bi < req->n_series; bi++) {
        const chronos_series & s = req->series[bi];
        if (!s.values || s.n_values < 1) {
            fprintf(stderr, "llama_chronos_forecast: series[%zu].values must be non-NULL "
                    "with n_values >= 1\n", bi);
            return 1;
        }
    }

    // Item 6: validate quantile_levels when provided (interpolation handled post-invnorm).
    // Each requested level must be in [0, 1].  Out-of-range vs native bounds fires a
    // stderr warning (mirrors the Python pipeline.predict_quantiles warning) but is
    // NOT fatal — flat-clamp extrapolation handles it.
    if (req->quantile_levels != nullptr && req->n_quantile_levels > 0) {
        for (size_t qi = 0; qi < req->n_quantile_levels; qi++) {
            const float q = req->quantile_levels[qi];
            if (q < 0.0f || q > 1.0f) {
                fprintf(stderr, "llama_chronos_forecast: quantile_levels[%zu]=%g is outside "
                        "[0,1]; every level must be in [0.0, 1.0]\n", qi, (double)q);
                return 1;
            }
        }
    }

    const chronos_hparams & hp = ctx->hparams;
    const int horizon = req->horizon;

    if (horizon <= 0) {
        fprintf(stderr, "llama_chronos_forecast: horizon must be > 0\n");
        return 1;
    }

    // Item 1: horizon upper bound guard — prevents heap over-read in invnorm/crop loop
    {
        const int max_horizon = hp.max_output_patches * hp.output_patch_size;
        if (horizon > max_horizon) {
            fprintf(stderr, "llama_chronos_forecast: horizon=%d exceeds maximum supported "
                    "value %d (max_output_patches=%d * output_patch_size=%d)\n",
                    horizon, max_horizon, hp.max_output_patches, hp.output_patch_size);
            return 1;
        }
    }

    // Step 0 guard: Chronos-2 invariant — output_patch_size must not exceed
    // input_patch_size.  The future-patch feature buffer is sized feat_dim=3*ps;
    // the value/mask slots at [ps..2ps-1] and [2ps..3ps-1] would be overwritten
    // out-of-bounds if ops > ps.  For Chronos-2 both are 16; this catches any
    // future model variant that breaks the assumption before it corrupts memory.
    {
        const int ps  = hp.input_patch_size;
        const int ops = hp.output_patch_size;
        if (ops > ps) {
            fprintf(stderr,
                    "llama_chronos_forecast: output_patch_size (%d) > "
                    "input_patch_size (%d) — future-patch feat buffer overflow "
                    "(feat_dim=3*input_patch_size=%d; Chronos-2 requires ops<=ps).\n",
                    ops, ps, 3 * ps);
            return 1;
        }
    }

    const bool do_dump = (req->dump_dir != nullptr);
    // 12 blocks × ~54 ops (time25+group23+ffn6) + leaves/resblocks/assembly/final_norm ≈ 690 nodes
    const int CHRONOS_GRAPH_NODES = 1024;
    std::vector<float> host_emb_ctx;
    std::vector<float> host_emb_fut;
    std::vector<float> host_assembled_h;
    int64_t            host_assembled_h_ne[3] = {};
    // Per-layer block intermediates — populated only when do_dump is true
    std::vector<std::vector<float>> host_block_time;
    std::vector<std::vector<float>> host_block_group;
    std::vector<std::vector<float>> host_block_ffn;
    std::vector<float>              host_final_norm;
    // Task 9: output_embed [336, nop, B] — always downloaded (small, needed for Task 10)
    std::vector<float>              host_output_embed;
    // Task 10: prediction_scaled [horizon_full, 21, B] — always downloaded for invnorm + pack
    std::vector<float>              host_prediction_scaled;

    struct ggml_init_params gip = {
        ggml_tensor_overhead() * (size_t)CHRONOS_GRAPH_NODES +
        ggml_graph_overhead_custom((size_t)CHRONOS_GRAPH_NODES, false),
        nullptr,
        true,   // no_alloc — leaves get data via tensor_set after alloc
    };
    struct ggml_context * gctx = ggml_init(gip);
    if (!gctx) {
        fprintf(stderr, "llama_chronos_forecast: failed to create graph context\n");
        return 1;
    }

    struct ggml_cgraph * gf = ggml_new_graph_custom(gctx, (size_t)CHRONOS_GRAPH_NODES, false);

    // Build host buffers + forward graph (leaves + ops). Caller owns alloc/compute/free.
    chronos_graph_inputs gi = chronos_build_forward(gctx, gf, ctx, req, /*fixed_ctx_len=*/0, /*fixed_horizon=*/0);

    // ---- allocate (single-backend CPU; mirrors llama-dit.cpp pattern) ----
    ggml_gallocr_t galloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(ctx->backend));
    if (!galloc) {
        fprintf(stderr, "llama_chronos_forecast: failed to create gallocr\n");
        ggml_free(gctx);
        return 1;
    }
    if (!ggml_gallocr_reserve(galloc, gf) || !ggml_gallocr_alloc_graph(galloc, gf)) {
        fprintf(stderr, "llama_chronos_forecast: failed to alloc graph\n");
        ggml_gallocr_free(galloc);
        ggml_free(gctx);
        return 1;
    }

    // ---- upload input data ----
    ggml_backend_tensor_set(gi.l_feat_ctx,   gi.pfc.data(),              0, ggml_nbytes(gi.l_feat_ctx));
    ggml_backend_tensor_set(gi.l_feat_fut,   gi.pff.data(),              0, ggml_nbytes(gi.l_feat_fut));
    ggml_backend_tensor_set(gi.l_pos,        gi.host_pos.data(),         0, ggml_nbytes(gi.l_pos));
    ggml_backend_tensor_set(gi.l_time_mask,  gi.host_time_mask.data(),   0, ggml_nbytes(gi.l_time_mask));
    ggml_backend_tensor_set(gi.l_group_mask, gi.host_group_mask.data(),  0, ggml_nbytes(gi.l_group_mask));

    // ---- compute ----
    ggml_backend_graph_compute(ctx->backend, gf);

    // ---- Item 3: download emb_ctx, emb_fut, assembled_h only when dumping ----
    if (do_dump) {
        host_emb_ctx.resize(ggml_nelements(gi.t_emb_ctx));
        host_emb_fut.resize(ggml_nelements(gi.t_emb_fut));
        ggml_backend_tensor_get(gi.t_emb_ctx, host_emb_ctx.data(), 0, ggml_nbytes(gi.t_emb_ctx));
        ggml_backend_tensor_get(gi.t_emb_fut, host_emb_fut.data(), 0, ggml_nbytes(gi.t_emb_fut));

        host_assembled_h.resize(ggml_nelements(gi.t_assembled_h));
        host_assembled_h_ne[0] = gi.t_assembled_h->ne[0];
        host_assembled_h_ne[1] = gi.t_assembled_h->ne[1];
        host_assembled_h_ne[2] = gi.t_assembled_h->ne[2];
        ggml_backend_tensor_get(gi.t_assembled_h, host_assembled_h.data(), 0, ggml_nbytes(gi.t_assembled_h));
    }

    // ---- download per-layer block intermediates and final_norm (dump-only) ----
    if (do_dump) {
        const int64_t n_layers_i = (int64_t)hp.n_layers;
        host_block_time .resize((size_t)n_layers_i);
        host_block_group.resize((size_t)n_layers_i);
        host_block_ffn  .resize((size_t)n_layers_i);
        for (int i = 0; i < (int)n_layers_i; i++) {
            host_block_time [i].resize(ggml_nelements(gi.t_block_time [i]));
            ggml_backend_tensor_get(gi.t_block_time [i], host_block_time [i].data(), 0, ggml_nbytes(gi.t_block_time [i]));
            host_block_group[i].resize(ggml_nelements(gi.t_block_group[i]));
            ggml_backend_tensor_get(gi.t_block_group[i], host_block_group[i].data(), 0, ggml_nbytes(gi.t_block_group[i]));
            host_block_ffn  [i].resize(ggml_nelements(gi.t_block_ffn  [i]));
            ggml_backend_tensor_get(gi.t_block_ffn  [i], host_block_ffn  [i].data(), 0, ggml_nbytes(gi.t_block_ffn  [i]));
        }
        host_final_norm.resize(ggml_nelements(gi.t_final_norm));
        ggml_backend_tensor_get(gi.t_final_norm, host_final_norm.data(), 0, ggml_nbytes(gi.t_final_norm));
    }

    // Task 9: download output_embed only when dumping (Item 3: set_output was gated above)
    if (do_dump) {
        host_output_embed.resize(ggml_nelements(gi.t_output_embed));
        ggml_backend_tensor_get(gi.t_output_embed, host_output_embed.data(), 0, ggml_nbytes(gi.t_output_embed));
    }

    // Task 10: download prediction_scaled [horizon_full=nop*d_p, 21, B]
    // out_pred is already marked ggml_set_output above; gallocr keeps its buffer alive.
    host_prediction_scaled.resize(ggml_nelements(gi.out_pred));
    ggml_backend_tensor_get(gi.out_pred, host_prediction_scaled.data(), 0, ggml_nbytes(gi.out_pred));

    ggml_gallocr_free(galloc);
    ggml_free(gctx);

    // Convenience aliases from chronos_graph_inputs (used in invnorm, pack, dump below).
    const int B        = (int)req->n_series;
    const int nop      = gi.pd.nop;
    const int ncp      = gi.pd.ncp;
    const int feat_dim = 3 * hp.input_patch_size;

    // ------------------------------------------------------------------
    // Task 10: Inverse instance-norm (HOST side)
    //
    // prediction_scaled layout: [horizon_full=nop*ops, n_q, B] (ne0=horizon_full fastest)
    // Flat index for element (b, q, h): h + horizon_full*q + horizon_full*n_q*b
    //
    // Inverse instance-norm (use_arcsinh=true path, ORDER CRITICAL):
    //   out = sinh(v) * scale + loc   -- sinh FIRST, then affine
    //
    // scale/loc come from the per-call loc[]/scale[] vectors filled by instance_norm_forward
    // above (per-call vectors filled per series in the B loop above).
    // ------------------------------------------------------------------
    const int horizon_full = nop * hp.output_patch_size;  // gi.pd.nop*16 (= 48 at fixture dims)
    const int n_q          = hp.num_quantiles;             // 21

    // host_prediction: post-invnorm buffer [horizon_full, n_q, B]
    // Flat index for element (b, q, h): h + horizon_full*q + horizon_full*n_q*b.
    // Per-series inverse instance-norm: each row uses its own loc[b]/scale[b].
    std::vector<float> host_prediction(host_prediction_scaled.size());
    for (int b = 0; b < B; b++) {
        const float inv_loc_b   = (float)gi.loc[b];
        const float inv_scale_b = (float)gi.scale[b];
        for (int q = 0; q < n_q; q++) {
            for (int h = 0; h < horizon_full; h++) {
                size_t idx = (size_t)h + horizon_full * q + (size_t)horizon_full * n_q * b;
                float v = host_prediction_scaled[idx];
                host_prediction[idx] = hp.use_arcsinh
                    ? (std::sinh(v) * inv_scale_b + inv_loc_b)
                    : (v * inv_scale_b + inv_loc_b);
            }
        }
    }

    // Task 6: Build target_rows — indices of TARGET-role series in the B-row batch.
    // For the all-TARGET grouped fixture (B=4, all role==TARGET) this selects all 4 rows.
    // When covariates are added (Task 8) covariate rows are excluded here.
    // All intermediate stages (blocks, final_norm, etc.) still dump all B rows;
    // only prediction output and result packing use n_targets.
    std::vector<int> target_rows;
    for (int b = 0; b < B; b++) {
        if (req->series[b].role == CHRONOS_ROLE_TARGET) {
            target_rows.push_back(b);
        }
    }
    const int n_targets = (int)target_rows.size();
    if (n_targets == 0) {
        // Degenerate: no TARGET series in request (covariates-only). Return empty result.
        fprintf(stderr, "llama_chronos_forecast: warning: no TARGET-role series in request\n");
        out->horizon         = horizon;
        out->n_series        = 0;
        out->n_quantiles     = n_q;
        out->quantiles       = nullptr;
        out->quantile_levels = nullptr;
        out->mean            = nullptr;
        return 0;
    }

    // Pack q_buf: [n_targets * n_q * horizon] row-major (ti, q, h).
    // Only TARGET rows are included; ti=0..n_targets-1 maps via target_rows[ti] to the
    // original row index s in host_prediction (which holds all B rows post-invnorm).
    const size_t result_sz = (size_t)n_targets * n_q * horizon;
    float * q_buf  = (float *)malloc(result_sz * sizeof(float));
    float * ql_buf = (float *)malloc((size_t)n_q   * sizeof(float));
    if (!q_buf || !ql_buf) {
        free(q_buf);
        free(ql_buf);
        fprintf(stderr, "llama_chronos_forecast: OOM packing result\n");
        return 1;
    }
    for (int ti = 0; ti < n_targets; ti++) {
        const int s = target_rows[ti];    // original series row index
        for (int q = 0; q < n_q; q++) {
            for (int h = 0; h < horizon; h++) {
                const int src = h + horizon_full * q + horizon_full * n_q * s;
                const int dst = ((ti * n_q) + q) * horizon + h;
                q_buf[dst] = host_prediction[(size_t)src];
            }
        }
    }
    for (int q = 0; q < n_q; q++) {
        ql_buf[q] = hp.quantiles[q];
    }

    // q_buf is the dump source (post-invnorm, shape [horizon, n_q, n_targets]).

    // ------------------------------------------------------------------
    // Dump stages if dump_dir is set
    // ------------------------------------------------------------------
    if (req->dump_dir) {
        std::string dump_dir(req->dump_dir);

        // Ensure dump_dir exists (create parents if needed)
        std::filesystem::create_directories(dump_dir);

        std::vector<dump_stage> stages;

        // patch_feature_context  [48, ncp, B_n]
        {
            std::string fname = "patch_feature_context.bin";
            if (dump_write_bin(dump_dir, fname, gi.pfc.data(), gi.pfc.size())) {
                stages.push_back(dump_stage{"patch_feature_context", fname, {feat_dim, ncp, (int32_t)B}, "f32"});
            } else {
                fprintf(stderr, "forecast: failed to write patch_feature_context.bin\n");
            }
        }

        // patch_feature_future  [48, nop, B_n]
        {
            std::string fname = "patch_feature_future.bin";
            if (dump_write_bin(dump_dir, fname, gi.pff.data(), gi.pff.size())) {
                stages.push_back(dump_stage{"patch_feature_future", fname, {feat_dim, nop, (int32_t)B}, "f32"});
            } else {
                fprintf(stderr, "forecast: failed to write patch_feature_future.bin\n");
            }
        }

        // input_embed_context  [768, ncp, B_n]
        {
            std::string fname = "input_embed_context.bin";
            if (dump_write_bin(dump_dir, fname, host_emb_ctx.data(), host_emb_ctx.size())) {
                stages.push_back(dump_stage{"input_embed_context", fname,
                    {(int32_t)hp.d_model, ncp, (int32_t)B}, "f32"});
            } else {
                fprintf(stderr, "forecast: failed to write input_embed_context.bin\n");
            }
        }

        // input_embed_future  [768, nop, B_n]
        {
            std::string fname = "input_embed_future.bin";
            if (dump_write_bin(dump_dir, fname, host_emb_fut.data(), host_emb_fut.size())) {
                stages.push_back(dump_stage{"input_embed_future", fname,
                    {(int32_t)hp.d_model, nop, (int32_t)B}, "f32"});
            } else {
                fprintf(stderr, "forecast: failed to write input_embed_future.bin\n");
            }
        }

        // assembled_h  [768, L, 1]  — structural gate: verifies REG insertion
        {
            std::string fname = "assembled_h.bin";
            if (dump_write_bin(dump_dir, fname, host_assembled_h.data(), host_assembled_h.size())) {
                stages.push_back(dump_stage{"assembled_h", fname,
                    {(int32_t)host_assembled_h_ne[0],
                     (int32_t)host_assembled_h_ne[1],
                     (int32_t)host_assembled_h_ne[2]}, "f32"});
            } else {
                fprintf(stderr, "forecast: failed to write assembled_h.bin\n");
            }
        }

        // Block stage dumps: block_{NN}_{time,group,ffn} for NN = 00..11  (36 stages total)
        // host_block_{time,group,ffn} are populated when do_dump; we're inside
        // if(req->dump_dir) so do_dump is always true here.
        {
            const int32_t ne0 = (int32_t)hp.d_model;  // 768
            const int32_t ne1 = (int32_t)gi.pd.L;      // L = ncp+1+nop
            const int32_t ne2 = (int32_t)B;  // all B rows dumped for blocks

            for (int i = 0; i < hp.n_layers; i++) {
                char key[32];
                char fname[64];

                snprintf(key,   sizeof(key),   "block_%02d_time", i);
                snprintf(fname, sizeof(fname),  "%s.bin", key);
                if (dump_write_bin(dump_dir, fname, host_block_time[i].data(), host_block_time[i].size())) {
                    stages.push_back({key, fname, {ne0, ne1, ne2}, "f32"});
                } else {
                    fprintf(stderr, "forecast: failed to write %s\n", fname);
                }

                snprintf(key,   sizeof(key),   "block_%02d_group", i);
                snprintf(fname, sizeof(fname),  "%s.bin", key);
                if (dump_write_bin(dump_dir, fname, host_block_group[i].data(), host_block_group[i].size())) {
                    stages.push_back({key, fname, {ne0, ne1, ne2}, "f32"});
                } else {
                    fprintf(stderr, "forecast: failed to write %s\n", fname);
                }

                snprintf(key,   sizeof(key),   "block_%02d_ffn", i);
                snprintf(fname, sizeof(fname),  "%s.bin", key);
                if (dump_write_bin(dump_dir, fname, host_block_ffn[i].data(), host_block_ffn[i].size())) {
                    stages.push_back({key, fname, {ne0, ne1, ne2}, "f32"});
                } else {
                    fprintf(stderr, "forecast: failed to write %s\n", fname);
                }
            }
        }

        // final_norm  [768, L, B_n]  — output RMSNorm applied after all 12 encoder blocks
        {
            std::string fname = "final_norm.bin";
            if (dump_write_bin(dump_dir, fname, host_final_norm.data(), host_final_norm.size())) {
                stages.push_back({"final_norm", fname,
                    {(int32_t)hp.d_model, (int32_t)gi.pd.L, (int32_t)B}, "f32"});
            } else {
                fprintf(stderr, "forecast: failed to write final_norm.bin\n");
            }
        }

        // output_embed  [336, nop, B_n]  — output ResidualBlock (Task 9)
        // host_output_embed is populated only when do_dump (set_output gated on do_dump in
        // graph build); the !empty() guard here reflects that do_dump-gated path.
        if (!host_output_embed.empty()) {
            std::string fname = "output_embed.bin";
            if (dump_write_bin(dump_dir, fname, host_output_embed.data(), host_output_embed.size())) {
                stages.push_back({"output_embed", fname,
                    {(int32_t)(hp.output_patch_size * hp.num_quantiles), nop, (int32_t)B}, "f32"});
            } else {
                fprintf(stderr, "forecast: failed to write output_embed.bin\n");
            }
        }

        // prediction  [horizon, n_q, n_targets]  — POST-invnorm, TARGET rows only (Task 6).
        // q_buf holds the packed quantiles in row-major (ti,q,h) order where ti indexes
        // into target_rows only (covariate rows are excluded).
        if (q_buf && result_sz > 0) {
            std::string fname = "prediction.bin";
            if (dump_write_bin(dump_dir, fname, q_buf, result_sz)) {
                stages.push_back({"prediction", fname,
                    {(int32_t)horizon, (int32_t)n_q, (int32_t)n_targets}, "f32"});
            } else {
                fprintf(stderr, "forecast: failed to write prediction.bin\n");
            }
        }

        if (!dump_write_manifest(dump_dir, stages)) {
            fprintf(stderr, "forecast: failed to write manifest.json\n");
        } else {
            fprintf(stderr, "forecast: dumped %zu stage(s) to '%s'\n",
                    stages.size(), dump_dir.c_str());
        }
    }

    // ------------------------------------------------------------------
    // T7: Populate mean from the native q=0.5 column (index 10).
    // Per chronos2/pipeline.py: "NOTE: the median is returned as the mean here".
    // Always computed from the native-21 q_buf, independent of req->quantile_levels.
    // ------------------------------------------------------------------
    int median_q_idx = n_q / 2;   // default fallback (index 10 for native 21)
    for (int q = 0; q < n_q; q++) {
        if (std::fabs(hp.quantiles[q] - 0.5f) < 1e-4f) {
            median_q_idx = q;
            break;
        }
    }
    const size_t mean_sz = (size_t)n_targets * horizon;
    float * mean_buf = (float *)malloc(mean_sz * sizeof(float));
    if (!mean_buf) {
        free(q_buf);
        free(ql_buf);
        fprintf(stderr, "llama_chronos_forecast: OOM allocating mean buffer\n");
        return 1;
    }
    for (int ti = 0; ti < n_targets; ti++) {
        for (int h = 0; h < horizon; h++) {
            mean_buf[(size_t)ti * horizon + h] =
                q_buf[((size_t)ti * n_q + median_q_idx) * horizon + h];
        }
    }

    // ------------------------------------------------------------------
    // T7: Quantile interpolation — when req->quantile_levels is provided,
    // interpolate the native-21 q_buf to the requested levels.
    // Mirrors chronos2/pipeline.py::predict_quantiles BRANCH A (subset exact)
    // and BRANCH B (interpolation via chronos/utils.py::interpolate_quantiles).
    // ------------------------------------------------------------------
    if (req->quantile_levels != nullptr && req->n_quantile_levels > 0) {
        const int    n_req  = (int)req->n_quantile_levels;
        const float * req_q = req->quantile_levels;

        // Warn (not reject) when requested levels are outside native bounds.
        const float native_min = hp.quantiles[0];
        const float native_max = hp.quantiles[n_q - 1];
        for (int j = 0; j < n_req; j++) {
            if (req_q[j] < native_min) {
                fprintf(stderr, "llama_chronos_forecast: requested quantile %g < native "
                        "minimum %g; extrapolation will clamp to v(%g)\n",
                        (double)req_q[j], (double)native_min, (double)native_min);
            } else if (req_q[j] > native_max) {
                fprintf(stderr, "llama_chronos_forecast: requested quantile %g > native "
                        "maximum %g; extrapolation will clamp to v(%g)\n",
                        (double)req_q[j], (double)native_max, (double)native_max);
            }
        }

        // Interpolate (or subset-gather) native_q_levels[21] → req_levels[n_req].
        float * interp_buf = chronos_interpolate_quantiles(
            hp.quantiles, n_q,
            q_buf, n_targets, horizon,
            req_q, n_req);
        if (!interp_buf) {
            free(q_buf);
            free(ql_buf);
            free(mean_buf);
            fprintf(stderr, "llama_chronos_forecast: OOM during quantile interpolation\n");
            return 1;
        }

        // Build the requested-level ql_buf (replaces native 21).
        float * req_ql_buf = (float *)malloc((size_t)n_req * sizeof(float));
        if (!req_ql_buf) {
            free(q_buf);
            free(ql_buf);
            free(mean_buf);
            free(interp_buf);
            fprintf(stderr, "llama_chronos_forecast: OOM allocating req quantile_levels\n");
            return 1;
        }
        for (int j = 0; j < n_req; j++) { req_ql_buf[j] = req_q[j]; }

        // Swap q_buf/ql_buf for the interpolated versions.
        free(q_buf);
        free(ql_buf);
        q_buf  = interp_buf;
        ql_buf = req_ql_buf;
        // n_q used only above; the result fields set below use n_req.
        out->horizon         = horizon;
        out->n_series        = n_targets;
        out->n_quantiles     = n_req;
        out->quantiles       = q_buf;
        out->quantile_levels = ql_buf;
        out->mean            = mean_buf;
        return 0;
    }

    // ------------------------------------------------------------------
    // Default (native-21) path.
    // q_buf  = malloc'd [n_targets * n_q * horizon] f32 (row-major ti,q,h)
    // ql_buf = malloc'd [n_q] f32 (native quantile levels from hp.quantiles)
    // mean_buf = malloc'd [n_targets * horizon] f32 (native q=0.5 column)
    // ------------------------------------------------------------------
    out->horizon         = horizon;
    out->n_series        = n_targets;
    out->n_quantiles     = n_q;
    out->quantiles       = q_buf;    // caller frees via llama_chronos_result_free
    out->quantile_levels = ql_buf;
    out->mean            = mean_buf;

    return 0;
}

void llama_chronos_result_free(struct chronos_result * res) {
    if (!res) { return; }
    free(res->quantiles);
    free(res->quantile_levels);
    free(res->mean);
    res->quantiles       = nullptr;
    res->quantile_levels = nullptr;
    res->mean            = nullptr;
}

void llama_chronos_free(chronos_ctx * ctx) {
    if (!ctx) { return; }
    if (ctx->ctx_gguf)    { gguf_free(ctx->ctx_gguf); ctx->ctx_gguf = nullptr; }
    if (ctx->buffer)      { ggml_backend_buffer_free(ctx->buffer); }
    if (ctx->backend)     { ggml_backend_free(ctx->backend); }
    if (ctx->ctx_weights) { ggml_free(ctx->ctx_weights); }
    delete ctx;
}

const struct chronos_hparams * llama_chronos_hparams(const chronos_ctx * ctx) {
    if (!ctx) { return nullptr; }
    return &ctx->hparams;
}

int llama_chronos_tensors_bound(const chronos_ctx * ctx) {
    if (!ctx) { return 0; }
    return ctx->tensors_bound;
}

// ---------------------------------------------------------------------------
// Training support — implemented here (not in llama-chronos-train.cpp)
// because chronos_ctx is an internal struct defined in this TU.  The new
// llama-chronos-train.cpp TU is reserved for the T4-T10 gradient /
// optimizer / save code that will be added in subsequent phases.
// ---------------------------------------------------------------------------

int chronos_mark_params(chronos_ctx * ctx) {
    if (!ctx) { return 0; }

    int n_marked   = 0;
    int n_skipped  = 0;  // non-F32 tensors

    for (auto & kv : ctx->tensors) {
        struct ggml_tensor * t = kv.second;
        if (!t) { continue; }
        if (t->type != GGML_TYPE_F32) {
            fprintf(stderr, "[chronos_mark_params] WARNING: tensor '%s' is not F32 (type=%d) — skipping\n",
                    kv.first.c_str(), (int)t->type);
            n_skipped++;
            continue;
        }
        ggml_set_param(t);
        n_marked++;
    }

    if (n_skipped > 0) {
        fprintf(stderr, "[chronos_mark_params] %d tensor(s) skipped (non-F32)\n", n_skipped);
    }

    return n_marked;
}

// ---------------------------------------------------------------------------
// T9 — GGUF weight saver
// ---------------------------------------------------------------------------
//
// Writes the current (possibly fine-tuned) weights to a GGUF at out_path.
//
// Strategy: build a FRESH gguf_context via gguf_init_empty(), then:
//   1. gguf_set_kv(save_ctx, ctx->ctx_gguf)  — copies ALL KV metadata in one
//      call, including the ARRAY field chronos.quantiles (which has no scalar
//      setter in gguf.h).
//   2. For each tensor (in original file order), gguf_add_tensor(save_ctx, t)
//      — t is the actual backend-allocated ggml_tensor with t->buffer set.
//   3. gguf_write_to_file(save_ctx, ...)  — internally calls
//      ggml_backend_tensor_get via t->buffer, reading the current (possibly
//      trained) weights directly from the backend buffer without any manual
//      host-side copy.
//
// WHY NOT use gguf_set_tensor_data on the retained ctx_gguf:
//   When gguf_init_from_file is opened with no_alloc=true, the info[i].t
//   struct is initialized from the file (name, type, ne, nb) but buffer is
//   left uninitialized (indeterminate garbage).  gguf_write_to_file checks
//   `if (info.t.buffer)` and, if non-NULL, calls ggml_backend_tensor_get
//   with a garbage buffer pointer → SIGSEGV.  gguf_set_tensor_data only
//   sets data, not buffer.  The fresh-context approach avoids this entirely
//   by using the ACTUAL backend tensors (buffer is validly set by the alloc).
//
// Tensor order is preserved by iterating via gguf_get_tensor_name(ctx_gguf, i)
// (original GGUF file order) rather than std::map iteration order.
//
// Returns true on success.

bool llama_chronos_save_to_file(chronos_ctx * ctx, const char * out_path) {
    if (!ctx) {
        fprintf(stderr, "[chronos_save] error: ctx is NULL\n");
        return false;
    }
    if (!ctx->ctx_gguf) {
        fprintf(stderr, "[chronos_save] error: ctx->ctx_gguf is NULL (metadata not retained at load)\n");
        return false;
    }
    if (!out_path || !*out_path) {
        fprintf(stderr, "[chronos_save] error: out_path is NULL or empty\n");
        return false;
    }

    const int n_tensors = gguf_get_n_tensors(ctx->ctx_gguf);
    if (n_tensors <= 0) {
        fprintf(stderr, "[chronos_save] error: ctx_gguf has no tensors\n");
        return false;
    }

    // 1. Create a fresh GGUF context.
    struct gguf_context * save_ctx = gguf_init_empty();
    if (!save_ctx) {
        fprintf(stderr, "[chronos_save] error: gguf_init_empty failed\n");
        return false;
    }

    // 2. Copy ALL KV metadata from the retained load-time context.
    //    gguf_set_kv handles every GGUF value type including ARRAY (chronos.quantiles).
    gguf_set_kv(save_ctx, ctx->ctx_gguf);

    // 3. Add tensors in original file order with the actual backend tensor structs.
    //    gguf_add_tensor copies ti.t = *tensor (including buffer pointer), so
    //    gguf_write_to_file will use ggml_backend_tensor_get to read from the
    //    backend buffer — works for both CPU and GPU backends.
    for (int i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(ctx->ctx_gguf, i);
        auto it = ctx->tensors.find(name);
        if (it == ctx->tensors.end()) {
            fprintf(stderr, "[chronos_save] error: tensor '%s' (gguf index %d) not found "
                    "in ctx->tensors — this is a bug\n", name, i);
            gguf_free(save_ctx);
            return false;
        }
        gguf_add_tensor(save_ctx, it->second);
    }

    // 4. Write to file.
    //    gguf_write_to_file iterates save_ctx->info, checks info.t.buffer:
    //      buffer != NULL → ggml_backend_tensor_get (backend-agnostic read)
    //      buffer == NULL → memcpy from info.t.data (CPU-only fallback)
    //    Since our tensors were allocated via ggml_backend_alloc_ctx_tensors_from_buft,
    //    buffer is always set correctly.
    const bool ok = gguf_write_to_file(save_ctx, out_path, /*only_meta=*/false);
    gguf_free(save_ctx);

    if (ok) {
        fprintf(stderr, "[chronos_save] wrote %d tensors to '%s'\n", n_tensors, out_path);
    } else {
        fprintf(stderr, "[chronos_save] error: gguf_write_to_file failed for '%s'\n", out_path);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Phase-3 Task 2 — pre-serve GGUF validation gate
// ---------------------------------------------------------------------------

// Internal helper: write a formatted error into the caller's err buffer and
// return false.  Uses vsnprintf so the buffer is always NUL-terminated.
static bool chronos_validate_fail(char * err, size_t errlen, const char * fmt, ...) {
    if (err && errlen > 0) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
    return false;
}

bool llama_chronos_validate_file(const char * cand_path,
                                       const char * base_path,
                                       char       * err,
                                       size_t       errlen)
{
    if (!cand_path || !base_path) {
        return chronos_validate_fail(err, errlen, "cand_path or base_path is NULL");
    }

    // --- 1. Load the candidate on the CPU backend. ---
    chronos_ctx * cand = llama_chronos_load_dev(cand_path, "cpu");
    if (!cand) {
        return chronos_validate_fail(err, errlen,
            "could not load candidate model '%s'", cand_path);
    }

    // --- 2. Load the base on the CPU backend. ---
    chronos_ctx * base = llama_chronos_load_dev(base_path, "cpu");
    if (!base) {
        llama_chronos_free(cand);
        return chronos_validate_fail(err, errlen,
            "could not load base model '%s': metadata or tensors missing/corrupt", base_path);
    }

    // --- 3. Candidate must have exactly 170 tensors bound. ---
    const int cand_bound = llama_chronos_tensors_bound(cand);
    if (cand_bound != 170) {
        llama_chronos_free(cand);
        llama_chronos_free(base);
        return chronos_validate_fail(err, errlen,
            "candidate has %d tensors bound (expected 170)", cand_bound);
    }

    // --- 4. Every bound cand tensor must be F32 with a size-matching base tensor. ---
    for (const auto & kv : cand->tensors) {
        struct ggml_tensor * ct = kv.second;
        if (!ct) { continue; }

        if (ct->type != GGML_TYPE_F32) {
            llama_chronos_free(cand);
            llama_chronos_free(base);
            return chronos_validate_fail(err, errlen,
                "tensor '%s' is not F32 (type=%d)", kv.first.c_str(), (int)ct->type);
        }

        auto it = base->tensors.find(kv.first);
        if (it == base->tensors.end() || !it->second) {
            llama_chronos_free(cand);
            llama_chronos_free(base);
            return chronos_validate_fail(err, errlen,
                "tensor '%s' missing from base model", kv.first.c_str());
        }

        const size_t cand_bytes = ggml_nbytes(ct);
        const size_t base_bytes = ggml_nbytes(it->second);
        if (cand_bytes != base_bytes) {
            llama_chronos_free(cand);
            llama_chronos_free(base);
            return chronos_validate_fail(err, errlen,
                "tensor '%s' byte-size mismatch: cand=%zu base=%zu",
                kv.first.c_str(), cand_bytes, base_bytes);
        }
    }

    // --- 5. Compare all chronos.* hparams field-by-field. ---
    const struct chronos_hparams * chp = llama_chronos_hparams(cand);
    const struct chronos_hparams * bhp = llama_chronos_hparams(base);

#define HPARAM_CMP_INT(field) \
    if (chp->field != bhp->field) { \
        llama_chronos_free(cand); \
        llama_chronos_free(base); \
        return chronos_validate_fail(err, errlen, \
            "hparam " #field " mismatch: cand=%d base=%d", (int)chp->field, (int)bhp->field); \
    }

#define HPARAM_CMP_FLT(field) \
    if (chp->field != bhp->field) { \
        llama_chronos_free(cand); \
        llama_chronos_free(base); \
        return chronos_validate_fail(err, errlen, \
            "hparam " #field " mismatch: cand=%g base=%g", \
            (double)chp->field, (double)bhp->field); \
    }

    HPARAM_CMP_INT(d_model)
    HPARAM_CMP_INT(n_layers)
    HPARAM_CMP_INT(n_heads)
    HPARAM_CMP_INT(d_kv)
    HPARAM_CMP_INT(d_ff)
    HPARAM_CMP_INT(input_patch_size)
    HPARAM_CMP_INT(input_patch_stride)
    HPARAM_CMP_INT(output_patch_size)
    HPARAM_CMP_INT(max_output_patches)
    HPARAM_CMP_INT(context_length)
    HPARAM_CMP_INT(time_encoding_scale)
    HPARAM_CMP_INT(num_quantiles)
    HPARAM_CMP_FLT(layer_norm_epsilon)
    HPARAM_CMP_FLT(instance_norm_eps)
    HPARAM_CMP_FLT(rope_theta)
    HPARAM_CMP_INT(reg_token_id)

#undef HPARAM_CMP_INT
#undef HPARAM_CMP_FLT

    if (chp->use_arcsinh != bhp->use_arcsinh) {
        llama_chronos_free(cand);
        llama_chronos_free(base);
        return chronos_validate_fail(err, errlen,
            "hparam use_arcsinh mismatch: cand=%d base=%d",
            (int)chp->use_arcsinh, (int)bhp->use_arcsinh);
    }
    if (chp->use_reg_token != bhp->use_reg_token) {
        llama_chronos_free(cand);
        llama_chronos_free(base);
        return chronos_validate_fail(err, errlen,
            "hparam use_reg_token mismatch: cand=%d base=%d",
            (int)chp->use_reg_token, (int)bhp->use_reg_token);
    }

    // Quantiles vector: same length (already checked via num_quantiles above) + same values.
    const int nq = chp->num_quantiles;
    for (int i = 0; i < nq && i < CHRONOS_MAX_QUANTILES; i++) {
        if (chp->quantiles[i] != bhp->quantiles[i]) {
            llama_chronos_free(cand);
            llama_chronos_free(base);
            return chronos_validate_fail(err, errlen,
                "quantiles[%d] mismatch: cand=%g base=%g",
                i, (double)chp->quantiles[i], (double)bhp->quantiles[i]);
        }
    }

    // All checks passed.
    llama_chronos_free(cand);
    llama_chronos_free(base);
    return true;
}
