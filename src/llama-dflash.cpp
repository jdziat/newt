#include "llama-dflash.h"
#include "llama-dflash-internal.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <vector>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>

// ---------------------------------------------------------------------------
// DFlash v2: Persistent KV Materialization
//
// Paper: arXiv:2602.06036 (z-lab DFlash)
// SGLang reference: PR #16818
//
// Architecture:
//   1. FC: concat layer features [feat_dim, N] -> fused [n_embd, N]
//      + hidden_norm (rms_norm * weight)
//   2. KV Materialization (per-layer, per-token):
//      K = k_proj(fused) -> k_norm -> RoPE(global_pos) -> append to KV pool
//      V = v_proj(fused) -> append to KV pool
//   3. Decoder (block-parallel):
//      Q from block tokens, K/V from [context KV pool ++ block KV]
//      Causal within block, non-causal over context
//      -> logits [n_vocab, block_size]
//
// DFlash2 (selector) extension — upstream llama.cpp b10f9ca58, ported:
//   * dynamic local convolutions around attention and FFN (per-layer
//     attn_conv_base/proj + ffn_conv_base/proj tensors)
//   * candidate selector: top-k over the logits + pairwise transition scores,
//     packed into a per-position "lattice" row consumed by a CPU greedy walk
//   * logit transforms (logit_scale, final softcapping) applied before the
//     selector, since it consumes logits directly
// Gated at load on the presence of dflash.selector_hidden.weight.
// NOTE: this is unrelated to our internal "DFlash v2" (KV materialization).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Draft KV Pool: per-layer persistent K/V storage
// ---------------------------------------------------------------------------
struct dflash_kv_pool {
    static constexpr int MAX_LAYERS = 16;

    int n_layers  = 0;
    int n_head_kv = 0;
    int head_dim  = 0;
    int max_ctx   = 0;
    int cur_len   = 0;  // number of materialized tokens

    // Per-layer K/V on GPU: [head_dim, n_head_kv, max_ctx] col-major
    ggml_tensor * k[MAX_LAYERS] = {};
    ggml_tensor * v[MAX_LAYERS] = {};

    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;

    bool init(int n_layers_, int n_head_kv_, int head_dim_, int max_ctx_,
              ggml_backend_buffer_type_t buft) {
        n_layers  = n_layers_;
        n_head_kv = n_head_kv_;
        head_dim  = head_dim_;
        max_ctx   = max_ctx_;
        cur_len   = 0;

        size_t n_tensors = (size_t)n_layers * 2;
        size_t ctx_size = n_tensors * ggml_tensor_overhead();
        ggml_init_params params = { ctx_size, nullptr, true /*no_alloc*/ };
        ctx = ggml_init(params);
        if (!ctx) return false;

        for (int l = 0; l < n_layers; l++) {
            k[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, n_head_kv, max_ctx);
            v[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, n_head_kv, max_ctx);
            char name[64];
            snprintf(name, sizeof(name), "kv_pool_k_%d", l);
            ggml_set_name(k[l], name);
            snprintf(name, sizeof(name), "kv_pool_v_%d", l);
            ggml_set_name(v[l], name);
        }

        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            ggml_free(ctx);
            ctx = nullptr;
            return false;
        }

        // Zero out
        for (int l = 0; l < n_layers; l++) {
            ggml_backend_tensor_memset(k[l], 0, 0, ggml_nbytes(k[l]));
            ggml_backend_tensor_memset(v[l], 0, 0, ggml_nbytes(v[l]));
        }

        return true;
    }

    // Append n_tokens of K/V data for a specific layer at cur_len offset.
    // k_data/v_data: [head_dim, n_head_kv, n_tokens] F32 on CPU
    bool append(int layer, const float * k_data, const float * v_data, int n_tokens) {
        if (cur_len + n_tokens > max_ctx) return false;
        if (layer < 0 || layer >= n_layers) return false;

        const size_t token_bytes = (size_t)head_dim * n_head_kv * sizeof(float);
        const size_t offset = (size_t)cur_len * token_bytes;
        const size_t nbytes = (size_t)n_tokens * token_bytes;

        ggml_backend_tensor_set(k[layer], k_data, offset, nbytes);
        ggml_backend_tensor_set(v[layer], v_data, offset, nbytes);
        return true;
    }

    void reset() {
        cur_len = 0;
    }

    void free_resources() {
        if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
    }

    size_t memory_bytes() const {
        return buf ? ggml_backend_buffer_get_size(buf) : 0;
    }
};

// ---------------------------------------------------------------------------
// Main DFlash v2 struct
// ---------------------------------------------------------------------------
struct llama_dflash {
    llama_context * ctx_tgt = nullptr;

    static constexpr int MAX_FEATURE_LAYERS = 8;
    static constexpr int MAX_DECODER_LAYERS = 16;

    // Model hyperparameters
    int n_embd = 0, n_vocab = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_ff = 0;
    float norm_eps = 1e-6f;
    int n_feature_layers = 5;
    int n_decoder_layers = 5;
    int block_size = 16;
    int32_t layer_indices[MAX_FEATURE_LAYERS] = {};

    float rope_theta = 10000.0f;
    int32_t mask_token_id = 0;
    bool has_qk_norm    = false;
    bool has_hidden_norm = false;
    int  train_ctx_len  = 1;     // context window used during training
    bool causal_block   = false; // causal masking within block (trained with --causal-block)

    // DFlash2 (selector) hparams — is_dflash2 gated on dflash.selector_hidden.weight
    bool  is_dflash2       = false;
    int   conv_kernel_size = 0;
    int   conv_group_size  = 0;
    int   selector_rank    = 0;
    int   selector_top_k   = 0;
    float f_logit_scale            = 0.0f; // 0 = none
    float f_final_logit_softcapping = 0.0f; // 0 = none

    // Per-layer weight tensors
    struct decoder_layer {
        ggml_tensor * attn_norm   = nullptr;
        ggml_tensor * attn_q      = nullptr;
        ggml_tensor * attn_k      = nullptr;
        ggml_tensor * attn_v      = nullptr;
        ggml_tensor * attn_out    = nullptr;
        ggml_tensor * attn_q_norm = nullptr;
        ggml_tensor * attn_k_norm = nullptr;
        ggml_tensor * ffn_norm    = nullptr;
        ggml_tensor * ffn_gate    = nullptr;
        ggml_tensor * ffn_up      = nullptr;
        ggml_tensor * ffn_down    = nullptr;

        // DFlash2 dynamic conv (null on plain DFlash checkpoints)
        ggml_tensor * attn_conv_base = nullptr; // [n_embd, kernel, 2]
        ggml_tensor * attn_conv_proj = nullptr; // [n_embd, 2*kernel*n_groups]
        ggml_tensor * ffn_conv_base  = nullptr;
        ggml_tensor * ffn_conv_proj  = nullptr;
    };

    // Global weights
    ggml_tensor * fc_w        = nullptr;
    ggml_tensor * out_norm    = nullptr;
    ggml_tensor * hidden_norm = nullptr;

    // DFlash2 selector weights (null on plain DFlash checkpoints)
    ggml_tensor * selector_prev   = nullptr; // [rank, n_vocab]
    ggml_tensor * selector_next   = nullptr; // [rank, n_vocab]
    ggml_tensor * selector_hidden = nullptr; // [n_embd, rank]

    decoder_layer layers[MAX_DECODER_LAYERS];

    // Weight storage
    ggml_context * ctx_weights     = nullptr;
    ggml_backend_buffer_t buf_weights     = nullptr;
    ggml_context * ctx_weights_gpu = nullptr;
    ggml_backend_buffer_t buf_weights_gpu = nullptr;

    // Copies of target model tensors (on DFlash's GPU, not the target model's GPU)
    ggml_tensor * lm_head    = nullptr;  // copy of model->output
    ggml_tensor * out_norm_tgt = nullptr;  // copy of model->output_norm (if df->out_norm is null)

    // Persistent KV pool
    dflash_kv_pool kv_pool;

    // GPU backend (shared for all graphs)
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;

    // FC graph
    ggml_gallocr_t alloc_fc    = nullptr;
    ggml_context * ctx_fc      = nullptr;
    ggml_cgraph  * gf_fc       = nullptr;
    ggml_tensor  * inp_features = nullptr;
    ggml_tensor  * out_fused    = nullptr;
    int last_fc_batch = 0;

    // Decoder graph
    ggml_gallocr_t alloc_dec   = nullptr;
    ggml_backend_sched_t sched_dec = nullptr;
    ggml_context * ctx_dec     = nullptr;
    ggml_cgraph  * gf_dec      = nullptr;
    int last_decoder_ctx_len   = -1;

    // Decoder I/O tensors (set during build_decoder_graph)
    ggml_tensor * inp_block_embs   = nullptr;
    ggml_tensor * inp_block_pos    = nullptr;
    ggml_tensor * inp_causal_mask  = nullptr;
    ggml_tensor * inp_ctx_fused = nullptr;  // [n_embd, ctx_len] — fused vector for context projection
    ggml_tensor * inp_ctx_pos   = nullptr;  // [ctx_len] — positions for context RoPE
    ggml_tensor * out_logits       = nullptr;
    ggml_tensor * inp_block_tokens = nullptr; // [block_size] I32 (DFlash2 selector anchor)
    ggml_tensor * out_lattice      = nullptr; // [n_embd, block_size] (DFlash2 selector)

    // CPU buffers
    std::vector<float> logits_buf;
    std::vector<float> lattice_buf;     // [n_embd * block_size] (DFlash2)
    std::vector<float> fused_buf;       // temp buffer for current FC output
    std::vector<float> fused_history;   // accumulated fused vectors [n_embd * fused_history_len]
    int fused_history_len = 0;          // number of fused vectors in history
};

// ---------------------------------------------------------------------------
// Embed one token row from tok_embd (CPU-side dequant)
// ---------------------------------------------------------------------------
static bool embed_token(const llama_model * model, llama_token token, float * out, int n_embd) {
    ggml_tensor * tok_embd = model->tok_embd;

    const bool is_host = !tok_embd->buffer ||
        ggml_backend_buft_is_host(ggml_backend_buffer_get_type(tok_embd->buffer));

    const auto * type_traits = ggml_get_type_traits(tok_embd->type);

    if (tok_embd->type == GGML_TYPE_F32) {
        if (is_host && tok_embd->data) {
            memcpy(out, (const float *)tok_embd->data + (int64_t)token * n_embd, n_embd * sizeof(float));
        } else {
            ggml_backend_tensor_get(tok_embd, out,
                (int64_t)token * n_embd * sizeof(float), n_embd * sizeof(float));
        }
    } else if (tok_embd->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> row_f16(n_embd);
        if (is_host && tok_embd->data) {
            memcpy(row_f16.data(), (const ggml_fp16_t *)tok_embd->data + (int64_t)token * n_embd, n_embd * sizeof(ggml_fp16_t));
        } else {
            ggml_backend_tensor_get(tok_embd, row_f16.data(),
                (int64_t)token * n_embd * sizeof(ggml_fp16_t), n_embd * sizeof(ggml_fp16_t));
        }
        for (int i = 0; i < n_embd; i++) {
            out[i] = ggml_fp16_to_fp32(row_f16[i]);
        }
    } else if (type_traits->to_float) {
        const size_t blk_size  = ggml_blck_size(tok_embd->type);
        const size_t type_size = ggml_type_size(tok_embd->type);
        const size_t row_size  = (n_embd / blk_size) * type_size;
        std::vector<uint8_t> row_buf(row_size);

        if (is_host && tok_embd->data) {
            memcpy(row_buf.data(),
                (const uint8_t *)tok_embd->data + (int64_t)token * row_size, row_size);
        } else {
            ggml_backend_tensor_get(tok_embd, row_buf.data(),
                (int64_t)token * row_size, row_size);
        }
        type_traits->to_float(row_buf.data(), out, n_embd);
    } else {
        fprintf(stderr, "%s: unsupported tok_embd type: %s\n", __func__,
                ggml_type_name(tok_embd->type));
        return false;
    }

    return true;
}

// ---------------------------------------------------------------------------
// Load DFlash weights from a GGUF file (same as v1 — verified correct)
// ---------------------------------------------------------------------------
static bool load_dflash_weights(llama_dflash * df, const char * model_path) {
    struct gguf_init_params gguf_params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    struct gguf_context * gguf_ctx = gguf_init_from_file(model_path, gguf_params);
    if (!gguf_ctx) {
        fprintf(stderr, "%s: failed to open GGUF file: %s\n", __func__, model_path);
        return false;
    }

    // Read layer indices
    {
        int64_t key_id = gguf_find_key(gguf_ctx, "dflash.layer_indices");
        if (key_id >= 0) {
            size_t n = gguf_get_arr_n(gguf_ctx, key_id);
            if (n > 0 && n <= (size_t)llama_dflash::MAX_FEATURE_LAYERS) {
                const int32_t * arr = (const int32_t *)gguf_get_arr_data(gguf_ctx, key_id);
                df->n_feature_layers = (int)n;
                for (size_t i = 0; i < n; i++) {
                    df->layer_indices[i] = arr[i];
                }
            }
        }
        key_id = gguf_find_key(gguf_ctx, "dflash.n_feature_layers");
        if (key_id >= 0) {
            df->n_feature_layers = (int)gguf_get_val_u32(gguf_ctx, key_id);
        }
    }

    // Read model hyperparameters (fall back to target model)
    {
        const llama_model * model = llama_get_model(df->ctx_tgt);
        const auto & hp = model->hparams;

        df->n_embd    = (int)hp.n_embd;
        df->n_vocab   = (int)model->vocab.n_tokens();
        df->n_head    = (int)hp.n_head();
        df->n_head_kv = (int)hp.n_head_kv();
        df->n_ff      = (int)hp.n_ff();
        df->head_dim  = df->n_embd / df->n_head;
        df->norm_eps  = hp.f_norm_rms_eps;
        df->rope_theta = hp.rope_freq_base_train;

        int64_t key_id;
        key_id = gguf_find_key(gguf_ctx, "dflash.hidden_size");
        if (key_id >= 0) { df->n_embd = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.n_head");
        if (key_id >= 0) { df->n_head = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.n_head_kv");
        if (key_id >= 0) { df->n_head_kv = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.n_ff");
        if (key_id >= 0) { df->n_ff = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.norm_eps");
        if (key_id >= 0) { df->norm_eps = gguf_get_val_f32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.n_decoder_layers");
        if (key_id >= 0) { df->n_decoder_layers = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.block_size");
        if (key_id >= 0) { df->block_size = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.rope_theta");
        if (key_id >= 0) { df->rope_theta = gguf_get_val_f32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.head_dim");
        if (key_id >= 0) { df->head_dim = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.mask_token_id");
        if (key_id >= 0) { df->mask_token_id = (int32_t)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.has_qk_norm");
        if (key_id >= 0) { df->has_qk_norm = gguf_get_val_bool(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.has_hidden_norm");
        if (key_id >= 0) { df->has_hidden_norm = gguf_get_val_bool(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.ctx_len");
        if (key_id >= 0) { df->train_ctx_len = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.causal_block");
        if (key_id >= 0) { df->causal_block = gguf_get_val_bool(gguf_ctx, key_id); }

        // DFlash2 (selector) keys — all optional; the arch gate is the selector tensor
        key_id = gguf_find_key(gguf_ctx, "dflash.conv_kernel_size");
        if (key_id >= 0) { df->conv_kernel_size = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.conv_group_size");
        if (key_id >= 0) { df->conv_group_size = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.selector_rank");
        if (key_id >= 0) { df->selector_rank = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.selector_top_k");
        if (key_id >= 0) { df->selector_top_k = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.logit_scale");
        if (key_id >= 0) { df->f_logit_scale = gguf_get_val_f32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.final_logit_softcapping");
        if (key_id >= 0) { df->f_final_logit_softcapping = gguf_get_val_f32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "dflash.embedding_scale");
        if (key_id >= 0) {
            const float emb_scale = gguf_get_val_f32(gguf_ctx, key_id);
            if (emb_scale != 1.0f) {
                // We embed via the target's tok_embd, unscaled — running this
                // checkpoint would silently produce garbage drafts. Refuse.
                fprintf(stderr, "%s: ERROR: checkpoint carries dflash.embedding_scale=%.6f, "
                        "which our runtime does not apply — refusing to load\n", __func__, emb_scale);
                gguf_free(gguf_ctx);
                return false;
            }
        }

        // If causal_block is set but ctx_len wasn't saved (pre-v5 checkpoint), default to 16
        if (df->causal_block && df->train_ctx_len <= 1) {
            int key_ctx = gguf_find_key(gguf_ctx, "dflash.ctx_len");
            if (key_ctx < 0) { df->train_ctx_len = 16; }
        }

        if (df->head_dim == 0) { df->head_dim = df->n_embd / df->n_head; }
    }

    if (df->n_decoder_layers > llama_dflash::MAX_DECODER_LAYERS) {
        fprintf(stderr, "%s: n_decoder_layers=%d exceeds max %d\n",
                __func__, df->n_decoder_layers, llama_dflash::MAX_DECODER_LAYERS);
        gguf_free(gguf_ctx);
        return false;
    }

    gguf_free(gguf_ctx);

    // Reopen with tensor allocation
    ggml_context * ctx_data = nullptr;
    struct gguf_init_params gguf_params2 = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_data };
    gguf_ctx = gguf_init_from_file(model_path, gguf_params2);
    if (!gguf_ctx || !ctx_data) {
        fprintf(stderr, "%s: failed to load GGUF tensors from: %s\n", __func__, model_path);
        if (gguf_ctx) { gguf_free(gguf_ctx); }
        return false;
    }

    auto find_tensor = [&](const char * name) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(ctx_data, name);
        if (!t) {
            fprintf(stderr, "%s: warning: tensor '%s' not found in %s\n", __func__, name, model_path);
        }
        return t;
    };

    auto find_tensor_opt = [&](const char * name) -> ggml_tensor * {
        return ggml_get_tensor(ctx_data, name);
    };

    df->fc_w        = find_tensor("dflash.fc.weight");
    df->out_norm    = find_tensor_opt("dflash.output_norm.weight");
    df->hidden_norm = find_tensor_opt("dflash.hidden_norm.weight");

    char name_buf[128];
    for (int i = 0; i < df->n_decoder_layers; i++) {
        auto & layer = df->layers[i];

        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_norm.weight", i);
        layer.attn_norm = find_tensor(name_buf);
        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_q.weight", i);
        layer.attn_q    = find_tensor(name_buf);
        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_k.weight", i);
        layer.attn_k    = find_tensor(name_buf);
        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_v.weight", i);
        layer.attn_v    = find_tensor(name_buf);
        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_output.weight", i);
        layer.attn_out  = find_tensor(name_buf);
        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_q_norm.weight", i);
        layer.attn_q_norm = find_tensor_opt(name_buf);
        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_k_norm.weight", i);
        layer.attn_k_norm = find_tensor_opt(name_buf);
        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.ffn_norm.weight", i);
        layer.ffn_norm  = find_tensor(name_buf);
        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.ffn_gate.weight", i);
        layer.ffn_gate  = find_tensor(name_buf);
        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.ffn_up.weight", i);
        layer.ffn_up    = find_tensor(name_buf);
        snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.ffn_down.weight", i);
        layer.ffn_down  = find_tensor(name_buf);
    }

    // DFlash2 (selector) gate: exactly like upstream, the arch is detected by
    // the presence of the selector_hidden tensor
    df->selector_hidden = find_tensor_opt("dflash.selector_hidden.weight");
    if (df->selector_hidden) {
        df->is_dflash2 = true;

        if (df->selector_rank <= 0 || df->block_size <= 0 || df->selector_top_k <= 0 ||
                df->conv_kernel_size <= 0 || df->conv_group_size <= 0) {
            fprintf(stderr, "%s: DFlash2 model is missing conv/selector metadata\n", __func__);
            gguf_free(gguf_ctx);
            return false;
        }
        if (df->n_embd % df->conv_group_size != 0) {
            fprintf(stderr, "%s: DFlash2 hidden size (%d) must be divisible by conv_group_size (%d)\n",
                    __func__, df->n_embd, df->conv_group_size);
            gguf_free(gguf_ctx);
            return false;
        }
        if (df->n_embd < df->selector_top_k * (df->selector_top_k + 1)) {
            fprintf(stderr, "%s: DFlash2 hidden size (%d) is too small for the selector lattice (top_k=%d)\n",
                    __func__, df->n_embd, df->selector_top_k);
            gguf_free(gguf_ctx);
            return false;
        }

        df->selector_prev = find_tensor("dflash.selector_predecessor.weight");
        df->selector_next = find_tensor("dflash.selector_successor.weight");

        for (int i = 0; i < df->n_decoder_layers; i++) {
            auto & layer = df->layers[i];
            snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_conv_base", i);
            layer.attn_conv_base = find_tensor(name_buf);
            snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.attn_conv_proj.weight", i);
            layer.attn_conv_proj = find_tensor(name_buf);
            snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.ffn_conv_base", i);
            layer.ffn_conv_base = find_tensor(name_buf);
            snprintf(name_buf, sizeof(name_buf), "dflash.decoder.blk.%d.ffn_conv_proj.weight", i);
            layer.ffn_conv_proj = find_tensor(name_buf);
        }
    }

    if (!df->fc_w) {
        fprintf(stderr, "%s: missing required tensor dflash.fc.weight\n", __func__);
        gguf_free(gguf_ctx);
        return false;
    }

    for (int i = 0; i < df->n_decoder_layers; i++) {
        const auto & layer = df->layers[i];
        if (!layer.attn_norm || !layer.attn_q || !layer.attn_k || !layer.attn_v || !layer.attn_out) {
            fprintf(stderr, "%s: missing attention weights in layer %d\n", __func__, i);
            gguf_free(gguf_ctx);
            return false;
        }
        if (!layer.ffn_norm || !layer.ffn_gate || !layer.ffn_up || !layer.ffn_down) {
            fprintf(stderr, "%s: missing FFN weights in layer %d\n", __func__, i);
            gguf_free(gguf_ctx);
            return false;
        }
        if (df->is_dflash2 &&
                (!layer.attn_conv_base || !layer.attn_conv_proj ||
                 !layer.ffn_conv_base  || !layer.ffn_conv_proj)) {
            fprintf(stderr, "%s: missing DFlash2 conv weights in layer %d\n", __func__, i);
            gguf_free(gguf_ctx);
            return false;
        }
    }

    if (df->is_dflash2) {
        if (!df->selector_prev || !df->selector_next) {
            fprintf(stderr, "%s: missing DFlash2 selector codebooks\n", __func__);
            gguf_free(gguf_ctx);
            return false;
        }
        // Shape sanity: codebooks [rank, n_vocab], hidden [n_embd, rank],
        // conv base [n_embd, kernel, 2], conv proj [n_embd, 2*kernel*n_groups]
        const int64_t rank    = df->selector_rank;
        const int64_t n_embd  = df->n_embd;
        const int64_t kernel  = df->conv_kernel_size;
        const int64_t groups  = n_embd / df->conv_group_size;
        if (df->selector_hidden->ne[0] != n_embd || df->selector_hidden->ne[1] != rank ||
                df->selector_prev->ne[0] != rank || df->selector_next->ne[0] != rank) {
            fprintf(stderr, "%s: DFlash2 selector tensor shapes do not match metadata\n", __func__);
            gguf_free(gguf_ctx);
            return false;
        }
        if (df->selector_prev->ne[1] != df->n_vocab || df->selector_next->ne[1] != df->n_vocab) {
            fprintf(stderr, "%s: DFlash2 selector codebook vocab (%lld) != target vocab (%d) — "
                    "draft/target vocab mismatch\n", __func__, (long long)df->selector_prev->ne[1], df->n_vocab);
            gguf_free(gguf_ctx);
            return false;
        }
        const auto & l0 = df->layers[0];
        if (l0.attn_conv_base->ne[0] != n_embd || l0.attn_conv_base->ne[1] != kernel || l0.attn_conv_base->ne[2] != 2 ||
                l0.attn_conv_proj->ne[0] != n_embd || l0.attn_conv_proj->ne[1] != 2 * kernel * groups) {
            fprintf(stderr, "%s: DFlash2 conv tensor shapes do not match metadata\n", __func__);
            gguf_free(gguf_ctx);
            return false;
        }
        fprintf(stderr, "%s: DFlash2 (selector) checkpoint: conv kernel=%d group=%d selector rank=%d top_k=%d"
                "%s%s\n", __func__,
                df->conv_kernel_size, df->conv_group_size, df->selector_rank, df->selector_top_k,
                df->f_logit_scale != 0.0f ? ", logit_scale" : "",
                df->f_final_logit_softcapping > 0.0f ? ", softcap" : "");
    }

    df->ctx_weights = ctx_data;
    gguf_free(gguf_ctx);
    return true;
}

// ---------------------------------------------------------------------------
// Upload DFlash weights from CPU to GPU (same as v1)
// ---------------------------------------------------------------------------
static bool upload_weights_to_gpu(llama_dflash * df, ggml_backend_buffer_type_t buft) {
    int n_tensors = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(df->ctx_weights); t; t = ggml_get_next_tensor(df->ctx_weights, t)) {
        n_tensors++;
    }

    size_t ctx_size = (size_t)(n_tensors + 4) * ggml_tensor_overhead();
    ggml_init_params params = { ctx_size, nullptr, true };
    ggml_context * ctx_gpu = ggml_init(params);
    if (!ctx_gpu) return false;

    for (ggml_tensor * t = ggml_get_first_tensor(df->ctx_weights); t; t = ggml_get_next_tensor(df->ctx_weights, t)) {
        ggml_tensor * t_gpu = ggml_dup_tensor(ctx_gpu, t);
        ggml_set_name(t_gpu, ggml_get_name(t));
    }

    ggml_backend_buffer_t gpu_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_gpu, buft);
    if (!gpu_buf) {
        ggml_free(ctx_gpu);
        return false;
    }

    for (ggml_tensor * t_cpu = ggml_get_first_tensor(df->ctx_weights); t_cpu;
         t_cpu = ggml_get_next_tensor(df->ctx_weights, t_cpu)) {
        ggml_tensor * t_gpu = ggml_get_tensor(ctx_gpu, ggml_get_name(t_cpu));
        if (t_gpu && t_cpu->data) {
            ggml_backend_tensor_set(t_gpu, t_cpu->data, 0, ggml_nbytes(t_cpu));
        }
    }

    // Remap weight pointers to GPU versions
    auto remap = [&](ggml_tensor *& ptr) {
        if (ptr) {
            ggml_tensor * gpu_t = ggml_get_tensor(ctx_gpu, ggml_get_name(ptr));
            if (gpu_t) { ptr = gpu_t; }
        }
    };

    remap(df->fc_w);
    remap(df->out_norm);
    remap(df->hidden_norm);
    remap(df->selector_prev);
    remap(df->selector_next);
    remap(df->selector_hidden);
    for (int i = 0; i < df->n_decoder_layers; i++) {
        auto & layer = df->layers[i];
        remap(layer.attn_norm);
        remap(layer.attn_q);
        remap(layer.attn_k);
        remap(layer.attn_v);
        remap(layer.attn_out);
        remap(layer.attn_q_norm);
        remap(layer.attn_k_norm);
        remap(layer.ffn_norm);
        remap(layer.ffn_gate);
        remap(layer.ffn_up);
        remap(layer.ffn_down);
        remap(layer.attn_conv_base);
        remap(layer.attn_conv_proj);
        remap(layer.ffn_conv_base);
        remap(layer.ffn_conv_proj);
    }

    df->ctx_weights_gpu = ctx_gpu;
    df->buf_weights_gpu = gpu_buf;

    size_t gpu_size = ggml_backend_buffer_get_size(gpu_buf);
    fprintf(stderr, "%s: uploaded %d DFlash weight tensors to GPU (%.1f MiB)\n",
            __func__, n_tensors, (float)gpu_size / (1024.0f * 1024.0f));

    return true;
}

// ---------------------------------------------------------------------------
// FC graph: features [feat_dim, N] -> fused [n_embd, N]
// Rebuilt when batch size changes.
// ---------------------------------------------------------------------------
static bool build_fc_graph(llama_dflash * df, int n_tokens) {
    const int n_embd = df->n_embd;
    const int feat_dim = df->n_feature_layers * n_embd;

    // Free previous graph
    if (df->alloc_fc) { ggml_gallocr_free(df->alloc_fc); df->alloc_fc = nullptr; }
    if (df->ctx_fc)   { ggml_free(df->ctx_fc); df->ctx_fc = nullptr; }

    const size_t graph_size = 32;
    struct ggml_init_params params = {
        ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(graph_size, false),
        nullptr, true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) return false;

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    ggml_tensor * features = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, feat_dim, n_tokens);
    ggml_set_name(features, "fc_features");
    ggml_set_input(features);

    // FC: [n_embd, feat_dim] x [feat_dim, n_tokens] -> [n_embd, n_tokens]
    ggml_tensor * fused = ggml_mul_mat(ctx0, df->fc_w, features);

    // hidden_norm: rms_norm + scale (if present)
    if (df->hidden_norm) {
        fused = ggml_rms_norm(ctx0, fused, df->norm_eps);
        fused = ggml_mul(ctx0, fused, df->hidden_norm);
    }

    ggml_set_name(fused, "fc_fused");
    ggml_set_output(fused);
    ggml_build_forward_expand(gf, fused);

    df->ctx_fc       = ctx0;
    df->gf_fc        = gf;
    df->inp_features = features;
    df->out_fused    = fused;

    // Allocate
    df->alloc_fc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(df->backend));
    if (!df->alloc_fc ||
        !ggml_gallocr_reserve(df->alloc_fc, df->gf_fc) ||
        !ggml_gallocr_alloc_graph(df->alloc_fc, df->gf_fc)) {
        fprintf(stderr, "%s: failed to allocate FC graph\n", __func__);
        return false;
    }

    df->last_fc_batch = n_tokens;
    return true;
}

static bool compute_fc(llama_dflash * df, const float * features, int n_tokens) {
    if (n_tokens != df->last_fc_batch) {
        if (!build_fc_graph(df, n_tokens)) return false;
    }

    const int feat_dim = df->n_feature_layers * df->n_embd;
    ggml_backend_tensor_set(df->inp_features, features, 0,
        (size_t)feat_dim * n_tokens * sizeof(float));

    enum ggml_status status = ggml_backend_graph_compute(df->backend, df->gf_fc);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: FC graph compute failed (status %d)\n", __func__, (int)status);
        return false;
    }

    df->fused_buf.resize((size_t)df->n_embd * n_tokens);
    ggml_backend_tensor_get(df->out_fused, df->fused_buf.data(), 0,
        (size_t)df->n_embd * n_tokens * sizeof(float));

    // Append to fused history for multi-token context in decoder
    const size_t new_total = (size_t)(df->fused_history_len + n_tokens) * df->n_embd;
    if (df->fused_history.size() < new_total) {
        df->fused_history.resize(new_total);
    }
    memcpy(df->fused_history.data() + (size_t)df->fused_history_len * df->n_embd,
           df->fused_buf.data(), (size_t)df->n_embd * n_tokens * sizeof(float));
    df->fused_history_len += n_tokens;

    // Debug: dump fused values for last token and save to file
    if (getenv("DFLASH_DEBUG_DUMP")) {
        const int last = (n_tokens - 1) * df->n_embd;
        fprintf(stderr, "DFLASH_FC: fused_normed[:8] = [");
        for (int i = 0; i < 8; i++) fprintf(stderr, "%.6f%s", df->fused_buf[last + i], i < 7 ? ", " : "");
        fprintf(stderr, "]\n");
        float norm = 0;
        for (int i = 0; i < df->n_embd; i++) norm += df->fused_buf[last + i] * df->fused_buf[last + i];
        fprintf(stderr, "DFLASH_FC: fused norm = %.4f\n", sqrtf(norm));

        // Save full fused vector to file for comparison
        FILE * f = fopen("/tmp/dflash_cpp_fused.bin", "wb");
        if (f) {
            fwrite(df->fused_buf.data() + last, sizeof(float), df->n_embd, f);
            fclose(f);
            fprintf(stderr, "DFLASH_FC: saved fused to /tmp/dflash_cpp_fused.bin\n");
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// KV Materialization: project fused states through K/V weights per layer
// ---------------------------------------------------------------------------
static bool materialize_layer(llama_dflash * df, int layer_idx,
                               const float * fused, const int32_t * positions, int n_tokens) {
    const int n_embd    = df->n_embd;
    const int n_head_kv = df->n_head_kv;
    const int head_dim  = df->head_dim;
    const auto & layer  = df->layers[layer_idx];

    // Build a small temporary graph for this layer's K/V projection
    const size_t graph_size = 64;
    struct ggml_init_params params = {
        ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(graph_size, false),
        nullptr, true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) return false;

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // Input: fused hidden states [n_embd, n_tokens]
    ggml_tensor * inp_fused = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_name(inp_fused, "mat_fused");
    ggml_set_input(inp_fused);

    // Input: positions [n_tokens]
    ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_pos, "mat_pos");
    ggml_set_input(inp_pos);

    // K projection: [n_kv_dim, n_embd] x [n_embd, n_tokens] -> [n_kv_dim, n_tokens]
    ggml_tensor * k = ggml_mul_mat(ctx0, layer.attn_k, inp_fused);

    // Reshape for per-head norm + RoPE: [head_dim, n_head_kv, n_tokens]
    k = ggml_reshape_3d(ctx0, k, head_dim, n_head_kv, n_tokens);

    // K norm (if present)
    if (layer.attn_k_norm) {
        k = ggml_rms_norm(ctx0, k, df->norm_eps);
        k = ggml_mul(ctx0, k, layer.attn_k_norm);
    }

    // RoPE on K
    k = ggml_rope_ext(ctx0, k, inp_pos, nullptr,
        head_dim, 0 /*mode*/, 0 /*n_ctx_orig*/, df->rope_theta, 1.0f /*freq_scale*/,
        0.0f /*ext_factor*/, 1.0f /*attn_factor*/, 0.0f /*beta_fast*/, 0.0f /*beta_slow*/);

    ggml_set_name(k, "mat_k");
    ggml_set_output(k);

    // V projection: [n_kv_dim, n_embd] x [n_embd, n_tokens] -> [n_kv_dim, n_tokens]
    ggml_tensor * v = ggml_mul_mat(ctx0, layer.attn_v, inp_fused);
    v = ggml_reshape_3d(ctx0, v, head_dim, n_head_kv, n_tokens);

    ggml_set_name(v, "mat_v");
    ggml_set_output(v);

    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, v);

    // Allocate and compute
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(df->backend));
    if (!alloc || !ggml_gallocr_reserve(alloc, gf) || !ggml_gallocr_alloc_graph(alloc, gf)) {
        fprintf(stderr, "%s: failed to allocate materialization graph for layer %d\n", __func__, layer_idx);
        ggml_gallocr_free(alloc);
        ggml_free(ctx0);
        return false;
    }

    // Set inputs
    ggml_backend_tensor_set(inp_fused, fused, 0, (size_t)n_embd * n_tokens * sizeof(float));
    ggml_backend_tensor_set(inp_pos, positions, 0, (size_t)n_tokens * sizeof(int32_t));

    // Compute
    enum ggml_status status = ggml_backend_graph_compute(df->backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: materialization compute failed for layer %d\n", __func__, layer_idx);
        ggml_gallocr_free(alloc);
        ggml_free(ctx0);
        return false;
    }

    // Read back K and V, write to KV pool
    const size_t kv_bytes = (size_t)head_dim * n_head_kv * n_tokens * sizeof(float);
    std::vector<float> k_buf(head_dim * n_head_kv * n_tokens);
    std::vector<float> v_buf(head_dim * n_head_kv * n_tokens);

    ggml_backend_tensor_get(k, k_buf.data(), 0, kv_bytes);
    ggml_backend_tensor_get(v, v_buf.data(), 0, kv_bytes);

    // Debug: dump K values for layer 0, last token
    if (getenv("DFLASH_DEBUG_DUMP") && layer_idx == df->layer_indices[0]) {
        const int last_tok = n_tokens - 1;
        const int offset = last_tok * head_dim * n_head_kv;
        fprintf(stderr, "DFLASH_MAT: layer %d K_normed[:8] = [", layer_idx);
        for (int i = 0; i < 8; i++) fprintf(stderr, "%.6f%s", k_buf[offset + i], i < 7 ? ", " : "");
        fprintf(stderr, "] (with RoPE at pos %d)\n", positions[last_tok]);
    }

    df->kv_pool.append(layer_idx, k_buf.data(), v_buf.data(), n_tokens);

    // Cleanup
    ggml_gallocr_free(alloc);
    ggml_free(ctx0);

    return true;
}

// ---------------------------------------------------------------------------
// DFlash2 (selector) graph builders — port of upstream b10f9ca58
// src/models/dflash.cpp build_dflash2_conv / build_dflash2_selector, adapted
// to our single-block graphs (n_blocks = 1, the whole tensor is one block).
// Non-static (declared in llama-dflash-internal.h) so tests can bite them
// and DEagle can adopt the selector later.
// ---------------------------------------------------------------------------

ggml_tensor * llama_dflash2_build_conv(
        ggml_context * ctx0,
        ggml_tensor  * hidden,
        ggml_tensor  * dynamic,
        ggml_tensor  * base,
        int            side,
        int64_t        kernel_size,
        int64_t        group_size) {
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);
    GGML_ASSERT(hidden_size % group_size == 0);
    GGML_ASSERT(dynamic->ne[0] == 2 * kernel_size * n_groups);
    GGML_ASSERT(dynamic->ne[1] == n_tokens);

    // upstream ggml_cont_2d's non-contiguous inputs here; ours are always
    // freshly-built contiguous 2D tensors
    GGML_ASSERT(ggml_is_contiguous(hidden));
    GGML_ASSERT(ggml_is_contiguous(dynamic));

    // per-token dynamic coefficients: [n_groups, kernel, 2, n_tokens], pick side
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_3d(ctx0, coeffs, n_groups, kernel_size, n_tokens,
            coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);

    ggml_tensor * coeff_all = ggml_cont(ctx0, coeffs_side);
    coeff_all = ggml_reshape_4d(ctx0, coeff_all, 1, n_groups, kernel_size, n_tokens);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    // static base kernel for this side: [group_size, n_groups, kernel, 1]
    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    // causal depthwise conv: tap t reads position pos-t, zero-padded at block start
    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < kernel_size; ++tap) {
        ggml_tensor * values = hidden;
        if (tap > 0) {
            ggml_tensor * zeros = ggml_fill(ctx0,
                    ggml_new_tensor_2d(ctx0, hidden->type, hidden_size, std::min(tap, n_tokens)), 0.0f);
            if (tap < n_tokens) {
                ggml_tensor * previous = ggml_view_2d(ctx0, hidden, hidden_size, n_tokens - tap,
                        hidden->nb[1], 0);
                values = ggml_concat(ctx0, zeros, previous, 1);
            } else {
                values = zeros;
            }
        }

        ggml_tensor * weight = ggml_reshape_2d(ctx0,
                ggml_cont(ctx0, ggml_view_4d(ctx0, weight_all, group_size, n_groups, 1, n_tokens,
                        weight_all->nb[1], weight_all->nb[2], weight_all->nb[3], tap * weight_all->nb[2])),
                hidden_size, n_tokens);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

ggml_tensor * llama_dflash2_build_selector(
        ggml_context * ctx0,
        ggml_tensor  * logits,
        ggml_tensor  * hidden,
        ggml_tensor  * tokens,
        ggml_tensor  * sel_prev,
        ggml_tensor  * sel_next,
        ggml_tensor  * sel_hidden,
        int64_t        n_embd_row,
        int32_t        top_k) {
    const int64_t block_size = logits->ne[1];
    const int64_t rank       = sel_hidden->ne[1];
    const int64_t row_used   = top_k + top_k * top_k;

    GGML_ASSERT(n_embd_row >= row_used);
    GGML_ASSERT(tokens->ne[0] == block_size);
    GGML_ASSERT(hidden->ne[1] == block_size);

    ggml_tensor * candidates  = ggml_top_k(ctx0, logits, top_k);                        // [top_k, block]
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, logits, 1, logits->ne[0], block_size);
    ggml_tensor * unary       = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, logits_rows, candidates), top_k, block_size);           // [top_k, block]
    ggml_tensor * gate        = ggml_mul_mat(ctx0, sel_hidden, hidden);                 // [rank, block]

    // single-block layout: blocks dim is trivially 1; position varies along ne1
    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_2d(ctx0, candidates, top_k, n_pos,
                    candidates->nb[1], beg_pos * candidates->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_2d(ctx0, unary, top_k, n_pos,
                    unary->nb[1], beg_pos * unary->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_2d(ctx0, gate, rank, n_pos,
                    gate->nb[1], beg_pos * gate->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / n_pos;

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, sel_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos)),
                rank, top_k, n_pos, 1);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, sel_prev, pred_ids),
                rank, n_pred, n_pos, 1);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, 1);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);                      // [top_k(next), n_pred(prev), n_pos, 1]
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, 1);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, 1);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));

        // packed row: [top_k ids as f32 | top_k*top_k scores | zero pad]
        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_2d(ctx0, score, top_k * top_k, n_pos), 0);
        return ggml_pad(ctx0, row, (int)(n_embd_row - row_used), 0, 0, 0);
    };

    // position 0 carries no draft — zeros
    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_row, 1), 0.0f);

    if (block_size > 1) {
        // position 1 alone: its predecessor is the anchor token
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_1d(ctx0, tokens, 1, 0), 1);
        packed = ggml_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        // positions >= 2 condition on the previous position's candidate set
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_2d(ctx0, candidates, top_k, block_size - 2,
                        candidates->nb[1], candidates->nb[1])),
                top_k * (block_size - 2));
        packed = ggml_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
    }

    return packed;
}

ggml_tensor * llama_dflash_build_lowrank_logits(
        ggml_context * ctx0,
        ggml_tensor  * hidden,
        ggml_tensor  * lm_down,
        ggml_tensor  * lm_up,
        ggml_tensor  * full_lm_head,
        int32_t        top_k) {
    GGML_ASSERT(hidden && lm_down && lm_up);
    ggml_tensor * low_h  = ggml_mul_mat(ctx0, lm_down, hidden); // [rank, n_tokens]
    ggml_tensor * approx = ggml_mul_mat(ctx0, lm_up, low_h);    // [n_vocab, n_tokens]

    const int64_t n_vocab  = approx->ne[0];
    const int64_t n_tokens = approx->ne[1];
    if (top_k <= 0 || (int64_t) top_k >= n_vocab || full_lm_head == nullptr) {
        return approx;
    }

    ggml_tensor * top_ids   = ggml_top_k(ctx0, approx, top_k); // [top_k, n_tokens] I32
    ggml_tensor * flat_ids  = ggml_reshape_1d(ctx0, ggml_cont(ctx0, top_ids), (int64_t) top_k * n_tokens);
    ggml_tensor * w_cand    = ggml_get_rows(ctx0, full_lm_head, flat_ids); // [n_embd, top_k * n_tokens]
    w_cand = ggml_reshape_3d(ctx0, w_cand, hidden->ne[0], top_k, n_tokens);

    ggml_tensor * exact_top = ggml_mul_mat(ctx0, w_cand, ggml_reshape_3d(ctx0, hidden, hidden->ne[0], 1, n_tokens)); // [top_k, 1, n_tokens]
    ggml_tensor * full_neg  = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_tokens), -INFINITY);
    ggml_tensor * scattered = ggml_set_rows(ctx0, full_neg,
            ggml_reshape_3d(ctx0, exact_top, 1, top_k, n_tokens),
            top_ids);
    return ggml_reshape_2d(ctx0, scattered, n_vocab, n_tokens);
}

ggml_tensor * llama_dflash_build_dflare_mix(
        ggml_context * ctx0,
        ggml_tensor  * feats,
        ggml_tensor  * ctx_mix,
        ggml_tensor  * ctx_norm,
        float          norm_eps) {
    GGML_ASSERT(feats && ctx_mix);
    const int64_t n_target = ctx_mix->ne[0];
    GGML_ASSERT(n_target > 0 && feats->ne[0] % n_target == 0);
    const int64_t n_embd   = feats->ne[0] / n_target;
    const int64_t n_tokens = feats->ne[1];

    ggml_tensor * f3 = ggml_cont(ctx0, ggml_permute(ctx0,
            ggml_reshape_3d(ctx0, feats, n_embd, n_target, n_tokens), 1, 0, 2, 3)); // [n_target, n_embd, n_tokens]
    ggml_tensor * mixed = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, ctx_mix, f3), n_embd, n_tokens);
    if (ctx_norm) {
        mixed = ggml_mul(ctx0, ggml_rms_norm(ctx0, mixed, norm_eps), ctx_norm);
    }
    return mixed;
}

// CPU-side greedy lattice walk (upstream common/speculative.cpp, verbatim logic).
// Returns the number of drafted tokens written to out_tokens (0 if < n_min).
int32_t llama_dflash2_walk_lattice(
        const float * lattice,
        int32_t       n_embd_row,
        int32_t       top_k,
        int32_t       block_size,
        float         p_min,
        int32_t       n_min,
        int32_t     * out_tokens) {
    int32_t n_out = 0;
    int32_t predecessor = 0;
    for (int32_t i = 1; i < block_size; ++i) {
        const float * row    = lattice + (size_t) i * n_embd_row;
        const float * scores = row + top_k + (size_t) predecessor * top_k;

        predecessor = (int32_t) std::distance(scores,
                std::max_element(scores, scores + top_k));
        if (p_min > 0.0f) {
            // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
            float sum = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                sum += std::exp(scores[k] - scores[predecessor]);
            }
            if (1.0f / sum < p_min) {
                break;
            }
        }
        out_tokens[n_out++] = (int32_t) row[predecessor];
    }

    if (n_out < n_min) {
        n_out = 0;
    }
    return n_out;
}

// ---------------------------------------------------------------------------
// Decoder graph: block tokens + context KV -> logits
// ---------------------------------------------------------------------------
static bool build_decoder_graph(llama_dflash * df, int ctx_len) {
    const llama_model * model = llama_get_model(df->ctx_tgt);
    const int n_embd       = df->n_embd;
    const int block_size   = df->block_size;
    const int n_head       = df->n_head;
    const int n_head_kv    = df->n_head_kv;
    const int head_dim     = df->head_dim;
    const float norm_eps   = df->norm_eps;
    const float rope_theta = df->rope_theta;
    const int kv_len       = ctx_len + block_size;
    GGML_UNUSED(kv_len); // used only for mask sizing, kv_len computed inline below

    // Use DFlash-local copies of target model tensors (same GPU, no cross-device issues)
    ggml_tensor * lm_head_w  = df->lm_head ? df->lm_head : model->output;
    ggml_tensor * out_norm_w = df->out_norm ? df->out_norm : (df->out_norm_tgt ? df->out_norm_tgt : model->output_norm);

    if (!lm_head_w) {
        fprintf(stderr, "%s: missing lm_head weights\n", __func__);
        return false;
    }

    // Debug: dump LM head and output norm tensor info
    if (getenv("DFLASH_DEBUG_DUMP") && df->last_decoder_ctx_len < 0) {
        fprintf(stderr, "DFLASH_GRAPH: lm_head type=%s ne=[%lld,%lld,%lld,%lld]\n",
            ggml_type_name(lm_head_w->type), (long long)lm_head_w->ne[0], (long long)lm_head_w->ne[1],
            (long long)lm_head_w->ne[2], (long long)lm_head_w->ne[3]);
        fprintf(stderr, "DFLASH_GRAPH: out_norm from=%s ne=[%lld]\n",
            df->out_norm ? "dflash" : "target", (long long)(out_norm_w ? out_norm_w->ne[0] : 0));
        // Read first 4 values of lm_head
        if (lm_head_w->buffer) {
            float lm_check[4];
            ggml_backend_tensor_get(lm_head_w, lm_check, 0, 4 * sizeof(float));
            fprintf(stderr, "DFLASH_GRAPH: lm_head[:4] = [%.6f, %.6f, %.6f, %.6f]\n",
                lm_check[0], lm_check[1], lm_check[2], lm_check[3]);
        }
    }

    // Free previous
    if (df->alloc_dec) { ggml_gallocr_free(df->alloc_dec); df->alloc_dec = nullptr; }
    if (df->ctx_dec)   { ggml_free(df->ctx_dec); df->ctx_dec = nullptr; }

    // DFlash2 adds 4 conv calls per layer (~8 + 8*kernel nodes each incl. views)
    // plus the selector tail (~64 + a few per block position). Upstream measured
    // ~8.6 nodes/tensor vs ~5.9 for plain DFlash and budgets 12x — we budget
    // explicitly per component and generously; ggml aborts on overflow, and
    // DFLASH_DEBUG_DUMP logs the real node count for tuning.
    const size_t dflash2_per_layer = df->is_dflash2 ? (size_t)(64 + 48 * df->conv_kernel_size) : 0;
    const size_t dflash2_tail      = df->is_dflash2 ? (size_t)(256 + 16 * df->block_size) : 0;
    const size_t graph_size = (size_t)df->n_decoder_layers * (80  + dflash2_per_layer) + 128 + dflash2_tail;
    const size_t n_tensors  = (size_t)df->n_decoder_layers * (100 + dflash2_per_layer) + 128 + dflash2_tail;
    struct ggml_init_params params = {
        ggml_tensor_overhead() * n_tensors + ggml_graph_overhead_custom(graph_size, false),
        nullptr, true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) return false;

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // --- Inputs ---
    ggml_tensor * block_embs = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, block_size);
    ggml_set_name(block_embs, "block_embs");
    ggml_set_input(block_embs);

    ggml_tensor * block_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, block_size);
    ggml_set_name(block_pos, "block_pos");
    ggml_set_input(block_pos);

    // DFlash2 selector needs the block token ids (anchor conditioning)
    ggml_tensor * block_tokens = nullptr;
    if (df->is_dflash2) {
        block_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, block_size);
        ggml_set_name(block_tokens, "block_tokens");
        ggml_set_input(block_tokens);
    }

    // Causal mask (if model trained with --causal-block)
    ggml_tensor * causal_mask = nullptr;
    if (df->causal_block && ctx_len > 0) {
        const int kv_len_mask = ctx_len + block_size;
        causal_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kv_len_mask, block_size);
        ggml_set_name(causal_mask, "causal_mask");
        ggml_set_input(causal_mask);
    }

    // Context fused vector input: [n_embd, ctx_len] — will be projected through K/V per layer
    // This matches the z-lab architecture where target_hidden is passed to each layer
    ggml_tensor * ctx_fused = nullptr;
    ggml_tensor * ctx_pos = nullptr;
    if (ctx_len > 0) {
        ctx_fused = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, ctx_len);
        ggml_set_name(ctx_fused, "ctx_fused");
        ggml_set_input(ctx_fused);

        ctx_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ctx_len);
        ggml_set_name(ctx_pos, "ctx_pos");
        ggml_set_input(ctx_pos);
    }

    // Mark all weight tensors as inputs so gallocr doesn't try to manage their buffers
    for (int il = 0; il < df->n_decoder_layers; il++) {
        const auto & layer = df->layers[il];
        if (layer.attn_norm)   ggml_set_input(layer.attn_norm);
        if (layer.attn_q)      ggml_set_input(layer.attn_q);
        if (layer.attn_k)      ggml_set_input(layer.attn_k);
        if (layer.attn_v)      ggml_set_input(layer.attn_v);
        if (layer.attn_out)    ggml_set_input(layer.attn_out);
        if (layer.attn_q_norm) ggml_set_input(layer.attn_q_norm);
        if (layer.attn_k_norm) ggml_set_input(layer.attn_k_norm);
        if (layer.ffn_norm)    ggml_set_input(layer.ffn_norm);
        if (layer.ffn_gate)    ggml_set_input(layer.ffn_gate);
        if (layer.ffn_up)      ggml_set_input(layer.ffn_up);
        if (layer.ffn_down)    ggml_set_input(layer.ffn_down);
        if (layer.attn_conv_base) ggml_set_input(layer.attn_conv_base);
        if (layer.attn_conv_proj) ggml_set_input(layer.attn_conv_proj);
        if (layer.ffn_conv_base)  ggml_set_input(layer.ffn_conv_base);
        if (layer.ffn_conv_proj)  ggml_set_input(layer.ffn_conv_proj);
    }
    if (out_norm_w)  ggml_set_input(out_norm_w);
    if (lm_head_w)   ggml_set_input(lm_head_w);
    if (df->selector_prev)   ggml_set_input(df->selector_prev);
    if (df->selector_next)   ggml_set_input(df->selector_next);
    if (df->selector_hidden) ggml_set_input(df->selector_hidden);

    // --- Decoder layers ---
    ggml_tensor * x = block_embs;
    const float attn_scale = 1.0f / sqrtf((float)head_dim);

    // Prevent gallocr from reusing x's buffer during attention computation
    // (x is needed for residual connection AFTER attention completes)
    // Actually ggml_add should handle this via dependency tracking. Let me investigate.
    for (int il = 0; il < df->n_decoder_layers; il++) {
        const auto & layer = df->layers[il];

        // Pre-norm
        ggml_tensor * x_norm = ggml_rms_norm(ctx0, x, norm_eps);
        x_norm = ggml_mul(ctx0, x_norm, layer.attn_norm);

        // DFlash2: dynamic conv coefficients come from the normed input BEFORE
        // the side-0 conv is applied; the same coefficients drive side 1
        ggml_tensor * attn_dynamic = nullptr;
        if (layer.attn_conv_proj) {
            attn_dynamic = ggml_mul_mat(ctx0, layer.attn_conv_proj, x_norm);
            x_norm = llama_dflash2_build_conv(ctx0, x_norm, attn_dynamic, layer.attn_conv_base,
                    0, df->conv_kernel_size, df->conv_group_size);
        }

        // Q from block tokens
        ggml_tensor * q = ggml_mul_mat(ctx0, layer.attn_q, x_norm);
        q = ggml_reshape_3d(ctx0, q, head_dim, n_head, block_size);
        if (layer.attn_q_norm) {
            q = ggml_rms_norm(ctx0, q, norm_eps);
            q = ggml_mul(ctx0, q, layer.attn_q_norm);
        }
        q = ggml_rope_ext(ctx0, q, block_pos, nullptr,
            head_dim, 0, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // K/V from block tokens
        ggml_tensor * k_block = ggml_mul_mat(ctx0, layer.attn_k, x_norm);
        k_block = ggml_reshape_3d(ctx0, k_block, head_dim, n_head_kv, block_size);
        if (layer.attn_k_norm) {
            k_block = ggml_rms_norm(ctx0, k_block, norm_eps);
            k_block = ggml_mul(ctx0, k_block, layer.attn_k_norm);
        }
        k_block = ggml_rope_ext(ctx0, k_block, block_pos, nullptr,
            head_dim, 0, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        ggml_tensor * v_block = ggml_mul_mat(ctx0, layer.attn_v, x_norm);
        v_block = ggml_reshape_3d(ctx0, v_block, head_dim, n_head_kv, block_size);

        // Context K/V: project fused vector through this layer's K/V weights
        // This matches z-lab dflash.py: k_ctx = k_proj(target_hidden), v_ctx = v_proj(target_hidden)
        ggml_tensor * k_full;
        ggml_tensor * v_full;
        if (ctx_fused && ctx_len > 0) {
            // K context: k_proj(fused) + k_norm + RoPE at position 0
            ggml_tensor * k_ctx = ggml_mul_mat(ctx0, layer.attn_k, ctx_fused);
            k_ctx = ggml_reshape_3d(ctx0, k_ctx, head_dim, n_head_kv, ctx_len);
            if (layer.attn_k_norm) {
                k_ctx = ggml_rms_norm(ctx0, k_ctx, norm_eps);
                k_ctx = ggml_mul(ctx0, k_ctx, layer.attn_k_norm);
            }
            k_ctx = ggml_rope_ext(ctx0, k_ctx, ctx_pos, nullptr,
                head_dim, 0, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            // V context: v_proj(fused) — no norm, no RoPE
            ggml_tensor * v_ctx = ggml_mul_mat(ctx0, layer.attn_v, ctx_fused);
            v_ctx = ggml_reshape_3d(ctx0, v_ctx, head_dim, n_head_kv, ctx_len);

            // Concat: [context, block] along sequence dimension
            k_full = ggml_concat(ctx0, k_ctx, k_block, 2);
            v_full = ggml_concat(ctx0, v_ctx, v_block, 2);
        } else {
            k_full = k_block;
            v_full = v_block;
        }

        // Multi-head attention following build_attn_mha pattern from llama-graph.cpp
        // Input: q [head_dim, n_head, block_size], k_full/v_full [head_dim, n_head_kv, kv_len]

        // GQA: repeat K/V heads to match Q heads
        ggml_tensor * k_for_attn = k_full;
        ggml_tensor * v_for_attn = v_full;
        if (n_head_kv < n_head) {
            const int n_rep = n_head / n_head_kv;
            k_for_attn = ggml_reshape_4d(ctx0, k_full, head_dim, 1, n_head_kv, kv_len);
            k_for_attn = ggml_repeat(ctx0, k_for_attn,
                ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, head_dim, n_rep, n_head_kv, kv_len));
            k_for_attn = ggml_reshape_3d(ctx0, k_for_attn, head_dim, n_head, kv_len);

            v_for_attn = ggml_reshape_4d(ctx0, v_full, head_dim, 1, n_head_kv, kv_len);
            v_for_attn = ggml_repeat(ctx0, v_for_attn,
                ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, head_dim, n_rep, n_head_kv, kv_len));
            v_for_attn = ggml_reshape_3d(ctx0, v_for_attn, head_dim, n_head, kv_len);
        }

        // Reshape to 4D and permute (0, 2, 1, 3) — exactly like build_attn_mha
        // [head_dim, n_head, seq, 1] -> permute -> [head_dim, seq, n_head, 1]
        ggml_tensor * q4 = ggml_reshape_4d(ctx0, q, head_dim, n_head, block_size, 1);
        ggml_tensor * k4 = ggml_reshape_4d(ctx0, k_for_attn, head_dim, n_head, kv_len, 1);
        ggml_tensor * v4 = ggml_reshape_4d(ctx0, v_for_attn, head_dim, n_head, kv_len, 1);

        q4 = ggml_permute(ctx0, q4, 0, 2, 1, 3);  // [head_dim, block_size, n_head, 1]
        k4 = ggml_permute(ctx0, k4, 0, 2, 1, 3);  // [head_dim, kv_len, n_head, 1]
        v4 = ggml_permute(ctx0, v4, 0, 2, 1, 3);  // [head_dim, kv_len, n_head, 1]

        // KQ = K^T @ Q: [kv_len, block_size, n_head, 1]
        ggml_tensor * kq = ggml_mul_mat(ctx0, k4, q4);
        ggml_prec_set_acc(kq, GGML_PREC_F32);

        // Scale + mask + softmax
        kq = ggml_scale(ctx0, kq, attn_scale);
        if (causal_mask) {
            kq = ggml_add(ctx0, kq, causal_mask);
        }
        kq = ggml_soft_max(ctx0, kq);

        // V needs to be transposed: [head_dim, kv_len, n_head, 1] -> transpose
        v4 = ggml_cont(ctx0, ggml_transpose(ctx0, v4));

        // KQV = V @ softmax(KQ): result is [head_dim, block_size, n_head, 1]
        ggml_tensor * kqv = ggml_mul_mat(ctx0, v4, kq);

        // Permute back: [head_dim, block_size, n_head, 1] -> [head_dim, n_head, block_size, 1]
        ggml_tensor * attn = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
        attn = ggml_cont(ctx0, attn);
        attn = ggml_reshape_2d(ctx0, attn, n_head * head_dim, block_size);

        // Output projection + residual
        attn = ggml_mul_mat(ctx0, layer.attn_out, attn);
        if (attn_dynamic) {
            attn = llama_dflash2_build_conv(ctx0, attn, attn_dynamic, layer.attn_conv_base,
                    1, df->conv_kernel_size, df->conv_group_size);
        }
        x = ggml_add(ctx0, x, attn);

        // FFN
        ggml_tensor * x_ffn = ggml_rms_norm(ctx0, x, norm_eps);
        x_ffn = ggml_mul(ctx0, x_ffn, layer.ffn_norm);
        ggml_tensor * ffn_dynamic = nullptr;
        if (layer.ffn_conv_proj) {
            ffn_dynamic = ggml_mul_mat(ctx0, layer.ffn_conv_proj, x_ffn);
            x_ffn = llama_dflash2_build_conv(ctx0, x_ffn, ffn_dynamic, layer.ffn_conv_base,
                    0, df->conv_kernel_size, df->conv_group_size);
        }
        ggml_tensor * gate = ggml_mul_mat(ctx0, layer.ffn_gate, x_ffn);
        gate = ggml_silu(ctx0, gate);
        ggml_tensor * up = ggml_mul_mat(ctx0, layer.ffn_up, x_ffn);
        gate = ggml_mul(ctx0, gate, up);
        ggml_tensor * ffn_out = ggml_mul_mat(ctx0, layer.ffn_down, gate);
        if (ffn_dynamic) {
            ffn_out = llama_dflash2_build_conv(ctx0, ffn_out, ffn_dynamic, layer.ffn_conv_base,
                    1, df->conv_kernel_size, df->conv_group_size);
        }
        x = ggml_add(ctx0, x, ffn_out);

    }

    // Output: LM Head
    ggml_tensor * logits;
    ggml_tensor * normed = nullptr; // post-output-norm hidden (DFlash2 selector gate input)
    if (out_norm_w) {
        normed = ggml_rms_norm(ctx0, x, norm_eps);
        normed = ggml_mul(ctx0, normed, out_norm_w);
        logits = ggml_mul_mat(ctx0, lm_head_w, normed);
    } else {
        normed = x;
        logits = ggml_mul_mat(ctx0, lm_head_w, x);
    }

    // DFlash2 feeds these logits to the selector, so they need the target's
    // output transforms; plain DFlash reads them through the sampler instead
    if (df->is_dflash2) {
        if (df->f_logit_scale != 0.0f) {
            logits = ggml_scale(ctx0, logits, df->f_logit_scale);
        }
        if (df->f_final_logit_softcapping > 0.0f) {
            logits = ggml_scale(ctx0, logits, 1.0f / df->f_final_logit_softcapping);
            logits = ggml_tanh(ctx0, logits);
            logits = ggml_scale(ctx0, logits, df->f_final_logit_softcapping);
        }
    }

    ggml_set_name(logits, "dflash_logits");
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);

    // DFlash2 selector: pack the candidate lattice as a second graph output
    ggml_tensor * lattice = nullptr;
    if (df->is_dflash2) {
        lattice = llama_dflash2_build_selector(ctx0, logits, normed, block_tokens,
                df->selector_prev, df->selector_next, df->selector_hidden,
                n_embd, df->selector_top_k);
        ggml_set_name(lattice, "dflash2_lattice");
        ggml_set_output(lattice);
        ggml_build_forward_expand(gf, lattice);
    }

    if (getenv("DFLASH_DEBUG_DUMP")) {
        fprintf(stderr, "DFLASH_GRAPH: decoder nodes=%d (budget %zu), tensors budget %zu%s\n",
                ggml_graph_n_nodes(gf), graph_size, n_tensors, df->is_dflash2 ? " [dflash2]" : "");
    }

    // Store references
    df->ctx_dec          = ctx0;
    df->gf_dec           = gf;
    df->inp_block_embs   = block_embs;
    df->inp_block_pos    = block_pos;
    df->inp_causal_mask  = causal_mask;
    df->out_logits       = logits;
    df->inp_ctx_fused = ctx_fused;
    df->inp_ctx_pos   = ctx_pos;
    df->inp_block_tokens = block_tokens;
    df->out_lattice      = lattice;

    // Allocate with gallocr (NOT backend_sched — sched produces zero outputs for this graph)
    if (df->alloc_dec) { ggml_gallocr_free(df->alloc_dec); df->alloc_dec = nullptr; }
    df->alloc_dec = ggml_gallocr_new(ggml_backend_get_default_buffer_type(df->backend));
    if (!df->alloc_dec ||
        !ggml_gallocr_reserve(df->alloc_dec, df->gf_dec) ||
        !ggml_gallocr_alloc_graph(df->alloc_dec, df->gf_dec)) {
        fprintf(stderr, "%s: failed to allocate decoder graph (ctx_len=%d)\n", __func__, ctx_len);
        return false;
    }

    df->last_decoder_ctx_len = ctx_len;
    return true;
}

static void build_attention_mask(float * mask_data, int ctx_len, int block_size) {
    // DFlash uses NON-CAUSAL (bidirectional / ENCODER_ONLY) attention within the block.
    // All positions can see all context KV and all block positions.
    // The paper (arXiv:2602.06036) and SGLang (AttentionType.ENCODER_ONLY) confirm this.
    //
    // Note: The z-lab pretrained model was trained with bidirectional attention.
    // If training your own head with causal block attention, change this to apply
    // -inf for future block positions: mask[q, kv] = -inf if kv >= ctx_len && (kv - ctx_len) > q
    const int kv_len = ctx_len + block_size;
    memset(mask_data, 0, (size_t)kv_len * block_size * sizeof(float));
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

llama_dflash * llama_dflash_init(const char * model_path, llama_context * ctx_tgt) {
    if (!model_path || !ctx_tgt) {
        fprintf(stderr, "%s: invalid arguments\n", __func__);
        return nullptr;
    }

    auto * df = new llama_dflash;
    df->ctx_tgt = ctx_tgt;

    // Default layer indices
    {
        const llama_model * model = llama_get_model(ctx_tgt);
        int n_layers = (int)model->hparams.n_layer();
        df->n_feature_layers = 5;
        for (int i = 0; i < 5; i++) {
            df->layer_indices[i] = (int)((float)(i + 1) * n_layers / 6.0f);
        }
    }

    // Load weights
    if (!load_dflash_weights(df, model_path)) {
        delete df;
        return nullptr;
    }

    // Detect GPU backend
    ggml_backend_dev_t dflash_dev = nullptr;
    ggml_backend_buffer_type_t dflash_buft = nullptr;
    {
        const llama_model * model = llama_get_model(ctx_tgt);
        ggml_tensor * probe = model->output ? model->output : model->tok_embd;
        if (probe && probe->buffer) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(probe->buffer);
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                dflash_dev  = dev;
                dflash_buft = buft;
            }
        }
    }

    // Upload weights to GPU (skip if DFLASH_CPU_ONLY is set for debugging)
    if (dflash_dev && !getenv("DFLASH_CPU_ONLY")) {
        if (!upload_weights_to_gpu(df, dflash_buft)) {
            dflash_dev  = nullptr;
            dflash_buft = nullptr;
        }
    } else if (getenv("DFLASH_CPU_ONLY")) {
        fprintf(stderr, "%s: DFLASH_CPU_ONLY: forcing CPU execution\n", __func__);
        dflash_dev = nullptr;
        dflash_buft = nullptr;
    }

    // Initialize backend on the same GPU as the target model's output (LM head)
    if (dflash_dev) {
        fprintf(stderr, "%s: DFlash backend device: %s\n", __func__, ggml_backend_dev_name(dflash_dev));
        df->backend = ggml_backend_dev_init(dflash_dev, nullptr);
    }
    if (!df->backend) {
        df->backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    if (!df->backend) {
        fprintf(stderr, "%s: failed to initialize backend\n", __func__);
        delete df;
        return nullptr;
    }
    df->buft = dflash_buft ? dflash_buft : ggml_backend_get_default_buffer_type(df->backend);

    // Create a backend scheduler with GPU + CPU (sched requires CPU as last backend)
    {
        ggml_backend_t cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_backend_t backends[] = { df->backend, cpu_backend };
        ggml_backend_buffer_type_t bufts[] = { df->buft, ggml_backend_get_default_buffer_type(cpu_backend) };
        int n_backends = (df->backend != cpu_backend) ? 2 : 1;
        df->sched_dec = ggml_backend_sched_new(backends, bufts, n_backends, 8192, false, false);
        if (!df->sched_dec) {
            fprintf(stderr, "%s: failed to create backend scheduler\n", __func__);
            delete df;
            return nullptr;
        }
    }

    // Allocate KV pool
    const int max_ctx = 4096;
    if (!df->kv_pool.init(df->n_decoder_layers, df->n_head_kv, df->head_dim, max_ctx, df->buft)) {
        fprintf(stderr, "%s: failed to allocate KV pool\n", __func__);
        llama_dflash_free(df);
        return nullptr;
    }

    // Copy target model's LM head and output_norm to DFlash's GPU context
    // (avoids cross-device tensor references in the decoder graph).
    // Use ggml_backend_buft_get_alloc_size, NOT ggml_nbytes — for quantized
    // tensors (e.g. PQ4_1 lm_head on Gemma-4) the backend may require extra
    // alignment / metadata bytes beyond the raw tensor size.  Allocating just
    // ggml_nbytes() leaves the destination buffer too small and triggers the
    // ggml_backend_tensor_alloc bound-check assertion in ggml-backend.cpp.
    {
        const llama_model * model = llama_get_model(ctx_tgt);
        ggml_backend_buffer_type_t buft = df->buft;
        if (model->output) {
            ggml_tensor * lm_gpu = ggml_dup_tensor(df->ctx_weights_gpu ? df->ctx_weights_gpu : df->ctx_weights, model->output);
            if (lm_gpu) {
                ggml_set_name(lm_gpu, "dflash.lm_head");
                size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, lm_gpu);
                ggml_backend_buffer_t lm_buf = ggml_backend_buft_alloc_buffer(buft, alloc_size);
                if (lm_buf) {
                    ggml_backend_tensor_alloc(lm_buf, lm_gpu, ggml_backend_buffer_get_base(lm_buf));
                    std::vector<uint8_t> tmp(ggml_nbytes(model->output));
                    ggml_backend_tensor_get(model->output, tmp.data(), 0, tmp.size());
                    ggml_backend_tensor_set(lm_gpu, tmp.data(), 0, tmp.size());
                    df->lm_head = lm_gpu;
                    fprintf(stderr, "%s: copied LM head to DFlash backend (%.1f MiB, alloc %.1f MiB)\n", __func__,
                            (float) ggml_nbytes(model->output) / (1024.0f * 1024.0f),
                            (float) alloc_size / (1024.0f * 1024.0f));
                } else {
                    fprintf(stderr, "%s: failed to allocate LM head buffer (%.1f MiB)\n", __func__,
                            (float) alloc_size / (1024.0f * 1024.0f));
                }
            }
        }
        if (model->output_norm && !df->out_norm) {
            ggml_tensor * norm_gpu = ggml_dup_tensor(df->ctx_weights_gpu ? df->ctx_weights_gpu : df->ctx_weights, model->output_norm);
            if (norm_gpu) {
                ggml_set_name(norm_gpu, "dflash.out_norm_tgt");
                size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, norm_gpu);
                ggml_backend_buffer_t norm_buf = ggml_backend_buft_alloc_buffer(buft, alloc_size);
                if (norm_buf) {
                    ggml_backend_tensor_alloc(norm_buf, norm_gpu, ggml_backend_buffer_get_base(norm_buf));
                    std::vector<uint8_t> tmp(ggml_nbytes(model->output_norm));
                    ggml_backend_tensor_get(model->output_norm, tmp.data(), 0, tmp.size());
                    ggml_backend_tensor_set(norm_gpu, tmp.data(), 0, tmp.size());
                    df->out_norm_tgt = norm_gpu;
                }
            }
        }
    }

    // Allocate output buffers
    df->logits_buf.resize((size_t)df->n_vocab * df->block_size, 0.0f);
    df->fused_buf.resize((size_t)df->n_embd, 0.0f);  // will be resized as needed

    fprintf(stderr, "%s: DFlash v2 initialized on %s (n_embd=%d, n_vocab=%d, n_head=%d/%d, n_ff=%d, "
            "n_layers=%d, block=%d, max_ctx=%d, kv_pool=%.1f MiB, rope_theta=%.0f%s%s, layers=[",
            __func__, dflash_dev ? "GPU" : "CPU",
            df->n_embd, df->n_vocab, df->n_head, df->n_head_kv, df->n_ff,
            df->n_decoder_layers, df->block_size, max_ctx,
            df->kv_pool.memory_bytes() / (1024.0f * 1024.0f),
            df->rope_theta,
            df->has_qk_norm ? ", qk_norm" : "",
            df->has_hidden_norm ? ", hidden_norm" : "");
    for (int i = 0; i < df->n_feature_layers; i++) {
        fprintf(stderr, "%s%d", i ? "," : "", df->layer_indices[i]);
    }
    fprintf(stderr, "], train_ctx_len=%d%s)\n", df->train_ctx_len,
            df->causal_block ? ", causal_block" : "");

    return df;
}

void llama_dflash_free(llama_dflash * df) {
    if (!df) return;

    // Decoder graph
    if (df->alloc_dec) ggml_gallocr_free(df->alloc_dec);
    if (df->sched_dec) ggml_backend_sched_free(df->sched_dec);
    if (df->ctx_dec)   ggml_free(df->ctx_dec);

    // FC graph
    if (df->alloc_fc) ggml_gallocr_free(df->alloc_fc);
    if (df->ctx_fc)   ggml_free(df->ctx_fc);

    // KV pool
    df->kv_pool.free_resources();

    // Backend
    if (df->backend) ggml_backend_free(df->backend);

    // Weight storage
    if (df->buf_weights_gpu) ggml_backend_buffer_free(df->buf_weights_gpu);
    if (df->ctx_weights_gpu) ggml_free(df->ctx_weights_gpu);
    if (df->buf_weights)     ggml_backend_buffer_free(df->buf_weights);
    if (df->ctx_weights)     ggml_free(df->ctx_weights);

    delete df;
}

void llama_dflash_reset(llama_dflash * df) {
    if (!df) return;
    df->kv_pool.reset();
    df->fused_history_len = 0;
    df->last_decoder_ctx_len = -1;
}

bool llama_dflash_materialize(llama_dflash * df,
                                    const float * features,
                                    const int32_t * positions,
                                    int n_tokens) {
    if (!df || !features || !positions || n_tokens <= 0) return false;

    if (df->kv_pool.cur_len + n_tokens > df->kv_pool.max_ctx) {
        fprintf(stderr, "%s: KV pool overflow (%d + %d > %d)\n",
                __func__, df->kv_pool.cur_len, n_tokens, df->kv_pool.max_ctx);
        return false;
    }

    // Debug: dump raw input features (pre-FC) for cross-checking with Python
    if (getenv("DFLASH_DEBUG_DUMP")) {
        const int feat_dim = df->n_feature_layers * df->n_embd;
        FILE * f = fopen("/tmp/dflash_cpp_features.bin", "wb");
        if (f) {
            fwrite(features, sizeof(float), (size_t) feat_dim * n_tokens, f);
            fclose(f);
            fprintf(stderr, "DFLASH_MAT: saved %d input features (feat_dim=%d) to /tmp/dflash_cpp_features.bin\n",
                    n_tokens, feat_dim);
        }
        FILE * fp = fopen("/tmp/dflash_cpp_positions.bin", "wb");
        if (fp) {
            fwrite(positions, sizeof(int32_t), n_tokens, fp);
            fclose(fp);
        }
    }

    // 1. FC projection: features -> fused
    if (!compute_fc(df, features, n_tokens)) return false;

    // 2. Per-layer KV materialization
    for (int l = 0; l < df->n_decoder_layers; l++) {
        if (!materialize_layer(df, l, df->fused_buf.data(), positions, n_tokens)) {
            return false;
        }
    }

    df->kv_pool.cur_len += n_tokens;
    return true;
}

float * llama_dflash_decode(llama_dflash * df,
                                  const llama_token * block_tokens,
                                  int base_pos) {
    if (!df || !block_tokens) return nullptr;

    const int pool_len   = df->kv_pool.cur_len;
    const int block_size = df->block_size;
    const int n_embd     = df->n_embd;

    // Use the training ctx_len: pass the last train_ctx_len fused vectors as context
    const int train_ctx = df->train_ctx_len;
    const int hist_len = df->fused_history_len;
    const int ctx_len = (hist_len >= train_ctx) ? train_ctx : (hist_len > 0 ? hist_len : 0);

    // 1. Rebuild decoder graph if ctx_len changed
    if (ctx_len != df->last_decoder_ctx_len) {
        if (!build_decoder_graph(df, ctx_len)) {
            fprintf(stderr, "%s: failed to build decoder graph (ctx_len=%d)\n", __func__, ctx_len);
            return nullptr;
        }
    }

    // 2. Prepare all input data in local buffers
    const llama_model * tgt_model = llama_get_model(df->ctx_tgt);
    std::vector<float> emb_buf((size_t)n_embd * block_size);
    for (int i = 0; i < block_size; i++) {
        if (!embed_token(tgt_model, block_tokens[i], emb_buf.data() + (size_t)i * n_embd, n_embd)) {
            return nullptr;
        }
    }
    // Block positions match training: [ctx_len, ctx_len+1, ..., ctx_len+block_size-1]
    std::vector<int32_t> pos_buf(block_size);
    for (int i = 0; i < block_size; i++) pos_buf[i] = ctx_len + i;

    // Context: last ctx_len fused vectors from history
    const float * ctx_fused_ptr = nullptr;
    std::vector<int32_t> ctx_pos_buf;
    if (ctx_len > 0 && hist_len > 0) {
        const int ctx_start = hist_len - ctx_len;
        ctx_fused_ptr = df->fused_history.data() + (size_t)ctx_start * n_embd;
        // Context positions match training: [0, 1, ..., ctx_len-1]
        ctx_pos_buf.resize(ctx_len);
        for (int i = 0; i < ctx_len; i++) ctx_pos_buf[i] = i;
    }

    // Causal mask: block pos i sees all context + block 0..i
    std::vector<float> mask_buf;
    if (df->inp_causal_mask && ctx_len > 0) {
        const int kv_len_mask = ctx_len + block_size;
        mask_buf.resize((size_t)kv_len_mask * block_size);
        for (int q = 0; q < block_size; q++) {
            for (int kv = 0; kv < kv_len_mask; kv++) {
                float val = 0.0f;
                if (kv >= ctx_len && kv > ctx_len + q) {
                    val = -INFINITY;
                }
                mask_buf[(size_t)q * kv_len_mask + kv] = val;
            }
        }
    }

    // 3. Set inputs and compute (gallocr allocated during build_decoder_graph)
    // Set inputs
    ggml_backend_tensor_set(df->inp_block_embs, emb_buf.data(), 0,
        emb_buf.size() * sizeof(float));
    ggml_backend_tensor_set(df->inp_block_pos, pos_buf.data(), 0,
        pos_buf.size() * sizeof(int32_t));
    if (df->inp_causal_mask && !mask_buf.empty()) {
        ggml_backend_tensor_set(df->inp_causal_mask, mask_buf.data(), 0,
            mask_buf.size() * sizeof(float));
    }
    if (ctx_fused_ptr && df->inp_ctx_fused) {
        ggml_backend_tensor_set(df->inp_ctx_fused, ctx_fused_ptr, 0,
            (size_t)n_embd * ctx_len * sizeof(float));
        ggml_backend_tensor_set(df->inp_ctx_pos, ctx_pos_buf.data(), 0,
            ctx_pos_buf.size() * sizeof(int32_t));
    }
    if (df->inp_block_tokens) {
        static_assert(sizeof(llama_token) == sizeof(int32_t), "token width");
        ggml_backend_tensor_set(df->inp_block_tokens, block_tokens, 0,
            (size_t)block_size * sizeof(int32_t));
    }

    // Compute
    enum ggml_status status = ggml_backend_graph_compute(df->backend, df->gf_dec);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: decoder graph compute failed (status %d)\n", __func__, (int)status);
        return nullptr;
    }

    // 7. Read logits
    ggml_backend_tensor_get(df->out_logits, df->logits_buf.data(), 0,
        (size_t)df->n_vocab * block_size * sizeof(float));

    // DFlash2: read the selector lattice
    if (df->out_lattice) {
        df->lattice_buf.resize((size_t)n_embd * block_size);
        ggml_backend_tensor_get(df->out_lattice, df->lattice_buf.data(), 0,
            (size_t)n_embd * block_size * sizeof(float));

        if (getenv("DFLASH_DEBUG_DUMP")) {
            FILE * f = fopen("/tmp/dflash_cpp_lattice.bin", "wb");
            if (f) {
                fwrite(df->lattice_buf.data(), sizeof(float), (size_t)n_embd * block_size, f);
                fclose(f);
                fprintf(stderr, "DFLASH_DEC: saved lattice [%d, %d] to /tmp/dflash_cpp_lattice.bin\n",
                        block_size, n_embd);
            }
        }
    }

    // (debug outputs removed — using sched which manages tensor buffers)

    // Debug: dump logits for pos 1 (first draft position)
    if (getenv("DFLASH_DEBUG_DUMP")) {
        const float * pos1_logits = df->logits_buf.data() + (size_t)1 * df->n_vocab;
        // Find top 5
        std::vector<std::pair<float, int>> scored(df->n_vocab);
        for (int v = 0; v < df->n_vocab; v++) scored[v] = {pos1_logits[v], v};
        std::partial_sort(scored.begin(), scored.begin() + 5, scored.end(),
            [](const auto & a, const auto & b) { return a.first > b.first; });
        fprintf(stderr, "DFLASH_DEC: logits pos[1] top5: ");
        for (int i = 0; i < 5; i++) fprintf(stderr, "[%d: %.2f] ", scored[i].second, scored[i].first);
        fprintf(stderr, "\n");

        // Save logits + block tokens for Python parity comparison
        FILE * fl = fopen("/tmp/dflash_cpp_logits.bin", "wb");
        if (fl) {
            fwrite(df->logits_buf.data(), sizeof(float),
                   (size_t) df->n_vocab * df->block_size, fl);
            fclose(fl);
            fprintf(stderr, "DFLASH_DEC: saved logits [%d, %d] to /tmp/dflash_cpp_logits.bin\n",
                    df->block_size, df->n_vocab);
        }
        FILE * ft = fopen("/tmp/dflash_cpp_block_tokens.bin", "wb");
        if (ft) {
            fwrite(block_tokens, sizeof(llama_token), df->block_size, ft);
            fclose(ft);
        }
    }

    return df->logits_buf.data();
}

// Getters
int32_t llama_dflash_get_block_size(const llama_dflash * df) {
    return df ? df->block_size : 0;
}

const int32_t * llama_dflash_get_layer_indices(const llama_dflash * df) {
    return df ? df->layer_indices : nullptr;
}

int32_t llama_dflash_get_n_feature_layers(const llama_dflash * df) {
    return df ? df->n_feature_layers : 0;
}

int32_t llama_dflash_get_n_embd(const llama_dflash * df) {
    return df ? df->n_embd : 0;
}

int32_t llama_dflash_get_mask_token_id(const llama_dflash * df) {
    return df ? df->mask_token_id : 0;
}

int32_t llama_dflash_get_kv_len(const llama_dflash * df) {
    return df ? df->kv_pool.cur_len : 0;
}

// DFlash2 (selector)
bool llama_dflash_is_dflash2(const llama_dflash * df) {
    return df ? df->is_dflash2 : false;
}

int32_t llama_dflash_get_selector_top_k(const llama_dflash * df) {
    return (df && df->is_dflash2) ? df->selector_top_k : 0;
}

const float * llama_dflash_get_lattice(const llama_dflash * df) {
    return (df && df->is_dflash2 && !df->lattice_buf.empty()) ? df->lattice_buf.data() : nullptr;
}
