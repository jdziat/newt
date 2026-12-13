#include "llama-deagle.h"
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
// DEagle: Hybrid EAGLE3 + DFlash block-parallel speculative decoding
//
// Architecture:
//   1. FC: concat layer features [feat_dim] -> fused [n_embd]
//      + optional hidden_norm (rms_norm * weight)
//   2. Block decoder (N transformer layers):
//      Input: block token embeddings [n_embd, block_size]
//      Context: fused feature vector injected as context token
//      Bidirectional attention within block + cross-attention to context
//      -> logits [n_vocab, block_size]
//
// Configurable via GGUF metadata:
//   n_decoder_layers=1, block_size=8   -> Variant C (batched EAGLE3)
//   n_decoder_layers=2-3, block_size=8 -> Variant B (lightweight)
//   n_decoder_layers=5, block_size=16  -> Variant A (full DFlash-style)
// ---------------------------------------------------------------------------

struct llama_deagle {
    llama_context * ctx_tgt = nullptr;

    static constexpr int MAX_FEATURE_LAYERS = 8;
    static constexpr int MAX_DECODER_LAYERS = 16;

    // Model hyperparameters
    int n_embd = 0, n_vocab = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_ff = 0;
    float norm_eps = 1e-6f;
    int n_feature_layers = 3;
    int n_decoder_layers = 1;
    int block_size = 8;
    int32_t layer_indices[MAX_FEATURE_LAYERS] = {};

    float rope_theta = 10000.0f;
    int32_t mask_token_id = 0;
    bool has_qk_norm    = false;
    bool has_hidden_norm = false;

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
    };

    // Global weights
    ggml_tensor * fc_w        = nullptr;  // [feat_dim, n_embd]
    ggml_tensor * pos_embd    = nullptr;  // [n_embd, block_size] learned position embeddings
    ggml_tensor * out_norm    = nullptr;  // output norm (optional, else use target's)
    ggml_tensor * hidden_norm = nullptr;  // post-FC norm (optional)

    decoder_layer layers[MAX_DECODER_LAYERS];

    // Weight storage
    ggml_context * ctx_weights     = nullptr;
    ggml_backend_buffer_t buf_weights     = nullptr;
    ggml_context * ctx_weights_gpu = nullptr;
    ggml_backend_buffer_t buf_weights_gpu = nullptr;

    // Copies of target model tensors (on DEagle's GPU)
    ggml_tensor * lm_head      = nullptr;
    ggml_tensor * out_norm_tgt = nullptr;

    // GPU backend
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;

    // FC graph
    ggml_gallocr_t alloc_fc    = nullptr;
    ggml_context * ctx_fc      = nullptr;
    ggml_cgraph  * gf_fc       = nullptr;
    ggml_tensor  * inp_features = nullptr;
    ggml_tensor  * out_fused    = nullptr;

    // Decoder graph (gallocr — single backend, avoids sched tensor splitting)
    ggml_gallocr_t alloc_dec   = nullptr;
    ggml_context * ctx_dec     = nullptr;
    ggml_cgraph  * gf_dec      = nullptr;

    // Decoder I/O tensors
    ggml_tensor * inp_block_embs  = nullptr;  // [n_embd, block_size]
    ggml_tensor * inp_block_pos   = nullptr;  // [block_size]
    ggml_tensor * inp_ctx_fused   = nullptr;  // [n_embd, 1] context feature
    ggml_tensor * inp_ctx_pos     = nullptr;  // [1] context position
    ggml_tensor * inp_causal_mask = nullptr;  // [kv_len, block_size] causal mask
    ggml_tensor * out_logits      = nullptr;  // [n_vocab, block_size]
    bool decoder_built = false;

    // CPU buffers
    std::vector<float> logits_buf;
    std::vector<float> fused_buf;
};

// ---------------------------------------------------------------------------
// Embed one token row from tok_embd (CPU-side dequant)
// ---------------------------------------------------------------------------
static bool embed_token(const llama_model * model, llama_token token, float * out, int n_embd) {
    ggml_tensor * tok_embd = model->tok_embd;

    const bool is_host = !tok_embd->buffer ||
        ggml_backend_buft_is_host(ggml_backend_buffer_get_type(tok_embd->buffer));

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
    } else {
        const auto * type_traits = ggml_get_type_traits(tok_embd->type);
        if (!type_traits->to_float) {
            fprintf(stderr, "%s: unsupported tok_embd type: %s\n", __func__, ggml_type_name(tok_embd->type));
            return false;
        }
        const size_t blk_size  = ggml_blck_size(tok_embd->type);
        const size_t type_size = ggml_type_size(tok_embd->type);
        const size_t row_size  = (n_embd / blk_size) * type_size;
        std::vector<uint8_t> row_buf(row_size);
        if (is_host && tok_embd->data) {
            memcpy(row_buf.data(), (const uint8_t *)tok_embd->data + (int64_t)token * row_size, row_size);
        } else {
            ggml_backend_tensor_get(tok_embd, row_buf.data(), (int64_t)token * row_size, row_size);
        }
        type_traits->to_float(row_buf.data(), out, n_embd);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Load DEagle weights from GGUF
// ---------------------------------------------------------------------------
static bool load_deagle_weights(llama_deagle * de, const char * model_path) {
    struct gguf_init_params gguf_params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    struct gguf_context * gguf_ctx = gguf_init_from_file(model_path, gguf_params);
    if (!gguf_ctx) {
        fprintf(stderr, "%s: failed to open GGUF file: %s\n", __func__, model_path);
        return false;
    }

    // Read layer indices
    {
        int64_t key_id = gguf_find_key(gguf_ctx, "deagle.layer_indices");
        if (key_id >= 0) {
            size_t n = gguf_get_arr_n(gguf_ctx, key_id);
            if (n > 0 && n <= (size_t)llama_deagle::MAX_FEATURE_LAYERS) {
                const int32_t * arr = (const int32_t *)gguf_get_arr_data(gguf_ctx, key_id);
                de->n_feature_layers = (int)n;
                for (size_t i = 0; i < n; i++) {
                    de->layer_indices[i] = arr[i];
                }
            }
        }
        int64_t key_id2 = gguf_find_key(gguf_ctx, "deagle.n_feature_layers");
        if (key_id2 >= 0) {
            de->n_feature_layers = (int)gguf_get_val_u32(gguf_ctx, key_id2);
        }
    }

    // Read hyperparameters (fall back to target model)
    {
        const llama_model * model = llama_get_model(de->ctx_tgt);
        const auto & hp = model->hparams;

        de->n_embd    = (int)hp.n_embd;
        de->n_vocab   = (int)model->vocab.n_tokens();
        de->n_head    = (int)hp.n_head();
        de->n_head_kv = (int)hp.n_head_kv();
        de->n_ff      = (int)hp.n_ff();
        de->head_dim  = de->n_embd / de->n_head;
        de->norm_eps  = hp.f_norm_rms_eps;
        de->rope_theta = hp.rope_freq_base_train;

        int64_t key_id;
        key_id = gguf_find_key(gguf_ctx, "deagle.hidden_size");
        if (key_id >= 0) { de->n_embd = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "deagle.n_head");
        if (key_id >= 0) { de->n_head = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "deagle.n_head_kv");
        if (key_id >= 0) { de->n_head_kv = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "deagle.n_ff");
        if (key_id >= 0) { de->n_ff = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "deagle.norm_eps");
        if (key_id >= 0) { de->norm_eps = gguf_get_val_f32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "deagle.n_decoder_layers");
        if (key_id >= 0) { de->n_decoder_layers = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "deagle.block_size");
        if (key_id >= 0) { de->block_size = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "deagle.rope_theta");
        if (key_id >= 0) { de->rope_theta = gguf_get_val_f32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "deagle.head_dim");
        if (key_id >= 0) { de->head_dim = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "deagle.mask_token_id");
        if (key_id >= 0) { de->mask_token_id = (int32_t)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "deagle.has_qk_norm");
        if (key_id >= 0) { de->has_qk_norm = gguf_get_val_bool(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "deagle.has_hidden_norm");
        if (key_id >= 0) { de->has_hidden_norm = gguf_get_val_bool(gguf_ctx, key_id); }

        if (de->head_dim == 0) { de->head_dim = de->n_embd / de->n_head; }
    }

    if (de->n_decoder_layers > llama_deagle::MAX_DECODER_LAYERS) {
        fprintf(stderr, "%s: n_decoder_layers=%d exceeds max %d\n",
                __func__, de->n_decoder_layers, llama_deagle::MAX_DECODER_LAYERS);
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

    auto find = [&](const char * name) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(ctx_data, name);
        if (!t) {
            fprintf(stderr, "%s: warning: tensor '%s' not found in %s\n", __func__, name, model_path);
        }
        return t;
    };

    auto find_opt = [&](const char * name) -> ggml_tensor * {
        return ggml_get_tensor(ctx_data, name);
    };

    de->fc_w        = find("deagle.fc.weight");
    de->pos_embd    = find("deagle.pos_embd.weight");
    de->out_norm    = find_opt("deagle.output_norm.weight");
    de->hidden_norm = find_opt("deagle.hidden_norm.weight");

    char name_buf[128];
    for (int i = 0; i < de->n_decoder_layers; i++) {
        auto & layer = de->layers[i];

        snprintf(name_buf, sizeof(name_buf), "deagle.decoder.blk.%d.attn_norm.weight", i);
        layer.attn_norm = find(name_buf);
        snprintf(name_buf, sizeof(name_buf), "deagle.decoder.blk.%d.attn_q.weight", i);
        layer.attn_q    = find(name_buf);
        snprintf(name_buf, sizeof(name_buf), "deagle.decoder.blk.%d.attn_k.weight", i);
        layer.attn_k    = find(name_buf);
        snprintf(name_buf, sizeof(name_buf), "deagle.decoder.blk.%d.attn_v.weight", i);
        layer.attn_v    = find(name_buf);
        snprintf(name_buf, sizeof(name_buf), "deagle.decoder.blk.%d.attn_output.weight", i);
        layer.attn_out  = find(name_buf);
        snprintf(name_buf, sizeof(name_buf), "deagle.decoder.blk.%d.attn_q_norm.weight", i);
        layer.attn_q_norm = find_opt(name_buf);
        snprintf(name_buf, sizeof(name_buf), "deagle.decoder.blk.%d.attn_k_norm.weight", i);
        layer.attn_k_norm = find_opt(name_buf);
        snprintf(name_buf, sizeof(name_buf), "deagle.decoder.blk.%d.ffn_norm.weight", i);
        layer.ffn_norm  = find(name_buf);
        snprintf(name_buf, sizeof(name_buf), "deagle.decoder.blk.%d.ffn_gate.weight", i);
        layer.ffn_gate  = find(name_buf);
        snprintf(name_buf, sizeof(name_buf), "deagle.decoder.blk.%d.ffn_up.weight", i);
        layer.ffn_up    = find(name_buf);
        snprintf(name_buf, sizeof(name_buf), "deagle.decoder.blk.%d.ffn_down.weight", i);
        layer.ffn_down  = find(name_buf);
    }

    if (!de->fc_w) {
        fprintf(stderr, "%s: missing required tensor deagle.fc.weight\n", __func__);
        gguf_free(gguf_ctx);
        return false;
    }

    for (int i = 0; i < de->n_decoder_layers; i++) {
        const auto & layer = de->layers[i];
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
    }

    de->ctx_weights = ctx_data;
    gguf_free(gguf_ctx);
    return true;
}

// ---------------------------------------------------------------------------
// Upload weights to GPU
// ---------------------------------------------------------------------------
static bool upload_weights_to_gpu(llama_deagle * de, ggml_backend_buffer_type_t buft) {
    int n_tensors = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(de->ctx_weights); t;
         t = ggml_get_next_tensor(de->ctx_weights, t)) {
        n_tensors++;
    }

    size_t ctx_size = (size_t)(n_tensors + 4) * ggml_tensor_overhead();
    ggml_init_params params = { ctx_size, nullptr, true };
    ggml_context * ctx_gpu = ggml_init(params);
    if (!ctx_gpu) return false;

    for (ggml_tensor * t = ggml_get_first_tensor(de->ctx_weights); t;
         t = ggml_get_next_tensor(de->ctx_weights, t)) {
        ggml_tensor * t_gpu = ggml_dup_tensor(ctx_gpu, t);
        ggml_set_name(t_gpu, ggml_get_name(t));
    }

    ggml_backend_buffer_t gpu_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_gpu, buft);
    if (!gpu_buf) {
        ggml_free(ctx_gpu);
        return false;
    }

    for (ggml_tensor * t_cpu = ggml_get_first_tensor(de->ctx_weights); t_cpu;
         t_cpu = ggml_get_next_tensor(de->ctx_weights, t_cpu)) {
        ggml_tensor * t_gpu = ggml_get_tensor(ctx_gpu, ggml_get_name(t_cpu));
        if (t_gpu && t_cpu->data) {
            ggml_backend_tensor_set(t_gpu, t_cpu->data, 0, ggml_nbytes(t_cpu));
        }
    }

    auto remap = [&](ggml_tensor *& ptr) {
        if (ptr) {
            ggml_tensor * gpu_t = ggml_get_tensor(ctx_gpu, ggml_get_name(ptr));
            if (gpu_t) { ptr = gpu_t; }
        }
    };

    remap(de->fc_w);
    remap(de->pos_embd);
    remap(de->out_norm);
    remap(de->hidden_norm);
    for (int i = 0; i < de->n_decoder_layers; i++) {
        auto & layer = de->layers[i];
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
    }

    de->ctx_weights_gpu = ctx_gpu;
    de->buf_weights_gpu = gpu_buf;

    size_t gpu_size = ggml_backend_buffer_get_size(gpu_buf);
    fprintf(stderr, "%s: uploaded %d DEagle weight tensors to GPU (%.1f MiB)\n",
            __func__, n_tensors, (float)gpu_size / (1024.0f * 1024.0f));
    return true;
}

// ---------------------------------------------------------------------------
// FC graph: features [feat_dim] -> fused [n_embd]
// ---------------------------------------------------------------------------
static bool build_fc_graph(llama_deagle * de) {
    const int n_embd = de->n_embd;
    const int feat_dim = de->n_feature_layers * n_embd;

    const size_t graph_size = 32;
    struct ggml_init_params params = {
        ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(graph_size, false),
        nullptr, true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) return false;

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    ggml_tensor * features = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, feat_dim);
    ggml_set_name(features, "features");
    ggml_set_input(features);

    // FC: fc_w [feat_dim, n_embd] x features [feat_dim, 1] -> [n_embd, 1]
    ggml_tensor * f2d = ggml_reshape_2d(ctx0, features, feat_dim, 1);
    ggml_tensor * fused = ggml_mul_mat(ctx0, de->fc_w, f2d);
    fused = ggml_reshape_1d(ctx0, fused, n_embd);

    // Optional hidden_norm
    if (de->hidden_norm) {
        fused = ggml_rms_norm(ctx0, fused, de->norm_eps);
        fused = ggml_mul(ctx0, fused, de->hidden_norm);
    }

    ggml_set_name(fused, "fused");
    ggml_set_output(fused);
    ggml_build_forward_expand(gf, fused);

    de->ctx_fc       = ctx0;
    de->gf_fc        = gf;
    de->inp_features = features;
    de->out_fused    = fused;

    return true;
}

// ---------------------------------------------------------------------------
// Decoder graph: block tokens + context fused feature -> logits
// Block tokens attend to each other (bidirectional) and to the context token.
// ---------------------------------------------------------------------------
static bool build_decoder_graph(llama_deagle * de) {
    const int n_embd       = de->n_embd;
    const int block_size   = de->block_size;
    const int n_head       = de->n_head;
    const int n_head_kv    = de->n_head_kv;
    const int head_dim     = de->head_dim;
    const float norm_eps   = de->norm_eps;
    const float rope_theta = de->rope_theta;
    const int kv_len       = 1 + block_size;  // 1 context + block_size tokens

    // Determine LM head / output norm
    const llama_model * model = llama_get_model(de->ctx_tgt);
    ggml_tensor * lm_head_w  = de->lm_head ? de->lm_head : model->output;
    ggml_tensor * out_norm_w = de->out_norm ? de->out_norm
                             : (de->out_norm_tgt ? de->out_norm_tgt : model->output_norm);
    if (!lm_head_w) {
        fprintf(stderr, "%s: missing lm_head weights\n", __func__);
        return false;
    }

    // Free previous
    if (de->ctx_dec) { ggml_free(de->ctx_dec); de->ctx_dec = nullptr; }

    const size_t graph_size = (size_t)(de->n_decoder_layers * 80 + 128);
    const size_t n_tensors  = (size_t)(de->n_decoder_layers * 100 + 128);
    struct ggml_init_params params = {
        ggml_tensor_overhead() * n_tensors + ggml_graph_overhead_custom(graph_size, false),
        nullptr, true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) return false;

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // --- Inputs ---
    // Block token embeddings [n_embd, block_size]
    ggml_tensor * block_embs = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, block_size);
    ggml_set_name(block_embs, "block_embs");
    ggml_set_input(block_embs);

    // Block positions [block_size]
    ggml_tensor * block_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, block_size);
    ggml_set_name(block_pos, "block_pos");
    ggml_set_input(block_pos);

    // Context: fused feature vector [n_embd, 1]
    ggml_tensor * ctx_fused = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, 1);
    ggml_set_name(ctx_fused, "ctx_fused");
    ggml_set_input(ctx_fused);

    // Context position [1] (always 0)
    ggml_tensor * ctx_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(ctx_pos, "ctx_pos");
    ggml_set_input(ctx_pos);

    // Causal mask [kv_len, block_size] — context always visible, block positions causal
    ggml_tensor * causal_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kv_len, block_size);
    ggml_set_name(causal_mask, "causal_mask");
    ggml_set_input(causal_mask);

    // Mark weight tensors as inputs
    for (int il = 0; il < de->n_decoder_layers; il++) {
        const auto & layer = de->layers[il];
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
    }
    if (de->pos_embd) ggml_set_input(de->pos_embd);
    if (out_norm_w) ggml_set_input(out_norm_w);
    if (lm_head_w)  ggml_set_input(lm_head_w);

    // --- Add learned position embeddings to block tokens ---
    // x = emb(token) + pos_embd[position]
    // Context comes purely through cross-attention (K/V from fused), not added to embeddings
    ggml_tensor * x = block_embs;
    if (de->pos_embd) {
        x = ggml_add(ctx0, x, de->pos_embd);
    }
    const float attn_scale = 1.0f / sqrtf((float)head_dim);

    for (int il = 0; il < de->n_decoder_layers; il++) {
        const auto & layer = de->layers[il];

        // Pre-norm
        ggml_tensor * x_norm = ggml_rms_norm(ctx0, x, norm_eps);
        x_norm = ggml_mul(ctx0, x_norm, layer.attn_norm);

        // Q from block tokens: [head_dim * n_head, block_size]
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

        // K/V from context fused feature
        ggml_tensor * k_ctx = ggml_mul_mat(ctx0, layer.attn_k, ctx_fused);
        k_ctx = ggml_reshape_3d(ctx0, k_ctx, head_dim, n_head_kv, 1);
        if (layer.attn_k_norm) {
            k_ctx = ggml_rms_norm(ctx0, k_ctx, norm_eps);
            k_ctx = ggml_mul(ctx0, k_ctx, layer.attn_k_norm);
        }
        k_ctx = ggml_rope_ext(ctx0, k_ctx, ctx_pos, nullptr,
            head_dim, 0, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        ggml_tensor * v_ctx = ggml_mul_mat(ctx0, layer.attn_v, ctx_fused);
        v_ctx = ggml_reshape_3d(ctx0, v_ctx, head_dim, n_head_kv, 1);

        // Concat K/V: [context, block] along sequence dim
        ggml_tensor * k_full = ggml_concat(ctx0, k_ctx, k_block, 2);
        ggml_tensor * v_full = ggml_concat(ctx0, v_ctx, v_block, 2);

        // GQA: repeat K/V heads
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

        // Reshape + permute for attention
        ggml_tensor * q4 = ggml_reshape_4d(ctx0, q, head_dim, n_head, block_size, 1);
        ggml_tensor * k4 = ggml_reshape_4d(ctx0, k_for_attn, head_dim, n_head, kv_len, 1);
        ggml_tensor * v4 = ggml_reshape_4d(ctx0, v_for_attn, head_dim, n_head, kv_len, 1);

        q4 = ggml_permute(ctx0, q4, 0, 2, 1, 3);  // [head_dim, block_size, n_head, 1]
        k4 = ggml_permute(ctx0, k4, 0, 2, 1, 3);  // [head_dim, kv_len, n_head, 1]
        v4 = ggml_permute(ctx0, v4, 0, 2, 1, 3);  // [head_dim, kv_len, n_head, 1]

        // KQ = K^T @ Q
        ggml_tensor * kq = ggml_mul_mat(ctx0, k4, q4);
        ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
        kq = ggml_scale(ctx0, kq, attn_scale);

        // Causal attention within block — each position sees context + preceding positions
        kq = ggml_add(ctx0, kq, causal_mask);
        kq = ggml_soft_max(ctx0, kq);

        // V @ softmax(KQ)
        v4 = ggml_cont(ctx0, ggml_transpose(ctx0, v4));
        ggml_tensor * kqv = ggml_mul_mat(ctx0, v4, kq);

        // Permute back + reshape
        ggml_tensor * attn = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
        attn = ggml_cont(ctx0, attn);
        attn = ggml_reshape_2d(ctx0, attn, n_head * head_dim, block_size);

        // Output projection + residual
        attn = ggml_mul_mat(ctx0, layer.attn_out, attn);
        x = ggml_add(ctx0, x, attn);

        // FFN
        ggml_tensor * x_ffn = ggml_rms_norm(ctx0, x, norm_eps);
        x_ffn = ggml_mul(ctx0, x_ffn, layer.ffn_norm);
        ggml_tensor * gate = ggml_mul_mat(ctx0, layer.ffn_gate, x_ffn);
        gate = ggml_silu(ctx0, gate);
        ggml_tensor * up = ggml_mul_mat(ctx0, layer.ffn_up, x_ffn);
        gate = ggml_mul(ctx0, gate, up);
        ggml_tensor * ffn_out = ggml_mul_mat(ctx0, layer.ffn_down, gate);
        x = ggml_add(ctx0, x, ffn_out);
    }

    // Output: LM Head
    ggml_tensor * logits;
    if (out_norm_w) {
        ggml_tensor * normed = ggml_rms_norm(ctx0, x, norm_eps);
        normed = ggml_mul(ctx0, normed, out_norm_w);
        logits = ggml_mul_mat(ctx0, lm_head_w, normed);
    } else {
        logits = ggml_mul_mat(ctx0, lm_head_w, x);
    }
    ggml_set_name(logits, "deagle_logits");
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);

    de->ctx_dec         = ctx0;
    de->gf_dec          = gf;
    de->inp_block_embs  = block_embs;
    de->inp_block_pos   = block_pos;
    de->inp_ctx_fused   = ctx_fused;
    de->inp_ctx_pos     = ctx_pos;
    de->inp_causal_mask = causal_mask;
    de->out_logits      = logits;

    // Allocate decoder graph with gallocr (single backend)
    if (de->alloc_dec) { ggml_gallocr_free(de->alloc_dec); }
    de->alloc_dec = ggml_gallocr_new(ggml_backend_get_default_buffer_type(de->backend));
    if (!de->alloc_dec ||
        !ggml_gallocr_reserve(de->alloc_dec, de->gf_dec) ||
        !ggml_gallocr_alloc_graph(de->alloc_dec, de->gf_dec)) {
        fprintf(stderr, "%s: failed to allocate decoder graph\n", __func__);
        return false;
    }

    de->decoder_built = true;
    return true;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

llama_deagle * llama_deagle_init(const char * model_path, llama_context * ctx_tgt) {
    if (!model_path || !ctx_tgt) {
        fprintf(stderr, "%s: invalid arguments\n", __func__);
        return nullptr;
    }

    auto * de = new llama_deagle;
    de->ctx_tgt = ctx_tgt;

    // Default layer indices (EAGLE3 style: 1/4, 1/2, 3/4)
    {
        const llama_model * model = llama_get_model(ctx_tgt);
        int n_layers = (int)model->hparams.n_layer;
        de->n_feature_layers = 3;
        de->layer_indices[0] = n_layers / 4;
        de->layer_indices[1] = n_layers / 2;
        de->layer_indices[2] = (3 * n_layers) / 4;
    }

    // Load weights
    if (!load_deagle_weights(de, model_path)) {
        delete de;
        return nullptr;
    }

    // Detect GPU backend
    ggml_backend_dev_t deagle_dev = nullptr;
    ggml_backend_buffer_type_t deagle_buft = nullptr;
    {
        const llama_model * model = llama_get_model(ctx_tgt);
        ggml_tensor * probe = model->output ? model->output : model->tok_embd;
        if (probe && probe->buffer) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(probe->buffer);
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                deagle_dev  = dev;
                deagle_buft = buft;
            }
        }
    }

    // Upload weights to GPU
    if (deagle_dev) {
        if (!upload_weights_to_gpu(de, deagle_buft)) {
            deagle_dev  = nullptr;
            deagle_buft = nullptr;
        }
    }

    // Initialize backend
    if (deagle_dev) {
        de->backend = ggml_backend_dev_init(deagle_dev, nullptr);
    }
    if (!de->backend) {
        de->backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    if (!de->backend) {
        fprintf(stderr, "%s: failed to initialize backend\n", __func__);
        llama_deagle_free(de);
        return nullptr;
    }
    de->buft = deagle_buft ? deagle_buft : ggml_backend_get_default_buffer_type(de->backend);

    // Decoder graph allocator will be created in build_decoder_graph

    // Copy target model's LM head and output_norm to DEagle's GPU
    {
        const llama_model * model = llama_get_model(ctx_tgt);
        if (model->output) {
            ggml_tensor * lm_gpu = ggml_dup_tensor(
                de->ctx_weights_gpu ? de->ctx_weights_gpu : de->ctx_weights, model->output);
            if (lm_gpu) {
                ggml_set_name(lm_gpu, "deagle.lm_head");
                ggml_backend_buffer_t lm_buf = ggml_backend_alloc_buffer(de->backend, ggml_nbytes(model->output));
                if (lm_buf) {
                    ggml_backend_tensor_alloc(lm_buf, lm_gpu, ggml_backend_buffer_get_base(lm_buf));
                    std::vector<uint8_t> tmp(ggml_nbytes(model->output));
                    ggml_backend_tensor_get(model->output, tmp.data(), 0, tmp.size());
                    ggml_backend_tensor_set(lm_gpu, tmp.data(), 0, tmp.size());
                    de->lm_head = lm_gpu;
                    fprintf(stderr, "%s: copied LM head to DEagle backend (%.1f MiB)\n", __func__,
                            (float)ggml_nbytes(model->output) / (1024.0f * 1024.0f));
                }
            }
        }
        if (model->output_norm && !de->out_norm) {
            ggml_tensor * norm_gpu = ggml_dup_tensor(
                de->ctx_weights_gpu ? de->ctx_weights_gpu : de->ctx_weights, model->output_norm);
            if (norm_gpu) {
                ggml_set_name(norm_gpu, "deagle.out_norm_tgt");
                ggml_backend_buffer_t norm_buf = ggml_backend_alloc_buffer(de->backend, ggml_nbytes(model->output_norm));
                if (norm_buf) {
                    ggml_backend_tensor_alloc(norm_buf, norm_gpu, ggml_backend_buffer_get_base(norm_buf));
                    std::vector<uint8_t> tmp(ggml_nbytes(model->output_norm));
                    ggml_backend_tensor_get(model->output_norm, tmp.data(), 0, tmp.size());
                    ggml_backend_tensor_set(norm_gpu, tmp.data(), 0, tmp.size());
                    de->out_norm_tgt = norm_gpu;
                }
            }
        }
    }

    // Build FC graph
    if (!build_fc_graph(de)) {
        fprintf(stderr, "%s: failed to build FC graph\n", __func__);
        llama_deagle_free(de);
        return nullptr;
    }

    // Allocate FC graph
    de->alloc_fc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(de->backend));
    if (!de->alloc_fc ||
        !ggml_gallocr_reserve(de->alloc_fc, de->gf_fc) ||
        !ggml_gallocr_alloc_graph(de->alloc_fc, de->gf_fc)) {
        fprintf(stderr, "%s: failed to allocate FC graph\n", __func__);
        llama_deagle_free(de);
        return nullptr;
    }

    // Build decoder graph
    if (!build_decoder_graph(de)) {
        fprintf(stderr, "%s: failed to build decoder graph\n", __func__);
        llama_deagle_free(de);
        return nullptr;
    }

    // Allocate output buffers
    de->logits_buf.resize((size_t)de->n_vocab * de->block_size, 0.0f);
    de->fused_buf.resize(de->n_embd, 0.0f);

    fprintf(stderr, "%s: DEagle initialized on %s (n_embd=%d, n_vocab=%d, n_head=%d/%d, n_ff=%d, "
            "n_decoder_layers=%d, block_size=%d, n_feature_layers=%d%s%s, layers=[",
            __func__, deagle_dev ? "GPU" : "CPU",
            de->n_embd, de->n_vocab, de->n_head, de->n_head_kv, de->n_ff,
            de->n_decoder_layers, de->block_size, de->n_feature_layers,
            de->has_qk_norm ? ", qk_norm" : "",
            de->has_hidden_norm ? ", hidden_norm" : "");
    for (int i = 0; i < de->n_feature_layers; i++) {
        fprintf(stderr, "%s%d", i ? "," : "", de->layer_indices[i]);
    }
    fprintf(stderr, "])\n");

    return de;
}

void llama_deagle_free(llama_deagle * de) {
    if (!de) return;

    if (de->alloc_dec)       ggml_gallocr_free(de->alloc_dec);
    if (de->ctx_dec)         ggml_free(de->ctx_dec);
    if (de->alloc_fc)        ggml_gallocr_free(de->alloc_fc);
    if (de->ctx_fc)          ggml_free(de->ctx_fc);
    if (de->backend)         ggml_backend_free(de->backend);
    if (de->buf_weights_gpu) ggml_backend_buffer_free(de->buf_weights_gpu);
    if (de->ctx_weights_gpu) ggml_free(de->ctx_weights_gpu);
    if (de->buf_weights)     ggml_backend_buffer_free(de->buf_weights);
    if (de->ctx_weights)     ggml_free(de->ctx_weights);

    delete de;
}

void llama_deagle_reset(llama_deagle * de) {
    if (!de) return;
    // Nothing persistent to reset — each decode is independent
}

float * llama_deagle_decode(llama_deagle * de,
                                  const float * features,
                                  llama_token anchor) {
    if (!de) return nullptr;

    const int n_embd     = de->n_embd;
    const int block_size = de->block_size;

    // 1. FC fusion: features -> fused hidden
    if (features) {
        const int feat_dim = de->n_feature_layers * n_embd;
        ggml_backend_tensor_set(de->inp_features, features, 0, feat_dim * sizeof(float));

        enum ggml_status status = ggml_backend_graph_compute(de->backend, de->gf_fc);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: FC graph compute failed (status %d)\n", __func__, (int)status);
            return nullptr;
        }

        ggml_backend_tensor_get(de->out_fused, de->fused_buf.data(), 0, n_embd * sizeof(float));
    }
    // If features==NULL, reuse de->fused_buf from last call

    // 2. Prepare block token embeddings
    const llama_model * tgt_model = llama_get_model(de->ctx_tgt);
    std::vector<float> emb_buf((size_t)n_embd * block_size);

    // Position 0: anchor token embedding
    if (!embed_token(tgt_model, anchor, emb_buf.data(), n_embd)) {
        return nullptr;
    }

    // Positions 1..block_size-1: mask token embeddings (or anchor repeated if no mask token)
    llama_token fill_token = de->mask_token_id > 0 ? de->mask_token_id : anchor;
    for (int i = 1; i < block_size; i++) {
        if (!embed_token(tgt_model, fill_token, emb_buf.data() + (size_t)i * n_embd, n_embd)) {
            return nullptr;
        }
    }

    // 3. Prepare positions: 1, 2, ..., block_size (context at position 0)
    std::vector<int32_t> pos_buf(block_size);
    for (int i = 0; i < block_size; i++) {
        pos_buf[i] = 1 + i;
    }

    int32_t ctx_pos_val = 0;

    // 4. Run decoder graph via gallocr (single backend, no sched)
    ggml_backend_tensor_set(de->inp_block_embs, emb_buf.data(), 0,
        emb_buf.size() * sizeof(float));
    ggml_backend_tensor_set(de->inp_block_pos, pos_buf.data(), 0,
        pos_buf.size() * sizeof(int32_t));
    ggml_backend_tensor_set(de->inp_ctx_fused, de->fused_buf.data(), 0,
        n_embd * sizeof(float));
    ggml_backend_tensor_set(de->inp_ctx_pos, &ctx_pos_val, 0, sizeof(int32_t));

    // Build causal mask: [kv_len, block_size]
    // Context (position 0 in KV) is always visible (0.0)
    // Block positions: causal — position q sees KV positions 0..q+1 (context + positions <= q)
    {
        const int kv_len = 1 + block_size;
        std::vector<float> mask_data((size_t)kv_len * block_size);
        for (int q = 0; q < block_size; q++) {
            for (int kv = 0; kv < kv_len; kv++) {
                // kv=0 is context (always visible)
                // kv=1..block_size are block positions (kv-1 is the block index)
                if (kv == 0) {
                    mask_data[q * kv_len + kv] = 0.0f;  // context always visible
                } else if ((kv - 1) <= q) {
                    mask_data[q * kv_len + kv] = 0.0f;  // causal: can see
                } else {
                    mask_data[q * kv_len + kv] = -INFINITY;  // future: masked
                }
            }
        }
        ggml_backend_tensor_set(de->inp_causal_mask, mask_data.data(), 0,
            mask_data.size() * sizeof(float));
    }

    enum ggml_status status = ggml_backend_graph_compute(de->backend, de->gf_dec);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: decoder graph compute failed (status %d)\n", __func__, (int)status);
        return nullptr;
    }

    // 5. Read logits — use the graph tensor (sched may remap buffers)
    {
        ggml_tensor * logits_out = ggml_graph_get_tensor(de->gf_dec, "deagle_logits");
        if (!logits_out) {
            logits_out = de->out_logits;  // fallback
        }
        ggml_backend_tensor_get(logits_out, de->logits_buf.data(), 0,
            (size_t)de->n_vocab * block_size * sizeof(float));
    }

    return de->logits_buf.data();
}

// Getters
int32_t llama_deagle_get_block_size(const llama_deagle * de) {
    return de ? de->block_size : 0;
}

const int32_t * llama_deagle_get_layer_indices(const llama_deagle * de) {
    return de ? de->layer_indices : nullptr;
}

int32_t llama_deagle_get_n_feature_layers(const llama_deagle * de) {
    return de ? de->n_feature_layers : 0;
}

int32_t llama_deagle_get_n_embd(const llama_deagle * de) {
    return de ? de->n_embd : 0;
}

int32_t llama_deagle_get_mask_token_id(const llama_deagle * de) {
    return de ? de->mask_token_id : 0;
}

int32_t llama_deagle_get_n_decoder_layers(const llama_deagle * de) {
    return de ? de->n_decoder_layers : 0;
}
