#include "llama-medusa.h"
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
#include <string>

#define MAX_MEDUSA_HEADS 8

struct medusa_graph {
    ggml_context * ctx    = nullptr;
    ggml_cgraph  * gf     = nullptr;
    ggml_gallocr_t alloc  = nullptr;
    ggml_tensor * inp_h   = nullptr;   // input hidden state [n_embd]
    ggml_tensor * inp_tok = nullptr;   // input token embedding [n_embd] (hydra/eagle_lite)
    ggml_tensor * out_logits = nullptr;
    ggml_tensor * out_hidden = nullptr;
};

struct llama_medusa {
    llama_context * ctx_tgt;
    enum llama_medusa_mode mode;
    int n_heads;
    int n_embd, n_vocab;
    int n_head, n_head_kv, head_dim, n_ff; // eagle_lite only
    float norm_eps;

    // For SHORTCUT / MULTISKIP modes: index in target.n_layer of each
    // head's training-time feature capture layer.  Length == n_heads for
    // multiskip; length == 1 (or 0 if not stored) for shortcut.  -1 means
    // unknown.  Callers use these to decide which target-model layer to
    // tap off a hidden state for head k at inference time.
    static constexpr int MAX_LAYER_INDICES = 8;
    int layer_indices[MAX_LAYER_INDICES] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    int n_layer_indices = 0;

    // Per-head MLP weights (classic + hydra)
    struct {
        ggml_tensor * up   = nullptr; // [n_embd, n_embd]
        ggml_tensor * down = nullptr; // [n_embd, n_embd]
    } head_w[MAX_MEDUSA_HEADS];

    // EAGLE-lite decoder weights
    ggml_tensor * attn_norm = nullptr;
    ggml_tensor * attn_q    = nullptr;
    ggml_tensor * attn_k    = nullptr;
    ggml_tensor * attn_v    = nullptr;
    ggml_tensor * attn_out  = nullptr;
    ggml_tensor * ffn_norm  = nullptr;
    ggml_tensor * ffn_gate  = nullptr;
    ggml_tensor * ffn_up    = nullptr;
    ggml_tensor * ffn_down  = nullptr;

    // Weight storage
    ggml_context * ctx_weights = nullptr;
    ggml_context * ctx_weights_gpu = nullptr;
    ggml_backend_buffer_t buf_weights_gpu = nullptr;

    // Per-head graphs
    int n_graphs = 0;
    medusa_graph graphs[MAX_MEDUSA_HEADS];
    ggml_backend_t backend = nullptr;

    // Output buffers
    std::vector<float> logits_buf;
    std::vector<float> hidden_buf;

    // Persistent KV cache for HYDRA_ATTN mode
    static constexpr int MAX_KV_LEN = 32;
    ggml_tensor * kv_k = nullptr;  // [head_dim, n_head_kv, MAX_KV_LEN]
    ggml_tensor * kv_v = nullptr;  // [head_dim, n_head_kv, MAX_KV_LEN]
    ggml_context * ctx_kv = nullptr;
    ggml_backend_buffer_t buf_kv = nullptr;
    int kv_len = 0;

    bool first_eval = true;
};

// ---------------------------------------------------------------------------
// Embed a token on CPU (handles quantized tok_embd types)
// Same approach as EAGLE3 — avoids CUDA get_rows issues with q4_K etc.
// ---------------------------------------------------------------------------
static bool embed_token_cpu(llama_context * ctx_tgt, llama_token t, float * out, int n_embd) {
    const llama_model * model = llama_get_model(ctx_tgt);
    ggml_tensor * tok_embd = model->tok_embd;

    const bool is_host = !tok_embd->buffer ||
        ggml_backend_buft_is_host(ggml_backend_buffer_get_type(tok_embd->buffer));

    if (tok_embd->type == GGML_TYPE_F32) {
        if (is_host && tok_embd->data) {
            memcpy(out, (const float *)tok_embd->data + (int64_t)t * n_embd, n_embd * sizeof(float));
        } else {
            ggml_backend_tensor_get(tok_embd, out,
                (int64_t)t * n_embd * sizeof(float), n_embd * sizeof(float));
        }
    } else if (tok_embd->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> row_f16(n_embd);
        if (is_host && tok_embd->data) {
            memcpy(row_f16.data(), (const ggml_fp16_t *)tok_embd->data + (int64_t)t * n_embd,
                   n_embd * sizeof(ggml_fp16_t));
        } else {
            ggml_backend_tensor_get(tok_embd, row_f16.data(),
                (int64_t)t * n_embd * sizeof(ggml_fp16_t), n_embd * sizeof(ggml_fp16_t));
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
        const size_t block_size = ggml_blck_size(tok_embd->type);
        const size_t type_size  = ggml_type_size(tok_embd->type);
        const size_t row_size   = (n_embd / block_size) * type_size;
        std::vector<uint8_t> row_buf(row_size);
        if (is_host && tok_embd->data) {
            memcpy(row_buf.data(), (const uint8_t *)tok_embd->data + (int64_t)t * row_size, row_size);
        } else {
            ggml_backend_tensor_get(tok_embd, row_buf.data(), (int64_t)t * row_size, row_size);
        }
        type_traits->to_float(row_buf.data(), out, n_embd);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Build graph for a classic Medusa head (independent, no token input)
//   h_last → up → SiLU → down → +residual(h_last) → output_norm → lm_head → logits
// ---------------------------------------------------------------------------
static bool build_classic_head_graph(llama_medusa * m, int head_idx) {
    const llama_model * model = llama_get_model(m->ctx_tgt);
    const int n_embd = m->n_embd;

    ggml_tensor * output_norm_w = model->output_norm;
    ggml_tensor * lm_head_w     = model->output;
    if (!lm_head_w) {
        fprintf(stderr, "%s: target model has no output (lm_head)\n", __func__);
        return false;
    }

    const size_t graph_size = 32;
    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) return false;

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // Input: hidden state from target model [n_embd]
    ggml_tensor * h = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(h, "h_last");
    ggml_set_input(h);

    // MLP: up → SiLU → down
    ggml_tensor * h_2d = ggml_reshape_2d(ctx0, h, n_embd, 1);
    ggml_tensor * up = ggml_mul_mat(ctx0, m->head_w[head_idx].up, h_2d);
    up = ggml_silu(ctx0, up);
    ggml_tensor * down = ggml_mul_mat(ctx0, m->head_w[head_idx].down, up);
    down = ggml_reshape_1d(ctx0, down, n_embd);

    // Residual
    ggml_tensor * h_out = ggml_add(ctx0, down, h);
    ggml_set_name(h_out, "medusa_hidden");

    // Output norm → lm_head
    ggml_tensor * logits;
    if (output_norm_w) {
        ggml_tensor * normed = ggml_rms_norm(ctx0, h_out, m->norm_eps);
        normed = ggml_mul(ctx0, normed, output_norm_w);
        normed = ggml_reshape_2d(ctx0, normed, n_embd, 1);
        logits = ggml_mul_mat(ctx0, lm_head_w, normed);
    } else {
        ggml_tensor * h_2d_out = ggml_reshape_2d(ctx0, h_out, n_embd, 1);
        logits = ggml_mul_mat(ctx0, lm_head_w, h_2d_out);
    }
    logits = ggml_reshape_1d(ctx0, logits, m->n_vocab);
    ggml_set_name(logits, "medusa_logits");

    ggml_set_output(logits);
    ggml_set_output(h_out);
    ggml_build_forward_expand(gf, logits);

    m->graphs[head_idx].ctx        = ctx0;
    m->graphs[head_idx].gf         = gf;
    m->graphs[head_idx].inp_h      = h;
    m->graphs[head_idx].inp_tok    = nullptr;
    m->graphs[head_idx].out_logits = logits;
    m->graphs[head_idx].out_hidden = h_out;

    return true;
}

// ---------------------------------------------------------------------------
// Build graph for a Hydra head (chained MLP with token input)
//   (h_prev + embed(token)) → up → SiLU → down → +residual → output_norm → lm_head → logits
// ---------------------------------------------------------------------------
static bool build_hydra_head_graph(llama_medusa * m, int head_idx) {
    const llama_model * model = llama_get_model(m->ctx_tgt);
    const int n_embd = m->n_embd;

    ggml_tensor * output_norm_w = model->output_norm;
    ggml_tensor * lm_head_w     = model->output;
    if (!lm_head_w) {
        fprintf(stderr, "%s: target model has no output (lm_head)\n", __func__);
        return false;
    }

    const size_t graph_size = 32;
    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) return false;

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // Inputs
    ggml_tensor * h_prev = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(h_prev, "h_prev");
    ggml_set_input(h_prev);

    ggml_tensor * tok_emb = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(tok_emb, "tok_emb");
    ggml_set_input(tok_emb);

    // Combine hidden + token embedding
    ggml_tensor * x = ggml_add(ctx0, h_prev, tok_emb);

    // MLP: up → SiLU → down
    ggml_tensor * x_2d = ggml_reshape_2d(ctx0, x, n_embd, 1);
    ggml_tensor * up = ggml_mul_mat(ctx0, m->head_w[head_idx].up, x_2d);
    up = ggml_silu(ctx0, up);
    ggml_tensor * down = ggml_mul_mat(ctx0, m->head_w[head_idx].down, up);
    down = ggml_reshape_1d(ctx0, down, n_embd);

    // Residual
    ggml_tensor * h_out = ggml_add(ctx0, down, x);
    ggml_set_name(h_out, "medusa_hidden");

    // Output norm → lm_head
    ggml_tensor * logits;
    if (output_norm_w) {
        ggml_tensor * normed = ggml_rms_norm(ctx0, h_out, m->norm_eps);
        normed = ggml_mul(ctx0, normed, output_norm_w);
        normed = ggml_reshape_2d(ctx0, normed, n_embd, 1);
        logits = ggml_mul_mat(ctx0, lm_head_w, normed);
    } else {
        ggml_tensor * h_2d_out = ggml_reshape_2d(ctx0, h_out, n_embd, 1);
        logits = ggml_mul_mat(ctx0, lm_head_w, h_2d_out);
    }
    logits = ggml_reshape_1d(ctx0, logits, m->n_vocab);
    ggml_set_name(logits, "medusa_logits");

    ggml_set_output(logits);
    ggml_set_output(h_out);
    ggml_build_forward_expand(gf, logits);

    m->graphs[head_idx].ctx        = ctx0;
    m->graphs[head_idx].gf         = gf;
    m->graphs[head_idx].inp_h      = h_prev;
    m->graphs[head_idx].inp_tok    = tok_emb;
    m->graphs[head_idx].out_logits = logits;
    m->graphs[head_idx].out_hidden = h_out;

    return true;
}

// ---------------------------------------------------------------------------
// Build graph for EAGLE-lite decoder (transformer block, no FC fusion)
//   Same as EAGLE3 decoder but h_prev = final hidden state directly
// ---------------------------------------------------------------------------
static bool build_eagle_lite_graph(llama_medusa * m) {
    const llama_model * model = llama_get_model(m->ctx_tgt);
    const int n_embd = m->n_embd;

    ggml_tensor * output_norm_w = model->output_norm;
    ggml_tensor * lm_head_w     = model->output;
    if (!lm_head_w) {
        fprintf(stderr, "%s: target model has no output (lm_head)\n", __func__);
        return false;
    }
    if (!m->attn_norm || !m->attn_q || !m->attn_k || !m->attn_v || !m->attn_out) {
        fprintf(stderr, "%s: missing attention weights\n", __func__);
        return false;
    }
    if (!m->ffn_norm || !m->ffn_gate || !m->ffn_up || !m->ffn_down) {
        fprintf(stderr, "%s: missing FFN weights\n", __func__);
        return false;
    }

    const size_t graph_size = 128;
    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 160 + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) return false;

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // Inputs
    ggml_tensor * h_prev = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(h_prev, "h_prev");
    ggml_set_input(h_prev);

    ggml_tensor * tok_emb = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(tok_emb, "tok_emb");
    ggml_set_input(tok_emb);

    // x = tok_emb + h_prev (same as EAGLE3 decoder)
    ggml_tensor * x = ggml_add(ctx0, tok_emb, h_prev);

    // Self-attention
    ggml_tensor * x_norm = ggml_rms_norm(ctx0, x, m->norm_eps);
    x_norm = ggml_mul(ctx0, x_norm, m->attn_norm);

    ggml_tensor * x_norm_2d = ggml_reshape_2d(ctx0, x_norm, n_embd, 1);
    ggml_tensor * q = ggml_mul_mat(ctx0, m->attn_q, x_norm_2d);
    ggml_tensor * k = ggml_mul_mat(ctx0, m->attn_k, x_norm_2d);
    ggml_tensor * v = ggml_mul_mat(ctx0, m->attn_v, x_norm_2d);
    (void)q;
    (void)k;

    // Single-token attention: softmax([1]) = [1.0], output = V
    ggml_tensor * attn;
    if (m->n_head_kv < m->n_head) {
        const int repeat_factor = m->n_head / m->n_head_kv;
        // GQA broadcasts each KV head over its query heads; a plain repeat of
        // [head_dim, n_head_kv, 1] would tile whole groups instead.
        ggml_tensor * v_3d = ggml_reshape_4d(ctx0, v, m->head_dim, 1, m->n_head_kv, 1);
        ggml_tensor * v_rep = ggml_repeat(ctx0, v_3d,
            ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, m->head_dim, repeat_factor, m->n_head_kv, 1));
        attn = ggml_reshape_2d(ctx0, v_rep, m->head_dim * m->n_head, 1);
    } else {
        attn = v;
    }

    attn = ggml_mul_mat(ctx0, m->attn_out, attn);
    attn = ggml_reshape_1d(ctx0, attn, n_embd);
    x = ggml_add(ctx0, x, attn);

    // FFN (SiLU-gated)
    ggml_tensor * x_ffn = ggml_rms_norm(ctx0, x, m->norm_eps);
    x_ffn = ggml_mul(ctx0, x_ffn, m->ffn_norm);
    ggml_tensor * x_ffn_2d = ggml_reshape_2d(ctx0, x_ffn, n_embd, 1);

    ggml_tensor * gate = ggml_mul_mat(ctx0, m->ffn_gate, x_ffn_2d);
    gate = ggml_silu(ctx0, gate);
    ggml_tensor * up = ggml_mul_mat(ctx0, m->ffn_up, x_ffn_2d);
    gate = ggml_mul(ctx0, gate, up);
    ggml_tensor * ffn_out = ggml_mul_mat(ctx0, m->ffn_down, gate);
    ffn_out = ggml_reshape_1d(ctx0, ffn_out, n_embd);
    x = ggml_add(ctx0, x, ffn_out);
    ggml_set_name(x, "eagle_lite_hidden");

    // Output norm → lm_head
    ggml_tensor * logits;
    if (output_norm_w) {
        ggml_tensor * normed = ggml_rms_norm(ctx0, x, m->norm_eps);
        normed = ggml_mul(ctx0, normed, output_norm_w);
        normed = ggml_reshape_2d(ctx0, normed, n_embd, 1);
        logits = ggml_mul_mat(ctx0, lm_head_w, normed);
    } else {
        ggml_tensor * x_2d = ggml_reshape_2d(ctx0, x, n_embd, 1);
        logits = ggml_mul_mat(ctx0, lm_head_w, x_2d);
    }
    logits = ggml_reshape_1d(ctx0, logits, m->n_vocab);
    ggml_set_name(logits, "eagle_lite_logits");

    ggml_set_output(logits);
    ggml_set_output(x);
    ggml_build_forward_expand(gf, logits);

    m->graphs[0].ctx        = ctx0;
    m->graphs[0].gf         = gf;
    m->graphs[0].inp_h      = h_prev;
    m->graphs[0].inp_tok    = tok_emb;
    m->graphs[0].out_logits = logits;
    m->graphs[0].out_hidden = x;

    return true;
}

// ---------------------------------------------------------------------------
// Build graph for hydra_attn: transformer decoder with persistent KV cache.
// Graph is rebuilt each eval() because kv_len changes the attention window.
// ---------------------------------------------------------------------------
static bool build_hydra_attn_graph(llama_medusa * m) {
    const llama_model * model = llama_get_model(m->ctx_tgt);
    const int n_embd    = m->n_embd;
    const int head_dim  = m->head_dim;
    const int n_head    = m->n_head;
    const int n_head_kv = m->n_head_kv;
    const int kv_len    = m->kv_len;

    ggml_tensor * output_norm_w = model->output_norm;
    ggml_tensor * lm_head_w     = model->output;
    if (!lm_head_w || !m->attn_q || !m->ffn_gate) {
        return false;
    }

    const size_t graph_size = 256;
    struct ggml_init_params params = {
        ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(graph_size, false),
        nullptr, true,
    };

    // Free previous graph context (rebuilt each eval)
    if (m->graphs[0].ctx) {
        if (m->graphs[0].alloc) {
            ggml_gallocr_free(m->graphs[0].alloc);
            m->graphs[0].alloc = nullptr;
        }
        ggml_free(m->graphs[0].ctx);
    }

    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) { return false; }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // Inputs
    ggml_tensor * h_prev = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(h_prev, "h_prev"); ggml_set_input(h_prev);

    ggml_tensor * tok_emb = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(tok_emb, "tok_emb"); ggml_set_input(tok_emb);

    ggml_tensor * x = ggml_add(ctx0, tok_emb, h_prev);

    // Pre-attention norm
    ggml_tensor * x_norm = ggml_rms_norm(ctx0, x, m->norm_eps);
    x_norm = ggml_mul(ctx0, x_norm, m->attn_norm);
    ggml_tensor * x_norm_2d = ggml_reshape_2d(ctx0, x_norm, n_embd, 1);

    // QKV projections
    ggml_tensor * q_cur = ggml_mul_mat(ctx0, m->attn_q, x_norm_2d);  // [head_dim*n_head, 1]
    ggml_tensor * k_cur = ggml_mul_mat(ctx0, m->attn_k, x_norm_2d);  // [head_dim*n_head_kv, 1]
    ggml_tensor * v_cur = ggml_mul_mat(ctx0, m->attn_v, x_norm_2d);  // [head_dim*n_head_kv, 1]

    // Write K/V to persistent cache at position kv_len
    {
        const size_t kv_stride = head_dim * n_head_kv * sizeof(float);
        ggml_tensor * k_dst = ggml_view_1d(ctx0, m->kv_k, head_dim * n_head_kv,
                                            kv_len * kv_stride);
        ggml_tensor * v_dst = ggml_view_1d(ctx0, m->kv_v, head_dim * n_head_kv,
                                            kv_len * kv_stride);
        ggml_tensor * k_1d = ggml_reshape_1d(ctx0, k_cur, head_dim * n_head_kv);
        ggml_tensor * v_1d = ggml_reshape_1d(ctx0, v_cur, head_dim * n_head_kv);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, k_1d, k_dst));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, v_1d, v_dst));
    }

    // Attention over KV cache [0, kv_len+1)
    const int n_kv = kv_len + 1;
    const float attn_scale = 1.0f / sqrtf((float) head_dim);

    // Always use the full attention path — even at n_kv=1.  The previous
    // n_kv==1 special case used ggml_repeat to expand V from n_head_kv to
    // n_head, which TILES the heads (head 16 = head 0, head 17 = head 1, …)
    // instead of GQA-broadcasting them (head 16 = head 8, head 17 = head 8
    // for rep=2).  Training runs through ggml_flash_attn_ext which uses
    // CORRECT GQA broadcasting, so the n_kv=1 inference fast path was
    // disagreeing with what every trained weight expects.
    //
    // softmax over 1 KV element is 1.0, so V·softmax(QK) reduces to V at
    // n_kv=1 — same value as the old fast path *would* have produced if
    // its repeat pattern matched FA's broadcast.  Keeping a single code
    // path eliminates the divergence permanently.
    ggml_tensor * attn;
    {
        // Q: [head_dim*n_head, 1] → [head_dim, n_head, 1]
        ggml_tensor * Q = ggml_reshape_3d(ctx0, q_cur, head_dim, n_head, 1);
        Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));  // [head_dim, 1, n_head]

        // K cache view: [head_dim*n_head_kv, MAX_KV_LEN] → [head_dim, n_head_kv, n_kv]
        ggml_tensor * K = ggml_view_2d(ctx0, m->kv_k, head_dim * n_head_kv, n_kv,
                                        head_dim * n_head_kv * sizeof(float), 0);
        K = ggml_reshape_3d(ctx0, K, head_dim, n_head_kv, n_kv);
        K = ggml_cont(ctx0, ggml_permute(ctx0, K, 0, 2, 1, 3));  // [head_dim, n_kv, n_head_kv]

        // V cache view
        ggml_tensor * V = ggml_view_2d(ctx0, m->kv_v, head_dim * n_head_kv, n_kv,
                                        head_dim * n_head_kv * sizeof(float), 0);
        V = ggml_reshape_3d(ctx0, V, head_dim, n_head_kv, n_kv);
        V = ggml_cont(ctx0, ggml_permute(ctx0, V, 2, 0, 1, 3));  // [n_kv, head_dim, n_head_kv]

        // QK = K^T · Q → [n_kv, 1, n_head] (GQA: broadcast n_head_kv → n_head)
        ggml_tensor * kq = ggml_mul_mat(ctx0, K, Q);  // [n_kv, 1, n_head]
        ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
        kq = ggml_soft_max_ext(ctx0, kq, nullptr, attn_scale, 0.0f);

        // KQV = V · softmax(QK) → [head_dim, 1, n_head]
        ggml_tensor * kqv = ggml_mul_mat(ctx0, V, kq);  // [head_dim, 1, n_head]
        kqv = ggml_cont(ctx0, ggml_permute(ctx0, kqv, 0, 2, 1, 3));  // [head_dim, n_head, 1]
        attn = ggml_reshape_2d(ctx0, kqv, head_dim * n_head, 1);
    }

    // Output projection + residual
    attn = ggml_mul_mat(ctx0, m->attn_out, attn);
    attn = ggml_reshape_1d(ctx0, attn, n_embd);
    x = ggml_add(ctx0, x, attn);

    // FFN (SiLU-gated)
    ggml_tensor * x_ffn = ggml_rms_norm(ctx0, x, m->norm_eps);
    x_ffn = ggml_mul(ctx0, x_ffn, m->ffn_norm);
    ggml_tensor * x_ffn_2d = ggml_reshape_2d(ctx0, x_ffn, n_embd, 1);

    ggml_tensor * gate = ggml_silu(ctx0, ggml_mul_mat(ctx0, m->ffn_gate, x_ffn_2d));
    ggml_tensor * up   = ggml_mul_mat(ctx0, m->ffn_up, x_ffn_2d);
    gate = ggml_mul(ctx0, gate, up);
    ggml_tensor * ffn_out = ggml_mul_mat(ctx0, m->ffn_down, gate);
    ffn_out = ggml_reshape_1d(ctx0, ffn_out, n_embd);
    x = ggml_add(ctx0, x, ffn_out);
    ggml_set_name(x, "hydra_attn_hidden");

    // Output norm → lm_head
    ggml_tensor * logits;
    if (output_norm_w) {
        ggml_tensor * normed = ggml_rms_norm(ctx0, x, m->norm_eps);
        normed = ggml_mul(ctx0, normed, output_norm_w);
        normed = ggml_reshape_2d(ctx0, normed, n_embd, 1);
        logits = ggml_mul_mat(ctx0, lm_head_w, normed);
    } else {
        ggml_tensor * x_2d = ggml_reshape_2d(ctx0, x, n_embd, 1);
        logits = ggml_mul_mat(ctx0, lm_head_w, x_2d);
    }
    logits = ggml_reshape_1d(ctx0, logits, m->n_vocab);
    ggml_set_name(logits, "hydra_attn_logits");

    ggml_set_output(logits);
    ggml_set_output(x);
    ggml_build_forward_expand(gf, logits);

    m->graphs[0].ctx        = ctx0;
    m->graphs[0].gf         = gf;
    m->graphs[0].inp_h      = h_prev;
    m->graphs[0].inp_tok    = tok_emb;
    m->graphs[0].out_logits = logits;
    m->graphs[0].out_hidden = x;

    return true;
}

// ---------------------------------------------------------------------------
// Load weights from GGUF
// ---------------------------------------------------------------------------
static bool load_medusa_weights(llama_medusa * m, const char * model_path) {
    struct gguf_init_params gguf_params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    struct gguf_context * gguf_ctx = gguf_init_from_file(model_path, gguf_params);
    if (!gguf_ctx) {
        fprintf(stderr, "%s: failed to open GGUF: %s\n", __func__, model_path);
        return false;
    }

    // Read mode
    {
        int64_t key_id = gguf_find_key(gguf_ctx, "medusa.mode");
        if (key_id >= 0) {
            const char * mode_str = gguf_get_val_str(gguf_ctx, key_id);
            if (strcmp(mode_str, "classic") == 0) {
                m->mode = LLAMA_MEDUSA_CLASSIC;
            } else if (strcmp(mode_str, "hydra") == 0) {
                m->mode = LLAMA_MEDUSA_HYDRA;
            } else if (strcmp(mode_str, "eagle_lite") == 0) {
                m->mode = LLAMA_MEDUSA_EAGLE_LITE;
            } else if (strcmp(mode_str, "shortcut") == 0) {
                // Layout identical to classic (per-head MLP + tied lm_head);
                // only the training target offset differed.  Loader reuses
                // the classic tensor layout.
                m->mode = LLAMA_MEDUSA_SHORTCUT;
            } else if (strcmp(mode_str, "multiskip") == 0) {
                // Same tensor layout as classic/shortcut; heads 0..n_heads-1
                // correspond to successive checkpoint layers (layer_indices).
                m->mode = LLAMA_MEDUSA_MULTISKIP;
            } else if (strcmp(mode_str, "hydra_attn") == 0) {
                m->mode = LLAMA_MEDUSA_HYDRA_ATTN;
            } else {
                fprintf(stderr, "%s: unknown medusa mode: %s\n", __func__, mode_str);
                gguf_free(gguf_ctx);
                return false;
            }
        } else {
            // Default to classic
            m->mode = LLAMA_MEDUSA_CLASSIC;
        }
    }

    // Optional: checkpoint layer indices (SHORTCUT / MULTISKIP).  Missing on
    // older GGUFs or modes that don't need them; safe to fall through with
    // n_layer_indices == 0.
    {
        int64_t key_id = gguf_find_key(gguf_ctx, "medusa.layer_indices");
        if (key_id >= 0) {
            const enum gguf_type arr_type = gguf_get_arr_type(gguf_ctx, key_id);
            const size_t n = gguf_get_arr_n(gguf_ctx, key_id);
            if (arr_type == GGUF_TYPE_INT32 && n > 0 && n <= llama_medusa::MAX_LAYER_INDICES) {
                const int32_t * arr = (const int32_t *) gguf_get_arr_data(gguf_ctx, key_id);
                for (size_t i = 0; i < n; ++i) {
                    m->layer_indices[i] = arr[i];
                }
                m->n_layer_indices = (int) n;
            }
        }
    }

    // Read n_heads
    {
        int64_t key_id = gguf_find_key(gguf_ctx, "medusa.n_heads");
        if (key_id >= 0) {
            m->n_heads = (int)gguf_get_val_u32(gguf_ctx, key_id);
        } else {
            m->n_heads = 4; // default
        }
        if (m->n_heads > MAX_MEDUSA_HEADS) {
            fprintf(stderr, "%s: n_heads %d exceeds max %d\n", __func__, m->n_heads, MAX_MEDUSA_HEADS);
            gguf_free(gguf_ctx);
            return false;
        }
    }

    // Read optional hparams (fall back to target model)
    {
        const llama_model * model = llama_get_model(m->ctx_tgt);
        const auto & hp = model->hparams;

        m->n_embd   = (int)hp.n_embd;
        m->n_vocab  = (int)model->vocab.n_tokens();
        m->n_head   = (int)hp.n_head();
        m->n_head_kv = (int)hp.n_head_kv();
        m->n_ff     = (int)hp.n_ff();
        m->head_dim = m->n_embd / m->n_head;
        m->norm_eps = hp.f_norm_rms_eps;

        int64_t key_id;
        key_id = gguf_find_key(gguf_ctx, "medusa.hidden_size");
        if (key_id >= 0) { m->n_embd = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "medusa.norm_eps");
        if (key_id >= 0) { m->norm_eps = gguf_get_val_f32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "medusa.n_head");
        if (key_id >= 0) { m->n_head = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "medusa.n_head_kv");
        if (key_id >= 0) { m->n_head_kv = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "medusa.n_ff");
        if (key_id >= 0) { m->n_ff = (int)gguf_get_val_u32(gguf_ctx, key_id); }

        m->head_dim = m->n_embd / m->n_head;
    }

    gguf_free(gguf_ctx);

    // Reopen with tensor data
    ggml_context * ctx_data = nullptr;
    struct gguf_init_params gguf_params2 = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_data };
    gguf_ctx = gguf_init_from_file(model_path, gguf_params2);
    if (!gguf_ctx || !ctx_data) {
        fprintf(stderr, "%s: failed to load tensors from: %s\n", __func__, model_path);
        if (gguf_ctx) gguf_free(gguf_ctx);
        return false;
    }

    auto find = [&](const char * name) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(ctx_data, name);
        if (!t) {
            fprintf(stderr, "%s: warning: tensor '%s' not found\n", __func__, name);
        }
        return t;
    };

    auto find_opt = [&](const char * name) -> ggml_tensor * {
        return ggml_get_tensor(ctx_data, name);
    };

    if (m->mode == LLAMA_MEDUSA_CLASSIC   || m->mode == LLAMA_MEDUSA_HYDRA    ||
        m->mode == LLAMA_MEDUSA_SHORTCUT  || m->mode == LLAMA_MEDUSA_MULTISKIP) {
        for (int k = 0; k < m->n_heads; k++) {
            char name_up[64], name_down[64];
            snprintf(name_up,   sizeof(name_up),   "medusa.head.%d.up.weight",   k);
            snprintf(name_down, sizeof(name_down), "medusa.head.%d.down.weight", k);
            m->head_w[k].up   = find(name_up);
            m->head_w[k].down = find(name_down);
            if (!m->head_w[k].up || !m->head_w[k].down) {
                fprintf(stderr, "%s: missing weights for head %d\n", __func__, k);
                gguf_free(gguf_ctx);
                return false;
            }
        }
    } else { // EAGLE_LITE
        m->attn_norm = find("medusa.decoder.blk.0.attn_norm.weight");
        m->attn_q    = find("medusa.decoder.blk.0.attn_q.weight");
        m->attn_k    = find("medusa.decoder.blk.0.attn_k.weight");
        m->attn_v    = find("medusa.decoder.blk.0.attn_v.weight");
        m->attn_out  = find("medusa.decoder.blk.0.attn_output.weight");
        m->ffn_norm  = find("medusa.decoder.blk.0.ffn_norm.weight");
        m->ffn_gate  = find("medusa.decoder.blk.0.ffn_gate.weight");
        m->ffn_up    = find("medusa.decoder.blk.0.ffn_up.weight");
        m->ffn_down  = find("medusa.decoder.blk.0.ffn_down.weight");

        if (!m->attn_norm || !m->attn_q || !m->attn_k || !m->attn_v || !m->attn_out ||
            !m->ffn_norm || !m->ffn_gate || !m->ffn_up || !m->ffn_down) {
            gguf_free(gguf_ctx);
            return false;
        }
    }

    (void)find_opt; // may be used for optional tensors in the future
    m->ctx_weights = ctx_data;
    gguf_free(gguf_ctx);
    return true;
}

// ---------------------------------------------------------------------------
// Upload weights to GPU (same pattern as EAGLE3)
// ---------------------------------------------------------------------------
static bool upload_weights_to_gpu(llama_medusa * m, ggml_backend_buffer_type_t buft) {
    int n_tensors = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(m->ctx_weights); t;
         t = ggml_get_next_tensor(m->ctx_weights, t)) {
        n_tensors++;
    }

    size_t ctx_size = (size_t)(n_tensors + 4) * ggml_tensor_overhead();
    ggml_init_params params = { ctx_size, nullptr, true };
    ggml_context * ctx_gpu = ggml_init(params);
    if (!ctx_gpu) return false;

    for (ggml_tensor * t = ggml_get_first_tensor(m->ctx_weights); t;
         t = ggml_get_next_tensor(m->ctx_weights, t)) {
        ggml_tensor * t_gpu = ggml_dup_tensor(ctx_gpu, t);
        ggml_set_name(t_gpu, ggml_get_name(t));
    }

    ggml_backend_buffer_t gpu_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_gpu, buft);
    if (!gpu_buf) {
        ggml_free(ctx_gpu);
        return false;
    }

    for (ggml_tensor * t_cpu = ggml_get_first_tensor(m->ctx_weights); t_cpu;
         t_cpu = ggml_get_next_tensor(m->ctx_weights, t_cpu)) {
        ggml_tensor * t_gpu = ggml_get_tensor(ctx_gpu, ggml_get_name(t_cpu));
        if (t_gpu && t_cpu->data) {
            ggml_backend_tensor_set(t_gpu, t_cpu->data, 0, ggml_nbytes(t_cpu));
        }
    }

    // Remap weight pointers to GPU versions
    auto remap = [&](ggml_tensor *& ptr) {
        if (ptr) {
            ggml_tensor * gpu_t = ggml_get_tensor(ctx_gpu, ggml_get_name(ptr));
            if (gpu_t) ptr = gpu_t;
        }
    };

    if (m->mode == LLAMA_MEDUSA_CLASSIC  || m->mode == LLAMA_MEDUSA_HYDRA ||
        m->mode == LLAMA_MEDUSA_SHORTCUT || m->mode == LLAMA_MEDUSA_MULTISKIP) {
        for (int k = 0; k < m->n_heads; k++) {
            remap(m->head_w[k].up);
            remap(m->head_w[k].down);
        }
    } else {
        remap(m->attn_norm);
        remap(m->attn_q);
        remap(m->attn_k);
        remap(m->attn_v);
        remap(m->attn_out);
        remap(m->ffn_norm);
        remap(m->ffn_gate);
        remap(m->ffn_up);
        remap(m->ffn_down);
    }

    m->ctx_weights_gpu = ctx_gpu;
    m->buf_weights_gpu = gpu_buf;

    size_t gpu_size = ggml_backend_buffer_get_size(gpu_buf);
    fprintf(stderr, "%s: uploaded %d Medusa tensors to GPU (%.1f MiB)\n",
            __func__, n_tensors, (float)gpu_size / (1024.0f * 1024.0f));
    return true;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

llama_medusa * llama_medusa_init(const char * model_path, llama_context * ctx_tgt) {
    if (!model_path || !ctx_tgt) {
        fprintf(stderr, "%s: invalid arguments\n", __func__);
        return nullptr;
    }

    auto * m = new llama_medusa;
    m->ctx_tgt = ctx_tgt;

    if (!load_medusa_weights(m, model_path)) {
        fprintf(stderr, "%s: failed to load weights from %s\n", __func__, model_path);
        delete m;
        return nullptr;
    }

    m->logits_buf.resize(m->n_vocab, 0.0f);
    m->hidden_buf.resize(m->n_embd);

    // Detect GPU
    ggml_backend_dev_t medusa_dev = nullptr;
    ggml_backend_buffer_type_t medusa_buft = nullptr;
    {
        const llama_model * model = llama_get_model(ctx_tgt);
        ggml_tensor * probe = model->output ? model->output : model->tok_embd;
        if (probe && probe->buffer) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(probe->buffer);
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                medusa_dev = dev;
                medusa_buft = buft;
            }
        }
    }

    // Upload to GPU if needed
    if (medusa_dev) {
        if (!upload_weights_to_gpu(m, medusa_buft)) {
            fprintf(stderr, "%s: GPU upload failed, falling back to CPU\n", __func__);
            medusa_dev = nullptr;
            medusa_buft = nullptr;
        }
    }

    // Build graphs.  SHORTCUT and MULTISKIP reuse the classic head graph
    // (same MLP + tied lm_head shape — only the semantics of "which input
    // hidden feeds which head" differs, which is handled at inference time
    // by the caller).
    if (m->mode == LLAMA_MEDUSA_CLASSIC   ||
        m->mode == LLAMA_MEDUSA_SHORTCUT  ||
        m->mode == LLAMA_MEDUSA_MULTISKIP) {
        m->n_graphs = m->n_heads;
        for (int k = 0; k < m->n_heads; k++) {
            if (!build_classic_head_graph(m, k)) {
                fprintf(stderr, "%s: failed to build classic head %d graph\n", __func__, k);
                // Cleanup already-built graphs
                for (int j = 0; j < k; j++) {
                    if (m->graphs[j].alloc) ggml_gallocr_free(m->graphs[j].alloc);
                    if (m->graphs[j].ctx)   ggml_free(m->graphs[j].ctx);
                }
                if (m->buf_weights_gpu) ggml_backend_buffer_free(m->buf_weights_gpu);
                if (m->ctx_weights_gpu) ggml_free(m->ctx_weights_gpu);
                if (m->ctx_weights) ggml_free(m->ctx_weights);
                delete m;
                return nullptr;
            }
        }
    } else if (m->mode == LLAMA_MEDUSA_HYDRA) {
        m->n_graphs = m->n_heads;
        for (int k = 0; k < m->n_heads; k++) {
            if (!build_hydra_head_graph(m, k)) {
                fprintf(stderr, "%s: failed to build hydra head %d graph\n", __func__, k);
                for (int j = 0; j < k; j++) {
                    if (m->graphs[j].alloc) ggml_gallocr_free(m->graphs[j].alloc);
                    if (m->graphs[j].ctx)   ggml_free(m->graphs[j].ctx);
                }
                if (m->buf_weights_gpu) ggml_backend_buffer_free(m->buf_weights_gpu);
                if (m->ctx_weights_gpu) ggml_free(m->ctx_weights_gpu);
                if (m->ctx_weights) ggml_free(m->ctx_weights);
                delete m;
                return nullptr;
            }
        }
    } else if (m->mode == LLAMA_MEDUSA_HYDRA_ATTN) {
        // Allocate persistent KV cache for attention
        {
            const size_t kv_size = m->head_dim * m->n_head_kv * llama_medusa::MAX_KV_LEN;
            struct ggml_init_params kv_params = {
                2 * ggml_tensor_overhead(), nullptr, true,
            };
            m->ctx_kv = ggml_init(kv_params);
            m->kv_k = ggml_new_tensor_1d(m->ctx_kv, GGML_TYPE_F32, kv_size);
            m->kv_v = ggml_new_tensor_1d(m->ctx_kv, GGML_TYPE_F32, kv_size);
            ggml_set_name(m->kv_k, "draft_kv_k");
            ggml_set_name(m->kv_v, "draft_kv_v");
        }
        m->n_graphs = 1;
        // Graph will be built per-eval (kv_len changes); build initial graph now
        if (!build_hydra_attn_graph(m)) {
            fprintf(stderr, "%s: failed to build hydra_attn graph\n", __func__);
            if (m->ctx_kv) ggml_free(m->ctx_kv);
            if (m->buf_weights_gpu) ggml_backend_buffer_free(m->buf_weights_gpu);
            if (m->ctx_weights_gpu) ggml_free(m->ctx_weights_gpu);
            if (m->ctx_weights) ggml_free(m->ctx_weights);
            delete m;
            return nullptr;
        }
    } else { // EAGLE_LITE
        m->n_graphs = 1;
        if (!build_eagle_lite_graph(m)) {
            fprintf(stderr, "%s: failed to build eagle_lite graph\n", __func__);
            if (m->buf_weights_gpu) ggml_backend_buffer_free(m->buf_weights_gpu);
            if (m->ctx_weights_gpu) ggml_free(m->ctx_weights_gpu);
            if (m->ctx_weights) ggml_free(m->ctx_weights);
            delete m;
            return nullptr;
        }
    }

    // Initialize backend
    if (medusa_dev) {
        m->backend = ggml_backend_dev_init(medusa_dev, nullptr);
    }
    if (!m->backend) {
        m->backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    if (!m->backend) {
        fprintf(stderr, "%s: failed to initialize backend\n", __func__);
        for (int k = 0; k < m->n_graphs; k++) {
            if (m->graphs[k].ctx) ggml_free(m->graphs[k].ctx);
        }
        if (m->buf_weights_gpu) ggml_backend_buffer_free(m->buf_weights_gpu);
        if (m->ctx_weights_gpu) ggml_free(m->ctx_weights_gpu);
        if (m->ctx_weights) ggml_free(m->ctx_weights);
        delete m;
        return nullptr;
    }

    // Allocate KV cache buffer for HYDRA_ATTN
    if (m->mode == LLAMA_MEDUSA_HYDRA_ATTN && m->ctx_kv) {
        ggml_backend_buffer_type_t kv_buft = ggml_backend_get_default_buffer_type(m->backend);
        m->buf_kv = ggml_backend_alloc_ctx_tensors_from_buft(m->ctx_kv, kv_buft);
        if (!m->buf_kv) {
            fprintf(stderr, "%s: failed to allocate KV cache buffer\n", __func__);
            ggml_backend_free(m->backend);
            ggml_free(m->ctx_kv);
            for (int j = 0; j < m->n_graphs; j++) {
                if (m->graphs[j].ctx) ggml_free(m->graphs[j].ctx);
            }
            if (m->buf_weights_gpu) ggml_backend_buffer_free(m->buf_weights_gpu);
            if (m->ctx_weights_gpu) ggml_free(m->ctx_weights_gpu);
            if (m->ctx_weights) ggml_free(m->ctx_weights);
            delete m;
            return nullptr;
        }
        ggml_backend_buffer_clear(m->buf_kv, 0);
        fprintf(stderr, "%s: allocated draft KV cache (%d positions, %.1f MiB)\n", __func__,
                llama_medusa::MAX_KV_LEN,
                ggml_backend_buffer_get_size(m->buf_kv) / (1024.0f * 1024.0f));
    }

    // Allocate graphs
    ggml_backend_buffer_type_t alloc_buft = ggml_backend_get_default_buffer_type(m->backend);
    for (int k = 0; k < m->n_graphs; k++) {
        m->graphs[k].alloc = ggml_gallocr_new(alloc_buft);
        if (!m->graphs[k].alloc ||
            !ggml_gallocr_reserve(m->graphs[k].alloc, m->graphs[k].gf) ||
            !ggml_gallocr_alloc_graph(m->graphs[k].alloc, m->graphs[k].gf)) {
            fprintf(stderr, "%s: failed to allocate graph %d\n", __func__, k);
            for (int j = 0; j <= k; j++) {
                if (m->graphs[j].alloc) ggml_gallocr_free(m->graphs[j].alloc);
            }
            ggml_backend_free(m->backend);
            for (int j = 0; j < m->n_graphs; j++) {
                if (m->graphs[j].ctx) ggml_free(m->graphs[j].ctx);
            }
            if (m->buf_weights_gpu) ggml_backend_buffer_free(m->buf_weights_gpu);
            if (m->ctx_weights_gpu) ggml_free(m->ctx_weights_gpu);
            if (m->ctx_weights) ggml_free(m->ctx_weights);
            delete m;
            return nullptr;
        }
    }

    const char * mode_names[] = { "classic", "hydra", "eagle_lite", "shortcut", "multiskip", "hydra_attn" };
    fprintf(stderr, "%s: Medusa initialized on %s (mode=%s, n_heads=%d, n_embd=%d, n_vocab=%d",
            __func__, medusa_dev ? "GPU" : "CPU",
            mode_names[m->mode], m->n_heads, m->n_embd, m->n_vocab);
    if (m->n_layer_indices > 0) {
        fprintf(stderr, ", layer_indices=[");
        for (int i = 0; i < m->n_layer_indices; ++i) {
            fprintf(stderr, "%s%d", i ? "," : "", m->layer_indices[i]);
        }
        fprintf(stderr, "]");
    }
    fprintf(stderr, ")\n");

    return m;
}

void llama_medusa_free(llama_medusa * medusa) {
    if (!medusa) return;

    for (int k = 0; k < medusa->n_graphs; k++) {
        if (medusa->graphs[k].alloc) ggml_gallocr_free(medusa->graphs[k].alloc);
        if (medusa->graphs[k].ctx)   ggml_free(medusa->graphs[k].ctx);
    }
    if (medusa->backend) ggml_backend_free(medusa->backend);
    if (medusa->buf_kv) ggml_backend_buffer_free(medusa->buf_kv);
    if (medusa->ctx_kv) ggml_free(medusa->ctx_kv);
    if (medusa->buf_weights_gpu) ggml_backend_buffer_free(medusa->buf_weights_gpu);
    if (medusa->ctx_weights_gpu) ggml_free(medusa->ctx_weights_gpu);
    if (medusa->ctx_weights) ggml_free(medusa->ctx_weights);

    delete medusa;
}

float * llama_medusa_eval(
        llama_medusa * m,
        const float * h_last,
        llama_token t_prev,
        int head_idx) {
    if (!m || !h_last) return nullptr;

    if (m->mode == LLAMA_MEDUSA_CLASSIC  ||
        m->mode == LLAMA_MEDUSA_SHORTCUT ||
        m->mode == LLAMA_MEDUSA_MULTISKIP) {
        // SHORTCUT / MULTISKIP share the classic dispatch path — they're
        // just tokens classic semantically, with the caller's responsibility
        // to feed head k the hidden state from the appropriate target-model
        // layer (single mid-layer for shortcut; per-head checkpoint for
        // multiskip, indexed via llama_medusa_get_layer_index()).
        if (head_idx < 0 || head_idx >= m->n_heads) return nullptr;

        medusa_graph & g = m->graphs[head_idx];
        ggml_backend_tensor_set(g.inp_h, h_last, 0, m->n_embd * sizeof(float));

        if (ggml_backend_graph_compute(m->backend, g.gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: graph compute failed for head %d\n", __func__, head_idx);
            return nullptr;
        }

        ggml_backend_tensor_get(g.out_logits, m->logits_buf.data(), 0, m->n_vocab * sizeof(float));
        ggml_backend_tensor_get(g.out_hidden, m->hidden_buf.data(), 0, m->n_embd * sizeof(float));
        return m->logits_buf.data();

    } else if (m->mode == LLAMA_MEDUSA_HYDRA) {
        // Hydra: chained heads, needs token embedding
        if (head_idx < 0 || head_idx >= m->n_heads) return nullptr;

        medusa_graph & g = m->graphs[head_idx];
        ggml_backend_tensor_set(g.inp_h, h_last, 0, m->n_embd * sizeof(float));

        // Embed token on CPU
        std::vector<float> emb(m->n_embd);
        if (!embed_token_cpu(m->ctx_tgt, t_prev, emb.data(), m->n_embd)) return nullptr;
        ggml_backend_tensor_set(g.inp_tok, emb.data(), 0, m->n_embd * sizeof(float));

        if (ggml_backend_graph_compute(m->backend, g.gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: graph compute failed for hydra head %d\n", __func__, head_idx);
            return nullptr;
        }

        ggml_backend_tensor_get(g.out_logits, m->logits_buf.data(), 0, m->n_vocab * sizeof(float));
        ggml_backend_tensor_get(g.out_hidden, m->hidden_buf.data(), 0, m->n_embd * sizeof(float));
        return m->logits_buf.data();

    } else if (m->mode == LLAMA_MEDUSA_HYDRA_ATTN) {
        // Rebuild graph for current kv_len (view offsets change)
        if (!build_hydra_attn_graph(m)) {
            fprintf(stderr, "%s: failed to rebuild hydra_attn graph\n", __func__);
            return nullptr;
        }

        medusa_graph & g = m->graphs[0];

        // Allocate fresh graph (topology changed)
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(m->backend);
        if (g.alloc) { ggml_gallocr_free(g.alloc); }
        g.alloc = ggml_gallocr_new(buft);
        if (!ggml_gallocr_reserve(g.alloc, g.gf) ||
            !ggml_gallocr_alloc_graph(g.alloc, g.gf)) {
            fprintf(stderr, "%s: failed to allocate hydra_attn graph\n", __func__);
            return nullptr;
        }

        // Set inputs
        ggml_backend_tensor_set(g.inp_h, h_last, 0, m->n_embd * sizeof(float));
        std::vector<float> emb(m->n_embd);
        if (!embed_token_cpu(m->ctx_tgt, t_prev, emb.data(), m->n_embd)) { return nullptr; }
        ggml_backend_tensor_set(g.inp_tok, emb.data(), 0, m->n_embd * sizeof(float));

        if (ggml_backend_graph_compute(m->backend, g.gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: graph compute failed for hydra_attn\n", __func__);
            return nullptr;
        }

        ggml_backend_tensor_get(g.out_logits, m->logits_buf.data(), 0, m->n_vocab * sizeof(float));
        ggml_backend_tensor_get(g.out_hidden, m->hidden_buf.data(), 0, m->n_embd * sizeof(float));

        if (getenv("MEDUSA_DEBUG_DUMP")) {
            FILE * fh = fopen("/tmp/medusa_cpp_h_input.bin", "wb");
            if (fh) { fwrite(h_last, sizeof(float), m->n_embd, fh); fclose(fh); }
            FILE * fk = fopen("/tmp/medusa_cpp_step.bin", "wb");
            if (fk) {
                int32_t buf[3] = { (int32_t) t_prev, m->kv_len, m->n_embd };
                fwrite(buf, sizeof(int32_t), 3, fk);
                fclose(fk);
            }
            char fname[64];
            snprintf(fname, sizeof(fname), "/tmp/medusa_cpp_logits_step%d.bin", m->kv_len);
            FILE * fl = fopen(fname, "wb");
            if (fl) { fwrite(m->logits_buf.data(), sizeof(float), m->n_vocab, fl); fclose(fl); }
            fprintf(stderr, "MEDUSA: dumped step kv_len=%d t_prev=%d to /tmp/medusa_cpp_*\n",
                    m->kv_len, (int) t_prev);
        }

        m->kv_len = std::min(m->kv_len + 1, (int) llama_medusa::MAX_KV_LEN - 1);
        return m->logits_buf.data();

    } else { // EAGLE_LITE
        medusa_graph & g = m->graphs[0];
        ggml_backend_tensor_set(g.inp_h, h_last, 0, m->n_embd * sizeof(float));

        std::vector<float> emb(m->n_embd);
        if (!embed_token_cpu(m->ctx_tgt, t_prev, emb.data(), m->n_embd)) return nullptr;
        ggml_backend_tensor_set(g.inp_tok, emb.data(), 0, m->n_embd * sizeof(float));

        if (ggml_backend_graph_compute(m->backend, g.gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: graph compute failed for eagle_lite\n", __func__);
            return nullptr;
        }

        ggml_backend_tensor_get(g.out_logits, m->logits_buf.data(), 0, m->n_vocab * sizeof(float));
        ggml_backend_tensor_get(g.out_hidden, m->hidden_buf.data(), 0, m->n_embd * sizeof(float));
        return m->logits_buf.data();
    }
}

float * llama_medusa_get_hidden(llama_medusa * medusa) {
    if (!medusa) return nullptr;
    return medusa->hidden_buf.data();
}

enum llama_medusa_mode llama_medusa_get_mode(const llama_medusa * medusa) {
    if (!medusa) return LLAMA_MEDUSA_CLASSIC;
    return medusa->mode;
}

int llama_medusa_get_n_heads(const llama_medusa * medusa) {
    if (!medusa) return 0;
    return medusa->n_heads;
}

int llama_medusa_get_n_layer_indices(const llama_medusa * medusa) {
    if (!medusa) return 0;
    return medusa->n_layer_indices;
}

int llama_medusa_get_layer_index(const llama_medusa * medusa, int k) {
    if (!medusa) return -1;
    if (k < 0 || k >= medusa->n_layer_indices) return -1;
    return medusa->layer_indices[k];
}

void llama_medusa_reset(llama_medusa * medusa) {
    if (!medusa) return;
    medusa->first_eval = true;
    // Reset KV cache for HYDRA_ATTN
    if (medusa->mode == LLAMA_MEDUSA_HYDRA_ATTN) {
        medusa->kv_len = 0;
        if (medusa->buf_kv) {
            ggml_backend_buffer_clear(medusa->buf_kv, 0);
        }
    }
}
