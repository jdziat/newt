#pragma once

// Native LittleBit QAT, the model side (plan P6c): a decoder-only transformer of the Qwen3 family built straight from the
// tensors of a dense GGUF, as ggml graphs with autodiff. It does NOT go through llama_context: the training loss
// needs the hidden state of every decoder layer, the teacher and the student side by side, and a parameter set that is not
// the model's own tensors (the F32 latents), none of which the inference graph exposes.
//
// Layout and ops follow src/models/qwen3.cpp (RMSNorm, per-head q/k RMSNorm, NEOX RoPE, GQA attention, SwiGLU, tied or
// separate head), and HF Qwen3 in scripts/littlebit/qat.py: the "hidden state" taps are the outputs of the decoder layers,
// the last one after the final norm (HF `hidden_states[1:]`).
//
//   linear_fn(layer, which, x) -> y        which: Q K V O GATE UP DOWN. x F32 [d_in, T], y F32 [d_out, T].
//       teacher: ggml_mul_mat(dense weight, x); student: llama_lb_linear_train(...).

#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

enum lbq_lin { LBQ_Q = 0, LBQ_K, LBQ_V, LBQ_O, LBQ_GATE, LBQ_UP, LBQ_DOWN, LBQ_N_LIN };

static const char * const lbq_lin_names[LBQ_N_LIN] = { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down" };

struct lbq_hparams {
    int64_t n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_ff = 0, n_vocab = 0;
    float   eps = 1e-6f, rope_base = 1e6f;
    int64_t d_out(int lin) const {
        switch (lin) {
            case LBQ_Q: return n_head*head_dim;
            case LBQ_K: case LBQ_V: return n_head_kv*head_dim;
            case LBQ_O: case LBQ_DOWN: return n_embd;
            default: return n_ff;
        }
    }
    int64_t d_in(int lin) const {
        switch (lin) {
            case LBQ_O: return n_head*head_dim;
            case LBQ_DOWN: return n_ff;
            default: return n_embd;
        }
    }
};

struct lbq_layer_w {
    ggml_tensor * attn_norm = nullptr, * q_norm = nullptr, * k_norm = nullptr, * ffn_norm = nullptr;
    ggml_tensor * lin[LBQ_N_LIN] = {};   // dense weights, ggml ne = [d_in, d_out]
};

struct lbq_dense {
    lbq_hparams hp;
    ggml_tensor * tok_embd = nullptr, * out_norm = nullptr, * output = nullptr;   // output null: tied to tok_embd
    std::vector<lbq_layer_w> layer;
};

static inline int64_t lbq_u32(const gguf_context * g, const std::string & key) {
    const int64_t k = gguf_find_key(g, key.c_str());
    if (k < 0) throw std::runtime_error("lbqat: the GGUF has no key " + key);
    return gguf_get_val_u32(g, k);
}

static inline lbq_hparams lbq_read_hparams(const gguf_context * g) {
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka < 0) throw std::runtime_error("lbqat: no general.architecture");
    const std::string arch = gguf_get_val_str(g, ka);
    if (arch != "qwen3") throw std::runtime_error("lbqat: architecture '" + arch + "' is not supported (qwen3 only; the dense Qwen3 family)");
    lbq_hparams h;
    h.n_layer   = lbq_u32(g, "qwen3.block_count");
    h.n_embd    = lbq_u32(g, "qwen3.embedding_length");
    h.n_ff      = lbq_u32(g, "qwen3.feed_forward_length");
    h.n_head    = lbq_u32(g, "qwen3.attention.head_count");
    h.n_head_kv = lbq_u32(g, "qwen3.attention.head_count_kv");
    h.head_dim  = lbq_u32(g, "qwen3.attention.key_length");
    if (int64_t k = gguf_find_key(g, "qwen3.attention.layer_norm_rms_epsilon"); k >= 0) h.eps = gguf_get_val_f32(g, k);
    if (int64_t k = gguf_find_key(g, "qwen3.rope.freq_base"); k >= 0) h.rope_base = gguf_get_val_f32(g, k);
    return h;
}

// names the tensors of a layer: blk.N.<what>.weight
static inline std::string lbq_tn(int il, const char * what) { return "blk." + std::to_string(il) + "." + what + ".weight"; }

// the tensors of a dense model out of a ggml context that holds the GGUF's tensors (gguf_init_params.ctx)
static inline lbq_dense lbq_bind_dense(const gguf_context * g, ggml_context * ctx) {
    lbq_dense d;
    d.hp = lbq_read_hparams(g);
    auto get = [&](const std::string & n, bool required) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(ctx, n.c_str());
        if (!t && required) throw std::runtime_error("lbqat: the GGUF lacks tensor " + n);
        return t;
    };
    d.tok_embd = get("token_embd.weight", true);
    d.out_norm = get("output_norm.weight", true);
    d.output   = get("output.weight", false);
    if (d.tok_embd->ne[0] != d.hp.n_embd) throw std::runtime_error("lbqat: token_embd does not match the embedding length");
    d.hp.n_vocab = d.tok_embd->ne[1];
    d.layer.resize(d.hp.n_layer);
    for (int il = 0; il < d.hp.n_layer; ++il) {
        lbq_layer_w & L = d.layer[il];
        L.attn_norm = get(lbq_tn(il, "attn_norm"), true);
        L.q_norm    = get(lbq_tn(il, "attn_q_norm"), true);
        L.k_norm    = get(lbq_tn(il, "attn_k_norm"), true);
        L.ffn_norm  = get(lbq_tn(il, "ffn_norm"), true);
        for (int k = 0; k < LBQ_N_LIN; ++k) {
            // a dense GGUF has the weight itself; a LittleBit GGUF would carry .lb.* tensors instead and is refused here
            L.lin[k] = get(lbq_tn(il, lbq_lin_names[k]), true);
            if (L.lin[k]->ne[0] != d.hp.d_in(k) || L.lin[k]->ne[1] != d.hp.d_out(k)) {
                throw std::runtime_error("lbqat: " + std::string(L.lin[k]->name) + " has an unexpected shape");
            }
        }
    }
    return d;
}

// the CUDA flash-attention backward reads F16 K/V only for these head sizes (any size with F32 K/V)
static inline bool lbq_kv_f16_supported(int64_t head_dim) { return head_dim == 64 || head_dim == 80 || head_dim == 96 || head_dim == 128 || head_dim == 168 || head_dim == 256; }

struct lbq_graph_in {
    ggml_tensor * tokens;     // I32 [T]
    ggml_tensor * pos;        // I32 [T]
    ggml_tensor * mask;       // F16 [T, T_pad] causal mask (0 / -inf), null = no mask
};

struct lbq_graph_out {
    ggml_tensor * logits = nullptr;                  // F32 [n_vocab, T] (null when skip_lm_head=true)
    ggml_tensor * final_hidden = nullptr;            // F32 [n_embd, T] (post-final-norm hidden state for chunked LM head)
    std::vector<ggml_tensor *> taps;                 // F32 [n_embd, T], one per decoder layer, the last after the final norm
};

using lbq_linear_fn = std::function<ggml_tensor *(int il, int which, ggml_tensor * x)>;

// checkpoint_layers: mark every decoder layer's output as a gradient checkpoint (recomputed in the backward)
// softmax_attn: matmul + softmax instead of the flash kernel (correct on every backend)
// kv_f16 (flash only): K and V go into the flash attention as F16 (the CUDA backward reads F16 natively and halves the traffic); the CPU backward needs F32
static inline lbq_graph_out lbq_forward(ggml_context * ctx, const lbq_dense & d, const lbq_graph_in & in, const lbq_linear_fn & lin,
                                        bool checkpoint_layers, bool kv_f16 = false, bool softmax_attn = false, bool skip_lm_head = false) {
    const lbq_hparams & hp = d.hp;
    const int64_t T = in.tokens->ne[0];
    lbq_graph_out out;
    ggml_tensor * x = ggml_get_rows(ctx, d.tok_embd, in.tokens);
    if (x->type != GGML_TYPE_F32) x = ggml_cast(ctx, x, GGML_TYPE_F32);
    const float scale = 1.0f/std::sqrt((float) hp.head_dim);
    for (int il = 0; il < hp.n_layer; ++il) {
        const lbq_layer_w & L = d.layer[il];
        ggml_tensor * h = ggml_mul(ctx, ggml_rms_norm(ctx, x, hp.eps), L.attn_norm);
        ggml_tensor * q = lin(il, LBQ_Q, h), * k = lin(il, LBQ_K, h), * v = lin(il, LBQ_V, h);
        q = ggml_reshape_3d(ctx, q, hp.head_dim, hp.n_head,    T);
        k = ggml_reshape_3d(ctx, k, hp.head_dim, hp.n_head_kv, T);
        v = ggml_reshape_3d(ctx, v, hp.head_dim, hp.n_head_kv, T);
        q = ggml_mul(ctx, ggml_rms_norm(ctx, q, hp.eps), L.q_norm);
        k = ggml_mul(ctx, ggml_rms_norm(ctx, k, hp.eps), L.k_norm);
        q = ggml_rope_ext(ctx, q, in.pos, nullptr, (int) hp.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp.rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k = ggml_rope_ext(ctx, k, in.pos, nullptr, (int) hp.head_dim, GGML_ROPE_TYPE_NEOX, 0, hp.rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);   // [hd, T, H, 1]
        ggml_tensor * kp = ggml_permute(ctx, k, 0, 2, 1, 3);
        ggml_tensor * vp = ggml_permute(ctx, v, 0, 2, 1, 3);
        if (kv_f16) { kp = ggml_cast(ctx, kp, GGML_TYPE_F16); vp = ggml_cast(ctx, vp, GGML_TYPE_F16); }
        ggml_tensor * a;
        if (softmax_attn) {   // plain softmax attention (the CUDA flash-attention backward returned wrong gradients at head size 64/128 on the RTX PRO 6000 build)
            ggml_tensor * kq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, kp, qp), in.mask, scale, 0.0f);
            ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, vp, 1, 0, 2, 3));
            a = ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, vt, kq), 0, 2, 1, 3));
        } else {
            a = ggml_flash_attn_ext(ctx, qp, kp, vp, in.mask, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(a, GGML_PREC_F32);
        }
        a = ggml_reshape_2d(ctx, a, hp.head_dim*hp.n_head, T);
        ggml_tensor * ao = lin(il, LBQ_O, a);
        ggml_tensor * ffn_in = ggml_add(ctx, ao, x);
        ggml_tensor * f = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_in, hp.eps), L.ffn_norm);
        ggml_tensor * gate = lin(il, LBQ_GATE, f), * up = lin(il, LBQ_UP, f);
        ggml_tensor * dn = lin(il, LBQ_DOWN, ggml_mul(ctx, ggml_silu(ctx, gate), up));
        x = ggml_add(ctx, dn, ffn_in);
        if (checkpoint_layers) ggml_set_checkpoint(x);
        if (il + 1 < hp.n_layer) out.taps.push_back(x);
    }
    ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, hp.eps), d.out_norm);
    out.final_hidden = xn;
    out.taps.push_back(xn);   // HF: the last hidden state is after the final norm
    if (!skip_lm_head) {
        ggml_tensor * head = d.output ? d.output : d.tok_embd;
        ggml_tensor * lg = ggml_mul_mat(ctx, head, xn);
        ggml_mul_mat_set_prec(lg, GGML_PREC_F32);
        out.logits = lg;
    }
    return out;
}

// causal mask for T query rows over T keys, F16, padded to the multiple of 64 that flash attention wants
static inline std::vector<ggml_fp16_t> lbq_causal_mask(int64_t T, int64_t * rows_padded) {
    const int64_t pad = 64;   // the mask rows the CUDA flash attention kernels read are a multiple of 64 (upstream GGML_KQ_MASK_PAD)
    const int64_t rows = ((T + pad - 1)/pad)*pad;
    std::vector<ggml_fp16_t> m((size_t) T*rows, ggml_fp32_to_fp16(-INFINITY));
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int64_t i = 0; i < T; ++i) for (int64_t j = 0; j <= i; ++j) m[(size_t) i*T + j] = zero;
    *rows_padded = rows;
    return m;
}
