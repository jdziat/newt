#pragma once

// Native LittleBit QAT graph builders (plan P6c + GSQ + QuEST + Chunked LM Head + Divergences + Router KL).
// Header only, graph construction only: the parameters and their optimizer live in the caller's ggml_opt context.
// Reference: scripts/littlebit/qat.py (LBLinear, SmoothSign, distill_loss), docs/littlebit/qat.md.
// Shapes follow the PyTorch layout row for row (a PyTorch [A, B] row-major tensor is the ggml tensor with ne = [B, A]),
// so a checkpoint of latents moves between the two without a transpose.
//
//   latents (F32, trained):  u [d_out, r] with ne [r, d_out], v [d_in, r] with ne [r, d_in]
//   scales  (F32, trained):  h [d_out]    g [d_in]    l [r]
// Forward of one path (Prop. 1):  y = ((((x * g) sign(V)) * l) sign(U)^T) * h,  summed over the paths (primary, residual).
// The signs are kept as F32 rather than packed bits: sign(latent) is evaluated on the fly (+1 for x >= 0), and the backward of the sign
// is SmoothSign (derivative of tanh(k x)) with optional GSQ 2-class logistic noise and QuEST trust-region gradient masking.

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

struct llama_lb_path {
    ggml_tensor * u = nullptr, * v = nullptr, * h = nullptr, * g = nullptr, * l = nullptr;
};

struct llama_lb_ste_cfg {
    float    k              = 100.0f; // SmoothSign / GSQ sharpness
    float    noise_scale    = 0.0f;   // GSQ 2-class logistic noise scale (0 = deterministic)
    uint32_t seed           = 0u;     // counter-based RNG seed for GSQ / MS-EDEN
    float    trust_radius   = 0.0f;   // QuEST trust-region radius (0 = disabled)
    bool     exact_f32      = false;  // request GGML_PREC_F32 on matmuls
    bool     act_mxfp4      = false;  // Quartet II MS-EDEN NVFP4/MXFP4 unbiased activation STE
    int32_t  mxfp4_block    = 16;     // 16 = NVFP4 (E4M3), 32 = MXFP4 (E8M0)
    bool     mxfp4_hadamard = true;
};

// x: F32 [d_in, n_tokens]; result F32 [d_out, n_tokens]
static inline ggml_tensor * llama_lb_linear_train_ex(
        ggml_context * ctx,
        const std::vector<llama_lb_path> & paths,
        ggml_tensor * x,
        const llama_lb_ste_cfg & ste,
        uint32_t layer_salt = 0u) {
    if (ste.act_mxfp4) {
        const uint32_t act_seed = ste.seed ^ (layer_salt * 1140071481u) ^ 0x517cc1b7u;
        x = ggml_mxfp4_eden_ste(ctx, x, ste.mxfp4_block, act_seed, ste.mxfp4_hadamard);
    }
    ggml_tensor * y = nullptr;
    for (size_t pi = 0; pi < paths.size(); ++pi) {
        const llama_lb_path & p = paths[pi];
        ggml_tensor * sv_raw = nullptr;
        ggml_tensor * su     = nullptr;
        if (p.u->type == GGML_TYPE_I8 && p.v->type == GGML_TYPE_I8) {
            // Tier 2A scales-only mode: unpack frozen 1-bit signs on the fly (32x less VRAM than F32 latents)
            sv_raw = ggml_littlebit_unpack(ctx, p.v, p.l->ne[0]);
            su     = ggml_littlebit_unpack(ctx, p.u, p.l->ne[0]);
        } else {
            ggml_tensor * v_f32 = (p.v->type == GGML_TYPE_F32) ? p.v : ggml_cast(ctx, p.v, GGML_TYPE_F32);
            ggml_tensor * u_f32 = (p.u->type == GGML_TYPE_F32) ? p.u : ggml_cast(ctx, p.u, GGML_TYPE_F32);
            const uint32_t sv_seed = ste.seed ^ (layer_salt * 2654435761u) ^ (uint32_t) (pi * 2u + 1u);
            const uint32_t su_seed = ste.seed ^ (layer_salt * 2654435761u) ^ (uint32_t) (pi * 2u + 2u);
            sv_raw = (ste.noise_scale > 0.0f || ste.trust_radius > 0.0f)
                ? ggml_sign_ste_ex(ctx, v_f32, ste.k, ste.noise_scale, sv_seed, ste.trust_radius)
                : ggml_sign_ste(ctx, v_f32, ste.k);
            su = (ste.noise_scale > 0.0f || ste.trust_radius > 0.0f)
                ? ggml_sign_ste_ex(ctx, u_f32, ste.k, ste.noise_scale, su_seed, ste.trust_radius)
                : ggml_sign_ste(ctx, u_f32, ste.k);
        }
        ggml_tensor * sv = ggml_cont(ctx, ggml_transpose(ctx, sv_raw));   // [d_in, r]: the first GEMM reads V^T rows
        ggml_tensor * a  = ggml_mul_mat(ctx, sv, ggml_mul(ctx, x, p.g));  // (x g) V        [r, n]
        ggml_tensor * b  = ggml_mul_mat(ctx, su, ggml_mul(ctx, a, p.l));
        if (ste.exact_f32) { ggml_mul_mat_set_prec(a, GGML_PREC_F32); ggml_mul_mat_set_prec(b, GGML_PREC_F32); }
        ggml_tensor * yp = ggml_mul(ctx, b, p.h);                         // ((.. l) U^T) h [d_out, n]
        y = y ? ggml_add(ctx, y, yp) : yp;
    }
    return y;
}

static inline ggml_tensor * llama_lb_linear_train(ggml_context * ctx, const std::vector<llama_lb_path> & paths, ggml_tensor * x, float k, bool exact_f32 = false) {
    llama_lb_ste_cfg ste;
    ste.k = k;
    ste.exact_f32 = exact_f32;
    return llama_lb_linear_train_ex(ctx, paths, x, ste, 0u);
}

// LittleBit QAT linear with optional OATS sparse residual and RelaxQAT dense skip-anneal.
static inline ggml_tensor * llama_lb_linear_with_sparse_residual(
        ggml_context * ctx,
        const std::vector<llama_lb_path> & paths,
        ggml_tensor * x,
        ggml_tensor * sparse_w,
        const llama_lb_ste_cfg & ste,
        uint32_t layer_salt = 0u,
        ggml_tensor * dense_skip = nullptr,
        float relax_alpha = 0.0f) {
    ggml_tensor * y = llama_lb_linear_train_ex(ctx, paths, x, ste, layer_salt);
    if (sparse_w) {
        ggml_tensor * ys = ggml_mul_mat(ctx, sparse_w, x);
        if (ste.exact_f32) ggml_mul_mat_set_prec(ys, GGML_PREC_F32);
        y = ggml_add(ctx, y, ys);
    }
    if (dense_skip && relax_alpha > 0.0f) {
        const float a = std::max(0.0f, std::min(1.0f, relax_alpha));
        ggml_tensor * yd = ggml_mul_mat(ctx, dense_skip, x);
        if (ste.exact_f32) ggml_mul_mat_set_prec(yd, GGML_PREC_F32);
        y = ggml_add(ctx, ggml_scale(ctx, y, 1.0f - a), ggml_scale(ctx, yd, a));
    }
    return y;
}

// mean of the elements of (a - b)^2, a scalar [1]
static inline ggml_tensor * llama_lb_mse(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    ggml_tensor * d = ggml_sub(ctx, a, b);
    return ggml_scale(ctx, ggml_sum(ctx, ggml_sqr(ctx, d)), 1.0f/(float) ggml_nelements(a));
}

// Distillation divergence family (Forward KL, Reverse KL, Generalized JSD, Skewed Forward/Reverse KL).
enum llama_lb_loss_type {
    LB_LOSS_KL       = 0, // Forward KL: KL(p_T || p_S)
    LB_LOSS_RKL      = 1, // Reverse KL: KL(p_S || p_T) (mode-seeking, MiniLLM)
    LB_LOSS_JSD      = 2, // Generalized JSD: beta*KL(p_T || m) + (1-beta)*KL(p_S || m), m = beta*p_T + (1-beta)*p_S
    LB_LOSS_SKEW_FKL = 3, // Skewed Forward KL (DistiLLM): KL(p_T || alpha*p_T + (1-alpha)*p_S)
    LB_LOSS_SKEW_RKL = 4, // Skewed Reverse KL (DistiLLM): KL(p_S || (1-alpha)*p_T + alpha*p_S)
};

static inline llama_lb_loss_type llama_lb_loss_from_name(const std::string & name) {
    if (name.empty() || name == "kl") return LB_LOSS_KL;
    if (name == "rkl")      return LB_LOSS_RKL;
    if (name == "jsd")      return LB_LOSS_JSD;
    if (name == "skew_fkl") return LB_LOSS_SKEW_FKL;
    if (name == "skew_rkl") return LB_LOSS_SKEW_RKL;
    throw std::runtime_error("lbqat: unknown --loss-type '" + name + "' (expected kl, rkl, jsd, skew_fkl, skew_rkl)");
}

static inline const char * llama_lb_loss_name(llama_lb_loss_type lt) {
    switch (lt) {
        case LB_LOSS_KL:       return "kl";
        case LB_LOSS_RKL:      return "rkl";
        case LB_LOSS_JSD:      return "jsd";
        case LB_LOSS_SKEW_FKL: return "skew_fkl";
        case LB_LOSS_SKEW_RKL: return "skew_rkl";
        default:               return "kl";
    }
}

// Token-mean divergence between student and teacher logits [vocab, n_tokens].
static inline ggml_tensor * llama_lb_divergence(
        ggml_context * ctx,
        ggml_tensor * s_logits,
        ggml_tensor * t_logits,
        llama_lb_loss_type loss_type = LB_LOSS_KL,
        float jsd_beta = 0.5f,
        float skew_alpha = 0.1f) {
    ggml_tensor * p_t = ggml_soft_max(ctx, t_logits);
    if (loss_type == LB_LOSS_KL) {
        return ggml_sub(ctx, ggml_cross_entropy_loss(ctx, s_logits, p_t), ggml_cross_entropy_loss(ctx, t_logits, p_t));
    }
    const float inv_t = 1.0f / (float) std::max<int64_t>(1, s_logits->ne[1]);
    const float eps = 1e-7f;
    ggml_tensor * p_s   = ggml_soft_max(ctx, s_logits);
    ggml_tensor * p_t_c = ggml_clamp(ctx, p_t, eps, 1.0f);
    ggml_tensor * p_s_c = ggml_clamp(ctx, p_s, eps, 1.0f);
    if (loss_type == LB_LOSS_RKL) {
        ggml_tensor * term = ggml_mul(ctx, p_s, ggml_sub(ctx, ggml_log(ctx, p_s_c), ggml_log(ctx, p_t_c)));
        return ggml_scale(ctx, ggml_sum(ctx, term), inv_t);
    }
    if (loss_type == LB_LOSS_JSD) {
        const float b = std::max(1e-4f, std::min(1.0f - 1e-4f, jsd_beta));
        ggml_tensor * m     = ggml_add(ctx, ggml_scale(ctx, p_t, b), ggml_scale(ctx, p_s, 1.0f - b));
        ggml_tensor * log_m = ggml_log(ctx, ggml_clamp(ctx, m, eps, 1.0f));
        ggml_tensor * kl_tm = ggml_mul(ctx, p_t, ggml_sub(ctx, ggml_log(ctx, p_t_c), log_m));
        ggml_tensor * kl_sm = ggml_mul(ctx, p_s, ggml_sub(ctx, ggml_log(ctx, p_s_c), log_m));
        ggml_tensor * total = ggml_add(ctx, ggml_scale(ctx, kl_tm, b), ggml_scale(ctx, kl_sm, 1.0f - b));
        return ggml_scale(ctx, ggml_sum(ctx, total), inv_t);
    }
    const float a = std::max(1e-4f, std::min(1.0f - 1e-4f, skew_alpha));
    if (loss_type == LB_LOSS_SKEW_FKL) {
        ggml_tensor * m     = ggml_add(ctx, ggml_scale(ctx, p_t, a), ggml_scale(ctx, p_s, 1.0f - a));
        ggml_tensor * log_m = ggml_log(ctx, ggml_clamp(ctx, m, eps, 1.0f));
        ggml_tensor * term  = ggml_mul(ctx, p_t, ggml_sub(ctx, ggml_log(ctx, p_t_c), log_m));
        return ggml_scale(ctx, ggml_sum(ctx, term), inv_t);
    }
    // Skewed reverse KL against the mixed distribution.
    ggml_tensor * m     = ggml_add(ctx, ggml_scale(ctx, p_t, 1.0f - a), ggml_scale(ctx, p_s, a));
    ggml_tensor * log_m = ggml_log(ctx, ggml_clamp(ctx, m, eps, 1.0f));
    ggml_tensor * term  = ggml_mul(ctx, p_s, ggml_sub(ctx, ggml_log(ctx, p_s_c), log_m));
    return ggml_scale(ctx, ggml_sum(ctx, term), inv_t);
}

enum llama_lb_loss_norm {
    LB_NORM_PAPER    = 0, // KL mean over tokens + hidden MSE mean over layers
    LB_NORM_OFFICIAL = 1, // KL batchmean (sum over tokens per seq) + hidden MSE summed over layers (qat.py --loss-normalization official)
};

static inline llama_lb_loss_norm llama_lb_loss_norm_from_name(const std::string & name) {
    if (name.empty() || name == "paper") return LB_NORM_PAPER;
    if (name == "official")              return LB_NORM_OFFICIAL;
    throw std::runtime_error("lbqat: unknown --loss-normalization '" + name + "' (expected paper or official)");
}

static inline const char * llama_lb_loss_norm_name(llama_lb_loss_norm n) {
    return n == LB_NORM_OFFICIAL ? "official" : "paper";
}

// Eq. 11 of LittleBit (extended with divergence family & loss normalization): divergence(teacher, student) + lam * MSE across taps.
static inline ggml_tensor * llama_lb_distill_loss_ex(
        ggml_context * ctx,
        ggml_tensor * s_logits, const std::vector<ggml_tensor *> & s_taps,
        ggml_tensor * t_logits, const std::vector<ggml_tensor *> & t_taps,
        float lam,
        llama_lb_loss_type loss_type = LB_LOSS_KL,
        float jsd_beta = 0.5f,
        float skew_alpha = 0.1f,
        ggml_tensor ** kl_out = nullptr,
        ggml_tensor ** mse_out = nullptr,
        llama_lb_loss_norm loss_norm = LB_NORM_PAPER) {
    ggml_tensor * kl  = llama_lb_divergence(ctx, s_logits, t_logits, loss_type, jsd_beta, skew_alpha);
    if (loss_norm == LB_NORM_OFFICIAL) {
        kl = ggml_scale(ctx, kl, (float) std::max<int64_t>(1, s_logits->ne[1]));
    }
    ggml_tensor * mse = nullptr;
    for (size_t i = 0; i < s_taps.size(); ++i) {
        ggml_tensor * m = llama_lb_mse(ctx, s_taps[i], t_taps[i]);
        mse = mse ? ggml_add(ctx, mse, m) : m;
    }
    if (loss_norm == LB_NORM_PAPER) {
        mse = ggml_scale(ctx, mse, 1.0f/(float) std::max<size_t>(1, s_taps.size()));
    }
    if (kl_out)  *kl_out  = kl;
    if (mse_out) *mse_out = mse;
    return ggml_add(ctx, kl, ggml_scale(ctx, mse, lam));
}

static inline ggml_tensor * llama_lb_distill_loss(ggml_context * ctx, ggml_tensor * s_logits, const std::vector<ggml_tensor *> & s_taps,
        ggml_tensor * t_logits, const std::vector<ggml_tensor *> & t_taps, float lam, ggml_tensor ** kl_out = nullptr, ggml_tensor ** mse_out = nullptr) {
    return llama_lb_distill_loss_ex(ctx, s_logits, s_taps, t_logits, t_taps, lam, LB_LOSS_KL, 0.5f, 0.1f, kl_out, mse_out, LB_NORM_PAPER);
}

// Fused Chunked LM Head + Divergence (Cut Cross-Entropy / Liger-Kernel pattern):
// Projects `head_w [n_embd, n_vocab]` against `[n_embd, chunk_size]` slices of `s_hidden` and `t_hidden`
// so the full `[n_vocab, T]` logit tensor is never materialized! Bit-exact parity with unchunked loss.
static inline ggml_tensor * llama_lb_distill_loss_chunked(
        ggml_context * ctx,
        ggml_tensor * s_hidden, ggml_tensor * t_hidden, ggml_tensor * head_w,
        const std::vector<ggml_tensor *> & s_taps, const std::vector<ggml_tensor *> & t_taps,
        float lam,
        int64_t chunk_size,
        llama_lb_loss_type loss_type = LB_LOSS_KL,
        float jsd_beta = 0.5f,
        float skew_alpha = 0.1f,
        ggml_tensor ** kl_out = nullptr,
        ggml_tensor ** mse_out = nullptr,
        llama_lb_loss_norm loss_norm = LB_NORM_PAPER) {
    const int64_t n_embd = s_hidden->ne[0];
    const int64_t T      = s_hidden->ne[1];
    const int64_t csz    = (chunk_size > 0 && chunk_size < T) ? chunk_size : T;
    ggml_tensor * kl_sum = nullptr;
    for (int64_t t0 = 0; t0 < T; t0 += csz) {
        const int64_t len = std::min(csz, T - t0);
        ggml_tensor * sh = (len == T) ? s_hidden : ggml_view_2d(ctx, s_hidden, n_embd, len, s_hidden->nb[1], (size_t) t0 * s_hidden->nb[1]);
        ggml_tensor * th = (len == T) ? t_hidden : ggml_view_2d(ctx, t_hidden, n_embd, len, t_hidden->nb[1], (size_t) t0 * t_hidden->nb[1]);
        ggml_tensor * s_lg = ggml_mul_mat(ctx, head_w, sh);
        ggml_tensor * t_lg = ggml_mul_mat(ctx, head_w, th);
        ggml_mul_mat_set_prec(s_lg, GGML_PREC_F32);
        ggml_mul_mat_set_prec(t_lg, GGML_PREC_F32);
        ggml_tensor * d_chunk = llama_lb_divergence(ctx, s_lg, t_lg, loss_type, jsd_beta, skew_alpha);
        const float w = (loss_norm == LB_NORM_OFFICIAL) ? (float) len : ((float) len / (float) T);
        ggml_tensor * d_weighted = ggml_scale(ctx, d_chunk, w);
        kl_sum = kl_sum ? ggml_add(ctx, kl_sum, d_weighted) : d_weighted;
    }
    ggml_tensor * mse = nullptr;
    for (size_t i = 0; i < s_taps.size(); ++i) {
        ggml_tensor * m = llama_lb_mse(ctx, s_taps[i], t_taps[i]);
        mse = mse ? ggml_add(ctx, mse, m) : m;
    }
    if (loss_norm == LB_NORM_PAPER) {
        mse = ggml_scale(ctx, mse, 1.0f/(float) std::max<size_t>(1, s_taps.size()));
    }
    if (kl_out)  *kl_out  = kl_sum;
    if (mse_out) *mse_out = mse;
    return ggml_add(ctx, kl_sum, ggml_scale(ctx, mse, lam));
}

// Offline Top-K tail-preserving KL loss (+ optional next-token CE on positions 0..T-2) with zero live teacher.
//   s_logits:    F32 [V, T]
//   topk_idx:    I32 [K, T]
//   topk_logp_t: F32 [K, T]
//   ce_idx:      optional I32 [1, T-1] (next-token ids for positions 0..T-2)
//   ce_zero:     optional F32 [1, T-1] (zeros; K=1 with logp=0 gives exact next-token cross-entropy)
static inline ggml_tensor * llama_lb_topk_tail_kl_loss(
        ggml_context * ctx,
        ggml_tensor * s_logits,
        ggml_tensor * topk_idx,
        ggml_tensor * topk_logp_t,
        float ce_weight = 0.0f,
        ggml_tensor * ce_idx = nullptr,
        ggml_tensor * ce_zero = nullptr,
        ggml_tensor ** kl_out = nullptr,
        ggml_tensor ** ce_out = nullptr,
        llama_lb_loss_norm loss_norm = LB_NORM_PAPER) {
    const int64_t V = s_logits->ne[0];
    const int64_t T = s_logits->ne[1];
    ggml_tensor * kl = ggml_topk_tail_kl(ctx, s_logits, topk_idx, topk_logp_t);
    if (loss_norm == LB_NORM_OFFICIAL) {
        kl = ggml_scale(ctx, kl, (float) std::max<int64_t>(1, T));
    }
    ggml_tensor * ce = nullptr;
    if (ce_weight > 0.0f && ce_idx && ce_zero && T > 1) {
        ggml_tensor * s_shift = ggml_view_2d(ctx, s_logits, V, T - 1, s_logits->nb[1], 0);
        ce = ggml_topk_tail_kl(ctx, s_shift, ce_idx, ce_zero);
        if (loss_norm == LB_NORM_OFFICIAL) {
            ce = ggml_scale(ctx, ce, (float) (T - 1));
        }
    }
    if (kl_out) *kl_out = kl;
    if (ce_out) *ce_out = ce;
    return (ce && ce_weight > 0.0f) ? ggml_add(ctx, kl, ggml_scale(ctx, ce, ce_weight)) : kl;
}

// Chunked-LM-head variant of offline Top-K tail-preserving KL (+ optional next-token CE).
static inline ggml_tensor * llama_lb_topk_tail_kl_loss_chunked(
        ggml_context * ctx,
        ggml_tensor * s_hidden,
        ggml_tensor * head_w,
        ggml_tensor * topk_idx,
        ggml_tensor * topk_logp_t,
        int64_t chunk_size,
        float ce_weight = 0.0f,
        ggml_tensor * ce_idx = nullptr,
        ggml_tensor * ce_zero = nullptr,
        ggml_tensor ** kl_out = nullptr,
        ggml_tensor ** ce_out = nullptr,
        llama_lb_loss_norm loss_norm = LB_NORM_PAPER) {
    const int64_t n_embd = s_hidden->ne[0];
    const int64_t T      = s_hidden->ne[1];
    const int64_t K      = topk_idx->ne[0];
    const int64_t csz    = (chunk_size > 0 && chunk_size < T) ? chunk_size : T;
    ggml_tensor * kl_sum = nullptr;
    ggml_tensor * ce_sum = nullptr;
    for (int64_t t0 = 0; t0 < T; t0 += csz) {
        const int64_t len = std::min(csz, T - t0);
        ggml_tensor * sh  = (len == T) ? s_hidden : ggml_view_2d(ctx, s_hidden, n_embd, len, s_hidden->nb[1], (size_t) t0 * s_hidden->nb[1]);
        ggml_tensor * idx = (len == T) ? topk_idx : ggml_view_2d(ctx, topk_idx, K, len, topk_idx->nb[1], (size_t) t0 * topk_idx->nb[1]);
        ggml_tensor * lpt = (len == T) ? topk_logp_t : ggml_view_2d(ctx, topk_logp_t, K, len, topk_logp_t->nb[1], (size_t) t0 * topk_logp_t->nb[1]);
        ggml_tensor * s_lg = ggml_mul_mat(ctx, head_w, sh);
        ggml_mul_mat_set_prec(s_lg, GGML_PREC_F32);
        ggml_tensor * k_c = ggml_topk_tail_kl(ctx, s_lg, idx, lpt);
        const float kw = (loss_norm == LB_NORM_OFFICIAL) ? (float) len : ((float) len / (float) T);
        ggml_tensor * kw_t = ggml_scale(ctx, k_c, kw);
        kl_sum = kl_sum ? ggml_add(ctx, kl_sum, kw_t) : kw_t;
        if (ce_weight > 0.0f && ce_idx && ce_zero && T > 1 && t0 < T - 1) {
            const int64_t clen = std::min(len, (T - 1) - t0);
            ggml_tensor * sl_ce = (clen == len) ? s_lg : ggml_view_2d(ctx, s_lg, s_lg->ne[0], clen, s_lg->nb[1], 0);
            ggml_tensor * ci = ggml_view_2d(ctx, ce_idx,  1, clen, ce_idx->nb[1],  (size_t) t0 * ce_idx->nb[1]);
            ggml_tensor * cz = ggml_view_2d(ctx, ce_zero, 1, clen, ce_zero->nb[1], (size_t) t0 * ce_zero->nb[1]);
            ggml_tensor * c_c = ggml_topk_tail_kl(ctx, sl_ce, ci, cz);
            const float cw = (loss_norm == LB_NORM_OFFICIAL) ? (float) clen : ((float) clen / (float) (T - 1));
            ggml_tensor * cw_t = ggml_scale(ctx, c_c, cw);
            ce_sum = ce_sum ? ggml_add(ctx, ce_sum, cw_t) : cw_t;
        }
    }
    if (kl_out) *kl_out = kl_sum;
    if (ce_out) *ce_out = ce_sum;
    return (ce_sum && ce_weight > 0.0f) ? ggml_add(ctx, kl_sum, ggml_scale(ctx, ce_sum, ce_weight)) : kl_sum;
}

// MoE Router-Logit Preservation Loss: mean across layers of T^2 * KL(softmax(t_router/T) || softmax(s_router/T)).
// Each router tensor has shape [n_experts, n_tokens].
static inline ggml_tensor * llama_lb_router_kl_loss(
        ggml_context * ctx,
        const std::vector<ggml_tensor *> & s_routers,
        const std::vector<ggml_tensor *> & t_routers,
        float temperature = 1.0f) {
    if (s_routers.empty() || s_routers.size() != t_routers.size()) {
        throw std::invalid_argument("llama_lb_router_kl_loss: non-empty matching router vectors required");
    }
    const float inv_temp = 1.0f / std::max(temperature, 1e-4f);
    const float scale_t2 = temperature * temperature;
    ggml_tensor * total = nullptr;
    for (size_t i = 0; i < s_routers.size(); ++i) {
        ggml_tensor * sr = (temperature == 1.0f) ? s_routers[i] : ggml_scale(ctx, s_routers[i], inv_temp);
        ggml_tensor * tr = (temperature == 1.0f) ? t_routers[i] : ggml_scale(ctx, t_routers[i], inv_temp);
        ggml_tensor * kl = llama_lb_divergence(ctx, sr, tr, LB_LOSS_KL);
        if (temperature != 1.0f) kl = ggml_scale(ctx, kl, scale_t2);
        total = total ? ggml_add(ctx, total, kl) : kl;
    }
    return ggml_scale(ctx, total, 1.0f / (float) s_routers.size());
}

// PyTorch's _lr_at (scripts/littlebit/qat.py): linear warm-up over round(warmup * total) steps (at least 1), then cosine decay to 0.
// `step` is zero-based, the value for the step about to run.
static inline float llama_lb_lr_at(int64_t step, int64_t total, float lr, float warmup_frac) {
    const int64_t w = std::max<int64_t>(1, (int64_t) std::nearbyint(warmup_frac*(double) total));
    if (step < w) return lr*(float) (step + 1)/(float) w;
    const double p = (double) (step - w)/(double) std::max<int64_t>(1, total - w);
    return lr*0.5f*(1.0f + (float) std::cos(3.14159265358979323846*std::min(1.0, p)));
}

// GSQ (arXiv:2604.18556) log-ramped SmoothSign sharpness k(step) from k_start (soft) to k_end (crisp).
// `step` is zero-based (0 .. total - 1), matching `gsq_anneal_schedule(step + 1, total, ...)` in Python.
static inline float llama_lb_gsq_k_at(int64_t step, int64_t total, float k_start, float k_end) {
    const double prog = std::max(0.0, std::min(1.0, (double) step / (double) std::max<int64_t>(1, total - 1)));
    return k_start * (float) std::pow((double) k_end / (double) k_start, prog);
}

// GSQ 2-class logistic noise annealing: linearly decays from `noise_start` to 0 over the first `cutoff` fraction of steps.
static inline float llama_lb_gsq_noise_at(int64_t step, int64_t total, float noise_start, float cutoff = 0.8f) {
    if (noise_start <= 0.0f || cutoff <= 0.0f) return 0.0f;
    const double prog = std::max(0.0, std::min(1.0, (double) step / (double) std::max<int64_t>(1, total - 1)));
    if (prog >= (double) cutoff) return 0.0f;
    return noise_start * (float) (1.0 - prog / (double) cutoff);
}

// RelaxQAT continuous dense-skip annealing: cosine decay from alpha_start to 0 over the first cutoff fraction of steps.
static inline float llama_lb_relax_alpha_at(int64_t step, int64_t total, float alpha_start, float cutoff = 0.5f) {
    if (alpha_start <= 0.0f || cutoff <= 0.0f) return 0.0f;
    const double prog = std::max(0.0, std::min(1.0, (double) step / (double) std::max<int64_t>(1, total - 1)));
    if (prog >= (double) cutoff) return 0.0f;
    const double u = prog / (double) cutoff;
    return alpha_start * 0.5f * (1.0f + (float) std::cos(3.14159265358979323846 * u));
}
