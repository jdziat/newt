#pragma once

// Native C++ On-Policy Distillation (GKD / Thinking Machines OPD), Critic-Free RLVR
// (GRPO / Dr. GRPO / DAPO), Assistant-Masked ChatML Loss Masking, and Built-in Verifiers.
//
// Header-only, graph construction & host-side advantage/verifier logic only:
// parameters and optimizer state live in the caller's ggml_opt context.
//
// Tensor shape convention matches src/llama-lbqat.h:
//   logits: [V, T]  (ne[0] = vocab_size, ne[1] = n_tokens)
//   mask:   [T]     (1D F32 token weights; 0 on prompt/pad, >= 1 on assistant completion)
//   ids:    [T]     (1D I32 token IDs; or [K, T] for Top-K teacher indices)

#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ============================================================================
// 1. Assistant-Masked ChatML / Turn Loss Masking
// ============================================================================

struct llama_rlvr_mask_cfg {
    // Token IDs that mark the start of an assistant turn, e.g. {<|im_start|>, assistant, \n}.
    // Every token strictly after this prefix up to and including im_end_id is masked in.
    std::vector<int32_t> assistant_prefix_ids;
    int32_t              im_end_id             = -1;    // stop token (e.g. <|im_end|>)
    int32_t              think_end_id          = -1;    // optional </think> token ID
    int32_t              pad_id                = -1;    // optional pad token ID (terminates turn, mask=0)
    float                stop_token_boost      = 1.0f;  // weight multiplier on <|im_end|> (and </think> if think_end_boost <= 0)
    float                think_end_boost       = -1.0f; // optional separate weight multiplier on </think> (<=0 uses stop_token_boost)
    bool                 shift_for_next_token  = false; // if true, mask[t] aligns with logits[:, t] predicting token_ids[t+1]
};

// Build per-token float mask [T] for ChatML / multi-turn conversations:
//   - 0.0 on system, user, assistant-prefix, and pad tokens
//   - 1.0 on assistant completion tokens (including <|im_end|>)
//   - stop_token_boost multiplier on <|im_end|> and (optionally) </think> to eliminate <think> rambling.
// When cfg.shift_for_next_token == true, returns shifted mask [T] where out[t] = raw[t+1] for t < T-1, out[T-1] = 0.0f.
static inline std::vector<float> llama_rlvr_build_assistant_mask(
        const std::vector<int32_t> & token_ids,
        const llama_rlvr_mask_cfg & cfg) {
    const size_t n = token_ids.size();
    std::vector<float> raw(n, 0.0f);
    const size_t plen = cfg.assistant_prefix_ids.size();
    if (n == 0 || plen == 0 || plen > n) {
        return raw;
    }

    const float stop_w  = std::max(0.0f, cfg.stop_token_boost);
    const float think_w = (cfg.think_end_boost > 0.0f) ? cfg.think_end_boost : stop_w;

    size_t i = 0;
    while (i + plen <= n) {
        bool match = true;
        for (size_t k = 0; k < plen; ++k) {
            if (token_ids[i + k] != cfg.assistant_prefix_ids[k]) {
                match = false;
                break;
            }
        }
        if (match) {
            size_t j = i + plen;
            while (j < n) {
                const int32_t tok = token_ids[j];
                if (cfg.pad_id >= 0 && tok == cfg.pad_id) {
                    break;
                }
                float w = 1.0f;
                if (cfg.think_end_id >= 0 && tok == cfg.think_end_id) {
                    w *= think_w;
                }
                if (cfg.im_end_id >= 0 && tok == cfg.im_end_id) {
                    w *= stop_w;
                    raw[j] = w;
                    ++j;
                    break;
                }
                raw[j] = w;
                ++j;
            }
            i = j;
        } else {
            ++i;
        }
    }

    if (!cfg.shift_for_next_token) {
        return raw;
    }

    std::vector<float> shifted(n, 0.0f);
    for (size_t t = 0; t + 1 < n; ++t) {
        shifted[t] = raw[t + 1];
    }
    return shifted;
}

// Convenience overload with explicit start/end IDs.
static inline std::vector<float> llama_rlvr_build_assistant_mask(
        const std::vector<int32_t> & token_ids,
        const std::vector<int32_t> & assistant_prefix_ids,
        int32_t im_end_id,
        int32_t think_end_id = -1,
        float stop_token_boost = 1.0f,
        int32_t pad_id = -1,
        bool shift_for_next_token = false) {
    llama_rlvr_mask_cfg cfg;
    cfg.assistant_prefix_ids = assistant_prefix_ids;
    cfg.im_end_id            = im_end_id;
    cfg.think_end_id         = think_end_id;
    cfg.pad_id               = pad_id;
    cfg.stop_token_boost     = stop_token_boost;
    cfg.shift_for_next_token = shift_for_next_token;
    return llama_rlvr_build_assistant_mask(token_ids, cfg);
}

// ============================================================================
// 2. Differentiable GGML Primitives (exact subgradients for RLVR / OPD)
// ============================================================================

// Exact differentiable clamp to [lo, hi] with zero gradient outside (lo, hi).
// Unlike ggml_clamp (which uses STE), this uses ggml_relu + ggml_scale_bias so
// PPO/GRPO/DAPO ratio clipping zeroes gradients strictly outside the trust region.
static inline ggml_tensor * llama_rlvr_clamp_exact(
        ggml_context * ctx,
        ggml_tensor * x,
        float lo,
        float hi) {
    ggml_tensor * ge_lo = ggml_scale_bias(ctx, ggml_relu(ctx, ggml_scale_bias(ctx, x, 1.0f, -lo)), 1.0f, lo);
    return ggml_scale_bias(ctx, ggml_relu(ctx, ggml_scale_bias(ctx, ge_lo, -1.0f, hi)), -1.0f, hi);
}

// Exact differentiable elementwise minimum: min(a, b) = 0.5 * (a + b - |a - b|).
static inline ggml_tensor * llama_rlvr_min(
        ggml_context * ctx,
        ggml_tensor * a,
        ggml_tensor * b) {
    ggml_tensor * sum  = ggml_add(ctx, a, b);
    ggml_tensor * diff = ggml_abs(ctx, ggml_sub(ctx, a, b));
    return ggml_scale(ctx, ggml_sub(ctx, sum, diff), 0.5f);
}

// Differentiable log_softmax over ne[0] (vocab dimension) for logits [V, T].
// Uses ggml_soft_max + ggml_clamp(eps, 1.0f) + ggml_log: for p >= eps the backward
// through log and softmax yields exact (d_logp - p * sum(d_logp)) without overflow.
static inline ggml_tensor * llama_rlvr_log_softmax(
        ggml_context * ctx,
        ggml_tensor * logits,
        float eps = 1e-12f) {
    ggml_tensor * p   = ggml_soft_max(ctx, logits);
    ggml_tensor * p_c = ggml_clamp(ctx, p, eps, 1.0f);
    return ggml_log(ctx, p_c);
}

// Differentiable gather of per-position log-probabilities from log_p [V, T] using I32 tok_ids:
//   - If tok_ids has shape [T] (1D), gathers 1 token per position and returns [T].
//   - If tok_ids has shape [K, T] (2D), gathers K tokens per position and returns [K, T].
static inline ggml_tensor * llama_rlvr_gather_logp(
        ggml_context * ctx,
        ggml_tensor * log_p,
        ggml_tensor * tok_ids) {
    const int64_t V = log_p->ne[0];
    const int64_t T = log_p->ne[1];
    ggml_tensor * lp_cont = ggml_is_contiguous(log_p) ? log_p : ggml_cont(ctx, log_p);
    ggml_tensor * lp_3d   = ggml_reshape_3d(ctx, lp_cont, 1, V, T);

    const bool is_1d = (tok_ids->ne[1] == 1 && tok_ids->ne[0] == T);
    ggml_tensor * ids_2d = is_1d ? ggml_reshape_2d(ctx, tok_ids, 1, T) : tok_ids;
    const int64_t K      = ids_2d->ne[0];

    ggml_tensor * gathered = ggml_get_rows(ctx, lp_3d, ids_2d); // [1, K, T, 1]
    if (is_1d) {
        return ggml_reshape_1d(ctx, gathered, T);
    }
    return ggml_reshape_2d(ctx, gathered, K, T);
}

// Reduce per-token values [T] (or [1, T]) weighted by token_mask [T] into a scalar [1].
// If normalizer > 0.0f, scales sum(vals * mask) by 1.0f / normalizer (e.g. Dr. GRPO constant budget).
// If normalizer <= 0.0f, divides by max(sum(mask), 1e-6f) dynamically inside the graph.
static inline ggml_tensor * llama_rlvr_masked_reduce(
        ggml_context * ctx,
        ggml_tensor * per_tok,
        ggml_tensor * token_mask,
        float normalizer = 0.0f) {
    const int64_t T = ggml_nelements(per_tok);
    ggml_tensor * v_1d = (per_tok->ne[0] == T && per_tok->ne[1] == 1)
        ? per_tok
        : ggml_reshape_1d(ctx, ggml_is_contiguous(per_tok) ? per_tok : ggml_cont(ctx, per_tok), T);
    if (!token_mask) {
        const float denom = (normalizer > 0.0f) ? normalizer : (float) std::max<int64_t>(1, T);
        return ggml_scale(ctx, ggml_sum(ctx, v_1d), 1.0f / denom);
    }
    ggml_tensor * m_1d = (token_mask->ne[0] == T && token_mask->ne[1] == 1)
        ? token_mask
        : ggml_reshape_1d(ctx, ggml_is_contiguous(token_mask) ? token_mask : ggml_cont(ctx, token_mask), T);
    ggml_tensor * weighted = ggml_mul(ctx, v_1d, m_1d);
    ggml_tensor * total    = ggml_sum(ctx, weighted);
    if (normalizer > 0.0f) {
        return ggml_scale(ctx, total, 1.0f / normalizer);
    }
    ggml_tensor * denom = ggml_clamp(ctx, ggml_sum(ctx, m_1d), 1e-6f, 1e30f);
    return ggml_div(ctx, total, denom);
}

// Assistant-masked supervised fine-tuning (SFT) negative log-likelihood loss:
//   s_logits:   F32 [V, T]
//   target_ids: I32 [T] (token IDs predicted at each position 0..T-1)
//   token_mask: F32 [T] (0.0 on prompt/pad, >= 1.0 on assistant completion / boosted stop tokens)
static inline ggml_tensor * llama_rlvr_masked_sft_loss(
        ggml_context * ctx,
        ggml_tensor * s_logits,
        ggml_tensor * target_ids,
        ggml_tensor * token_mask,
        float normalizer = 0.0f) {
    ggml_tensor * log_p  = llama_rlvr_log_softmax(ctx, s_logits);
    ggml_tensor * log_py = llama_rlvr_gather_logp(ctx, log_p, target_ids); // [T]
    ggml_tensor * nll    = ggml_neg(ctx, log_py);
    return llama_rlvr_masked_reduce(ctx, nll, token_mask, normalizer);
}

// ============================================================================
// 3. On-Policy Distillation (GKD / Thinking Machines OPD)
// ============================================================================

enum llama_opd_mode {
    LLAMA_OPD_RKL       = 0, // Masked mode-seeking Reverse-KL: KL(p_S || p_T)
    LLAMA_OPD_JSD       = 1, // Masked Generalized JSD: beta*KL(p_T || m) + (1-beta)*KL(p_S || m)
    LLAMA_OPD_FKL       = 2, // Masked Forward-KL: KL(p_T || p_S)
    LLAMA_OPD_TOKEN_ADV = 3, // Per-token OPD advantage-weighted Reverse-KL on rollout tokens y_t
};

static inline llama_opd_mode llama_opd_mode_from_name(const std::string & name) {
    if (name.empty() || name == "rkl") return LLAMA_OPD_RKL;
    if (name == "jsd")                 return LLAMA_OPD_JSD;
    if (name == "fkl" || name == "kl") return LLAMA_OPD_FKL;
    if (name == "token_adv" || name == "opd_adv") return LLAMA_OPD_TOKEN_ADV;
    throw std::runtime_error("llama-rlvr: unknown OPD mode '" + name + "' (expected rkl, jsd, fkl, token_adv)");
}

struct llama_opd_cfg {
    llama_opd_mode mode        = LLAMA_OPD_RKL;
    float               jsd_beta    = 0.5f;   // mixture weight for Generalized JSD
    float               temperature = 1.0f;   // softmax temperature (full-vocab divergence scales by T^2)
    float               eps         = 1e-7f;  // probability floor for log stability
    float               normalizer  = 0.0f;   // <=0 divides by sum(mask); >0 uses fixed normalizer
};

// Host-side helper: compute Thinking Machines per-token OPD advantage
//   A_t = log p_T(y_t) - log p_S(y_t)   (equivalently - (log p_S(y_t) - log p_T(y_t))).
static inline std::vector<float> llama_opd_token_advantages(
        const std::vector<float> & student_logp,
        const std::vector<float> & teacher_logp) {
    const size_t n = std::min(student_logp.size(), teacher_logp.size());
    std::vector<float> adv(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        adv[i] = teacher_logp[i] - student_logp[i];
    }
    return adv;
}

// Full-vocabulary On-Policy Distillation loss graph:
//   s_logits:       F32 [V, T] student logits on student-generated rollouts
//   t_logits:       F32 [V, T] teacher logits on the exact same rollout tokens
//   token_mask:     F32 [T]    assistant mask (0 on prompt, >=1 on assistant/stop tokens; nullptr = all ones)
//   rollout_ids:    optional I32 [T] (required for LLAMA_OPD_TOKEN_ADV)
//   old_student_lp: optional F32 [T] detached rollout student log-probs for multi-step TOKEN_ADV
//                   (if nullptr in TOKEN_ADV, uses exact gradient-equivalent 0.5 * (log p_S(y_t) - log p_T(y_t))^2
//                    whose gradient is identical to -(log p_T(y_t) - sg(log p_S(y_t))) * grad log p_S(y_t))
static inline ggml_tensor * llama_opd_loss(
        ggml_context * ctx,
        ggml_tensor * s_logits,
        ggml_tensor * t_logits,
        ggml_tensor * token_mask,
        const llama_opd_cfg & cfg = llama_opd_cfg(),
        ggml_tensor * rollout_ids = nullptr,
        ggml_tensor * old_student_lp = nullptr) {
    const int64_t T = s_logits->ne[1];
    const float temp = std::max(cfg.temperature, 1e-4f);
    ggml_tensor * zs = (temp == 1.0f) ? s_logits : ggml_scale(ctx, s_logits, 1.0f / temp);
    ggml_tensor * zt = (temp == 1.0f) ? t_logits : ggml_scale(ctx, t_logits, 1.0f / temp);

    if (cfg.mode == LLAMA_OPD_TOKEN_ADV) {
        if (!rollout_ids) {
            throw std::invalid_argument("llama_opd_loss(TOKEN_ADV): rollout_ids [T] is required");
        }
        ggml_tensor * logp_s_all = llama_rlvr_log_softmax(ctx, zs, std::min(cfg.eps, 1e-12f));
        ggml_tensor * logp_t_all = llama_rlvr_log_softmax(ctx, zt, std::min(cfg.eps, 1e-12f));
        ggml_tensor * logp_s_y   = llama_rlvr_gather_logp(ctx, logp_s_all, rollout_ids); // [T]
        ggml_tensor * logp_t_y   = llama_rlvr_gather_logp(ctx, logp_t_all, rollout_ids); // [T]

        ggml_tensor * per_tok = nullptr;
        if (old_student_lp) {
            // Exact token-level OPD advantage: A_t = log p_T(y_t) - log p_S_old(y_t)
            // Minimize -A_t * log p_S(y_t) = (log p_S_old(y_t) - log p_T(y_t)) * log p_S(y_t)
            ggml_tensor * neg_adv = ggml_sub(ctx, old_student_lp, logp_t_y);
            per_tok = ggml_mul(ctx, logp_s_y, neg_adv);
        } else {
            // Single-pass online OPD: 0.5 * (log p_S(y_t) - log p_T(y_t))^2
            // Gradient w.r.t. theta is (log p_S(y_t) - log p_T(y_t)) * grad log p_S(y_t) = -A_t * grad log p_S(y_t).
            ggml_tensor * diff = ggml_sub(ctx, logp_s_y, logp_t_y);
            per_tok = ggml_scale(ctx, ggml_sqr(ctx, diff), 0.5f);
        }
        return llama_rlvr_masked_reduce(ctx, per_tok, token_mask, cfg.normalizer);
    }

    const float eps = std::max(cfg.eps, 1e-12f);
    ggml_tensor * p_s   = ggml_soft_max(ctx, zs);
    ggml_tensor * p_t   = ggml_soft_max(ctx, zt);
    ggml_tensor * p_s_c = ggml_clamp(ctx, p_s, eps, 1.0f);
    ggml_tensor * p_t_c = ggml_clamp(ctx, p_t, eps, 1.0f);
    ggml_tensor * lp_s  = ggml_log(ctx, p_s_c);
    ggml_tensor * lp_t  = ggml_log(ctx, p_t_c);

    ggml_tensor * elem = nullptr;
    if (cfg.mode == LLAMA_OPD_RKL) {
        // Mode-seeking Reverse-KL: sum_v p_S(v) * (log p_S(v) - log p_T(v))
        elem = ggml_mul(ctx, p_s, ggml_sub(ctx, lp_s, lp_t));
    } else if (cfg.mode == LLAMA_OPD_JSD) {
        // Generalized JSD: beta * KL(p_T || m) + (1 - beta) * KL(p_S || m)
        const float b = std::max(1e-4f, std::min(1.0f - 1e-4f, cfg.jsd_beta));
        ggml_tensor * m     = ggml_add(ctx, ggml_scale(ctx, p_t, b), ggml_scale(ctx, p_s, 1.0f - b));
        ggml_tensor * log_m = ggml_log(ctx, ggml_clamp(ctx, m, eps, 1.0f));
        ggml_tensor * kl_tm = ggml_mul(ctx, p_t, ggml_sub(ctx, lp_t, log_m));
        ggml_tensor * kl_sm = ggml_mul(ctx, p_s, ggml_sub(ctx, lp_s, log_m));
        elem = ggml_add(ctx, ggml_scale(ctx, kl_tm, b), ggml_scale(ctx, kl_sm, 1.0f - b));
    } else {
        // Forward-KL: sum_v p_T(v) * (log p_T(v) - log p_S(v))
        elem = ggml_mul(ctx, p_t, ggml_sub(ctx, lp_t, lp_s));
    }

    ggml_tensor * per_tok = ggml_reshape_1d(ctx, ggml_sum_rows(ctx, elem), T); // [T]
    ggml_tensor * loss    = llama_rlvr_masked_reduce(ctx, per_tok, token_mask, cfg.normalizer);
    if (temp != 1.0f) {
        loss = ggml_scale(ctx, loss, temp * temp);
    }
    return loss;
}

// Sparse Top-K tail-preserving On-Policy Distillation loss (zero full [V, T] teacher tensor!):
//   s_logits:    F32 [V, T]
//   topk_idx:    I32 [K, T] teacher top-K token IDs per position
//   topk_logp_t: F32 [K, T] teacher log-probabilities at topk_idx
//   token_mask:  F32 [T]    assistant mask (nullptr = all ones)
// Computes exact (K + 1)-bucket (Top-K + exact tail mass) masked Reverse-KL, JSD, or Forward-KL.
static inline ggml_tensor * llama_opd_topk_loss(
        ggml_context * ctx,
        ggml_tensor * s_logits,
        ggml_tensor * topk_idx,
        ggml_tensor * topk_logp_t,
        ggml_tensor * token_mask,
        const llama_opd_cfg & cfg = llama_opd_cfg()) {
    const int64_t T   = s_logits->ne[1];
    const float temp  = std::max(cfg.temperature, 1e-4f);
    const float eps   = std::max(cfg.eps, 1e-7f);
    ggml_tensor * zs  = (temp == 1.0f) ? s_logits : ggml_scale(ctx, s_logits, 1.0f / temp);

    ggml_tensor * logp_s_all = llama_rlvr_log_softmax(ctx, zs, std::min(eps, 1e-12f));
    ggml_tensor * lp_s_top   = llama_rlvr_gather_logp(ctx, logp_s_all, topk_idx); // [K, T]
    ggml_tensor * p_s_top    = ggml_exp(ctx, lp_s_top);                                // [K, T]

    // Exact student tail mass: p_s_tail = clamp_exact(1 - sum_k p_s_top, eps, 1) -> [1, T]
    ggml_tensor * sum_ps_top = ggml_sum_rows(ctx, p_s_top);                            // [1, T]
    ggml_tensor * p_s_tail   = llama_rlvr_clamp_exact(ctx, ggml_scale_bias(ctx, sum_ps_top, -1.0f, 1.0f), eps, 1.0f);
    ggml_tensor * lp_s_tail  = ggml_log(ctx, p_s_tail);                                // [1, T]

    // Exact teacher top-K and tail mass
    ggml_tensor * p_t_top    = ggml_exp(ctx, topk_logp_t);                             // [K, T]
    ggml_tensor * sum_pt_top = ggml_sum_rows(ctx, p_t_top);                            // [1, T]
    ggml_tensor * p_t_tail   = llama_rlvr_clamp_exact(ctx, ggml_scale_bias(ctx, sum_pt_top, -1.0f, 1.0f), eps, 1.0f);
    ggml_tensor * lp_t_tail  = ggml_log(ctx, p_t_tail);                                // [1, T]

    ggml_tensor * top_elem  = nullptr;
    ggml_tensor * tail_elem = nullptr;
    if (cfg.mode == LLAMA_OPD_RKL || cfg.mode == LLAMA_OPD_TOKEN_ADV) {
        top_elem  = ggml_mul(ctx, p_s_top,  ggml_sub(ctx, lp_s_top,  topk_logp_t));
        tail_elem = ggml_mul(ctx, p_s_tail, ggml_sub(ctx, lp_s_tail, lp_t_tail));
    } else if (cfg.mode == LLAMA_OPD_JSD) {
        const float b = std::max(1e-4f, std::min(1.0f - 1e-4f, cfg.jsd_beta));
        ggml_tensor * m_top    = ggml_add(ctx, ggml_scale(ctx, p_t_top,  b), ggml_scale(ctx, p_s_top,  1.0f - b));
        ggml_tensor * lm_top   = ggml_log(ctx, ggml_clamp(ctx, m_top, eps, 1.0f));
        ggml_tensor * klt_top  = ggml_mul(ctx, p_t_top, ggml_sub(ctx, topk_logp_t, lm_top));
        ggml_tensor * kls_top  = ggml_mul(ctx, p_s_top, ggml_sub(ctx, lp_s_top,    lm_top));
        top_elem = ggml_add(ctx, ggml_scale(ctx, klt_top, b), ggml_scale(ctx, kls_top, 1.0f - b));

        ggml_tensor * m_tail   = ggml_add(ctx, ggml_scale(ctx, p_t_tail, b), ggml_scale(ctx, p_s_tail, 1.0f - b));
        ggml_tensor * lm_tail  = ggml_log(ctx, ggml_clamp(ctx, m_tail, eps, 1.0f));
        ggml_tensor * klt_tail = ggml_mul(ctx, p_t_tail, ggml_sub(ctx, lp_t_tail, lm_tail));
        ggml_tensor * kls_tail = ggml_mul(ctx, p_s_tail, ggml_sub(ctx, lp_s_tail, lm_tail));
        tail_elem = ggml_add(ctx, ggml_scale(ctx, klt_tail, b), ggml_scale(ctx, kls_tail, 1.0f - b));
    } else {
        top_elem  = ggml_mul(ctx, p_t_top,  ggml_sub(ctx, topk_logp_t, lp_s_top));
        tail_elem = ggml_mul(ctx, p_t_tail, ggml_sub(ctx, lp_t_tail,   lp_s_tail));
    }

    ggml_tensor * div_tok = ggml_reshape_1d(ctx, ggml_add(ctx, ggml_sum_rows(ctx, top_elem), tail_elem), T);
    ggml_tensor * loss    = llama_rlvr_masked_reduce(ctx, div_tok, token_mask, cfg.normalizer);
    if (temp != 1.0f) {
        loss = ggml_scale(ctx, loss, temp * temp);
    }
    return loss;
}

// ============================================================================
// 4. Critic-Free RLVR Engine (GRPO / Dr. GRPO / DAPO + Schulman K3 KL)
// ============================================================================

enum llama_rlvr_algo {
    LLAMA_RLVR_GRPO    = 0, // Standard GRPO: (r - mean)/(std + eps), symmetric clip, per-seq norm
    LLAMA_RLVR_DR_GRPO = 1, // Dr. GRPO (2025): (r - mean) without std bias, constant token-budget norm
    LLAMA_RLVR_DAPO    = 2, // DAPO (2025): clip-higher [1-0.2, 1+0.28], dynamic sampling, token-level PG
};

static inline llama_rlvr_algo llama_rlvr_algo_from_name(const std::string & name) {
    if (name == "grpo")                            return LLAMA_RLVR_GRPO;
    if (name.empty() || name == "dr_grpo" || name == "dr-grpo") return LLAMA_RLVR_DR_GRPO;
    if (name == "dapo")                            return LLAMA_RLVR_DAPO;
    throw std::runtime_error("llama-rlvr: unknown RLVR algo '" + name + "' (expected grpo, dr_grpo, dapo)");
}

struct llama_grpo_cfg {
    llama_rlvr_algo algo             = LLAMA_RLVR_DR_GRPO;
    float                clip_low         = 0.2f;   // lower PPO/DAPO clip eps_low
    float                clip_high        = 0.28f;  // upper DAPO clip-higher eps_high
    bool                 asymmetric_clip  = false;  // DAPO always uses clip_high; for GRPO/Dr.GRPO set true to also use clip_high
    float                kl_beta          = 0.04f;  // Schulman K3 KL reference penalty weight (0 = disabled)
    float                adv_eps          = 1e-6f;  // denominator stabilizer for std normalization
    bool                 dynamic_sampling = true;   // drop zero-variance (all-0 / all-1) groups (always active for DAPO)
    float                dynamic_var_eps  = 1e-6f;  // max(r) - min(r) <= eps triggers dynamic sampling skip
    int32_t              dr_grpo_max_len  = 0;      // constant per-rollout token budget for Dr. GRPO (<=0 uses active seq len)
    float                adv_clip         = 0.0f;   // optional advantage clipping (>0 clips to [-adv_clip, +adv_clip])
};

struct llama_grpo_group_result {
    std::vector<float> advantages;
    float              mean_reward = 0.0f;
    float              std_reward  = 0.0f;
    float              min_reward  = 0.0f;
    float              max_reward  = 0.0f;
    bool               skipped     = false; // true when dynamic sampling filters out a zero-variance group
};

// Compute group-relative advantages over G rollouts for a single prompt.
static inline llama_grpo_group_result llama_grpo_compute_advantages(
        const std::vector<float> & rewards,
        const llama_grpo_cfg & cfg = llama_grpo_cfg()) {
    llama_grpo_group_result out;
    const size_t G = rewards.size();
    out.advantages.assign(G, 0.0f);
    if (G == 0) {
        out.skipped = true;
        return out;
    }

    double sum = 0.0;
    float rmin = rewards[0];
    float rmax = rewards[0];
    for (float r : rewards) {
        sum += (double) r;
        if (r < rmin) rmin = r;
        if (r > rmax) rmax = r;
    }
    const double mean = sum / (double) G;
    double var = 0.0;
    for (float r : rewards) {
        const double d = (double) r - mean;
        var += d * d;
    }
    var /= (double) G;
    const double sd = std::sqrt(var);

    out.mean_reward = (float) mean;
    out.std_reward  = (float) sd;
    out.min_reward  = rmin;
    out.max_reward  = rmax;

    const bool do_dynamic = (cfg.algo == LLAMA_RLVR_DAPO) || cfg.dynamic_sampling;
    if (do_dynamic && (rmax - rmin) <= cfg.dynamic_var_eps) {
        out.skipped = true;
        return out; // advantages remain all 0.0f
    }

    for (size_t i = 0; i < G; ++i) {
        double a = (double) rewards[i] - mean;
        if (cfg.algo == LLAMA_RLVR_GRPO || cfg.algo == LLAMA_RLVR_DAPO) {
            a /= (sd + (double) cfg.adv_eps);
        }
        // LLAMA_RLVR_DR_GRPO keeps unscaled (r_i - mean) to remove std/difficulty bias.
        if (cfg.adv_clip > 0.0f) {
            a = std::max(-(double) cfg.adv_clip, std::min((double) cfg.adv_clip, a));
        }
        out.advantages[i] = (float) a;
    }
    return out;
}

// Expand group advantages [G] and per-rollout token masks [G][L_i] into flat per-token
// advantage & algorithm-normalized token weight arrays ready for llama_grpo_loss(..., normalizer=1.0f):
//   - GRPO:    w_{i,t} = mask_{i,t} / (G * max(sum_t mask_{i,t}, 1e-6))  (per-sequence mean, averaged over G)
//   - Dr.GRPO: w_{i,t} = mask_{i,t} / (G * L_const)                      (constant budget removes length bias!)
//   - DAPO:    w_{i,t} = mask_{i,t} / max(sum_{i,t} mask_{i,t}, 1e-6)    (token-level PG loss!)
static inline void llama_grpo_pack_group_weights(
        const llama_grpo_group_result & grp,
        const std::vector<std::vector<float>> & rollout_masks,
        const llama_grpo_cfg & cfg,
        std::vector<float> & out_token_adv,
        std::vector<float> & out_token_weights) {
    out_token_adv.clear();
    out_token_weights.clear();
    const size_t G = rollout_masks.size();
    if (G == 0 || grp.advantages.size() != G) {
        return;
    }

    size_t total_len = 0;
    size_t max_len   = 0;
    double total_mask = 0.0;
    std::vector<double> seq_masks(G, 0.0);
    for (size_t i = 0; i < G; ++i) {
        total_len += rollout_masks[i].size();
        if (rollout_masks[i].size() > max_len) max_len = rollout_masks[i].size();
        for (float m : rollout_masks[i]) {
            seq_masks[i] += (double) m;
            total_mask   += (double) m;
        }
    }

    out_token_adv.reserve(total_len);
    out_token_weights.reserve(total_len);

    if (grp.skipped) {
        out_token_adv.assign(total_len, 0.0f);
        out_token_weights.assign(total_len, 0.0f);
        return;
    }

    const double l_const = (cfg.dr_grpo_max_len > 0) ? (double) cfg.dr_grpo_max_len : (double) std::max<size_t>(1, max_len);
    const double inv_g   = 1.0 / (double) G;
    const double inv_tot = 1.0 / std::max(total_mask, 1e-6);

    for (size_t i = 0; i < G; ++i) {
        double scale = 1.0;
        if (cfg.algo == LLAMA_RLVR_GRPO) {
            scale = inv_g / std::max(seq_masks[i], 1e-6);
        } else if (cfg.algo == LLAMA_RLVR_DR_GRPO) {
            scale = inv_g / l_const;
        } else {
            // DAPO token-level policy gradient normalization
            scale = inv_tot;
        }
        for (float m : rollout_masks[i]) {
            out_token_adv.push_back(grp.advantages[i]);
            out_token_weights.push_back((float) ((double) m * scale));
        }
    }
}

// Unbiased, non-negative Schulman K3 KL estimator (per token):
//   KL_K3(pi || ref) = exp(log_ref - log_pi) - (log_ref - log_pi) - 1
// Properties:
//   - Always >= 0, equals 0 (with 0 gradient) iff log_pi == log_ref
//   - E_{y ~ pi}[KL_K3] = KL(pi || ref) exactly.
static inline ggml_tensor * llama_rlvr_kl_k3(
        ggml_context * ctx,
        ggml_tensor * log_pi,
        ggml_tensor * log_ref,
        float delta_clip = 20.0f) {
    ggml_tensor * delta = ggml_sub(ctx, log_ref, log_pi);
    ggml_tensor * d_c   = llama_rlvr_clamp_exact(ctx, delta, -delta_clip, delta_clip);
    return ggml_sub(ctx, ggml_expm1(ctx, d_c), d_c);
}

// Differentiable GRPO / Dr. GRPO / DAPO clipped surrogate + optional Schulman K3 KL penalty
// operating directly on per-token log-probabilities [T]:
//   log_pi:       F32 [T] current policy log p_theta(y_t | x, y_{<t}) (differentiable)
//   old_log_pi:   F32 [T] rollout behavior policy log p_old(y_t) (constant input; nullptr = pure on-policy PG)
//   ref_log_pi:   F32 [T] optional frozen reference policy log p_ref(y_t) for K3 KL penalty (nullptr disables KL)
//   advantages:   F32 [T] per-token advantages (group-relative RLVR + optional OPD token advantages)
//   token_mask:   F32 [T] per-token weights/mask (0 on prompt, >0 on completion)
//   normalizer:   <=0 divides by sum(token_mask); >0 scales sum by 1/normalizer (pass 1.0f with pack_group_weights)
static inline ggml_tensor * llama_grpo_loss_from_logp(
        ggml_context * ctx,
        ggml_tensor * log_pi,
        ggml_tensor * old_log_pi,
        ggml_tensor * ref_log_pi,
        ggml_tensor * advantages,
        ggml_tensor * token_mask,
        const llama_grpo_cfg & cfg = llama_grpo_cfg(),
        float normalizer = 0.0f,
        ggml_tensor ** pg_loss_out = nullptr,
        ggml_tensor ** kl_loss_out = nullptr) {
    ggml_tensor * pg_tok = nullptr;
    if (old_log_pi) {
        const float eps_lo   = std::max(0.0f, cfg.clip_low);
        const bool  use_asym = (cfg.algo == LLAMA_RLVR_DAPO) || cfg.asymmetric_clip;
        const float eps_hi   = std::max(0.0f, use_asym ? cfg.clip_high : cfg.clip_low);
        const float r_lo     = std::max(1e-4f, 1.0f - eps_lo);
        const float r_hi     = 1.0f + eps_hi;

        ggml_tensor * log_ratio  = llama_rlvr_clamp_exact(ctx, ggml_sub(ctx, log_pi, old_log_pi), -20.0f, 20.0f);
        ggml_tensor * ratio      = ggml_exp(ctx, log_ratio);
        ggml_tensor * ratio_clip = llama_rlvr_clamp_exact(ctx, ratio, r_lo, r_hi);
        ggml_tensor * surr1      = ggml_mul(ctx, ratio, advantages);
        ggml_tensor * surr2      = ggml_mul(ctx, ratio_clip, advantages);
        pg_tok = ggml_neg(ctx, llama_rlvr_min(ctx, surr1, surr2));
    } else {
        // Pure single-step on-policy policy gradient: -A_t * log p_theta(y_t)
        pg_tok = ggml_neg(ctx, ggml_mul(ctx, log_pi, advantages));
    }

    ggml_tensor * pg_loss = llama_rlvr_masked_reduce(ctx, pg_tok, token_mask, normalizer);
    if (pg_loss_out) *pg_loss_out = pg_loss;

    ggml_tensor * kl_loss = nullptr;
    if (cfg.kl_beta > 0.0f && ref_log_pi) {
        ggml_tensor * kl_tok = llama_rlvr_kl_k3(ctx, log_pi, ref_log_pi);
        kl_loss = llama_rlvr_masked_reduce(ctx, kl_tok, token_mask, normalizer);
    }
    if (kl_loss_out) *kl_loss_out = kl_loss;

    if (kl_loss && cfg.kl_beta > 0.0f) {
        return ggml_add(ctx, pg_loss, ggml_scale(ctx, kl_loss, cfg.kl_beta));
    }
    return pg_loss;
}

// End-to-end differentiable GRPO / Dr. GRPO / DAPO loss graph directly from student logits [V, T]
// and rollout token IDs [T] (I32).
static inline ggml_tensor * llama_grpo_loss(
        ggml_context * ctx,
        ggml_tensor * s_logits,
        ggml_tensor * rollout_tok_ids,
        ggml_tensor * old_log_pi,
        ggml_tensor * ref_log_pi,
        ggml_tensor * advantages,
        ggml_tensor * token_mask,
        const llama_grpo_cfg & cfg = llama_grpo_cfg(),
        float normalizer = 0.0f,
        ggml_tensor ** pg_loss_out = nullptr,
        ggml_tensor ** kl_loss_out = nullptr) {
    ggml_tensor * log_p  = llama_rlvr_log_softmax(ctx, s_logits);
    ggml_tensor * log_pi = llama_rlvr_gather_logp(ctx, log_p, rollout_tok_ids);
    return llama_grpo_loss_from_logp(
        ctx, log_pi, old_log_pi, ref_log_pi, advantages, token_mask, cfg, normalizer, pg_loss_out, kl_loss_out);
}

// ============================================================================
// 5. Built-in Verifier Interface (Math, JSON/Tool-Call Schema, Format/Stop)
// ============================================================================

struct llama_rlvr_verify_result {
    float       reward        = 0.0f;
    float       correctness   = 0.0f;
    float       format_reward = 0.0f;
    bool        passed        = false;
    std::string extracted;
    std::string reason;
};

struct llama_rlvr_format_cfg {
    bool   require_think_close = true;   // reward balanced <think>...</think>, penalize unclosed <think>
    bool   require_im_end      = true;   // reward clean <|im_end|> termination
    float  think_bonus         = 0.10f;  // bonus for properly closed </think>
    float  im_end_bonus        = 0.10f;  // bonus for clean <|im_end|>
    float  unclosed_think_pen  = -0.25f; // penalty for <think> rambling without </think>
    float  overlong_pen        = -0.20f; // penalty when response exceeds soft_max_chars
    size_t soft_max_chars      = 0;      // 0 = disabled
};

namespace llama_rlvr_detail {

static inline std::string trim(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

static inline std::string strip_think_and_stop(const std::string & s) {
    std::string out = s;
    const std::string close_tag = "</think>";
    const size_t pos = out.rfind(close_tag);
    if (pos != std::string::npos) {
        out = out.substr(pos + close_tag.size());
    }
    const std::string end_tok = "<|im_end|>";
    const size_t epos = out.find(end_tok);
    if (epos != std::string::npos) {
        out = out.substr(0, epos);
    }
    return trim(out);
}

// Extract contents of the last \boxed{...} with arbitrary brace nesting.
static inline std::string extract_last_boxed(const std::string & text) {
    const std::string key = "\\boxed{";
    size_t pos = text.rfind(key);
    if (pos == std::string::npos) {
        return "";
    }
    size_t i = pos + key.size();
    int depth = 1;
    std::string inner;
    while (i < text.size() && depth > 0) {
        const char c = text[i++];
        if (c == '{') {
            ++depth;
            inner.push_back(c);
        } else if (c == '}') {
            --depth;
            if (depth > 0) inner.push_back(c);
        } else {
            inner.push_back(c);
        }
    }
    return (depth == 0) ? trim(inner) : "";
}

static inline bool parse_number_or_fraction(const std::string & raw, double & out_val) {
    std::string s = trim(raw);
    if (s.empty()) return false;
    // Strip surrounding $ or % or trailing period
    while (!s.empty() && (s.front() == '$' || s.front() == ' ')) s.erase(s.begin());
    while (!s.empty() && (s.back() == '$' || s.back() == '.' || s.back() == ' ')) s.pop_back();
    if (s.empty()) return false;

    // Handle \frac{a}{b} or \dfrac{a}{b} or \tfrac{a}{b}
    const std::string frac_prefixes[3] = { "\\frac{", "\\dfrac{", "\\tfrac{" };
    for (const std::string & pfx : frac_prefixes) {
        if (s.size() > pfx.size() && s.compare(0, pfx.size(), pfx) == 0) {
            size_t i = pfx.size();
            int depth = 1;
            std::string num_s;
            while (i < s.size() && depth > 0) {
                char c = s[i++];
                if (c == '{') { ++depth; num_s.push_back(c); }
                else if (c == '}') { --depth; if (depth > 0) num_s.push_back(c); }
                else { num_s.push_back(c); }
            }
            if (depth != 0 || i >= s.size() || s[i] != '{') return false;
            ++i;
            depth = 1;
            std::string den_s;
            while (i < s.size() && depth > 0) {
                char c = s[i++];
                if (c == '{') { ++depth; den_s.push_back(c); }
                else if (c == '}') { --depth; if (depth > 0) den_s.push_back(c); }
                else { den_s.push_back(c); }
            }
            double num = 0.0, den = 0.0;
            if (depth == 0 && parse_number_or_fraction(num_s, num) && parse_number_or_fraction(den_s, den) && std::fabs(den) > 1e-18) {
                out_val = num / den;
                return true;
            }
            return false;
        }
    }

    // Remove thousands commas and spaces
    std::string clean;
    clean.reserve(s.size());
    for (char c : s) {
        if (c != ',' && !std::isspace((unsigned char) c)) clean.push_back(c);
    }
    if (clean.empty()) return false;

    // Handle a/b fraction
    const size_t slash = clean.find('/');
    if (slash != std::string::npos && clean.find('/', slash + 1) == std::string::npos) {
        double num = 0.0, den = 0.0;
        if (parse_number_or_fraction(clean.substr(0, slash), num) &&
            parse_number_or_fraction(clean.substr(slash + 1), den) &&
            std::fabs(den) > 1e-18) {
            out_val = num / den;
            return true;
        }
        return false;
    }

    char * endp = nullptr;
    const double v = std::strtod(clean.c_str(), &endp);
    if (endp == clean.c_str() || *endp != '\0' || !std::isfinite(v)) {
        return false;
    }
    out_val = v;
    return true;
}

static inline std::string extract_final_math_token(const std::string & response) {
    const std::string visible = strip_think_and_stop(response);
    std::string boxed = extract_last_boxed(visible);
    if (!boxed.empty()) return boxed;
    boxed = extract_last_boxed(response);
    if (!boxed.empty()) return boxed;

    // GSM8K "#### <answer>" marker
    const size_t hpos = visible.rfind("####");
    if (hpos != std::string::npos) {
        return trim(visible.substr(hpos + 4));
    }

    // Fallback: last numeric / fraction literal in visible text
    std::string last_num;
    size_t i = 0;
    while (i < visible.size()) {
        const char c = visible[i];
        const bool start_sign = (c == '-' || c == '+') && (i + 1 < visible.size()) &&
                                (std::isdigit((unsigned char) visible[i + 1]) || visible[i + 1] == '.');
        if (std::isdigit((unsigned char) c) || start_sign) {
            size_t j = i + (start_sign ? 1 : 0);
            while (j < visible.size() &&
                   (std::isdigit((unsigned char) visible[j]) || visible[j] == '.' ||
                    visible[j] == ',' || visible[j] == '/')) {
                ++j;
            }
            // Strip trailing punctuation
            while (j > i && (visible[j - 1] == '.' || visible[j - 1] == ',' || visible[j - 1] == '/')) {
                --j;
            }
            if (j > i) last_num = visible.substr(i, j - i);
            i = j;
        } else {
            ++i;
        }
    }
    return last_num;
}

// Lightweight strict recursive-descent JSON parser (zero external dependencies)
// for tool-call schema verification.
struct mini_json {
    enum kind_t { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } kind = J_NULL;
    bool                              bval = false;
    double                            nval = 0.0;
    std::string                       sval;
    std::vector<mini_json>            arr;
    std::map<std::string, mini_json>  obj;

    std::string as_string_repr() const {
        switch (kind) {
            case J_STR:  return sval;
            case J_BOOL: return bval ? "true" : "false";
            case J_NULL: return "null";
            case J_NUM: {
                if (std::fabs(nval - std::nearbyint(nval)) < 1e-9) {
                    return std::to_string((long long) std::nearbyint(nval));
                }
                return std::to_string(nval);
            }
            default: return "";
        }
    }
};

struct mini_json_parser {
    const std::string & s;
    size_t              pos = 0;

    void skip_ws() {
        while (pos < s.size() && std::isspace((unsigned char) s[pos])) ++pos;
    }

    bool parse_string(std::string & out) {
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            const char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= s.size()) return false;
                const char e = s[pos++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        auto parse_hex4 = [&](uint32_t & val) -> bool {
                            if (pos + 4 > s.size()) return false;
                            val = 0;
                            for (int k = 0; k < 4; ++k) {
                                const unsigned char ch = (unsigned char) s[pos + (size_t) k];
                                uint32_t d = 0;
                                if (ch >= '0' && ch <= '9')      d = (uint32_t) (ch - '0');
                                else if (ch >= 'a' && ch <= 'f') d = (uint32_t) (ch - 'a' + 10);
                                else if (ch >= 'A' && ch <= 'F') d = (uint32_t) (ch - 'A' + 10);
                                else return false;
                                val = (val << 4) | d;
                            }
                            pos += 4;
                            return true;
                        };
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos + 2 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) return false;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                return false;
                            }
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            return false;
                        }
                        if (cp <= 0x7Fu) {
                            out.push_back((char) cp);
                        } else if (cp <= 0x7FFu) {
                            out.push_back((char) (0xC0u | (cp >> 6)));
                            out.push_back((char) (0x80u | (cp & 0x3Fu)));
                        } else if (cp <= 0xFFFFu) {
                            out.push_back((char) (0xE0u | (cp >> 12)));
                            out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back((char) (0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back((char) (0xF0u | (cp >> 18)));
                            out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
                            out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back((char) (0x80u | (cp & 0x3Fu)));
                        }
                    } break;
                    default: return false;
                }
            } else {
                if ((unsigned char) c < 0x20) return false;
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(mini_json & out) {
        skip_ws();
        if (pos >= s.size()) return false;
        const char c = s[pos];
        if (c == '{') {
            out = mini_json();
            out.kind = mini_json::J_OBJ;
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
            while (pos < s.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= s.size() || s[pos] != ':') return false;
                ++pos;
                mini_json v;
                if (!parse_value(v)) return false;
                out.obj[k] = std::move(v);
                skip_ws();
                if (pos >= s.size()) return false;
                if (s[pos] == '}') { ++pos; return true; }
                if (s[pos] != ',') return false;
                ++pos;
            }
            return false;
        }
        if (c == '[') {
            out = mini_json();
            out.kind = mini_json::J_ARR;
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
            while (pos < s.size()) {
                mini_json v;
                if (!parse_value(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos >= s.size()) return false;
                if (s[pos] == ']') { ++pos; return true; }
                if (s[pos] != ',') return false;
                ++pos;
            }
            return false;
        }
        if (c == '"') {
            out = mini_json();
            out.kind = mini_json::J_STR;
            return parse_string(out.sval);
        }
        if (s.compare(pos, 4, "true") == 0) {
            out = mini_json(); out.kind = mini_json::J_BOOL; out.bval = true; pos += 4; return true;
        }
        if (s.compare(pos, 5, "false") == 0) {
            out = mini_json(); out.kind = mini_json::J_BOOL; out.bval = false; pos += 5; return true;
        }
        if (s.compare(pos, 4, "null") == 0) {
            out = mini_json(); out.kind = mini_json::J_NULL; pos += 4; return true;
        }
        if (c == '-' || std::isdigit((unsigned char) c)) {
            const char * start = s.c_str() + pos;
            char * endp = nullptr;
            const double v = std::strtod(start, &endp);
            if (endp == start || !std::isfinite(v)) return false;
            out = mini_json();
            out.kind = mini_json::J_NUM;
            out.nval = v;
            pos = (size_t) (endp - s.c_str());
            return true;
        }
        return false;
    }
};

static inline std::string extract_json_payload(const std::string & response) {
    const std::string visible = strip_think_and_stop(response);
    // Check explicit tool-call tags first
    const std::pair<std::string, std::string> tags[3] = {
        { "<zyphra_tool_call>", "</zyphra_tool_call>" },
        { "<tool_call>",        "</tool_call>"        },
        { "```json",            "```"                 },
    };
    for (const auto & tg : tags) {
        const size_t a = visible.find(tg.first);
        if (a != std::string::npos) {
            const size_t start = a + tg.first.size();
            const size_t b = visible.find(tg.second, start);
            if (b != std::string::npos) {
                return trim(visible.substr(start, b - start));
            }
        }
    }
    // Fallback: first balanced {...} block
    const size_t open = visible.find('{');
    if (open == std::string::npos) return "";
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (size_t i = open; i < visible.size(); ++i) {
        const char c = visible[i];
        if (in_str) {
            if (esc) { esc = false; }
            else if (c == '\\') { esc = true; }
            else if (c == '"') { in_str = false; }
            continue;
        }
        if (c == '"') { in_str = true; }
        else if (c == '{') { ++depth; }
        else if (c == '}') {
            --depth;
            if (depth == 0) return visible.substr(open, i - open + 1);
        }
    }
    return "";
}

} // namespace llama_rlvr_detail

struct llama_rlvr_verifier {
    // 1. Format & stop-token reward shaping (</think> + <|im_end|> + overlong guard).
    static inline float score_format(
            const std::string & response,
            const llama_rlvr_format_cfg & cfg = llama_rlvr_format_cfg(),
            std::string * reason_out = nullptr) {
        float score = 0.0f;
        std::string notes;

        if (cfg.require_think_close) {
            const size_t t_open  = response.find("<think>");
            const size_t t_close = response.find("</think>");
            if (t_open != std::string::npos && t_close == std::string::npos) {
                score += cfg.unclosed_think_pen;
                notes += "unclosed_think;";
            } else if (t_close != std::string::npos && (t_open == std::string::npos || t_open < t_close)) {
                score += cfg.think_bonus;
                notes += "think_closed;";
            }
        }

        if (cfg.require_im_end) {
            const std::string end_tok = "<|im_end|>";
            const size_t epos = response.find(end_tok);
            if (epos != std::string::npos) {
                const std::string after = llama_rlvr_detail::trim(response.substr(epos + end_tok.size()));
                if (after.empty()) {
                    score += cfg.im_end_bonus;
                    notes += "clean_im_end;";
                } else {
                    notes += "trailing_after_im_end;";
                }
            } else {
                notes += "missing_im_end;";
            }
        }

        if (cfg.soft_max_chars > 0 && response.size() > cfg.soft_max_chars) {
            score += cfg.overlong_pen;
            notes += "overlong;";
        }

        if (reason_out) *reason_out = notes;
        return score;
    }

    // 2. Exact math answer verifier (\boxed{...}, ####, fractions, numeric match).
    static inline llama_rlvr_verify_result verify_math(
            const std::string & response,
            const std::string & expected,
            float num_tol = 1e-6f,
            const llama_rlvr_format_cfg * fmt_cfg = nullptr) {
        llama_rlvr_verify_result res;
        res.extracted = llama_rlvr_detail::extract_final_math_token(response);
        const std::string exp_clean = llama_rlvr_detail::trim(expected);

        bool matched = false;
        if (!res.extracted.empty() && !exp_clean.empty()) {
            if (res.extracted == exp_clean) {
                matched = true;
            } else {
                double v_got = 0.0, v_exp = 0.0;
                if (llama_rlvr_detail::parse_number_or_fraction(res.extracted, v_got) &&
                    llama_rlvr_detail::parse_number_or_fraction(exp_clean, v_exp)) {
                    const double scale = std::max(1.0, std::fabs(v_exp));
                    if (std::fabs(v_got - v_exp) <= (double) num_tol * scale) {
                        matched = true;
                    }
                }
            }
        }

        res.passed      = matched;
        res.correctness = matched ? 1.0f : 0.0f;
        res.reason      = matched ? "math_match" : "math_mismatch";
        if (fmt_cfg) {
            std::string fmt_notes;
            res.format_reward = score_format(response, *fmt_cfg, &fmt_notes);
            if (!fmt_notes.empty()) res.reason += ":" + fmt_notes;
        }
        res.reward = res.correctness + res.format_reward;
        return res;
    }

    // 3. JSON / tool-call schema verifier (<zyphra_tool_call>, <tool_call>, ```json, or raw JSON object).
    static inline llama_rlvr_verify_result verify_json_tool(
            const std::string & response,
            const std::string & expected_tool_name,
            const std::vector<std::string> & required_arg_keys = {},
            const std::vector<std::pair<std::string, std::string>> & expected_arg_values = {},
            const llama_rlvr_format_cfg * fmt_cfg = nullptr) {
        llama_rlvr_verify_result res;
        res.extracted = llama_rlvr_detail::extract_json_payload(response);

        if (res.extracted.empty()) {
            res.reason = "no_json_found";
        } else {
            llama_rlvr_detail::mini_json_parser parser{ res.extracted, 0 };
            llama_rlvr_detail::mini_json root;
            bool ok = parser.parse_value(root);
            parser.skip_ws();
            if (!ok || parser.pos != res.extracted.size() || root.kind != llama_rlvr_detail::mini_json::J_OBJ) {
                res.reason = "invalid_json";
            } else {
                const auto it_name = root.obj.find("name");
                const bool name_ok = expected_tool_name.empty() ||
                    (it_name != root.obj.end() &&
                     it_name->second.kind == llama_rlvr_detail::mini_json::J_STR &&
                     it_name->second.sval == expected_tool_name);

                // Arguments may be under "arguments" (object) or directly at root if no "arguments" key
                const llama_rlvr_detail::mini_json * args_obj = &root;
                const auto it_args = root.obj.find("arguments");
                if (it_args != root.obj.end()) {
                    if (it_args->second.kind == llama_rlvr_detail::mini_json::J_OBJ) {
                        args_obj = &it_args->second;
                    } else {
                        args_obj = nullptr;
                    }
                } else if (!required_arg_keys.empty() || !expected_arg_values.empty()) {
                    // Also check "parameters" alias
                    const auto it_params = root.obj.find("parameters");
                    if (it_params != root.obj.end() && it_params->second.kind == llama_rlvr_detail::mini_json::J_OBJ) {
                        args_obj = &it_params->second;
                    }
                }

                bool keys_ok = (args_obj != nullptr);
                if (keys_ok) {
                    for (const std::string & k : required_arg_keys) {
                        if (args_obj->obj.find(k) == args_obj->obj.end()) {
                            keys_ok = false;
                            break;
                        }
                    }
                }

                bool vals_ok = keys_ok;
                if (vals_ok) {
                    for (const auto & kv : expected_arg_values) {
                        const auto it = args_obj->obj.find(kv.first);
                        if (it == args_obj->obj.end() || it->second.as_string_repr() != kv.second) {
                            vals_ok = false;
                            break;
                        }
                    }
                }

                if (name_ok && keys_ok && vals_ok) {
                    res.passed      = true;
                    res.correctness = 1.0f;
                    res.reason      = "tool_schema_ok";
                } else if (!name_ok) {
                    res.reason = "tool_name_mismatch";
                } else if (!keys_ok) {
                    res.reason = "missing_required_arg";
                } else {
                    res.reason = "arg_value_mismatch";
                }
            }
        }

        if (fmt_cfg) {
            std::string fmt_notes;
            res.format_reward = score_format(response, *fmt_cfg, &fmt_notes);
            if (!fmt_notes.empty()) res.reason += ":" + fmt_notes;
        }
        res.reward = res.correctness + res.format_reward;
        return res;
    }

    // 4. Custom verifier hook + optional format/stop-token shaping.
    static inline llama_rlvr_verify_result verify_custom(
            const std::string & response,
            const std::function<llama_rlvr_verify_result(const std::string &)> & fn,
            const llama_rlvr_format_cfg * fmt_cfg = nullptr) {
        llama_rlvr_verify_result res = fn(response);
        if (fmt_cfg) {
            std::string fmt_notes;
            res.format_reward = score_format(response, *fmt_cfg, &fmt_notes);
            if (!fmt_notes.empty()) {
                res.reason += res.reason.empty() ? fmt_notes : (":" + fmt_notes);
            }
        }
        res.reward = res.correctness + res.format_reward;
        return res;
    }
};
