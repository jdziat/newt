// Native C++ unit & end-to-end tests for On-Policy Distillation (GKD / OPD),
// Critic-Free RLVR (GRPO / Dr. GRPO / DAPO), Assistant-Masked ChatML SFT,
// Schulman K3 KL estimator, and Built-in Math/JSON-Tool/Format Verifiers.
//
// Tests:
//   [1] Assistant-only ChatML masking: zeroes prompt/user/pad gradients and scales stop/think_end gradients
//   [2] GRPO vs Dr. GRPO vs DAPO: advantage math, dynamic sampling skip of zero-variance groups,
//       asymmetric DAPO clip-higher [0.8, 1.28] gradient behavior, and Dr. GRPO constant-budget norm
//   [3] Schulman K3 KL estimator: non-negative everywhere, exact 0 + 0 grad at log_pi == log_ref,
//       and finite-difference gradient verification
//   [4] End-to-end differentiable ggml training loop on a tiny synthetic LM:
//         (4a) OPD (RKL, JSD, Token-Adv, and Top-K) strictly drops Reverse-KL with zero prompt drift
//         (4b) Dr. GRPO + Verifier + K3 KL strictly increases verifiable reward on sampled rollouts
//   [5] Built-in Verifier suite: exact math (\boxed, nested \frac, ####, numeric), JSON/tool schema,
//       and </think> + <|im_end|> format shaping

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include "../src/llama-rlvr.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fail++; \
    } \
} while (0)

static ggml_opt_optimizer_params make_zero_lr_pars(void *) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.adamw.alpha = 1e-30f;
    p.adamw.wd    = 0.0f;
    return p;
}

static ggml_opt_optimizer_params make_adamw_pars(void * ud) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    const float lr = ud ? *(const float *) ud : 1e-2f;
    p.adamw.alpha = lr;
    p.adamw.beta1 = 0.9f;
    p.adamw.beta2 = 0.999f;
    p.adamw.eps   = 1e-8f;
    p.adamw.wd    = 0.0f;
    return p;
}

static std::vector<float> host_softmax_cols(const std::vector<float> & logits, int64_t V, int64_t T) {
    std::vector<float> probs((size_t) (V * T), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        float mx = logits[(size_t) (t * V)];
        for (int64_t v = 1; v < V; ++v) mx = std::max(mx, logits[(size_t) (t * V + v)]);
        double sum = 0.0;
        for (int64_t v = 0; v < V; ++v) {
            const double e = std::exp((double) (logits[(size_t) (t * V + v)] - mx));
            probs[(size_t) (t * V + v)] = (float) e;
            sum += e;
        }
        for (int64_t v = 0; v < V; ++v) probs[(size_t) (t * V + v)] = (float) ((double) probs[(size_t) (t * V + v)] / sum);
    }
    return probs;
}

static std::vector<float> host_log_softmax_cols(const std::vector<float> & logits, int64_t V, int64_t T) {
    std::vector<float> lp((size_t) (V * T), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        float mx = logits[(size_t) (t * V)];
        for (int64_t v = 1; v < V; ++v) mx = std::max(mx, logits[(size_t) (t * V + v)]);
        double sum = 0.0;
        for (int64_t v = 0; v < V; ++v) sum += std::exp((double) (logits[(size_t) (t * V + v)] - mx));
        const double lse = (double) mx + std::log(sum);
        for (int64_t v = 0; v < V; ++v) lp[(size_t) (t * V + v)] = (float) ((double) logits[(size_t) (t * V + v)] - lse);
    }
    return lp;
}

// ----------------------------------------------------------------------------
// [1] Assistant-only ChatML masking: zero prompt grads & stop-token boost
// ----------------------------------------------------------------------------
static void test_assistant_masking_and_gradients(ggml_backend_t cpu) {
    printf("[1] Assistant-only ChatML masking & stop-token gradient boost\n");

    // Token vocabulary:
    //   0=<pad>, 1=<|im_start|>, 2=user, 3=assistant, 4=\n, 5=<|im_end|>, 6=</think>, 7..15=content
    const int32_t PAD = 0, IM_START = 1, USER = 2, ASST = 3, NL = 4, IM_END = 5, THINK_END = 6;
    const std::vector<int32_t> seq = {
        // Turn 1: user prompt (indices 0..5)
        IM_START, USER, NL, 7, 8, IM_END,
        // Turn 1: assistant prefix (indices 6..8) + response (indices 9..13)
        IM_START, ASST, NL, 9, THINK_END, 10, 11, IM_END,
        // Turn 2: user prompt (indices 14..18)
        IM_START, USER, NL, 12, IM_END,
        // Turn 2: assistant prefix (indices 19..21) + response (indices 22..24) + pad (25)
        IM_START, ASST, NL, 13, 14, IM_END, PAD
    };

    llama_rlvr_mask_cfg mcfg;
    mcfg.assistant_prefix_ids = { IM_START, ASST, NL };
    mcfg.im_end_id            = IM_END;
    mcfg.think_end_id         = THINK_END;
    mcfg.pad_id               = PAD;
    mcfg.stop_token_boost     = 3.0f;
    mcfg.shift_for_next_token = false;

    const std::vector<float> mask = llama_rlvr_build_assistant_mask(seq, mcfg);
    CHECK(mask.size() == seq.size(), "mask size mismatch");
    // Prompt & prefix tokens must be strictly 0
    for (size_t i : { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u, 25u }) {
        CHECK(mask[i] == 0.0f, "expected 0.0 at prompt/prefix/pad index %zu, got %.3f", i, mask[i]);
    }
    // Assistant content tokens must be 1.0
    for (size_t i : { 9u, 11u, 12u, 22u, 23u }) {
        CHECK(std::fabs(mask[i] - 1.0f) < 1e-6f, "expected 1.0 at assistant content index %zu, got %.3f", i, mask[i]);
    }
    // </think> (10) and <|im_end|> (13, 24) must be boosted to 3.0
    for (size_t i : { 10u, 13u, 24u }) {
        CHECK(std::fabs(mask[i] - 3.0f) < 1e-6f, "expected 3.0 boost at index %zu, got %.3f", i, mask[i]);
    }

    // Verify gradient flow through ggml autodiff:
    // Use s_logits [V, T] directly as a trainable parameter tensor (unnormalized normalizer=1.0f
    // so gradient magnitude at each position is directly proportional to its mask weight!).
    const int64_t V = 16;
    const int64_t T = (int64_t) seq.size() - 1; // shifted next-token prediction over positions 0..T-1
    std::vector<int32_t> targets((size_t) T);
    std::vector<float> mask_boost1((size_t) T), mask_boost3((size_t) T);
    mcfg.stop_token_boost     = 1.0f;
    mcfg.shift_for_next_token = true;
    const auto sh1 = llama_rlvr_build_assistant_mask(seq, mcfg);
    mcfg.stop_token_boost     = 3.0f;
    const auto sh3 = llama_rlvr_build_assistant_mask(seq, mcfg);
    for (int64_t t = 0; t < T; ++t) {
        targets[(size_t) t]     = seq[(size_t) (t + 1)];
        mask_boost1[(size_t) t] = sh1[(size_t) t];
        mask_boost3[(size_t) t] = sh3[(size_t) t];
    }

    auto compute_sft_grads = [&](const std::vector<float> & tok_mask) -> std::vector<float> {
        ggml_context * pc = ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * s_logits = ggml_new_tensor_2d(pc, GGML_TYPE_F32, V, T);
        ggml_set_name(s_logits, "s_logits");
        ggml_set_param(s_logits);
        ggml_backend_buffer_t pb = ggml_backend_alloc_ctx_tensors(pc, cpu);

        std::mt19937 rng(123);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> init_l((size_t) (V * T));
        for (float & v : init_l) v = nd(rng);
        ggml_backend_tensor_set(s_logits, init_l.data(), 0, init_l.size() * sizeof(float));

        const size_t nodes = 1024;
        ggml_context * gc = ggml_init({ nodes * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(nodes, true) + 4096, nullptr, true });
        ggml_tensor * g_tgt  = ggml_new_tensor_1d(gc, GGML_TYPE_I32, T); ggml_set_input(g_tgt);
        ggml_tensor * g_mask = ggml_new_tensor_1d(gc, GGML_TYPE_F32, T); ggml_set_input(g_mask);
        // normalizer=1.0f -> unnormalized sum(nll * mask), so gradient scales 1:1 with mask weight
        ggml_tensor * loss   = llama_rlvr_masked_sft_loss(gc, s_logits, g_tgt, g_mask, /*normalizer=*/1.0f);
        ggml_set_output(loss);

        ggml_cgraph * gf = ggml_new_graph_custom(gc, nodes, true);
        ggml_build_forward_expand(gf, loss);

        ggml_backend_t bs[1] = { cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(bs, nullptr, 1, nodes, false, true);
        ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
        op.get_opt_pars = make_zero_lr_pars;
        ggml_opt_context_t opt = ggml_opt_init(op);
        ggml_opt_set_reuse_graphs(opt, true);
        ggml_opt_prepare_alloc(opt, gc, gf, g_tgt, loss);
        ggml_opt_alloc(opt, true);
        ggml_backend_tensor_set(g_tgt,  targets.data(),  0, targets.size() * sizeof(int32_t));
        ggml_backend_tensor_set(g_mask, tok_mask.data(), 0, tok_mask.size() * sizeof(float));

        ggml_opt_result_t res = ggml_opt_result_init();
        ggml_opt_eval(opt, res);

        std::vector<float> grad((size_t) (V * T), 0.0f);
        ggml_backend_tensor_get(ggml_opt_grad_acc(opt, s_logits), grad.data(), 0, grad.size() * sizeof(float));

        ggml_opt_result_free(res);
        ggml_opt_free(opt);
        ggml_backend_sched_free(sched);
        ggml_free(gc);
        ggml_backend_buffer_free(pb);
        ggml_free(pc);
        return grad;
    };

    const std::vector<float> g1 = compute_sft_grads(mask_boost1);
    const std::vector<float> g3 = compute_sft_grads(mask_boost3);

    auto col_l2 = [&](const std::vector<float> & g, int64_t t) {
        double s = 0.0;
        for (int64_t v = 0; v < V; ++v) {
            const double x = (double) g[(size_t) (t * V + v)];
            s += x * x;
        }
        return std::sqrt(s);
    };

    // Prompt positions (mask == 0) MUST have identically zero gradient
    for (int64_t t = 0; t < T; ++t) {
        if (mask_boost3[(size_t) t] == 0.0f) {
            CHECK(col_l2(g3, t) == 0.0, "non-zero prompt gradient %.6g at position %lld", col_l2(g3, t), (long long) t);
        } else {
            CHECK(col_l2(g3, t) > 1e-4, "expected non-zero assistant gradient at position %lld", (long long) t);
        }
    }

    // Stop / </think> target positions (shifted indices 9->THINK_END, 12->IM_END, 23->IM_END) must scale 3.0x
    for (int64_t t : { (int64_t) 9, (int64_t) 12, (int64_t) 23 }) {
        const double r = col_l2(g3, t) / std::max(col_l2(g1, t), 1e-12);
        CHECK(std::fabs(r - 3.0) < 1e-4, "expected 3.0x gradient boost at pos %lld, got %.5f", (long long) t, r);
    }
    // Regular assistant content position (e.g. t=8 predicting seq[9]=9) must remain 1.0x
    const double r_reg = col_l2(g3, 8) / std::max(col_l2(g1, 8), 1e-12);
    CHECK(std::fabs(r_reg - 1.0) < 1e-4, "expected 1.0x gradient at regular assistant pos 8, got %.5f", r_reg);

    printf("  prompt_grad=0.0, stop_token_grad_ratio=%.3f (expected 3.0), regular_ratio=%.3f OK\n",
           col_l2(g3, 12) / col_l2(g1, 12), r_reg);
}

// ----------------------------------------------------------------------------
// [2] GRPO vs Dr. GRPO vs DAPO: advantages, dynamic sampling, clip-higher, length bias
// ----------------------------------------------------------------------------
static void test_grpo_drgrpo_dapo(ggml_backend_t cpu) {
    printf("[2] GRPO vs Dr. GRPO vs DAPO advantage math, dynamic sampling & clip-higher\n");

    // 2a. Advantage formulas on imbalanced rewards [1, 0, 0, 0] (mean=0.25, std=sqrt(3/16)=0.4330127)
    const std::vector<float> rew = { 1.0f, 0.0f, 0.0f, 0.0f };
    llama_grpo_cfg cfg_grpo;
    cfg_grpo.algo = LLAMA_RLVR_GRPO;
    const auto a_grpo = llama_grpo_compute_advantages(rew, cfg_grpo);

    llama_grpo_cfg cfg_dr;
    cfg_dr.algo = LLAMA_RLVR_DR_GRPO;
    const auto a_dr = llama_grpo_compute_advantages(rew, cfg_dr);

    llama_grpo_cfg cfg_dapo;
    cfg_dapo.algo = LLAMA_RLVR_DAPO;
    const auto a_dapo = llama_grpo_compute_advantages(rew, cfg_dapo);

    const double exp_std = std::sqrt(3.0 / 16.0);
    CHECK(!a_grpo.skipped && !a_dr.skipped && !a_dapo.skipped, "mixed group must not be skipped");
    CHECK(std::fabs(a_grpo.advantages[0] - (0.75 / (exp_std + 1e-6))) < 1e-4,
          "GRPO A[0] mismatch: got %.5f", a_grpo.advantages[0]);
    CHECK(std::fabs(a_dr.advantages[0] - 0.75f) < 1e-5f,
          "Dr. GRPO must NOT divide by std: expected 0.75, got %.5f", a_dr.advantages[0]);
    CHECK(std::fabs(a_dr.advantages[1] - (-0.25f)) < 1e-5f,
          "Dr. GRPO A[1] mismatch: expected -0.25, got %.5f", a_dr.advantages[1]);
    CHECK(std::fabs(a_dapo.advantages[0] - a_grpo.advantages[0]) < 1e-5f, "DAPO advantage mismatch");

    // 2b. Dynamic sampling skips zero-variance groups (all-0 and all-1)
    const std::vector<float> all_zero = { 0.0f, 0.0f, 0.0f, 0.0f };
    const std::vector<float> all_one  = { 1.0f, 1.0f, 1.0f, 1.0f };
    const auto z_dapo = llama_grpo_compute_advantages(all_zero, cfg_dapo);
    const auto o_dapo = llama_grpo_compute_advantages(all_one,  cfg_dapo);
    CHECK(z_dapo.skipped, "DAPO must skip all-0 group");
    CHECK(o_dapo.skipped, "DAPO must skip all-1 group");
    for (float a : z_dapo.advantages) CHECK(a == 0.0f, "skipped all-0 group must have 0 advantage");
    for (float a : o_dapo.advantages) CHECK(a == 0.0f, "skipped all-1 group must have 0 advantage");

    // 2c. Length bias check: two rollouts with lengths 4 and 16
    const std::vector<std::vector<float>> masks = {
        std::vector<float>(4, 1.0f),
        std::vector<float>(16, 1.0f),
    };
    const std::vector<float> r2 = { 1.0f, 0.0f };
    llama_grpo_cfg c_g; c_g.algo = LLAMA_RLVR_GRPO;
    llama_grpo_cfg c_d; c_d.algo = LLAMA_RLVR_DR_GRPO; c_d.dr_grpo_max_len = 16;
    llama_grpo_cfg c_p; c_p.algo = LLAMA_RLVR_DAPO;
    std::vector<float> adv_g, w_g, adv_d, w_d, adv_p, w_p;
    llama_grpo_pack_group_weights(llama_grpo_compute_advantages(r2, c_g), masks, c_g, adv_g, w_g);
    llama_grpo_pack_group_weights(llama_grpo_compute_advantages(r2, c_d), masks, c_d, adv_d, w_d);
    llama_grpo_pack_group_weights(llama_grpo_compute_advantages(r2, c_p), masks, c_p, adv_p, w_p);

    // GRPO gives short rollout tokens 4x higher weight than long rollout tokens (length bias!)
    CHECK(std::fabs(w_g[0] / w_g[4] - 4.0f) < 1e-5f, "GRPO sequence norm ratio expected 4.0, got %.4f", w_g[0] / w_g[4]);
    // Dr. GRPO gives EVERY token constant 1/(G * max_len) weight regardless of rollout length (zero length bias!)
    CHECK(std::fabs(w_d[0] - w_d[4]) < 1e-6f && std::fabs(w_d[0] - (1.0f / 32.0f)) < 1e-6f,
          "Dr. GRPO must assign equal constant budget weight 1/32, got %.6f vs %.6f", w_d[0], w_d[4]);
    // DAPO gives every token equal 1/total_tokens = 1/20 weight (token-level PG)
    CHECK(std::fabs(w_p[0] - w_p[4]) < 1e-6f && std::fabs(w_p[0] - (1.0f / 20.0f)) < 1e-6f,
          "DAPO must assign equal token-level weight 1/20, got %.6f vs %.6f", w_p[0], w_p[4]);

    // 2d. Asymmetric DAPO Clip-Higher [0.8, 1.28] vs GRPO Symmetric Clip [0.8, 1.20] gradient check in ggml!
    // At ratio = 1.25 (log_pi - old_log_pi = log(1.25)) with A = +1.0:
    //   - GRPO clips at 1.20 -> gradient w.r.t. log_pi MUST be 0.0
    //   - DAPO clips at 1.28 -> gradient w.r.t. log_pi MUST be -1.25 (non-zero!)
    // At ratio = 1.35 with A = +1.0:
    //   - DAPO ALSO clips at 1.28 -> gradient w.r.t. log_pi MUST be 0.0!
    auto eval_clip_grad = [&](llama_rlvr_algo algo, float ratio_val, float adv_val) -> float {
        ggml_context * pc = ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * log_pi = ggml_new_tensor_1d(pc, GGML_TYPE_F32, 1);
        ggml_set_name(log_pi, "log_pi");
        ggml_set_param(log_pi);
        ggml_backend_buffer_t pb = ggml_backend_alloc_ctx_tensors(pc, cpu);
        const float lp_val = -1.0f + std::log(ratio_val);
        ggml_backend_tensor_set(log_pi, &lp_val, 0, sizeof(float));

        const size_t nodes = 512;
        ggml_context * gc = ggml_init({ nodes * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(nodes, true) + 4096, nullptr, true });
        ggml_tensor * old_lp = ggml_new_tensor_1d(gc, GGML_TYPE_F32, 1); ggml_set_input(old_lp);
        ggml_tensor * adv    = ggml_new_tensor_1d(gc, GGML_TYPE_F32, 1); ggml_set_input(adv);
        ggml_tensor * msk    = ggml_new_tensor_1d(gc, GGML_TYPE_F32, 1); ggml_set_input(msk);

        llama_grpo_cfg cfg;
        cfg.algo      = algo;
        cfg.clip_low  = 0.2f;
        cfg.clip_high = 0.28f;
        cfg.kl_beta   = 0.0f;

        ggml_tensor * loss = llama_grpo_loss_from_logp(gc, log_pi, old_lp, nullptr, adv, msk, cfg, 1.0f);
        ggml_set_output(loss);
        ggml_cgraph * gf = ggml_new_graph_custom(gc, nodes, true);
        ggml_build_forward_expand(gf, loss);

        ggml_backend_t bs[1] = { cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(bs, nullptr, 1, nodes, false, true);
        ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
        op.get_opt_pars = make_zero_lr_pars;
        ggml_opt_context_t opt = ggml_opt_init(op);
        ggml_opt_set_reuse_graphs(opt, true);
        ggml_opt_prepare_alloc(opt, gc, gf, old_lp, loss);
        ggml_opt_alloc(opt, true);
        const float old_v = -1.0f, one = 1.0f;
        ggml_backend_tensor_set(old_lp, &old_v,   0, sizeof(float));
        ggml_backend_tensor_set(adv,    &adv_val, 0, sizeof(float));
        ggml_backend_tensor_set(msk,    &one,     0, sizeof(float));

        ggml_opt_result_t res = ggml_opt_result_init();
        ggml_opt_eval(opt, res);
        float g_val = 0.0f;
        ggml_backend_tensor_get(ggml_opt_grad_acc(opt, log_pi), &g_val, 0, sizeof(float));

        ggml_opt_result_free(res);
        ggml_opt_free(opt);
        ggml_backend_sched_free(sched);
        ggml_free(gc);
        ggml_backend_buffer_free(pb);
        ggml_free(pc);
        return g_val;
    };

    const float g_grpo_125 = eval_clip_grad(LLAMA_RLVR_GRPO, 1.25f, 1.0f);
    const float g_dapo_125 = eval_clip_grad(LLAMA_RLVR_DAPO, 1.25f, 1.0f);
    const float g_dapo_135 = eval_clip_grad(LLAMA_RLVR_DAPO, 1.35f, 1.0f);
    const float g_dapo_075 = eval_clip_grad(LLAMA_RLVR_DAPO, 0.75f, -1.0f);

    CHECK(std::fabs(g_grpo_125) < 1e-5f, "GRPO at ratio=1.25 must be clipped (grad=0), got %.5f", g_grpo_125);
    CHECK(std::fabs(g_dapo_125 - (-1.25f)) < 1e-4f, "DAPO at ratio=1.25 must NOT clip (grad=-1.25), got %.5f", g_dapo_125);
    CHECK(std::fabs(g_dapo_135) < 1e-5f, "DAPO at ratio=1.35 must be clipped (grad=0), got %.5f", g_dapo_135);
    CHECK(std::fabs(g_dapo_075) < 1e-5f, "DAPO at ratio=0.75 with A=-1 must be clipped (grad=0), got %.5f", g_dapo_075);

    printf("  Dr.GRPO A[0]=%.2f (GRPO=%.3f) | DAPO skip(all0/all1)=OK | clip grad @1.25: GRPO=%.3f DAPO=%.3f @1.35=%.3f OK\n",
           a_dr.advantages[0], a_grpo.advantages[0], g_grpo_125, g_dapo_125, g_dapo_135);
}

// ----------------------------------------------------------------------------
// [3] Schulman K3 KL estimator: non-negative, 0 at log_pi==log_ref, exact grad
// ----------------------------------------------------------------------------
static void test_schulman_k3_kl(ggml_backend_t cpu) {
    printf("[3] Schulman K3 KL estimator (non-negativity, zero at equality, exact grad)\n");
    const std::vector<float> log_ref_vals = { -2.0f, -1.5f, -0.8f, -3.0f, -0.5f, -1.2f };
    const std::vector<float> log_pi_vals  = { -2.0f, -2.2f, -0.3f, -1.5f, -2.0f, -1.2f };
    const int64_t N = (int64_t) log_pi_vals.size();

    ggml_context * pc = ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * log_pi = ggml_new_tensor_1d(pc, GGML_TYPE_F32, N);
    ggml_set_name(log_pi, "log_pi");
    ggml_set_param(log_pi);
    ggml_backend_buffer_t pb = ggml_backend_alloc_ctx_tensors(pc, cpu);
    ggml_backend_tensor_set(log_pi, log_pi_vals.data(), 0, (size_t) N * sizeof(float));

    const size_t nodes = 512;
    ggml_context * gc = ggml_init({ nodes * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(nodes, true) + 4096, nullptr, true });
    ggml_tensor * log_ref = ggml_new_tensor_1d(gc, GGML_TYPE_F32, N); ggml_set_input(log_ref);
    ggml_tensor * kl_vec  = llama_rlvr_kl_k3(gc, log_pi, log_ref); ggml_set_output(kl_vec);
    ggml_tensor * kl_sum  = ggml_sum(gc, kl_vec); ggml_set_output(kl_sum);

    ggml_cgraph * gf = ggml_new_graph_custom(gc, nodes, true);
    ggml_build_forward_expand(gf, kl_sum);

    ggml_backend_t bs[1] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(bs, nullptr, 1, nodes, false, true);
    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
    op.get_opt_pars = make_zero_lr_pars;
    ggml_opt_context_t opt = ggml_opt_init(op);
    ggml_opt_set_reuse_graphs(opt, true);
    ggml_opt_prepare_alloc(opt, gc, gf, log_ref, kl_sum);
    ggml_opt_alloc(opt, true);
    ggml_backend_tensor_set(log_ref, log_ref_vals.data(), 0, (size_t) N * sizeof(float));

    ggml_opt_result_t res = ggml_opt_result_init();
    ggml_opt_eval(opt, res);

    std::vector<float> kl_out((size_t) N, 0.0f);
    std::vector<float> grad_out((size_t) N, 0.0f);
    ggml_backend_tensor_get(kl_vec, kl_out.data(), 0, (size_t) N * sizeof(float));
    ggml_backend_tensor_get(ggml_opt_grad_acc(opt, log_pi), grad_out.data(), 0, (size_t) N * sizeof(float));

    for (int64_t i = 0; i < N; ++i) {
        const double d       = (double) log_ref_vals[(size_t) i] - (double) log_pi_vals[(size_t) i];
        const double ref_kl  = std::expm1(d) - d;
        const double ref_g   = 1.0 - std::exp(d); // d/d(log_pi) [exp(log_ref - log_pi) - (log_ref - log_pi) - 1]
        CHECK(kl_out[(size_t) i] >= -1e-7f, "K3 KL must be non-negative, got %.6g at i=%lld", kl_out[(size_t) i], (long long) i);
        if (std::fabs(d) < 1e-7) {
            CHECK(std::fabs(kl_out[(size_t) i]) < 1e-6f, "K3 KL at equality must be 0, got %.6g", kl_out[(size_t) i]);
            CHECK(std::fabs(grad_out[(size_t) i]) < 1e-6f, "K3 KL grad at equality must be 0, got %.6g", grad_out[(size_t) i]);
        } else {
            CHECK(kl_out[(size_t) i] > 0.0f, "K3 KL at d!=0 must be strictly positive");
        }
        CHECK(std::fabs((double) kl_out[(size_t) i] - ref_kl) < 1e-4 * std::max(1.0, ref_kl),
              "K3 KL value mismatch at i=%lld: got %.6f ref %.6f", (long long) i, kl_out[(size_t) i], ref_kl);
        CHECK(std::fabs((double) grad_out[(size_t) i] - ref_g) < 1e-4 * std::max(1.0, std::fabs(ref_g)),
              "K3 KL grad mismatch at i=%lld: got %.6f ref %.6f", (long long) i, grad_out[(size_t) i], ref_g);
    }

    ggml_opt_result_free(res);
    ggml_opt_free(opt);
    ggml_backend_sched_free(sched);
    ggml_free(gc);
    ggml_backend_buffer_free(pb);
    ggml_free(pc);
    printf("  K3 KL non-negative, exact 0 at log_pi==log_ref, analytical grad verified OK\n");
}

// ----------------------------------------------------------------------------
// [4] End-to-end differentiable ggml training loop on a tiny synthetic LM:
//     (4a) OPD (RKL + JSD + Token-Adv + Top-K) drops Reverse-KL with zero prompt drift
//     (4b) Dr. GRPO + Verifier + K3 KL increases verifiable reward
// ----------------------------------------------------------------------------
static void test_end_to_end_opd_and_drgrpo_training(ggml_backend_t cpu) {
    printf("[4] End-to-end differentiable ggml training loop (OPD + Dr. GRPO)\n");

    // (4a) Tiny synthetic linear LM: logits = W_out @ embd(input_ids), shape [V, T]
    const int64_t V = 16, D = 12, T = 8;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    // Fixed input token sequence: positions 0..2 are prompt (mask=0), positions 3..7 are assistant (mask=1, stop=3)
    const std::vector<int32_t> x_ids = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const std::vector<float> asst_mask = { 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 3.0f };

    // Teacher logits [V, T]: peaked on specific target tokens per position
    std::vector<float> teacher_logits((size_t) (V * T), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t v = 0; v < V; ++v) teacher_logits[(size_t) (t * V + v)] = 0.1f * nd(rng);
        teacher_logits[(size_t) (t * V + ((t * 3 + 5) % V))] = 3.5f;
        teacher_logits[(size_t) (t * V + ((t * 3 + 6) % V))] = 1.8f;
    }

    // Run OPD training with Reverse-KL and verify loss drops sharply & prompt rows of embd stay frozen!
    auto run_opd_mode = [&](llama_opd_mode mode, const char * label) -> std::pair<float, float> {
        ggml_context * pc = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * embd  = ggml_new_tensor_2d(pc, GGML_TYPE_F32, D, V);
        ggml_tensor * w_out = ggml_new_tensor_2d(pc, GGML_TYPE_F32, D, V);
        ggml_set_name(embd,  "embd");
        ggml_set_name(w_out, "w_out");
        ggml_set_param(embd);
        ggml_set_param(w_out);
        ggml_backend_buffer_t pb = ggml_backend_alloc_ctx_tensors(pc, cpu);

        std::mt19937 r2(77);
        std::vector<float> e_init((size_t) (D * V)), w_init((size_t) (D * V));
        for (float & x : e_init) x = nd(r2);
        for (float & x : w_init) x = nd(r2);
        ggml_backend_tensor_set(embd,  e_init.data(), 0, e_init.size() * sizeof(float));
        ggml_backend_tensor_set(w_out, w_init.data(), 0, w_init.size() * sizeof(float));

        const size_t nodes = 1024;
        ggml_context * gc = ggml_init({ nodes * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(nodes, true) + 4096, nullptr, true });
        ggml_tensor * g_x     = ggml_new_tensor_1d(gc, GGML_TYPE_I32, T);    ggml_set_input(g_x);
        ggml_tensor * g_tlog  = ggml_new_tensor_2d(gc, GGML_TYPE_F32, V, T); ggml_set_input(g_tlog);
        ggml_tensor * g_mask  = ggml_new_tensor_1d(gc, GGML_TYPE_F32, T);    ggml_set_input(g_mask);
        ggml_tensor * g_yids  = (mode == LLAMA_OPD_TOKEN_ADV) ? ggml_new_tensor_1d(gc, GGML_TYPE_I32, T) : nullptr;
        if (g_yids) ggml_set_input(g_yids);

        ggml_tensor * h       = ggml_get_rows(gc, embd, g_x);       // [D, T]
        ggml_tensor * s_log   = ggml_mul_mat(gc, w_out, h);         // [V, T]
        ggml_set_output(s_log);

        llama_opd_cfg ocfg;
        ocfg.mode = mode;
        ggml_tensor * loss = llama_opd_loss(
            gc, s_log, g_tlog, g_mask, ocfg,
            mode == LLAMA_OPD_TOKEN_ADV ? g_yids : nullptr, nullptr);
        ggml_set_output(loss);

        ggml_cgraph * gf = ggml_new_graph_custom(gc, nodes, true);
        ggml_build_forward_expand(gf, loss);

        float lr = 0.08f;
        ggml_backend_t bs[1] = { cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(bs, nullptr, 1, nodes, false, true);
        ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
        op.get_opt_pars    = make_adamw_pars;
        op.get_opt_pars_ud = &lr;
        ggml_opt_context_t opt = ggml_opt_init(op);
        ggml_opt_set_reuse_graphs(opt, true);
        ggml_opt_prepare_alloc(opt, gc, gf, g_x, loss);

        ggml_opt_result_t res = ggml_opt_result_init();
        std::vector<int32_t> y_sample((size_t) T, 0);
        for (int64_t t = 0; t < T; ++t) y_sample[(size_t) t] = (int32_t) ((t * 3 + 5) % V);

        float loss_first = 0.0f, loss_last = 0.0f;
        for (int step = 0; step < 35; ++step) {
            ggml_opt_alloc(opt, true);
            ggml_backend_tensor_set(g_x,    x_ids.data(),          0, x_ids.size() * sizeof(int32_t));
            ggml_backend_tensor_set(g_tlog, teacher_logits.data(), 0, teacher_logits.size() * sizeof(float));
            ggml_backend_tensor_set(g_mask, asst_mask.data(),      0, asst_mask.size() * sizeof(float));
            if (mode == LLAMA_OPD_TOKEN_ADV) {
                ggml_backend_tensor_set(g_yids, y_sample.data(), 0, y_sample.size() * sizeof(int32_t));
            }
            ggml_opt_eval(opt, res);
            const float lv = ggml_opt_result_loss_last(res);
            if (step == 0) loss_first = lv;
            loss_last = lv;
        }

        // For RKL check that prompt-only embeddings (tokens 1, 2, 3) were NEVER modified!
        if (mode == LLAMA_OPD_RKL) {
            std::vector<float> e_after((size_t) (D * V));
            ggml_backend_tensor_get(embd, e_after.data(), 0, e_after.size() * sizeof(float));
            double prompt_drift = 0.0;
            for (int32_t tok : { 1, 2, 3 }) {
                for (int64_t d = 0; d < D; ++d) {
                    prompt_drift = std::max(prompt_drift,
                        std::fabs((double) e_after[(size_t) (tok * D + d)] - (double) e_init[(size_t) (tok * D + d)]));
                }
            }
            CHECK(prompt_drift < 1e-6, "[%s] prompt token embeddings must not drift under assistant mask, got %.6g", label, prompt_drift);
        }

        ggml_opt_result_free(res);
        ggml_opt_free(opt);
        ggml_backend_sched_free(sched);
        ggml_free(gc);
        ggml_backend_buffer_free(pb);
        ggml_free(pc);
        return { loss_first, loss_last };
    };

    const auto rkl_res = run_opd_mode(LLAMA_OPD_RKL, "OPD-RKL");
    const auto jsd_res = run_opd_mode(LLAMA_OPD_JSD, "OPD-JSD");
    const auto adv_res = run_opd_mode(LLAMA_OPD_TOKEN_ADV, "OPD-TokenAdv");
    CHECK(rkl_res.second < rkl_res.first * 0.15f, "OPD RKL must drop strongly: %.4f -> %.4f", rkl_res.first, rkl_res.second);
    CHECK(jsd_res.second < jsd_res.first * 0.15f, "OPD JSD must drop strongly: %.4f -> %.4f", jsd_res.first, jsd_res.second);
    CHECK(adv_res.second < adv_res.first * 0.15f, "OPD Token-Adv must drop strongly: %.4f -> %.4f", adv_res.first, adv_res.second);

    // Also verify sparse Top-K tail-preserving OPD drops Reverse-KL cleanly
    {
        const int64_t K = 4;
        const std::vector<float> t_lp = host_log_softmax_cols(teacher_logits, V, T);
        std::vector<int32_t> topk_idx((size_t) (K * T));
        std::vector<float>   topk_lp((size_t) (K * T));
        for (int64_t t = 0; t < T; ++t) {
            std::vector<std::pair<float, int32_t>> pairs((size_t) V);
            for (int64_t v = 0; v < V; ++v) pairs[(size_t) v] = { t_lp[(size_t) (t * V + v)], (int32_t) v };
            std::sort(pairs.begin(), pairs.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            for (int64_t k = 0; k < K; ++k) {
                topk_idx[(size_t) (t * K + k)] = pairs[(size_t) k].second;
                topk_lp[(size_t) (t * K + k)]  = pairs[(size_t) k].first;
            }
        }

        ggml_context * pc = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * embd  = ggml_new_tensor_2d(pc, GGML_TYPE_F32, D, V); ggml_set_name(embd, "embd_tk"); ggml_set_param(embd);
        ggml_tensor * w_out = ggml_new_tensor_2d(pc, GGML_TYPE_F32, D, V); ggml_set_name(w_out, "w_tk");   ggml_set_param(w_out);
        ggml_backend_buffer_t pb = ggml_backend_alloc_ctx_tensors(pc, cpu);
        std::mt19937 r3(99);
        std::vector<float> e_init((size_t) (D * V)), w_init((size_t) (D * V));
        for (float & x : e_init) x = nd(r3);
        for (float & x : w_init) x = nd(r3);
        ggml_backend_tensor_set(embd,  e_init.data(), 0, e_init.size() * sizeof(float));
        ggml_backend_tensor_set(w_out, w_init.data(), 0, w_init.size() * sizeof(float));

        const size_t nodes = 1024;
        ggml_context * gc = ggml_init({ nodes * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(nodes, true) + 4096, nullptr, true });
        ggml_tensor * g_x    = ggml_new_tensor_1d(gc, GGML_TYPE_I32, T);    ggml_set_input(g_x);
        ggml_tensor * g_idx  = ggml_new_tensor_2d(gc, GGML_TYPE_I32, K, T); ggml_set_input(g_idx);
        ggml_tensor * g_tlp  = ggml_new_tensor_2d(gc, GGML_TYPE_F32, K, T); ggml_set_input(g_tlp);
        ggml_tensor * g_mask = ggml_new_tensor_1d(gc, GGML_TYPE_F32, T);    ggml_set_input(g_mask);

        ggml_tensor * s_log  = ggml_mul_mat(gc, w_out, ggml_get_rows(gc, embd, g_x));
        llama_opd_cfg ocfg;
        ocfg.mode = LLAMA_OPD_RKL;
        ggml_tensor * loss   = llama_opd_topk_loss(gc, s_log, g_idx, g_tlp, g_mask, ocfg);
        ggml_set_output(loss);

        ggml_cgraph * gf = ggml_new_graph_custom(gc, nodes, true);
        ggml_build_forward_expand(gf, loss);

        float lr = 0.08f;
        ggml_backend_t bs[1] = { cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(bs, nullptr, 1, nodes, false, true);
        ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
        op.get_opt_pars    = make_adamw_pars;
        op.get_opt_pars_ud = &lr;
        ggml_opt_context_t opt = ggml_opt_init(op);
        ggml_opt_set_reuse_graphs(opt, true);
        ggml_opt_prepare_alloc(opt, gc, gf, g_x, loss);
        ggml_opt_result_t res = ggml_opt_result_init();

        float l0 = 0.0f, l1 = 0.0f;
        for (int step = 0; step < 30; ++step) {
            ggml_opt_alloc(opt, true);
            ggml_backend_tensor_set(g_x,    x_ids.data(),    0, x_ids.size() * sizeof(int32_t));
            ggml_backend_tensor_set(g_idx,  topk_idx.data(), 0, topk_idx.size() * sizeof(int32_t));
            ggml_backend_tensor_set(g_tlp,  topk_lp.data(),  0, topk_lp.size() * sizeof(float));
            ggml_backend_tensor_set(g_mask, asst_mask.data(), 0, asst_mask.size() * sizeof(float));
            ggml_opt_eval(opt, res);
            const float lv = ggml_opt_result_loss_last(res);
            if (step == 0) l0 = lv;
            l1 = lv;
        }
        CHECK(l1 < l0 * 0.2f, "Top-K OPD RKL must drop strongly: %.4f -> %.4f", l0, l1);
        ggml_opt_result_free(res);
        ggml_opt_free(opt);
        ggml_backend_sched_free(sched);
        ggml_free(gc);
        ggml_backend_buffer_free(pb);
        ggml_free(pc);
        printf("  OPD losses: RKL %.3f->%.3f | JSD %.3f->%.3f | TokenAdv %.3f->%.3f | TopK %.3f->%.3f OK\n",
               rkl_res.first, rkl_res.second, jsd_res.first, jsd_res.second, adv_res.first, adv_res.second, l0, l1);
    }

    // (4b) End-to-end Dr. GRPO RLVR training loop on a synthetic verifiable math policy!
    // Policy produces 2-token completions from V=8 token dictionary where each token maps to a string:
    //   tok 0..3 = wrong numbers ("1", "2", "3", "4"), tok 4 = "\\boxed{42}", tok 5 = "<|im_end|>",
    //   tok 6 = "<think>...", tok 7 = "</think>"
    // Verifier scores rendered completion against expected math answer "42" + format bonus for <|im_end|>.
    {
        const int64_t RV = 8, RD = 8, G = 8, L = 2; // G rollouts * L completion tokens = 16 tokens per step
        const int64_t BT = G * L;
        const std::vector<std::string> vocab = {
            "1", "2", "3", "4", "\\boxed{42}", "<|im_end|>", "<think>ramble", "</think>"
        };

        ggml_context * pc = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * pos_emb = ggml_new_tensor_2d(pc, GGML_TYPE_F32, RD, L);  ggml_set_name(pos_emb, "rl_pos");
        ggml_tensor * head    = ggml_new_tensor_2d(pc, GGML_TYPE_F32, RD, RV); ggml_set_name(head,    "rl_head");
        ggml_set_param(head);
        ggml_backend_buffer_t pb = ggml_backend_alloc_ctx_tensors(pc, cpu);

        std::vector<float> pe_data((size_t) (RD * L), 0.0f);
        // Orthogonal position features for slot 0 and slot 1
        for (int64_t d = 0; d < RD / 2; ++d) pe_data[(size_t) (0 * RD + d)] = 1.0f;
        for (int64_t d = RD / 2; d < RD; ++d) pe_data[(size_t) (1 * RD + d)] = 1.0f;
        std::vector<float> h_init((size_t) (RD * RV), 0.0f); // uniform initial policy (~1/8 = 12.5% per token)
        ggml_backend_tensor_set(pos_emb, pe_data.data(), 0, pe_data.size() * sizeof(float));
        ggml_backend_tensor_set(head,    h_init.data(),  0, h_init.size() * sizeof(float));

        // Compute initial reference log-probs (uniform = -log(8))
        const float uniform_lp = -std::log((float) RV);

        const size_t nodes = 1024;
        ggml_context * gc = ggml_init({ nodes * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(nodes, true) + 4096, nullptr, true });
        ggml_tensor * g_pos   = ggml_new_tensor_1d(gc, GGML_TYPE_I32, BT); ggml_set_input(g_pos);
        ggml_tensor * g_yids  = ggml_new_tensor_1d(gc, GGML_TYPE_I32, BT); ggml_set_input(g_yids);
        ggml_tensor * g_oldlp = ggml_new_tensor_1d(gc, GGML_TYPE_F32, BT); ggml_set_input(g_oldlp);
        ggml_tensor * g_reflp = ggml_new_tensor_1d(gc, GGML_TYPE_F32, BT); ggml_set_input(g_reflp);
        ggml_tensor * g_adv   = ggml_new_tensor_1d(gc, GGML_TYPE_F32, BT); ggml_set_input(g_adv);
        ggml_tensor * g_w     = ggml_new_tensor_1d(gc, GGML_TYPE_F32, BT); ggml_set_input(g_w);

        ggml_tensor * feat    = ggml_get_rows(gc, pos_emb, g_pos); // [RD, BT]
        ggml_tensor * s_log   = ggml_mul_mat(gc, head, feat);      // [RV, BT]
        ggml_set_output(s_log);

        llama_grpo_cfg rcfg;
        rcfg.algo            = LLAMA_RLVR_DR_GRPO;
        rcfg.clip_low        = 0.2f;
        rcfg.clip_high       = 0.28f;
        rcfg.kl_beta         = 0.02f;
        rcfg.dr_grpo_max_len = (int32_t) L;
        rcfg.dynamic_sampling = true;

        ggml_tensor * pg_out = nullptr;
        ggml_tensor * kl_out = nullptr;
        ggml_tensor * loss   = llama_grpo_loss(
            gc, s_log, g_yids, g_oldlp, g_reflp, g_adv, g_w, rcfg, /*normalizer=*/1.0f, &pg_out, &kl_out);
        ggml_set_output(loss);

        ggml_cgraph * gf = ggml_new_graph_custom(gc, nodes, true);
        ggml_build_forward_expand(gf, loss);

        float lr = 0.06f;
        ggml_backend_t bs[1] = { cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(bs, nullptr, 1, nodes, false, true);
        ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
        op.get_opt_pars    = make_adamw_pars;
        op.get_opt_pars_ud = &lr;
        ggml_opt_context_t opt = ggml_opt_init(op);
        ggml_opt_set_reuse_graphs(opt, true);
        ggml_opt_prepare_alloc(opt, gc, gf, g_pos, loss);
        ggml_opt_result_t res = ggml_opt_result_init();

        std::vector<int32_t> pos_idx((size_t) BT);
        for (int64_t g = 0; g < G; ++g) for (int64_t l = 0; l < L; ++l) pos_idx[(size_t) (g * L + l)] = (int32_t) l;
        const std::vector<float> ref_lp_vec((size_t) BT, uniform_lp);

        llama_rlvr_format_cfg fcfg;
        fcfg.require_think_close = true;
        fcfg.require_im_end      = true;
        fcfg.think_bonus         = 0.0f;
        fcfg.im_end_bonus        = 0.25f;
        fcfg.unclosed_think_pen  = -0.25f;

        auto eval_expected_reward = [&](const std::vector<float> & head_w) -> double {
            // Compute exact logits for position 0 and position 1
            std::vector<float> lg((size_t) (RV * L), 0.0f);
            for (int64_t l = 0; l < L; ++l) {
                for (int64_t v = 0; v < RV; ++v) {
                    float s = 0.0f;
                    for (int64_t d = 0; d < RD; ++d) s += head_w[(size_t) (v * RD + d)] * pe_data[(size_t) (l * RD + d)];
                    lg[(size_t) (l * RV + v)] = s;
                }
            }
            const auto pr = host_softmax_cols(lg, RV, L);
            double er = 0.0;
            for (int64_t a = 0; a < RV; ++a) {
                for (int64_t b = 0; b < RV; ++b) {
                    const std::string text = vocab[(size_t) a] + " " + vocab[(size_t) b];
                    const auto vr = llama_rlvr_verifier::verify_math(text, "42", 1e-6f, &fcfg);
                    er += (double) pr[(size_t) a] * (double) pr[(size_t) (RV + b)] * (double) vr.reward;
                }
            }
            return er;
        };

        std::vector<float> h_cur((size_t) (RD * RV));
        ggml_backend_tensor_get(head, h_cur.data(), 0, h_cur.size() * sizeof(float));
        const double rew_before = eval_expected_reward(h_cur);

        std::mt19937 s_rng(42);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        const std::vector<std::vector<float>> group_masks((size_t) G, std::vector<float>((size_t) L, 1.0f));

        for (int step = 0; step < 80; ++step) {
            ggml_backend_tensor_get(head, h_cur.data(), 0, h_cur.size() * sizeof(float));
            // Compute current slot logits & probs on host to sample G on-policy rollouts
            std::vector<float> lg((size_t) (RV * L), 0.0f);
            for (int64_t l = 0; l < L; ++l) {
                for (int64_t v = 0; v < RV; ++v) {
                    float s = 0.0f;
                    for (int64_t d = 0; d < RD; ++d) s += h_cur[(size_t) (v * RD + d)] * pe_data[(size_t) (l * RD + d)];
                    lg[(size_t) (l * RV + v)] = s;
                }
            }
            const auto pr = host_softmax_cols(lg, RV, L);
            const auto lp = host_log_softmax_cols(lg, RV, L);

            std::vector<int32_t> y_ids((size_t) BT);
            std::vector<float>   old_lp((size_t) BT);
            std::vector<float>   rewards((size_t) G, 0.0f);

            for (int64_t g = 0; g < G; ++g) {
                int32_t toks[2] = { 0, 0 };
                for (int64_t l = 0; l < L; ++l) {
                    float u = u01(s_rng);
                    float cdf = 0.0f;
                    int32_t pick = (int32_t) (RV - 1);
                    for (int64_t v = 0; v < RV; ++v) {
                        cdf += pr[(size_t) (l * RV + v)];
                        if (u <= cdf) { pick = (int32_t) v; break; }
                    }
                    toks[l] = pick;
                    y_ids[(size_t) (g * L + l)]  = pick;
                    old_lp[(size_t) (g * L + l)] = lp[(size_t) (l * RV + pick)];
                }
                const std::string text = vocab[(size_t) toks[0]] + " " + vocab[(size_t) toks[1]];
                rewards[(size_t) g] = llama_rlvr_verifier::verify_math(text, "42", 1e-6f, &fcfg).reward;
            }

            const auto grp = llama_grpo_compute_advantages(rewards, rcfg);
            if (grp.skipped) {
                continue; // Dynamic sampling: skip zero-variance batch
            }
            std::vector<float> tok_adv, tok_w;
            llama_grpo_pack_group_weights(grp, group_masks, rcfg, tok_adv, tok_w);

            ggml_opt_alloc(opt, true);
            ggml_backend_tensor_set(g_pos,   pos_idx.data(),    0, pos_idx.size() * sizeof(int32_t));
            ggml_backend_tensor_set(g_yids,  y_ids.data(),      0, y_ids.size() * sizeof(int32_t));
            ggml_backend_tensor_set(g_oldlp, old_lp.data(),     0, old_lp.size() * sizeof(float));
            ggml_backend_tensor_set(g_reflp, ref_lp_vec.data(), 0, ref_lp_vec.size() * sizeof(float));
            ggml_backend_tensor_set(g_adv,   tok_adv.data(),    0, tok_adv.size() * sizeof(float));
            ggml_backend_tensor_set(g_w,     tok_w.data(),      0, tok_w.size() * sizeof(float));
            ggml_opt_eval(opt, res);
        }

        ggml_backend_tensor_get(head, h_cur.data(), 0, h_cur.size() * sizeof(float));
        const double rew_after = eval_expected_reward(h_cur);
        CHECK(rew_after > rew_before + 0.55,
              "Dr. GRPO must strongly raise expected verifiable reward: %.3f -> %.3f", rew_before, rew_after);
        CHECK(rew_after > 0.90, "expected final reward > 0.90 (max=1.25), got %.3f", rew_after);

        ggml_opt_result_free(res);
        ggml_opt_free(opt);
        ggml_backend_sched_free(sched);
        ggml_free(gc);
        ggml_backend_buffer_free(pb);
        ggml_free(pc);
        printf("  Dr. GRPO expected verifiable reward: %.3f -> %.3f (max 1.25) OK\n", rew_before, rew_after);
    }
}

// ----------------------------------------------------------------------------
// [5] Built-in Verifier Suite (Math, JSON/Tool-Call Schema, Format/Stop)
// ----------------------------------------------------------------------------
static void test_builtin_verifiers() {
    printf("[5] Built-in Verifiers (Math, JSON/Tool-Call Schema, Format/Stop)\n");

    llama_rlvr_format_cfg fcfg;
    fcfg.require_think_close = true;
    fcfg.require_im_end      = true;
    fcfg.think_bonus         = 0.1f;
    fcfg.im_end_bonus        = 0.1f;
    fcfg.unclosed_think_pen  = -0.25f;

    // 5a. Math verifier
    {
        const auto r1 = llama_rlvr_verifier::verify_math(
            "<think>2 + 2 = 4, and 6 * 7 = 42.</think>\n\nThe answer is \\boxed{42}.<|im_end|>", "42", 1e-6f, &fcfg);
        CHECK(r1.passed && r1.correctness == 1.0f, "boxed int math failed: %s", r1.reason.c_str());
        CHECK(std::fabs(r1.format_reward - 0.2f) < 1e-5f, "expected +0.2 format bonus, got %.3f", r1.format_reward);

        const auto r2 = llama_rlvr_verifier::verify_math(
            "<think>simplify 3/6</think>\\boxed{\\frac{3}{6}}<|im_end|>", "0.5", 1e-6f, &fcfg);
        CHECK(r2.passed, "nested \\boxed{\\frac{3}{6}} == 0.5 failed (extracted='%s')", r2.extracted.c_str());

        const auto r3 = llama_rlvr_verifier::verify_math("Final value #### 1,234", "1234");
        CHECK(r3.passed, "GSM8K #### 1,234 failed (extracted='%s')", r3.extracted.c_str());

        // Unclosed <think> rambling penalty & wrong answer
        const auto r4 = llama_rlvr_verifier::verify_math("<think>maybe 42? no wait 99...", "42", 1e-6f, &fcfg);
        CHECK(!r4.passed && r4.format_reward < 0.0f, "unclosed think rambling must fail & incur negative format reward");
    }

    // 5b. JSON / tool-call schema verifier
    {
        const std::string good_tool =
            "<think>Need weather lookup.</think>\n"
            "<zyphra_tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Austin\", \"units\": \"metric\"}}</zyphra_tool_call><|im_end|>";
        const auto t1 = llama_rlvr_verifier::verify_json_tool(
            good_tool, "get_weather", { "city", "units" }, { { "city", "Austin" } }, &fcfg);
        CHECK(t1.passed && std::fabs(t1.reward - 1.2f) < 1e-5f, "valid tool call failed: %s", t1.reason.c_str());

        const std::string missing_arg =
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Austin\"}}</tool_call>";
        const auto t2 = llama_rlvr_verifier::verify_json_tool(missing_arg, "get_weather", { "city", "units" });
        CHECK(!t2.passed && t2.reason == "missing_required_arg", "missing arg should fail, got %s", t2.reason.c_str());

        const std::string bad_json = "<zyphra_tool_call>{\"name\": \"get_weather\", broken}</zyphra_tool_call>";
        const auto t3 = llama_rlvr_verifier::verify_json_tool(bad_json, "get_weather");
        CHECK(!t3.passed && t3.reason == "invalid_json", "malformed JSON should fail, got %s", t3.reason.c_str());
    }

    printf("  Math, JSON/tool-call schema, and </think>+<|im_end|> format verifiers OK\n");
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);

    test_assistant_masking_and_gradients(cpu);
    test_grpo_drgrpo_dapo(cpu);
    test_schulman_k3_kl(cpu);
    test_end_to_end_opd_and_drgrpo_training(cpu);
    test_builtin_verifiers();

    ggml_backend_free(cpu);

    if (g_fail > 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_fail);
        return 1;
    }
    printf("ALL RLVR / ON-POLICY DISTILLATION TESTS PASSED!\n");
    return 0;
}
