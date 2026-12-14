// Comprehensive native C++ verification of all advanced LittleBit QAT & compression additions:
//   [1] GSQ 2-class logistic noise + QuEST Trust-Region STE (ggml_sign_ste_ex, CPU & GPU)
//   [2] Native C++ FWHT + SpinQuant/QuaRot RMSNorm offline folding (llama-quest-hadamard.h)
//   [3] Native C++ RCO exact-budget allocator, expert pruning, Item 7 frequency-weighted per-expert RCO, & GSQ scalar quantizer
//   [4] Native C++ Activation-Aware / Whitened Dual-SVID Init (ASVD diag & SVD-LLM Cholesky + Hessian ALS)
//   [5] All 5 distillation divergences (kl, rkl, jsd, skew_fkl, skew_rkl), chunked LM head parity, & MoE router KL loss (CPU & GPU)
//   [6] Full native C++ end-to-end pipeline: whitened init + RCO schedule -> train (Cautious Lion4bit + GSQ + QuEST + JSD + chunked LM head + offloaded checkpoints) -> export -> eval

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"
#include "gguf.h"

#include "../src/llama-lbqat.h"
#include "../src/llama-lbqat-model.h"
#include "../src/llama-lbqat-train.h"
#include "../src/llama-lbqat-init.h"
#include "../src/llama-gsq-rco.h"
#include "../src/llama-quest-hadamard.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

// Run a small forward+backward graph on backend `be` and return scalar loss + grad of `param`.
static void run_fwd_bwd(ggml_backend_t be, ggml_context * ctx, ggml_tensor * param, ggml_tensor * loss,
                        const std::vector<std::pair<ggml_tensor *, std::vector<float>>> & inputs,
                        float & loss_val, std::vector<float> & grad_out) {
    ggml_set_param(param);
    ggml_set_loss(loss);
    ggml_set_output(loss);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, true);
    ggml_build_forward_expand(gf, loss);
    ggml_cgraph * gb = ggml_graph_dup(ctx, gf, /*force_grads=*/false);
    ggml_build_backward_expand(ctx, gb, nullptr, GGML_TYPE_F32, nullptr);
    ggml_tensor * grad = ggml_graph_get_grad(gb, param);
    CHECK(grad != nullptr, "grad tensor is null for %s", param->name);
    if (!grad) return;
    ggml_set_output(grad);

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::vector<ggml_backend_t> bks = { be };
    if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), 4096, false, true);
    bool ok = ggml_backend_sched_alloc_graph(sched, gb);
    CHECK(ok, "sched_alloc_graph failed");
    if (ok) {
        ggml_graph_reset(gb);
        for (const auto & kv : inputs) {
            ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size() * sizeof(float));
        }
        float one = 1.0f;
        ggml_tensor * lg = ggml_graph_get_grad(gb, loss);
        if (lg) ggml_backend_tensor_set(lg, &one, 0, sizeof(float));
        ggml_status st = ggml_backend_sched_graph_compute(sched, gb);
        CHECK(st == GGML_STATUS_SUCCESS, "graph_compute failed");
        ggml_backend_tensor_get(loss, &loss_val, 0, sizeof(float));
        grad_out.resize((size_t) ggml_nelements(param));
        ggml_backend_tensor_get(grad, grad_out.data(), 0, grad_out.size() * sizeof(float));
    }
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
}

// =================================================================================================
// [1] GSQ Logistic Noise + QuEST Trust-Region STE (CPU & GPU)
// =================================================================================================
static void test_gsq_quest_ste(ggml_backend_t be, const char * bname) {
    printf("[1] GSQ logistic noise + QuEST Trust-Region STE (%s)\n", bname);
    const int N = 64;
    std::vector<float> x_vals(N);
    for (int i = 0; i < N; ++i) {
        if (i < 8) x_vals[i] = 10.0f;          // huge positive outlier (well outside trust radius!)
        else if (i < 16) x_vals[i] = -10.0f;   // huge negative outlier
        else x_vals[i] = ((i % 2) ? 0.05f : -0.05f); // near zero (sensitive to GSQ noise & inside trust radius!)
    }

    // 1a. Forward with noise_scale > 0 flips some near-zero signs and differs across seeds
    auto eval_sign = [&](float noise_scale, uint32_t seed) {
        ggml_context * ctx = ggml_init({ 1024 * ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false) + 4096, nullptr, true });
        ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N); ggml_set_input(x);
        ggml_tensor * y = ggml_sign_ste_ex(ctx, x, 2.0f, noise_scale, seed, 0.0f); ggml_set_output(y);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
        ggml_build_forward_expand(gf, y);
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        std::vector<ggml_backend_t> bks = { be };
        if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);
        ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), 256, false, false);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf), "[%s] sign_ste_ex alloc", bname);
        ggml_backend_tensor_set(x, x_vals.data(), 0, N * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "[%s] sign_ste_ex compute", bname);
        std::vector<float> out(N);
        ggml_backend_tensor_get(y, out.data(), 0, N * sizeof(float));
        ggml_backend_sched_free(sched);
        ggml_backend_free(cpu);
        ggml_free(ctx);
        return out;
    };

    const auto y0 = eval_sign(0.0f, 1u);
    const auto y1 = eval_sign(0.5f, 1u);
    const auto y2 = eval_sign(0.5f, 2u);
    int flips = 0, seed_diff = 0;
    for (int i = 0; i < N; ++i) {
        CHECK(y0[i] == 1.0f || y0[i] == -1.0f, "[%s] sign_ste not +-1", bname);
        CHECK(y1[i] == 1.0f || y1[i] == -1.0f, "[%s] sign_ste_ex noisy not +-1", bname);
        if (y1[i] != y0[i]) ++flips;
        if (y1[i] != y2[i]) ++seed_diff;
    }
    CHECK(flips > 0, "[%s] GSQ logistic noise did not flip any near-zero signs", bname);
    CHECK(seed_diff > 0, "[%s] GSQ logistic noise did not vary with seed", bname);

    // 1b. Backward with QuEST trust_radius = 1.5 zeros outlier gradients while keeping interior gradients
    auto eval_grad = [&](float trust_radius) {
        ggml_context * ctx = ggml_init({ 4096 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(2048, true) + 4096, nullptr, true });
        ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N); ggml_set_name(x, "x");
        ggml_tensor * y = ggml_sign_ste_ex(ctx, x, 0.25f, 0.0f, 0u, trust_radius);
        ggml_tensor * loss = ggml_sum(ctx, y);
        float lv = 0.0f; std::vector<float> gx;
        run_fwd_bwd(be, ctx, x, loss, { { x, x_vals } }, lv, gx);
        ggml_free(ctx);
        return gx;
    };
    const auto g_raw   = eval_grad(0.0f);
    const auto g_quest = eval_grad(1.5f);
    double outlier_raw = 0.0, outlier_quest = 0.0, inner_quest = 0.0;
    for (int i = 0; i < 16; ++i) {
        outlier_raw   = std::max(outlier_raw,   (double) std::fabs(g_raw[i]));
        outlier_quest = std::max(outlier_quest, (double) std::fabs(g_quest[i]));
    }
    for (int i = 16; i < N; ++i) inner_quest += std::fabs(g_quest[i]);
    inner_quest /= (N - 16);
    CHECK(outlier_raw > 1e-4, "[%s] expected non-zero unmasked outlier grad (got %.3g)", bname, outlier_raw);
    CHECK(outlier_quest < 1e-7, "[%s] QuEST trust-region failed to zero outlier grad (got %.3g)", bname, outlier_quest);
    CHECK(inner_quest > 0.1, "[%s] QuEST trust-region zeroed interior grads (mean %.3g)", bname, inner_quest);
    printf("  [%s] flips=%d seed_diff=%d outlier_grad: raw=%.4g -> quest=%.4g, inner=%.4g OK\n",
           bname, flips, seed_diff, outlier_raw, outlier_quest, inner_quest);
}

// =================================================================================================
// [2] Native C++ FWHT + SpinQuant/QuaRot RMSNorm Offline Folding
// =================================================================================================
static void test_fwht_rmsnorm_folding() {
    printf("[2] Native C++ FWHT + SpinQuant/QuaRot RMSNorm offline folding\n");
    const int64_t D = 64, B = 8, D_in = 32, D_out = 48;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 2a. FWHT exact involution & norm preservation
    std::vector<float> x((size_t) (B * D));
    for (float & v : x) v = nd(rng);
    std::vector<float> y = x;
    const auto signs = llama_rademacher_signs(D, 12345ULL);
    llama_hadamard_apply_rows(y.data(), B, D, 64, signs.data(), false);
    double n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < x.size(); ++i) { n0 += x[i] * x[i]; n1 += y[i] * y[i]; }
    CHECK(std::fabs(n0 - n1) / n0 < 1e-5, "FWHT norm not preserved: %.6g vs %.6g", n0, n1);
    llama_hadamard_apply_rows(y.data(), B, D, 64, signs.data(), true);
    double inv_err = 0.0;
    for (size_t i = 0; i < x.size(); ++i) inv_err = std::max(inv_err, (double) std::fabs(x[i] - y[i]));
    CHECK(inv_err < 1e-5, "FWHT inverse error %.3g", inv_err);

    // 2b. Offline RMSNorm + Linear pair folding equivalence:
    //     y = W_next * (gamma .* RMSNorm(W_prev * h))
    std::vector<float> W_prev((size_t) (D * D_in)), W_next((size_t) (D_out * D)), gamma((size_t) D), h((size_t) (B * D_in));
    for (float & v : W_prev) v = 0.2f * nd(rng);
    for (float & v : W_next) v = 0.2f * nd(rng);
    for (float & v : gamma)  v = 1.0f + 0.3f * nd(rng);
    for (float & v : h)      v = nd(rng);
    // Inject an outlier channel in W_prev row 3 (magnitude 25x)
    for (int64_t c = 0; c < D_in; ++c) W_prev[3 * D_in + c] *= 25.0f;

    auto run_pair = [&](const std::vector<float> & Wp, const std::vector<float> & gam, const std::vector<float> & Wn) {
        std::vector<float> out((size_t) (B * D_out), 0.0f);
        for (int64_t b = 0; b < B; ++b) {
            std::vector<float> mid((size_t) D, 0.0f);
            double sq = 0.0;
            for (int64_t d = 0; d < D; ++d) {
                double s = 0.0;
                for (int64_t c = 0; c < D_in; ++c) s += (double) Wp[(size_t) (d * D_in + c)] * (double) h[(size_t) (b * D_in + c)];
                mid[(size_t) d] = (float) s;
                sq += s * s;
            }
            const float inv_rms = 1.0f / std::sqrt((float) (sq / (double) D) + 1e-6f);
            for (int64_t d = 0; d < D; ++d) mid[(size_t) d] = mid[(size_t) d] * inv_rms * gam[(size_t) d];
            for (int64_t o = 0; o < D_out; ++o) {
                double s = 0.0;
                for (int64_t d = 0; d < D; ++d) s += (double) Wn[(size_t) (o * D + d)] * (double) mid[(size_t) d];
                out[(size_t) (b * D_out + o)] = (float) s;
            }
        }
        return out;
    };

    const auto ref = run_pair(W_prev, gamma, W_next);
    double max_before = 0.0;
    for (float v : W_prev) max_before = std::max(max_before, (double) std::fabs(v));

    llama_fold_hadamard_rmsnorm_pair(W_next.data(), D_out, D, gamma.data(), W_prev.data(), D_in, 64, signs.data());
    const auto folded = run_pair(W_prev, gamma, W_next);

    double max_diff = 0.0, max_after = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) max_diff = std::max(max_diff, (double) std::fabs(ref[i] - folded[i]));
    for (float v : W_prev) max_after = std::max(max_after, (double) std::fabs(v));
    CHECK(max_diff < 1e-4, "SpinQuant RMSNorm+FWHT folding mismatch %.3g", max_diff);
    CHECK(max_after < 0.4 * max_before, "FWHT failed to suppress outlier peak: %.3g -> %.3g", max_before, max_after);
    printf("  FWHT inv_err=%.2g fold_err=%.2g outlier_peak: %.2f -> %.2f OK\n", inv_err, max_diff, max_before, max_after);
}

// =================================================================================================
// [3] Native C++ RCO Allocator, Item 7 Per-Expert Frequency-Weighted RCO, & GSQ Scalar Quantizer
// =================================================================================================
static void test_rco_and_gsq_scalar() {
    printf("[3] Native C++ RCO exact-budget, Item 7 per-expert RCO, & GSQ scalar quantizer\n");
    // 3a. Layer BPW schedule + JSON round-trip
    const std::vector<double> sens = { 10.0, 2.0, 1.0, 8.0 };
    const std::vector<double> params = { 1e6, 2e6, 2e6, 1e6 };
    const double target = 1.0;
    const auto bpw = llama_rco_solve_bpw_schedule(sens, params, target, 0.5, 2.0);
    double wsum = 0.0, psum = 0.0;
    for (size_t i = 0; i < sens.size(); ++i) { wsum += params[i] * bpw[i]; psum += params[i]; }
    const double avg = wsum / psum;
    CHECK(std::fabs(avg - target) < 1e-6, "RCO layer BPW budget mismatch: %.8f vs %.8f", avg, target);
    CHECK(bpw[0] > bpw[2] + 0.15, "RCO layer 0 (sens=10) should get higher BPW than layer 2 (sens=1): %.3f vs %.3f", bpw[0], bpw[2]);
    const std::string jpath = "/tmp/test_lbqat_rco_bpw.json";
    llama_rco_write_bpw_json(jpath, bpw, target);
    const auto bpw_rt = llama_rco_read_bpw_json(jpath);
    CHECK(bpw_rt.size() == bpw.size(), "JSON round-trip size mismatch");
    for (size_t i = 0; i < bpw.size(); ++i) CHECK(std::fabs(bpw_rt[i] - bpw[i]) < 1e-5, "JSON round-trip val mismatch");

    // 3b. Expert pruning mask
    const auto masks = llama_rco_solve_expert_mask({ { 0.1, 5.0, 0.2, 8.0, 0.3, 4.0 } }, 3);
    int kept = 0;
    for (int m : masks[0]) kept += m;
    CHECK(kept == 3 && masks[0][1] == 1 && masks[0][3] == 1 && masks[0][5] == 1, "RCO expert mask kept wrong experts");

    // 3c. Item 7: Frequency-weighted per-expert RCO (both per-layer and global)
    const std::vector<std::vector<double>> e_sens  = { { 1.0, 1.0, 1.0, 1.0 }, { 1.0, 1.0, 1.0, 1.0 } };
    const std::vector<std::vector<double>> e_freqs = { { 0.70, 0.20, 0.08, 0.02 }, { 0.05, 0.05, 0.45, 0.45 } };
    const std::vector<std::vector<double>> e_pars  = { { 1.0, 1.0, 1.0, 1.0 }, { 1.0, 1.0, 1.0, 1.0 } };
    const auto per_l = llama_rco_solve_per_expert_bpw(e_sens, e_freqs, e_pars, 1.0, 0.3, 2.0, 1.0, true);
    for (size_t l = 0; l < 2; ++l) {
        const double l_avg = std::accumulate(per_l[l].begin(), per_l[l].end(), 0.0) / 4.0;
        CHECK(std::fabs(l_avg - 1.0) < 1e-6, "Item 7 per-layer budget mismatch at layer %zu: %.8f", l, l_avg);
    }
    CHECK(per_l[0][0] > per_l[0][3] + 0.3, "Hot expert (freq 0.70) must get higher BPW than cold expert (0.02): %.3f vs %.3f", per_l[0][0], per_l[0][3]);
    CHECK(per_l[1][2] > per_l[1][0] + 0.2, "Layer 1 hot expert must get higher BPW than cold expert");

    const auto glob = llama_rco_solve_per_expert_bpw(e_sens, e_freqs, e_pars, 1.0, 0.3, 2.0, 1.0, false);
    double g_sum = 0.0;
    for (const auto & row : glob) for (double v : row) g_sum += v;
    CHECK(std::fabs(g_sum / 8.0 - 1.0) < 1e-6, "Item 7 global budget mismatch: %.8f", g_sum / 8.0);

    // 3d. GSQ 2-bit scalar group quantizer beats naive absmax RTN
    const int64_t R = 16, C = 32;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> W((size_t) (R * C));
    for (float & v : W) v = nd(rng);
    // Inject a single heavy outlier per row so naive absmax RTN wastes dynamic range while GSQ optimizes both codes & scales
    for (int64_t r = 0; r < R; ++r) W[(size_t) (r * C)] = 6.0f;

    // Naive 2-bit absmax RTN baseline
    double rtn_err = 0.0;
    const float grid4[4] = { -1.0f, -1.0f / 3.0f, 1.0f / 3.0f, 1.0f };
    for (int64_t r = 0; r < R; ++r) {
        float am = 0.0f;
        for (int64_t c = 0; c < C; ++c) am = std::max(am, std::fabs(W[(size_t) (r * C + c)]));
        for (int64_t c = 0; c < C; ++c) {
            float best = 1e30f;
            for (int k = 0; k < 4; ++k) best = std::min(best, std::fabs(W[(size_t) (r * C + c)] - am * grid4[k]));
            rtn_err += best * best;
        }
    }
    rtn_err /= (double) (R * C);
    const auto gsq = llama_gsq_scalar_quantize(W.data(), R, C, /*bits=*/2, /*group_size=*/32, /*steps=*/150, /*lr=*/0.15f);
    CHECK(gsq.mse < rtn_err, "GSQ 2-bit MSE (%.4g) did not beat naive RTN (%.4g)", gsq.mse, rtn_err);
    printf("  RCO avg=%.6f hot=%.3f cold=%.3f | GSQ 2-bit MSE %.4g < RTN %.4g OK\n", avg, per_l[0][0], per_l[0][3], gsq.mse, rtn_err);
}

// =================================================================================================
// [4] Native C++ Activation-Aware / Whitened Dual-SVID Init (ASVD Diag + SVD-LLM Cholesky)
// =================================================================================================
static void test_whitened_dual_svid() {
    printf("[4] Native C++ Activation-Aware / Whitened Dual-SVID Init\n");
    const int64_t d_out = 48, d_in = 48, r = 8, N_tok = 256;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> W((size_t) (d_out * d_in));
    for (float & v : W) v = 0.25f * nd(rng);
    // Input activations X [d_in, N_tok] with strong channel outliers + correlated subspace!
    std::vector<float> X((size_t) (d_in * N_tok));
    for (int64_t t = 0; t < N_tok; ++t) {
        const float z0 = nd(rng), z1 = nd(rng);
        for (int64_t j = 0; j < d_in; ++j) {
            float v = 0.2f * nd(rng);
            if (j < 4) v += 12.0f * nd(rng);            // heavy diagonal outlier channels (ASVD target)
            if (j >= 4 && j < 12) v += 5.0f * z0 + 3.0f * z1; // correlated channels (Cholesky target)
            X[(size_t) (j * N_tok + t)] = v;
        }
    }

    std::vector<double> diag_rms((size_t) d_in, 0.0), cov_H((size_t) (d_in * d_in), 0.0);
    for (int64_t j = 0; j < d_in; ++j) {
        for (int64_t t = 0; t < N_tok; ++t) {
            const double xjt = X[(size_t) (j * N_tok + t)];
            diag_rms[(size_t) j] += xjt * xjt;
        }
        diag_rms[(size_t) j] = std::sqrt(diag_rms[(size_t) j] / (double) N_tok);
        for (int64_t k = j; k < d_in; ++k) {
            double s = 0.0;
            for (int64_t t = 0; t < N_tok; ++t) s += (double) X[(size_t) (j * N_tok + t)] * (double) X[(size_t) (k * N_tok + t)];
            cov_H[(size_t) (j * d_in + k)] = cov_H[(size_t) (k * d_in + j)] = s / (double) N_tok;
        }
    }

    auto out_rel_err = [&](const std::vector<llama_lb_path_host> & paths) {
        std::vector<float> W_hat((size_t) (d_out * d_in), 0.0f);
        for (const auto & p : paths) {
            const auto wp = p.reconstruct();
            for (size_t i = 0; i < W_hat.size(); ++i) W_hat[i] += wp[i];
        }
        double err2 = 0.0, ref2 = 0.0;
        for (int64_t i = 0; i < d_out; ++i) {
            for (int64_t t = 0; t < N_tok; ++t) {
                double y_ref = 0.0, y_hat = 0.0;
                for (int64_t j = 0; j < d_in; ++j) {
                    const double xjt = X[(size_t) (j * N_tok + t)];
                    y_ref += (double) W[(size_t) (i * d_in + j)] * xjt;
                    y_hat += (double) W_hat[(size_t) (i * d_in + j)] * xjt;
                }
                err2 += (y_ref - y_hat) * (y_ref - y_hat);
                ref2 += y_ref * y_ref;
            }
        }
        return std::sqrt(err2 / std::max(ref2, 1e-24));
    };

    const auto p_none = llama_whitened_dual_svid(W.data(), d_out, d_in, r, true, LB_WHITEN_NONE,     nullptr,   nullptr, 0.5, 0);
    const auto p_diag = llama_whitened_dual_svid(W.data(), d_out, d_in, r, true, LB_WHITEN_DIAG,     &diag_rms, nullptr, 0.5, 2);
    const auto p_chol = llama_whitened_dual_svid(W.data(), d_out, d_in, r, true, LB_WHITEN_CHOLESKY, &diag_rms, &cov_H,  0.5, 3);
    const double e_none = out_rel_err(p_none);
    const double e_diag = out_rel_err(p_diag);
    const double e_chol = out_rel_err(p_chol);
    CHECK(e_diag < e_none * 0.85, "ASVD diag Dual-SVID (%.4f) did not substantially beat unweighted (%.4f)", e_diag, e_none);
    CHECK(e_chol < e_none * 0.80, "Cholesky Dual-SVID (%.4f) did not substantially beat unweighted (%.4f)", e_chol, e_none);
    printf("  Output rel-err: unweighted=%.4f  ASVD-diag=%.4f  SVD-LLM-Cholesky=%.4f OK\n", e_none, e_diag, e_chol);
}

// =================================================================================================
// [5] All 5 Divergences + Chunked LM Head Parity + MoE Router KL Loss (CPU & GPU)
// =================================================================================================
static void test_divergences_chunked_and_router(ggml_backend_t be, const char * bname) {
    printf("[5] 5 Divergences + Chunked LM Head Parity + MoE Router KL (%s)\n", bname);
    const int64_t V = 64, H = 32, T = 16;
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> sh((size_t) (H * T)), th((size_t) (H * T)), hw((size_t) (H * V));
    for (float & v : sh) v = nd(rng);
    for (float & v : th) v = nd(rng);
    for (float & v : hw) v = nd(rng);

    const llama_lb_loss_type lts[] = { LB_LOSS_KL, LB_LOSS_RKL, LB_LOSS_JSD, LB_LOSS_SKEW_FKL, LB_LOSS_SKEW_RKL };
    for (llama_lb_loss_type lt : lts) {
        // 5a. Zero at match (s == t)
        {
            ggml_context * ctx = ggml_init({ 4096 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(2048, true) + 4096, nullptr, true });
            ggml_tensor * ts = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, T); ggml_set_name(ts, "s");
            ggml_tensor * tt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, T); ggml_set_name(tt, "t"); ggml_set_input(tt);
            ggml_tensor * d  = llama_lb_divergence(ctx, ts, tt, lt, 0.5f, 0.1f);
            std::vector<float> lg((size_t) (V * T));
            for (float & v : lg) v = nd(rng);
            float lv = 0.0f; std::vector<float> g;
            run_fwd_bwd(be, ctx, ts, d, { { ts, lg }, { tt, lg } }, lv, g);
            CHECK(std::fabs(lv) < 1e-4f, "[%s] %s not zero at match: %.4g", bname, llama_lb_loss_name(lt), lv);
            ggml_free(ctx);
        }
        // 5b. Full vs chunked (chunk_size = 4) parity in BOTH loss and hidden-state gradient!
        auto run_head = [&](int chunk_size, float & loss_v, std::vector<float> & grad_sh) {
            ggml_context * ctx = ggml_init({ 8192 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(4096, true) + 4096, nullptr, true });
            ggml_tensor * s_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T); ggml_set_name(s_h, "s_h");
            ggml_tensor * t_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T); ggml_set_name(t_h, "t_h"); ggml_set_input(t_h);
            ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, V); ggml_set_name(w, "head");  ggml_set_input(w);
            ggml_tensor * loss = nullptr;
            if (chunk_size > 0) {
                loss = llama_lb_distill_loss_chunked(ctx, s_h, t_h, w, { s_h }, { t_h }, 0.0f, chunk_size, lt, 0.5f, 0.1f);
            } else {
                ggml_tensor * sl = ggml_mul_mat(ctx, w, s_h); ggml_mul_mat_set_prec(sl, GGML_PREC_F32);
                ggml_tensor * tl = ggml_mul_mat(ctx, w, t_h); ggml_mul_mat_set_prec(tl, GGML_PREC_F32);
                loss = llama_lb_distill_loss_ex(ctx, sl, { s_h }, tl, { t_h }, 0.0f, lt, 0.5f, 0.1f);
            }
            run_fwd_bwd(be, ctx, s_h, loss, { { s_h, sh }, { t_h, th }, { w, hw } }, loss_v, grad_sh);
            ggml_free(ctx);
        };
        float l_full = 0.0f, l_chunk = 0.0f;
        std::vector<float> g_full, g_chunk;
        run_head(0, l_full, g_full);
        run_head(4, l_chunk, g_chunk);
        CHECK(l_full > 1e-3f && std::isfinite(l_full), "[%s] %s loss not positive/finite: %.4g", bname, llama_lb_loss_name(lt), l_full);
        CHECK(std::fabs(l_full - l_chunk) < 1e-4f, "[%s] %s chunked loss mismatch: %.6g vs %.6g", bname, llama_lb_loss_name(lt), l_full, l_chunk);
        double gdiff = 0.0, gnorm = 0.0;
        for (size_t i = 0; i < g_full.size(); ++i) {
            CHECK(std::isfinite(g_chunk[i]), "[%s] %s non-finite grad", bname, llama_lb_loss_name(lt));
            gdiff = std::max(gdiff, (double) std::fabs(g_full[i] - g_chunk[i]));
            gnorm += (double) g_full[i] * g_full[i];
        }
        CHECK(gnorm > 1e-6, "[%s] %s zero gradient", bname, llama_lb_loss_name(lt));
        CHECK(gdiff < 1e-4, "[%s] %s chunked grad mismatch: max diff %.3g", bname, llama_lb_loss_name(lt), gdiff);
    }

    // 5c. MoE Router-Logit Preservation Loss (2 MoE layers, 8 experts, 16 tokens)
    {
        const int64_t E = 8;
        ggml_context * ctx = ggml_init({ 4096 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(2048, true) + 4096, nullptr, true });
        ggml_tensor * sr0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T); ggml_set_name(sr0, "sr0");
        ggml_tensor * tr0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T); ggml_set_name(tr0, "tr0"); ggml_set_input(tr0);
        ggml_tensor * rloss = llama_lb_router_kl_loss(ctx, { sr0 }, { tr0 }, 2.0f);
        std::vector<float> sv((size_t) (E * T)), tv((size_t) (E * T));
        for (float & v : sv) v = nd(rng);
        for (float & v : tv) v = nd(rng);
        float lv = 0.0f; std::vector<float> g;
        run_fwd_bwd(be, ctx, sr0, rloss, { { sr0, sv }, { tr0, tv } }, lv, g);
        double gn = 0.0; for (float v : g) gn += (double) v * v;
        CHECK(lv > 1e-4f && std::isfinite(lv) && gn > 1e-6, "[%s] router KL loss/grad invalid: loss=%.4g gnorm=%.4g", bname, lv, gn);
        ggml_free(ctx);
    }
    printf("  [%s] all 5 divergences, chunked LM head parity, & router KL OK\n", bname);
}

// =================================================================================================
// [6] Full Native C++ End-to-End Pipeline (Whitened Init + RCO -> Train -> Export -> Eval)
// =================================================================================================
static std::string write_tiny_dense(const char * path, uint32_t seed) {
    const int N_EMBD = 32, N_HEAD = 4, N_HEAD_KV = 2, HEAD_DIM = 16, N_FF = 48, N_LAYER = 2, N_VOCAB = 40;
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "qwen3");
    gguf_set_val_u32(g, "qwen3.block_count", N_LAYER);
    gguf_set_val_u32(g, "qwen3.context_length", 128);
    gguf_set_val_u32(g, "qwen3.embedding_length", N_EMBD);
    gguf_set_val_u32(g, "qwen3.feed_forward_length", N_FF);
    gguf_set_val_u32(g, "qwen3.attention.head_count", N_HEAD);
    gguf_set_val_u32(g, "qwen3.attention.head_count_kv", N_HEAD_KV);
    gguf_set_val_u32(g, "qwen3.attention.key_length", HEAD_DIM);
    gguf_set_val_u32(g, "qwen3.attention.value_length", HEAD_DIM);
    gguf_set_val_f32(g, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(g, "qwen3.rope.freq_base", 10000.0f);
    gguf_set_val_u32(g, "qwen3.vocab_size", N_VOCAB);
    gguf_set_val_str(g, "tokenizer.ggml.model", "none");
    ggml_context * ctx = ggml_init({ 16u * 1024 * 1024, nullptr, false });
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    lbq_hparams hp; hp.n_embd = N_EMBD; hp.n_head = N_HEAD; hp.n_head_kv = N_HEAD_KV; hp.head_dim = HEAD_DIM; hp.n_ff = N_FF;
    auto add = [&](const std::string & name, int64_t n0, int64_t n1, bool is_norm) {
        ggml_tensor * t = n1 > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        float * d = (float *) t->data;
        const float sc = is_norm ? 0.0f : (name == "token_embd.weight" ? 0.5f : 1.0f / std::sqrt((float) n0));
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = is_norm ? 1.0f + 0.1f * nd(rng) : sc * nd(rng);
        gguf_add_tensor(g, t);
    };
    add("token_embd.weight", N_EMBD, N_VOCAB, false);
    add("output_norm.weight", N_EMBD, 0, true);
    for (int il = 0; il < N_LAYER; ++il) {
        add(lbq_tn(il, "attn_norm"), N_EMBD, 0, true);
        add(lbq_tn(il, "attn_q_norm"), HEAD_DIM, 0, true);
        add(lbq_tn(il, "attn_k_norm"), HEAD_DIM, 0, true);
        add(lbq_tn(il, "ffn_norm"), N_EMBD, 0, true);
        for (int k = 0; k < LBQ_N_LIN; ++k) add(lbq_tn(il, lbq_lin_names[k]), hp.d_in(k), hp.d_out(k), false);
    }
    CHECK(gguf_write_to_file(g, path, false), "failed to write tiny dense gguf");
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

static void test_end_to_end_pipeline(ggml_backend_t be, const char * bname) {
    printf("[6] Full native C++ end-to-end pipeline (%s)\n", bname);
    const std::string dense_path   = std::string("/tmp/test_lbqat_adv_dense_") + bname + ".gguf";
    const std::string latents_path = std::string("/tmp/test_lbqat_adv_lat_") + bname + ".gguf";
    const std::string export_path  = std::string("/tmp/test_lbqat_adv_exp_") + bname + ".gguf";
    write_tiny_dense(dense_path.c_str(), 101u);

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::vector<ggml_backend_t> bks = { be };
    if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);

    auto mf = lbq_load_model(dense_path, be);
    lbq_dense dense = lbq_bind_dense(mf->g, mf->ctx);

    const int SEQ = 16;
    std::vector<int32_t> ids(SEQ * 8);
    std::mt19937 rng(2025);
    for (int32_t & tok : ids) tok = (int32_t) (rng() % (uint32_t) dense.hp.n_vocab);

    // 6a. Native C++ Cholesky-whitened Dual-SVID init with RCO per-layer BPW schedule!
    lbq_init_opts io;
    io.bpw = 1.5;
    io.residual = true;
    io.whiten = LB_WHITEN_CHOLESKY;
    io.refine_hg = 2;
    io.calib_seqs = 4;
    io.seq = SEQ;
    io.layer_bpw = llama_rco_solve_bpw_schedule({ 4.0, 1.0 }, { 1.0, 1.0 }, 1.5, 1.0, 2.0);
    io.quiet = true;
    lbq_init_latents_gguf(dense, io, ids, latents_path, bks, /*softmax_attn=*/true, /*kv_f16=*/false);

    // 6b. Load student and train with ALL advanced C++ features combined:
    //     Cautious Lion4bit + GSQ annealing + GSQ logistic noise + QuEST trust_radius + JSD + chunked LM head + offloaded checkpoints!
    auto st = lbq_load_student(latents_path, dense.hp, be);
    lbq_cfg cfg;
    cfg.seq = SEQ; cfg.accum = 2; cfg.lam = 5.0f;
    cfg.softmax_attn = true;
    cfg.grad_ckpt = true;
    cfg.loss_type = LB_LOSS_JSD;
    cfg.jsd_beta = 0.5f;
    cfg.lm_head_chunk = 8;
    cfg.trust_radius = 2.0f;

    lbq_train_opts to;
    to.optimizer = "lion4bit";
    to.q8_block = 32;
    to.cautious = true;
    to.gsq_anneal = true;
    to.gsq_k_start = 4.0f;
    to.gsq_k_end = 16.0f;
    to.gsq_noise_start = 0.05f;
    to.gsq_noise_cutoff = 0.7f;
    to.trust_radius = 2.0f;
    to.offload_activations = true;
    to.steps = 12;
    to.lr = 1e-3f;
    to.matrix_lr = 1e-3f;
    to.warmup = 0.1f;
    to.seed = 42;
    to.quiet = true;

    const auto rows = lbq_train(dense, dense, *st, cfg, to, ids, ids, be, 2);
    CHECK(rows.size() == 12, "[%s] expected 12 rows, got %zu", bname, rows.size());
    CHECK(std::isfinite(rows.front().loss) && std::isfinite(rows.back().loss), "[%s] non-finite loss", bname);
    CHECK(rows.back().loss < rows.front().loss, "[%s] end-to-end loss did not fall: %.4g -> %.4g", bname, rows.front().loss, rows.back().loss);

    // 6c. Export LittleBit GGUF & evaluate student perplexity
    lbq_export(dense_path, *st, dense.hp, export_path);
    const double ppl = lbq_eval_ppl(dense, st.get(), cfg, ids, 2, bks);
    CHECK(std::isfinite(ppl) && ppl > 1.0, "[%s] invalid student ppl %.4g", bname, ppl);
    printf("  [%s] E2E (Cholesky+RCO -> Cautious Lion4bit+GSQ+QuEST+JSD+Chunk8+Offload): loss %.4g -> %.4g, ppl %.3f OK\n",
           bname, rows.front().loss, rows.back().loss, ppl);
    ggml_backend_free(cpu);
}

// =================================================================================================
// [7] Phase 4 Native C++ lbqat: Top-K Tail KL (cache-teacher + zero-teacher train + finite-diff grad),
//     BF16+SR latents with F32 scales + checkpoint/resume, official vs paper loss normalization,
//     and Tier 2A --scales-only (packed 1-bit I8 signs + ggml_littlebit_unpack + export parity).
// =================================================================================================
static void test_phase4_native_lbqat(ggml_backend_t be, const char * bname) {
    printf("[7] Phase 4 native lbqat: Top-K cache, BF16+SR latents, loss-norm, & Tier 2A scales-only (%s)\n", bname);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::vector<ggml_backend_t> bks = { be };
    if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);

    // 7a. Top-K tail-preserving KL forward/backward exactness on backend `be`
    {
        const int64_t V = 20, T = 6, K = 5;
        std::mt19937 rng(707);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> s_lg((size_t) (V * T)), t_lg((size_t) (V * T));
        for (float & v : s_lg) v = nd(rng);
        for (float & v : t_lg) v = nd(rng);

        // Compute exact teacher top-K (both K=5 partial and K=V full)
        auto build_topk = [&](int64_t kk, std::vector<int32_t> & idx, std::vector<float> & lpt) {
            idx.resize((size_t) (kk * T));
            lpt.resize((size_t) (kk * T));
            std::vector<int32_t> ord((size_t) V);
            for (int64_t t = 0; t < T; ++t) {
                const float * z = t_lg.data() + (size_t) (t * V);
                float mx = -INFINITY; for (int64_t j = 0; j < V; ++j) mx = std::max(mx, z[j]);
                double se = 0.0; for (int64_t j = 0; j < V; ++j) se += std::exp((double) z[j] - (double) mx);
                const double lse = (double) mx + std::log(se);
                std::iota(ord.begin(), ord.end(), 0);
                std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(), [&](int32_t a, int32_t b) { return z[a] > z[b]; });
                for (int64_t k = 0; k < kk; ++k) {
                    idx[(size_t) (t * kk + k)] = ord[(size_t) k];
                    lpt[(size_t) (t * kk + k)] = (float) ((double) z[ord[(size_t) k]] - lse);
                }
            }
        };

        // 7a-i. K == V matches full-vocab KL, and exact match gives loss == 0
        std::vector<int32_t> idx_full, idx_k;
        std::vector<float> lpt_full, lpt_k;
        build_topk(V, idx_full, lpt_full);
        build_topk(K, idx_k, lpt_k);

        auto eval_topk = [&](const std::vector<float> & sl, int64_t kk, const std::vector<int32_t> & idx, const std::vector<float> & lpt,
                             float & loss_out, std::vector<float> & grad_out) {
            ggml_context * ctx = ggml_init({ 4096 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(2048, true) + 4096, nullptr, true });
            ggml_tensor * ps = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, T);
            ggml_tensor * pi = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kk, T); ggml_set_input(pi);
            ggml_tensor * pl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kk, T); ggml_set_input(pl);
            ggml_tensor * lo = ggml_topk_tail_kl(ctx, ps, pi, pl);
            ggml_set_param(ps); ggml_set_loss(lo); ggml_set_output(lo);
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, true);
            ggml_build_forward_expand(gf, lo);
            ggml_cgraph * gb = ggml_graph_dup(ctx, gf, false);
            ggml_build_backward_expand(ctx, gb, nullptr, GGML_TYPE_F32, nullptr);
            ggml_tensor * gr = ggml_graph_get_grad(gb, ps);
            ggml_set_output(gr);
            ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), 4096, false, true);
            CHECK(ggml_backend_sched_alloc_graph(sched, gb), "[%s] topk alloc", bname);
            ggml_graph_reset(gb);
            ggml_backend_tensor_set(ps, sl.data(), 0, sl.size() * sizeof(float));
            ggml_backend_tensor_set(pi, idx.data(), 0, idx.size() * sizeof(int32_t));
            ggml_backend_tensor_set(pl, lpt.data(), 0, lpt.size() * sizeof(float));
            float one = 1.0f; ggml_backend_tensor_set(ggml_graph_get_grad(gb, lo), &one, 0, sizeof(float));
            CHECK(ggml_backend_sched_graph_compute(sched, gb) == GGML_STATUS_SUCCESS, "[%s] topk compute", bname);
            ggml_backend_tensor_get(lo, &loss_out, 0, sizeof(float));
            grad_out.resize(sl.size());
            ggml_backend_tensor_get(gr, grad_out.data(), 0, grad_out.size() * sizeof(float));
            ggml_backend_sched_free(sched);
            ggml_free(ctx);
        };

        float l_zero = 99.0f, l_full = 0.0f, l_k = 0.0f, l_ref_kl = 0.0f;
        std::vector<float> g_zero, g_full, g_k, g_ref_kl;
        eval_topk(t_lg, K, idx_k, lpt_k, l_zero, g_zero);
        CHECK(std::fabs(l_zero) < 1e-5f, "[%s] topk_tail_kl exact match must be 0, got %.3g", bname, l_zero);

        eval_topk(s_lg, V, idx_full, lpt_full, l_full, g_full);
        {
            ggml_context * ctx = ggml_init({ 4096 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(2048, true) + 4096, nullptr, true });
            ggml_tensor * ps = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, T);
            ggml_tensor * pt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, T); ggml_set_input(pt);
            ggml_tensor * lo = llama_lb_divergence(ctx, ps, pt, LB_LOSS_KL);
            run_fwd_bwd(be, ctx, ps, lo, { { ps, s_lg }, { pt, t_lg } }, l_ref_kl, g_ref_kl);
            ggml_free(ctx);
        }
        CHECK(std::fabs(l_full - l_ref_kl) < 1e-4f, "[%s] K==V topk_tail_kl (%.5f) != full KL (%.5f)", bname, l_full, l_ref_kl);

        // 7a-ii. Finite-difference gradient check for K=5 (exercises BOTH top-K and tail gradient branches!)
        eval_topk(s_lg, K, idx_k, lpt_k, l_k, g_k);
        CHECK(l_k > 0.0f && std::isfinite(l_k), "[%s] K=5 topk_tail_kl invalid %.4g", bname, l_k);
        const float eps = 1e-3f;
        double max_fd_err = 0.0;
        for (int probe : { 0, 3, 7, 15, 21, 59, 119 }) {
            std::vector<float> sp = s_lg, sm = s_lg, dummy_g;
            sp[(size_t) probe] += eps; sm[(size_t) probe] -= eps;
            float lp = 0.0f, lm = 0.0f;
            eval_topk(sp, K, idx_k, lpt_k, lp, dummy_g);
            eval_topk(sm, K, idx_k, lpt_k, lm, dummy_g);
            const double fd = ((double) lp - (double) lm) / (2.0 * eps);
            max_fd_err = std::max(max_fd_err, std::fabs(fd - (double) g_k[(size_t) probe]));
        }
        CHECK(max_fd_err < 2e-3, "[%s] K=5 topk_tail_kl_back finite-diff mismatch %.3g", bname, max_fd_err);
        printf("  [%s] topk_tail_kl: match=%.2g K==V_err=%.2g fd_grad_err=%.2g OK\n",
               bname, std::fabs(l_zero), std::fabs(l_full - l_ref_kl), max_fd_err);
    }

    // 7b. End-to-end model tests: cache-teacher -> offline Top-K train, BF16+SR latents + resume, official vs paper norm, & Tier 2A scales-only
    const std::string dense_path = std::string("/tmp/lbqat_p4_dense_") + bname + ".gguf";
    const std::string lat_path   = std::string("/tmp/lbqat_p4_lat_")   + bname + ".gguf";
    const std::string cache_path = std::string("/tmp/lbqat_p4_topk_")  + bname + ".bin";
    const std::string ckpt_dir   = std::string("/tmp/lbqat_p4_bf16_")  + bname;
    const std::string exp_s_path = std::string("/tmp/lbqat_p4_scales_") + bname + ".gguf";
    write_tiny_dense(dense_path.c_str(), 404);
    auto mf = lbq_load_model(dense_path, be);
    lbq_dense dense = lbq_bind_dense(mf->g, mf->ctx);

    const int SEQ = 16;
    std::vector<int32_t> ids(SEQ * 8);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) ((i * 5 + 1) % 32);

    lbq_init_opts io;
    io.bpw = 1.5; io.residual = true; io.seq = SEQ; io.quiet = true;
    lbq_init_latents_gguf(dense, io, ids, lat_path, bks, true, false);

    // 7b-i. cache-teacher -> student-only training with teacher == nullptr (zero teacher VRAM) + ce_weight=0.05
    lbq_cfg cfg;
    cfg.seq = SEQ; cfg.accum = 2; cfg.lam = 5.0f; cfg.softmax_attn = true;
    lbq_cache_teacher(dense, cfg, ids, /*topk=*/8, /*max_seqs=*/0, cache_path, bks, /*quiet=*/true);

    {
        auto st_tk = lbq_load_student(lat_path, dense.hp, be);
        lbq_train_opts to;
        to.optimizer = "adamw"; to.steps = 10; to.lr = 2e-3f; to.matrix_lr = 2e-3f;
        to.topk_cache = cache_path; to.ce_weight = 0.05f; to.seed = 7; to.quiet = true;
        const auto rows = lbq_train(dense, /*teacher=*/nullptr, *st_tk, cfg, to, ids, ids, be, 2);
        CHECK(rows.size() == 10 && rows.back().loss < rows.front().loss,
              "[%s] offline topk-cache train did not reduce loss: %.4g -> %.4g", bname, rows.front().loss, rows.back().loss);
        printf("  [%s] cache-teacher + zero-teacher topk_tail_kl+CE: loss %.4g -> %.4g OK\n", bname, rows.front().loss, rows.back().loss);
    }

    // 7b-ii. BF16+SR latents (scales stay F32) + checkpoint/resume bit-exactness
    {
        auto st_bf = lbq_load_student(lat_path, dense.hp, be, nullptr, nullptr, GGML_TYPE_BF16, /*scales_only=*/false);
        CHECK(st_bf->latent_type == GGML_TYPE_BF16, "[%s] expected BF16 latent_type", bname);
        CHECK(st_bf->path[0][0][0].u->type == GGML_TYPE_BF16 && st_bf->path[0][0][0].h->type == GGML_TYPE_F32,
              "[%s] BF16 mode must store U/V as BF16 and scales as F32", bname);

        // Full 6-step run vs 3+3 checkpoint resume
        lbq_train_opts to;
        to.optimizer = "adamw4bit"; to.q8_block = 32; to.cautious = true;
        to.steps = 6; to.lr = 3e-3f; to.matrix_lr = 3e-3f; to.seed = 19; to.quiet = true;
        to.topk_cache = cache_path; to.ce_weight = 0.05f;
        const auto rows_full = lbq_train(dense, nullptr, *st_bf, cfg, to, ids, {}, be, 2);
        CHECK(rows_full.back().loss < rows_full.front().loss,
              "[%s] BF16+SR Cautious AdamW4bit did not reduce loss: %.4g -> %.4g", bname, rows_full.front().loss, rows_full.back().loss);

        // Stop at step 3, save checkpoint, reload BF16 checkpoint, resume to step 6 -> bit-exact match
        std::filesystem::create_directories(ckpt_dir);
        auto st_a = lbq_load_student(lat_path, dense.hp, be, nullptr, nullptr, GGML_TYPE_BF16, false);
        lbq_train_opts to1 = to; to1.stop_at = 3; to1.out_dir = ckpt_dir;
        lbq_train(dense, nullptr, *st_a, cfg, to1, ids, {}, be, 2);
        auto st_b = lbq_load_student(ckpt_dir + "/ckpt.gguf", dense.hp, be, nullptr, nullptr, GGML_TYPE_BF16, false);
        lbq_train_opts to2 = to; to2.resume = ckpt_dir + "/ckpt.gguf";
        lbq_train(dense, nullptr, *st_b, cfg, to2, ids, {}, be, 2);
        double max_bf_diff = 0.0;
        for (size_t i = 0; i < st_bf->params.size(); ++i) {
            const auto va = lbq_tensor_f32(st_bf->params[i]);
            const auto vb = lbq_tensor_f32(st_b->params[i]);
            for (size_t j = 0; j < va.size(); ++j) max_bf_diff = std::max(max_bf_diff, std::fabs((double) va[j] - (double) vb[j]));
        }
        CHECK(max_bf_diff == 0.0, "[%s] BF16+SR checkpoint/resume diverged by %.3g", bname, max_bf_diff);
        printf("  [%s] BF16+SR latents (Cautious AdamW4bit): loss %.4g -> %.4g, resume diff=%.2g OK\n",
               bname, rows_full.front().loss, rows_full.back().loss, max_bf_diff);
    }

    // 7b-iii. Official vs paper loss normalization ratio check (kl_official == SEQ * kl_paper, mse_official == n_layer * mse_paper)
    {
        auto st_p = lbq_load_student(lat_path, dense.hp, be);
        auto st_o = lbq_load_student(lat_path, dense.hp, be);
        lbq_cfg cfg_p = cfg; cfg_p.loss_norm = LB_NORM_PAPER; cfg_p.accum = 1;
        lbq_cfg cfg_o = cfg; cfg_o.loss_norm = LB_NORM_OFFICIAL; cfg_o.accum = 1;
        lbq_train_opts to; to.steps = 1; to.lr = 1e-6f; to.seed = 3; to.quiet = true;
        const auto rp = lbq_train(dense, dense, *st_p, cfg_p, to, ids, {}, be, 2);
        const auto ro = lbq_train(dense, dense, *st_o, cfg_o, to, ids, {}, be, 2);
        const double kl_ratio  = ro[0].kl  / std::max(rp[0].kl,  1e-12);
        const double mse_ratio = ro[0].mse / std::max(rp[0].mse, 1e-12);
        CHECK(std::fabs(kl_ratio  - (double) SEQ)            < 1e-2, "[%s] official/paper KL ratio %.4f != %d", bname, kl_ratio, SEQ);
        CHECK(std::fabs(mse_ratio - (double) dense.hp.n_layer) < 1e-2, "[%s] official/paper MSE ratio %.4f != %lld", bname, mse_ratio, (long long) dense.hp.n_layer);
        printf("  [%s] loss-normalization official/paper: KL=%.2fx (want %d), MSE=%.2fx (want %lld) OK\n",
               bname, kl_ratio, SEQ, mse_ratio, (long long) dense.hp.n_layer);
    }

    // 7b-iv. Tier 2A --scales-only: packed 1-bit frozen I8 signs (ggml_littlebit_unpack) + F32 scale training + export
    {
        auto st_full = lbq_load_student(lat_path, dense.hp, be);
        auto st_sc   = lbq_load_student(lat_path, dense.hp, be, nullptr, nullptr, GGML_TYPE_F32, /*scales_only=*/true);
        CHECK(st_sc->scales_only && st_sc->path[0][0][0].u->type == GGML_TYPE_I8 && st_sc->path[0][0][0].v->type == GGML_TYPE_I8,
              "[%s] scales-only must pack u/v to GGML_TYPE_I8", bname);
        CHECK(st_sc->n_params() < st_full->n_params() / 4,
              "[%s] scales-only params (%lld) should be a small fraction of full (%lld)",
              bname, (long long) st_sc->n_params(), (long long) st_full->n_params());
        // Initial eval perplexity with packed 1-bit signs must match F32 student exactly
        const double ppl_full = lbq_eval_ppl(dense, st_full.get(), cfg, ids, 2, bks);
        const double ppl_sc0  = lbq_eval_ppl(dense, st_sc.get(),   cfg, ids, 2, bks);
        CHECK(std::fabs(ppl_full - ppl_sc0) / std::max(ppl_full, 1e-6) < 1e-4,
              "[%s] scales-only initial ppl %.4f != full student %.4f", bname, ppl_sc0, ppl_full);

        // Save initial packed signs to verify they stay bit-identical after training
        std::vector<uint8_t> u0_before(ggml_nbytes(st_sc->frozen_signs[0]));
        ggml_backend_tensor_get(st_sc->frozen_signs[0], u0_before.data(), 0, u0_before.size());

        lbq_train_opts to;
        to.optimizer = "adamw"; to.steps = 10; to.lr = 5e-3f; to.seed = 11; to.quiet = true;
        to.topk_cache = cache_path; to.ce_weight = 0.05f; to.scales_only = true;
        const auto rows_sc = lbq_train(dense, nullptr, *st_sc, cfg, to, ids, ids, be, 2);
        CHECK(rows_sc.back().loss < rows_sc.front().loss,
              "[%s] Tier 2A scales-only did not reduce loss: %.4g -> %.4g", bname, rows_sc.front().loss, rows_sc.back().loss);

        std::vector<uint8_t> u0_after(u0_before.size());
        ggml_backend_tensor_get(st_sc->frozen_signs[0], u0_after.data(), 0, u0_after.size());
        CHECK(u0_before == u0_after, "[%s] scales-only mutated frozen packed sign bits", bname);

        lbq_export(dense_path, *st_sc, dense.hp, exp_s_path);
        const double ppl_sc1 = lbq_eval_ppl(dense, st_sc.get(), cfg, ids, 2, bks);
        CHECK(std::isfinite(ppl_sc1) && ppl_sc1 > 1.0, "[%s] invalid scales-only ppl %.4g", bname, ppl_sc1);
        printf("  [%s] Tier 2A scales-only (%lld vs %lld params): loss %.4g -> %.4g, init_ppl_diff=%.2g OK\n",
               bname, (long long) st_sc->n_params(), (long long) st_full->n_params(),
               rows_sc.front().loss, rows_sc.back().loss, std::fabs(ppl_full - ppl_sc0));
    }

    ggml_backend_free(cpu);
}

int main() {
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 0);
    ggml_backend_load_all();

    // Pure-host algorithmic tests
    test_fwht_rmsnorm_folding();
    test_rco_and_gsq_scalar();
    test_whitened_dual_svid();

    // Backend tests: always run on CPU, plus GPU if present (or selected by LB_TEST_BACKEND)
    std::vector<std::pair<ggml_backend_t, std::string>> bes = {
        { ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), "CPU" }
    };
    const char * env_dev = getenv("LB_TEST_BACKEND");
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && (!env_dev || strcmp(env_dev, ggml_backend_dev_name(d)) == 0)) {
            if (ggml_backend_t b = ggml_backend_dev_init(d, nullptr)) {
                bes.push_back({ b, ggml_backend_dev_name(d) });
            }
        }
    }

    for (auto & [be, bname] : bes) {
        test_gsq_quest_ste(be, bname.c_str());
        test_divergences_chunked_and_router(be, bname.c_str());
        test_end_to_end_pipeline(be, bname.c_str());
        test_phase4_native_lbqat(be, bname.c_str());
    }

    for (auto & [be, _] : bes) ggml_backend_free(be);
    if (g_fail) {
        printf("test-lbqat-advanced: %d FAILED\n", g_fail);
        return 1;
    }
    printf("test-lbqat-advanced: ALL OK\n");
    return 0;
}
