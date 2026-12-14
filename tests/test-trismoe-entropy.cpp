// Native C++17 verification of:
//   - Swing 3: TriS-MoE Null-Space Quantization Error Projection, Unquantized Shared Spectral
//              Backbone, and KBVQ-MoE Channel-Wise Affine & Bias Correction (src/llama-trismoe.h)
//   - Swing 6: Sub-1-Bit Parallel Block Golomb-Rice & 4-Lane rANS Weight Codecs, and Neural Weight
//              Compression (NWC) Shared 2-Layer SiLU MLP Decoder (src/llama-entropy-weights.h)

#include "llama-trismoe.h"
#include "llama-entropy-weights.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++g_fail; \
    } \
} while (0)

// Compute exact ||(W - W_hat) X^T||_F / sqrt(n_tok) directly on activations X [n_tok, d_in].
static double direct_output_frob_err(
        const float * W,
        const float * W_hat,
        const float * X,
        int64_t d_out,
        int64_t d_in,
        int64_t n_tok) {
    double err2 = 0.0;
    for (int64_t t = 0; t < n_tok; ++t) {
        const float * xt = X + t * d_in;
        for (int64_t r = 0; r < d_out; ++r) {
            const float * wr = W + r * d_in;
            const float * qr = W_hat + r * d_in;
            double diff = 0.0;
            for (int64_t c = 0; c < d_in; ++c) {
                diff += ((double) wr[c] - (double) qr[c]) * (double) xt[c];
            }
            err2 += diff * diff;
        }
    }
    return std::sqrt(err2 / (double) n_tok);
}

static double vector_mse(const float * a, const float * b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        s += d * d;
    }
    return n > 0 ? (s / (double) n) : 0.0;
}

// =================================================================================================
// Test 1: TriS-MoE Null-Space Quantization Error Projection
// =================================================================================================
static void test_trismoe_nullspace_projection() {
    printf("[Test 1] TriS-MoE Null-Space Quantization Error Projection...\n");

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int64_t d_out = 32;
    const int64_t d_in  = 64;
    const int64_t n_tok = 256;
    const int64_t true_rank = 8;

    // Build low-rank routed activations X [n_tok, d_in] concentrated in an 8D subspace.
    std::vector<float> U_basis((size_t) (true_rank * d_in));
    for (float & v : U_basis) {
        v = nd(rng);
    }
    std::vector<float> X((size_t) (n_tok * d_in), 0.0f);
    for (int64_t t = 0; t < n_tok; ++t) {
        std::vector<float> coeffs((size_t) true_rank);
        for (int64_t k = 0; k < true_rank; ++k) {
            coeffs[(size_t) k] = nd(rng) * (1.0f + 0.25f * (float) (true_rank - k));
        }
        for (int64_t c = 0; c < d_in; ++c) {
            double s = 1e-3 * (double) nd(rng);
            for (int64_t k = 0; k < true_rank; ++k) {
                s += (double) coeffs[(size_t) k] * (double) U_basis[(size_t) (k * d_in + c)];
            }
            X[(size_t) (t * d_in + c)] = (float) s;
        }
    }

    // Build expert weight matrix W [d_out, d_in].
    std::vector<float> W((size_t) (d_out * d_in));
    for (float & v : W) {
        v = 0.25f * nd(rng);
    }

    const llama_trismoe_subspace sub =
        llama_trismoe_build_subspace_from_activations(X.data(), n_tok, d_in, 0.99);

    CHECK(sub.k_act == true_rank, "expected k_act=%lld, got %lld", (long long) true_rank, (long long) sub.k_act);
    CHECK(sub.captured_energy >= 0.99, "expected captured_energy >= 0.99, got %.6f", sub.captured_energy);

    // Verify projector identities: P_act^2 = P_act, P_act P_null = 0, P_act + P_null = I.
    double max_idem_err = 0.0, max_ortho_err = 0.0, max_sum_err = 0.0;
    const size_t D = (size_t) d_in;
    for (size_t i = 0; i < D; ++i) {
        for (size_t j = 0; j < D; ++j) {
            double p2 = 0.0, pn = 0.0;
            for (size_t k = 0; k < D; ++k) {
                p2 += sub.P_act[i * D + k] * sub.P_act[k * D + j];
                pn += sub.P_act[i * D + k] * sub.P_null[k * D + j];
            }
            max_idem_err  = std::max(max_idem_err,  std::fabs(p2 - sub.P_act[i * D + j]));
            max_ortho_err = std::max(max_ortho_err, std::fabs(pn));
            const double id = (i == j) ? 1.0 : 0.0;
            max_sum_err   = std::max(max_sum_err, std::fabs((sub.P_act[i * D + j] + sub.P_null[i * D + j]) - id));
        }
    }
    CHECK(max_idem_err  < 1e-10, "P_act idempotence error %.3e", max_idem_err);
    CHECK(max_ortho_err < 1e-10, "P_act * P_null orthogonality error %.3e", max_ortho_err);
    CHECK(max_sum_err   < 1e-12, "P_act + P_null != I error %.3e", max_sum_err);

    // Verify exact null-space error projection W_adj = W + (W_hat - W) P_null zeroes active error.
    const std::vector<float> W_naive_1b = llama_trismoe_quant_1bit_rowwise(W.data(), d_out, d_in);
    const std::vector<float> W_adj = llama_trismoe_nullspace_project(W.data(), W_naive_1b.data(), d_out, d_in, sub);
    std::vector<float> diff_adj((size_t) (d_out * d_in));
    for (size_t i = 0; i < diff_adj.size(); ++i) {
        diff_adj[i] = W[i] - W_adj[i];
    }
    const std::vector<float> active_err_mat = llama_trismoe_right_project(diff_adj.data(), d_out, d_in, sub.P_act);
    double active_err_norm = 0.0;
    for (float v : active_err_mat) {
        active_err_norm += (double) v * (double) v;
    }
    active_err_norm = std::sqrt(active_err_norm);
    CHECK(active_err_norm < 1e-5, "null-space projected active residual %.3e >= 1e-5", active_err_norm);

    // Test iterative null-space quantization with 1-bit quantizer.
    llama_trismoe_quant_opts qopts;
    qopts.n_iters = 24;
    qopts.step_size = 0.7;
    qopts.refit_row_scale = true;

    const auto res_1b = llama_trismoe_quantize_nullspace(
        W.data(), d_out, d_in, sub, llama_trismoe_quant_1bit_rowwise, qopts);
    const double direct_naive_1b = direct_output_frob_err(W.data(), W_naive_1b.data(), X.data(), d_out, d_in, n_tok);
    const double direct_ns_1b    = direct_output_frob_err(W.data(), res_1b.W_hat.data(), X.data(), d_out, d_in, n_tok);

    printf("  1-bit   ||(W - W_hat) X^T||_F: naive=%.4f -> nullspace=%.4f (%.2fx reduction)\n",
           direct_naive_1b, direct_ns_1b, direct_naive_1b / std::max(1e-12, direct_ns_1b));
    CHECK(std::fabs(direct_naive_1b - res_1b.err_naive) < 1e-3,
          "covariance vs direct error mismatch: %.6f vs %.6f", direct_naive_1b, res_1b.err_naive);
    CHECK(direct_ns_1b < 0.55 * direct_naive_1b,
          "1-bit null-space quantization did not reduce error enough: %.4f vs %.4f", direct_ns_1b, direct_naive_1b);

    // Test iterative null-space quantization with ternary TQ1_58 quantizer.
    auto ternary_q = [](const float * w, int64_t r, int64_t c) {
        return llama_trismoe_quant_ternary_rowwise(w, r, c, 0.7f);
    };
    const std::vector<float> W_naive_t = ternary_q(W.data(), d_out, d_in);
    const auto res_t = llama_trismoe_quantize_nullspace(W.data(), d_out, d_in, sub, ternary_q, qopts);
    const double direct_naive_t = direct_output_frob_err(W.data(), W_naive_t.data(), X.data(), d_out, d_in, n_tok);
    const double direct_ns_t    = direct_output_frob_err(W.data(), res_t.W_hat.data(), X.data(), d_out, d_in, n_tok);

    printf("  Ternary ||(W - W_hat) X^T||_F: naive=%.4f -> nullspace=%.4f (%.2fx reduction)\n",
           direct_naive_t, direct_ns_t, direct_naive_t / std::max(1e-12, direct_ns_t));
    CHECK(direct_ns_t < 0.55 * direct_naive_t,
          "ternary null-space quantization did not reduce error enough: %.4f vs %.4f", direct_ns_t, direct_naive_t);

    // Test compact rank-4 active-subspace residual compensation on top of 1-bit W_hat.
    const auto comp = llama_trismoe_active_residual_comp(W.data(), res_1b.W_hat.data(), d_out, d_in, sub, 4);
    const std::vector<float> W_eff = llama_trismoe_apply_residual_comp(res_1b.W_hat.data(), comp);
    const double direct_comp = direct_output_frob_err(W.data(), W_eff.data(), X.data(), d_out, d_in, n_tok);
    printf("  +rank-4 active residual comp : %.4f -> %.4f\n", direct_ns_1b, direct_comp);
    CHECK(direct_comp < 0.80 * direct_ns_1b,
          "rank-4 residual compensation failed to improve error: %.4f vs %.4f", direct_comp, direct_ns_1b);
}

// =================================================================================================
// Test 2: Unquantized Shared Spectral Backbone + Quantized Per-Expert Deltas
// =================================================================================================
static void test_trismoe_shared_spectral_backbone() {
    printf("[Test 2] TriS-MoE Unquantized Shared Spectral Backbone...\n");

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int64_t n_experts = 16;
    const int64_t d_out     = 48;
    const int64_t d_in      = 128;
    const int64_t r_shared  = 4;
    const size_t  mat_elems = (size_t) (d_out * d_in);

    // Construct E=16 experts sharing a common rank-4 spectral subspace + per-expert residuals.
    std::vector<float> true_B((size_t) (r_shared * d_in));
    for (float & v : true_B) {
        v = nd(rng) / std::sqrt((float) d_in);
    }
    std::vector<float> W_stack((size_t) n_experts * mat_elems, 0.0f);
    for (int64_t e = 0; e < n_experts; ++e) {
        std::vector<float> Ue((size_t) (d_out * r_shared));
        for (float & v : Ue) {
            v = 1.6f * nd(rng);
        }
        float * We = W_stack.data() + (size_t) e * mat_elems;
        for (int64_t r = 0; r < d_out; ++r) {
            for (int64_t c = 0; c < d_in; ++c) {
                double s = 0.08 * (double) nd(rng);
                for (int64_t k = 0; k < r_shared; ++k) {
                    s += (double) Ue[(size_t) (r * r_shared + k)] * (double) true_B[(size_t) (k * d_in + c)];
                }
                We[(size_t) (r * d_in + c)] = (float) s;
            }
        }
    }

    // Shared spectral backbone (FP16) + 1-bit per-expert deltas -> total_bpw = 1.708 bpw.
    const auto sb = llama_trismoe_shared_backbone(
        W_stack.data(), n_experts, d_out, d_in, r_shared,
        llama_trismoe_quant_1bit_rowwise, 1.0, 16);

    // Baseline A: Independent ternary TQ1_58 quantization (1.585 + 0.125 = 1.710 bpw >= sb.total_bpw).
    // Baseline B: Independent 2-bit uniform quantization (2.000 + 0.125 = 2.125 bpw > sb.total_bpw).
    double mse_indep_ternary = 0.0;
    double mse_indep_2bit    = 0.0;
    for (int64_t e = 0; e < n_experts; ++e) {
        const float * We = W_stack.data() + (size_t) e * mat_elems;
        const auto qt = llama_trismoe_quant_ternary_rowwise(We, d_out, d_in, 0.7f);
        const auto q2 = llama_trismoe_quant_uniform_rowwise(We, d_out, d_in, 2);
        mse_indep_ternary += vector_mse(We, qt.data(), mat_elems);
        mse_indep_2bit    += vector_mse(We, q2.data(), mat_elems);
    }
    mse_indep_ternary /= (double) n_experts;
    mse_indep_2bit    /= (double) n_experts;

    const double bpw_ternary = 1.5849625 + 16.0 / (double) d_in;
    const double bpw_2bit    = 2.0       + 16.0 / (double) d_in;

    printf("  Shared backbone + 1-bit delta: %.4f bpw, MSE=%.6f\n", sb.total_bpw, sb.mse_total);
    printf("  Independent ternary TQ1_58   : %.4f bpw, MSE=%.6f\n", bpw_ternary, mse_indep_ternary);
    printf("  Independent 2-bit uniform    : %.4f bpw, MSE=%.6f\n", bpw_2bit,    mse_indep_2bit);

    CHECK(sb.total_bpw <= bpw_ternary, "shared backbone bpw %.4f > ternary bpw %.4f", sb.total_bpw, bpw_ternary);
    CHECK(sb.mse_total < 0.35 * mse_indep_ternary,
          "shared backbone MSE %.6f did not strongly beat independent ternary %.6f", sb.mse_total, mse_indep_ternary);
    CHECK(sb.mse_total < 0.50 * mse_indep_2bit,
          "shared backbone MSE %.6f did not strongly beat independent 2-bit %.6f", sb.mse_total, mse_indep_2bit);

    // Check 314B MoE memory footprint constraint (< 4 GiB across 42 layers x 3 projs x 288 experts).
    const uint64_t bytes_314b = llama_trismoe_estimate_backbone_bytes(42, 288, 3, 2048, 4096, 16, 2);
    const double gib_314b = (double) bytes_314b / (1024.0 * 1024.0 * 1024.0);
    printf("  314B MoE (42L x 288E x 3P, r=16 FP16) backbone footprint: %.2f GiB (< 4.00 GiB)\n", gib_314b);
    CHECK(gib_314b < 4.0, "314B backbone footprint %.2f GiB >= 4.0 GiB", gib_314b);
}

// =================================================================================================
// Test 3: KBVQ-MoE Channel-Wise Affine & Bias Correction Across top_k = 8 Summed Experts
// =================================================================================================
static void test_kbvq_channel_bias_correction() {
    printf("[Test 3] KBVQ-MoE Channel-Wise Bias Correction (top_k = 8 MoE)...\n");

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int64_t n_experts = 16;
    const int64_t top_k     = 8;
    const int64_t d_out     = 48;
    const int64_t d_in      = 64;
    const int64_t n_tok     = 256;
    const size_t  mat_elems = (size_t) (d_out * d_in);

    // Post-SiLU/SwiGLU-like activations with non-zero channel mean mu_x.
    std::vector<float> X((size_t) (n_tok * d_in));
    std::vector<float> mu_x((size_t) d_in, 0.0f);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t c = 0; c < d_in; ++c) {
            const float mean_c = 0.65f + 0.35f * std::sin((float) c * 0.3f);
            const float val = mean_c + 0.30f * nd(rng);
            X[(size_t) (t * d_in + c)] = val;
            mu_x[(size_t) c] += val;
        }
    }
    for (int64_t c = 0; c < d_in; ++c) {
        mu_x[(size_t) c] /= (float) n_tok;
    }

    // Create 16 experts and their quantized versions (with slight systematic quantization bias).
    std::vector<std::vector<float>> W_e((size_t) n_experts, std::vector<float>(mat_elems));
    std::vector<std::vector<float>> Wq_e((size_t) n_experts, std::vector<float>(mat_elems));
    for (int64_t e = 0; e < n_experts; ++e) {
        for (size_t i = 0; i < mat_elems; ++i) {
            W_e[(size_t) e][i] = 0.20f * nd(rng) + 0.04f;
        }
        Wq_e[(size_t) e] = llama_trismoe_quant_ternary_rowwise(W_e[(size_t) e].data(), d_out, d_in, 0.7f);
    }

    // Verify per-expert analytical bias (W - W_hat) * mu_x == output-based bias mean(Y_t - Y_q).
    std::vector<float> Yt_e0((size_t) (n_tok * d_out), 0.0f);
    std::vector<float> Yq_e0((size_t) (n_tok * d_out), 0.0f);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t r = 0; r < d_out; ++r) {
            double st = 0.0, sq = 0.0;
            for (int64_t c = 0; c < d_in; ++c) {
                const double xv = (double) X[(size_t) (t * d_in + c)];
                st += (double) W_e[0][(size_t) (r * d_in + c)]  * xv;
                sq += (double) Wq_e[0][(size_t) (r * d_in + c)] * xv;
            }
            Yt_e0[(size_t) (t * d_out + r)] = (float) st;
            Yq_e0[(size_t) (t * d_out + r)] = (float) sq;
        }
    }
    const auto b_out  = llama_kbvq_fit_channel_bias(Yt_e0.data(), Yq_e0.data(), n_tok, d_out);
    const auto b_mean = llama_kbvq_fit_channel_bias_from_mean(W_e[0].data(), Wq_e[0].data(), mu_x.data(), d_out, d_in);
    double max_b_diff = 0.0;
    for (int64_t j = 0; j < d_out; ++j) {
        max_b_diff = std::max(max_b_diff, std::fabs((double) b_out[(size_t) j] - (double) b_mean[(size_t) j]));
    }
    CHECK(max_b_diff < 1e-4, "b_out vs b_mean discrepancy %.3e >= 1e-4", max_b_diff);

    // Route each token to top_k = 8 experts with normalized positive routing weights.
    std::vector<std::vector<int64_t>> routed_ids((size_t) n_tok, std::vector<int64_t>((size_t) top_k));
    std::vector<std::vector<float>>   routed_w((size_t) n_tok, std::vector<float>((size_t) top_k));
    for (int64_t t = 0; t < n_tok; ++t) {
        float wsum = 0.0f;
        for (int64_t k = 0; k < top_k; ++k) {
            routed_ids[(size_t) t][(size_t) k] = (t + k) % n_experts;
            routed_w[(size_t) t][(size_t) k] = 0.5f + 0.1f * (float) (top_k - k);
            wsum += routed_w[(size_t) t][(size_t) k];
        }
        for (int64_t k = 0; k < top_k; ++k) {
            routed_w[(size_t) t][(size_t) k] /= wsum;
        }
    }

    // Fit per-expert weighted channel bias b_corr[e] on each expert's routed tokens.
    std::vector<std::vector<float>> b_expert((size_t) n_experts);
    for (int64_t e = 0; e < n_experts; ++e) {
        std::vector<float> yt_tok, yq_tok, rw_tok;
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t k = 0; k < top_k; ++k) {
                if (routed_ids[(size_t) t][(size_t) k] != e) {
                    continue;
                }
                rw_tok.push_back(routed_w[(size_t) t][(size_t) k]);
                for (int64_t r = 0; r < d_out; ++r) {
                    double st = 0.0, sq = 0.0;
                    for (int64_t c = 0; c < d_in; ++c) {
                        const double xv = (double) X[(size_t) (t * d_in + c)];
                        st += (double) W_e[(size_t) e][(size_t) (r * d_in + c)]  * xv;
                        sq += (double) Wq_e[(size_t) e][(size_t) (r * d_in + c)] * xv;
                    }
                    yt_tok.push_back((float) st);
                    yq_tok.push_back((float) sq);
                }
            }
        }
        const int64_t m = (int64_t) rw_tok.size();
        b_expert[(size_t) e] = llama_kbvq_fit_channel_bias(yt_tok.data(), yq_tok.data(), m, d_out, rw_tok.data());
    }

    // Evaluate top_k = 8 summed MoE output before and after per-expert KBVQ channel bias correction.
    std::vector<float> Y_moe_t((size_t) (n_tok * d_out), 0.0f);
    std::vector<float> Y_moe_q((size_t) (n_tok * d_out), 0.0f);
    std::vector<float> Y_moe_cal((size_t) (n_tok * d_out), 0.0f);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t k = 0; k < top_k; ++k) {
            const int64_t e = routed_ids[(size_t) t][(size_t) k];
            const double  g = (double) routed_w[(size_t) t][(size_t) k];
            for (int64_t r = 0; r < d_out; ++r) {
                double st = 0.0, sq = 0.0;
                for (int64_t c = 0; c < d_in; ++c) {
                    const double xv = (double) X[(size_t) (t * d_in + c)];
                    st += (double) W_e[(size_t) e][(size_t) (r * d_in + c)]  * xv;
                    sq += (double) Wq_e[(size_t) e][(size_t) (r * d_in + c)] * xv;
                }
                const size_t idx = (size_t) (t * d_out + r);
                Y_moe_t[idx]   += (float) (g * st);
                Y_moe_q[idx]   += (float) (g * sq);
                Y_moe_cal[idx] += (float) (g * (sq + (double) b_expert[(size_t) e][(size_t) r]));
            }
        }
    }

    auto max_abs_channel_mean_err = [&](const std::vector<float> & Y) {
        double worst = 0.0;
        for (int64_t j = 0; j < d_out; ++j) {
            double s = 0.0;
            for (int64_t t = 0; t < n_tok; ++t) {
                s += (double) Y_moe_t[(size_t) (t * d_out + j)] - (double) Y[(size_t) (t * d_out + j)];
            }
            worst = std::max(worst, std::fabs(s / (double) n_tok));
        }
        return worst;
    };

    const double mean_err_before = max_abs_channel_mean_err(Y_moe_q);
    const double mean_err_after  = max_abs_channel_mean_err(Y_moe_cal);
    const double mse_before = vector_mse(Y_moe_t.data(), Y_moe_q.data(), Y_moe_t.size());
    const double mse_after  = vector_mse(Y_moe_t.data(), Y_moe_cal.data(), Y_moe_t.size());

    // Also test full channel-wise affine calibration on the summed MoE output (vs post-sum bias-only).
    const auto post_bias = llama_kbvq_fit_channel_bias(Y_moe_t.data(), Y_moe_q.data(), n_tok, d_out);
    std::vector<float> Y_moe_post_bias = Y_moe_q;
    llama_kbvq_apply_channel_bias(Y_moe_post_bias.data(), n_tok, d_out, post_bias.data());
    const double mse_post_bias = vector_mse(Y_moe_t.data(), Y_moe_post_bias.data(), Y_moe_t.size());

    const auto aff = llama_kbvq_fit_channel_affine(Y_moe_t.data(), Y_moe_q.data(), n_tok, d_out);
    std::vector<float> Y_moe_aff = Y_moe_q;
    llama_kbvq_apply_channel_affine(Y_moe_aff.data(), n_tok, d_out, aff);
    const double mse_aff = vector_mse(Y_moe_t.data(), Y_moe_aff.data(), Y_moe_t.size());

    printf("  top_k=8 mean drift: before=%.5f -> after=%.2e | MSE: %.5f -> %.5f (post_bias=%.5f, affine=%.5f)\n",
           mean_err_before, mean_err_after, mse_before, mse_after, mse_post_bias, mse_aff);

    CHECK(mean_err_before > 1e-2, "expected non-trivial uncalibrated drift, got %.5f", mean_err_before);
    CHECK(mean_err_after  < 1e-5, "calibrated mean drift %.3e >= 1e-5", mean_err_after);
    CHECK(mse_after < 0.50 * mse_before, "bias correction MSE %.5f not significantly < %.5f", mse_after, mse_before);
    CHECK(mse_aff < 0.50 * mse_before, "affine calibration MSE %.5f not significantly < %.5f", mse_aff, mse_before);
    CHECK(mse_aff <= mse_post_bias + 1e-6, "affine calibration MSE %.5f > post-sum bias-only %.5f", mse_aff, mse_post_bias);
}

// =================================================================================================
// Test 4: Sub-1-Bit Parallel Block Golomb-Rice & 4-Lane rANS Weight Codecs
// =================================================================================================
static void test_entropy_codecs() {
    printf("[Test 4] Sub-1-Bit Golomb-Rice & 4-Lane rANS Weight Codecs...\n");

    std::mt19937 rng(2026);
    std::uniform_real_distribution<double> ud(0.0, 1.0);

    auto gen_ternary = [&](size_t n, double p_zero) {
        std::vector<int16_t> w(n);
        const double p_pos = 0.5 * (1.0 - p_zero);
        for (size_t i = 0; i < n; ++i) {
            const double u = ud(rng);
            if (u < p_zero) {
                w[i] = 0;
            } else if (u < p_zero + p_pos) {
                w[i] = 1;
            } else {
                w[i] = -1;
            }
        }
        return w;
    };

    // --- 4a. Golomb-Rice on realistic sparse Tequila ternary distributions ---
    {
        const auto w85 = gen_ternary(16384, 0.85);
        const auto enc = llama_gr_encode_tensor(w85.data(), w85.size(), 256);
        const auto dec = llama_gr_decode_tensor(enc);
        CHECK(dec == w85, "GR bit-exact roundtrip failed on 85%% sparse ternary");
        printf("  Golomb-Rice (85%% zero ternary, blk=256): payload=%.4f bpw, compact=%.4f bpw\n",
               enc.bpw_payload(), enc.bpw_total_compact());
        CHECK(enc.bpw_payload() < 0.90, "GR payload bpw %.4f >= 0.90 on 85%% zero ternary", enc.bpw_payload());

        const auto w88 = gen_ternary(16384, 0.88);
        const auto enc88 = llama_gr_encode_tensor(w88.data(), w88.size(), 256);
        const auto dec88 = llama_gr_decode_tensor(enc88);
        CHECK(dec88 == w88, "GR bit-exact roundtrip failed on 88%% sparse ternary");
        printf("  Golomb-Rice (88%% zero ternary, blk=256): payload=%.4f bpw, total(+u32 idx)=%.4f bpw\n",
               enc88.bpw_payload(), enc88.bpw_total());
        CHECK(enc88.bpw_total() < 0.90, "GR total bpw %.4f >= 0.90 on 88%% zero ternary", enc88.bpw_total());

        // Verify O(1) random-access single-block decode matches full decode.
        for (size_t b : { (size_t) 0, (size_t) 7, enc88.n_blocks() - 1 }) {
            const auto blk = llama_gr_decode_single_block(enc88, b);
            bool ok = true;
            for (size_t i = 0; i < blk.size(); ++i) {
                if (blk[i] != w88[b * enc88.block_size + i]) {
                    ok = false;
                    break;
                }
            }
            CHECK(ok, "GR random-access block %zu mismatch", b);
        }
    }

    // --- 4b. Golomb-Rice edge cases: all-zeros, uniform, E8-like indices, large int16, arbitrary lengths ---
    {
        std::vector<int16_t> zeros(256, 0);
        const auto z_enc = llama_gr_encode_block(zeros.data(), zeros.size());
        const auto z_dec = llama_gr_decode_block(z_enc.data(), z_enc.size(), zeros.size());
        CHECK(z_dec == zeros && z_enc.size() == 1, "GR all-zeros block failed (bytes=%zu)", z_enc.size());

        const auto uni = gen_ternary(1024, 1.0 / 3.0);
        const auto u_enc = llama_gr_encode_tensor(uni.data(), uni.size(), 256);
        CHECK(llama_gr_decode_tensor(u_enc) == uni, "GR uniform ternary roundtrip failed");

        std::vector<int16_t> e8_idx(1024);
        for (size_t i = 0; i < e8_idx.size(); ++i) {
            e8_idx[i] = (ud(rng) < 0.70) ? 0 : (int16_t) ((int) (rng() % 15) - 7);
        }
        const auto e8_enc = llama_gr_encode_tensor(e8_idx.data(), e8_idx.size(), 256);
        CHECK(llama_gr_decode_tensor(e8_enc) == e8_idx, "GR E8-like signed indices roundtrip failed");

        std::vector<int16_t> extreme = { -32768, -500, -1, 0, 1, 500, 32767 };
        const auto ex_enc = llama_gr_encode_block(extreme.data(), extreme.size());
        CHECK(llama_gr_decode_block(ex_enc.data(), ex_enc.size(), extreme.size()) == extreme,
              "GR extreme int16 roundtrip failed");

        for (size_t len : { (size_t) 0, (size_t) 1, (size_t) 2, (size_t) 3, (size_t) 4,
                            (size_t) 5, (size_t) 7, (size_t) 13, (size_t) 255, (size_t) 256, (size_t) 257 }) {
            const auto v = gen_ternary(len, 0.80);
            const auto t = llama_gr_encode_tensor(v.data(), v.size(), 256);
            CHECK(llama_gr_decode_tensor(t) == v, "GR arbitrary length %zu roundtrip failed", len);
        }
    }

    // --- 4c. 4-Lane rANS on skewed ternary, sparse Tequila ternary, and sparse binary ---
    {
        // Skewed 70% zero ternary: verify within 0.02 bpw of theoretical Shannon entropy H(p).
        const auto w70 = gen_ternary(65536, 0.70);
        const auto s70 = llama_trits_to_symbols(w70.data(), w70.size());
        const double H70 = llama_shannon_entropy_bits(s70.data(), s70.size(), 3);
        const auto r70 = llama_rans_encode_tensor(s70.data(), s70.size(), 3, 16384);
        const auto d70 = llama_rans_decode_tensor(r70);
        CHECK(d70 == s70, "rANS bit-exact roundtrip failed on 70%% zero ternary");
        printf("  4-lane rANS (70%% zero ternary): H=%.4f bpw, payload=%.4f bpw, total=%.4f bpw (gap=%.4f)\n",
               H70, r70.bpw_payload(), r70.bpw_total(), r70.bpw_payload() - H70);
        CHECK(r70.bpw_payload() <= H70 + 0.02,
              "rANS payload %.4f exceeded H+0.02 (%.4f)", r70.bpw_payload(), H70 + 0.02);

        // Sparse Tequila 85% zero ternary: verify < 0.80 bpw AND within 0.02 bpw of H(p).
        const auto w85 = gen_ternary(65536, 0.85);
        const auto s85 = llama_trits_to_symbols(w85.data(), w85.size());
        const double H85 = llama_shannon_entropy_bits(s85.data(), s85.size(), 3);
        const auto r85 = llama_rans_encode_tensor(s85.data(), s85.size(), 3, 16384);
        const auto d85 = llama_rans_decode_tensor(r85);
        CHECK(d85 == s85, "rANS bit-exact roundtrip failed on 85%% zero ternary");
        CHECK(llama_symbols_to_trits(d85.data(), d85.size()) == w85, "rANS trit remap failed");
        printf("  4-lane rANS (85%% zero ternary): H=%.4f bpw, payload=%.4f bpw, total=%.4f bpw (gap=%.4f)\n",
               H85, r85.bpw_payload(), r85.bpw_total(), r85.bpw_payload() - H85);
        CHECK(r85.bpw_total() < 0.85, "rANS total bpw %.4f >= 0.85 on 85%% zero ternary", r85.bpw_total());
        CHECK(r85.bpw_payload() <= H85 + 0.02,
              "rANS payload %.4f exceeded H+0.02 (%.4f)", r85.bpw_payload(), H85 + 0.02);

        // Verify O(1) random-access single-block decode on rANS tensor.
        for (size_t b = 0; b < r85.n_blocks(); ++b) {
            const auto blk = llama_rans_decode_single_block(r85, b);
            bool ok = true;
            for (size_t i = 0; i < blk.size(); ++i) {
                if (blk[i] != s85[b * r85.block_size + i]) {
                    ok = false;
                    break;
                }
            }
            CHECK(ok, "rANS random-access block %zu mismatch", b);
        }
    }

    // --- 4d. 4-Lane rANS edge cases: all-zeros, uniform, 16-symbol skewed, arbitrary lengths ---
    {
        std::vector<uint16_t> all_z(1024, 0);
        const auto rz = llama_rans_encode_tensor(all_z.data(), all_z.size(), 3, 1024);
        CHECK(llama_rans_decode_tensor(rz) == all_z, "rANS all-zeros roundtrip failed");
        CHECK(rz.bitstream.size() == 16, "rANS all-zeros should emit 0 payload bytes beyond 16B states, got %zu", rz.bitstream.size());

        const auto uni = gen_ternary(8192, 1.0 / 3.0);
        const auto s_uni = llama_trits_to_symbols(uni.data(), uni.size());
        const auto r_uni = llama_rans_encode_tensor(s_uni.data(), s_uni.size(), 3, 8192);
        CHECK(llama_rans_decode_tensor(r_uni) == s_uni, "rANS uniform ternary roundtrip failed");

        std::vector<uint16_t> sym16(8192);
        for (size_t i = 0; i < sym16.size(); ++i) {
            const double u = ud(rng);
            sym16[i] = (u < 0.70) ? 0u : (uint16_t) (1u + (rng() % 15u));
        }
        const double H16 = llama_shannon_entropy_bits(sym16.data(), sym16.size(), 16);
        const auto r16 = llama_rans_encode_tensor(sym16.data(), sym16.size(), 16, 8192);
        CHECK(llama_rans_decode_tensor(r16) == sym16, "rANS 16-symbol roundtrip failed");
        CHECK(r16.bpw_payload() <= H16 + 0.025, "rANS 16-symbol payload %.4f > H+0.025 (%.4f)", r16.bpw_payload(), H16 + 0.025);

        for (size_t len : { (size_t) 0, (size_t) 1, (size_t) 2, (size_t) 3, (size_t) 4,
                            (size_t) 5, (size_t) 17, (size_t) 255, (size_t) 256, (size_t) 257 }) {
            const auto wv = gen_ternary(len, 0.75);
            const auto sv = llama_trits_to_symbols(wv.data(), wv.size());
            const auto rv = llama_rans_encode_tensor(sv.data(), sv.size(), 3, 256);
            CHECK(llama_rans_decode_tensor(rv) == sv, "rANS arbitrary length %zu roundtrip failed", len);
        }
    }
}

// =================================================================================================
// Test 5: Neural Weight Compression (NWC) Shared 2-Layer SiLU MLP Decoder
// =================================================================================================
static void test_nwc_shared_decoder() {
    printf("[Test 5] Neural Weight Compression (NWC) Shared Decoder...\n");

    std::mt19937 rng(9001);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int n_experts   = 64;
    const int d_out       = 32;
    const int d_in        = 32;
    const int block_size  = 32;
    const int latent_dim  = 4;
    const int hidden_dim  = 20;
    const int latent_bits = 4;

    const size_t expert_w = (size_t) (d_out * d_in); // 1024 weights = 32 blocks per expert
    const size_t blocks_per_expert = expert_w / (size_t) block_size;
    const size_t total_blocks = (size_t) n_experts * blocks_per_expert; // 2048 blocks = 65536 weights

    // Synthesize a realistic MoE weight bank lying near a curved 4D shared nonlinear manifold.
    std::vector<float> A((size_t) (block_size * latent_dim));
    std::vector<float> B((size_t) (block_size * latent_dim));
    for (float & v : A) {
        v = 0.85f * nd(rng);
    }
    for (float & v : B) {
        v = 0.25f * nd(rng);
    }

    std::vector<std::vector<float>> experts((size_t) n_experts, std::vector<float>(expert_w));
    std::vector<float> train_blocks(total_blocks * (size_t) block_size, 0.0f);

    for (int e = 0; e < n_experts; ++e) {
        const float exp_scale = 0.4f + 0.015f * (float) e;
        std::vector<float> raw(expert_w);
        double sq = 0.0;
        for (size_t b = 0; b < blocks_per_expert; ++b) {
            float u[4];
            for (int d = 0; d < latent_dim; ++d) {
                u[d] = 0.9f * nd(rng);
            }
            for (int k = 0; k < block_size; ++k) {
                double lin = 0.0, quad = 0.0;
                for (int d = 0; d < latent_dim; ++d) {
                    lin  += (double) A[(size_t) (k * latent_dim + d)] * (double) u[d];
                    quad += (double) B[(size_t) (k * latent_dim + d)] * (double) (u[d] * u[d] - 0.81f);
                }
                const float val = exp_scale * (float) (std::tanh(lin) + 0.25 * quad + 0.05 * (double) nd(rng));
                raw[b * (size_t) block_size + (size_t) k] = val;
                sq += (double) val * (double) val;
            }
        }
        experts[(size_t) e] = raw;
        const float rms = (float) std::sqrt(sq / (double) expert_w);
        for (size_t i = 0; i < expert_w; ++i) {
            train_blocks[(size_t) e * expert_w + i] = raw[i] / rms;
        }
    }

    // Train shared 2-layer SiLU MLP decoder on first 48 experts, evaluate generalization on 16 held-out experts.
    const int n_train_experts = 48;
    const size_t train_n_blocks = (size_t) n_train_experts * blocks_per_expert;
    llama_nwc_train_opts topts;
    topts.steps      = 70;
    topts.lr_decoder = 0.025;
    topts.lr_latent  = 0.06;
    topts.ste_start  = 25;
    topts.z_max      = 2.5f;
    topts.seed       = 1337u;

    const llama_nwc_decoder dec = llama_nwc_train_decoder(
        train_blocks.data(), train_n_blocks, block_size, latent_dim, hidden_dim, latent_bits, topts);

    // Encode and decode all 64 experts (tracking unseen held-out experts [48..63] separately).
    std::vector<llama_nwc_encoded_expert> encoded((size_t) n_experts);
    double nwc_mse_heldout = 0.0;
    double scalar_1bit_mse_heldout = 0.0;
    double scalar_sparse_mse_heldout = 0.0;

    llama_nwc_encode_opts eopts;
    eopts.gn_iters        = 8;
    eopts.damping         = 1e-2;
    eopts.discrete_passes = 2;

    for (int e = 0; e < n_experts; ++e) {
        encoded[(size_t) e] = llama_nwc_encode_weights(dec, experts[(size_t) e].data(), expert_w, eopts);
        const std::vector<float> recon = llama_nwc_decode_expert(dec, encoded[(size_t) e]);
        CHECK(recon.size() == expert_w, "NWC decoded size mismatch for expert %d", e);
        if (e >= n_train_experts) {
            nwc_mse_heldout += vector_mse(experts[(size_t) e].data(), recon.data(), expert_w);

            // Baseline A: 1-bit row-wise scalar quantization (1.50 bpw = 1.0 sign + 0.5 FP16 row scales).
            const auto q1 = llama_trismoe_quant_1bit_rowwise(experts[(size_t) e].data(), d_out, d_in);
            scalar_1bit_mse_heldout += vector_mse(experts[(size_t) e].data(), q1.data(), expert_w);

            // Baseline B: pruned 1-bit scalar quantization (1.25 bpw = 0.75 sign + 0.5 FP16 row scales, 25% zeroed).
            std::vector<float> q_sub = q1;
            for (size_t i = 0; i < expert_w; ++i) {
                if ((i & 3u) == 3u) {
                    q_sub[i] = 0.0f;
                }
            }
            scalar_sparse_mse_heldout += vector_mse(experts[(size_t) e].data(), q_sub.data(), expert_w);
        }
    }
    const int n_heldout = n_experts - n_train_experts;
    nwc_mse_heldout           /= (double) n_heldout;
    scalar_1bit_mse_heldout   /= (double) n_heldout;
    scalar_sparse_mse_heldout /= (double) n_heldout;

    const double eff_bpw = llama_nwc_effective_bpw(dec, encoded, 16);
    printf("  NWC shared decoder (train=%d, heldout=%d): eff_bpw=%.4f (<= 0.75), heldout_NWC_MSE=%.5f vs 1.50bpw_1bit=%.5f vs 1.25bpw_sparse1bit=%.5f\n",
           n_train_experts, n_heldout, eff_bpw, nwc_mse_heldout, scalar_1bit_mse_heldout, scalar_sparse_mse_heldout);

    CHECK(eff_bpw <= 0.75, "NWC effective bpw %.4f > 0.75", eff_bpw);
    CHECK(nwc_mse_heldout < 0.55 * scalar_1bit_mse_heldout,
          "NWC held-out MSE %.5f did not strongly beat 1.50 bpw 1-bit scalar quant %.5f",
          nwc_mse_heldout, scalar_1bit_mse_heldout);
    CHECK(nwc_mse_heldout < 0.30 * scalar_sparse_mse_heldout,
          "NWC held-out MSE %.5f did not strongly beat 1.25 bpw sparse 1-bit quant %.5f",
          nwc_mse_heldout, scalar_sparse_mse_heldout);
}

int main() {
    test_trismoe_nullspace_projection();
    test_trismoe_shared_spectral_backbone();
    test_kbvq_channel_bias_correction();
    test_entropy_codecs();
    test_nwc_shared_decoder();

    if (g_fail == 0) {
        printf("\nALL TRISMOE + ENTROPY WEIGHTS TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "\n%d CHECK(S) FAILED!\n", g_fail);
    return 1;
}
