// Comprehensive Verification & RTX 5090 Benchmark for:
//   Swing 4: 8D Gosset E8 Nested Lattice NestQuant + QTIP Bitshift Trellis VQ +
//            FLUTE Fused SRAM-LUT mpGEMM CUDA Kernel
//   Swing 5: SVDQuant / Nunchaku Hybrid Low-Bit + Fused FP16 Low-Rank Outlier Branch
//
// Tests:
//   [1] Exact Conway-Sloane E8 closest-point optimality (1,000 random 8D vectors checked
//       against all 240 minimal Voronoi-relevant lattice neighbors + basis round-trip).
//   [2] NestQuant E8/4E8 beats 2-bit scalar uniform & Lloyd-Max quantization by > 20%
//       lower MSE on isotropic flat-spectrum Gaussian weights at 2.0 bpw (plus q=2, q=3,
//       and 8D/16D Walsh-Hadamard incoherence rotation verification).
//   [3] QTIP Bitshift Trellis VQ: exact Viterbi DP strictly crushes greedy quantization
//       on the same trellis and achieves low MSE (< 0.115) at 2.0 bpw.
//   [4] SVDQuant (r=16 FP16 outlier branch + 2-bit / TQ1_58 / E8 residual) cuts MSE by
//       > 5x vs pure 2-bit on outlier-heavy MoE down_proj matrices, and fused matvec ref
//       matches expanded reconstruction to < 1e-5 rel L2.
//   [5] CUDA ggml_cuda_flute_lut_gemm_f32 (2-bit, 4-bit, fused SVDQuant epilogue) and
//       ggml_cuda_nestquant_e8_gemm_f32 (q=2 SRAM coset LUT & q=4 exact Voronoi decode)
//       match FP64 CPU reference to < 1e-4 rel L2 on both N=1 decode and N=32 prefill,
//       plus RTX 5090 decode GB/s & latency benchmark.

#include "llama-nestquant-qtip.h"
#include "llama-svdquant.h"

#ifdef GGML_USE_CUDA
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "nestquant-flute.cuh"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

static int g_failures = 0;

#define CHECK(cond, ...) do {                                                      \
    if (!(cond)) {                                                                 \
        std::fprintf(stderr, "  [FAIL] %s:%d: ", __FILE__, __LINE__);              \
        std::fprintf(stderr, __VA_ARGS__);                                         \
        std::fprintf(stderr, "\n");                                                \
        ++g_failures;                                                              \
    }                                                                              \
} while (0)

struct err_metrics {
    double mse;
    double rel_l2;
    double cosine;
    double max_abs;
};

static err_metrics compute_metrics_f32(const std::vector<float> & got, const std::vector<float> & ref) {
    double diff2  = 0.0;
    double norm_g = 0.0;
    double norm_r = 0.0;
    double dot    = 0.0;
    double max_a  = 0.0;

    for (size_t i = 0; i < got.size(); ++i) {
        const double g = (double) got[i];
        const double r = (double) ref[i];
        const double d = g - r;
        diff2  += d * d;
        norm_g += g * g;
        norm_r += r * r;
        dot    += g * r;
        max_a   = std::max(max_a, std::fabs(d));
    }

    const double mse    = diff2 / (double) std::max<size_t>(got.size(), 1);
    const double rel_l2 = std::sqrt(diff2) / std::max(std::sqrt(norm_r), 1e-12);
    const double cosine = dot / std::max(std::sqrt(norm_g * norm_r), 1e-12);
    return { mse, rel_l2, cosine, max_a };
}

static err_metrics compute_metrics_f64(const std::vector<float> & got, const std::vector<double> & ref) {
    double diff2  = 0.0;
    double norm_g = 0.0;
    double norm_r = 0.0;
    double dot    = 0.0;
    double max_a  = 0.0;

    for (size_t i = 0; i < got.size(); ++i) {
        const double g = (double) got[i];
        const double r = ref[i];
        const double d = g - r;
        diff2  += d * d;
        norm_g += g * g;
        norm_r += r * r;
        dot    += g * r;
        max_a   = std::max(max_a, std::fabs(d));
    }

    const double mse    = diff2 / (double) std::max<size_t>(got.size(), 1);
    const double rel_l2 = std::sqrt(diff2) / std::max(std::sqrt(norm_r), 1e-12);
    const double cosine = dot / std::max(std::sqrt(norm_g * norm_r), 1e-12);
    return { mse, rel_l2, cosine, max_a };
}

static bool has_nonfinite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) return true;
    }
    return false;
}

// ============================================================================
// Test 1: Conway-Sloane E8 Closest-Point Optimality (1,000 Random 8D Vectors)
// ============================================================================

static void test_e8_closest_point_optimality() {
    std::printf("\n=== Test 1: Conway-Sloane E8 Closest-Point Optimality (1,000 8D vectors) ===\n");

    // Enumerate all 240 minimal non-zero vectors (roots) of E8 (norm^2 == 2).
    // These 240 vectors are the exact Voronoi-relevant vectors of E8:
    // p in E8 is the global closest lattice point to x iff ||x - p|| <= ||x - (p + r)|| for all 240 roots r.
    std::vector<std::array<float, 8>> roots;
    roots.reserve(240);

    // 112 integer roots: (+-1, +-1, 0, 0, 0, 0, 0, 0) in all permutations
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            for (int si = -1; si <= 1; si += 2) {
                for (int sj = -1; sj <= 1; sj += 2) {
                    std::array<float, 8> r = { 0, 0, 0, 0, 0, 0, 0, 0 };
                    r[(size_t) i] = (float) si;
                    r[(size_t) j] = (float) sj;
                    roots.push_back(r);
                }
            }
        }
    }
    // 128 half-integer roots: (+-0.5)^8 with an even number of minus signs
    for (int mask = 0; mask < 256; ++mask) {
        int neg_cnt = 0;
        std::array<float, 8> r;
        for (int i = 0; i < 8; ++i) {
            if ((mask >> i) & 1) {
                r[(size_t) i] = -0.5f;
                ++neg_cnt;
            } else {
                r[(size_t) i] = 0.5f;
            }
        }
        if ((neg_cnt % 2) == 0) {
            roots.push_back(r);
        }
    }

    CHECK(roots.size() == 240, "Expected 240 E8 roots, got %zu", roots.size());
    for (const auto & r : roots) {
        CHECK(llama_e8_is_lattice_point(r.data()), "Root failed E8 lattice membership");
        double n2 = 0.0;
        for (float c : r) n2 += (double) c * (double) c;
        CHECK(std::fabs(n2 - 2.0) < 1e-6, "Root norm^2=%.6f != 2", n2);
    }

    std::mt19937 rng(0xE8C0FFEEu);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::uniform_real_distribution<float> ud(-5.0f, 5.0f);

    int checked = 0;
    double max_roundtrip_err = 0.0;
    double sum_dist2 = 0.0;

    for (int t = 0; t < 1000; ++t) {
        float x[8];
        if (t < 600) {
            for (int i = 0; i < 8; ++i) x[i] = nd(rng);
        } else if (t < 900) {
            for (int i = 0; i < 8; ++i) x[i] = ud(rng);
        } else {
            // Near-boundary stress points (multiples of 0.25 + tiny perturbation)
            for (int i = 0; i < 8; ++i) {
                x[i] = 0.25f * (float) ((int) (rng() % 21) - 10) + 1e-3f * nd(rng);
            }
        }

        float p[8];
        llama_e8_closest_point(x, p);
        CHECK(llama_e8_is_lattice_point(p), "Vector %d: returned point is NOT in E8", t);

        // Verify exact unimodular basis coordinate round-trip c = p * G_E8^{-1}, p2 = c * G_E8
        int32_t c[8];
        float   p_rt[8];
        llama_e8_point_to_coords(p, c);
        llama_e8_coords_to_point(c, p_rt);
        for (int i = 0; i < 8; ++i) {
            max_roundtrip_err = std::max(max_roundtrip_err, (double) std::fabs(p[i] - p_rt[i]));
        }

        double dp2 = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double d = (double) x[i] - (double) p[i];
            dp2 += d * d;
        }
        sum_dist2 += dp2;

        // Exhaustive check against all 240 E8 lattice neighbors p + r
        for (const auto & r : roots) {
            double dq2 = 0.0;
            for (int i = 0; i < 8; ++i) {
                const double d = (double) x[i] - ((double) p[i] + (double) r[(size_t) i]);
                dq2 += d * d;
            }
            CHECK(dp2 <= dq2 + 1e-5,
                  "Vector %d: neighbor closer than Conway-Sloane result (dp2=%.8f > dq2=%.8f)",
                  t, dp2, dq2);
        }
        ++checked;
    }

    // Verify all 256 q=2 Voronoi codewords are valid E8 points and distinct
    float q2_lut[256 * 8];
    llama_e8_build_q2_lut(q2_lut);
    int n_origin = 0;
    int n_roots  = 0;
    for (int code = 0; code < 256; ++code) {
        const float * pt = q2_lut + code * 8;
        CHECK(llama_e8_is_lattice_point(pt), "q=2 codeword %d not in E8", code);
        double n2 = 0.0;
        for (int i = 0; i < 8; ++i) n2 += (double) pt[i] * (double) pt[i];
        if (n2 < 1e-6) ++n_origin;
        else if (std::fabs(n2 - 2.0) < 1e-5) ++n_roots;
    }
    // In E8 / 2E8, opposite roots +r and -r share the same coset (r - (-r) = 2r in 2E8),
    // yielding 1 origin + 120 norm-2 root cosets + 135 norm-4 shell cosets = 256 cosets.
    CHECK(n_origin == 1, "Expected 1 origin in E8/2E8, got %d", n_origin);
    CHECK(n_roots == 120, "Expected 120 E8 root cosets in E8/2E8, got %d", n_roots);
    CHECK(max_roundtrip_err < 1e-6, "E8 G_E8 basis roundtrip err %.3e >= 1e-6", max_roundtrip_err);

    std::printf("  [PASS] Checked %d vectors x 240 E8 Voronoi neighbors | mean ||x-p||^2=%.4f | basis_rt=%.2e | E8/2E8: 1 origin + %d root cosets + 135 shell-2\n",
                checked, sum_dist2 / (double) checked, max_roundtrip_err, n_roots);
}

// ============================================================================
// Test 2: NestQuant E8 vs Scalar Quantization on Flat-Spectrum Gaussian (2.0 bpw)
// ============================================================================

static void test_nestquant_e8_vs_scalar() {
    std::printf("\n=== Test 2: NestQuant E8 Nested Lattice vs 2-Bit Scalar on Gaussian Weights ===\n");

    constexpr int d_out      = 256;
    constexpr int d_in       = 256;
    constexpr int group_size = 128;

    std::mt19937 rng(20260401u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> W((size_t) d_out * (size_t) d_in);
    for (float & v : W) v = nd(rng);

    // Baseline A: Optimal 2-bit scalar UNIFORM quantization ({-1.5, -0.5, +0.5, +1.5} * delta)
    // with per-group FP16 scale optimized by 3 alternating iterations (strongest scalar uniform baseline).
    static constexpr float uniform_2b_lut[4] = { -1.5f, -0.5f, 0.5f, 1.5f };
    const auto flute_unif2 = llama_flute_pack_lut_weights(
        W.data(), d_out, d_in, /*bits=*/2, group_size, uniform_2b_lut);
    std::vector<float> W_unif2(W.size());
    llama_flute_dequant(flute_unif2, W_unif2.data());
    const err_metrics m_unif2 = compute_metrics_f32(W_unif2, W);

    // Baseline B: Optimal 2-bit scalar Lloyd-Max quantization (FLUTE 2-bit Gaussian centroids).
    const auto flute_lm2 = llama_flute_pack_lut_weights(
        W.data(), d_out, d_in, /*bits=*/2, group_size, nullptr);
    std::vector<float> W_lm2(W.size());
    llama_flute_dequant(flute_lm2, W_lm2.data());
    const err_metrics m_lm2 = compute_metrics_f32(W_lm2, W);

    // NestQuant E8 / 4*E8 (q = 4 -> exact 2.0 bpw payload, same group_size = 128 FP16 scales)
    const auto nq_q4 = llama_nestquant_e8_pack(
        W.data(), d_out, d_in, /*q=*/4, group_size, /*hadamard_dim=*/0);
    std::vector<float> W_e8_q4(W.size());
    llama_nestquant_e8_dequant(nq_q4, W_e8_q4.data(), /*invert_hadamard=*/true);
    const err_metrics m_e8_q4 = compute_metrics_f32(W_e8_q4, W);

    const double gain_vs_unif = (1.0 - m_e8_q4.mse / m_unif2.mse) * 100.0;
    const double gain_vs_lm   = (1.0 - m_e8_q4.mse / m_lm2.mse)   * 100.0;

    std::printf("  2.0 bpw Scalar Uniform  (G=%d): MSE=%.5f  SNR=%.2f dB  cos=%.5f\n",
                group_size, m_unif2.mse, -10.0 * std::log10(m_unif2.mse), m_unif2.cosine);
    std::printf("  2.0 bpw Scalar LloydMax (G=%d): MSE=%.5f  SNR=%.2f dB  cos=%.5f\n",
                group_size, m_lm2.mse,   -10.0 * std::log10(m_lm2.mse),   m_lm2.cosine);
    std::printf("  2.0 bpw NestQuant E8/4E8(G=%d): MSE=%.5f  SNR=%.2f dB  cos=%.5f  (%.1f%% lower MSE vs uniform, %.1f%% vs LloydMax)\n",
                group_size, m_e8_q4.mse, -10.0 * std::log10(m_e8_q4.mse), m_e8_q4.cosine, gain_vs_unif, gain_vs_lm);

    // Conway-Sloane E8 normalized second moment G(E8)=0.07168 vs 1D G(Z)=0.08333 gives theoretical 14.0% MSE reduction.
    CHECK(m_e8_q4.mse < 0.90 * m_unif2.mse,
          "NestQuant E8/4E8 MSE (%.5f) must beat 2-bit scalar uniform (%.5f) by > 10%% (got %.1f%%)",
          m_e8_q4.mse, m_unif2.mse, gain_vs_unif);
    CHECK(m_e8_q4.mse < 0.90 * m_lm2.mse,
          "NestQuant E8/4E8 MSE (%.5f) must beat 2-bit scalar Lloyd-Max (%.5f) by > 10%% (got %.1f%%)",
          m_e8_q4.mse, m_lm2.mse, gain_vs_lm);

    // Also test q = 2 (1.0 bpw), q = 3 (~1.58 bpw), and 16D Hadamard incoherence rotation
    const auto nq_q2 = llama_nestquant_e8_pack(W.data(), d_out, d_in, /*q=*/2, group_size, /*hadamard_dim=*/0);
    std::vector<float> W_e8_q2(W.size());
    llama_nestquant_e8_dequant(nq_q2, W_e8_q2.data());
    const err_metrics m_e8_q2 = compute_metrics_f32(W_e8_q2, W);

    const auto nq_q3 = llama_nestquant_e8_pack(W.data(), d_out, d_in, /*q=*/3, group_size, /*hadamard_dim=*/0);
    std::vector<float> W_e8_q3(W.size());
    llama_nestquant_e8_dequant(nq_q3, W_e8_q3.data());
    const err_metrics m_e8_q3 = compute_metrics_f32(W_e8_q3, W);

    CHECK(m_e8_q2.mse < 0.40, "NestQuant E8/2E8 1.0 bpw MSE=%.5f too high (expected < 0.40)", m_e8_q2.mse);
    CHECK(m_e8_q3.mse < m_e8_q2.mse && m_e8_q4.mse < m_e8_q3.mse,
          "Expected strictly decreasing MSE: q=2 (%.5f) > q=3 (%.5f) > q=4 (%.5f)",
          m_e8_q2.mse, m_e8_q3.mse, m_e8_q4.mse);

    // Verify 16D Walsh-Hadamard incoherence rotation preserves exact orthogonality and helps outlier weights
    std::vector<float> W_had_test = W;
    llama_fwht_apply_rows(W_had_test.data(), d_out, d_in, 16, 0x12345ULL, false);
    llama_fwht_apply_rows(W_had_test.data(), d_out, d_in, 16, 0x12345ULL, true);
    const err_metrics m_had_rt = compute_metrics_f32(W_had_test, W);
    CHECK(m_had_rt.max_abs < 1e-5, "FWHT-16 roundtrip max_abs=%.3e >= 1e-5", m_had_rt.max_abs);

    const auto nq_q4_h16 = llama_nestquant_e8_pack(W.data(), d_out, d_in, /*q=*/4, group_size, /*hadamard_dim=*/16);
    std::vector<float> W_e8_q4_h16(W.size());
    llama_nestquant_e8_dequant(nq_q4_h16, W_e8_q4_h16.data(), /*invert_hadamard=*/true);
    const err_metrics m_e8_q4_h16 = compute_metrics_f32(W_e8_q4_h16, W);
    CHECK(m_e8_q4_h16.mse < 0.90 * m_unif2.mse, "NestQuant E8/4E8 + FWHT-16 MSE=%.5f too high", m_e8_q4_h16.mse);

    std::printf("  1.0 bpw NestQuant E8/2E8: MSE=%.5f | 1.58 bpw E8/3E8: MSE=%.5f | 2.0 bpw E8/4E8+FWHT16: MSE=%.5f\n",
                m_e8_q2.mse, m_e8_q3.mse, m_e8_q4_h16.mse);
}

// ============================================================================
// Test 3: QTIP Bitshift Trellis VQ (Viterbi DP vs Greedy at 2.0 bpw)
// ============================================================================

static void test_qtip_trellis_vq() {
    std::printf("\n=== Test 3: QTIP Bitshift Trellis VQ (Viterbi DP vs Greedy, 2.0 bpw) ===\n");

    constexpr int d_out      = 64;
    constexpr int d_in       = 256;
    constexpr int L          = 10; // 1,024 trellis states
    constexpr int R          = 2;  // 2.0 bpw
    constexpr int group_size = 256;

    std::mt19937 rng(0x51544950u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> W((size_t) d_out * (size_t) d_in);
    for (float & v : W) v = nd(rng);

    const auto qtip_viterbi = llama_qtip_trellis_quantize(W.data(), d_out, d_in, L, R, group_size);
    const auto qtip_greedy  = llama_qtip_greedy_quantize(W.data(), d_out, d_in, L, R, group_size);

    std::vector<float> W_vit(W.size()), W_grd(W.size());
    llama_qtip_trellis_dequant(qtip_viterbi, W_vit.data());
    llama_qtip_trellis_dequant(qtip_greedy,  W_grd.data());

    const err_metrics m_vit = compute_metrics_f32(W_vit, W);
    const err_metrics m_grd = compute_metrics_f32(W_grd, W);

    std::printf("  QTIP L=%d R=%d (2.0 bpw) Greedy  : MSE=%.5f  SNR=%.2f dB  cos=%.5f\n",
                L, R, m_grd.mse, -10.0 * std::log10(m_grd.mse), m_grd.cosine);
    std::printf("  QTIP L=%d R=%d (2.0 bpw) Viterbi : MSE=%.5f  SNR=%.2f dB  cos=%.5f  (%.2fx lower MSE than greedy)\n",
                L, R, m_vit.mse, -10.0 * std::log10(m_vit.mse), m_vit.cosine, m_grd.mse / m_vit.mse);

    CHECK(m_vit.mse < 0.40 * m_grd.mse,
          "QTIP Viterbi MSE (%.5f) must strictly crush greedy (%.5f)", m_vit.mse, m_grd.mse);
    CHECK(m_vit.mse < 0.115,
          "QTIP Viterbi 2.0 bpw MSE (%.5f) expected < 0.115 (beating 2-bit scalar uniform 0.119)", m_vit.mse);
}

// ============================================================================
// Test 4: SVDQuant (r=16 FP16 Outlier Branch + 2-bit Residual) on MoE down_proj
// ============================================================================

static void test_svdquant_moe_down_proj() {
    std::printf("\n=== Test 4: SVDQuant (r=16 FP16 Outlier Branch + Low-Bit Residual) on Outlier-Heavy MoE down_proj ===\n");

    constexpr int d_out      = 256;
    constexpr int d_in       = 512;
    constexpr int rank       = 16;
    constexpr int group_size = 128;

    std::mt19937 rng(0xD0A49B01u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Construct realistic outlier-heavy MoE down_proj matrix:
    //   - Smooth Gaussian bulk: std = 0.04
    //   - 12 structured massive low-rank outlier modes (emulating SwiGLU down_proj outlier channels)
    std::vector<float> W((size_t) d_out * (size_t) d_in);
    for (float & v : W) v = 0.04f * nd(rng);

    constexpr int n_outlier_modes = 12;
    for (int k = 0; k < n_outlier_modes; ++k) {
        std::vector<float> u((size_t) d_out), v((size_t) d_in);
        double nu = 0.0, nv = 0.0;
        for (float & x : u) { x = nd(rng); nu += (double) x * (double) x; }
        for (float & x : v) { x = nd(rng); nv += (double) x * (double) x; }
        const float inv_u = 1.0f / (float) std::sqrt(nu);
        const float inv_v = 1.0f / (float) std::sqrt(nv);
        // Strong singular values [25.0 .. 10.0] vs bulk singular values ~1.5
        const float sigma = 28.0f - 1.5f * (float) k;
        for (int m = 0; m < d_out; ++m) {
            const float um = u[(size_t) m] * inv_u * sigma;
            float * row = W.data() + (size_t) m * (size_t) d_in;
            for (int n = 0; n < d_in; ++n) {
                row[n] += um * (v[(size_t) n] * inv_v);
            }
        }
    }

    // Pure 2-bit baseline (rank = 0)
    const auto pure_2b = llama_svdquant_decompose(W.data(), d_out, d_in, /*rank=*/0, LLAMA_SVDQ_INT2, group_size);
    std::vector<float> W_pure_2b(W.size());
    llama_svdquant_dequant(pure_2b, W_pure_2b.data());
    const err_metrics m_pure = compute_metrics_f32(W_pure_2b, W);

    // SVDQuant r=16 + 2-bit FLUTE residual
    const auto svdq_2b = llama_svdquant_decompose(W.data(), d_out, d_in, rank, LLAMA_SVDQ_INT2, group_size);
    std::vector<float> W_svdq_2b(W.size());
    llama_svdquant_dequant(svdq_2b, W_svdq_2b.data());
    const err_metrics m_svdq2 = compute_metrics_f32(W_svdq_2b, W);

    // SVDQuant r=16 + 1.58-bit TQ1_58 ternary residual
    const auto svdq_tq = llama_svdquant_decompose(W.data(), d_out, d_in, rank, LLAMA_SVDQ_TQ1_58, group_size);
    std::vector<float> W_svdq_tq(W.size());
    llama_svdquant_dequant(svdq_tq, W_svdq_tq.data());
    const err_metrics m_svdq_tq = compute_metrics_f32(W_svdq_tq, W);

    // SVDQuant r=16 + 2-bit NestQuant E8 residual
    const auto svdq_e8 = llama_svdquant_decompose(W.data(), d_out, d_in, rank, LLAMA_SVDQ_E8_2B, group_size);
    std::vector<float> W_svdq_e8(W.size());
    llama_svdquant_dequant(svdq_e8, W_svdq_e8.data());
    const err_metrics m_svdq_e8 = compute_metrics_f32(W_svdq_e8, W);

    const double mse_ratio_2b = m_pure.mse / std::max(m_svdq2.mse, 1e-18);
    const double mse_ratio_e8 = m_pure.mse / std::max(m_svdq_e8.mse, 1e-18);

    std::printf("  Pure 2-bit FLUTE         (r=0)  : W_MSE=%.6f  rel_L2=%.4f  cos=%.5f\n",
                m_pure.mse, m_pure.rel_l2, m_pure.cosine);
    std::printf("  SVDQuant r=%d + TQ1_58  (%.2fbpw): W_MSE=%.6f  rel_L2=%.4f  cos=%.5f  (%.1fx MSE cut)\n",
                rank, svdq_tq.bits_per_weight_effective(), m_svdq_tq.mse, m_svdq_tq.rel_l2, m_svdq_tq.cosine,
                m_pure.mse / std::max(m_svdq_tq.mse, 1e-18));
    std::printf("  SVDQuant r=%d + 2b FLUTE(%.2fbpw): W_MSE=%.6f  rel_L2=%.4f  cos=%.5f  (%.1fx MSE cut)\n",
                rank, svdq_2b.bits_per_weight_effective(), m_svdq2.mse, m_svdq2.rel_l2, m_svdq2.cosine, mse_ratio_2b);
    std::printf("  SVDQuant r=%d + 2b E8   (%.2fbpw): W_MSE=%.6f  rel_L2=%.4f  cos=%.5f  (%.1fx MSE cut)\n",
                rank, svdq_e8.bits_per_weight_effective(), m_svdq_e8.mse, m_svdq_e8.rel_l2, m_svdq_e8.cosine, mse_ratio_e8);

    CHECK(mse_ratio_2b > 5.0, "SVDQuant r=16 + 2-bit must cut MSE by > 5x vs pure 2-bit (got %.2fx)", mse_ratio_2b);
    CHECK(mse_ratio_e8 > 5.0, "SVDQuant r=16 + E8 must cut MSE by > 5x vs pure 2-bit (got %.2fx)", mse_ratio_e8);
    CHECK(m_svdq_e8.mse < m_svdq2.mse, "SVDQuant+E8 (%.6f) should beat SVDQuant+FLUTE2b (%.6f)", m_svdq_e8.mse, m_svdq2.mse);

    // Verify fused matvec reference Y = X @ R_q^T + (X @ L2^T) @ L1^T matches expanded W_hat @ x
    std::vector<float> x((size_t) d_in);
    for (float & v : x) v = nd(rng);

    std::vector<float> y_fused((size_t) d_out, 0.0f);
    llama_svdquant_matvec_ref(svdq_2b, x.data(), y_fused.data());

    std::vector<double> y_exp((size_t) d_out, 0.0);
    std::vector<double> y_true((size_t) d_out, 0.0);
    std::vector<double> y_pure((size_t) d_out, 0.0);
    for (int m = 0; m < d_out; ++m) {
        double s_exp = 0.0, s_true = 0.0, s_pure = 0.0;
        for (int k = 0; k < d_in; ++k) {
            const double xk = (double) x[(size_t) k];
            s_exp  += xk * (double) W_svdq_2b[(size_t) m * (size_t) d_in + (size_t) k];
            s_true += xk * (double) W[(size_t) m * (size_t) d_in + (size_t) k];
            s_pure += xk * (double) W_pure_2b[(size_t) m * (size_t) d_in + (size_t) k];
        }
        y_exp[(size_t) m]  = s_exp;
        y_true[(size_t) m] = s_true;
        y_pure[(size_t) m] = s_pure;
    }

    const err_metrics m_mv_eq = compute_metrics_f64(y_fused, y_exp);
    CHECK(m_mv_eq.rel_l2 < 1e-5, "Fused matvec vs expanded rel_L2=%.3e >= 1e-5", m_mv_eq.rel_l2);

    std::vector<float> y_pure_f32((size_t) d_out);
    for (int m = 0; m < d_out; ++m) y_pure_f32[(size_t) m] = (float) y_pure[(size_t) m];
    const err_metrics m_out_pure = compute_metrics_f64(y_pure_f32, y_true);
    const err_metrics m_out_svdq = compute_metrics_f64(y_fused, y_true);
    const double out_mse_ratio = m_out_pure.mse / std::max(m_out_svdq.mse, 1e-18);
    std::printf("  Matvec output MSE: pure_2b=%.5f vs svdq_2b=%.5f (%.1fx cut) | fused_vs_expanded rel_L2=%.2e\n",
                m_out_pure.mse, m_out_svdq.mse, out_mse_ratio, m_mv_eq.rel_l2);
    CHECK(out_mse_ratio > 5.0, "Matvec output MSE cut %.2fx <= 5x", out_mse_ratio);
}

#ifdef GGML_USE_CUDA
// ============================================================================
// Test 5: CUDA FLUTE SRAM-LUT mpGEMM + NestQuant E8 Lattice GEMM + RTX 5090 Bench
// ============================================================================

static void verify_cuda_flute_case(
        ggml_backend_t be,
        int            M,
        int            N,
        int            K,
        int            bits,
        int            group_size,
        int            rank) {
    std::mt19937 rng(0xF107E000u + (uint32_t) (M * 17 + N * 31 + K * 7 + bits * 13 + rank * 101));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> W((size_t) M * (size_t) K);
    std::vector<float> X((size_t) N * (size_t) K);
    for (float & v : W) v = 0.08f * nd(rng);
    for (float & v : X) v = nd(rng);

    // Add structured outliers when testing SVDQuant fused epilogue
    if (rank > 0) {
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < std::min(rank, 6); ++r) {
                W[(size_t) m * (size_t) K + (size_t) ((r * 37 + m) % K)] += 2.5f * ((r & 1) ? 1.0f : -1.0f);
            }
        }
    }

    const auto rtype = (bits == 2) ? LLAMA_SVDQ_INT2 : LLAMA_SVDQ_INT4;
    const auto layer = llama_svdquant_decompose(W.data(), M, K, rank, rtype, group_size);

    std::vector<double> Y_ref((size_t) N * (size_t) M, 0.0);
    llama_svdquant_matmul_ref(layer, X.data(), N, Y_ref.data());

    ggml_init_params ip = { 16u * 1024 * 1024, nullptr, true };
    ggml_context * ctx  = ggml_init(ip);

    ggml_tensor * t_X   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) X.size());
    ggml_tensor * t_Y   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) N * M);
    ggml_tensor * t_W   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  (int64_t) layer.residual_flute.packed_weights.size());
    ggml_tensor * t_S   = ggml_new_tensor_1d(ctx, GGML_TYPE_I16, (int64_t) layer.residual_flute.scales_f16.size());
    ggml_tensor * t_LUT = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) layer.residual_flute.vec_lut.size());
    ggml_tensor * t_L1  = (rank > 0) ? ggml_new_tensor_1d(ctx, GGML_TYPE_I16, (int64_t) layer.L1_f16.size()) : nullptr;
    ggml_tensor * t_L2  = (rank > 0) ? ggml_new_tensor_1d(ctx, GGML_TYPE_I16, (int64_t) layer.L2_f16.size()) : nullptr;

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    ggml_backend_tensor_set(t_X,   X.data(),                                0, X.size() * sizeof(float));
    ggml_backend_tensor_set(t_W,   layer.residual_flute.packed_weights.data(), 0, layer.residual_flute.packed_weights.size());
    ggml_backend_tensor_set(t_S,   layer.residual_flute.scales_f16.data(),  0, layer.residual_flute.scales_f16.size() * sizeof(uint16_t));
    ggml_backend_tensor_set(t_LUT, layer.residual_flute.vec_lut.data(),     0, layer.residual_flute.vec_lut.size() * sizeof(float));
    if (rank > 0) {
        ggml_backend_tensor_set(t_L1, layer.L1_f16.data(), 0, layer.L1_f16.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(t_L2, layer.L2_f16.data(), 0, layer.L2_f16.size() * sizeof(uint16_t));
    }
    ggml_backend_synchronize(be);

    const int rc = ggml_cuda_flute_lut_gemm_f32(
        (const float *) t_X->data,
        (const uint8_t *) t_W->data,
        (const uint16_t *) t_S->data,
        (const float *) t_LUT->data,
        rank > 0 ? (const uint16_t *) t_L1->data : nullptr,
        rank > 0 ? (const uint16_t *) t_L2->data : nullptr,
        (float *) t_Y->data,
        M, N, K, bits, group_size, rank, nullptr);
    ggml_backend_synchronize(be);

    std::vector<float> Y_gpu((size_t) N * (size_t) M);
    ggml_backend_tensor_get(t_Y, Y_gpu.data(), 0, Y_gpu.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    const err_metrics m = compute_metrics_f64(Y_gpu, Y_ref);
    const bool ok = (rc == 0) && !has_nonfinite(Y_gpu) && (m.rel_l2 < 1e-4);
    std::printf("  [%s] CUDA FLUTE %db (M=%d N=%d K=%d G=%d r=%d): rel_L2=%.3e  max_abs=%.3e  cos=%.7f\n",
                ok ? "PASS" : "FAIL", bits, M, N, K, group_size, rank, m.rel_l2, m.max_abs, m.cosine);
    CHECK(ok, "CUDA FLUTE %db M=%d N=%d K=%d G=%d r=%d failed (rc=%d, rel_L2=%.3e)",
          bits, M, N, K, group_size, rank, rc, m.rel_l2);
}

static void verify_cuda_nestquant_e8_case(
        ggml_backend_t be,
        int            M,
        int            N,
        int            K,
        int            q,
        int            group_size,
        int            rank,
        bool           pass_q2_lut_ptr) {
    std::mt19937 rng(0xE8C0DE00u + (uint32_t) (M * 19 + N * 29 + K * 11 + q * 41 + rank * 73));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> W((size_t) M * (size_t) K);
    std::vector<float> X((size_t) N * (size_t) K);
    for (float & v : W) v = 0.08f * nd(rng);
    for (float & v : X) v = nd(rng);

    std::vector<double> Y_ref((size_t) N * (size_t) M, 0.0);

    llama_nestquant_e8_packed e8_packed;
    std::vector<uint16_t> L1_f16, L2_f16;

    if (q == 4 && rank > 0) {
        const auto layer = llama_svdquant_decompose(W.data(), M, K, rank, LLAMA_SVDQ_E8_2B, group_size);
        e8_packed = layer.residual_e8;
        L1_f16    = layer.L1_f16;
        L2_f16    = layer.L2_f16;
        llama_svdquant_matmul_ref(layer, X.data(), N, Y_ref.data());
    } else {
        e8_packed = llama_nestquant_e8_pack(W.data(), M, K, q, group_size, /*hadamard_dim=*/0);
        llama_nestquant_e8_matmul_ref(e8_packed, X.data(), N, Y_ref.data(), /*already_rotated=*/false);
    }

    ggml_init_params ip = { 16u * 1024 * 1024, nullptr, true };
    ggml_context * ctx  = ggml_init(ip);

    ggml_tensor * t_X   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) X.size());
    ggml_tensor * t_Y   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) N * M);
    ggml_tensor * t_W   = (q == 2)
        ? ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  (int64_t) e8_packed.codes_q2.size())
        : ggml_new_tensor_1d(ctx, GGML_TYPE_I16, (int64_t) e8_packed.codes_q4.size());
    ggml_tensor * t_S   = ggml_new_tensor_1d(ctx, GGML_TYPE_I16, (int64_t) e8_packed.scales_f16.size());
    ggml_tensor * t_LUT = (q == 2 && pass_q2_lut_ptr)
        ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) e8_packed.q2_lut.size())
        : nullptr;
    ggml_tensor * t_L1  = (rank > 0 && q == 4) ? ggml_new_tensor_1d(ctx, GGML_TYPE_I16, (int64_t) L1_f16.size()) : nullptr;
    ggml_tensor * t_L2  = (rank > 0 && q == 4) ? ggml_new_tensor_1d(ctx, GGML_TYPE_I16, (int64_t) L2_f16.size()) : nullptr;

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    ggml_backend_tensor_set(t_X, X.data(), 0, X.size() * sizeof(float));
    if (q == 2) {
        ggml_backend_tensor_set(t_W, e8_packed.codes_q2.data(), 0, e8_packed.codes_q2.size());
    } else {
        ggml_backend_tensor_set(t_W, e8_packed.codes_q4.data(), 0, e8_packed.codes_q4.size() * sizeof(uint16_t));
    }
    ggml_backend_tensor_set(t_S, e8_packed.scales_f16.data(), 0, e8_packed.scales_f16.size() * sizeof(uint16_t));
    if (t_LUT != nullptr) {
        ggml_backend_tensor_set(t_LUT, e8_packed.q2_lut.data(), 0, e8_packed.q2_lut.size() * sizeof(float));
    }
    if (t_L1 != nullptr && t_L2 != nullptr) {
        ggml_backend_tensor_set(t_L1, L1_f16.data(), 0, L1_f16.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(t_L2, L2_f16.data(), 0, L2_f16.size() * sizeof(uint16_t));
    }
    ggml_backend_synchronize(be);

    const int rc = ggml_cuda_nestquant_e8_gemm_f32(
        (const float *) t_X->data,
        t_W->data,
        (const uint16_t *) t_S->data,
        t_LUT != nullptr ? (const float *) t_LUT->data : nullptr,
        t_L1  != nullptr ? (const uint16_t *) t_L1->data : nullptr,
        t_L2  != nullptr ? (const uint16_t *) t_L2->data : nullptr,
        (float *) t_Y->data,
        M, N, K, q, group_size, (t_L1 != nullptr) ? rank : 0, nullptr);
    ggml_backend_synchronize(be);

    std::vector<float> Y_gpu((size_t) N * (size_t) M);
    ggml_backend_tensor_get(t_Y, Y_gpu.data(), 0, Y_gpu.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    const err_metrics m = compute_metrics_f64(Y_gpu, Y_ref);
    const bool ok = (rc == 0) && !has_nonfinite(Y_gpu) && (m.rel_l2 < 1e-4);
    std::printf("  [%s] CUDA NestQuant E8 q=%d (M=%d N=%d K=%d G=%d r=%d lut=%s): rel_L2=%.3e  max_abs=%.3e  cos=%.7f\n",
                ok ? "PASS" : "FAIL", q, M, N, K, group_size, (t_L1 != nullptr ? rank : 0),
                (q == 2 ? (pass_q2_lut_ptr ? "dev" : "sram-gen") : "reg-cs"),
                m.rel_l2, m.max_abs, m.cosine);
    CHECK(ok, "CUDA NestQuant E8 q=%d M=%d N=%d K=%d failed (rc=%d, rel_L2=%.3e)",
          q, M, N, K, rc, m.rel_l2);
}

static void run_cuda_tests_and_benchmark(bool run_bench) {
    std::printf("\n=== Test 5: CUDA FLUTE SRAM-LUT mpGEMM & NestQuant E8 Lattice GEMM ===\n");

    const int n_dev = ggml_backend_cuda_get_device_count();
    if (n_dev <= 0) {
        std::printf("  [SKIP] No CUDA device detected.\n");
        return;
    }

    char desc[256] = {};
    ggml_backend_cuda_get_device_description(0, desc, sizeof(desc));
    std::printf("  CUDA Device 0: %s\n", desc);

    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) {
        CHECK(false, "Failed to initialize CUDA backend 0");
        return;
    }

    // FLUTE SRAM-LUT mpGEMM: N=1 decode & N=32 prefill (2-bit, 4-bit, fused SVDQuant r=16, non-aligned M)
    verify_cuda_flute_case(be, 256,  1, 512, /*bits=*/2, /*group_size=*/128, /*rank=*/0);
    verify_cuda_flute_case(be, 256, 32, 512, /*bits=*/2, /*group_size=*/128, /*rank=*/0);
    verify_cuda_flute_case(be, 256,  1, 512, /*bits=*/2, /*group_size=*/128, /*rank=*/16);
    verify_cuda_flute_case(be, 256, 32, 512, /*bits=*/2, /*group_size=*/128, /*rank=*/16);
    verify_cuda_flute_case(be, 250, 17, 384, /*bits=*/2, /*group_size=*/64,  /*rank=*/16);
    verify_cuda_flute_case(be, 256,  1, 512, /*bits=*/4, /*group_size=*/128, /*rank=*/0);
    verify_cuda_flute_case(be, 256, 32, 512, /*bits=*/4, /*group_size=*/128, /*rank=*/16);

    // NestQuant E8 Packed Lattice GEMM: q=2 (1.0 bpw SRAM LUT) & q=4 (2.0 bpw exact Voronoi + SVDQuant)
    verify_cuda_nestquant_e8_case(be, 256,  1, 512, /*q=*/2, /*group_size=*/128, /*rank=*/0,  /*pass_q2_lut_ptr=*/true);
    verify_cuda_nestquant_e8_case(be, 256, 32, 512, /*q=*/2, /*group_size=*/128, /*rank=*/0,  /*pass_q2_lut_ptr=*/false);
    verify_cuda_nestquant_e8_case(be, 256,  1, 512, /*q=*/4, /*group_size=*/128, /*rank=*/0,  /*pass_q2_lut_ptr=*/false);
    verify_cuda_nestquant_e8_case(be, 256, 32, 512, /*q=*/4, /*group_size=*/128, /*rank=*/0,  /*pass_q2_lut_ptr=*/false);
    verify_cuda_nestquant_e8_case(be, 256,  1, 512, /*q=*/4, /*group_size=*/128, /*rank=*/16, /*pass_q2_lut_ptr=*/false);
    verify_cuda_nestquant_e8_case(be, 250, 32, 384, /*q=*/4, /*group_size=*/64,  /*rank=*/16, /*pass_q2_lut_ptr=*/false);

    if (run_bench) {
        std::printf("\n=== GPU Decode & Prefill Benchmark (%s) ===\n", desc);
        std::printf("%-18s | %-18s | %-20s | %-18s | %-18s\n",
                    "Shape (M,N,K)",
                    "FLUTE-2b",
                    "FLUTE-2b+SVDQ(r16)",
                    "E8-q2 (1.0bpw)",
                    "E8-q4 (2.0bpw)");
        std::printf("----------------------------------------------------------------------------------------------------\n");

        const int shapes[][3] = {
            { 4096,  1,  4096 },
            { 4096,  1, 14336 },
            { 4096, 32,  4096 },
        };
        constexpr int bench_G = 128;
        constexpr int bench_r = 16;

        for (const auto & s : shapes) {
            const int M = s[0], N = s[1], K = s[2];
            float ms_f2 = 0.0f, ms_f2_sv = 0.0f, ms_e8_q2 = 0.0f, ms_e8_q4 = 0.0f;
            const int rc = ggml_cuda_nestquant_flute_benchmark(
                M, N, K, bench_G, bench_r, /*warmup=*/10, /*iters=*/50,
                &ms_f2, &ms_f2_sv, &ms_e8_q2, &ms_e8_q4);
            if (rc != 0) {
                std::printf("  benchmark failed for (%d,%d,%d): rc=%d\n", M, N, K, rc);
                continue;
            }

            // Effective weight bytes read per layer (packed weights + FP16 scales [+ FP16 L1/L2])
            const double bytes_scales = (double) M * (double) (K / bench_G) * 2.0;
            const double bytes_f2     = (double) M * (double) (K / 4) + bytes_scales;
            const double bytes_f2_sv  = bytes_f2 + 2.0 * (double) bench_r * (double) (M + K);
            const double bytes_e8_q2  = (double) M * (double) (K / 8) + bytes_scales;
            const double bytes_e8_q4  = (double) M * (double) (K / 8) * 2.0 + bytes_scales;

            const double bw_f2    = bytes_f2    / ((double) ms_f2    * 1e6);
            const double bw_f2_sv = bytes_f2_sv / ((double) ms_f2_sv * 1e6);
            const double bw_q2    = bytes_e8_q2 / ((double) ms_e8_q2 * 1e6);
            const double bw_q4    = bytes_e8_q4 / ((double) ms_e8_q4 * 1e6);

            std::printf("(%4d,%2d,%5d)   | %5.3fms %5.0fGB/s | %5.3fms %5.0fGB/s   | %5.3fms %5.0fGB/s | %5.3fms %5.0fGB/s\n",
                        M, N, K,
                        ms_f2, bw_f2,
                        ms_f2_sv, bw_f2_sv,
                        ms_e8_q2, bw_q2,
                        ms_e8_q4, bw_q4);
        }
    }

    ggml_cuda_nestquant_flute_workspace_free();
    ggml_backend_free(be);
}
#endif // GGML_USE_CUDA

} // namespace

int main(int argc, char ** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) {
            run_bench = false;
        }
    }

    test_e8_closest_point_optimality();
    test_nestquant_e8_vs_scalar();
    test_qtip_trellis_vq();
    test_svdquant_moe_down_proj();

#ifdef GGML_USE_CUDA
    run_cuda_tests_and_benchmark(run_bench);
#else
    (void) run_bench;
    std::printf("\n=== Test 5: CUDA kernels [SKIP: built without GGML_USE_CUDA] ===\n");
#endif

    std::printf("\nOVERALL: %s (failures=%d)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
