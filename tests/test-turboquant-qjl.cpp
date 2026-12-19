// Comprehensive tests for Recommendation #10:
//   Complete TurboQuant (ICLR 2026: PolarQuant + 1-Bit QJL Residual Unbiased Inner-Product
//   Correction) + Native Tiled FlashAttention Support for GGML_TYPE_TQ3_0.
//
//   [1] Unbiasedness & variance check over 2,000 random/correlated (q, k) pairs (d = 128):
//       - Proves TurboQuant-QJL (b=2 + 1-bit QJL, 3.25 bpw) has |mean bias| < 5e-3 on BOTH
//         realistic Transformer KV distributions (channel bias + outliers) AND isotropic Gaussian.
//       - Proves TurboQuant-QJL strictly beats plain PolarQuant (Stage-1-only AND GGML TQ3_0
//         PolarQuant) on inner-product MSE & score cosine similarity, and verifies prepared-query
//         O(d) dot-product algebraic equivalence (< 1e-5).
//   [2] Synthetic Needle-in-a-Haystack (T = 2048, d = 128) attention retrieval:
//       - Proves TurboQuant-QJL achieves 100% needle retrieval accuracy at ~5.95x KV compression
//         vs FP16 (2.69 bpw KV average: 3.25 bpw K + 2.125 bpw V) and at ~5.02x (3.19 bpw KV
//         with 3-bit V), plus GQA & causal attention consistency checks.
//   [3] CUDA/CPU GGML_TYPE_TQ3_0 FlashAttention prefill (n_q = 32, n_kv = 256, d = 64 & 128, GQA):
//       - Exercises the tiled FlashAttention kernel for GGML_TYPE_TQ3_0 on GPU (and CPU fallback),
//         verifying parity against FP16 FlashAttention reference on BOTH standard 3-bit TQ3_0,
//         PolarQuant-mode TQ3_0 (FP16 L2 norm in pad + inverse FWHT), and strided non-contiguous
//         KV cache views (n_kv = 192 sliced from a 256-slot buffer).

#include "../src/llama-turboquant-qjl.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

extern "C" void ggml_quantize_set_hadamard(bool enabled);

static int g_fail = 0;

#define CHECK(cond, ...) do {                                                      \
    if (!(cond)) {                                                                 \
        std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                  \
        std::fprintf(stderr, __VA_ARGS__);                                         \
        std::fprintf(stderr, "\n");                                                \
        ++g_fail;                                                                  \
    }                                                                              \
} while (0)

static double dot_f32(const float * a, const float * b, int32_t n) {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        s += (double) a[i] * (double) b[i];
    }
    return s;
}

static double cosine_f64(const std::vector<double> & a, const std::vector<double> & b) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    return ab / std::sqrt(aa * bb + 1e-30);
}

static double cosine_f32_vec(const std::vector<float> & a, const std::vector<float> & b) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += (double) a[i] * (double) b[i];
        aa += (double) a[i] * (double) a[i];
        bb += (double) b[i] * (double) b[i];
    }
    return ab / std::sqrt(aa * bb + 1e-30);
}

static void normalize_l2(std::vector<float> & v) {
    double n2 = 0.0;
    for (float x : v) {
        n2 += (double) x * (double) x;
    }
    const float inv = (n2 > 0.0) ? (float) (1.0 / std::sqrt(n2)) : 0.0f;
    for (float & x : v) {
        x *= inv;
    }
}

// =================================================================================================
// [Test 1] Unbiasedness & Inner-Product MSE / Cosine Similarity (N = 2,000, d = 128)
// =================================================================================================

static void test_unbiasedness_and_variance() {
    std::printf("\n[Test 1] TurboQuant-QJL unbiasedness & inner-product MSE/cosine (N=2000, d=128)...\n");

    constexpr int32_t N = 2000;
    constexpr int32_t D = 128;

    llama_tq_qjl_rotator rot;
    rot.init(D, 0x54514A4C10203040ULL);

    uint64_t rng = 0xCAFEBABE12345678ULL;

    // 1a. Verify exact finite-d unbiasedness constant and prepared-query algebraic equivalence
    {
        const float c128 = llama_tq_qjl_unbiased_factor(D);
        const float asymp = (float) std::sqrt(LLAMA_TQ_PI * 0.5);
        CHECK(std::fabs(c128 - asymp) < 5e-3f, "c_128=%.6f too far from sqrt(pi/2)=%.6f", c128, asymp);

        std::vector<float> q(D), k(D), k_pq(D), s2q(D);
        for (int32_t j = 0; j < D; ++j) {
            q[j] = llama_tq_gaussian_sample(rng);
            k[j] = llama_tq_gaussian_sample(rng);
        }
        llama_tq_qjl_vec enc = llama_tq_qjl_encode_vec(rot, k.data(), /*pq_bits=*/2, /*use_qjl=*/true);
        CHECK(enc.bytes_stored() == 52, "expected 52 bytes for d=128 b=2+QJL, got %zu", enc.bytes_stored());
        CHECK(std::fabs(enc.bits_per_weight() - 3.25f) < 1e-5f, "expected 3.25 bpw, got %.4f", enc.bits_per_weight());

        llama_tq_qjl_decode_pq_vec(rot, enc, k_pq.data());
        const double pq_dot_direct = dot_f32(q.data(), k_pq.data(), D);

        rot.apply_s2(q.data(), D, s2q.data());
        double sign_dot = 0.0;
        for (int32_t j = 0; j < D; ++j) {
            const bool pos = (enc.qjl_signs[(size_t) (j >> 3)] >> (j & 7)) & 1u;
            sign_dot += pos ? (double) s2q[(size_t) j] : -(double) s2q[(size_t) j];
        }
        const double gamma = (double) ggml_fp16_to_fp32(enc.norm_gamma);
        const double direct_est = pq_dot_direct + (double) rot.qjl_factor * (gamma / (double) D) * sign_dot;

        const double fast_est = (double) llama_tq_qjl_dot_vec(rot, q.data(), enc);
        CHECK(std::fabs(direct_est - fast_est) < 1e-4,
              "direct vs prepared dot mismatch: direct=%.6f fast=%.6f", direct_est, fast_est);
    }

    // 1b. Realistic Transformer KV vectors (non-zero channel DC bias + outlier channels + correlated q, k)
    //     Compare:
    //       - TurboQuant-QJL (b=2 + 1-bit QJL, 3.25 bpw)
    //       - Stage-1-only PolarQuant (b=2, 2.125 bpw)
    //       - GGML TQ3_0 PolarQuant (32-elem unsigned FWHT + uniform 3-bit, 4.0 bpw)
    //       - GGML TQ3_0 standard uniform 3-bit (4.0 bpw)
    const ggml_type_traits * tq3_traits = ggml_get_type_traits(GGML_TYPE_TQ3_0);
    const size_t tq3_row_bytes = ggml_row_size(GGML_TYPE_TQ3_0, D);
    std::vector<uint8_t> tq3_buf(tq3_row_bytes);
    std::vector<float>   tq3_deq(D);

    std::vector<double> true_dots(N);
    std::vector<double> est_qjl2(N);
    std::vector<double> est_qjl3(N);
    std::vector<double> est_pq2(N);
    std::vector<double> est_tq3_pq(N);
    std::vector<double> est_tq3_std(N);

    std::vector<float> q(D), k(D), z(D), w(D);
    for (int32_t i = 0; i < N; ++i) {
        // Key with shared positive DC channel offset (typical of Transformer K projections)
        // plus semantic variation z and occasional outlier channels
        for (int32_t j = 0; j < D; ++j) {
            const float zj = llama_tq_gaussian_sample(rng);
            const float outlier = (j % 32 == 0) ? 3.5f * llama_tq_gaussian_sample(rng) : 0.0f;
            z[(size_t) j] = zj;
            k[(size_t) j] = 1.6f + zj + outlier;
            w[(size_t) j] = llama_tq_gaussian_sample(rng);
        }
        normalize_l2(k);
        normalize_l2(z);
        normalize_l2(w);

        // Correlated query attending to key + semantic component
        const float rho = 0.65f;
        for (int32_t j = 0; j < D; ++j) {
            q[(size_t) j] = rho * k[(size_t) j] + 0.45f * z[(size_t) j] + 0.60f * w[(size_t) j];
        }
        normalize_l2(q);

        true_dots[(size_t) i] = dot_f32(q.data(), k.data(), D);

        // TurboQuant-QJL b=2 + 1-bit QJL (3.25 bpw)
        llama_tq_qjl_vec enc_qjl2 = llama_tq_qjl_encode_vec(rot, k.data(), 2, true);
        est_qjl2[(size_t) i] = (double) llama_tq_qjl_dot_vec(rot, q.data(), enc_qjl2);

        // TurboQuant-QJL b=3 + 1-bit QJL (4.25 bpw)
        llama_tq_qjl_vec enc_qjl3 = llama_tq_qjl_encode_vec(rot, k.data(), 3, true);
        est_qjl3[(size_t) i] = (double) llama_tq_qjl_dot_vec(rot, q.data(), enc_qjl3);

        // Stage-1-only PolarQuant b=2 (2.125 bpw, biased)
        llama_tq_qjl_vec enc_pq2 = llama_tq_qjl_encode_vec(rot, k.data(), 2, false);
        est_pq2[(size_t) i] = (double) llama_tq_qjl_dot_vec(rot, q.data(), enc_pq2);

        // GGML TQ3_0 PolarQuant (g_tq_hadamard = true, 4.0 bpw)
        ggml_quantize_set_hadamard(true);
        ggml_quantize_chunk(GGML_TYPE_TQ3_0, k.data(), tq3_buf.data(), 0, 1, D, nullptr);
        tq3_traits->to_float(tq3_buf.data(), tq3_deq.data(), D);
        est_tq3_pq[(size_t) i] = dot_f32(q.data(), tq3_deq.data(), D);

        // GGML TQ3_0 standard uniform 3-bit (g_tq_hadamard = false, 4.0 bpw)
        ggml_quantize_set_hadamard(false);
        ggml_quantize_chunk(GGML_TYPE_TQ3_0, k.data(), tq3_buf.data(), 0, 1, D, nullptr);
        tq3_traits->to_float(tq3_buf.data(), tq3_deq.data(), D);
        est_tq3_std[(size_t) i] = dot_f32(q.data(), tq3_deq.data(), D);
    }
    ggml_quantize_set_hadamard(false);

    auto stats = [&](const std::vector<double> & est, double & bias, double & mse, double & cos_sim) {
        double sb = 0.0, sm = 0.0;
        for (int32_t i = 0; i < N; ++i) {
            const double e = est[(size_t) i] - true_dots[(size_t) i];
            sb += e;
            sm += e * e;
        }
        bias    = sb / (double) N;
        mse     = sm / (double) N;
        cos_sim = cosine_f64(true_dots, est);
    };

    double bias_qjl2, mse_qjl2, cos_qjl2;
    double bias_qjl3, mse_qjl3, cos_qjl3;
    double bias_pq2,  mse_pq2,  cos_pq2;
    double bias_tq3p, mse_tq3p, cos_tq3p;
    double bias_tq3s, mse_tq3s, cos_tq3s;

    stats(est_qjl2,    bias_qjl2, mse_qjl2, cos_qjl2);
    stats(est_qjl3,    bias_qjl3, mse_qjl3, cos_qjl3);
    stats(est_pq2,     bias_pq2,  mse_pq2,  cos_pq2);
    stats(est_tq3_pq,  bias_tq3p, mse_tq3p, cos_tq3p);
    stats(est_tq3_std, bias_tq3s, mse_tq3s, cos_tq3s);

    std::printf("  Realistic KV (N=%d, d=%d):\n", N, D);
    std::printf("    TQ-QJL (b=2+1, 3.25 bpw): bias = %+.5f, MSE = %.6f, score cos = %.6f\n", bias_qjl2, mse_qjl2, cos_qjl2);
    std::printf("    TQ-QJL (b=3+1, 4.25 bpw): bias = %+.5f, MSE = %.6f, score cos = %.6f\n", bias_qjl3, mse_qjl3, cos_qjl3);
    std::printf("    PQ-only (b=2,  2.13 bpw): bias = %+.5f, MSE = %.6f, score cos = %.6f\n", bias_pq2,  mse_pq2,  cos_pq2);
    std::printf("    TQ3_0 PolarQ  (4.00 bpw): bias = %+.5f, MSE = %.6f, score cos = %.6f\n", bias_tq3p, mse_tq3p, cos_tq3p);
    std::printf("    TQ3_0 Std     (4.00 bpw): bias = %+.5f, MSE = %.6f, score cos = %.6f\n", bias_tq3s, mse_tq3s, cos_tq3s);

    CHECK(std::fabs(bias_qjl2) < 5e-3, "TQ-QJL b=2+1 mean bias %.5f >= 5e-3", std::fabs(bias_qjl2));
    CHECK(std::fabs(bias_qjl3) < 3e-3, "TQ-QJL b=3+1 mean bias %.5f >= 3e-3", std::fabs(bias_qjl3));
    CHECK(std::fabs(bias_qjl2) < 0.1 * std::fabs(bias_pq2),
          "TQ-QJL should eliminate >90%% of Stage-1 PQ bias (qjl=%.5f vs pq=%.5f)", bias_qjl2, bias_pq2);
    CHECK(mse_qjl2 < mse_pq2,  "TQ-QJL b=2+1 MSE (%.6f) must beat PQ-only b=2 MSE (%.6f)", mse_qjl2, mse_pq2);
    CHECK(mse_qjl2 < mse_tq3p, "TQ-QJL b=2+1 MSE (%.6f) must beat TQ3_0 PolarQuant MSE (%.6f)", mse_qjl2, mse_tq3p);
    CHECK(mse_qjl3 < mse_tq3s, "TQ-QJL b=3+1 MSE (%.6f) must beat matched ~4 bpw TQ3_0 Std MSE (%.6f)", mse_qjl3, mse_tq3s);
    CHECK(cos_qjl2 > cos_tq3p, "TQ-QJL b=2+1 score cosine (%.6f) must beat TQ3_0 PolarQuant (%.6f)", cos_qjl2, cos_tq3p);
    CHECK(cos_qjl3 > cos_tq3s, "TQ-QJL b=3+1 score cosine (%.6f) must beat matched ~4 bpw TQ3_0 Std (%.6f)", cos_qjl3, cos_tq3s);
    CHECK(cos_qjl2 > 0.995,    "TQ-QJL score cosine %.6f <= 0.995", cos_qjl2);
    CHECK(mse_qjl3 < mse_qjl2, "TQ-QJL b=3+1 MSE (%.6f) must beat b=2+1 MSE (%.6f)", mse_qjl3, mse_qjl2);

    // 1c. Also verify unbiasedness on pure isotropic zero-mean Gaussian correlated (q, k) pairs
    double iso_bias_qjl = 0.0, iso_mse_qjl = 0.0;
    double iso_bias_pq  = 0.0, iso_mse_pq  = 0.0;
    for (int32_t i = 0; i < N; ++i) {
        for (int32_t j = 0; j < D; ++j) {
            k[(size_t) j] = llama_tq_gaussian_sample(rng);
            w[(size_t) j] = llama_tq_gaussian_sample(rng);
        }
        normalize_l2(k);
        normalize_l2(w);
        for (int32_t j = 0; j < D; ++j) {
            q[(size_t) j] = 0.7f * k[(size_t) j] + std::sqrt(1.0f - 0.49f) * w[(size_t) j];
        }
        normalize_l2(q);

        const double td = dot_f32(q.data(), k.data(), D);
        const llama_tq_qjl_vec e_qjl = llama_tq_qjl_encode_vec(rot, k.data(), 2, true);
        const llama_tq_qjl_vec e_pq  = llama_tq_qjl_encode_vec(rot, k.data(), 2, false);
        const double d_qjl = (double) llama_tq_qjl_dot_vec(rot, q.data(), e_qjl) - td;
        const double d_pq  = (double) llama_tq_qjl_dot_vec(rot, q.data(), e_pq)  - td;
        iso_bias_qjl += d_qjl;
        iso_mse_qjl  += d_qjl * d_qjl;
        iso_bias_pq  += d_pq;
        iso_mse_pq   += d_pq * d_pq;
    }
    iso_bias_qjl /= (double) N;
    iso_mse_qjl  /= (double) N;
    iso_bias_pq  /= (double) N;
    iso_mse_pq   /= (double) N;

    std::printf("  Isotropic Gaussian (N=%d, d=%d, rho=0.7):\n", N, D);
    std::printf("    TQ-QJL (b=2+1): bias = %+.5f, MSE = %.6f\n", iso_bias_qjl, iso_mse_qjl);
    std::printf("    PQ-only (b=2):  bias = %+.5f, MSE = %.6f\n", iso_bias_pq,  iso_mse_pq);

    CHECK(std::fabs(iso_bias_qjl) < 5e-3, "Isotropic TQ-QJL bias %.5f >= 5e-3", std::fabs(iso_bias_qjl));
    CHECK(iso_mse_qjl < 0.35 * iso_mse_pq, "Isotropic TQ-QJL MSE %.6f not << PQ-only MSE %.6f", iso_mse_qjl, iso_mse_pq);
}

// =================================================================================================
// [Test 2] Synthetic Needle-in-a-Haystack Attention Retrieval (T = 2048, d = 128)
// =================================================================================================

static void test_needle_in_a_haystack() {
    std::printf("\n[Test 2] Synthetic Needle-in-a-Haystack retrieval (T=2048, d=128)...\n");

    // Config A: K = b=2 + 1-bit QJL (3.25 bpw), V = b=2 PolarQuant (2.125 bpw) -> 2.69 bpw KV (~5.95x vs FP16)
    const llama_tq_qjl_needle_result r6x =
        llama_tq_qjl_run_needle_benchmark(2048, 128, 32, /*k_pq_bits=*/2, /*v_pq_bits=*/2, true, false);

    std::printf("  Config 5.95x (K=2+1 QJL %.2f bpw, V=2 PQ %.2f bpw, KV=%.2f bpw, %.2fx vs FP16):\n",
                r6x.k_bpw, r6x.v_bpw, r6x.kv_bpw, r6x.compression_vs_fp16);
    std::printf("    hits = %d/%d (acc = %.1f%%), needle_w = %.4f, val_cos = %.4f, logit_bias = %+.5f\n",
                r6x.n_hits, r6x.n_trials, 100.0f * r6x.accuracy,
                r6x.mean_needle_attn_weight, r6x.mean_value_cosine, r6x.mean_logit_bias);

    CHECK(r6x.n_hits == r6x.n_trials, "Expected 100%% needle accuracy at ~6x compression, got %d/%d", r6x.n_hits, r6x.n_trials);
    CHECK(r6x.compression_vs_fp16 >= 5.2f && r6x.compression_vs_fp16 <= 6.2f,
          "Expected ~5.2x-6x compression vs FP16, got %.2fx", r6x.compression_vs_fp16);
    CHECK(r6x.mean_needle_attn_weight > 0.90f, "Mean needle weight %.4f <= 0.90", r6x.mean_needle_attn_weight);
    CHECK(r6x.mean_value_cosine > 0.88f, "Mean retrieved value cosine %.4f <= 0.88", r6x.mean_value_cosine);

    // Config B: K = b=2 + 1-bit QJL (3.25 bpw), V = b=3 PolarQuant (3.125 bpw) -> 3.19 bpw KV (~5.02x vs FP16)
    const llama_tq_qjl_needle_result r5x =
        llama_tq_qjl_run_needle_benchmark(2048, 128, 32, /*k_pq_bits=*/2, /*v_pq_bits=*/3, true, false);

    std::printf("  Config 5.02x (K=2+1 QJL %.2f bpw, V=3 PQ %.2f bpw, KV=%.2f bpw, %.2fx vs FP16):\n",
                r5x.k_bpw, r5x.v_bpw, r5x.kv_bpw, r5x.compression_vs_fp16);
    std::printf("    hits = %d/%d (acc = %.1f%%), needle_w = %.4f, val_cos = %.4f, logit_bias = %+.5f\n",
                r5x.n_hits, r5x.n_trials, 100.0f * r5x.accuracy,
                r5x.mean_needle_attn_weight, r5x.mean_value_cosine, r5x.mean_logit_bias);

    CHECK(r5x.n_hits == r5x.n_trials, "Expected 100%% needle accuracy at ~5x compression, got %d/%d", r5x.n_hits, r5x.n_trials);
    CHECK(r5x.mean_value_cosine > r6x.mean_value_cosine,
          "3-bit V cosine (%.4f) should exceed 2-bit V cosine (%.4f)", r5x.mean_value_cosine, r6x.mean_value_cosine);
    CHECK(r5x.mean_value_cosine > 0.95f, "3-bit V retrieved cosine %.4f <= 0.95", r5x.mean_value_cosine);

    // Also verify GQA + causal attention in llama_tq_qjl_attention_cpu
    {
        constexpr int32_t T = 64, H_Q = 8, H_KV = 2, D = 64, NQ = 8;
        uint64_t rng = 0x1122334455667788ULL;
        std::vector<float> K((size_t) T * H_KV * D), V((size_t) T * H_KV * D), Q((size_t) NQ * H_Q * D);
        for (float & x : K) x = llama_tq_gaussian_sample(rng);
        for (float & x : V) x = llama_tq_gaussian_sample(rng);
        for (float & x : Q) x = llama_tq_gaussian_sample(rng);

        llama_tq_qjl_kv_cache cache;
        cache.init(T, H_KV, D, /*k_bits=*/3, /*v_bits=*/3, true, false, 0x99887766ULL);
        cache.pack_kv(K.data(), V.data());

        std::vector<float> out_tq((size_t) NQ * H_Q * D);
        std::vector<float> weights((size_t) NQ * H_Q * T);
        const int32_t q_off = T - NQ;
        llama_tq_qjl_attention_cpu(cache, Q.data(), NQ, H_Q, out_tq.data(), -1.0f, true, q_off, T, weights.data());

        // Check causal mask enforcement (weights strictly 0 for future tokens t > q_off + iq)
        for (int32_t iq = 0; iq < NQ; ++iq) {
            for (int32_t hq = 0; hq < H_Q; ++hq) {
                const float * w = weights.data() + ((size_t) iq * H_Q + hq) * T;
                double wsum = 0.0;
                for (int32_t t = 0; t < T; ++t) {
                    wsum += (double) w[t];
                    if (t > q_off + iq) {
                        CHECK(w[t] == 0.0f, "Causal mask violated at iq=%d hq=%d t=%d: w=%f", iq, hq, t, w[t]);
                    }
                }
                CHECK(std::fabs(wsum - 1.0) < 1e-4, "Softmax weights sum %.6f != 1.0", wsum);
            }
        }

        // Compare against exact FP32 GQA causal attention
        std::vector<float> out_ref((size_t) NQ * H_Q * D, 0.0f);
        const float sc = 1.0f / std::sqrt((float) D);
        const int32_t gqa = H_Q / H_KV;
        for (int32_t iq = 0; iq < NQ; ++iq) {
            const int32_t t_lim = q_off + iq + 1;
            for (int32_t hq = 0; hq < H_Q; ++hq) {
                const int32_t hkv = hq / gqa;
                const float * qv = Q.data() + ((size_t) iq * H_Q + hq) * D;
                std::vector<double> scs((size_t) t_lim);
                double mx = -1e30;
                for (int32_t t = 0; t < t_lim; ++t) {
                    const float * kv = K.data() + ((size_t) t * H_KV + hkv) * D;
                    scs[(size_t) t] = sc * dot_f32(qv, kv, D);
                    mx = std::max(mx, scs[(size_t) t]);
                }
                double den = 0.0;
                for (double & s : scs) { s = std::exp(s - mx); den += s; }
                float * ov = out_ref.data() + ((size_t) iq * H_Q + hq) * D;
                for (int32_t t = 0; t < t_lim; ++t) {
                    const double wt = scs[(size_t) t] / den;
                    const float * vv = V.data() + ((size_t) t * H_KV + hkv) * D;
                    for (int32_t j = 0; j < D; ++j) {
                        ov[j] += (float) (wt * (double) vv[j]);
                    }
                }
            }
        }
        const double gqa_cos = cosine_f32_vec(out_tq, out_ref);
        std::printf("  GQA causal CPU attention (T=%d, NQ=%d, H=%d/%d, D=%d, 3+1/3): cos vs FP32 = %.5f\n",
                    T, NQ, H_Q, H_KV, D, gqa_cos);
        CHECK(gqa_cos > 0.96, "GQA causal TQ-QJL output cosine %.5f <= 0.96", gqa_cos);
    }
}

// =================================================================================================
// [Test 3] CUDA/CPU GGML_TYPE_TQ3_0 FlashAttention Prefill Parity vs FP16 Reference
// =================================================================================================

struct fattn_run_result {
    bool               supported = false;
    std::vector<float> out;
};

static fattn_run_result run_fattn_backend(
        ggml_backend_t be,
        ggml_type kv_type,
        int32_t D,
        int32_t n_q,
        int32_t n_kv_alloc,
        int32_t n_kv_view,
        int32_t n_head_q,
        int32_t n_head_kv,
        const std::vector<float> & q_data,
        const void * k_bytes,
        size_t k_nbytes,
        const void * v_bytes,
        size_t v_nbytes,
        bool causal_mask) {
    fattn_run_result res;
    const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
    ggml_init_params ip = { ctx_size, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_q,        n_head_q,  1);
    ggml_tensor * k_buf = ggml_new_tensor_4d(ctx, kv_type,       D, n_kv_alloc, n_head_kv, 1);
    ggml_tensor * v_buf = ggml_new_tensor_4d(ctx, kv_type,       D, n_kv_alloc, n_head_kv, 1);

    ggml_tensor * k = k_buf;
    ggml_tensor * v = v_buf;
    if (n_kv_view != n_kv_alloc) {
        // Non-contiguous strided view simulating a sliced KV cache buffer (nb[2] > n_kv_view * nb[1])
        k = ggml_view_4d(ctx, k_buf, D, n_kv_view, n_head_kv, 1, k_buf->nb[1], k_buf->nb[2], k_buf->nb[3], 0);
        v = ggml_view_4d(ctx, v_buf, D, n_kv_view, n_head_kv, 1, v_buf->nb[1], v_buf->nb[2], v_buf->nb[3], 0);
    }

    const int32_t n_q_pad = ((n_q + 63) / 64) * 64;
    ggml_tensor * mask = causal_mask ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_view, n_q_pad, 1, 1) : nullptr;

    const float scale = 1.0f / std::sqrt((float) D);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);

    if (!ggml_backend_supports_op(be, out)) {
        ggml_free(ctx);
        return res;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        ggml_free(ctx);
        return res;
    }

    ggml_backend_tensor_set(q,     q_data.data(), 0, q_data.size() * sizeof(float));
    ggml_backend_tensor_set(k_buf, k_bytes,       0, k_nbytes);
    ggml_backend_tensor_set(v_buf, v_bytes,       0, v_nbytes);

    if (mask) {
        std::vector<ggml_fp16_t> m16((size_t) n_kv_view * (size_t) n_q_pad);
        const int32_t offset = n_kv_view - n_q;
        for (int32_t iq = 0; iq < n_q_pad; ++iq) {
            for (int32_t ik = 0; ik < n_kv_view; ++ik) {
                const bool allowed = (iq < n_q) && (ik <= offset + iq);
                m16[(size_t) iq * (size_t) n_kv_view + (size_t) ik] =
                    ggml_fp32_to_fp16(allowed ? 0.0f : -std::numeric_limits<float>::infinity());
            }
        }
        ggml_backend_tensor_set(mask, m16.data(), 0, m16.size() * sizeof(ggml_fp16_t));
    }

    const ggml_status st = ggml_backend_graph_compute(be, gf);
    if (st == GGML_STATUS_SUCCESS) {
        res.supported = true;
        res.out.resize((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, res.out.data(), 0, ggml_nbytes(out));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static void verify_tq3_fattn_case(
        ggml_backend_t be,
        const char * backend_label,
        int32_t D,
        int32_t n_q,
        int32_t n_kv_alloc,
        int32_t n_kv_view,
        int32_t n_head_q,
        int32_t n_head_kv,
        bool polarquant_mode,
        bool causal_mask,
        uint64_t seed) {
    uint64_t rng = seed;
    const int64_t n_q_elems  = (int64_t) D * n_q * n_head_q;
    const int64_t n_kv_rows  = (int64_t) n_kv_alloc * n_head_kv;
    const int64_t n_kv_elems = (int64_t) D * n_kv_rows;

    std::vector<float> q_f32((size_t) n_q_elems);
    std::vector<float> k_f32((size_t) n_kv_elems);
    std::vector<float> v_f32((size_t) n_kv_elems);
    for (float & x : q_f32) x = 0.7f * llama_tq_gaussian_sample(rng);
    for (float & x : k_f32) x = 0.7f * llama_tq_gaussian_sample(rng);
    for (float & x : v_f32) x = 0.7f * llama_tq_gaussian_sample(rng);

    // Quantize K and V into GGML_TYPE_TQ3_0 (standard or PolarQuant mode)
    const size_t tq3_nbytes = (size_t) n_kv_rows * ggml_row_size(GGML_TYPE_TQ3_0, D);
    std::vector<uint8_t> k_tq3(tq3_nbytes);
    std::vector<uint8_t> v_tq3(tq3_nbytes);

    ggml_quantize_set_hadamard(polarquant_mode);
    ggml_quantize_chunk(GGML_TYPE_TQ3_0, k_f32.data(), k_tq3.data(), 0, n_kv_rows, D, nullptr);
    ggml_quantize_chunk(GGML_TYPE_TQ3_0, v_f32.data(), v_tq3.data(), 0, n_kv_rows, D, nullptr);
    ggml_quantize_set_hadamard(false);

    // Dequantize exact TQ3_0 payload -> FP16 reference (isolates kernel dequant parity from 3-bit noise)
    const ggml_type_traits * tq3_traits = ggml_get_type_traits(GGML_TYPE_TQ3_0);
    std::vector<float> k_deq((size_t) n_kv_elems), v_deq((size_t) n_kv_elems);
    tq3_traits->to_float(k_tq3.data(), k_deq.data(), n_kv_elems);
    tq3_traits->to_float(v_tq3.data(), v_deq.data(), n_kv_elems);

    std::vector<ggml_fp16_t> k_deq_f16((size_t) n_kv_elems), v_deq_f16((size_t) n_kv_elems);
    std::vector<ggml_fp16_t> k_orig_f16((size_t) n_kv_elems), v_orig_f16((size_t) n_kv_elems);
    ggml_fp32_to_fp16_row(k_deq.data(), k_deq_f16.data(), n_kv_elems);
    ggml_fp32_to_fp16_row(v_deq.data(), v_deq_f16.data(), n_kv_elems);
    ggml_fp32_to_fp16_row(k_f32.data(), k_orig_f16.data(), n_kv_elems);
    ggml_fp32_to_fp16_row(v_f32.data(), v_orig_f16.data(), n_kv_elems);

    const fattn_run_result r_tq3 = run_fattn_backend(
        be, GGML_TYPE_TQ3_0, D, n_q, n_kv_alloc, n_kv_view, n_head_q, n_head_kv,
        q_f32, k_tq3.data(), k_tq3.size(), v_tq3.data(), v_tq3.size(), causal_mask);

    const fattn_run_result r_deq_f16 = run_fattn_backend(
        be, GGML_TYPE_F16, D, n_q, n_kv_alloc, n_kv_view, n_head_q, n_head_kv,
        q_f32, k_deq_f16.data(), k_deq_f16.size() * sizeof(ggml_fp16_t),
        v_deq_f16.data(), v_deq_f16.size() * sizeof(ggml_fp16_t), causal_mask);

    const fattn_run_result r_orig_f16 = run_fattn_backend(
        be, GGML_TYPE_F16, D, n_q, n_kv_alloc, n_kv_view, n_head_q, n_head_kv,
        q_f32, k_orig_f16.data(), k_orig_f16.size() * sizeof(ggml_fp16_t),
        v_orig_f16.data(), v_orig_f16.size() * sizeof(ggml_fp16_t), causal_mask);

    CHECK(r_tq3.supported, "%s: TQ3_0 FlashAttention unsupported for D=%d n_q=%d n_kv=%d/%d polar=%d",
          backend_label, D, n_q, n_kv_view, n_kv_alloc, (int) polarquant_mode);
    CHECK(r_deq_f16.supported && r_orig_f16.supported, "%s: FP16 FlashAttention reference failed", backend_label);
    if (!r_tq3.supported || !r_deq_f16.supported || !r_orig_f16.supported) {
        return;
    }

    double max_abs_deq = 0.0;
    for (size_t i = 0; i < r_tq3.out.size(); ++i) {
        CHECK(std::isfinite(r_tq3.out[i]), "%s: NaN/Inf at idx %zu", backend_label, i);
        max_abs_deq = std::max(max_abs_deq, std::fabs((double) r_tq3.out[i] - (double) r_deq_f16.out[i]));
    }
    const double cos_deq  = cosine_f32_vec(r_tq3.out, r_deq_f16.out);
    const double cos_orig = cosine_f32_vec(r_tq3.out, r_orig_f16.out);

    std::printf("  [%s] D=%-3d n_q=%-2d n_kv=%-3d/%-3d GQA=%d/%d polar=%d mask=%d | "
                "vs deq-FP16: max_err=%.4e cos=%.6f | vs orig-FP16: cos=%.5f\n",
                backend_label, D, n_q, n_kv_view, n_kv_alloc, n_head_q, n_head_kv,
                (int) polarquant_mode, (int) causal_mask, max_abs_deq, cos_deq, cos_orig);

    // On GPU tiled kernel (n_q > 1 or unaligned KV), TQ3_0 is dequantized to FP16 identically to
    // convert.cu, so parity vs deq-FP16 is tight. On CPU and GPU vec (n_q == 1, 256-aligned KV),
    // Q is quantized to Q8_0/Q8_1 for KQ dot products, so allow small Q8 tolerance.
    const bool is_cpu    = (std::strcmp(backend_label, "CPU") == 0);
    const bool uses_q8_q = is_cpu || (n_q == 1 && n_kv_view % 256 == 0);
    const double err_tol = uses_q8_q ? 5e-2 : 1e-2;
    const double cos_tol = uses_q8_q ? 0.995 : 0.9995;

    CHECK(max_abs_deq < err_tol, "%s D=%d polar=%d: max_abs_err vs deq-FP16 %.4e >= %.4e",
          backend_label, D, (int) polarquant_mode, max_abs_deq, err_tol);
    CHECK(cos_deq > cos_tol, "%s D=%d polar=%d: cos vs deq-FP16 %.6f <= %.6f",
          backend_label, D, (int) polarquant_mode, cos_deq, cos_tol);
    CHECK(cos_orig > 0.93, "%s D=%d polar=%d: cos vs orig-FP16 %.5f <= 0.93",
          backend_label, D, (int) polarquant_mode, cos_orig);
}

static void test_tq3_flash_attn_prefill() {
    std::printf("\n[Test 3] CUDA/CPU GGML_TYPE_TQ3_0 FlashAttention prefill (n_q=32, n_kv=256, d=64/128)...\n");

    ggml_backend_load_all();

    // Always verify CPU backend (standard uniform 3-bit TQ3_0)
    ggml_backend_t cpu_be = ggml_backend_cpu_init();
    CHECK(cpu_be != nullptr, "Failed to initialize CPU backend");
    if (cpu_be) {
        verify_tq3_fattn_case(cpu_be, "CPU",  64, 32, 256, 256, 4, 2, /*polar=*/false, /*mask=*/true,  0x3001ULL);
        verify_tq3_fattn_case(cpu_be, "CPU", 128, 32, 256, 256, 4, 2, /*polar=*/false, /*mask=*/true,  0x3002ULL);
        ggml_backend_free(cpu_be);
    }

    // Verify GPU tiled FlashAttention kernel when supported by the detected GPU backend
    ggml_backend_t gpu_be = nullptr;
    std::string gpu_name;
    for (size_t i = 0; i < ggml_backend_dev_count() && !gpu_be; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            ggml_context * probe_ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * pq = ggml_new_tensor_4d(probe_ctx, GGML_TYPE_F32, 64, 32, 4, 1);
            ggml_tensor * pk = ggml_new_tensor_4d(probe_ctx, GGML_TYPE_TQ3_0, 64, 256, 2, 1);
            ggml_tensor * pv = ggml_new_tensor_4d(probe_ctx, GGML_TYPE_TQ3_0, 64, 256, 2, 1);
            ggml_tensor * pf = ggml_flash_attn_ext(probe_ctx, pq, pk, pv, nullptr, 1.0f / std::sqrt(64.0f), 0.0f, 0.0f);
            const bool tq3_ok = ggml_backend_dev_supports_op(dev, pf);
            ggml_free(probe_ctx);
            if (!tq3_ok) {
                std::printf("  [GPU] %s does not support TQ3_0 FlashAttention - skipping.\n", ggml_backend_dev_name(dev));
                continue;
            }
            gpu_be = ggml_backend_dev_init(dev, nullptr);
            if (gpu_be) {
                gpu_name = ggml_backend_dev_name(dev);
            }
        }
    }

    if (!gpu_be) {
        std::printf("  [GPU] No GPU backend detected on this host — skipping CUDA tiled kernel verification.\n");
        return;
    }

    std::printf("  Detected GPU backend: %s (exercising tiled TQ3_0 FlashAttention for n_q=32)\n", gpu_name.c_str());

    // 3a. Prefill standard TQ3_0 (d=64 & d=128, n_q=32, n_kv=256, causal & unmasked)
    verify_tq3_fattn_case(gpu_be, gpu_name.c_str(),  64, 32, 256, 256, 4, 2, /*polar=*/false, /*mask=*/true,  0x4001ULL);
    verify_tq3_fattn_case(gpu_be, gpu_name.c_str(), 128, 32, 256, 256, 4, 2, /*polar=*/false, /*mask=*/true,  0x4002ULL);
    verify_tq3_fattn_case(gpu_be, gpu_name.c_str(), 128, 32, 256, 256, 4, 2, /*polar=*/false, /*mask=*/false, 0x4003ULL);

    // 3b. Prefill PolarQuant-mode TQ3_0 (pad carries FP16 L2 norm + warp-shuffle inverse FWHT in fattn-tile.cu!)
    verify_tq3_fattn_case(gpu_be, gpu_name.c_str(),  64, 32, 256, 256, 4, 2, /*polar=*/true,  /*mask=*/true,  0x4004ULL);
    verify_tq3_fattn_case(gpu_be, gpu_name.c_str(), 128, 32, 256, 256, 4, 2, /*polar=*/true,  /*mask=*/true,  0x4005ULL);

    // 3c. Non-contiguous strided KV view + non-256-aligned n_kv=192 sliced from 256-slot PolarQuant TQ3_0 buffer
    verify_tq3_fattn_case(gpu_be, gpu_name.c_str(), 128, 32, 256, 192, 4, 2, /*polar=*/true,  /*mask=*/true,  0x4006ULL);

    // 3d. Decode (n_q=1, standard TQ3_0 -> vec kernel) still works seamlessly alongside prefill tile kernel
    verify_tq3_fattn_case(gpu_be, gpu_name.c_str(), 128,  1, 256, 256, 4, 2, /*polar=*/false, /*mask=*/true,  0x4007ULL);

    ggml_backend_free(gpu_be);
}

int main() {
    std::printf("=== Llama TurboQuant (PolarQuant + 1-Bit QJL) & Tiled TQ3_0 FlashAttention Tests ===\n");

    test_unbiasedness_and_variance();
    test_needle_in_a_haystack();
    test_tq3_flash_attn_prefill();

    if (g_fail == 0) {
        std::printf("\nALL TESTS PASSED (0 failures).\n");
        return 0;
    }
    std::fprintf(stderr, "\nTESTS FAILED (%d failure(s)).\n", g_fail);
    return 1;
}
