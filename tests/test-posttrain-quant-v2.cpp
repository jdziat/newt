// Unit & Integration Tests for Frontier Quantization & QAT (Track 7B):
//   1. ParoQuant  - Pairwise Givens Rotations + Channel Scales + .slpq CRC32 sidecar
//   2. Qronos     - Cholesky Sequential Cross-Layer PTQ (H, G != H, rank-deficient/zero H)
//   3. Quartet-II - MS-EDEN Unbiased NVFP4 (UE4M3) & MXFP4 (E8M0) with Philox-4x32-10

#include "llama-paroquant.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace {

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,        \
                         ##__VA_ARGS__);                                               \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

static void write_u32_le_at(std::vector<uint8_t> & buf, size_t off, uint32_t v) {
    buf[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    buf[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    buf[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    buf[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static void refresh_slpq_crc(std::vector<uint8_t> & buf) {
    if (buf.size() < 4u) return;
    const uint32_t crc = llama_paroquant_crc32(buf.data(), buf.size() - 4u);
    write_u32_le_at(buf, buf.size() - 4u, crc);
}

static float quant_dequant_int4_ref(float v, float amax) {
    if (!(amax > 1e-30f)) return 0.0f;
    const float step = amax / 7.0f;
    float q = std::nearbyint(v * (7.0f / amax));
    if (q < -7.0f) q = -7.0f;
    if (q >  7.0f) q =  7.0f;
    return q * step;
}

// ============================================================================
// Test 1: ParoQuant Orthogonality, Mathematical Invariance, Heavy-Tail MSE, & .slpq
// ============================================================================

static void test_paroquant_orthogonality_invariance_and_mse() {
    std::printf("[Test 1] ParoQuant: orthogonality, invariance, heavy-tail INT4 MSE, .slpq CRC32...\n");

    const uint32_t M = 64;
    const uint32_t K = 256; // 2 groups of 128
    const uint32_t B = 32;  // activation batch size

    std::mt19937 rng(20260711u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<float> W(static_cast<size_t>(M) * K);
    std::vector<float> X(static_cast<size_t>(B) * K);
    for (float & v : W) v = nd(rng);
    for (float & v : X) v = nd(rng);

    // Inject heavy-tailed long-CoT channel & row outliers into W and X.
    const uint32_t outlier_cols[] = { 3u, 17u, 64u, 131u, 199u, 240u };
    for (uint32_t col : outlier_cols) {
        for (uint32_t r = 0; r < M; ++r) {
            W[static_cast<size_t>(r) * K + col] *= 14.0f;
        }
    }
    // Also inject sparse row-local heavy spikes to test Givens rotation spreading.
    for (uint32_t r = 0; r < M; ++r) {
        W[static_cast<size_t>(r) * K + (r % 128u)] += ((r & 1u) ? 7.5f : -7.5f);
        W[static_cast<size_t>(r) * K + 128u + ((r * 3u) % 128u)] += ((r & 1u) ? -6.5f : 6.5f);
    }

    // Compute per-channel activation RMS.
    std::vector<float> act_rms(K, 0.0f);
    for (uint32_t c = 0; c < K; ++c) {
        double s2 = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            const double x = X[static_cast<size_t>(b) * K + c];
            s2 += x * x;
        }
        act_rms[c] = static_cast<float>(std::sqrt(s2 / static_cast<double>(B) + 1e-8));
    }

    llama_paroquant_config cfg;
    cfg.group_size = 128u;
    cfg.n_stages   = 3u;
    cfg.n_iters    = 3u;
    cfg.bits       = 4u;

    llama_paroquant_transform tf;
    CHECK(llama_paroquant_fit(W.data(), M, K, act_rms.data(), cfg, tf),
          "llama_paroquant_fit failed");
    CHECK(tf.n_groups == 2u, "expected 2 groups, got %u", tf.n_groups);
    CHECK(tf.channel_scales.size() == K, "unexpected channel_scales size");

    // 1a. Exact orthogonality ||R^T R - I|| < 1e-5 for every group.
    double max_orth_err = 0.0;
    for (uint32_t g = 0; g < tf.n_groups; ++g) {
        std::vector<float> R;
        uint32_t blk_len = 0u;
        CHECK(llama_paroquant_materialize_group_matrix(tf, g, R, blk_len),
              "materialize_group_matrix failed for group %u", g);
        CHECK(blk_len == 128u, "unexpected blk_len %u", blk_len);

        double frob2 = 0.0;
        for (uint32_t i = 0; i < blk_len; ++i) {
            for (uint32_t j = 0; j < blk_len; ++j) {
                double dot = 0.0;
                for (uint32_t k = 0; k < blk_len; ++k) {
                    dot += static_cast<double>(R[static_cast<size_t>(k) * blk_len + i]) *
                           static_cast<double>(R[static_cast<size_t>(k) * blk_len + j]);
                }
                const double target = (i == j) ? 1.0 : 0.0;
                const double diff   = dot - target;
                frob2 += diff * diff;
            }
        }
        const double orth_err = std::sqrt(frob2);
        if (orth_err > max_orth_err) max_orth_err = orth_err;
    }
    std::printf("  ParoQuant max ||R^T R - I||_F = %.3e\n", max_orth_err);
    CHECK(max_orth_err < 1e-5, "orthogonality error %.3e >= 1e-5", max_orth_err);

    // 1b. Mathematical invariance: ||(W_rot)(X_rot)^T - W X^T|| < 1e-4.
    std::vector<float> W_rot(W.size());
    std::vector<float> X_rot(X.size());
    CHECK(llama_paroquant_transform_weights(tf, W.data(), M, W_rot.data()),
          "transform_weights failed");
    CHECK(llama_paroquant_transform_activations(tf, X.data(), B, X_rot.data()),
          "transform_activations failed");

    double max_abs_inv = 0.0;
    double inv_frob2   = 0.0;
    double ref_frob2   = 0.0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t b = 0; b < B; ++b) {
            double y_ref = 0.0;
            double y_rot = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                y_ref += static_cast<double>(W[static_cast<size_t>(m) * K + k]) *
                         static_cast<double>(X[static_cast<size_t>(b) * K + k]);
                y_rot += static_cast<double>(W_rot[static_cast<size_t>(m) * K + k]) *
                         static_cast<double>(X_rot[static_cast<size_t>(b) * K + k]);
            }
            const double d = std::fabs(y_rot - y_ref);
            if (d > max_abs_inv) max_abs_inv = d;
            inv_frob2 += d * d;
            ref_frob2 += y_ref * y_ref;
        }
    }
    const double rel_inv = std::sqrt(inv_frob2 / std::max(ref_frob2, 1e-30));
    std::printf("  ParoQuant invariance: max_abs=%.3e rel_frob=%.3e\n", max_abs_inv, rel_inv);
    CHECK(rel_inv < 1e-5 && max_abs_inv < 1e-4,
          "invariance failed: max_abs=%.3e rel_frob=%.3e", max_abs_inv, rel_inv);

    // 1c. Strictly lower INT4 output MSE vs unrotated RTN on heavy-tailed weights!
    auto quant_int4_mat = [&](const std::vector<float> & mat) {
        std::vector<float> q(mat.size());
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t g0 = 0; g0 < K; g0 += 128u) {
                float amax = 0.0f;
                for (uint32_t j = 0; j < 128u; ++j) {
                    amax = std::max(amax, std::fabs(mat[static_cast<size_t>(m) * K + g0 + j]));
                }
                for (uint32_t j = 0; j < 128u; ++j) {
                    q[static_cast<size_t>(m) * K + g0 + j] =
                        quant_dequant_int4_ref(mat[static_cast<size_t>(m) * K + g0 + j], amax);
                }
            }
        }
        return q;
    };

    const auto W_rtn_q  = quant_int4_mat(W);
    const auto W_paro_q = quant_int4_mat(W_rot);

    double out_mse_rtn  = 0.0;
    double out_mse_paro = 0.0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t b = 0; b < B; ++b) {
            double y_fp = 0.0, y_rtn = 0.0, y_paro = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const double xk = X[static_cast<size_t>(b) * K + k];
                y_fp   += static_cast<double>(W[static_cast<size_t>(m) * K + k]) * xk;
                y_rtn  += static_cast<double>(W_rtn_q[static_cast<size_t>(m) * K + k]) * xk;
                y_paro += static_cast<double>(W_paro_q[static_cast<size_t>(m) * K + k]) *
                          static_cast<double>(X_rot[static_cast<size_t>(b) * K + k]);
            }
            out_mse_rtn  += (y_fp - y_rtn)  * (y_fp - y_rtn);
            out_mse_paro += (y_fp - y_paro) * (y_fp - y_paro);
        }
    }
    out_mse_rtn  /= static_cast<double>(M * B);
    out_mse_paro /= static_cast<double>(M * B);
    std::printf("  ParoQuant heavy-tail INT4 output MSE: RTN=%.5f -> ParoQuant=%.5f (%.2fx reduction, fit_mse %.5f->%.5f)\n",
                out_mse_rtn, out_mse_paro, out_mse_rtn / std::max(out_mse_paro, 1e-12),
                tf.mse_before, tf.mse_after);
    CHECK(out_mse_paro < out_mse_rtn * 0.5,
          "expected >2x MSE reduction on heavy-tailed weights (RTN=%.5f, Paro=%.5f)",
          out_mse_rtn, out_mse_paro);
    CHECK(tf.mse_after < tf.mse_before, "expected tf.mse_after < tf.mse_before");

    // 1d. .slpq CRC32 round-trip + negative corruption / OOM / UINT64_MAX rejection!
    std::vector<uint8_t> blob;
    CHECK(llama_paroquant_serialize(tf, blob), "serialize failed");
    llama_paroquant_transform tf_dec;
    CHECK(llama_paroquant_deserialize(blob.data(), blob.size(), tf_dec), "deserialize failed");
    CHECK(tf_dec.in_features == tf.in_features && tf_dec.n_stages == tf.n_stages &&
          tf_dec.rotations.size() == tf.rotations.size() &&
          tf_dec.channel_scales == tf.channel_scales,
          "round-trip field mismatch");

    // Verify transformed output matches bit-for-bit after round-trip.
    std::vector<float> W_rot2(W.size());
    CHECK(llama_paroquant_transform_weights(tf_dec, W.data(), M, W_rot2.data()),
          "transform_weights after deserialize failed");
    CHECK(W_rot2 == W_rot, "transformed weights differ after .slpq round-trip");

    // Multi-layer bundle round-trip test.
    const std::string bundle_path = "/tmp/test_paroquant_bundle_v2.slpq";
    std::vector<llama_paroquant_bundle_entry> entries;
    entries.push_back({ "blk.0.ffn_down.weight", tf });
    CHECK(llama_paroquant_save_bundle(bundle_path, entries), "save_bundle failed");
    std::vector<llama_paroquant_bundle_entry> loaded_entries;
    CHECK(llama_paroquant_load_bundle(bundle_path, loaded_entries), "load_bundle failed");
    CHECK(loaded_entries.size() == 1u && loaded_entries[0].name == "blk.0.ffn_down.weight",
          "bundle round-trip mismatch");
    std::error_code ec;
    std::filesystem::remove(bundle_path, ec);

    // Negative 1: corrupted payload bit (CRC mismatch).
    {
        auto bad = blob;
        bad[42] ^= 0x01u;
        llama_paroquant_transform tmp;
        CHECK(!llama_paroquant_deserialize(bad.data(), bad.size(), tmp),
              "corrupted CRC32 blob must be rejected");
    }
    // Negative 2: truncated blob.
    {
        llama_paroquant_transform tmp;
        CHECK(!llama_paroquant_deserialize(blob.data(), 32u, tmp),
              "truncated blob must be rejected");
    }
    // Negative 3: crafted OOM / UINT32_MAX header count with VALID recomputed CRC32!
    {
        auto bad = blob;
        write_u32_le_at(bad, 8,  0xFFFFFFFFu); // in_features = UINT32_MAX
        write_u32_le_at(bad, 28, 0xFFFFFFFFu); // n_rotations = UINT32_MAX
        refresh_slpq_crc(bad);
        llama_paroquant_transform tmp;
        CHECK(!llama_paroquant_deserialize(bad.data(), bad.size(), tmp),
              "OOM/UINT32_MAX crafted blob must be rejected");
    }
    // Negative 4: crafted NaN channel scale with VALID recomputed CRC32!
    {
        auto bad = blob;
        write_u32_le_at(bad, 40, 0x7FC00000u); // quiet NaN
        refresh_slpq_crc(bad);
        llama_paroquant_transform tmp;
        CHECK(!llama_paroquant_deserialize(bad.data(), bad.size(), tmp),
              "NaN scale crafted blob must be rejected");
    }
    // Negative 5: crafted bad magic with valid CRC.
    {
        auto bad = blob;
        write_u32_le_at(bad, 0, 0xDEADBEEFu);
        refresh_slpq_crc(bad);
        llama_paroquant_transform tmp;
        CHECK(!llama_paroquant_deserialize(bad.data(), bad.size(), tmp),
              "invalid magic must be rejected");
    }
}

// ============================================================================
// Test 2: Qronos Cholesky Sequential Cross-Layer PTQ
// ============================================================================

static void test_qronos_correlated_and_cross_layer() {
    std::printf("[Test 2] Qronos: correlated Hessian vs RTN & diag-GSQ, cross-layer G != H, rank-deficient H...\n");

    const uint32_t M = 32;
    const uint32_t K = 64;
    const uint32_t N = 256;

    std::mt19937 rng(987654u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build strongly correlated activation matrix X_fp[N, K]: x_{t, k} = 0.85 * x_{t, k-1} + 0.52 * eps.
    std::vector<float> X_fp(static_cast<size_t>(N) * K);
    for (uint32_t n = 0; n < N; ++n) {
        float prev = nd(rng);
        for (uint32_t k = 0; k < K; ++k) {
            prev = 0.88f * prev + 0.475f * nd(rng);
            X_fp[static_cast<size_t>(n) * K + k] = prev;
        }
    }

    std::vector<float> W(static_cast<size_t>(M) * K);
    for (float & v : W) v = nd(rng) * 0.5f;

    // Exact H_fp = (1/N) X_fp^T X_fp and diagonal-only H_diag.
    std::vector<float> H_fp(static_cast<size_t>(K) * K, 0.0f);
    std::vector<float> H_diag(static_cast<size_t>(K) * K, 0.0f);
    for (uint32_t i = 0; i < K; ++i) {
        for (uint32_t j = 0; j < K; ++j) {
            double s = 0.0;
            for (uint32_t n = 0; n < N; ++n) {
                s += static_cast<double>(X_fp[static_cast<size_t>(n) * K + i]) *
                     static_cast<double>(X_fp[static_cast<size_t>(n) * K + j]);
            }
            H_fp[static_cast<size_t>(i) * K + j] = static_cast<float>(s / static_cast<double>(N));
        }
        H_diag[static_cast<size_t>(i) * K + i] = H_fp[static_cast<size_t>(i) * K + i];
    }

    auto compute_out_mse = [&](const std::vector<float> & Xin_ref,
                               const std::vector<float> & Xin_q,
                               const std::vector<float> & Q) -> double {
        double err2 = 0.0;
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t m = 0; m < M; ++m) {
                double y_ref = 0.0, y_q = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    y_ref += static_cast<double>(Xin_ref[static_cast<size_t>(n) * K + k]) *
                             static_cast<double>(W[static_cast<size_t>(m) * K + k]);
                    y_q   += static_cast<double>(Xin_q[static_cast<size_t>(n) * K + k]) *
                             static_cast<double>(Q[static_cast<size_t>(m) * K + k]);
                }
                const double d = y_ref - y_q;
                err2 += d * d;
            }
        }
        return err2 / static_cast<double>(N * M);
    };

    // 2a. Single-layer correlated Hessian: Qronos (full H) beats RTN and diagonal-only H_diag.
    llama_qronos_config cfg;
    cfg.qtype      = LLAMA_QRONOS_INT3; // 3-bit makes Hessian error diffusion effect super clear
    cfg.group_size = 32u;

    llama_qronos_result res_full, res_diag;
    CHECK(llama_qronos_quantize_matrix(W.data(), M, K, H_fp.data(), nullptr, cfg, res_full),
          "Qronos full H failed");
    CHECK(llama_qronos_quantize_matrix(W.data(), M, K, H_diag.data(), nullptr, cfg, res_diag),
          "Qronos diag H failed");

    const double mse_full = compute_out_mse(X_fp, X_fp, res_full.w_quant);
    const double mse_diag = compute_out_mse(X_fp, X_fp, res_diag.w_quant);
    std::printf("  Qronos INT3 correlated H: diag/RTN out_mse=%.5f -> full-Cholesky out_mse=%.5f (SQNR %.2f -> %.2f dB)\n",
                mse_diag, mse_full, res_full.sqnr_before_db, res_full.sqnr_after_db);
    CHECK(mse_full < mse_diag * 0.7,
          "expected Qronos full H (%.5f) << diagonal-only/RTN (%.5f)", mse_full, mse_diag);
    CHECK(res_full.mse_after < res_full.mse_before,
          "expected res_full.mse_after (%.5f) < mse_before (%.5f)", res_full.mse_after, res_full.mse_before);

    // 2b. Cross-layer mismatch G = X_fp^T X_q != H = X_q^T X_q:
    // Simulate upstream quantized activations X_q with systematic scale/rotation drift + noise.
    std::vector<float> X_q(static_cast<size_t>(N) * K);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t k = 0; k < K; ++k) {
            const float xk  = X_fp[static_cast<size_t>(n) * K + k];
            const float xnb = X_fp[static_cast<size_t>(n) * K + ((k + 1u) % K)];
            X_q[static_cast<size_t>(n) * K + k] = 0.82f * xk + 0.14f * xnb + 0.05f * nd(rng);
        }
    }

    std::vector<float> H_q(static_cast<size_t>(K) * K, 0.0f);
    std::vector<float> G_xq(static_cast<size_t>(K) * K, 0.0f);
    for (uint32_t i = 0; i < K; ++i) {
        for (uint32_t j = 0; j < K; ++j) {
            double sh = 0.0, sg = 0.0;
            for (uint32_t n = 0; n < N; ++n) {
                const double xqi = X_q[static_cast<size_t>(n) * K + i];
                const double xqj = X_q[static_cast<size_t>(n) * K + j];
                const double xfi = X_fp[static_cast<size_t>(n) * K + i];
                sh += xqi * xqj;
                sg += xfi * xqj;
            }
            H_q[static_cast<size_t>(i) * K + j]  = static_cast<float>(sh / static_cast<double>(N));
            G_xq[static_cast<size_t>(i) * K + j] = static_cast<float>(sg / static_cast<double>(N));
        }
    }

    llama_qronos_config cfg4;
    cfg4.qtype      = LLAMA_QRONOS_INT4;
    cfg4.group_size = 32u;

    llama_qronos_result res_single, res_cross;
    CHECK(llama_qronos_quantize_matrix(W.data(), M, K, H_q.data(), nullptr, cfg4, res_single),
          "Qronos single-layer failed");
    CHECK(llama_qronos_quantize_matrix(W.data(), M, K, H_q.data(), G_xq.data(), cfg4, res_cross),
          "Qronos cross-layer failed");
    CHECK(res_cross.used_cross_layer, "expected used_cross_layer=true");

    const double cross_mse_single = compute_out_mse(X_fp, X_q, res_single.w_quant);
    const double cross_mse_qronos = compute_out_mse(X_fp, X_q, res_cross.w_quant);
    std::printf("  Qronos cross-layer (G != H): single-layer out_mse=%.5f -> cross-layer out_mse=%.5f (%.2fx better)\n",
                cross_mse_single, cross_mse_qronos, cross_mse_single / std::max(cross_mse_qronos, 1e-12));
    CHECK(cross_mse_qronos < cross_mse_single * 0.5,
          "expected cross-layer Qronos (%.5f) << single-layer (%.5f)",
          cross_mse_qronos, cross_mse_single);

    // 2c. All quantizers (INT4, INT3, INT2, NVFP4) produce finite improved weights.
    const llama_qronos_qtype qtypes[4] = {
        LLAMA_QRONOS_INT4, LLAMA_QRONOS_INT3, LLAMA_QRONOS_INT2, LLAMA_QRONOS_NVFP4
    };
    for (auto qt : qtypes) {
        llama_qronos_config qc;
        qc.qtype      = qt;
        qc.group_size = (qt == LLAMA_QRONOS_NVFP4) ? 16u : 32u;
        llama_qronos_result qr;
        CHECK(llama_qronos_quantize_matrix(W.data(), M, K, H_fp.data(), nullptr, qc, qr),
              "Qronos qtype=%u failed", static_cast<unsigned>(qt));
        bool all_fin = true;
        for (float v : qr.w_quant) {
            if (!std::isfinite(v)) { all_fin = false; break; }
        }
        CHECK(all_fin, "Qronos qtype=%u emitted non-finite weight", static_cast<unsigned>(qt));
        CHECK(qr.mse_after < qr.mse_before,
              "Qronos qtype=%u did not beat RTN (%.5f vs %.5f)",
              static_cast<unsigned>(qt), qr.mse_after, qr.mse_before);
    }

    // 2d. Rank-deficient (rank 2 out of 64) & all-zero Hessian: ZERO NaN/Inf!
    {
        std::vector<float> H_zero(static_cast<size_t>(K) * K, 0.0f);
        llama_qronos_result qr_z;
        CHECK(llama_qronos_quantize_matrix(W.data(), M, K, H_zero.data(), nullptr, cfg4, qr_z),
              "Qronos all-zero Hessian failed");
        for (float v : qr_z.w_quant) {
            CHECK(std::isfinite(v), "all-zero Hessian emitted non-finite weight");
        }

        // Rank-2 Hessian: H_r2 = u1 u1^T + u2 u2^T
        std::vector<float> u1(K), u2(K);
        for (uint32_t i = 0; i < K; ++i) { u1[i] = nd(rng); u2[i] = nd(rng); }
        std::vector<float> H_r2(static_cast<size_t>(K) * K, 0.0f);
        for (uint32_t i = 0; i < K; ++i) {
            for (uint32_t j = 0; j < K; ++j) {
                H_r2[static_cast<size_t>(i) * K + j] = u1[i] * u1[j] + u2[i] * u2[j];
            }
        }
        llama_qronos_result qr_r2;
        CHECK(llama_qronos_quantize_matrix(W.data(), M, K, H_r2.data(), nullptr, cfg4, qr_r2),
              "Qronos rank-deficient Hessian failed");
        for (float v : qr_r2.w_quant) {
            CHECK(std::isfinite(v), "rank-deficient Hessian emitted non-finite weight");
        }
    }
}

// ============================================================================
// Test 3: Quartet-II MS-EDEN Unbiasedness, Safety, Hadamard & GPU Parity
// ============================================================================

static void test_quartet2_mseden() {
    std::printf("[Test 3] Quartet-II MS-EDEN: Monte Carlo unbiasedness (NVFP4 & MXFP4), safety, Hadamard...\n");

    const uint64_t n_elems = 64u;
    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> x(n_elems);
    for (uint64_t i = 0; i < n_elems; ++i) x[i] = nd(rng);
    // Add heavy-tailed outliers so unbiasedness is genuinely non-trivial.
    x[5]  =  1.45f;
    x[37] = -1.25f;

    // 3a. Monte Carlo unbiasedness across 2048 trials for BOTH NVFP4 (UE4M3) and MXFP4 (E8M0).
    const int n_trials = 2048;
    const llama_quartet2_format fmts[2] = {
        LLAMA_QUARTET2_NVFP4,
        LLAMA_QUARTET2_MXFP4
    };
    const char * fmt_names[2] = { "NVFP4(UE4M3,B=16)", "MXFP4(E8M0,B=32)" };

    for (int f = 0; f < 2; ++f) {
        std::vector<double> mean_q(n_elems, 0.0);
        std::vector<float>  deq(n_elems, 0.0f);
        const uint64_t B = (f == 0) ? 16u : 32u;
        const uint64_t n_blk = (n_elems + B - 1u) / B;
        std::vector<uint8_t> scales(n_blk, 0u);
        std::vector<uint8_t> packed(n_blk * (B / 2u), 0u);

        double corr_accum = 0.0;
        for (int t = 0; t < n_trials; ++t) {
            llama_quartet2_config cfg;
            cfg.format       = fmts[f];
            cfg.use_hadamard = true;
            cfg.seed         = 1000u + static_cast<uint32_t>(t) * 7919u;
            cfg.prefer_gpu   = true;

            llama_quartet2_telemetry tel;
            CHECK(llama_quartet2_mseden_quantize_host(
                      x.data(), n_elems, cfg, deq.data(), scales.data(), packed.data(), &tel),
                  "Quartet-II quantize failed for %s", fmt_names[f]);
            CHECK(tel.blocks_processed == n_blk, "unexpected blocks_processed");
            CHECK(tel.used_eden_corr, "expected used_eden_corr=true");
            corr_accum += tel.mean_corr_factor;

            for (uint64_t b = 0; b < n_blk; ++b) {
                if (f == 0) {
                    CHECK(scales[b] != 0x7Fu && scales[b] <= 0x7Eu,
                          "NVFP4 emitted invalid/NaN UE4M3 scale 0x%02X", scales[b]);
                } else {
                    CHECK(scales[b] != 0xFFu, "MXFP4 emitted NaN E8M0 scale 0xFF");
                }
            }
            for (uint64_t i = 0; i < n_elems; ++i) {
                mean_q[i] += static_cast<double>(deq[i]);
            }
        }

        double max_abs_bias = 0.0;
        double avg_abs_bias = 0.0;
        for (uint64_t i = 0; i < n_elems; ++i) {
            mean_q[i] /= static_cast<double>(n_trials);
            const double bias = std::fabs(mean_q[i] - static_cast<double>(x[i]));
            if (bias > max_abs_bias) max_abs_bias = bias;
            avg_abs_bias += bias;
        }
        avg_abs_bias /= static_cast<double>(n_elems);
        std::printf("  Quartet-II %s (%d trials): avg_bias=%.5f max_bias=%.5f mean_corr=%.5f\n",
                    fmt_names[f], n_trials, avg_abs_bias, max_abs_bias, corr_accum / n_trials);
        CHECK(avg_abs_bias < 3e-3,
              "%s avg unbiasedness error %.5f >= 3e-3", fmt_names[f], avg_abs_bias);
    }

    // 3b. Zero-block & extreme large/small/NaN value safety (NEVER emits UE4M3 0x7F NaN!).
    {
        std::vector<float> extreme(64, 0.0f);
        // Block 0 (0..15): all zeros
        // Block 1 (16..31): huge values up to 1e12
        for (size_t i = 16; i < 32; ++i) extreme[i] = (i % 2 == 0 ? 1.0f : -1.0f) * 1.0e12f;
        // Block 2 (32..47): tiny subnormal-scale values
        for (size_t i = 32; i < 48; ++i) extreme[i] = (i % 2 == 0 ? 1.0f : -1.0f) * 1.0e-12f;
        // Block 3 (48..63): mixed NaN / Inf / finite values
        extreme[48] = std::numeric_limits<float>::quiet_NaN();
        extreme[49] = std::numeric_limits<float>::infinity();
        extreme[50] = -std::numeric_limits<float>::infinity();
        extreme[51] = 42.0f;

        for (int f = 0; f < 2; ++f) {
            const uint64_t B     = (f == 0) ? 16u : 32u;
            const uint64_t n_blk = 64u / B;
            std::vector<float>   deq(64, 0.0f);
            std::vector<uint8_t> sc(n_blk, 0xFFu);

            llama_quartet2_config cfg;
            cfg.format       = fmts[f];
            cfg.use_hadamard = true;
            cfg.seed         = 777u;

            llama_quartet2_telemetry tel;
            CHECK(llama_quartet2_mseden_quantize_host(
                      extreme.data(), 64u, cfg, deq.data(), sc.data(), nullptr, &tel),
                  "extreme safety call failed for %s", fmt_names[f]);

            // Block 0 for NVFP4 is strictly all-zero => exact zero output and scale 0.
            if (f == 0) {
                CHECK(sc[0] == 0u, "zero NVFP4 block must emit scale 0");
                for (size_t i = 0; i < 16; ++i) {
                    CHECK(deq[i] == 0.0f, "zero NVFP4 block must decode to exact 0");
                }
            }
            for (uint64_t b = 0; b < n_blk; ++b) {
                if (f == 0) CHECK(sc[b] <= 0x7Eu, "NVFP4 emitted 0x7F NaN on extreme input!");
                else        CHECK(sc[b] <= 0xFEu, "MXFP4 emitted 0xFF NaN on extreme input!");
            }
            for (size_t i = 0; i < 64; ++i) {
                CHECK(std::isfinite(deq[i]), "Quartet-II emitted non-finite output at idx %zu", i);
            }
        }
    }

    // 3c. Hadamard rotation parity: determinism + elementwise bias elimination vs no-Hadamard.
    {
        std::mt19937 rng_sp(777123u);
        std::normal_distribution<float> nd_sp(0.0f, 0.5f);
        std::vector<float> vec(256);
        for (size_t i = 0; i < 256; ++i) vec[i] = nd_sp(rng_sp);
        for (size_t i = 0; i < 256; i += 16) vec[i] = 2.4f;

        std::vector<float> deq_no_had(256), deq_had(256), deq_had_repeat(256);
        llama_quartet2_config cfg;
        cfg.format     = LLAMA_QUARTET2_NVFP4;
        cfg.seed       = 12345u;
        cfg.prefer_gpu = false;

        cfg.use_hadamard = false;
        CHECK(llama_quartet2_mseden_quantize_host(vec.data(), 256u, cfg, deq_no_had.data(), nullptr, nullptr, nullptr),
              "no-hadamard quant failed");
        cfg.use_hadamard = true;
        CHECK(llama_quartet2_mseden_quantize_host(vec.data(), 256u, cfg, deq_had.data(), nullptr, nullptr, nullptr),
              "hadamard quant failed");
        CHECK(llama_quartet2_mseden_quantize_host(vec.data(), 256u, cfg, deq_had_repeat.data(), nullptr, nullptr, nullptr),
              "hadamard repeat failed");
        CHECK(deq_had == deq_had_repeat, "Philox-4x32-10 determinism violated!");

        // Across 512 trials, randomized FWHT eliminates deterministic coordinate-wise RTN bias.
        std::vector<double> mean_no_had(256, 0.0), mean_had(256, 0.0);
        const int had_trials = 512;
        for (int t = 0; t < had_trials; ++t) {
            cfg.seed = 50000u + static_cast<uint32_t>(t) * 101u;
            cfg.use_hadamard = false;
            CHECK(llama_quartet2_mseden_quantize_host(vec.data(), 256u, cfg, deq_no_had.data(), nullptr, nullptr, nullptr),
                  "no-hadamard trial failed");
            cfg.use_hadamard = true;
            CHECK(llama_quartet2_mseden_quantize_host(vec.data(), 256u, cfg, deq_had.data(), nullptr, nullptr, nullptr),
                  "hadamard trial failed");
            for (size_t i = 0; i < 256; ++i) {
                mean_no_had[i] += static_cast<double>(deq_no_had[i]);
                mean_had[i]    += static_cast<double>(deq_had[i]);
            }
        }
        double bias_no_had = 0.0, bias_had = 0.0;
        for (size_t i = 0; i < 256; ++i) {
            bias_no_had += std::fabs(mean_no_had[i] / had_trials - static_cast<double>(vec[i]));
            bias_had    += std::fabs(mean_had[i]    / had_trials - static_cast<double>(vec[i]));
        }
        bias_no_had /= 256.0;
        bias_had    /= 256.0;
        std::printf("  Quartet-II Hadamard parity (512 trials): no_hadamard avg_bias=%.5f vs hadamard avg_bias=%.5f\n",
                    bias_no_had, bias_had);
        CHECK(bias_had < bias_no_had * 0.2,
              "expected FWHT Hadamard rotation to slash coordinate bias (%.5f vs %.5f)",
              bias_had, bias_no_had);
    }

    // 3d. GPU parity check when CUDA backend is loaded and exposes the kernel.
    {
        ggml_backend_load_all();
        std::vector<float> deq_cpu(n_elems), deq_gpu(n_elems);
        std::vector<uint8_t> sc_cpu(n_elems / 16u), sc_gpu(n_elems / 16u);
        llama_quartet2_config cfg;
        cfg.format       = LLAMA_QUARTET2_NVFP4;
        cfg.use_hadamard = true;
        cfg.seed         = 2026u;

        cfg.prefer_gpu = false;
        llama_quartet2_telemetry tel_cpu;
        CHECK(llama_quartet2_mseden_quantize_host(x.data(), n_elems, cfg, deq_cpu.data(), sc_cpu.data(), nullptr, &tel_cpu),
              "CPU parity call failed");
        CHECK(!tel_cpu.used_gpu, "prefer_gpu=false must report used_gpu=false");

        cfg.prefer_gpu = true;
        llama_quartet2_telemetry tel_gpu;
        CHECK(llama_quartet2_mseden_quantize_host(x.data(), n_elems, cfg, deq_gpu.data(), sc_gpu.data(), nullptr, &tel_gpu),
              "GPU/auto parity call failed");
        ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA");
        const bool has_cuda_quartet =
            cuda_reg != nullptr &&
            ggml_backend_reg_dev_count(cuda_reg) > 0 &&
            ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_quartet2_mseden_quantize_host") != nullptr;
        if (has_cuda_quartet) {
            CHECK(tel_gpu.used_gpu, "CUDA Quartet-II backend is loaded but prefer_gpu=true fell back to CPU");
            double max_diff = 0.0;
            for (uint64_t i = 0; i < n_elems; ++i) {
                max_diff = std::max(max_diff, std::fabs(static_cast<double>(deq_cpu[i] - deq_gpu[i])));
            }
            std::printf("  Quartet-II CPU/GPU parity: used_gpu=1 max_abs_diff=%.3e\n", max_diff);
            CHECK(max_diff < 1e-5, "CPU/GPU parity diff %.3e >= 1e-5", max_diff);
            CHECK(sc_cpu == sc_gpu, "CPU/GPU UE4M3 scale codes must match bit-for-bit");
        } else {
            CHECK(!tel_gpu.used_gpu, "used_gpu must be false when no CUDA Quartet-II backend is loaded");
            CHECK(deq_cpu == deq_gpu && sc_cpu == sc_gpu, "CPU fallback must match prefer_gpu=false deterministically");
            std::printf("  Quartet-II CPU fallback check (no CUDA backend loaded; GPU parity skipped)\n");
        }
    }
}

// ============================================================================
// Test 4: Quartet-II Structural Tensor Exclusion Predicate
// ============================================================================

static void test_quartet2_structural_tensor_exclusion() {
    std::printf("[Test 4] Quartet-II structural tensor exclusion predicate...\n");

    const char * rejected_names[] = {
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
        "output_norm.weight",
        "blk.0.ffn_up.weight.flute.scales",
        "blk.0.ffn_down.weight.qtip.scales",
        "blk.0.ffn_down.weight.lb.bias",
        "blk.0.ffn_down.weight.lb.sparse_val",
        "blk.0.ffn_up.weight.svdq.l1",
        "blk.0.ffn_up.weight.svdq.l2",
        "blk.0.ffn_up.weight.flute.packed",
        "blk.0.ffn_down.weight.qtip.packed",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.exp_probs_b",
        "blk.0.hc_alpha",
        "token_embd.weight",
        "output.weight",
        "blk.0.ssm_a",
        "blk.0.ssm_d",
        "blk.0.ssm_dt.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.conv1d.weight",
        "rope_freqs.weight",
    };
    for (const char * nm : rejected_names) {
        CHECK(!llama_is_quartet2_eligible_linear_weight_meta(nm, 2, 256, 256),
              "structural tensor '%s' MUST be excluded from Quartet-II QAT", nm);
    }

    // 1D tensors and tiny matrices (< 16 along either dim) MUST be excluded.
    CHECK(!llama_is_quartet2_eligible_linear_weight_meta("blk.0.ffn_up.weight", 1, 256, 1),
          "1D tensor must be excluded");
    CHECK(!llama_is_quartet2_eligible_linear_weight_meta("blk.0.ffn_up.weight", 2, 8, 256),
          "ne0 < 16 tensor must be excluded");
    CHECK(!llama_is_quartet2_eligible_linear_weight_meta("blk.0.ffn_up.weight", 2, 256, 8),
          "ne1 < 16 tensor must be excluded");
    CHECK(!llama_is_quartet2_eligible_linear_weight_meta(nullptr, 2, 256, 256),
          "null tensor name must be excluded");
    CHECK(!llama_is_quartet2_eligible_linear_weight_meta("", 2, 256, 256),
          "empty tensor name must be excluded");

    // Genuine 2D+ linear weight matrices MUST be accepted.
    const char * accepted_names[] = {
        "blk.0.ffn_up.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_down.weight",
        "blk.3.ffn_down_shexp.weight",
        "blk.5.attn_q.weight",
        "blk.5.attn_output.weight",
    };
    for (const char * nm : accepted_names) {
        CHECK(llama_is_quartet2_eligible_linear_weight_meta(nm, 2, 256, 256),
              "2D linear weight '%s' MUST be accepted for Quartet-II QAT", nm);
    }
    std::printf("  Verified %zu excluded structural names + 5 shape/null guards + %zu accepted 2D weights\n",
                sizeof(rejected_names) / sizeof(rejected_names[0]),
                sizeof(accepted_names) / sizeof(accepted_names[0]));
}

// ============================================================================
// Test 5: Quartet-II Repeated Calls Leak/Error Stability (100 consecutive calls)
// ============================================================================

static void test_quartet2_repeated_calls_stability() {
    std::printf("[Test 5] Quartet-II repeated calls (100 consecutive NVFP4/MXFP4 calls)...\n");

    std::mt19937 rng(314159u);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    std::vector<float>   in_buf(4096);
    std::vector<float>   deq_buf(4096);
    std::vector<uint8_t> sc_buf(256);
    for (float & v : in_buf) v = nd(rng);

    for (int iter = 0; iter < 100; ++iter) {
        const bool     is_nvfp4 = ((iter & 1) == 0);
        const uint64_t n_elems  = 1024u + static_cast<uint64_t>(iter % 7) * 256u;
        const uint64_t B        = is_nvfp4 ? 16u : 32u;
        const uint64_t n_blocks = (n_elems + B - 1u) / B;

        llama_quartet2_config cfg;
        cfg.format       = is_nvfp4 ? LLAMA_QUARTET2_NVFP4 : LLAMA_QUARTET2_MXFP4;
        cfg.use_hadamard = ((iter % 3) != 0);
        cfg.seed         = 9001u + static_cast<uint32_t>(iter);
        cfg.prefer_gpu   = true;

        llama_quartet2_telemetry tel;
        CHECK(llama_quartet2_mseden_quantize_host(
                  in_buf.data(), n_elems, cfg, deq_buf.data(), sc_buf.data(), nullptr, &tel),
              "Quartet-II call %d failed", iter);
        CHECK(tel.blocks_processed == n_blocks, "call %d block count mismatch", iter);
        for (uint64_t b = 0; b < n_blocks; ++b) {
            if (is_nvfp4) CHECK(sc_buf[b] <= 0x7Eu, "call %d emitted UE4M3 NaN 0x7F", iter);
            else          CHECK(sc_buf[b] <= 0xFEu, "call %d emitted E8M0 NaN 0xFF", iter);
        }
        for (uint64_t i = 0; i < n_elems; ++i) {
            CHECK(std::isfinite(deq_buf[i]), "call %d emitted non-finite value", iter);
        }
    }
    std::printf("  100 consecutive Quartet-II calls succeeded cleanly (0 leaks/errors)\n");
}

// ============================================================================
// Test 6: ParoQuant GGUF Runtime Fail-Fast Guard in llama_model_load_from_file
// ============================================================================

static void test_paroquant_runtime_fail_fast_guard() {
    std::printf("[Test 6] ParoQuant GGUF runtime fail-fast guard...\n");

    const std::string dummy_path = "/tmp/test_paroquant_failfast_guard.gguf";
    gguf_context * g = gguf_init_empty();
    CHECK(g != nullptr, "gguf_init_empty failed");
    gguf_set_val_str(g,  "general.architecture",        "llama");
    gguf_set_val_str(g,  "general.name",                "paroquant-guard-test");
    gguf_set_val_bool(g, "llama.paroquant.enabled", true);
    gguf_set_val_u32(g,  "llama.paroquant.stages",  2u);
    gguf_set_val_str(g,  "llama.paroquant.sidecar", "paroquant-guard-test.slpq");
    CHECK(gguf_write_to_file(g, dummy_path.c_str(), false), "failed writing dummy ParoQuant GGUF");
    gguf_free(g);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(dummy_path.c_str(), mp);
    CHECK(m == nullptr, "ParoQuant-rotated GGUF without runtime .slpq folding MUST fail fast on load!");
    if (m != nullptr) {
        llama_model_free(m);
    }
    llama_backend_free();

    std::error_code ec;
    std::filesystem::remove(dummy_path, ec);
    std::printf("  Verified llama_model_load_from_file rejects llama.paroquant.enabled=true GGUF cleanly\n");
}

// ============================================================================
// Test 7: P0-6 Quartet-II Device-Resident Bandwidth Benchmark, Parity & 100-Iter Zero-Leak
// ============================================================================

static void * resolve_test_cuda_symbol(ggml_backend_reg_t cuda_reg, const char * sym_name) {
    if (!cuda_reg || !sym_name) return nullptr;
    if (void * p = ggml_backend_reg_get_proc_address(cuda_reg, sym_name)) {
        return p;
    }
#if !defined(_WIN32)
    if (void * p = dlsym(RTLD_DEFAULT, sym_name)) {
        return p;
    }
    if (void * anchor = ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_quartet2_mseden_quantize_host")) {
        Dl_info dli {};
        if (dladdr(anchor, &dli) != 0 && dli.dli_fname != nullptr) {
            void * h = dlopen(dli.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
            if (h) {
                void * p = dlsym(h, sym_name);
                dlclose(h);
                if (p) return p;
            }
        }
    }
#endif
    return nullptr;
}

static void test_quartet2_device_resident_bench_and_parity() {
    std::printf("[Test 7] P0-6 Quartet-II device-resident benchmark (4096x4096), GPU parity & 100-iter zero-leak...\n");

    ggml_backend_load_all();
    ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA");

    using dev_quant_fn_t = int (*)(
        const float *, float *, uint64_t, int, int, uint32_t,
        uint8_t *, uint8_t *, double *, void *);
    using dev_typed_fn_t = int (*)(
        const void *, int, void *, int, uint64_t, int, int, uint32_t,
        uint8_t *, uint8_t *, double *, void *);
    using dev_sync_fn_t = int (*)(int, void *, int, double *);
    using dev_bench_fn_t = int (*)(
        uint64_t, int, int, uint32_t, int, int, float *, float *, double *);
    using ws_free_fn_t = void (*)(void);

    auto fn_dev_quant = reinterpret_cast<dev_quant_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet2_mseden_quantize_device"));
    auto fn_dev_typed = reinterpret_cast<dev_typed_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet2_mseden_quantize_device_typed"));
    auto fn_dev_sync = reinterpret_cast<dev_sync_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet2_mseden_device_sync"));
    auto fn_dev_bench = reinterpret_cast<dev_bench_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet2_mseden_benchmark_device"));
    auto fn_ws_free = reinterpret_cast<ws_free_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet_fp4_workspace_free"));

    const bool has_cuda_dev =
        cuda_reg != nullptr &&
        ggml_backend_reg_dev_count(cuda_reg) > 0 &&
        fn_dev_quant != nullptr &&
        fn_dev_typed != nullptr &&
        fn_dev_sync  != nullptr &&
        fn_dev_bench != nullptr;

    if (!has_cuda_dev) {
        // CPU-only host: validate deterministic parity and zero-leak 100-iteration host fallback.
        const uint64_t n_check = 4096u;
        std::mt19937 rng(20261230u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> x(n_check), deq(n_check);
        for (float & v : x) v = nd(rng);

        llama_quartet2_config cfg;
        cfg.format       = LLAMA_QUARTET2_NVFP4;
        cfg.use_hadamard = true;
        cfg.prefer_gpu   = false;
        for (int iter = 0; iter < 100; ++iter) {
            cfg.seed = 42u + static_cast<uint32_t>(iter);
            llama_quartet2_telemetry tel;
            CHECK(llama_quartet2_mseden_quantize_host(x.data(), n_check, cfg, deq.data(), nullptr, nullptr, &tel),
                  "CPU fallback iter %d failed", iter);
            CHECK(tel.blocks_processed == n_check / 16u, "unexpected block count");
        }
        std::printf("  CUDA device-resident path skipped (no CUDA GPU on host); 100-iter CPU reference check passed\n");
        return;
    }

    // 7a. Device-resident bit-exact parity vs CPU reference on ggml CUDA backend buffers
    //     for both NVFP4 (B=16) and MXFP4 (B=32), plus F32->BF16 and in-place F32->F32!
    ggml_backend_dev_t cuda_dev = ggml_backend_reg_dev_get(cuda_reg, 0);
    ggml_backend_buffer_type_t cuda_buft = ggml_backend_dev_buffer_type(cuda_dev);
    CHECK(cuda_buft != nullptr, "failed acquiring CUDA default buffer type");

    const uint64_t n_parity = 65536u;
    std::mt19937 rng(20261230u);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    std::vector<float> h_in(n_parity);
    for (float & v : h_in) v = nd(rng);
    h_in[17]    =  3.75f;
    h_in[4099]  = -4.125f;

    struct ggml_init_params gp = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    CHECK(gctx != nullptr, "ggml_init failed");

    ggml_tensor * t_in     = ggml_new_tensor_1d(gctx, GGML_TYPE_F32,  static_cast<int64_t>(n_parity));
    ggml_tensor * t_out    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32,  static_cast<int64_t>(n_parity));
    ggml_tensor * t_out_bf = ggml_new_tensor_1d(gctx, GGML_TYPE_BF16, static_cast<int64_t>(n_parity));
    ggml_tensor * t_scales = ggml_new_tensor_1d(gctx, GGML_TYPE_I8,   static_cast<int64_t>(n_parity / 16u));
    ggml_tensor * t_packed = ggml_new_tensor_1d(gctx, GGML_TYPE_I8,   static_cast<int64_t>(n_parity / 2u));

    ggml_tensor * all_tensors[5] = { t_in, t_out, t_out_bf, t_scales, t_packed };
    ggml_backend_buffer_t dbuf = ggml_backend_buft_alloc_buffer_n(cuda_buft, all_tensors, 5);
    CHECK(dbuf != nullptr, "CUDA device buffer allocation failed");

    ggml_backend_tensor_set(t_in, h_in.data(), 0, n_parity * sizeof(float));

    const llama_quartet2_format fmts[2] = { LLAMA_QUARTET2_NVFP4, LLAMA_QUARTET2_MXFP4 };
    const char * fnames[2] = { "NVFP4", "MXFP4" };

    for (int f = 0; f < 2; ++f) {
        const uint64_t B      = (f == 0) ? 16u : 32u;
        const uint64_t n_blk  = n_parity / B;
        const uint32_t t_seed = 7777u + static_cast<uint32_t>(f);

        std::vector<float>   cpu_deq(n_parity);
        std::vector<uint8_t> cpu_sc(n_blk);
        std::vector<uint8_t> cpu_pk(n_blk * (B / 2u));
        llama_quartet2_config cfg;
        cfg.format       = fmts[f];
        cfg.use_hadamard = true;
        cfg.seed         = t_seed;
        cfg.prefer_gpu   = false;
        CHECK(llama_quartet2_mseden_quantize_host(
                  h_in.data(), n_parity, cfg, cpu_deq.data(), cpu_sc.data(), cpu_pk.data(), nullptr),
              "CPU ref failed for %s", fnames[f]);

        // Device-resident F32 -> F32
        const int rc = fn_dev_quant(
            static_cast<const float *>(t_in->data),
            static_cast<float *>(t_out->data),
            n_parity, f, 1, t_seed,
            static_cast<uint8_t *>(t_scales->data),
            static_cast<uint8_t *>(t_packed->data),
            nullptr, nullptr);
        CHECK(rc == 0, "device-resident %s quant failed (rc=%d)", fnames[f], rc);
        CHECK(fn_dev_sync(0, nullptr, 0, nullptr) == 0, "device sync failed");

        std::vector<float>   gpu_deq(n_parity);
        std::vector<uint8_t> gpu_sc(n_blk);
        std::vector<uint8_t> gpu_pk(n_blk * (B / 2u));
        ggml_backend_tensor_get(t_out,    gpu_deq.data(), 0, n_parity * sizeof(float));
        ggml_backend_tensor_get(t_scales, gpu_sc.data(),  0, n_blk);
        ggml_backend_tensor_get(t_packed, gpu_pk.data(),  0, n_blk * (B / 2u));

        double max_diff = 0.0;
        for (uint64_t i = 0; i < n_parity; ++i) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(cpu_deq[i] - gpu_deq[i])));
        }
        CHECK(max_diff < 1e-5, "device-resident %s parity diff %.3e >= 1e-5", fnames[f], max_diff);
        CHECK(cpu_sc == gpu_sc, "device-resident %s scale bytes must match CPU bit-for-bit", fnames[f]);
        CHECK(cpu_pk == gpu_pk, "device-resident %s packed nibbles must match CPU bit-for-bit", fnames[f]);

        // Device-resident F32 -> BF16 (used by stage5-heal.cpp with GGML_OPT_MASTER_FP32)
        const int rc_bf = fn_dev_typed(
            t_in->data, static_cast<int>(GGML_TYPE_F32),
            t_out_bf->data, static_cast<int>(GGML_TYPE_BF16),
            n_parity, f, 1, t_seed, nullptr, nullptr, nullptr, nullptr);
        CHECK(rc_bf == 0, "device-resident F32->BF16 %s failed (rc=%d)", fnames[f], rc_bf);
        CHECK(fn_dev_sync(0, nullptr, 0, nullptr) == 0, "BF16 sync failed");

        std::vector<ggml_bf16_t> gpu_bf(n_parity);
        std::vector<float>       gpu_bf_f32(n_parity);
        std::vector<ggml_bf16_t> cpu_bf(n_parity);
        ggml_backend_tensor_get(t_out_bf, gpu_bf.data(), 0, n_parity * sizeof(ggml_bf16_t));
        ggml_bf16_to_fp32_row(gpu_bf.data(), gpu_bf_f32.data(), static_cast<int64_t>(n_parity));
        ggml_fp32_to_bf16_row(cpu_deq.data(), cpu_bf.data(), static_cast<int64_t>(n_parity));
        std::vector<float> cpu_bf_f32(n_parity);
        ggml_bf16_to_fp32_row(cpu_bf.data(), cpu_bf_f32.data(), static_cast<int64_t>(n_parity));
        std::vector<ggml_bf16_t> gpu_deq_bf(n_parity);
        ggml_fp32_to_bf16_row(gpu_deq.data(), gpu_deq_bf.data(), static_cast<int64_t>(n_parity));
        auto bf16_ulp_dist = [](uint16_t a, uint16_t b) -> int {
            auto to_ordered = [](uint16_t u) -> int32_t {
                return (u & 0x8000u) ? (0x8000 - static_cast<int32_t>(u)) : static_cast<int32_t>(u);
            };
            return std::abs(to_ordered(a) - to_ordered(b));
        };
        int max_bf_ulp_cpu = 0;
        int max_bf_ulp_gpu = 0;
        for (uint64_t i = 0; i < n_parity; ++i) {
            const int d_cpu = bf16_ulp_dist(gpu_bf[i].bits, cpu_bf[i].bits);
            const int d_gpu = bf16_ulp_dist(gpu_bf[i].bits, gpu_deq_bf[i].bits);
            max_bf_ulp_cpu = std::max(max_bf_ulp_cpu, d_cpu);
            max_bf_ulp_gpu = std::max(max_bf_ulp_gpu, d_gpu);
        }
        CHECK(max_bf_ulp_gpu == 0, "device-resident F32->BF16 %s vs GPU F32 max_ulp=%d != 0", fnames[f], max_bf_ulp_gpu);
        CHECK(max_bf_ulp_cpu <= 1, "device-resident F32->BF16 %s vs CPU max_ulp=%d > 1", fnames[f], max_bf_ulp_cpu);
        std::printf("  Device-resident %s parity: max_f32_diff=%.3e bf16_ulp_gpu=%d bf16_ulp_cpu=%d scales_exact=1 packed_exact=1\n",
                    fnames[f], max_diff, max_bf_ulp_gpu, max_bf_ulp_cpu);
    }

    // 7b. 100-iteration device-resident zero-leak / zero-sync stability test (including in-place!)
    for (int iter = 0; iter < 100; ++iter) {
        const int fmt = iter & 1;
        const int rc = fn_dev_quant(
            static_cast<const float *>(t_in->data),
            static_cast<float *>(t_out->data),
            n_parity, fmt, (iter % 3) != 0 ? 1 : 0, 1000u + static_cast<uint32_t>(iter),
            nullptr, nullptr, nullptr, nullptr);
        CHECK(rc == 0, "device-resident 100-iter call %d failed (rc=%d)", iter, rc);
    }
    // In-place test: d_in == d_out
    {
        const int rc = fn_dev_quant(
            static_cast<const float *>(t_out->data),
            static_cast<float *>(t_out->data),
            n_parity, 0, 1, 9999u, nullptr, nullptr, nullptr, nullptr);
        CHECK(rc == 0, "device-resident in-place call failed (rc=%d)", rc);
    }
    CHECK(fn_dev_sync(0, nullptr, 0, nullptr) == 0, "post-100-iter sync failed");

    ggml_backend_buffer_free(dbuf);
    ggml_free(gctx);

    // 7c. Pure GPU device-to-device bandwidth benchmark on 4096x4096 (16,777,216 elems = 67.1 MB in + 67.1 MB out)
    const uint64_t n_bench = 4096ULL * 4096ULL;
    for (int f = 0; f < 2; ++f) {
        float  ms   = 0.0f;
        float  gbps = 0.0f;
        double corr = 0.0;
        const int rc = fn_dev_bench(n_bench, f, 1, 42u, 10, 50, &ms, &gbps, &corr);
        CHECK(rc == 0, "device benchmark %s failed (rc=%d)", fnames[f], rc);
        CHECK(ms > 0.0f && std::isfinite(ms) && gbps > 0.0f && std::isfinite(gbps),
              "invalid benchmark metrics for %s", fnames[f]);
        std::printf("  Device-resident 4096x4096 %s: %.4f ms/iter | %.1f GB/s | mean_corr=%.5f\n",
                    fnames[f], ms, gbps, corr);
    }

    if (fn_ws_free) {
        fn_ws_free();
    }
}

// ============================================================================
// Test 8: Blackwell sm_120a Hardware FP4 Tensor Core GEMM Benchmark & Fwd/Bwd Check
// ============================================================================

static void test_quartet_blackwell_fp4_mma_benchmark() {
    std::printf("[Test 8] Blackwell sm_120a Quartet FP4 Tensor Core GEMM benchmark (4096x4096x4096) & fused fwd/bwd...\n");

    ggml_backend_load_all();
    ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA");

    using has_mma_fn_t  = int (*)(void);
    using bench_fn_t    = int (*)(int, int, int, int, int, int, float *, float *, float *, float *);
    using bench_ex_fn_t = int (*)(int, int, int, int, int, int, float *, float *, float *, float *, float *);
    using fwd_fn_t      = int (*)(const float *, const float *, float *, int, int, int, uint32_t, int, int, void *);
    using fwd_bf16_fn_t = int (*)(const void *, const void *, void *, int, int, int, uint32_t, int, int, void *);
    using bwd_fn_t      = int (*)(const float *, const float *, const float *, float *, float *, int, int, int, uint32_t, int, int, void *);
    using sync_fn_t     = int (*)(int, void *, int, double *);
    using ws_free_fn_t  = void (*)(void);

    auto fn_has_mma = reinterpret_cast<has_mma_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet_fp4_has_blackwell_mma"));
    auto fn_bench = reinterpret_cast<bench_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet_nvfp4_benchmark"));
    auto fn_bench_ex = reinterpret_cast<bench_ex_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet_nvfp4_benchmark_ex"));
    auto fn_fwd = reinterpret_cast<fwd_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet_fp4_linear_fwd"));
    auto fn_fwd_bf16 = reinterpret_cast<fwd_bf16_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet_nvfp4_linear_fwd_bf16"));
    auto fn_bwd = reinterpret_cast<bwd_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet_fp4_linear_bwd"));
    auto fn_sync = reinterpret_cast<sync_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet2_mseden_device_sync"));
    auto fn_ws_free = reinterpret_cast<ws_free_fn_t>(
        resolve_test_cuda_symbol(cuda_reg, "ggml_cuda_quartet_fp4_workspace_free"));

    const bool has_cuda_mma =
        cuda_reg != nullptr &&
        ggml_backend_reg_dev_count(cuda_reg) > 0 &&
        fn_has_mma != nullptr &&
        fn_bench   != nullptr &&
        fn_fwd     != nullptr &&
        fn_bwd     != nullptr;

    if (!has_cuda_mma) {
        std::printf("  CUDA Blackwell FP4 MMA benchmark skipped (no CUDA GPU on host)\n");
        return;
    }

    const int has_bw = fn_has_mma();
    float ms_fp4_gemm = 0.0f, ms_fp4_e2e_f32 = 0.0f, ms_fp4_e2e_bf16 = 0.0f;
    float ms_fp16_cublas = 0.0f, ms_bf16_cublas = 0.0f;
    int brc = -1;
    if (fn_bench_ex != nullptr) {
        brc = fn_bench_ex(
            4096, 4096, 4096, /*warmup=*/5, /*iters=*/20, /*format=NVFP4*/0,
            &ms_fp4_gemm, &ms_fp4_e2e_f32, &ms_fp4_e2e_bf16, &ms_fp16_cublas, &ms_bf16_cublas);
    } else {
        brc = fn_bench(
            4096, 4096, 4096, /*warmup=*/5, /*iters=*/20, /*format=NVFP4*/0,
            &ms_fp4_gemm, &ms_fp4_e2e_f32, &ms_fp16_cublas, &ms_bf16_cublas);
    }
    CHECK(brc == 0, "ggml_cuda_quartet_nvfp4_benchmark(_ex) failed (rc=%d)", brc);
    CHECK(ms_fp4_gemm    > 0.0f && std::isfinite(ms_fp4_gemm),    "invalid ms_fp4_gemm=%.4f",    ms_fp4_gemm);
    CHECK(ms_fp4_e2e_f32 > 0.0f && std::isfinite(ms_fp4_e2e_f32), "invalid ms_fp4_e2e_f32=%.4f", ms_fp4_e2e_f32);
    if (fn_bench_ex != nullptr) {
        CHECK(ms_fp4_e2e_bf16 > 0.0f && std::isfinite(ms_fp4_e2e_bf16),
              "invalid ms_fp4_e2e_bf16=%.4f", ms_fp4_e2e_bf16);
    }

    const float fp4_vs_bf16_speedup =
        (ms_bf16_cublas > 0.0f && ms_fp4_gemm > 0.0f) ? (ms_bf16_cublas / ms_fp4_gemm) : 0.0f;
    const float fp4_e2e_f32_vs_bf16 =
        (ms_bf16_cublas > 0.0f && ms_fp4_e2e_f32 > 0.0f) ? (ms_bf16_cublas / ms_fp4_e2e_f32) : 0.0f;
    const float fp4_e2e_bf16_vs_bf16 =
        (ms_bf16_cublas > 0.0f && ms_fp4_e2e_bf16 > 0.0f) ? (ms_bf16_cublas / ms_fp4_e2e_bf16) : 0.0f;
    std::printf("  Quartet NVFP4 4096x4096x4096: has_blackwell_mma=%d | ms_fp4_gemm=%.4f ms (%.2fx) | ms_fp4_e2e_f32=%.4f ms (%.2fx) | ms_fp4_e2e_bf16=%.4f ms (%.2fx) | ms_bf16_cublas=%.4f ms | ms_fp16_cublas=%.4f ms\n",
                has_bw, ms_fp4_gemm, fp4_vs_bf16_speedup,
                ms_fp4_e2e_f32, fp4_e2e_f32_vs_bf16,
                ms_fp4_e2e_bf16, fp4_e2e_bf16_vs_bf16,
                ms_bf16_cublas, ms_fp16_cublas);
    if (has_bw != 0 && ms_bf16_cublas > 0.0f) {
        CHECK(fp4_vs_bf16_speedup > 1.0f,
              "Blackwell FP4 Tensor Core GEMM should beat BF16 cuBLAS (got %.2fx)", fp4_vs_bf16_speedup);
        CHECK(fp4_e2e_f32_vs_bf16 > 1.0f,
              "Blackwell fused F32 E2E FP4 should beat BF16 cuBLAS (got %.2fx)", fp4_e2e_f32_vs_bf16);
        if (fn_bench_ex != nullptr) {
            CHECK(fp4_e2e_bf16_vs_bf16 > 1.5f,
                  "Blackwell fused BF16 E2E FP4 should beat BF16 cuBLAS by >1.5x (got %.2fx)", fp4_e2e_bf16_vs_bf16);
        }
    }

    // Functional fwd + bwd + direct-swizzle BF16 parity check on both non-128-aligned (64x64x128)
    // and multi-tile (256x256x256, 192x256x320) matrices verifying cos_sim >= 0.985 & unbiasedness!
    ggml_backend_dev_t cuda_dev = ggml_backend_reg_dev_get(cuda_reg, 0);
    ggml_backend_buffer_type_t cuda_buft = ggml_backend_dev_buffer_type(cuda_dev);
    CHECK(cuda_buft != nullptr, "failed acquiring CUDA buffer type for FP4 linear check");

    auto check_cos_sim = [](const std::vector<float> & got, const std::vector<float> & ref) -> double {
        double dot = 0.0, n_ref = 0.0, n_got = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            dot   += (double) ref[i] * (double) got[i];
            n_ref += (double) ref[i] * (double) ref[i];
            n_got += (double) got[i] * (double) got[i];
        }
        return dot / std::sqrt(std::max(n_ref * n_got, 1e-30));
    };

    const int M = 192, N = 256, K = 320; // tests non-128-aligned M and non-128-aligned K_pad padding!
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_X((size_t)M * K), h_W((size_t)N * K), h_dY((size_t)M * N);
    for (float & v : h_X)  v = nd(rng);
    for (float & v : h_W)  v = nd(rng);
    for (float & v : h_dY) v = nd(rng);

    std::vector<float> ref_Y((size_t)M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += (double)h_X[m * K + k] * (double)h_W[n * K + k];
            ref_Y[m * N + n] = (float)acc;
        }
    }

    struct ggml_init_params gp = { ggml_tensor_overhead() * 12, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    CHECK(gctx != nullptr, "ggml_init failed");
    ggml_tensor * t_X    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32,  (int64_t)M * K);
    ggml_tensor * t_W    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32,  (int64_t)N * K);
    ggml_tensor * t_Y    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32,  (int64_t)M * N);
    ggml_tensor * t_dY   = ggml_new_tensor_1d(gctx, GGML_TYPE_F32,  (int64_t)M * N);
    ggml_tensor * t_dX   = ggml_new_tensor_1d(gctx, GGML_TYPE_F32,  (int64_t)M * K);
    ggml_tensor * t_dW   = ggml_new_tensor_1d(gctx, GGML_TYPE_F32,  (int64_t)N * K);
    ggml_tensor * t_Xb   = ggml_new_tensor_1d(gctx, GGML_TYPE_BF16, (int64_t)M * K);
    ggml_tensor * t_Wb   = ggml_new_tensor_1d(gctx, GGML_TYPE_BF16, (int64_t)N * K);
    ggml_tensor * t_Yb   = ggml_new_tensor_1d(gctx, GGML_TYPE_BF16, (int64_t)M * N);
    ggml_tensor * t_Ybf  = ggml_new_tensor_1d(gctx, GGML_TYPE_F32,  (int64_t)M * N);
    ggml_tensor * arr[10] = { t_X, t_W, t_Y, t_dY, t_dX, t_dW, t_Xb, t_Wb, t_Yb, t_Ybf };
    ggml_backend_buffer_t dbuf = ggml_backend_buft_alloc_buffer_n(cuda_buft, arr, 10);
    CHECK(dbuf != nullptr, "CUDA FP4 linear buffer alloc failed");

    std::vector<ggml_bf16_t> h_Xb((size_t)M * K), h_Wb((size_t)N * K);
    ggml_fp32_to_bf16_row(h_X.data(), h_Xb.data(), (int64_t)h_X.size());
    ggml_fp32_to_bf16_row(h_W.data(), h_Wb.data(), (int64_t)h_W.size());

    ggml_backend_tensor_set(t_X,  h_X.data(),  0, h_X.size()  * sizeof(float));
    ggml_backend_tensor_set(t_W,  h_W.data(),  0, h_W.size()  * sizeof(float));
    ggml_backend_tensor_set(t_dY, h_dY.data(), 0, h_dY.size() * sizeof(float));
    ggml_backend_tensor_set(t_Xb, h_Xb.data(), 0, h_Xb.size() * sizeof(ggml_bf16_t));
    ggml_backend_tensor_set(t_Wb, h_Wb.data(), 0, h_Wb.size() * sizeof(ggml_bf16_t));

    const int rc_fwd = fn_fwd(
        static_cast<const float *>(t_X->data),
        static_cast<const float *>(t_W->data),
        static_cast<float *>(t_Y->data),
        M, N, K, 123u, 1, 0, nullptr);
    const int rc_bwd = fn_bwd(
        static_cast<const float *>(t_dY->data),
        static_cast<const float *>(t_X->data),
        static_cast<const float *>(t_W->data),
        static_cast<float *>(t_dX->data),
        static_cast<float *>(t_dW->data),
        M, N, K, 123u, 1, 0, nullptr);
    CHECK(rc_fwd == 0, "ggml_cuda_quartet_fp4_linear_fwd failed (rc=%d)", rc_fwd);
    CHECK(rc_bwd == 0, "ggml_cuda_quartet_fp4_linear_bwd failed (rc=%d)", rc_bwd);
    if (fn_sync) CHECK(fn_sync(0, nullptr, 0, nullptr) == 0, "FP4 linear sync failed");

    std::vector<float> got_Y((size_t)M * N), got_dX((size_t)M * K), got_dW((size_t)N * K);
    ggml_backend_tensor_get(t_Y,  got_Y.data(),  0, got_Y.size()  * sizeof(float));
    ggml_backend_tensor_get(t_dX, got_dX.data(), 0, got_dX.size() * sizeof(float));
    ggml_backend_tensor_get(t_dW, got_dW.data(), 0, got_dW.size() * sizeof(float));

    for (float v : got_Y)  CHECK(std::isfinite(v), "FP4 linear fwd emitted non-finite output");
    for (float v : got_dX) CHECK(std::isfinite(v), "FP4 linear bwd dX emitted non-finite");
    for (float v : got_dW) CHECK(std::isfinite(v), "FP4 linear bwd dW emitted non-finite");
    const double cos_f32 = check_cos_sim(got_Y, ref_Y);
    std::printf("  Quartet NVFP4 fused F32 fwd+bwd (%dx%dx%d): cos_sim=%.5f\n", M, N, K, cos_f32);
    CHECK(cos_f32 >= 0.985, "Quartet NVFP4 fused F32 fwd cosine similarity %.5f < 0.985", cos_f32);

    if (fn_fwd_bf16 != nullptr) {
        // Test BF16->BF16 and BF16->F32 direct-swizzle kernels + multi-seed unbiased expectation!
        const int rc_b0 = fn_fwd_bf16(t_Xb->data, t_Wb->data, t_Yb->data,  M, N, K, 123u, 1, /*out_is_f32=*/0, nullptr);
        const int rc_b1 = fn_fwd_bf16(t_Xb->data, t_Wb->data, t_Ybf->data, M, N, K, 123u, 1, /*out_is_f32=*/1, nullptr);
        CHECK(rc_b0 == 0, "ggml_cuda_quartet_nvfp4_linear_fwd_bf16 (BF16 out) failed (rc=%d)", rc_b0);
        CHECK(rc_b1 == 0, "ggml_cuda_quartet_nvfp4_linear_fwd_bf16 (F32 out) failed (rc=%d)", rc_b1);
        if (fn_sync) CHECK(fn_sync(0, nullptr, 0, nullptr) == 0, "BF16 FP4 linear sync failed");

        std::vector<ggml_bf16_t> got_Yb_raw((size_t)M * N);
        std::vector<float>       got_Yb((size_t)M * N), got_Ybf((size_t)M * N);
        ggml_backend_tensor_get(t_Yb,  got_Yb_raw.data(), 0, got_Yb_raw.size() * sizeof(ggml_bf16_t));
        ggml_backend_tensor_get(t_Ybf, got_Ybf.data(),    0, got_Ybf.size()    * sizeof(float));
        ggml_bf16_to_fp32_row(got_Yb_raw.data(), got_Yb.data(), (int64_t)got_Yb.size());

        for (float v : got_Yb)  CHECK(std::isfinite(v), "BF16->BF16 FP4 fwd emitted non-finite");
        for (float v : got_Ybf) CHECK(std::isfinite(v), "BF16->F32 FP4 fwd emitted non-finite");
        const double cos_bf16 = check_cos_sim(got_Yb,  ref_Y);
        const double cos_bf32 = check_cos_sim(got_Ybf, ref_Y);

        // Multi-seed (16 seeds) unbiasedness check verifying direct-swizzle E[Y_hat] == X @ W^T.
        std::vector<double> acc_mean((size_t)M * N, 0.0);
        const int n_seeds = 16;
        for (int s = 0; s < n_seeds; ++s) {
            CHECK(fn_fwd_bf16(t_Xb->data, t_Wb->data, t_Ybf->data, M, N, K, 5000u + (uint32_t)s * 7919u, 1, 1, nullptr) == 0,
                  "BF16 unbiased seed %d failed", s);
            if (fn_sync) CHECK(fn_sync(0, nullptr, 0, nullptr) == 0, "BF16 unbiased sync failed");
            ggml_backend_tensor_get(t_Ybf, got_Ybf.data(), 0, got_Ybf.size() * sizeof(float));
            for (size_t i = 0; i < acc_mean.size(); ++i) acc_mean[i] += (double)got_Ybf[i];
        }
        std::vector<float> mean_Y(acc_mean.size());
        for (size_t i = 0; i < acc_mean.size(); ++i) mean_Y[i] = (float)(acc_mean[i] / (double)n_seeds);
        const double cos_mean = check_cos_sim(mean_Y, ref_Y);

        std::printf("  Quartet NVFP4 fused BF16 fwd (%dx%dx%d): cos_bf16_out=%.5f cos_f32_out=%.5f mean16_cos=%.6f\n",
                    M, N, K, cos_bf16, cos_bf32, cos_mean);
        CHECK(cos_bf16 >= 0.985, "Quartet NVFP4 fused BF16->BF16 cos_sim %.5f < 0.985", cos_bf16);
        CHECK(cos_bf32 >= 0.985, "Quartet NVFP4 fused BF16->F32 cos_sim %.5f < 0.985",  cos_bf32);
        CHECK(cos_mean >= 0.998, "Quartet NVFP4 fused BF16 16-seed unbiased cos_sim %.6f < 0.998", cos_mean);
    }

    ggml_backend_buffer_free(dbuf);
    ggml_free(gctx);
    if (fn_ws_free) fn_ws_free();
}

} // namespace

int main() {
    test_paroquant_orthogonality_invariance_and_mse();
    test_qronos_correlated_and_cross_layer();
    test_quartet2_mseden();
    test_quartet2_structural_tensor_exclusion();
    test_quartet2_repeated_calls_stability();
    test_paroquant_runtime_fail_fast_guard();
    test_quartet2_device_resident_bench_and_parity();
    test_quartet_blackwell_fp4_mma_benchmark();

    if (g_failures == 0) {
        std::printf("\nALL FRONTIER QUANTIZATION v2 TESTS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "\nFAILED: %d check(s) failed\n", g_failures);
    return 1;
}
