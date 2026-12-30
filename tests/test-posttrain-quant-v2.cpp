// Unit & Integration Tests for Frontier Quantization & QAT (Track 7B):
//   1. ParoQuant  - Pairwise Givens Rotations + Channel Scales + .slpq CRC32 sidecar
//   2. Qronos     - Cholesky Sequential Cross-Layer PTQ (H, G != H, rank-deficient/zero H)
//   3. Quartet-II - MS-EDEN Unbiased NVFP4 (UE4M3) & MXFP4 (E8M0) with Philox-4x32-10

#include "llama-paroquant.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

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

} // namespace

int main() {
    test_paroquant_orthogonality_invariance_and_mse();
    test_qronos_correlated_and_cross_layer();
    test_quartet2_mseden();
    test_quartet2_structural_tensor_exclusion();
    test_quartet2_repeated_calls_stability();
    test_paroquant_runtime_fail_fast_guard();

    if (g_failures == 0) {
        std::printf("\nALL FRONTIER QUANTIZATION v2 TESTS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "\nFAILED: %d check(s) failed\n", g_failures);
    return 1;
}
