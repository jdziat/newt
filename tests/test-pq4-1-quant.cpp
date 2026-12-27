#include "ggml.h"
#include "ggml-quants.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static void ref_fwht128(float * x) {
    for (int len = 1; len < QK_PQ4_1; len <<= 1) {
        for (int i = 0; i < QK_PQ4_1; i += len * 2) {
            for (int j = 0; j < len; j++) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv = 1.0f / std::sqrt((float) QK_PQ4_1);
    for (int i = 0; i < QK_PQ4_1; i++) {
        x[i] *= inv;
    }
}

static void legacy_quantize_pq4_1(const float * x, block_pq4_1 * y, int64_t k) {
    const int64_t nb = k / QK_PQ4_1;
    for (int64_t b = 0; b < nb; b++) {
        float tmp[QK_PQ4_1];
        std::memcpy(tmp, x + b * QK_PQ4_1, sizeof(tmp));
        ref_fwht128(tmp);

        float sum2 = 0.0f;
        for (int j = 0; j < QK_PQ4_1; j++) {
            sum2 += tmp[j] * tmp[j];
        }
        const float r = std::sqrt(sum2);
        if (r == 0.0f) {
            std::memset(&y[b], 0, sizeof(block_pq4_1));
            continue;
        }
        const float inv_r = 1.0f / r;
        float amax = 0.0f;
        for (int j = 0; j < QK_PQ4_1; j++) {
            tmp[j] *= inv_r;
            const float a = std::fabs(tmp[j]);
            if (a > amax) {
                amax = a;
            }
        }
        const float d  = amax / 7.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].dr = ggml_fp32_to_fp16(d * r);
        for (int j = 0; j < QK_PQ4_1 / 2; j++) {
            int q0 = (int) std::round(tmp[j] * id);
            int q1 = (int) std::round(tmp[j + QK_PQ4_1 / 2] * id);
            if (q0 < -8) q0 = -8; else if (q0 > 7) q0 = 7;
            if (q1 < -8) q1 = -8; else if (q1 > 7) q1 = 7;
            y[b].qs[j] = (uint8_t) ((q0 + 8) | ((q1 + 8) << 4));
        }
    }
}

static double calc_sqnr_db(const std::vector<float> & ref, const std::vector<float> & est,
                           const std::vector<float> * weights = nullptr) {
    double sig = 0.0;
    double err = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        const double w = weights ? (double) (*weights)[i] : 1.0;
        const double r = (double) ref[i];
        const double d = r - (double) est[i];
        sig += w * r * r;
        err += w * d * d;
    }
    return 10.0 * std::log10(sig / (err > 1e-30 ? err : 1e-30));
}

int main() {
    std::mt19937 rng(20261227);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    const int64_t nrow = 256;
    const int64_t ncol = 512;
    const int64_t ntot = nrow * ncol;

    std::vector<float> x_g(ncol), x_b(ncol);
    for (int64_t k = 0; k < ncol; k++) {
        x_g[k] = nd(rng);
        x_b[k] = nd(rng) + 0.5f;
    }

    // 1. SQNR & biased-activation MatVec improvement across distributions
    struct Case {
        const char * name;
        float        mean;
        float        outlier_p;
        double       min_w_gain_db;
    };
    const Case cases[] = {
        { "gaussian",     0.0f, 0.00f, 1.2 },
        { "biased_0.5",   0.5f, 0.00f, 1.0 },
        { "heavy_tail",   0.0f, 0.05f, 1.2 },
        { "biased_heavy", 0.5f, 0.05f, 1.0 },
    };

    int neg_dr_count = 0;
    for (const auto & tc : cases) {
        std::vector<float> w(ntot);
        for (int64_t i = 0; i < ntot; i++) {
            float v = nd(rng) + tc.mean;
            if (ud(rng) < tc.outlier_p) {
                v *= 6.0f;
            }
            w[i] = v;
        }

        std::vector<block_pq4_1> b_old(ntot / QK_PQ4_1);
        std::vector<block_pq4_1> b_new(ntot / QK_PQ4_1);
        legacy_quantize_pq4_1(w.data(), b_old.data(), ntot);
        quantize_row_pq4_1_ref(w.data(), b_new.data(), ntot);

        for (const auto & blk : b_new) {
            if (ggml_fp16_to_fp32(blk.dr) < 0.0f) {
                neg_dr_count++;
            }
        }

        std::vector<float> w_old(ntot), w_new(ntot);
        dequantize_row_pq4_1(b_old.data(), w_old.data(), ntot);
        dequantize_row_pq4_1(b_new.data(), w_new.data(), ntot);

        const double sqnr_w_old = calc_sqnr_db(w, w_old);
        const double sqnr_w_new = calc_sqnr_db(w, w_new);

        std::vector<float> yg_ref(nrow), yg_old(nrow), yg_new(nrow);
        std::vector<float> yb_ref(nrow), yb_old(nrow), yb_new(nrow);
        for (int64_t r = 0; r < nrow; r++) {
            double sg = 0, sg_o = 0, sg_n = 0;
            double sb = 0, sb_o = 0, sb_n = 0;
            for (int64_t k = 0; k < ncol; k++) {
                sg   += w[r * ncol + k]     * x_g[k];
                sg_o += w_old[r * ncol + k] * x_g[k];
                sg_n += w_new[r * ncol + k] * x_g[k];
                sb   += w[r * ncol + k]     * x_b[k];
                sb_o += w_old[r * ncol + k] * x_b[k];
                sb_n += w_new[r * ncol + k] * x_b[k];
            }
            yg_ref[r] = (float) sg; yg_old[r] = (float) sg_o; yg_new[r] = (float) sg_n;
            yb_ref[r] = (float) sb; yb_old[r] = (float) sb_o; yb_new[r] = (float) sb_n;
        }
        const double mvg_old = calc_sqnr_db(yg_ref, yg_old);
        const double mvg_new = calc_sqnr_db(yg_ref, yg_new);
        const double mvb_old = calc_sqnr_db(yb_ref, yb_old);
        const double mvb_new = calc_sqnr_db(yb_ref, yb_new);

        std::printf("[pq4_1] %-12s W: %.2f -> %.2f (%+.2f dB) | MV(g): %.2f -> %.2f (%+.2f dB) | MV(b): %.2f -> %.2f (%+.2f dB)\n",
            tc.name, sqnr_w_old, sqnr_w_new, sqnr_w_new - sqnr_w_old,
            mvg_old, mvg_new, mvg_new - mvg_old,
            mvb_old, mvb_new, mvb_new - mvb_old);

        if (sqnr_w_new - sqnr_w_old < tc.min_w_gain_db) {
            std::fprintf(stderr, "FAIL: %s weight SQNR gain too small (%.2f dB)\n", tc.name, sqnr_w_new - sqnr_w_old);
            return 1;
        }
        if (mvg_new <= mvg_old || mvb_new <= mvb_old) {
            std::fprintf(stderr, "FAIL: %s matvec SQNR regressed (mvg: %.2f->%.2f, mvb: %.2f->%.2f)\n",
                tc.name, mvg_old, mvg_new, mvb_old, mvb_new);
            return 1;
        }
    }

    if (neg_dr_count == 0) {
        std::fprintf(stderr, "FAIL: expected signed negative dr scales to be utilized\n");
        return 1;
    }

    // 2. imatrix (quant_weights) refinement strictly improves weighted SQNR
    {
        std::vector<float> w(ntot), qw(ncol);
        for (int64_t i = 0; i < ntot; i++) {
            w[i] = nd(rng);
        }
        for (int64_t k = 0; k < ncol; k++) {
            qw[k] = (k % 16 == 0) ? 100.0f : 1.0f;
        }
        std::vector<float> qw_full(ntot);
        for (int64_t r = 0; r < nrow; r++) {
            std::memcpy(qw_full.data() + r * ncol, qw.data(), ncol * sizeof(float));
        }

        std::vector<block_pq4_1> b_unw(ntot / QK_PQ4_1);
        std::vector<block_pq4_1> b_wtd(ntot / QK_PQ4_1);
        const size_t sz_unw = quantize_pq4_1(w.data(), b_unw.data(), nrow, ncol, nullptr);
        const size_t sz_wtd = quantize_pq4_1(w.data(), b_wtd.data(), nrow, ncol, qw.data());
        if (sz_unw != (size_t) nrow * ggml_row_size(GGML_TYPE_PQ4_1, ncol) || sz_wtd != sz_unw) {
            std::fprintf(stderr, "FAIL: unexpected quantize_pq4_1 byte size\n");
            return 1;
        }

        std::vector<float> w_unw(ntot), w_wtd(ntot);
        dequantize_row_pq4_1(b_unw.data(), w_unw.data(), ntot);
        dequantize_row_pq4_1(b_wtd.data(), w_wtd.data(), ntot);
        const double wsqnr_unw = calc_sqnr_db(w, w_unw, &qw_full);
        const double wsqnr_wtd = calc_sqnr_db(w, w_wtd, &qw_full);
        std::printf("[pq4_1] imatrix      weighted SQNR: %.2f -> %.2f (%+.2f dB)\n",
            wsqnr_unw, wsqnr_wtd, wsqnr_wtd - wsqnr_unw);
        if (wsqnr_wtd - wsqnr_unw < 0.3) {
            std::fprintf(stderr, "FAIL: imatrix weighted SQNR did not improve sufficiently\n");
            return 1;
        }
    }

    // 3. ggml_vec_dot_pq4_1_f32 parity with signed negative dr
    {
        std::vector<float> w(ncol), x(ncol), w_dq(ncol);
        for (int64_t i = 0; i < ncol; i++) {
            w[i] = nd(rng) + 0.3f;
            x[i] = nd(rng);
        }
        std::vector<block_pq4_1> blk(ncol / QK_PQ4_1);
        quantize_row_pq4_1_ref(w.data(), blk.data(), ncol);
        dequantize_row_pq4_1(blk.data(), w_dq.data(), ncol);

        float dot_ref = 0.0f;
        for (int64_t i = 0; i < ncol; i++) {
            dot_ref += w_dq[i] * x[i];
        }
        float dot_vec = 0.0f;
        ggml_vec_dot_pq4_1_f32((int) ncol, &dot_vec, 0, blk.data(), 0, x.data(), 0, 1);
        const float err = std::fabs(dot_ref - dot_vec);
        const float tol = 1e-4f * std::max(1.0f, std::fabs(dot_ref));
        std::printf("[pq4_1] vec_dot      ref=%.6f vec=%.6f diff=%.3e\n", dot_ref, dot_vec, err);
        if (!std::isfinite(dot_vec) || err > tol) {
            std::fprintf(stderr, "FAIL: ggml_vec_dot_pq4_1_f32 mismatch (diff=%.3e > tol=%.3e)\n", err, tol);
            return 1;
        }
    }

    // 4. Edge cases: zeros, FP16-underflow subnormals, NaN/Inf, negative/NaN imatrix weights
    {
        std::vector<float> edge(4 * QK_PQ4_1, 0.0f);
        for (int j = 0; j < QK_PQ4_1; j++) {
            edge[QK_PQ4_1 + j] = 1e-20f * (j % 2 ? 1.0f : -1.0f);
        }
        edge[2 * QK_PQ4_1] = std::numeric_limits<float>::quiet_NaN();
        edge[3 * QK_PQ4_1] = std::numeric_limits<float>::infinity();

        std::vector<float> bad_qw(4 * QK_PQ4_1, -1.0f);
        bad_qw[0] = std::numeric_limits<float>::quiet_NaN();

        std::vector<block_pq4_1> b_edge(4);
        quantize_pq4_1(edge.data(), b_edge.data(), 1, 4 * QK_PQ4_1, bad_qw.data());

        std::vector<float> out(4 * QK_PQ4_1, 1.0f);
        dequantize_row_pq4_1(b_edge.data(), out.data(), 4 * QK_PQ4_1);
        for (size_t i = 0; i < out.size(); i++) {
            if (!std::isfinite(out[i]) || out[i] != 0.0f) {
                std::fprintf(stderr, "FAIL: edge case produced non-zero or non-finite output at %zu (%f)\n", i, out[i]);
                return 1;
            }
        }
    }

    std::printf("[pq4_1] ALL PASS (neg_dr_blocks=%d)\n", neg_dr_count);
    return 0;
}
