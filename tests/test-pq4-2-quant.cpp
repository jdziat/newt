#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-quants.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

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

    // 0. Verify ABI sizes, enum value, and row validation
    if ((int) GGML_TYPE_PQ4_2 != 210 ||
        sizeof(block_pq4_2) != 144 ||
        ggml_type_size(GGML_TYPE_PQ4_2) != 144 ||
        ggml_blck_size(GGML_TYPE_PQ4_2) != 256) {
        std::fprintf(stderr, "FAIL: unexpected PQ4_2 ABI enum/size/blck\n");
        return 1;
    }
    {
        std::vector<float> tmp_w(2 * QK_PQ4_2, 0.25f);
        std::vector<block_pq4_2> vblk(2);
        quantize_row_pq4_2_ref(tmp_w.data(), vblk.data(), 2 * QK_PQ4_2);
        if (!ggml_validate_row_data(GGML_TYPE_PQ4_2, vblk.data(), sizeof(block_pq4_2)) ||
            !ggml_validate_row_data(GGML_TYPE_PQ4_2, vblk.data(), 2 * sizeof(block_pq4_2))) {
            std::fprintf(stderr, "FAIL: ggml_validate_row_data rejected valid PQ4_2 row\n");
            return 1;
        }
        if (ggml_validate_row_data(GGML_TYPE_PQ4_2, vblk.data(), sizeof(block_pq4_2) - 1) ||
            ggml_validate_row_data(GGML_TYPE_PQ4_2, vblk.data(), sizeof(block_pq4_2) + 1) ||
            ggml_validate_row_data(GGML_TYPE_PQ4_2, vblk.data(), 1)) {
            std::fprintf(stderr, "FAIL: ggml_validate_row_data accepted truncated/non-multiple PQ4_2 row\n");
            return 1;
        }
        const float bad_f32[] = {
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
        };
        for (float bad : bad_f32) {
            block_pq4_2 b0 = vblk[0];
            b0.d[0] = bad;
            if (ggml_validate_row_data(GGML_TYPE_PQ4_2, &b0, sizeof(block_pq4_2))) {
                std::fprintf(stderr, "FAIL: ggml_validate_row_data accepted bad d[0]=%f\n", bad);
                return 1;
            }
            block_pq4_2 b1 = vblk[0];
            b1.d[1] = bad;
            if (ggml_validate_row_data(GGML_TYPE_PQ4_2, &b1, sizeof(block_pq4_2))) {
                std::fprintf(stderr, "FAIL: ggml_validate_row_data accepted bad d[1]=%f\n", bad);
                return 1;
            }
        }
    }

    // 1. Unweighted SQNR across Gaussian, Biased, Periodic/RoPE, Heavy-Tail, Laplace
    struct Case {
        const char * name;
        int          kind;
        double       min_sqnr_db;
    };
    const Case cases[] = {
        { "gaussian",   0, 22.7 },
        { "biased_0.5", 1, 22.7 },
        { "periodic",   2, 22.7 },
        { "heavy_tail", 3, 22.7 },
        { "laplace",    4, 22.7 },
    };

    for (const auto & tc : cases) {
        std::vector<float> w(ntot);
        for (int64_t i = 0; i < ntot; i++) {
            float v = 0.0f;
            if (tc.kind == 0) {
                v = nd(rng);
            } else if (tc.kind == 1) {
                v = nd(rng) + 0.5f;
            } else if (tc.kind == 2) {
                v = nd(rng) + 0.8f * std::cos((float) (i & 127) * 0.19634954f);
            } else if (tc.kind == 3) {
                v = nd(rng) * (ud(rng) < 0.02f ? 5.0f : 1.0f);
            } else {
                const float u = ud(rng) - 0.5f;
                v = (u >= 0.0f ? -1.0f : 1.0f) * std::log(1.0f - 2.0f * std::fabs(u) + 1e-7f);
            }
            w[i] = v;
        }

        std::vector<block_pq4_1> b1(ntot / QK_PQ4_1);
        std::vector<block_pq4_2> b2(ntot / QK_PQ4_2);
        quantize_row_pq4_1_ref(w.data(), b1.data(), ntot);
        quantize_row_pq4_2_ref(w.data(), b2.data(), ntot);

        std::vector<float> w1(ntot), w2(ntot);
        dequantize_row_pq4_1(b1.data(), w1.data(), ntot);
        dequantize_row_pq4_2(b2.data(), w2.data(), ntot);

        const double sq1 = calc_sqnr_db(w, w1);
        const double sq2 = calc_sqnr_db(w, w2);
        std::printf("[pq4_2] %-10s PQ4_1=%.2f dB  PQ4_2=%.2f dB (%+.2f dB)\n",
            tc.name, sq1, sq2, sq2 - sq1);

        if (sq2 < tc.min_sqnr_db || sq2 <= sq1 + 2.0) {
            std::fprintf(stderr, "FAIL: %s SQNR too low (PQ4_2=%.2f vs PQ4_1=%.2f)\n", tc.name, sq2, sq1);
            return 1;
        }
    }

    // 2. Rotated-Hessian imatrix LDLQ + 2-pass CD weighted SQNR gain
    {
        std::vector<float> w(ntot), qw(ncol, 1.0f);
        for (int64_t i = 0; i < ntot; i++) {
            w[i] = nd(rng);
        }
        // 5 outlier activation channels per 128-block with 100x-400x variance
        for (int64_t hb = 0; hb < ncol / 128; hb++) {
            qw[hb * 128 +  3] = 400.0f;
            qw[hb * 128 + 19] = 250.0f;
            qw[hb * 128 + 47] = 150.0f;
            qw[hb * 128 + 81] = 100.0f;
            qw[hb * 128 + 112] = 64.0f;
        }
        std::vector<float> qw_full(ntot);
        for (int64_t r = 0; r < nrow; r++) {
            std::memcpy(qw_full.data() + r * ncol, qw.data(), ncol * sizeof(float));
        }

        std::vector<block_pq4_2> b_unw(ntot / QK_PQ4_2);
        std::vector<block_pq4_2> b_ldlq(ntot / QK_PQ4_2);
        const size_t sz_unw  = quantize_pq4_2(w.data(), b_unw.data(),  nrow, ncol, nullptr);
        const size_t sz_ldlq = quantize_pq4_2(w.data(), b_ldlq.data(), nrow, ncol, qw.data());
        if (sz_unw != (size_t) nrow * ggml_row_size(GGML_TYPE_PQ4_2, ncol) || sz_ldlq != sz_unw) {
            std::fprintf(stderr, "FAIL: unexpected quantize_pq4_2 byte size\n");
            return 1;
        }

        std::vector<float> w_unw(ntot), w_ldlq(ntot);
        dequantize_row_pq4_2(b_unw.data(),  w_unw.data(),  ntot);
        dequantize_row_pq4_2(b_ldlq.data(), w_ldlq.data(), ntot);

        const double sq_unw  = calc_sqnr_db(w, w_unw,  &qw_full);
        const double sq_ldlq = calc_sqnr_db(w, w_ldlq, &qw_full);
        std::printf("[pq4_2] imatrix    unweighted=%.2f dB  LDLQ+CD=%.2f dB (%+.2f dB)\n",
            sq_unw, sq_ldlq, sq_ldlq - sq_unw);
        if (sq_ldlq - sq_unw < 3.5) {
            std::fprintf(stderr, "FAIL: imatrix LDLQ+CD gain too small (%.2f dB)\n", sq_ldlq - sq_unw);
            return 1;
        }
    }

    // 3. ggml_vec_dot_pq4_2_f32 (AVX-512 / scalar) exact parity vs dequantize_row_pq4_2
    {
        const int64_t k_test = 1024;
        std::vector<float> w(k_test), x(k_test), w_dq(k_test);
        for (int64_t i = 0; i < k_test; i++) {
            w[i] = nd(rng) + 0.35f;
            x[i] = nd(rng) - 0.25f;
        }
        std::vector<block_pq4_2> blk(k_test / QK_PQ4_2);
        quantize_row_pq4_2_ref(w.data(), blk.data(), k_test);
        dequantize_row_pq4_2(blk.data(), w_dq.data(), k_test);

        double dot_ref = 0.0;
        for (int64_t i = 0; i < k_test; i++) {
            dot_ref += (double) w_dq[i] * (double) x[i];
        }
        float dot_vec = 0.0f;
        ggml_vec_dot_pq4_2_f32((int) k_test, &dot_vec, 0, blk.data(), 0, x.data(), 0, 1);
        const double err = std::fabs(dot_ref - (double) dot_vec);
        const double tol = 1e-4 * std::max(1.0, std::fabs(dot_ref));
        std::printf("[pq4_2] vec_dot    ref=%.6f vec=%.6f diff=%.3e\n", dot_ref, (double) dot_vec, err);
        if (!std::isfinite(dot_vec) || err > tol) {
            std::fprintf(stderr, "FAIL: ggml_vec_dot_pq4_2_f32 mismatch (diff=%.3e > tol=%.3e)\n", err, tol);
            return 1;
        }
    }

    // 4. Edge cases: zeros, NaN, Inf, uniform/negative/NaN imatrix
    {
        std::vector<float> edge(2 * QK_PQ4_2, 0.0f);
        edge[QK_PQ4_2 + 5] = std::numeric_limits<float>::quiet_NaN();
        edge[QK_PQ4_2 + QK_PQ4_2_ROT + 7] = std::numeric_limits<float>::infinity();

        std::vector<float> bad_qw(2 * QK_PQ4_2, -1.0f);
        bad_qw[0] = std::numeric_limits<float>::quiet_NaN();

        std::vector<block_pq4_2> b_edge(2);
        quantize_pq4_2(edge.data(), b_edge.data(), 1, 2 * QK_PQ4_2, bad_qw.data());

        std::vector<float> out(2 * QK_PQ4_2, 1.0f);
        dequantize_row_pq4_2(b_edge.data(), out.data(), 2 * QK_PQ4_2);
        for (size_t i = 0; i < out.size(); i++) {
            if (!std::isfinite(out[i]) || out[i] != 0.0f) {
                std::fprintf(stderr, "FAIL: edge case non-zero/non-finite at %zu (%f)\n", i, out[i]);
                return 1;
            }
        }
    }

    // 5. Optional GPU backend numerical parity vs CPU across GET_ROWS, MUL_MAT, MUL_MAT_ID, and fusions
    ggml_backend_load_all();
    ggml_backend_dev_t gpu_dev = nullptr;
    {
        struct ggml_init_params probe_p = { 1024 * 1024, nullptr, true };
        struct ggml_context * probe_ctx = ggml_init(probe_p);
        ggml_tensor * probe_w = ggml_new_tensor_2d(probe_ctx, GGML_TYPE_PQ4_2, 256, 32);
        ggml_tensor * probe_x = ggml_new_tensor_2d(probe_ctx, GGML_TYPE_F32, 256, 1);
        ggml_tensor * probe_mm = ggml_mul_mat(probe_ctx, probe_w, probe_x);
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const enum ggml_backend_dev_type dtype = ggml_backend_dev_type(dev);
            if ((dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
                ggml_backend_dev_supports_op(dev, probe_mm)) {
                gpu_dev = dev;
                break;
            }
        }
        ggml_free(probe_ctx);
    }
    if (gpu_dev) {
        struct BackendGuard {
            ggml_backend_t b;
            ~BackendGuard() { if (b) ggml_backend_free(b); }
        };
        BackendGuard gpu_guard { ggml_backend_dev_init(gpu_dev, nullptr) };
        BackendGuard cpu_guard { ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr) };
        ggml_backend_t gpu = gpu_guard.b;
        ggml_backend_t cpu = cpu_guard.b;
        if (!gpu || !cpu) {
            std::fprintf(stderr, "FAIL: failed to initialize GPU or CPU backend for parity test\n");
            return 1;
        }
        {
            std::printf("[pq4_2] GPU parity on backend: %s\n", ggml_backend_name(gpu));

            auto check_vec = [](const char * label, const std::vector<float> & ref, const std::vector<float> & got,
                                double min_cos, double max_rel_l2) -> bool {
                double dot = 0.0, nr = 0.0, ng = 0.0, diff = 0.0;
                double max_abs = 0.0;
                for (size_t i = 0; i < ref.size(); i++) {
                    if (!std::isfinite(got[i])) {
                        std::fprintf(stderr, "FAIL [%s]: non-finite output at %zu\n", label, i);
                        return false;
                    }
                    const double r = ref[i], g = got[i];
                    dot  += r * g;
                    nr   += r * r;
                    ng   += g * g;
                    diff += (r - g) * (r - g);
                    max_abs = std::max(max_abs, std::fabs(r - g));
                }
                const double cos_sim = dot / (std::sqrt(nr * ng) + 1e-30);
                const double rel_l2  = std::sqrt(diff / (nr + 1e-30));
                std::printf("[pq4_2]   %-24s cos=%.6f rel_l2=%.4f max_abs=%.4e\n", label, cos_sim, rel_l2, max_abs);
                if (cos_sim < min_cos || rel_l2 > max_rel_l2) {
                    std::fprintf(stderr, "FAIL [%s]: cos=%.6f (<%.6f) or rel_l2=%.4f (>%.4f)\n",
                                 label, cos_sim, min_cos, rel_l2, max_rel_l2);
                    return false;
                }
                return true;
            };

            auto eval_case = [&](auto build_fn, const char * label, double min_cos, double max_rel_l2) -> bool {
                auto run_one = [&](ggml_backend_t be, std::vector<float> & out_vec) -> bool {
                    struct ggml_init_params p = { 64 * 1024 * 1024, nullptr, true };
                    struct ggml_context * ctx = ggml_init(p);
                    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> init_data;
                    ggml_tensor * res = build_fn(ctx, init_data);
                    struct ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, res);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    if (!buf) {
                        std::fprintf(stderr, "FAIL [%s]: backend %s buffer allocation failed\n",
                                     label, ggml_backend_name(be));
                        ggml_free(ctx);
                        return false;
                    }
                    for (auto & kv : init_data) {
                        ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size());
                    }
                    const enum ggml_status st = ggml_backend_graph_compute(be, gf);
                    if (st != GGML_STATUS_SUCCESS) {
                        std::fprintf(stderr, "FAIL [%s]: backend %s graph compute failed (status=%d)\n",
                                     label, ggml_backend_name(be), (int) st);
                        ggml_backend_buffer_free(buf);
                        ggml_free(ctx);
                        return false;
                    }
                    out_vec.resize(ggml_nelements(res));
                    ggml_backend_tensor_get(res, out_vec.data(), 0, out_vec.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return true;
                };
                std::vector<float> ref, got;
                if (!run_one(cpu, ref) || !run_one(gpu, got)) {
                    return false;
                }
                return check_vec(label, ref, got, min_cos, max_rel_l2);
            };

            auto make_pq4_2_bytes = [&](int64_t K, int64_t N, int64_t ne2 = 1) {
                const int64_t total = K * N * ne2;
                std::vector<float> wf(total);
                for (int64_t i = 0; i < total; i++) wf[i] = nd(rng) * 0.5f + 0.1f;
                std::vector<uint8_t> bytes(ggml_row_size(GGML_TYPE_PQ4_2, K) * N * ne2);
                quantize_row_pq4_2_ref(wf.data(), reinterpret_cast<block_pq4_2 *>(bytes.data()), total);
                return bytes;
            };
            auto make_f32_bytes = [&](int64_t count, float scale = 1.0f) {
                std::vector<uint8_t> bytes(count * sizeof(float));
                float * fp = reinterpret_cast<float *>(bytes.data());
                for (int64_t i = 0; i < count; i++) fp[i] = nd(rng) * scale;
                return bytes;
            };

            // 5a. GET_ROWS (get_rows_pq4_2_f32)
            {
                const int64_t K = 512, N = 64, M = 7;
                auto w_bytes = make_pq4_2_bytes(K, N);
                std::vector<uint8_t> idx_bytes(M * sizeof(int32_t));
                int32_t * ip = reinterpret_cast<int32_t *>(idx_bytes.data());
                for (int64_t i = 0; i < M; i++) ip[i] = (int32_t) ((i * 11 + 3) % N);
                if (!eval_case([&](ggml_context * ctx, auto & init_data) {
                        ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, K, N);
                        ggml_tensor * I = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, M);
                        init_data.push_back({ W, w_bytes });
                        init_data.push_back({ I, idx_bytes });
                        return ggml_get_rows(ctx, W, I);
                    }, "get_rows_pq4_2", 0.999999, 1e-4)) {
                    return 1;
                }
            }

            auto eval_case_multi = [&](auto build_fn, const char * label, double min_cos, double max_rel_l2) -> bool {
                auto run_one = [&](ggml_backend_t be, std::vector<float> & out_vec) -> bool {
                    struct ggml_init_params p = { 96 * 1024 * 1024, nullptr, true };
                    struct ggml_context * ctx = ggml_init(p);
                    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> init_data;
                    std::vector<ggml_tensor *> outs = build_fn(ctx, init_data);
                    struct ggml_cgraph * gf = ggml_new_graph(ctx);
                    for (ggml_tensor * o : outs) {
                        ggml_build_forward_expand(gf, o);
                    }
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    if (!buf) {
                        std::fprintf(stderr, "FAIL [%s]: backend %s buffer allocation failed\n",
                                     label, ggml_backend_name(be));
                        ggml_free(ctx);
                        return false;
                    }
                    for (auto & kv : init_data) {
                        ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size());
                    }
                    const enum ggml_status st = ggml_backend_graph_compute(be, gf);
                    if (st != GGML_STATUS_SUCCESS) {
                        std::fprintf(stderr, "FAIL [%s]: backend %s graph compute failed (status=%d)\n",
                                     label, ggml_backend_name(be), (int) st);
                        ggml_backend_buffer_free(buf);
                        ggml_free(ctx);
                        return false;
                    }
                    out_vec.clear();
                    for (ggml_tensor * o : outs) {
                        const size_t n = (size_t) ggml_nelements(o);
                        const size_t off = out_vec.size();
                        out_vec.resize(off + n);
                        ggml_backend_tensor_get(o, out_vec.data() + off, 0, n * sizeof(float));
                    }
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return true;
                };
                std::vector<float> ref, got;
                if (!run_one(cpu, ref) || !run_one(gpu, got)) {
                    return false;
                }
                return check_vec(label, ref, got, min_cos, max_rel_l2);
            };

            // 5b. Dense MUL_MAT across decode, multi-token verify, and prefill paths
            const struct { const char * name; int64_t K; int64_t N; int64_t M; int64_t ne2; } mm_cases[] = {
                { "mul_mat_M1_vec1",      1024,  64,  1, 1 },
                { "mul_mat_M1_r2_w1",     1024, 192,  1, 1 },
                { "mul_mat_M1_k512_r4",    512, 512,  1, 1 },
                { "mul_mat_M1_r2_wg128",  1024, 512,  1, 1 },
                { "mul_mat_M1_r2_oddK",    768, 512,  1, 1 },
                { "mul_mat_M1_r2_3d",      512, 256,  1, 2 },
                { "mul_mat_M5_m8",        1024, 256,  5, 1 },
                { "mul_mat_M7_m8_oddK",    768, 256,  7, 1 },
                { "mul_mat_M12_verify",    512, 256, 12, 1 },
                { "mul_mat_M16_wmma64",    512, 256, 16, 1 },
                { "mul_mat_M64_wmma128",   512, 640, 64, 1 },
            };
            for (const auto & mc : mm_cases) {
                auto w_bytes = make_pq4_2_bytes(mc.K, mc.N, mc.ne2);
                auto x_bytes = make_f32_bytes(mc.K * mc.M * mc.ne2);
                if (!eval_case([&](ggml_context * ctx, auto & init_data) {
                        ggml_tensor * W = (mc.ne2 == 1)
                            ? ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, mc.K, mc.N)
                            : ggml_new_tensor_3d(ctx, GGML_TYPE_PQ4_2, mc.K, mc.N, mc.ne2);
                        ggml_tensor * X = (mc.ne2 == 1)
                            ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mc.K, mc.M)
                            : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, mc.K, mc.M, mc.ne2);
                        init_data.push_back({ W, w_bytes });
                        init_data.push_back({ X, x_bytes });
                        return ggml_mul_mat(ctx, W, X);
                    }, mc.name, 0.9990, 0.04)) {
                    return 1;
                }
            }

            // 5b2. Fused dense MUL_MAT + SCALE + SILU (Pattern 7A vec1/r2_w1)
            {
                const int64_t K = 1024, N = 128, M = 1;
                auto w_bytes = make_pq4_2_bytes(K, N);
                auto x_bytes = make_f32_bytes(K * M);
                if (!eval_case([&](ggml_context * ctx, auto & init_data) {
                        ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, K, N);
                        ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                        init_data.push_back({ W, w_bytes });
                        init_data.push_back({ X, x_bytes });
                        return ggml_silu(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, W, X), 0.125f));
                    }, "fused_mm_scale_silu", 0.9990, 0.04)) {
                    return 1;
                }
            }

            // 5b3. Fused dense MUL_MAT + SWIGLU (mul_mat_glu_pq4_2_q8)
            {
                const int64_t K = 1024, N = 256, M = 1;
                auto wg_bytes = make_pq4_2_bytes(K, N);
                auto wu_bytes = make_pq4_2_bytes(K, N);
                auto x_bytes  = make_f32_bytes(K * M);
                if (!eval_case([&](ggml_context * ctx, auto & init_data) {
                        ggml_tensor * WG = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, K, N);
                        ggml_tensor * WU = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, K, N);
                        ggml_tensor * X  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                        init_data.push_back({ WG, wg_bytes });
                        init_data.push_back({ WU, wu_bytes });
                        init_data.push_back({ X, x_bytes });
                        ggml_tensor * g = ggml_mul_mat(ctx, WG, X);
                        ggml_tensor * u = ggml_mul_mat(ctx, WU, X);
                        return ggml_swiglu_split(ctx, g, u);
                    }, "fused_dense_glu_M1", 0.9985, 0.05)) {
                    return 1;
                }
            }

            // 5b4. Fused 3-output and 4-output QKV across M=1 (r2), M=5 (m8), M=16 (wmma64), M=64 (wmma128)
            {
                const struct { const char * name; int cnt; int64_t K; int64_t M; int64_t ns[4]; } qkv_cases[] = {
                    { "qkv3_M1_r2",       3, 512,  1, { 192, 128, 128,   0 } },
                    { "qkv4_M1_r2",       4, 512,  1, { 256, 128, 128,  64 } },
                    { "qkv4_M5_m8",       4, 512,  5, { 256, 128, 128,  64 } },
                    { "qkv4_M16_wmma64",  4, 512, 16, { 256, 128, 128,  64 } },
                    { "qkv4_M64_wmma128", 4, 512, 64, { 256, 128, 128, 128 } },
                };
                for (const auto & qc : qkv_cases) {
                    std::vector<uint8_t> wb[4];
                    for (int k = 0; k < qc.cnt; ++k) wb[k] = make_pq4_2_bytes(qc.K, qc.ns[k]);
                    auto xb = make_f32_bytes(qc.K * qc.M);
                    if (!eval_case_multi([&](ggml_context * ctx, auto & init_data) {
                            ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, qc.K, qc.M);
                            init_data.push_back({ X, xb });
                            std::vector<ggml_tensor *> outs;
                            for (int k = 0; k < qc.cnt; ++k) {
                                ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, qc.K, qc.ns[k]);
                                init_data.push_back({ W, wb[k] });
                                outs.push_back(ggml_mul_mat(ctx, W, X));
                            }
                            return outs;
                        }, qc.name, 0.9990, 0.04)) {
                        return 1;
                    }
                }
            }

            // 5c. Fused RMS_NORM(2048)*w -> MUL_MAT(PQ4_2) (tests rms_norm_fused_2048_q8_pq128r_f32 + cache hit)
            {
                const int64_t K = 2048, N = 256, M = 16;
                auto w_bytes  = make_pq4_2_bytes(K, N);
                auto x_bytes  = make_f32_bytes(K * M);
                auto nw_bytes = make_f32_bytes(K, 0.5f);
                if (!eval_case([&](ggml_context * ctx, auto & init_data) {
                        ggml_tensor * W  = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, K, N);
                        ggml_tensor * X  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                        ggml_tensor * NW = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
                        init_data.push_back({ W, w_bytes });
                        init_data.push_back({ X, x_bytes });
                        init_data.push_back({ NW, nw_bytes });
                        ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, X, 1e-6f), NW);
                        return ggml_mul_mat(ctx, W, xn);
                    }, "fused_rms2048_mm", 0.9990, 0.04)) {
                    return 1;
                }
            }

            // 5d. Fused SWIGLU -> MUL_MAT(PQ4_2) (tests glu_2d_q8_pq128r_f32 + cache hit)
            {
                const int64_t K = 512, N = 256, M = 16;
                auto w_bytes = make_pq4_2_bytes(K, N);
                auto g_bytes = make_f32_bytes(K * M);
                auto u_bytes = make_f32_bytes(K * M);
                if (!eval_case([&](ggml_context * ctx, auto & init_data) {
                        ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, K, N);
                        ggml_tensor * G = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                        ggml_tensor * U = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                        init_data.push_back({ W, w_bytes });
                        init_data.push_back({ G, g_bytes });
                        init_data.push_back({ U, u_bytes });
                        return ggml_mul_mat(ctx, W, ggml_swiglu_split(ctx, G, U));
                    }, "fused_swiglu_mm", 0.9990, 0.04)) {
                    return 1;
                }
            }

            // 5e. MoE MUL_MAT_ID: decode (T=1), verify (T=5, T=12), prefill (T=24, T=72)
            const int64_t moe_toks[] = { 1, 5, 12, 24, 72 };
            for (int64_t T : moe_toks) {
                const int64_t K = (T == 1) ? 768 : 512;
                const int64_t N = 128, n_exp = 8, n_used = 2;
                auto wg_bytes = make_pq4_2_bytes(K, N, n_exp);
                auto wu_bytes = make_pq4_2_bytes(K, N, n_exp);
                auto x_bytes  = make_f32_bytes(K * T);
                std::vector<uint8_t> ids_bytes(n_used * T * sizeof(int32_t));
                int32_t * ip = reinterpret_cast<int32_t *>(ids_bytes.data());
                for (int64_t t = 0; t < T; t++) {
                    ip[t * n_used + 0] = (int32_t) ((t * 3) % n_exp);
                    ip[t * n_used + 1] = (int32_t) ((t * 3 + 5) % n_exp);
                }
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "moe_id_T%lld", (long long) T);
                if (!eval_case([&](ggml_context * ctx, auto & init_data) {
                        ggml_tensor * W = ggml_new_tensor_3d(ctx, GGML_TYPE_PQ4_2, K, N, n_exp);
                        ggml_tensor * X = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
                        ggml_tensor * I = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T);
                        init_data.push_back({ W, wg_bytes });
                        init_data.push_back({ X, x_bytes });
                        init_data.push_back({ I, ids_bytes });
                        return ggml_mul_mat_id(ctx, W, X, I);
                    }, lbl, 0.9990, 0.04)) {
                    return 1;
                }
                if (T >= 24) {
                    std::snprintf(lbl, sizeof(lbl), "moe_glu_T%lld", (long long) T);
                    if (!eval_case([&](ggml_context * ctx, auto & init_data) {
                            ggml_tensor * WG = ggml_new_tensor_3d(ctx, GGML_TYPE_PQ4_2, K, N, n_exp);
                            ggml_tensor * WU = ggml_new_tensor_3d(ctx, GGML_TYPE_PQ4_2, K, N, n_exp);
                            ggml_tensor * X  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
                            ggml_tensor * I  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T);
                            init_data.push_back({ WG, wg_bytes });
                            init_data.push_back({ WU, wu_bytes });
                            init_data.push_back({ X, x_bytes });
                            init_data.push_back({ I, ids_bytes });
                            ggml_tensor * g = ggml_mul_mat_id(ctx, WG, X, I);
                            ggml_tensor * u = ggml_mul_mat_id(ctx, WU, X, I);
                        return ggml_swiglu_split(ctx, g, u);
                    }, lbl, 0.9985, 0.05)) {
                        return 1;
                    }
                }
            }

            auto eval_case_ordered = [&](auto build_fn, const char * label, double min_cos, double max_rel_l2) -> bool {
                auto run_one = [&](ggml_backend_t be, std::vector<float> & out_vec) -> bool {
                    struct ggml_init_params p = { 96 * 1024 * 1024, nullptr, true };
                    struct ggml_context * ctx = ggml_init(p);
                    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> init_data;
                    struct ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_tensor * res = build_fn(ctx, gf, init_data);
                    ggml_build_forward_expand(gf, res);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    if (!buf) {
                        std::fprintf(stderr, "FAIL [%s]: backend %s buffer allocation failed\n",
                                     label, ggml_backend_name(be));
                        ggml_free(ctx);
                        return false;
                    }
                    for (auto & kv : init_data) {
                        ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size());
                    }
                    const enum ggml_status st = ggml_backend_graph_compute(be, gf);
                    if (st != GGML_STATUS_SUCCESS) {
                        std::fprintf(stderr, "FAIL [%s]: backend %s graph compute failed (status=%d)\n",
                                     label, ggml_backend_name(be), (int) st);
                        ggml_backend_buffer_free(buf);
                        ggml_free(ctx);
                        return false;
                    }
                    out_vec.resize(ggml_nelements(res));
                    ggml_backend_tensor_get(res, out_vec.data(), 0, out_vec.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return true;
                };
                std::vector<float> ref, got;
                if (!run_one(cpu, ref) || !run_one(gpu, got)) {
                    return false;
                }
                return check_vec(label, ref, got, min_cos, max_rel_l2);
            };

            // 5f. MoE Pattern 19D (K=512 bias + super-expert blend via id_k512_r8_lds)
            {
                const int64_t K = 512, N = 256, n_exp = 8, n_used = 4, n_se = 2;
                auto w_bytes   = make_pq4_2_bytes(K, N, n_exp);
                auto sew_bytes = make_pq4_2_bytes(K, N, n_se);
                auto x_bytes   = make_f32_bytes(K);
                auto b_bytes   = make_f32_bytes(N * n_exp, 0.25f);
                std::vector<uint8_t> ids_bytes(n_used * sizeof(int32_t));
                std::vector<uint8_t> seids_bytes(n_se * sizeof(int32_t));
                int32_t * ip = reinterpret_cast<int32_t *>(ids_bytes.data());
                ip[0] = 1; ip[1] = 2; ip[2] = 5; ip[3] = 7;
                int32_t * sp = reinterpret_cast<int32_t *>(seids_bytes.data());
                sp[0] = 2; sp[1] = 6;
                if (!eval_case_ordered([&](ggml_context * ctx, ggml_cgraph * gf, auto & init_data) {
                        ggml_tensor * W     = ggml_new_tensor_3d(ctx, GGML_TYPE_PQ4_2, K, N, n_exp);
                        ggml_tensor * SEW   = ggml_new_tensor_3d(ctx, GGML_TYPE_PQ4_2, K, N, n_se);
                        ggml_tensor * X     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
                        ggml_tensor * B     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_exp);
                        ggml_tensor * IDS   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                        ggml_tensor * SEIDS = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_se);
                        init_data.push_back({ W, w_bytes });
                        init_data.push_back({ SEW, sew_bytes });
                        init_data.push_back({ X, x_bytes });
                        init_data.push_back({ B, b_bytes });
                        init_data.push_back({ IDS, ids_bytes });
                        init_data.push_back({ SEIDS, seids_bytes });
                        ggml_tensor * mm     = ggml_mul_mat_id(ctx, W, X, IDS);
                        ggml_tensor * id1    = ggml_reshape_1d(ctx, IDS, n_used);
                        ggml_tensor * br     = ggml_get_rows(ctx, B, id1);
                        ggml_tensor * b3     = ggml_reshape_3d(ctx, br, N, n_used, 1);
                        ggml_tensor * y_base = ggml_add(ctx, mm, b3);
                        ggml_tensor * se_s   = ggml_super_expert_route_ids(ctx, IDS, SEIDS);
                        ggml_tensor * y_se   = ggml_mul_mat_id(ctx, SEW, X, se_s);
                        ggml_tensor * se_m   = ggml_super_expert_route_mask(ctx, IDS, SEIDS);
                        ggml_tensor * m1     = ggml_mul(ctx, y_se, se_m);
                        ggml_tensor * inv_m  = ggml_scale_bias(ctx, se_m, -1.0f, 1.0f);
                        ggml_tensor * m2     = ggml_mul(ctx, y_base, inv_m);
                        ggml_tensor * out    = ggml_add(ctx, m1, m2);
                        ggml_build_forward_expand(gf, y_base);
                        ggml_build_forward_expand(gf, y_se);
                        ggml_build_forward_expand(gf, m1);
                        ggml_build_forward_expand(gf, m2);
                        return out;
                    }, "moe_p19d_k512_se", 0.9990, 0.04)) {
                    return 1;
                }
            }

            // 5g. MoE Pattern 19E (K=1024 fused gate+up+bias+SE+SiLU via id_glu_bias_se_r2)
            {
                const int64_t K = 1024, N = 128, n_exp = 8, n_used = 4, n_se = 2;
                auto wg_bytes   = make_pq4_2_bytes(K, N, n_exp);
                auto wu_bytes   = make_pq4_2_bytes(K, N, n_exp);
                auto seg_bytes  = make_pq4_2_bytes(K, N, n_se);
                auto seu_bytes  = make_pq4_2_bytes(K, N, n_se);
                auto x_bytes    = make_f32_bytes(K);
                auto bg_bytes   = make_f32_bytes(N * n_exp, 0.25f);
                auto bu_bytes   = make_f32_bytes(N * n_exp, 0.25f);
                std::vector<uint8_t> ids_bytes(n_used * sizeof(int32_t));
                std::vector<uint8_t> seids_bytes(n_se * sizeof(int32_t));
                int32_t * ip = reinterpret_cast<int32_t *>(ids_bytes.data());
                ip[0] = 0; ip[1] = 2; ip[2] = 4; ip[3] = 7;
                int32_t * sp = reinterpret_cast<int32_t *>(seids_bytes.data());
                sp[0] = 2; sp[1] = 6;
                if (!eval_case_ordered([&](ggml_context * ctx, ggml_cgraph * gf, auto & init_data) {
                        ggml_tensor * WG    = ggml_new_tensor_3d(ctx, GGML_TYPE_PQ4_2, K, N, n_exp);
                        ggml_tensor * WU    = ggml_new_tensor_3d(ctx, GGML_TYPE_PQ4_2, K, N, n_exp);
                        ggml_tensor * SEG   = ggml_new_tensor_3d(ctx, GGML_TYPE_PQ4_2, K, N, n_se);
                        ggml_tensor * SEU   = ggml_new_tensor_3d(ctx, GGML_TYPE_PQ4_2, K, N, n_se);
                        ggml_tensor * X     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
                        ggml_tensor * BG    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_exp);
                        ggml_tensor * BU    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_exp);
                        ggml_tensor * IDS   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                        ggml_tensor * SEIDS = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_se);
                        init_data.push_back({ WG, wg_bytes });
                        init_data.push_back({ WU, wu_bytes });
                        init_data.push_back({ SEG, seg_bytes });
                        init_data.push_back({ SEU, seu_bytes });
                        init_data.push_back({ X, x_bytes });
                        init_data.push_back({ BG, bg_bytes });
                        init_data.push_back({ BU, bu_bytes });
                        init_data.push_back({ IDS, ids_bytes });
                        init_data.push_back({ SEIDS, seids_bytes });
                        auto build_branch = [&](ggml_tensor * W, ggml_tensor * B, ggml_tensor * SEW) {
                            ggml_tensor * mm     = ggml_mul_mat_id(ctx, W, X, IDS);
                            ggml_tensor * id1    = ggml_reshape_1d(ctx, IDS, n_used);
                            ggml_tensor * br     = ggml_get_rows(ctx, B, id1);
                            ggml_tensor * b3     = ggml_reshape_3d(ctx, br, N, n_used, 1);
                            ggml_tensor * y_base = ggml_add(ctx, mm, b3);
                            ggml_tensor * se_s   = ggml_super_expert_route_ids(ctx, IDS, SEIDS);
                            ggml_tensor * y_se   = ggml_mul_mat_id(ctx, SEW, X, se_s);
                            ggml_tensor * se_m   = ggml_super_expert_route_mask(ctx, IDS, SEIDS);
                            ggml_tensor * m1     = ggml_mul(ctx, y_se, se_m);
                            ggml_tensor * inv_m  = ggml_scale_bias(ctx, se_m, -1.0f, 1.0f);
                            ggml_tensor * m2     = ggml_mul(ctx, y_base, inv_m);
                            ggml_tensor * out    = ggml_add(ctx, m1, m2);
                            ggml_build_forward_expand(gf, y_base);
                            ggml_build_forward_expand(gf, y_se);
                            ggml_build_forward_expand(gf, m1);
                            ggml_build_forward_expand(gf, m2);
                            ggml_build_forward_expand(gf, out);
                            return out;
                        };
                        ggml_tensor * yg = build_branch(WG, BG, SEG);
                        ggml_tensor * yu = build_branch(WU, BU, SEU);
                        return ggml_swiglu_split(ctx, yg, yu);
                    }, "moe_p19e_glu_bias_se", 0.9985, 0.05)) {
                    return 1;
                }
            }

            // 5h. Hyper-Connection Pattern 7B (hc_up_gate_mean_pq4_2_q8 and q8out)
            {
                const int64_t K = 256, n_embd = 112, hc = 4, nt = 1;
                auto wup_bytes = make_pq4_2_bytes(K, n_embd * hc);
                auto lo_bytes  = make_f32_bytes(K * nt);
                auto xn_bytes  = make_f32_bytes(n_embd * hc * nt);
                auto w_bytes   = make_f32_bytes(hc * nt, 0.5f);
                if (!eval_case([&](ggml_context * ctx, auto & init_data) {
                        ggml_tensor * WUP = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, K, n_embd * hc);
                        ggml_tensor * LO  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, nt);
                        ggml_tensor * XN  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd * hc, nt);
                        ggml_tensor * W   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, hc, nt);
                        init_data.push_back({ WUP, wup_bytes });
                        init_data.push_back({ LO, lo_bytes });
                        init_data.push_back({ XN, xn_bytes });
                        init_data.push_back({ W, w_bytes });
                        ggml_tensor * n0 = ggml_mul_mat(ctx, WUP, LO);
                        ggml_tensor * n1 = ggml_sigmoid(ctx, n0);
                        ggml_tensor * n2 = ggml_mul(ctx, XN, n1);
                        ggml_tensor * n3 = ggml_reshape_3d(ctx, n2, n_embd, hc, nt);
                        return ggml_dsv4_moe_wsum(ctx, n3, W);
                    }, "hc_up_gate_mean_n112", 0.9990, 0.04)) {
                    return 1;
                }
            }
            {
                const int64_t K = 256, n_embd = 256, hc = 4, nt = 1, N_next = 128;
                auto wup_bytes   = make_pq4_2_bytes(K, n_embd * hc);
                auto wnext_bytes = make_pq4_2_bytes(n_embd, N_next);
                auto lo_bytes    = make_f32_bytes(K * nt);
                auto xn_bytes    = make_f32_bytes(n_embd * hc * nt);
                auto w_bytes     = make_f32_bytes(hc * nt, 0.5f);
                if (!eval_case([&](ggml_context * ctx, auto & init_data) {
                        ggml_tensor * WUP   = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, K, n_embd * hc);
                        ggml_tensor * WNEXT = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, n_embd, N_next);
                        ggml_tensor * LO    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, nt);
                        ggml_tensor * XN    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd * hc, nt);
                        ggml_tensor * W     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, hc, nt);
                        init_data.push_back({ WUP, wup_bytes });
                        init_data.push_back({ WNEXT, wnext_bytes });
                        init_data.push_back({ LO, lo_bytes });
                        init_data.push_back({ XN, xn_bytes });
                        init_data.push_back({ W, w_bytes });
                        ggml_tensor * n0 = ggml_mul_mat(ctx, WUP, LO);
                        ggml_tensor * n1 = ggml_sigmoid(ctx, n0);
                        ggml_tensor * n2 = ggml_mul(ctx, XN, n1);
                        ggml_tensor * n3 = ggml_reshape_3d(ctx, n2, n_embd, hc, nt);
                        ggml_tensor * n4 = ggml_dsv4_moe_wsum(ctx, n3, W);
                        return ggml_mul_mat(ctx, WNEXT, n4);
                    }, "hc_up_gate_mean_q8out", 0.9985, 0.05)) {
                    return 1;
                }
            }

            // 5i. Hyper-Connection Pattern 3B-HCUP-PQ4 (hc_up_pre_wmma_128x64_pq4_2_iu8 + inline q8_pq128r)
            {
                const int64_t K = 256, n_embd = 256, hc = 4, nt = 24, N_next = 128;
                auto wup_bytes   = make_pq4_2_bytes(K, n_embd * hc);
                auto wnext_bytes = make_pq4_2_bytes(n_embd, N_next);
                auto lo_bytes    = make_f32_bytes(K * nt);
                auto xn_bytes    = make_f32_bytes(n_embd * hc * nt);
                if (!eval_case([&](ggml_context * ctx, auto & init_data) {
                        ggml_tensor * WUP   = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, K, n_embd * hc);
                        ggml_tensor * WNEXT = ggml_new_tensor_2d(ctx, GGML_TYPE_PQ4_2, n_embd, N_next);
                        ggml_tensor * LO    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, nt);
                        ggml_tensor * XN    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);
                        init_data.push_back({ WUP, wup_bytes });
                        init_data.push_back({ WNEXT, wnext_bytes });
                        init_data.push_back({ LO, lo_bytes });
                        init_data.push_back({ XN, xn_bytes });
                        ggml_tensor * mm  = ggml_mul_mat(ctx, WUP, LO);
                        ggml_tensor * gr  = ggml_reshape_3d(ctx, mm, n_embd, hc, nt);
                        ggml_tensor * pre = ggml_dsv4_hc_pre_gated(ctx, XN, gr, 0.25f);
                        return ggml_mul_mat(ctx, WNEXT, pre);
                    }, "hc_up_pre_wmma_nt24", 0.9985, 0.05)) {
                    return 1;
                }
            }
        }
    }

    std::printf("[pq4_2] ALL PASS\n");
    return 0;
}
