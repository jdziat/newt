// Cross-backend unit test and microbenchmark for 3D/4D Cross-Expert & Cross-Layer Tucker MoE compression:
//   1. 3D per-expert core Tucker (u_e == nullptr, core [r_in, r_out, E]) for F32/F16/Q8_0,
//      n_x==1 and n_x==n_used, decode (n_tok=1, Mode 0 GGML_OP_TUCKER_CONTRACT) and prefill (n_tok=7).
//   2. 3D/4D mode-3/4 factorized core Tucker (u_e [r_e, E], core [r_in, r_out, r_e], r_e < E)
//      for decode (Mode 0 direct) and prefill (MUL_MAT + Mode 1 ggml_tucker_mode3_reduce), with/without scale.
//   3. Invalid expert IDs (-1 and >= n_expert) produce exact 0 without OOB or NaN (Mode 0 & Mode 1).
//   4. 4D cross-layer shared basis + Q8_0 core + residual + Super-Expert dense bypass.
//   5. Axis 5: Joint Gate+Up shared U_in projection reuse (z_in_cached).
//   6. Axis 3: Fused FLUTE + CSR + bias + pre-expanded Tucker + SE + SwiGLU and
//      Fused QTIP + CSR + bias + pre-expanded Tucker + SE + SwiGLU parity vs CPU reference.
//   7. Axis 4: Hoisted down.tucker.u_out outside MoE weighted sum (with & without Super-Experts).
//   8. Optional `--bench` microbenchmark comparing unfused baseline vs optimized Tucker 3D/4D.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama-graph.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

[[noreturn]] static void die(const char * msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

static void check_close(const char * label, const std::vector<float> & got, const std::vector<float> & ref, float tol) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL [%s]: size mismatch got=%zu ref=%zu\n", label, got.size(), ref.size());
        std::exit(1);
    }
    float max_abs = 0.0f;
    double sum_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            std::fprintf(stderr, "FAIL [%s]: non-finite at idx=%zu got=%f ref=%f\n", label, i, got[i], ref[i]);
            std::exit(1);
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_abs) {
            max_abs = d;
        }
        sum_sq += double(d) * double(d);
        ref_sq += double(ref[i]) * double(ref[i]);
    }
    const double rel_l2 = std::sqrt(sum_sq / std::max(1e-12, ref_sq));
    std::printf("  [PASS-CHK] %-52s max_abs=%.6f rel_l2=%.6f (tol=%.5f)\n", label, max_abs, rel_l2, tol);
    if (!std::isfinite(max_abs) || max_abs > tol) {
        std::fprintf(stderr, "FAIL [%s]: max_abs=%.6f > tol=%.6f\n", label, max_abs, tol);
        std::exit(1);
    }
}

static void fill_rand(std::vector<float> & v, std::mt19937 & rng, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    for (float & x : v) {
        x = dist(rng);
    }
}

static std::vector<float> set_tensor_f32_or_quant(ggml_tensor * t, const std::vector<float> & src) {
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, src.data(), 0, src.size() * sizeof(float));
        return src;
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(src.size());
        ggml_fp32_to_fp16_row(src.data(), tmp.data(), (int64_t) src.size());
        ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size() * sizeof(ggml_fp16_t));
        std::vector<float> deq(src.size());
        ggml_fp16_to_fp32_row(tmp.data(), deq.data(), (int64_t) src.size());
        return deq;
    } else if (t->type == GGML_TYPE_Q8_0) {
        const int64_t n_rows = ggml_nrows(t);
        const int64_t row_el = t->ne[0];
        std::vector<uint8_t> qbuf(ggml_nbytes(t));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), qbuf.data(), 0, n_rows, row_el, nullptr);
        ggml_backend_tensor_set(t, qbuf.data(), 0, qbuf.size());
        std::vector<float> deq(src.size());
        const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        traits->to_float(qbuf.data(), deq.data(), (int64_t) src.size());
        return deq;
    } else {
        die("unsupported tensor type in test helper");
    }
}

static std::vector<float> ref_tucker_mm_id(
        int64_t d_in, int64_t d_out, int64_t r_in, int64_t r_out, int64_t r_e, int64_t n_expert,
        int64_t n_x, int64_t n_used, int64_t n_tok,
        const std::vector<float> & u_in,
        const std::vector<float> & u_out,
        const std::vector<float> & core,
        const std::vector<float> * u_e,
        const std::vector<float> * scale,
        const std::vector<float> & x,
        const std::vector<int32_t> & ids) {
    std::vector<float> out((size_t) (d_out * n_used * n_tok), 0.0f);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int32_t e = ids[(size_t) (s + t * n_used)];
            if (e < 0 || e >= n_expert) {
                continue;
            }
            const int64_t xs = (n_x == 1) ? 0 : s;
            const float * x_ptr = x.data() + (xs + t * n_x) * d_in;

            std::vector<float> z_in((size_t) r_in, 0.0f);
            for (int64_t ri = 0; ri < r_in; ++ri) {
                double acc = 0.0;
                for (int64_t k = 0; k < d_in; ++k) {
                    acc += double(u_in[(size_t) (k + ri * d_in)]) * double(x_ptr[k]);
                }
                z_in[(size_t) ri] = float(acc);
            }

            std::vector<float> z_core((size_t) r_out, 0.0f);
            const double sc = scale ? double((*scale)[(size_t) e]) : 1.0;
            if (!u_e) {
                for (int64_t ro = 0; ro < r_out; ++ro) {
                    double acc = 0.0;
                    for (int64_t ri = 0; ri < r_in; ++ri) {
                        acc += double(core[(size_t) (ri + ro * r_in + e * r_in * r_out)]) * double(z_in[(size_t) ri]);
                    }
                    z_core[(size_t) ro] = float(acc * sc);
                }
            } else {
                for (int64_t ro = 0; ro < r_out; ++ro) {
                    double acc = 0.0;
                    for (int64_t m = 0; m < r_e; ++m) {
                        const double coef = double((*u_e)[(size_t) (m + e * r_e)]);
                        double cm = 0.0;
                        for (int64_t ri = 0; ri < r_in; ++ri) {
                            cm += double(core[(size_t) (ri + ro * r_in + m * r_in * r_out)]) * double(z_in[(size_t) ri]);
                        }
                        acc += coef * cm;
                    }
                    z_core[(size_t) ro] = float(acc * sc);
                }
            }

            for (int64_t o = 0; o < d_out; ++o) {
                double acc = 0.0;
                for (int64_t ro = 0; ro < r_out; ++ro) {
                    acc += double(u_out[(size_t) (ro + o * r_out)]) * double(z_core[(size_t) ro]);
                }
                out[(size_t) (o + (s + t * n_used) * d_out)] = float(acc);
            }
        }
    }
    return out;
}

static void run_tucker_case(
        ggml_backend_t backend, const char * backend_name, const char * case_name,
        int64_t d_in, int64_t d_out, int64_t r_in, int64_t r_out,
        int64_t n_expert, int64_t r_e, bool use_ue, bool use_scale,
        int64_t n_x, int64_t n_used, int64_t n_tok,
        ggml_type weight_type, float tol, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> h_u_in((size_t) (d_in * r_in));
    std::vector<float> h_u_out((size_t) (r_out * d_out));
    std::vector<float> h_core((size_t) (r_in * r_out * r_e));
    std::vector<float> h_ue((size_t) (r_e * n_expert));
    std::vector<float> h_scale((size_t) n_expert);
    std::vector<float> h_x((size_t) (d_in * n_x * n_tok));
    std::vector<int32_t> h_ids((size_t) (n_used * n_tok));

    fill_rand(h_u_in,  rng, 1.0f / std::sqrt(float(d_in)));
    fill_rand(h_u_out, rng, 1.0f / std::sqrt(float(r_out)));
    fill_rand(h_core,  rng, 1.0f / std::sqrt(float(r_in)));
    fill_rand(h_ue,    rng, 1.0f / std::sqrt(float(r_e)));
    fill_rand(h_x,     rng, 1.0f);
    for (int64_t e = 0; e < n_expert; ++e) {
        h_scale[(size_t) e] = (e == 0) ? 0.0f : (0.5f + 0.125f * float(e));
    }
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            h_ids[(size_t) (s + t * n_used)] = (int32_t) ((t * 3 + s * 5 + 1) % n_expert);
        }
    }

    ggml_init_params wp = { ggml_tensor_overhead() * 32, nullptr, /*no_alloc=*/true };
    ggml_context * wctx = ggml_init(wp);

    ggml_tensor * t_u_in  = ggml_new_tensor_2d(wctx, weight_type, d_in, r_in);
    ggml_tensor * t_u_out = ggml_new_tensor_2d(wctx, weight_type, r_out, d_out);
    ggml_tensor * t_core  = ggml_new_tensor_3d(wctx, weight_type, r_in, r_out, r_e);
    ggml_tensor * t_ue    = use_ue    ? ggml_new_tensor_2d(wctx, weight_type == GGML_TYPE_F32 ? GGML_TYPE_F32 : GGML_TYPE_F16, r_e, n_expert) : nullptr;
    ggml_tensor * t_scale = use_scale ? ggml_new_tensor_1d(wctx, weight_type == GGML_TYPE_F32 ? GGML_TYPE_F32 : GGML_TYPE_F16, n_expert) : nullptr;
    ggml_tensor * t_x     = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, d_in, n_x, n_tok);
    ggml_tensor * t_ids   = ggml_new_tensor_2d(wctx, GGML_TYPE_I32, n_used, n_tok);

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    if (!wbuf) {
        die("ggml_backend_alloc_ctx_tensors failed");
    }
    auto d_u_in  = set_tensor_f32_or_quant(t_u_in,  h_u_in);
    auto d_u_out = set_tensor_f32_or_quant(t_u_out, h_u_out);
    auto d_core  = set_tensor_f32_or_quant(t_core,  h_core);
    auto d_ue    = t_ue    ? set_tensor_f32_or_quant(t_ue,    h_ue)    : std::vector<float>{};
    auto d_scale = t_scale ? set_tensor_f32_or_quant(t_scale, h_scale) : std::vector<float>{};
    ggml_backend_tensor_set(t_x,   h_x.data(),   0, h_x.size()   * sizeof(float));
    ggml_backend_tensor_set(t_ids, h_ids.data(), 0, h_ids.size() * sizeof(int32_t));

    llama_tucker_linear tk{};
    tk.u_in  = t_u_in;
    tk.u_out = t_u_out;
    tk.core  = t_core;
    tk.u_e   = t_ue;
    tk.scale = t_scale;
    tk.d_in  = d_in;
    tk.d_out = d_out;

    ggml_init_params gp = { ggml_tensor_overhead() * 128 + ggml_graph_overhead(), nullptr, /*no_alloc=*/true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_tensor * y = llama_build_tucker_mm_id(gctx, tk, t_x, t_ids);
    ggml_build_forward_expand(gf, y);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(allocr, gf) || ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        die("graph compute failed");
    }

    std::vector<float> got((size_t) ggml_nelements(y));
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));
    auto ref = ref_tucker_mm_id(d_in, d_out, r_in, r_out, r_e, n_expert, n_x, n_used, n_tok,
                                d_u_in, d_u_out, d_core,
                                use_ue ? &d_ue : nullptr, use_scale ? &d_scale : nullptr,
                                h_x, h_ids);

    char lbl[128];
    std::snprintf(lbl, sizeof(lbl), "%s:%s", backend_name, case_name);
    check_close(lbl, got, ref, tol);

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

static void run_invalid_ids_test(ggml_backend_t backend, const char * backend_name) {
    // Verify Mode 0 direct (n_tok=2) and Mode 1 prefill reduce (n_tok=6) return exact 0 for invalid ids (-1, >= n_expert)
    const int64_t r_in = 64, r_out = 48, r_e = 4, n_expert = 8, n_used = 2;
    std::mt19937 rng(4242);

    for (int mode = 0; mode < 2; ++mode) {
        const int64_t n_tok = (mode == 0) ? 2 : 6;
        std::vector<float> h_core((size_t) (r_in * r_out * r_e));
        std::vector<float> h_zin((size_t) (r_in * n_tok));
        std::vector<float> h_ue((size_t) (r_e * n_expert));
        std::vector<float> h_sc((size_t) n_expert, 1.5f);
        std::vector<int32_t> h_ids((size_t) (n_used * n_tok), 0);
        fill_rand(h_core, rng, 0.2f);
        fill_rand(h_zin,  rng, 1.0f);
        fill_rand(h_ue,   rng, 0.5f);

        for (int64_t t = 0; t < n_tok; ++t) {
            h_ids[(size_t) (0 + t * n_used)] = (t % 2 == 0) ? -1 : (int32_t) n_expert;
            h_ids[(size_t) (1 + t * n_used)] = (int32_t) (t % n_expert);
        }

        ggml_init_params wp = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * wctx = ggml_init(wp);
        ggml_tensor * t_core = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, r_in, r_out, r_e);
        ggml_tensor * t_zin  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, r_in, 1, n_tok);
        ggml_tensor * t_ue   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, r_e, n_expert);
        ggml_tensor * t_sc   = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n_expert);
        ggml_tensor * t_ids  = ggml_new_tensor_2d(wctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        if (!wbuf) { die("invalid_ids alloc failed"); }

        ggml_backend_tensor_set(t_core, h_core.data(), 0, h_core.size() * sizeof(float));
        ggml_backend_tensor_set(t_zin,  h_zin.data(),  0, h_zin.size()  * sizeof(float));
        ggml_backend_tensor_set(t_ue,   h_ue.data(),   0, h_ue.size()   * sizeof(float));
        ggml_backend_tensor_set(t_sc,   h_sc.data(),   0, h_sc.size()   * sizeof(float));
        ggml_backend_tensor_set(t_ids,  h_ids.data(),  0, h_ids.size()  * sizeof(int32_t));

        ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * y = nullptr;
        if (mode == 0) {
            y = ggml_tucker_core_contract(gctx, t_core, t_zin, t_ids, t_ue, t_sc);
        } else {
            ggml_tensor * core_2d = ggml_reshape_2d(gctx, t_core, r_in, r_out * r_e);
            ggml_tensor * zin_2d  = ggml_reshape_2d(gctx, t_zin, r_in, n_tok);
            ggml_tensor * all_c   = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, core_2d, zin_2d), r_out * r_e, 1, n_tok);
            y = ggml_tucker_mode3_reduce(gctx, all_c, t_ue, t_ids, t_sc, r_out);
        }
        ggml_build_forward_expand(gf, y);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(allocr, gf) || ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            die("invalid_ids compute failed");
        }

        std::vector<float> got((size_t) ggml_nelements(y));
        ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));

        std::vector<float> ref(got.size(), 0.0f);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_used; ++s) {
                const int32_t e = h_ids[(size_t) (s + t * n_used)];
                if (e < 0 || e >= n_expert) { continue; }
                for (int64_t ro = 0; ro < r_out; ++ro) {
                    double acc = 0.0;
                    for (int64_t m = 0; m < r_e; ++m) {
                        double cm = 0.0;
                        for (int64_t ri = 0; ri < r_in; ++ri) {
                            cm += double(h_core[(size_t) (ri + ro * r_in + m * r_in * r_out)]) * double(h_zin[(size_t) (ri + t * r_in)]);
                        }
                        acc += double(h_ue[(size_t) (m + e * r_e)]) * cm;
                    }
                    ref[(size_t) (ro + (s + t * n_used) * r_out)] = float(acc * double(h_sc[(size_t) e]));
                }
            }
        }
        // Verify invalid slots (-1, >= n_expert) are EXACTLY 0.0f before checking valid slots (TF32-safe for Mode 1)
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t ro = 0; ro < r_out; ++ro) {
                const float v = got[(size_t) (ro + (0 + t * n_used) * r_out)];
                if (v != 0.0f) {
                    std::fprintf(stderr, "FAIL [%s:invalid_ids_mode%d]: non-zero invalid slot at t=%lld ro=%lld: %f\n",
                                 backend_name, mode, (long long) t, (long long) ro, v);
                    std::exit(1);
                }
            }
        }
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "%s:invalid_ids_mode%d", backend_name, mode);
        check_close(lbl, got, ref, mode == 0 ? 1e-4f : 1e-2f);

        ggml_gallocr_free(allocr);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }
}

static void run_4d_shared_residual_se_test(ggml_backend_t backend, const char * backend_name) {
    const int64_t d_in = 128, d_out = 96, r_in = 32, r_out = 32, r_e = 4, n_expert = 8;
    const int64_t n_used = 2, n_tok = 4;
    std::mt19937 rng(777);

    std::vector<float> h_u_in((size_t) (d_in * r_in));
    std::vector<float> h_u_out((size_t) (r_out * d_out));
    std::vector<float> h_core((size_t) (r_in * r_out * r_e));
    std::vector<float> h_ue_l0((size_t) (r_e * n_expert));
    std::vector<float> h_ue_l1((size_t) (r_e * n_expert));
    std::vector<float> h_res_l0((size_t) (d_in * d_out * n_expert));
    std::vector<float> h_res_l1((size_t) (d_in * d_out * n_expert));
    std::vector<float> h_se_w((size_t) (d_in * d_out));
    std::vector<float> h_x((size_t) (d_in * n_tok));
    std::vector<int32_t> h_se_ids = { 2 };
    std::vector<int32_t> h_ids    = { 2, 5,  1, 2,  0, 7,  3, 4 };

    fill_rand(h_u_in,   rng, 1.0f / std::sqrt(float(d_in)));
    fill_rand(h_u_out,  rng, 1.0f / std::sqrt(float(r_out)));
    fill_rand(h_core,   rng, 1.0f / std::sqrt(float(r_in)));
    fill_rand(h_ue_l0,  rng, 1.0f / std::sqrt(float(r_e)));
    fill_rand(h_ue_l1,  rng, 1.0f / std::sqrt(float(r_e)));
    fill_rand(h_res_l0, rng, 0.25f / std::sqrt(float(d_in)));
    fill_rand(h_res_l1, rng, 0.25f / std::sqrt(float(d_in)));
    fill_rand(h_se_w,   rng, 1.0f / std::sqrt(float(d_in)));
    fill_rand(h_x,      rng, 1.0f);

    ggml_init_params wp = { ggml_tensor_overhead() * 32, nullptr, true };
    ggml_context * wctx = ggml_init(wp);

    ggml_tensor * t_u_in   = ggml_new_tensor_2d(wctx, GGML_TYPE_F16,  d_in, r_in);
    ggml_tensor * t_u_out  = ggml_new_tensor_2d(wctx, GGML_TYPE_F16,  r_out, d_out);
    ggml_tensor * t_core   = ggml_new_tensor_3d(wctx, GGML_TYPE_Q8_0, r_in, r_out, r_e);
    ggml_tensor * t_ue_l0  = ggml_new_tensor_2d(wctx, GGML_TYPE_F16,  r_e, n_expert);
    ggml_tensor * t_ue_l1  = ggml_new_tensor_2d(wctx, GGML_TYPE_F16,  r_e, n_expert);
    ggml_tensor * t_res_l0 = ggml_new_tensor_3d(wctx, GGML_TYPE_F16,  d_in, d_out, n_expert);
    ggml_tensor * t_res_l1 = ggml_new_tensor_3d(wctx, GGML_TYPE_F16,  d_in, d_out, n_expert);
    ggml_tensor * t_se_w   = ggml_new_tensor_3d(wctx, GGML_TYPE_F16,  d_in, d_out, 1);
    ggml_tensor * t_se_ids = ggml_new_tensor_1d(wctx, GGML_TYPE_I32,  1);
    ggml_tensor * t_x      = ggml_new_tensor_3d(wctx, GGML_TYPE_F32,  d_in, 1, n_tok);
    ggml_tensor * t_ids    = ggml_new_tensor_2d(wctx, GGML_TYPE_I32,  n_used, n_tok);

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    if (!wbuf) { die("4D shared alloc failed"); }

    set_tensor_f32_or_quant(t_u_in,   h_u_in);
    set_tensor_f32_or_quant(t_u_out,  h_u_out);
    set_tensor_f32_or_quant(t_core,   h_core);
    set_tensor_f32_or_quant(t_ue_l0,  h_ue_l0);
    set_tensor_f32_or_quant(t_ue_l1,  h_ue_l1);
    set_tensor_f32_or_quant(t_res_l0, h_res_l0);
    set_tensor_f32_or_quant(t_res_l1, h_res_l1);
    set_tensor_f32_or_quant(t_se_w,   h_se_w);
    ggml_backend_tensor_set(t_se_ids, h_se_ids.data(), 0, sizeof(int32_t));
    ggml_backend_tensor_set(t_x,      h_x.data(),      0, h_x.size()   * sizeof(float));
    ggml_backend_tensor_set(t_ids,    h_ids.data(),    0, h_ids.size() * sizeof(int32_t));

    llama_tucker_linear tk0{ t_u_in, t_u_out, t_core, t_ue_l0, nullptr, d_in, d_out };
    llama_tucker_linear tk1{ t_u_in, t_u_out, t_core, t_ue_l1, nullptr, d_in, d_out };

    ggml_init_params gp = { ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph(gctx);

    ggml_tensor * y0 = ggml_add(gctx, ggml_mul_mat_id(gctx, t_res_l0, t_x, t_ids), llama_build_tucker_mm_id(gctx, tk0, t_x, t_ids));
    ggml_tensor * se_slot = ggml_super_expert_route_ids(gctx, t_ids, t_se_ids);
    ggml_tensor * y_se    = ggml_mul_mat_id(gctx, t_se_w, t_x, se_slot);
    ggml_build_forward_expand(gf, y0);
    ggml_build_forward_expand(gf, y_se);
    ggml_tensor * se_mask = ggml_super_expert_route_mask(gctx, t_ids, t_se_ids);
    y0 = ggml_add(gctx, ggml_mul(gctx, y_se, se_mask), ggml_mul(gctx, y0, ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f)));

    ggml_tensor * y1 = ggml_add(gctx, ggml_mul_mat_id(gctx, t_res_l1, t_x, t_ids), llama_build_tucker_mm_id(gctx, tk1, t_x, t_ids));

    ggml_build_forward_expand(gf, y0);
    ggml_build_forward_expand(gf, y1);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(allocr, gf) || ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        die("4D shared graph compute failed");
    }

    std::vector<float> got0((size_t) ggml_nelements(y0)), got1((size_t) ggml_nelements(y1));
    ggml_backend_tensor_get(y0, got0.data(), 0, got0.size() * sizeof(float));
    ggml_backend_tensor_get(y1, got1.data(), 0, got1.size() * sizeof(float));

    auto ref_tk0 = ref_tucker_mm_id(d_in, d_out, r_in, r_out, r_e, n_expert, 1, n_used, n_tok, h_u_in, h_u_out, h_core, &h_ue_l0, nullptr, h_x, h_ids);
    auto ref_tk1 = ref_tucker_mm_id(d_in, d_out, r_in, r_out, r_e, n_expert, 1, n_used, n_tok, h_u_in, h_u_out, h_core, &h_ue_l1, nullptr, h_x, h_ids);

    std::vector<float> ref0(got0.size()), ref1(got1.size());
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int32_t e = h_ids[(size_t) (s + t * n_used)];
            const float * xp = h_x.data() + t * d_in;
            for (int64_t o = 0; o < d_out; ++o) {
                const size_t idx = (size_t) (o + (s + t * n_used) * d_out);
                double r0 = 0.0, r1 = 0.0, se = 0.0;
                for (int64_t k = 0; k < d_in; ++k) {
                    r0 += double(h_res_l0[(size_t) (k + o * d_in + e * d_in * d_out)]) * double(xp[k]);
                    r1 += double(h_res_l1[(size_t) (k + o * d_in + e * d_in * d_out)]) * double(xp[k]);
                    se += double(h_se_w  [(size_t) (k + o * d_in)]) * double(xp[k]);
                }
                ref0[idx] = (e == 2) ? float(se) : float(r0 + double(ref_tk0[idx]));
                ref1[idx] = float(r1 + double(ref_tk1[idx]));
            }
        }
    }

    char lbl0[128], lbl1[128];
    std::snprintf(lbl0, sizeof(lbl0), "%s:4d_shared_L0_q8core_res_se", backend_name);
    std::snprintf(lbl1, sizeof(lbl1), "%s:4d_shared_L1_q8core_res",    backend_name);
    check_close(lbl0, got0, ref0, 0.05f);
    check_close(lbl1, got1, ref1, 0.05f);

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

// Axis 5 (joint Gate+Up shared U_in) + Axis 3 (fused FLUTE/QTIP + bias + pre-expanded Tucker + Q8_0 SE + SwiGLU
// AND single-projection FLUTE + bias + Tucker + Q8_0 SE across decode fast path and prefill use_moe_gemm scatter path)
static void run_fused_flute_qtip_tucker_swiglu_test(ggml_backend_t backend, const char * backend_name) {
    // d_in=1024 ensures QTIP R=2 (slice_words=4) AND R=4 (slice_words=4) BOTH enter their fused Gate+Up+SwiGLU CUDA/HIP kernels
    const int64_t d_in = 1024, d_out = 128, r_in = 64, r_out = 64, n_expert = 8, n_used = 2;
    const int64_t gs_flute = 128, bits = 4;
    const int64_t packed_cols = d_in / (8 / bits); // 512 I8 per row
    const int64_t n_grp_flute = d_in / gs_flute;   // 8
    const int64_t L_qtip = 10, gs_qtip = 256;
    const int64_t qtip_ngrp = d_in / gs_qtip;      // 4

    std::mt19937 rng(9001);
    std::vector<float> h_u_in((size_t) (d_in * r_in));
    std::vector<float> h_u_out_u((size_t) (r_out * d_out)), h_u_out_g((size_t) (r_out * d_out));
    std::vector<float> h_core_u((size_t) (r_in * r_out * n_expert)), h_core_g((size_t) (r_in * r_out * n_expert));
    std::vector<float> h_bias_u((size_t) (d_out * n_expert)), h_bias_g((size_t) (d_out * n_expert));
    std::vector<float> h_se_u((size_t) (d_in * d_out)), h_se_g((size_t) (d_in * d_out));
    std::vector<int32_t> h_se_ids = { 3 };

    fill_rand(h_u_in,    rng, 1.0f / std::sqrt(float(d_in)));
    fill_rand(h_u_out_u, rng, 1.0f / std::sqrt(float(r_out)));
    fill_rand(h_u_out_g, rng, 1.0f / std::sqrt(float(r_out)));
    fill_rand(h_core_u,  rng, 0.5f / std::sqrt(float(r_in)));
    fill_rand(h_core_g,  rng, 0.5f / std::sqrt(float(r_in)));
    fill_rand(h_bias_u,  rng, 0.05f);
    fill_rand(h_bias_g,  rng, 0.05f);
    fill_rand(h_se_u,    rng, 0.5f / std::sqrt(float(d_in)));
    fill_rand(h_se_g,    rng, 0.5f / std::sqrt(float(d_in)));

    // FLUTE 4-bit weights
    std::vector<int8_t> h_fl_pack_u((size_t) (packed_cols * d_out * n_expert));
    std::vector<int8_t> h_fl_pack_g((size_t) (packed_cols * d_out * n_expert));
    std::vector<float>  h_fl_sc_u((size_t) (n_grp_flute * d_out * n_expert));
    std::vector<float>  h_fl_sc_g((size_t) (n_grp_flute * d_out * n_expert));
    std::vector<float>  h_fl_lut(256 * 2);
    for (auto & v : h_fl_pack_u) { v = (int8_t) (rng() & 0xFF); }
    for (auto & v : h_fl_pack_g) { v = (int8_t) (rng() & 0xFF); }
    for (auto & v : h_fl_sc_u)   { v = 0.02f + 0.01f * float(rng() % 5); }
    for (auto & v : h_fl_sc_g)   { v = 0.02f + 0.01f * float(rng() % 5); }
    for (int i = 0; i < 256; ++i) {
        h_fl_lut[2 * i + 0] = (float(i & 0xF) - 7.5f) * 0.2f;
        h_fl_lut[2 * i + 1] = (float((i >> 4) & 0xF) - 7.5f) * 0.2f;
    }

    // QTIP R=2 and R=4 (L=10, d_in=512, gs=256) weights — hits BOTH fused R=2 and R=4 Gate+Up+SwiGLU CUDA/HIP kernels
    auto make_qtip_bufs = [&](int64_t R_qtip,
                              std::vector<int8_t> & pu, std::vector<int8_t> & pg,
                              std::vector<float> & su, std::vector<float> & sg,
                              std::vector<int16_t> & iu, std::vector<int16_t> & ig,
                              std::vector<float> & cb) {
        const int64_t row_bytes = (d_in * R_qtip + 7) / 8;
        pu.resize((size_t) (row_bytes * d_out * n_expert));
        pg.resize((size_t) (row_bytes * d_out * n_expert));
        su.resize((size_t) (qtip_ngrp * d_out * n_expert));
        sg.resize((size_t) (qtip_ngrp * d_out * n_expert));
        iu.resize((size_t) (qtip_ngrp * d_out * n_expert));
        ig.resize((size_t) (qtip_ngrp * d_out * n_expert));
        cb.resize(1 << L_qtip);
        for (auto & v : pu) { v = (int8_t) (rng() & 0xFF); }
        for (auto & v : pg) { v = (int8_t) (rng() & 0xFF); }
        for (auto & v : su) { v = 0.03f + 0.01f * float(rng() % 4); }
        for (auto & v : sg) { v = 0.03f + 0.01f * float(rng() % 4); }
        for (auto & v : iu) { v = (int16_t) (rng() & ((1 << L_qtip) - 1)); }
        for (auto & v : ig) { v = (int16_t) (rng() & ((1 << L_qtip) - 1)); }
        fill_rand(cb, rng, 0.5f);
    };
    std::vector<int8_t>  h_qt2_pack_u, h_qt2_pack_g, h_qt4_pack_u, h_qt4_pack_g;
    std::vector<float>   h_qt2_sc_u, h_qt2_sc_g, h_qt4_sc_u, h_qt4_sc_g, h_qt2_cb, h_qt4_cb;
    std::vector<int16_t> h_qt2_init_u, h_qt2_init_g, h_qt4_init_u, h_qt4_init_g;
    make_qtip_bufs(2, h_qt2_pack_u, h_qt2_pack_g, h_qt2_sc_u, h_qt2_sc_g, h_qt2_init_u, h_qt2_init_g, h_qt2_cb);
    make_qtip_bufs(4, h_qt4_pack_u, h_qt4_pack_g, h_qt4_sc_u, h_qt4_sc_g, h_qt4_init_u, h_qt4_init_g, h_qt4_cb);

    ggml_backend_t cpu_ref = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu_ref, 4);

    // Part A: Gate+Up+SwiGLU with Q8_0 SE (FLUTE, QTIP R=2, QTIP R=4) at nt=1 & nt=5
    for (int64_t n_tok : { (int64_t) 1, (int64_t) 5 }) {
        std::vector<float>   h_x((size_t) (d_in * n_tok));
        std::vector<int32_t> h_ids((size_t) (n_used * n_tok));
        fill_rand(h_x, rng, 0.5f);
        for (int64_t t = 0; t < n_tok; ++t) {
            h_ids[(size_t) (0 + t * n_used)] = (t == 0) ? 3 : (int32_t) ((t * 2) % n_expert);
            h_ids[(size_t) (1 + t * n_used)] = (int32_t) ((t * 2 + 5) % n_expert);
        }

        // variant: 0 = FLUTE 4b, 1 = QTIP R=2, 2 = QTIP R=4
        auto run_gu = [&](ggml_backend_t dev, int variant) -> std::vector<float> {
            const int64_t R_qtip = (variant == 1) ? 2 : 4;
            const int64_t qtip_row_bytes = (d_in * R_qtip + 7) / 8;

            ggml_init_params wp = { ggml_tensor_overhead() * 48, nullptr, true };
            ggml_context * wctx = ggml_init(wp);

            ggml_tensor * t_u_in    = ggml_new_tensor_2d(wctx, GGML_TYPE_F16,  d_in, r_in);
            ggml_tensor * t_u_out_u = ggml_new_tensor_2d(wctx, GGML_TYPE_F16,  r_out, d_out);
            ggml_tensor * t_u_out_g = ggml_new_tensor_2d(wctx, GGML_TYPE_F16,  r_out, d_out);
            ggml_tensor * t_core_u  = ggml_new_tensor_3d(wctx, GGML_TYPE_F16,  r_in, r_out, n_expert);
            ggml_tensor * t_core_g  = ggml_new_tensor_3d(wctx, GGML_TYPE_F16,  r_in, r_out, n_expert);
            ggml_tensor * t_bias_u  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  d_out, n_expert);
            ggml_tensor * t_bias_g  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  d_out, n_expert);
            // Q8_0 SE weights match the fused FLUTE/QTIP Gate+Up+SwiGLU GPU kernels
            ggml_tensor * t_se_u    = ggml_new_tensor_3d(wctx, GGML_TYPE_Q8_0, d_in, d_out, 1);
            ggml_tensor * t_se_g    = ggml_new_tensor_3d(wctx, GGML_TYPE_Q8_0, d_in, d_out, 1);
            ggml_tensor * t_se_ids  = ggml_new_tensor_1d(wctx, GGML_TYPE_I32,  1);
            ggml_tensor * t_x       = ggml_new_tensor_3d(wctx, GGML_TYPE_F32,  d_in, 1, n_tok);
            ggml_tensor * t_ids     = ggml_new_tensor_2d(wctx, GGML_TYPE_I32,  n_used, n_tok);

            ggml_tensor * w0_u = nullptr, * w1_u = nullptr, * w2_u = nullptr, * w3_u = nullptr;
            ggml_tensor * w0_g = nullptr, * w1_g = nullptr, * w2_g = nullptr, * w3_g = nullptr;
            if (variant == 0) {
                w0_u = ggml_new_tensor_3d(wctx, GGML_TYPE_I8,  packed_cols, d_out, n_expert);
                w1_u = ggml_new_tensor_3d(wctx, GGML_TYPE_F16, n_grp_flute, d_out, n_expert);
                w2_u = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, 256 * 2);
                w0_g = ggml_new_tensor_3d(wctx, GGML_TYPE_I8,  packed_cols, d_out, n_expert);
                w1_g = ggml_new_tensor_3d(wctx, GGML_TYPE_F16, n_grp_flute, d_out, n_expert);
                w2_g = w2_u;
            } else {
                w0_u = ggml_new_tensor_3d(wctx, GGML_TYPE_I8,  qtip_row_bytes, d_out, n_expert);
                w1_u = ggml_new_tensor_3d(wctx, GGML_TYPE_F16, qtip_ngrp, d_out, n_expert);
                w2_u = ggml_new_tensor_3d(wctx, GGML_TYPE_I16, qtip_ngrp, d_out, n_expert);
                w3_u = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, 1 << L_qtip);
                w0_g = ggml_new_tensor_3d(wctx, GGML_TYPE_I8,  qtip_row_bytes, d_out, n_expert);
                w1_g = ggml_new_tensor_3d(wctx, GGML_TYPE_F16, qtip_ngrp, d_out, n_expert);
                w2_g = ggml_new_tensor_3d(wctx, GGML_TYPE_I16, qtip_ngrp, d_out, n_expert);
                w3_g = w3_u;
            }

            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, dev);
            if (!wbuf) { die("fused gate+up alloc failed"); }

            set_tensor_f32_or_quant(t_u_in,    h_u_in);
            set_tensor_f32_or_quant(t_u_out_u, h_u_out_u);
            set_tensor_f32_or_quant(t_u_out_g, h_u_out_g);
            set_tensor_f32_or_quant(t_core_u,  h_core_u);
            set_tensor_f32_or_quant(t_core_g,  h_core_g);
            ggml_backend_tensor_set(t_bias_u, h_bias_u.data(), 0, h_bias_u.size() * sizeof(float));
            ggml_backend_tensor_set(t_bias_g, h_bias_g.data(), 0, h_bias_g.size() * sizeof(float));
            set_tensor_f32_or_quant(t_se_u, h_se_u);
            set_tensor_f32_or_quant(t_se_g, h_se_g);
            ggml_backend_tensor_set(t_se_ids, h_se_ids.data(), 0, sizeof(int32_t));
            ggml_backend_tensor_set(t_x,      h_x.data(),      0, h_x.size()   * sizeof(float));
            ggml_backend_tensor_set(t_ids,    h_ids.data(),    0, h_ids.size() * sizeof(int32_t));
            if (variant == 0) {
                ggml_backend_tensor_set(w0_u, h_fl_pack_u.data(), 0, h_fl_pack_u.size() * sizeof(int8_t));
                set_tensor_f32_or_quant(w1_u, h_fl_sc_u);
                ggml_backend_tensor_set(w2_u, h_fl_lut.data(),    0, h_fl_lut.size()    * sizeof(float));
                ggml_backend_tensor_set(w0_g, h_fl_pack_g.data(), 0, h_fl_pack_g.size() * sizeof(int8_t));
                set_tensor_f32_or_quant(w1_g, h_fl_sc_g);
            } else {
                const auto & pu = (variant == 1) ? h_qt2_pack_u : h_qt4_pack_u;
                const auto & pg = (variant == 1) ? h_qt2_pack_g : h_qt4_pack_g;
                const auto & su = (variant == 1) ? h_qt2_sc_u   : h_qt4_sc_u;
                const auto & sg = (variant == 1) ? h_qt2_sc_g   : h_qt4_sc_g;
                const auto & iu = (variant == 1) ? h_qt2_init_u : h_qt4_init_u;
                const auto & ig = (variant == 1) ? h_qt2_init_g : h_qt4_init_g;
                const auto & cb = (variant == 1) ? h_qt2_cb     : h_qt4_cb;
                ggml_backend_tensor_set(w0_u, pu.data(), 0, pu.size() * sizeof(int8_t));
                set_tensor_f32_or_quant(w1_u, su);
                ggml_backend_tensor_set(w2_u, iu.data(), 0, iu.size() * sizeof(int16_t));
                ggml_backend_tensor_set(w3_u, cb.data(), 0, cb.size() * sizeof(float));
                ggml_backend_tensor_set(w0_g, pg.data(), 0, pg.size() * sizeof(int8_t));
                set_tensor_f32_or_quant(w1_g, sg);
                ggml_backend_tensor_set(w2_g, ig.data(), 0, ig.size() * sizeof(int16_t));
            }

            llama_tucker_linear tk_u{ t_u_in, t_u_out_u, t_core_u, nullptr, nullptr, d_in, d_out };
            llama_tucker_linear tk_g{ t_u_in, t_u_out_g, t_core_g, nullptr, nullptr, d_in, d_out };

            ggml_init_params gp = { ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph(gctx);

            // Axis 5: shared U_in projection + Axis 3: pre-expand both Tucker residuals BEFORE FLUTE/QTIP
            ggml_tensor * z_in_sh = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, t_u_in, ggml_reshape_2d(gctx, t_x, d_in, n_tok)), r_in, 1, n_tok);
            ggml_tensor * y_tk_u  = llama_build_tucker_mm_id(gctx, tk_u, t_x, t_ids, z_in_sh);
            ggml_tensor * y_tk_g  = llama_build_tucker_mm_id(gctx, tk_g, t_x, t_ids, z_in_sh);
            ggml_build_forward_expand(gf, y_tk_u);
            ggml_build_forward_expand(gf, y_tk_g);

            auto build_branch = [&](ggml_tensor * w0, ggml_tensor * w1, ggml_tensor * w2, ggml_tensor * w3,
                                    ggml_tensor * bias, ggml_tensor * se_w, ggml_tensor * y_tk) {
                ggml_tensor * y = (variant == 0)
                    ? ggml_flute_lut_mul_mat_id(gctx, w0, w1, w2, t_x, t_ids, nullptr, nullptr, (int32_t) bits, (int32_t) gs_flute)
                    : ggml_qtip_mul_mat_id(gctx, w0, w1, w2, w3, t_x, t_ids, (int32_t) d_in, (int32_t) L_qtip, (int32_t) R_qtip, (int32_t) gs_qtip);
                ggml_tensor * ids_flat = ggml_reshape_1d(gctx, t_ids, n_used * n_tok);
                ggml_tensor * b_sel = ggml_reshape_3d(gctx, ggml_get_rows(gctx, bias, ids_flat), d_out, n_used, n_tok);
                y = ggml_add(gctx, y, b_sel);
                y = ggml_add(gctx, y, y_tk);
                ggml_tensor * se_slot = ggml_super_expert_route_ids(gctx, t_ids, t_se_ids);
                ggml_tensor * y_se    = ggml_mul_mat_id(gctx, se_w, t_x, se_slot);
                ggml_build_forward_expand(gf, y);
                ggml_build_forward_expand(gf, y_se);
                ggml_tensor * se_mask = ggml_super_expert_route_mask(gctx, t_ids, t_se_ids);
                y = ggml_add(gctx, ggml_mul(gctx, y_se, se_mask), ggml_mul(gctx, y, ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f)));
                ggml_build_forward_expand(gf, y);
                return y;
            };

            ggml_tensor * up   = build_branch(w0_u, w1_u, w2_u, w3_u, t_bias_u, t_se_u, y_tk_u);
            ggml_tensor * gate = build_branch(w0_g, w1_g, w2_g, w3_g, t_bias_g, t_se_g, y_tk_g);
            ggml_tensor * par  = ggml_swiglu_split(gctx, gate, up);
            ggml_build_forward_expand(gf, par);
            ggml_build_forward_expand(gf, ggml_view_1d(gctx, t_x,    1, 0));
            ggml_build_forward_expand(gf, ggml_view_1d(gctx, y_tk_u, 1, 0));
            ggml_build_forward_expand(gf, ggml_view_1d(gctx, y_tk_g, 1, 0));

            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(dev));
            if (!ggml_gallocr_alloc_graph(allocr, gf) || ggml_backend_graph_compute(dev, gf) != GGML_STATUS_SUCCESS) {
                die("fused gate+up+tucker+se+swiglu compute failed");
            }
            std::vector<float> out((size_t) ggml_nelements(par));
            ggml_backend_tensor_get(par, out.data(), 0, out.size() * sizeof(float));

            ggml_gallocr_free(allocr);
            ggml_free(gctx);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
            return out;
        };

        const char * vnames[3] = { "flute", "qtip_r2", "qtip_r4" };
        for (int v = 0; v < 3; ++v) {
            auto ref = run_gu(cpu_ref, v);
            auto got = run_gu(backend, v);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "%s:fused_%s_tucker_bias_q8se_swiglu_nt%lld",
                          backend_name, vnames[v], (long long) n_tok);
            check_close(lbl, got, ref, 2.5e-2f);
        }
    }

    // Part B: Single-projection FLUTE 4b + bias + Tucker (with Q8_0 SE at nt=1 -> nqf_flute_id_fast_kernel,
    // and without SE at nt=20 -> use_moe_gemm -> nqf_flute_scatter_y_f32_kernel)
    for (int mode = 0; mode < 2; ++mode) {
        const int64_t n_tok   = (mode == 0) ? 1 : 20;
        const bool    with_se = (mode == 0);
        std::vector<float>   h_x((size_t) (d_in * n_tok));
        std::vector<int32_t> h_ids((size_t) (n_used * n_tok));
        fill_rand(h_x, rng, 0.5f);
        for (int64_t t = 0; t < n_tok; ++t) {
            h_ids[(size_t) (0 + t * n_used)] = (t % 4 == 0) ? 3 : (int32_t) ((t * 3) % n_expert);
            h_ids[(size_t) (1 + t * n_used)] = (int32_t) ((t * 3 + 5) % n_expert);
        }

        auto run_single = [&](ggml_backend_t dev) -> std::vector<float> {
            ggml_init_params wp = { ggml_tensor_overhead() * 32, nullptr, true };
            ggml_context * wctx = ggml_init(wp);
            ggml_tensor * t_u_in   = ggml_new_tensor_2d(wctx, GGML_TYPE_F16,  d_in, r_in);
            ggml_tensor * t_u_out  = ggml_new_tensor_2d(wctx, GGML_TYPE_F16,  r_out, d_out);
            ggml_tensor * t_core   = ggml_new_tensor_3d(wctx, GGML_TYPE_F16,  r_in, r_out, n_expert);
            ggml_tensor * t_bias   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32,  d_out, n_expert);
            ggml_tensor * t_se_w   = with_se ? ggml_new_tensor_3d(wctx, GGML_TYPE_Q8_0, d_in, d_out, 1) : nullptr;
            ggml_tensor * t_se_ids = with_se ? ggml_new_tensor_1d(wctx, GGML_TYPE_I32,  1) : nullptr;
            ggml_tensor * w0       = ggml_new_tensor_3d(wctx, GGML_TYPE_I8,   packed_cols, d_out, n_expert);
            ggml_tensor * w1       = ggml_new_tensor_3d(wctx, GGML_TYPE_F16,  n_grp_flute, d_out, n_expert);
            ggml_tensor * w2       = ggml_new_tensor_1d(wctx, GGML_TYPE_F32,  256 * 2);
            ggml_tensor * t_x      = ggml_new_tensor_3d(wctx, GGML_TYPE_F32,  d_in, 1, n_tok);
            ggml_tensor * t_ids    = ggml_new_tensor_2d(wctx, GGML_TYPE_I32,  n_used, n_tok);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, dev);
            if (!wbuf) { die("fused single flute alloc failed"); }

            set_tensor_f32_or_quant(t_u_in,  h_u_in);
            set_tensor_f32_or_quant(t_u_out, h_u_out_u);
            set_tensor_f32_or_quant(t_core,  h_core_u);
            ggml_backend_tensor_set(t_bias,   h_bias_u.data(),    0, h_bias_u.size()    * sizeof(float));
            if (with_se) {
                set_tensor_f32_or_quant(t_se_w, h_se_u);
                ggml_backend_tensor_set(t_se_ids, h_se_ids.data(), 0, sizeof(int32_t));
            }
            ggml_backend_tensor_set(w0,       h_fl_pack_u.data(), 0, h_fl_pack_u.size() * sizeof(int8_t));
            set_tensor_f32_or_quant(w1,       h_fl_sc_u);
            ggml_backend_tensor_set(w2,       h_fl_lut.data(),    0, h_fl_lut.size()    * sizeof(float));
            ggml_backend_tensor_set(t_x,      h_x.data(),         0, h_x.size()         * sizeof(float));
            ggml_backend_tensor_set(t_ids,    h_ids.data(),       0, h_ids.size()       * sizeof(int32_t));

            llama_tucker_linear tk{ t_u_in, t_u_out, t_core, nullptr, nullptr, d_in, d_out };
            ggml_init_params gp = { ggml_tensor_overhead() * 128 + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph(gctx);

            ggml_tensor * y_tk = llama_build_tucker_mm_id(gctx, tk, t_x, t_ids);
            ggml_build_forward_expand(gf, y_tk);
            ggml_tensor * y = ggml_flute_lut_mul_mat_id(gctx, w0, w1, w2, t_x, t_ids, nullptr, nullptr, (int32_t) bits, (int32_t) gs_flute);
            ggml_tensor * ids_flat = ggml_reshape_1d(gctx, t_ids, n_used * n_tok);
            ggml_tensor * b_sel = ggml_reshape_3d(gctx, ggml_get_rows(gctx, t_bias, ids_flat), d_out, n_used, n_tok);
            y = ggml_add(gctx, y, b_sel);
            y = ggml_add(gctx, y, y_tk);
            if (with_se) {
                ggml_tensor * se_slot = ggml_super_expert_route_ids(gctx, t_ids, t_se_ids);
                ggml_tensor * y_se    = ggml_mul_mat_id(gctx, t_se_w, t_x, se_slot);
                ggml_build_forward_expand(gf, y);
                ggml_build_forward_expand(gf, y_se);
                ggml_tensor * se_mask = ggml_super_expert_route_mask(gctx, t_ids, t_se_ids);
                y = ggml_add(gctx, ggml_mul(gctx, y_se, se_mask), ggml_mul(gctx, y, ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f)));
            }
            ggml_build_forward_expand(gf, y);
            ggml_build_forward_expand(gf, ggml_view_1d(gctx, y_tk, 1, 0));

            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(dev));
            if (!ggml_gallocr_alloc_graph(allocr, gf) || ggml_backend_graph_compute(dev, gf) != GGML_STATUS_SUCCESS) {
                die("fused single flute compute failed");
            }
            std::vector<float> out((size_t) ggml_nelements(y));
            ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

            ggml_gallocr_free(allocr);
            ggml_free(gctx);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
            return out;
        };

        auto ref = run_single(cpu_ref);
        auto got = run_single(backend);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "%s:fused_flute_single_tucker_bias_%s_nt%lld",
                      backend_name, with_se ? "q8se" : "nose", (long long) n_tok);
        check_close(lbl, got, ref, 2.5e-2f);
    }

    ggml_backend_free(cpu_ref);
}

// Axis 4: Hoisted down.tucker.u_out outside MoE weighted sum (with & without Super-Experts)
static void run_down_u_out_hoist_test(ggml_backend_t backend, const char * backend_name) {
    const int64_t d_in = 128, d_out = 96, r_in = 32, r_out = 32, r_e = 4, n_expert = 8;
    const int64_t n_used = 4;
    std::mt19937 rng(5151);

    std::vector<float> h_base((size_t) (d_in * d_out * n_expert));
    std::vector<float> h_u_in((size_t) (d_in * r_in));
    std::vector<float> h_u_out((size_t) (r_out * d_out));
    std::vector<float> h_core((size_t) (r_in * r_out * r_e));
    std::vector<float> h_ue((size_t) (r_e * n_expert));
    std::vector<float> h_se_w((size_t) (d_in * d_out));
    std::vector<int32_t> h_se_ids = { 2 };

    fill_rand(h_base,  rng, 0.3f / std::sqrt(float(d_in)));
    fill_rand(h_u_in,  rng, 1.0f / std::sqrt(float(d_in)));
    fill_rand(h_u_out, rng, 1.0f / std::sqrt(float(r_out)));
    fill_rand(h_core,  rng, 1.0f / std::sqrt(float(r_in)));
    fill_rand(h_ue,    rng, 1.0f / std::sqrt(float(r_e)));
    fill_rand(h_se_w,  rng, 1.0f / std::sqrt(float(d_in)));

    for (bool with_se : { false, true }) {
        for (int64_t n_tok : { (int64_t) 1, (int64_t) 6 }) {
            std::vector<float>   h_x((size_t) (d_in * n_used * n_tok));
            std::vector<float>   h_w((size_t) (n_used * n_tok));
            std::vector<int32_t> h_ids((size_t) (n_used * n_tok));
            fill_rand(h_x, rng, 1.0f);
            for (int64_t t = 0; t < n_tok; ++t) {
                float wsum = 0.0f;
                for (int64_t s = 0; s < n_used; ++s) {
                    h_ids[(size_t) (s + t * n_used)] = (int32_t) ((t + s * 2) % n_expert);
                    h_w  [(size_t) (s + t * n_used)] = 0.1f + 0.2f * float(s + 1);
                    wsum += h_w[(size_t) (s + t * n_used)];
                }
                for (int64_t s = 0; s < n_used; ++s) {
                    h_w[(size_t) (s + t * n_used)] /= wsum;
                }
            }

            ggml_init_params wp = { ggml_tensor_overhead() * 32, nullptr, true };
            ggml_context * wctx = ggml_init(wp);
            ggml_tensor * t_base   = ggml_new_tensor_3d(wctx, GGML_TYPE_F16, d_in, d_out, n_expert);
            ggml_tensor * t_u_in   = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, d_in, r_in);
            ggml_tensor * t_u_out  = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, r_out, d_out);
            ggml_tensor * t_core   = ggml_new_tensor_3d(wctx, GGML_TYPE_F16, r_in, r_out, r_e);
            ggml_tensor * t_ue     = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, r_e, n_expert);
            ggml_tensor * t_se_w   = ggml_new_tensor_3d(wctx, GGML_TYPE_F16, d_in, d_out, 1);
            ggml_tensor * t_se_ids = ggml_new_tensor_1d(wctx, GGML_TYPE_I32, 1);
            ggml_tensor * t_x      = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, d_in, n_used, n_tok);
            ggml_tensor * t_w      = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, 1, n_used, n_tok);
            ggml_tensor * t_ids    = ggml_new_tensor_2d(wctx, GGML_TYPE_I32, n_used, n_tok);

            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
            if (!wbuf) { die("down_hoist alloc failed"); }

            set_tensor_f32_or_quant(t_base,  h_base);
            set_tensor_f32_or_quant(t_u_in,  h_u_in);
            set_tensor_f32_or_quant(t_u_out, h_u_out);
            set_tensor_f32_or_quant(t_core,  h_core);
            set_tensor_f32_or_quant(t_ue,    h_ue);
            set_tensor_f32_or_quant(t_se_w,  h_se_w);
            ggml_backend_tensor_set(t_se_ids, h_se_ids.data(), 0, sizeof(int32_t));
            ggml_backend_tensor_set(t_x,      h_x.data(),      0, h_x.size()   * sizeof(float));
            ggml_backend_tensor_set(t_w,      h_w.data(),      0, h_w.size()   * sizeof(float));
            ggml_backend_tensor_set(t_ids,    h_ids.data(),    0, h_ids.size() * sizeof(int32_t));

            llama_tucker_linear tk{ t_u_in, t_u_out, t_core, t_ue, nullptr, d_in, d_out };

            ggml_init_params gp = { ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph(gctx);

            // Naive path: per-slot U_out, optional SE replace, then wsum
            ggml_tensor * y_naive = ggml_add(gctx, ggml_mul_mat_id(gctx, t_base, t_x, t_ids), llama_build_tucker_mm_id(gctx, tk, t_x, t_ids));
            if (with_se) {
                ggml_tensor * se_slot = ggml_super_expert_route_ids(gctx, t_ids, t_se_ids);
                ggml_tensor * y_se    = ggml_mul_mat_id(gctx, t_se_w, t_x, se_slot);
                ggml_build_forward_expand(gf, y_naive);
                ggml_build_forward_expand(gf, y_se);
                ggml_tensor * se_mask = ggml_super_expert_route_mask(gctx, t_ids, t_se_ids);
                y_naive = ggml_add(gctx, ggml_mul(gctx, y_se, se_mask), ggml_mul(gctx, y_naive, ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f)));
            }
            ggml_tensor * out_naive = ggml_dsv4_moe_wsum(gctx, y_naive, t_w);

            // Hoisted path: U_out @ wsum(z_core, w * (1 - se_mask)) + wsum(base_with_se, w)
            ggml_tensor * z_core = llama_build_tucker_core_id(gctx, tk, t_x, t_ids);
            ggml_tensor * w_tk   = t_w;
            if (with_se) {
                ggml_tensor * se_mask = ggml_super_expert_route_mask(gctx, t_ids, t_se_ids);
                w_tk = ggml_mul(gctx, t_w, ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f));
            }
            ggml_tensor * y_tk_hoist = ggml_mul_mat(gctx, t_u_out, ggml_dsv4_moe_wsum(gctx, z_core, w_tk));
            ggml_tensor * y_base = ggml_mul_mat_id(gctx, t_base, t_x, t_ids);
            if (with_se) {
                ggml_tensor * se_slot = ggml_super_expert_route_ids(gctx, t_ids, t_se_ids);
                ggml_tensor * y_se    = ggml_mul_mat_id(gctx, t_se_w, t_x, se_slot);
                ggml_build_forward_expand(gf, y_base);
                ggml_build_forward_expand(gf, y_se);
                ggml_tensor * se_mask = ggml_super_expert_route_mask(gctx, t_ids, t_se_ids);
                y_base = ggml_add(gctx, ggml_mul(gctx, y_se, se_mask), ggml_mul(gctx, y_base, ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f)));
            }
            ggml_tensor * out_hoist = ggml_add(gctx, ggml_dsv4_moe_wsum(gctx, y_base, t_w), y_tk_hoist);

            ggml_build_forward_expand(gf, out_naive);
            ggml_build_forward_expand(gf, out_hoist);

            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            if (!ggml_gallocr_alloc_graph(allocr, gf) || ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                die("down_hoist compute failed");
            }

            std::vector<float> got_naive((size_t) ggml_nelements(out_naive));
            std::vector<float> got_hoist((size_t) ggml_nelements(out_hoist));
            ggml_backend_tensor_get(out_naive, got_naive.data(), 0, got_naive.size() * sizeof(float));
            ggml_backend_tensor_get(out_hoist, got_hoist.data(), 0, got_hoist.size() * sizeof(float));

            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "%s:down_u_out_hoist_%s_nt%lld",
                          backend_name, with_se ? "with_se" : "no_se", (long long) n_tok);
            check_close(lbl, got_hoist, got_naive, 1.5e-3f);

            ggml_gallocr_free(allocr);
            ggml_free(gctx);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }
    }
}

// Microbenchmark comparing old unfused Tucker vs optimized Tucker (all 5 axes) at realistic MoE shapes
static void run_tucker_benchmark(ggml_backend_t backend, const char * backend_name) {
    const int64_t d_in = 2048, d_ff = 1024, r_in = 256, r_out = 256, n_expert = 16, r_e = 8, n_used = 2;
    std::printf("\n=== Tucker MoE Microbenchmark on %s (d=%lld, ff=%lld, E=%lld, k=%lld, r=%lld, r_e=%lld) ===\n",
                backend_name, (long long) d_in, (long long) d_ff, (long long) n_expert,
                (long long) n_used, (long long) r_in, (long long) r_e);

    auto bench_graph = [&](const char * label, bool optimized, bool use_ue, ggml_type core_type, int64_t n_tok) {
        std::mt19937 rng(123);
        const int64_t core_e = use_ue ? r_e : n_expert;

        ggml_init_params wp = { ggml_tensor_overhead() * 48, nullptr, true };
        ggml_context * wctx = ggml_init(wp);

        ggml_tensor * u_in_gu  = ggml_new_tensor_2d(wctx, core_type, d_in, r_in);
        ggml_tensor * u_in_g2  = ggml_new_tensor_2d(wctx, core_type, d_in, r_in);
        ggml_tensor * u_out_u  = ggml_new_tensor_2d(wctx, core_type, r_out, d_ff);
        ggml_tensor * u_out_g  = ggml_new_tensor_2d(wctx, core_type, r_out, d_ff);
        ggml_tensor * core_u   = ggml_new_tensor_3d(wctx, core_type, r_in, r_out, core_e);
        ggml_tensor * core_g   = ggml_new_tensor_3d(wctx, core_type, r_in, r_out, core_e);
        ggml_tensor * ue_u     = use_ue ? ggml_new_tensor_2d(wctx, GGML_TYPE_F16, r_e, n_expert) : nullptr;
        ggml_tensor * ue_g     = use_ue ? ggml_new_tensor_2d(wctx, GGML_TYPE_F16, r_e, n_expert) : nullptr;

        ggml_tensor * u_in_d   = ggml_new_tensor_2d(wctx, core_type, d_ff, r_in);
        ggml_tensor * u_out_d  = ggml_new_tensor_2d(wctx, core_type, r_out, d_in);
        ggml_tensor * core_d   = ggml_new_tensor_3d(wctx, core_type, r_in, r_out, core_e);
        ggml_tensor * ue_d     = use_ue ? ggml_new_tensor_2d(wctx, GGML_TYPE_F16, r_e, n_expert) : nullptr;

        ggml_tensor * t_x      = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, d_in, 1, n_tok);
        ggml_tensor * t_par    = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, d_ff, n_used, n_tok);
        ggml_tensor * t_w      = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, 1, n_used, n_tok);
        ggml_tensor * t_ids    = ggml_new_tensor_2d(wctx, GGML_TYPE_I32, n_used, n_tok);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        if (!wbuf) { die("bench alloc failed"); }
        std::vector<int32_t> h_ids((size_t) (n_used * n_tok));
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_used; ++s) {
                h_ids[(size_t) (s + t * n_used)] = (int32_t) ((t + s * 3) % n_expert);
            }
        }
        ggml_backend_tensor_set(t_ids, h_ids.data(), 0, h_ids.size() * sizeof(int32_t));

        ggml_init_params gp = { ggml_tensor_overhead() * 512 + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(gctx);

        auto build_unfused = [&](ggml_tensor * u_in, ggml_tensor * u_out, ggml_tensor * core, ggml_tensor * ue, ggml_tensor * x) {
            const int64_t nx = x->ne[1];
            ggml_tensor * z_2d = ggml_mul_mat(gctx, u_in, ggml_reshape_2d(gctx, x, x->ne[0], nx * n_tok));
            ggml_tensor * z_3d = ggml_reshape_3d(gctx, z_2d, r_in, nx, n_tok);
            ggml_tensor * zc = nullptr;
            if (!ue) {
                zc = ggml_mul_mat_id(gctx, core, z_3d, t_ids);
            } else {
                ggml_tensor * all_c = ggml_mul_mat(gctx, ggml_reshape_2d(gctx, core, r_in, r_out * r_e), z_2d);
                ggml_tensor * all_t = ggml_cont(gctx, ggml_transpose(gctx, ggml_reshape_3d(gctx, all_c, r_out, r_e, nx * n_tok)));
                if (nx == 1 && n_used > 1) {
                    ggml_tensor * dummy = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, r_e, r_out, n_used, n_tok);
                    all_t = ggml_repeat(gctx, ggml_reshape_4d(gctx, all_t, r_e, r_out, 1, n_tok), dummy);
                } else {
                    all_t = ggml_reshape_4d(gctx, all_t, r_e, r_out, n_used, n_tok);
                }
                ggml_tensor * ue_sel = ggml_cast(gctx, ggml_get_rows(gctx, ue, ggml_reshape_1d(gctx, t_ids, n_used * n_tok)), GGML_TYPE_F32);
                ue_sel = ggml_reshape_4d(gctx, ue_sel, r_e, 1, n_used, n_tok);
                zc = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, all_t, ue_sel), r_out, n_used, n_tok);
            }
            return ggml_reshape_3d(gctx, ggml_mul_mat(gctx, u_out, ggml_reshape_2d(gctx, zc, r_out, n_used * n_tok)), u_out->ne[1], n_used, n_tok);
        };

        ggml_tensor * out = nullptr;
        if (!optimized) {
            ggml_tensor * up   = build_unfused(u_in_gu, u_out_u, core_u, ue_u, t_x);
            ggml_tensor * gate = build_unfused(u_in_g2, u_out_g, core_g, ue_g, t_x);
            ggml_tensor * down = build_unfused(u_in_d,  u_out_d, core_d, ue_d, t_par);
            ggml_tensor * moe  = ggml_dsv4_moe_wsum(gctx, down, t_w);
            ggml_build_forward_expand(gf, up);
            ggml_build_forward_expand(gf, gate);
            ggml_build_forward_expand(gf, moe);
            out = moe;
        } else {
            llama_tucker_linear tk_u{ u_in_gu, u_out_u, core_u, ue_u, nullptr, d_in, d_ff };
            llama_tucker_linear tk_g{ u_in_gu, u_out_g, core_g, ue_g, nullptr, d_in, d_ff };
            llama_tucker_linear tk_d{ u_in_d,  u_out_d, core_d, ue_d, nullptr, d_ff, d_in };
            ggml_tensor * z_sh = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, u_in_gu, ggml_reshape_2d(gctx, t_x, d_in, n_tok)), r_in, 1, n_tok);
            ggml_tensor * up   = llama_build_tucker_mm_id(gctx, tk_u, t_x, t_ids, z_sh);
            ggml_tensor * gate = llama_build_tucker_mm_id(gctx, tk_g, t_x, t_ids, z_sh);
            ggml_tensor * zc_d = llama_build_tucker_core_id(gctx, tk_d, t_par, t_ids);
            ggml_tensor * moe  = ggml_mul_mat(gctx, u_out_d, ggml_dsv4_moe_wsum(gctx, zc_d, t_w));
            ggml_build_forward_expand(gf, up);
            ggml_build_forward_expand(gf, gate);
            ggml_build_forward_expand(gf, moe);
            out = moe;
        }
        (void) out;

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(allocr, gf)) { die("bench graph alloc failed"); }

        for (int w = 0; w < 5; ++w) {
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { die("bench warmup failed"); }
        }
        ggml_backend_synchronize(backend);

        const int iters = (n_tok == 1) ? 100 : 15;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { die("bench compute failed"); }
        }
        ggml_backend_synchronize(backend);
        auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
        std::printf("  [BENCH] %-44s nt=%-3lld -> %8.1f us/layer (%6.2f ms for 40 layers)\n",
                    label, (long long) n_tok, us, us * 40.0 / 1000.0);

        ggml_gallocr_free(allocr);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    };

    for (int64_t nt : { (int64_t) 1, (int64_t) 512 }) {
        bench_graph("3D_r256_F16_unfused",          false, false, GGML_TYPE_F16,  nt);
        bench_graph("3D_r256_F16_optimized",        true,  false, GGML_TYPE_F16,  nt);
        bench_graph("3D_r256_Q8_0_optimized",       true,  false, GGML_TYPE_Q8_0, nt);
        bench_graph("3D_r256_re8_F16_unfused",      false, true,  GGML_TYPE_F16,  nt);
        bench_graph("3D_r256_re8_F16_optimized",    true,  true,  GGML_TYPE_F16,  nt);
        bench_graph("4D_r256_re8_Q8_0_optimized",   true,  true,  GGML_TYPE_Q8_0, nt);
    }
}

static void run_all_on_backend(ggml_backend_t backend, const char * name, bool do_bench) {
    std::printf("=== Testing 3D/4D Tucker MoE on %s ===\n", name);
    // 1. 3D per-expert core (F32, F16, Q8_0; decode Mode 0 & prefill; n_x=1 & n_x=n_used)
    run_tucker_case(backend, name, "3d_direct_nx1_decode_f32",   128, 96, 32, 32, 8, 8, false, false, 1, 2, 1, GGML_TYPE_F32,  1e-4f, 101);
    run_tucker_case(backend, name, "3d_direct_nx1_decode_f16",   128, 96, 32, 32, 8, 8, false, true,  1, 2, 1, GGML_TYPE_F16,  1e-2f, 104);
    run_tucker_case(backend, name, "3d_direct_nx1_decode_q8",    128, 96, 32, 32, 8, 8, false, true,  1, 2, 1, GGML_TYPE_Q8_0, 0.05f, 105);
    run_tucker_case(backend, name, "3d_direct_nx1_prefill_f16",  128, 96, 32, 32, 8, 8, false, false, 1, 2, 7, GGML_TYPE_F16,  1e-2f, 102);
    run_tucker_case(backend, name, "3d_direct_down_prefill_f16", 128, 96, 32, 32, 8, 8, false, true,  2, 2, 5, GGML_TYPE_F16,  1e-2f, 103);

    // 2. 3D/4D mode-3/4 factorized core (r_e < E; decode Mode 0 direct & prefill Mode 1 fused reduce)
    run_tucker_case(backend, name, "3d_fact_nx1_decode_f32",     128, 96, 32, 32, 8, 4, true,  true,  1, 2, 1, GGML_TYPE_F32,  1e-4f, 201);
    run_tucker_case(backend, name, "3d_fact_nx1_decode_q8",      128, 96, 32, 32, 8, 4, true,  false, 1, 2, 1, GGML_TYPE_Q8_0, 0.05f, 206);
    run_tucker_case(backend, name, "3d_fact_nx1_prefill_f16",    128, 96, 32, 32, 8, 4, true,  true,  1, 2, 7, GGML_TYPE_F16,  1e-2f, 202);
    run_tucker_case(backend, name, "3d_fact_down_decode_f32",    128, 96, 32, 32, 8, 4, true,  true,  2, 2, 1, GGML_TYPE_F32,  1e-4f, 203);
    run_tucker_case(backend, name, "3d_fact_down_prefill_f16",   128, 96, 32, 32, 8, 4, true,  false, 2, 2, 5, GGML_TYPE_F16,  1e-2f, 204);
    run_tucker_case(backend, name, "3d_fact_q8_core_prefill",    128, 96, 32, 32, 8, 4, true,  true,  1, 2, 5, GGML_TYPE_Q8_0, 0.05f, 205);

    // 3. Invalid expert IDs (-1, >= n_expert)
    run_invalid_ids_test(backend, name);

    // 4. 4D cross-layer shared basis + Q8_0 core + residual + Super-Expert bypass
    run_4d_shared_residual_se_test(backend, name);

    // 5. Axis 3 + Axis 5: Fused FLUTE/QTIP + bias + pre-expanded Tucker (shared U_in) + SE + SwiGLU
    run_fused_flute_qtip_tucker_swiglu_test(backend, name);

    // 6. Axis 4: Hoisted down.tucker.u_out outside MoE weighted sum (with & without SE)
    run_down_u_out_hoist_test(backend, name);

    if (do_bench) {
        run_tucker_benchmark(backend, name);
    }
}

int main(int argc, char ** argv) {
    bool do_bench = false;
    bool gpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) { do_bench = true; }
        if (std::strcmp(argv[i], "--gpu-only") == 0) { gpu_only = true; }
    }

    ggml_backend_load_all();

    if (!gpu_only) {
        ggml_backend_t cpu = ggml_backend_cpu_init();
        if (!cpu) { die("ggml_backend_cpu_init failed"); }
        ggml_backend_cpu_set_n_threads(cpu, 4);
        run_all_on_backend(cpu, "CPU", false);
        ggml_backend_free(cpu);
    }

    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_name("CUDA0");
    if (!gpu_dev) { gpu_dev = ggml_backend_dev_by_name("ROCm0"); }
    if (!gpu_dev) { gpu_dev = ggml_backend_dev_by_name("Metal"); }
    if (!gpu_dev) { gpu_dev = ggml_backend_dev_by_name("MTL0"); }
    if (!gpu_dev) { gpu_dev = ggml_backend_dev_by_name("Vulkan0"); }
    if (gpu_dev) {
        const char * gname = ggml_backend_dev_name(gpu_dev);
        ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
        if (!gpu) { die("failed to initialize GPU backend"); }
        run_all_on_backend(gpu, gname, do_bench);
        ggml_backend_free(gpu);
    } else if (gpu_only) {
        die("--gpu-only requested but no GPU backend found");
    }

    std::printf("ALL 3D/4D TUCKER MOE TESTS PASSED!\n");
    return 0;
}
