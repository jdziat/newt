// Vulkan parity tests for:
//   1. GGML_OP_LITTLEBIT_MUL_MAT (single & fused pri+res)
//   2. GGML_OP_LITTLEBIT_MUL_MAT_ID (MoE / Sub-MoE, single & fused pri+res, odd ranks r=153,391,
//      strided ids, n_x=1 & n_x=n_used)
//   3. GGML_OP_OPT_STEP_EX (AdamW, SGDM, Lion, ADOPT, MARS_M, Schedule-Free + eval/train switch,
//      AdamW8bit, AdamW4bit ZIP-SR, Lion8bit, Lion4bit, CWD, Cautious, BF16/F16 SR, F32 master,
//      and CPU fallback check for matrix/SVD rules)
//
// Compares Vulkan backend against CPU reference; skips cleanly (exit 0) if no Vulkan device exists.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-opt-step.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...) do {                                                   \
    if (!(cond)) {                                                              \
        std::fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond);  \
        std::fprintf(stderr, __VA_ARGS__);                                      \
        std::fprintf(stderr, "\n");                                             \
        g_fail++;                                                               \
    }                                                                           \
} while (0)

static ggml_backend_dev_t find_vulkan_dev() {
    const char * env_dev = std::getenv("VK_TEST_DEV");
    if (env_dev && *env_dev) {
        return ggml_backend_dev_by_name(env_dev);
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(d);
        if (name && std::strncmp(name, "Vulkan", 6) == 0) {
            return d;
        }
    }
    return nullptr;
}

static void fill_sign_bytes(std::vector<uint8_t> & buf, int64_t r, int64_t nrows, std::mt19937 & rng) {
    const int64_t rb = (r + 7) / 8;
    buf.resize((size_t) rb * (size_t) nrows);
    std::uniform_int_distribution<int> bd(0, 255);
    for (auto & b : buf) {
        b = (uint8_t) bd(rng);
    }
    if (r % 8 != 0) {
        const uint8_t mask = (uint8_t) ((1u << (r % 8)) - 1u);
        for (int64_t row = 0; row < nrows; ++row) {
            buf[(size_t) row * (size_t) rb + (size_t) (rb - 1)] &= mask;
        }
    }
}

static void fill_f16(std::vector<ggml_fp16_t> & buf, size_t n, std::mt19937 & rng, float lo = -0.5f, float hi = 0.5f) {
    buf.resize(n);
    std::uniform_real_distribution<float> ud(lo, hi);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = ggml_fp32_to_fp16(ud(rng));
    }
}

static void fill_f32(std::vector<float> & buf, size_t n, std::mt19937 & rng, float lo = -1.0f, float hi = 1.0f) {
    buf.resize(n);
    std::uniform_real_distribution<float> ud(lo, hi);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = ud(rng);
    }
}

static void compare_f32(const char * label, const std::vector<float> & got, const std::vector<float> & ref, double rel_tol = 1e-4) {
    CHECK(got.size() == ref.size(), "%s: size mismatch %zu vs %zu", label, got.size(), ref.size());
    double max_abs = 0.0;
    double ref_max = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            CHECK(false, "%s: non-finite at %zu (got=%g ref=%g)", label, i, got[i], ref[i]);
            return;
        }
        const double d = std::fabs((double) got[i] - (double) ref[i]);
        if (d > max_abs) {
            max_abs = d;
            worst_i = i;
        }
        ref_max = std::max(ref_max, std::fabs((double) ref[i]));
    }
    const double rel = max_abs / std::max(ref_max, 1e-6);
    CHECK(rel <= rel_tol, "%s: max_abs=%.4g rel=%.4g > %.4g at idx %zu (got=%g ref=%g)",
          label, max_abs, rel, rel_tol, worst_i, got[worst_i], ref[worst_i]);
}

// ------------------------------------------------------------------
// 1. GGML_OP_LITTLEBIT_MUL_MAT (single & fused pri+res)

struct lb_plain_case {
    const char * name;
    int64_t d_out, d_in, r, r_r, n;
    bool fused_res;
};

static void test_littlebit_plain(ggml_backend_dev_t vk_dev, ggml_backend_t vk_be, ggml_backend_t cpu_be) {
    std::mt19937 rng(101);
    const lb_plain_case cases[] = {
        { "plain_single_r153",      317, 128, 153,   0, 5, false },
        { "plain_fused_r153_r71",   317, 128, 153,  71, 5, true  },
        { "plain_fused_r391_r153",  520,  96, 391, 153, 3, true  },
    };

    for (const auto & tc : cases) {
        const int64_t rb   = (tc.r + 7) / 8;
        const int64_t rb_r = tc.fused_res ? (tc.r_r + 7) / 8 : 0;

        std::vector<uint8_t> u_b, v_b, ur_b, vr_b;
        std::vector<ggml_fp16_t> h_b, g_b, l_b, hr_b, gr_b, lr_b;
        std::vector<float> x_b;

        fill_sign_bytes(u_b, tc.r, tc.d_out, rng);
        fill_sign_bytes(v_b, tc.r, tc.d_in, rng);
        fill_f16(h_b, (size_t) tc.d_out, rng);
        fill_f16(g_b, (size_t) tc.d_in, rng);
        fill_f16(l_b, (size_t) tc.r, rng);
        fill_f32(x_b, (size_t) tc.d_in * (size_t) tc.n, rng);

        if (tc.fused_res) {
            fill_sign_bytes(ur_b, tc.r_r, tc.d_out, rng);
            fill_sign_bytes(vr_b, tc.r_r, tc.d_in, rng);
            fill_f16(hr_b, (size_t) tc.d_out, rng);
            fill_f16(gr_b, (size_t) tc.d_in, rng);
            fill_f16(lr_b, (size_t) tc.r_r, rng);
        }

        auto run = [&](ggml_backend_t be, bool check_support) -> std::vector<float> {
            ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);

            ggml_tensor * u  = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  rb, tc.d_out);
            ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc.d_in, tc.n);
            ggml_tensor * v  = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  rb, tc.d_in);
            ggml_tensor * ht = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, tc.d_out);
            ggml_tensor * gt = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, tc.d_in);
            ggml_tensor * lt = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, tc.r);

            ggml_tensor * ur = nullptr, * vr = nullptr, * hr = nullptr, * gr = nullptr, * lr = nullptr;
            ggml_tensor * y  = nullptr;
            if (tc.fused_res) {
                ur = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  rb_r, tc.d_out);
                vr = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  rb_r, tc.d_in);
                hr = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, tc.d_out);
                gr = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, tc.d_in);
                lr = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, tc.r_r);
                y  = ggml_littlebit_mul_mat_res(ctx, u, xt, v, ht, gt, lt, ur, vr, hr, gr, lr);
            } else {
                y  = ggml_littlebit_mul_mat(ctx, u, xt, v, ht, gt, lt);
            }

            if (check_support) {
                CHECK(ggml_backend_dev_supports_op(vk_dev, y), "%s: Vulkan dev should support op", tc.name);
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            CHECK(buf != nullptr, "%s: alloc", tc.name);

            ggml_backend_tensor_set(u,  u_b.data(), 0, u_b.size());
            ggml_backend_tensor_set(xt, x_b.data(), 0, x_b.size() * sizeof(float));
            ggml_backend_tensor_set(v,  v_b.data(), 0, v_b.size());
            ggml_backend_tensor_set(ht, h_b.data(), 0, h_b.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(gt, g_b.data(), 0, g_b.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(lt, l_b.data(), 0, l_b.size() * sizeof(ggml_fp16_t));
            if (tc.fused_res) {
                ggml_backend_tensor_set(ur, ur_b.data(), 0, ur_b.size());
                ggml_backend_tensor_set(vr, vr_b.data(), 0, vr_b.size());
                ggml_backend_tensor_set(hr, hr_b.data(), 0, hr_b.size() * sizeof(ggml_fp16_t));
                ggml_backend_tensor_set(gr, gr_b.data(), 0, gr_b.size() * sizeof(ggml_fp16_t));
                ggml_backend_tensor_set(lr, lr_b.data(), 0, lr_b.size() * sizeof(ggml_fp16_t));
            }

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "%s: compute", tc.name);

            std::vector<float> out((size_t) ggml_nelements(y));
            ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        std::vector<float> ref = run(cpu_be, false);
        std::vector<float> got = run(vk_be,  true);
        compare_f32(tc.name, got, ref, 1e-4);
    }
    std::printf("  littlebit plain + fused pri+res: %s\n", g_fail ? "FAIL" : "ok");
}

// ------------------------------------------------------------------
// 2. GGML_OP_LITTLEBIT_MUL_MAT_ID (MoE single & fused pri+res, odd ranks, strided ids, n_x=1 & n_x=n_used)

struct lb_id_case {
    const char * name;
    int64_t d_out, d_in, r, r_r;
    int64_t n_expert, n_used, n_x, n_tok;
    int64_t ids_pad; // > 0 creates strided ids view
    bool fused_res;
};

static void test_littlebit_id(ggml_backend_dev_t vk_dev, ggml_backend_t vk_be, ggml_backend_t cpu_be) {
    std::mt19937 rng(202);
    const lb_id_case cases[] = {
        { "id_single_r153_nx1_strided",       301, 96, 153,   0, 8, 2, 1, 4, 3, false },
        { "id_single_r391_nx_nused",          275, 64, 391,   0, 6, 4, 4, 3, 0, false },
        { "id_fused_r391_r153_nx1_strided",   310, 80, 391, 153, 8, 2, 1, 5, 2, true  },
        { "id_fused_r153_r153_nx_nused",      128, 64, 153, 153, 4, 2, 2, 3, 1, true  },
    };

    for (const auto & tc : cases) {
        const int64_t rb   = (tc.r + 7) / 8;
        const int64_t rb_r = tc.fused_res ? (tc.r_r + 7) / 8 : 0;

        std::vector<uint8_t> u_b, v_b, ur_b, vr_b;
        std::vector<ggml_fp16_t> h_b, g_b, l_b, hr_b, gr_b, lr_b;
        std::vector<float> x_b;

        fill_sign_bytes(u_b, tc.r, tc.d_out * tc.n_expert, rng);
        fill_sign_bytes(v_b, tc.r, tc.d_in * tc.n_expert, rng);
        fill_f16(h_b, (size_t) tc.d_out * (size_t) tc.n_expert, rng);
        fill_f16(g_b, (size_t) tc.d_in  * (size_t) tc.n_expert, rng);
        fill_f16(l_b, (size_t) tc.r     * (size_t) tc.n_expert, rng);
        fill_f32(x_b, (size_t) tc.d_in  * (size_t) tc.n_x * (size_t) tc.n_tok, rng);

        if (tc.fused_res) {
            fill_sign_bytes(ur_b, tc.r_r, tc.d_out * tc.n_expert, rng);
            fill_sign_bytes(vr_b, tc.r_r, tc.d_in * tc.n_expert, rng);
            fill_f16(hr_b, (size_t) tc.d_out * (size_t) tc.n_expert, rng);
            fill_f16(gr_b, (size_t) tc.d_in  * (size_t) tc.n_expert, rng);
            fill_f16(lr_b, (size_t) tc.r_r   * (size_t) tc.n_expert, rng);
        }

        const int64_t ids_cols = tc.n_used + tc.ids_pad;
        std::vector<int32_t> ids_full((size_t) ids_cols * (size_t) tc.n_tok, -1);
        std::uniform_int_distribution<int32_t> ed(0, (int32_t) (tc.n_expert - 1));
        for (int64_t t = 0; t < tc.n_tok; ++t) {
            for (int64_t s = 0; s < tc.n_used; ++s) {
                ids_full[(size_t) t * (size_t) ids_cols + (size_t) s] = ed(rng);
            }
        }

        auto run = [&](ggml_backend_t be, bool check_support) -> std::vector<float> {
            ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);

            ggml_tensor * u        = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  rb, tc.d_out, tc.n_expert);
            ggml_tensor * xt       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.d_in, tc.n_x, tc.n_tok);
            ggml_tensor * v        = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  rb, tc.d_in, tc.n_expert);
            ggml_tensor * ht       = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, tc.d_out, tc.n_expert);
            ggml_tensor * gt       = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, tc.d_in, tc.n_expert);
            ggml_tensor * lt       = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, tc.r, tc.n_expert);
            ggml_tensor * ids_base = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ids_cols, tc.n_tok);
            ggml_tensor * ids      = (tc.ids_pad > 0)
                                     ? ggml_view_2d(ctx, ids_base, tc.n_used, tc.n_tok, ids_base->nb[1], 0)
                                     : ids_base;

            ggml_tensor * ur = nullptr, * vr = nullptr, * hr = nullptr, * gr = nullptr, * lr = nullptr;
            ggml_tensor * y  = nullptr;
            if (tc.fused_res) {
                ur = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  rb_r, tc.d_out, tc.n_expert);
                vr = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  rb_r, tc.d_in, tc.n_expert);
                hr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, tc.d_out, tc.n_expert);
                gr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, tc.d_in, tc.n_expert);
                lr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, tc.r_r, tc.n_expert);
                y  = ggml_littlebit_mul_mat_id_res(ctx, u, xt, v, ht, gt, lt, ids, ur, vr, hr, gr, lr);
            } else {
                y  = ggml_littlebit_mul_mat_id(ctx, u, xt, v, ht, gt, lt, ids);
            }

            if (check_support) {
                CHECK(ggml_backend_dev_supports_op(vk_dev, y), "%s: Vulkan dev should support op", tc.name);
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            CHECK(buf != nullptr, "%s: alloc", tc.name);

            ggml_backend_tensor_set(u,        u_b.data(),      0, u_b.size());
            ggml_backend_tensor_set(xt,       x_b.data(),      0, x_b.size() * sizeof(float));
            ggml_backend_tensor_set(v,        v_b.data(),      0, v_b.size());
            ggml_backend_tensor_set(ht,       h_b.data(),      0, h_b.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(gt,       g_b.data(),      0, g_b.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(lt,       l_b.data(),      0, l_b.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(ids_base, ids_full.data(), 0, ids_full.size() * sizeof(int32_t));
            if (tc.fused_res) {
                ggml_backend_tensor_set(ur, ur_b.data(), 0, ur_b.size());
                ggml_backend_tensor_set(vr, vr_b.data(), 0, vr_b.size());
                ggml_backend_tensor_set(hr, hr_b.data(), 0, hr_b.size() * sizeof(ggml_fp16_t));
                ggml_backend_tensor_set(gr, gr_b.data(), 0, gr_b.size() * sizeof(ggml_fp16_t));
                ggml_backend_tensor_set(lr, lr_b.data(), 0, lr_b.size() * sizeof(ggml_fp16_t));
            }

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "%s: compute", tc.name);

            std::vector<float> out((size_t) ggml_nelements(y));
            ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        std::vector<float> ref = run(cpu_be, false);
        std::vector<float> got = run(vk_be,  true);
        compare_f32(tc.name, got, ref, 1e-4);
    }
    std::printf("  littlebit MoE MUL_MAT_ID + fused pri+res: %s\n", g_fail ? "FAIL" : "ok");
}

// ------------------------------------------------------------------
// 3. GGML_OP_OPT_STEP_EX parity (Vulkan vs CPU)

struct opt_case {
    const char * name;
    int rule;
    ggml_type ptype;
    int round;
    bool use_master;
    bool cautious;
    bool cwd;
    bool active;
    int block;
    int steps;
    int64_t n;
    int64_t elem_offset;
    bool inject_nan_grad;
    bool sf_switch_test;
};

struct opt_result {
    std::vector<uint8_t> x_raw;
    std::vector<float> x_f32;
    std::vector<float> master;
    std::vector<std::vector<uint8_t>> st_raw;
};

static opt_result run_opt_case(ggml_backend_dev_t check_dev, ggml_backend_t be, const opt_case & tc,
                               const std::vector<float> & x0, const std::vector<std::vector<float>> & grads) {
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * x = ggml_new_tensor_1d(ctx, tc.ptype, tc.n);
    ggml_set_param(x);
    ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.n);
    ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, GGML_OPT_STEP_N_PARS);
    ggml_tensor * m = tc.use_master ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.n) : nullptr;

    enum ggml_type st_types[4];
    int64_t st_n[4];
    const int ns = ggml_opt_step_ex_state_layout(tc.rule, x->ne, tc.block, st_types, st_n);
    ggml_tensor * st[4] = { nullptr, nullptr, nullptr, nullptr };
    for (int k = 0; k < ns; ++k) {
        st[k] = ggml_new_tensor_1d(ctx, st_types[k], st_n[k]);
    }

    ggml_tensor * out = ggml_opt_step_ex(ctx, x, g, p, m, st[0], st[1], st[2], st[3],
                                         tc.rule, tc.round, 42u, ggml_opt_name_salt(tc.name), tc.elem_offset, tc.block);

    if (check_dev) {
        CHECK(ggml_backend_dev_supports_op(check_dev, out), "%s: Vulkan dev should support op", tc.name);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    CHECK(buf != nullptr, "%s: alloc", tc.name);

    // Initialize x (and master)
    if (tc.ptype == GGML_TYPE_F32) {
        ggml_backend_tensor_set(x, x0.data(), 0, (size_t) tc.n * sizeof(float));
    } else if (tc.ptype == GGML_TYPE_BF16) {
        std::vector<uint16_t> xb((size_t) tc.n);
        for (int64_t i = 0; i < tc.n; ++i) xb[i] = ggml_opt_f32_to_bf16_rn(x0[i]);
        ggml_backend_tensor_set(x, xb.data(), 0, xb.size() * sizeof(uint16_t));
    } else {
        std::vector<uint16_t> xh((size_t) tc.n);
        for (int64_t i = 0; i < tc.n; ++i) xh[i] = ggml_opt_f32_to_f16_rn(x0[i]);
        ggml_backend_tensor_set(x, xh.data(), 0, xh.size() * sizeof(uint16_t));
    }
    if (m) {
        ggml_backend_tensor_set(m, x0.data(), 0, (size_t) tc.n * sizeof(float));
    }
    for (int k = 0; k < ns; ++k) {
        std::vector<uint8_t> zeros(ggml_nbytes(st[k]), 0);
        ggml_backend_tensor_set(st[k], zeros.data(), 0, zeros.size());
    }

    const float lr = 0.02f;
    const float b1 = 0.9f;
    const float b2 = 0.99f;
    const float eps = 1e-6f;
    const float wd = 0.01f;
    const float mom = 0.9f;

    for (int step = 1; step <= tc.steps; ++step) {
        ggml_backend_tensor_set(g, grads[step - 1].data(), 0, (size_t) tc.n * sizeof(float));
        float pars[GGML_OPT_STEP_N_PARS] = {};
        pars[GGML_OPT_STEP_PAR_LR]         = lr;
        pars[GGML_OPT_STEP_PAR_BETA1]      = b1;
        pars[GGML_OPT_STEP_PAR_BETA2]      = b2;
        pars[GGML_OPT_STEP_PAR_EPS]        = eps;
        pars[GGML_OPT_STEP_PAR_WD]         = wd;
        pars[GGML_OPT_STEP_PAR_BETA1H]     = 1.0f / (1.0f - std::pow(b1, (float) step));
        pars[GGML_OPT_STEP_PAR_BETA2H]     = 1.0f / (1.0f - std::pow(b2, (float) step));
        pars[GGML_OPT_STEP_PAR_STEP_F]     = (float) step;
        const uint32_t step_u = (uint32_t) step;
        std::memcpy(&pars[GGML_OPT_STEP_PAR_STEP_U32], &step_u, sizeof(uint32_t));
        pars[GGML_OPT_STEP_PAR_MOMENTUM]   = mom;
        pars[GGML_OPT_STEP_PAR_ACTIVE]     = tc.active ? 1.0f : 0.0f;
        pars[GGML_OPT_STEP_PAR_CAUTIOUS]   = tc.cautious ? 1.0f : 0.0f;
        pars[GGML_OPT_STEP_PAR_CWD]        = tc.cwd ? 1.0f : 0.0f;
        pars[GGML_OPT_STEP_PAR_MARS_GAMMA] = 0.025f;
        pars[GGML_OPT_STEP_PAR_SF_BETA]    = 0.9f;
        pars[GGML_OPT_STEP_PAR_SF_MODE]    = 0.0f;

        ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
        CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "%s: step %d compute", tc.name, step);
    }

    if (tc.sf_switch_test && tc.rule == GGML_OPT_STEP_RULE_SCHEDULE_FREE) {
        float pars[GGML_OPT_STEP_N_PARS] = {};
        pars[GGML_OPT_STEP_PAR_ACTIVE]  = 1.0f;
        pars[GGML_OPT_STEP_PAR_SF_BETA] = 0.9f;
        pars[GGML_OPT_STEP_PAR_SF_MODE] = 1.0f; // train -> eval
        ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
        CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "%s: sf eval switch", tc.name);

        pars[GGML_OPT_STEP_PAR_SF_MODE] = -1.0f; // eval -> train
        ggml_backend_tensor_set(p, pars, 0, sizeof(pars));
        CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "%s: sf train switch", tc.name);
    }

    opt_result res;
    res.x_raw.resize(ggml_nbytes(x));
    ggml_backend_tensor_get(x, res.x_raw.data(), 0, res.x_raw.size());
    res.x_f32.resize((size_t) tc.n);
    if (tc.ptype == GGML_TYPE_F32) {
        std::memcpy(res.x_f32.data(), res.x_raw.data(), res.x_raw.size());
    } else if (tc.ptype == GGML_TYPE_BF16) {
        const uint16_t * h = (const uint16_t *) res.x_raw.data();
        for (int64_t i = 0; i < tc.n; ++i) res.x_f32[i] = ggml_opt_bf16_to_f32(h[i]);
    } else {
        const uint16_t * h = (const uint16_t *) res.x_raw.data();
        for (int64_t i = 0; i < tc.n; ++i) res.x_f32[i] = ggml_opt_f16_to_f32(h[i]);
    }
    if (m) {
        res.master.resize((size_t) tc.n);
        ggml_backend_tensor_get(m, res.master.data(), 0, res.master.size() * sizeof(float));
    }
    res.st_raw.resize((size_t) ns);
    for (int k = 0; k < ns; ++k) {
        res.st_raw[k].resize(ggml_nbytes(st[k]));
        ggml_backend_tensor_get(st[k], res.st_raw[k].data(), 0, res.st_raw[k].size());
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static void test_opt_step_ex_fallback(ggml_backend_dev_t vk_dev) {
    const int unsupported_rules[] = {
        GGML_OPT_STEP_RULE_ADAFACTOR,
        GGML_OPT_STEP_RULE_MEQMUON,
        GGML_OPT_STEP_RULE_NORMUON,
        GGML_OPT_STEP_RULE_RESQADAM,
        GGML_OPT_STEP_RULE_APOLLO,
        GGML_OPT_STEP_RULE_DION,
        GGML_OPT_STEP_RULE_DION3,
    };
    for (int rule : unsupported_rules) {
        ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 16);
        ggml_set_param(x);
        ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 16);
        ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, GGML_OPT_STEP_N_PARS);
        enum ggml_type st_types[4];
        int64_t st_n[4];
        const int ns = ggml_opt_step_ex_state_layout(rule, x->ne, 8, st_types, st_n);
        ggml_tensor * st[4] = { nullptr, nullptr, nullptr, nullptr };
        for (int k = 0; k < ns; ++k) st[k] = ggml_new_tensor_1d(ctx, st_types[k], st_n[k]);
        ggml_tensor * out = ggml_opt_step_ex(ctx, x, g, p, nullptr, st[0], st[1], st[2], st[3],
                                             rule, GGML_OPT_STEP_ROUND_NEAREST, 1, 2, 0, 8);
        CHECK(!ggml_backend_dev_supports_op(vk_dev, out), "rule %d should fall back to CPU on Vulkan", rule);
        ggml_free(ctx);
    }
    std::printf("  opt_step_ex matrix/SVD CPU fallback check: %s\n", g_fail ? "FAIL" : "ok");
}

static void test_opt_step_ex(ggml_backend_dev_t vk_dev, ggml_backend_t vk_be, ggml_backend_t cpu_be) {
    test_opt_step_ex_fallback(vk_dev);

    std::mt19937 rng(303);
    const opt_case cases[] = {
        { "adamw_f32",              GGML_OPT_STEP_RULE_ADAMW,         GGML_TYPE_F32,  GGML_OPT_STEP_ROUND_NEAREST,    false, false, false, true,  256, 4, 307,  0,    true,  false },
        { "adamw_bf16_sr_offset",   GGML_OPT_STEP_RULE_ADAMW,         GGML_TYPE_BF16, GGML_OPT_STEP_ROUND_STOCHASTIC, false, false, true,  true,  256, 4, 307,  1029, true,  false },
        { "adamw_f16_sr",           GGML_OPT_STEP_RULE_ADAMW,         GGML_TYPE_F16,  GGML_OPT_STEP_ROUND_STOCHASTIC, false, true,  false, true,  256, 3, 261,  77,   false, false },
        { "adamw_bf16_master",      GGML_OPT_STEP_RULE_ADAMW,         GGML_TYPE_BF16, GGML_OPT_STEP_ROUND_STOCHASTIC, true,  false, true,  true,  256, 3, 199,  0,    false, false },
        { "sgdm_f32_cwd_cautious",  GGML_OPT_STEP_RULE_SGDM,          GGML_TYPE_F32,  GGML_OPT_STEP_ROUND_NEAREST,    false, true,  true,  true,  256, 4, 313,  0,    false, false },
        { "lion_bf16_sr_cwd",       GGML_OPT_STEP_RULE_LION,          GGML_TYPE_BF16, GGML_OPT_STEP_ROUND_STOCHASTIC, false, true,  true,  true,  256, 4, 295,  512,  false, false },
        { "adopt_f32_cwd",          GGML_OPT_STEP_RULE_ADOPT,         GGML_TYPE_F32,  GGML_OPT_STEP_ROUND_NEAREST,    false, true,  true,  true,  256, 4, 289,  0,    false, false },
        { "mars_m_f32_cwd",         GGML_OPT_STEP_RULE_MARS_M,        GGML_TYPE_F32,  GGML_OPT_STEP_ROUND_NEAREST,    false, true,  true,  true,  256, 4, 301,  0,    false, false },
        { "sf_f32_cwd_switch",      GGML_OPT_STEP_RULE_SCHEDULE_FREE, GGML_TYPE_F32,  GGML_OPT_STEP_ROUND_NEAREST,    false, true,  true,  true,  256, 4, 277,  0,    false, true  },
        { "sf_bf16_sr_switch",      GGML_OPT_STEP_RULE_SCHEDULE_FREE, GGML_TYPE_BF16, GGML_OPT_STEP_ROUND_STOCHASTIC, false, false, true,  true,  256, 3, 259,  33,   false, true  },
        { "adamw8_f32_b64",         GGML_OPT_STEP_RULE_ADAMW8BIT,     GGML_TYPE_F32,  GGML_OPT_STEP_ROUND_NEAREST,    false, true,  true,  true,  64,  4, 307,  17,   false, false },
        { "adamw8_bf16_sr_b512",    GGML_OPT_STEP_RULE_ADAMW8BIT,     GGML_TYPE_BF16, GGML_OPT_STEP_ROUND_STOCHASTIC, false, false, true,  true,  512, 3, 531,  91,   false, false },
        { "adamw4_zipsr_f32_b64",   GGML_OPT_STEP_RULE_ADAMW4BIT,     GGML_TYPE_F32,  GGML_OPT_STEP_ROUND_NEAREST,    false, true,  true,  true,  64,  4, 307,  29,   false, false },
        { "adamw4_zipsr_bf16_b512", GGML_OPT_STEP_RULE_ADAMW4BIT,     GGML_TYPE_BF16, GGML_OPT_STEP_ROUND_STOCHASTIC, false, false, true,  true,  512, 3, 531,  123,  false, false },
        { "lion8_bf16_sr_b128",     GGML_OPT_STEP_RULE_LION8BIT,      GGML_TYPE_BF16, GGML_OPT_STEP_ROUND_STOCHASTIC, false, true,  true,  true,  128, 4, 303,  55,   false, false },
        { "lion4_bf16_sr_b128",     GGML_OPT_STEP_RULE_LION4BIT,      GGML_TYPE_BF16, GGML_OPT_STEP_ROUND_STOCHASTIC, false, true,  true,  true,  128, 4, 303,  67,   false, false },
        { "adamw_inactive",         GGML_OPT_STEP_RULE_ADAMW,         GGML_TYPE_BF16, GGML_OPT_STEP_ROUND_STOCHASTIC, false, false, false, false, 256, 2, 131,  0,    false, false },
    };

    for (const auto & tc : cases) {
        std::vector<float> x0;
        fill_f32(x0, (size_t) tc.n, rng, -1.5f, 1.5f);
        std::vector<std::vector<float>> grads((size_t) tc.steps);
        for (int s = 0; s < tc.steps; ++s) {
            fill_f32(grads[s], (size_t) tc.n, rng, -0.8f, 0.8f);
            if (tc.inject_nan_grad && tc.n > 17) {
                grads[s][7]  = NAN;
                grads[s][16] = INFINITY;
            }
        }

        opt_result ref = run_opt_case(nullptr, cpu_be, tc, x0, grads);
        opt_result got = run_opt_case(vk_dev,  vk_be,  tc, x0, grads);

        if (!tc.active) {
            CHECK(got.x_raw == ref.x_raw, "%s: inactive step modified x", tc.name);
            CHECK(got.st_raw == ref.st_raw, "%s: inactive step modified optimizer state", tc.name);
            continue;
        }

        const bool is_quant = (tc.rule == GGML_OPT_STEP_RULE_ADAMW8BIT || tc.rule == GGML_OPT_STEP_RULE_ADAMW4BIT ||
                               tc.rule == GGML_OPT_STEP_RULE_LION8BIT  || tc.rule == GGML_OPT_STEP_RULE_LION4BIT);
        if (tc.ptype == GGML_TYPE_F32) {
            // Quantized 4-bit/8-bit rules have SR boundary crossings from 1-ULP GPU vs CPU F32 rounding;
            // allow tight value tolerance for quantized rules and very tight tolerance for F32 rules.
            compare_f32(tc.name, got.x_f32, ref.x_f32, is_quant ? 2e-3 : 1e-4);
        } else {
            // BF16 / F16: check raw bit match rate and max value difference (within 1 ULP of BF16/F16)
            const uint16_t * gr = (const uint16_t *) got.x_raw.data();
            const uint16_t * rr = (const uint16_t *) ref.x_raw.data();
            size_t bit_diffs = 0;
            double max_abs = 0.0;
            for (int64_t i = 0; i < tc.n; ++i) {
                if (gr[i] != rr[i]) ++bit_diffs;
                max_abs = std::max(max_abs, std::fabs((double) got.x_f32[i] - (double) ref.x_f32[i]));
            }
            // Non-finite gradient lanes must preserve exact original bits
            if (tc.inject_nan_grad && tc.n > 17) {
                CHECK(gr[7] == rr[7] && gr[16] == rr[16], "%s: non-finite grad lane not preserved", tc.name);
            }
            const double max_allowed = (tc.ptype == GGML_TYPE_BF16) ? 0.04 : 0.005;
            CHECK(max_abs <= max_allowed, "%s: low-prec max_abs=%.4g > %.4g (bit_diffs=%zu/%lld)",
                  tc.name, max_abs, max_allowed, bit_diffs, (long long) tc.n);
            CHECK(bit_diffs * 20 <= (size_t) tc.n + 2, "%s: too many SR bit mismatches %zu / %lld",
                  tc.name, bit_diffs, (long long) tc.n);
            if (tc.use_master) {
                compare_f32(tc.name, got.master, ref.master, 1e-4);
            }
        }

        // Compare optimizer state buffers between Vulkan and CPU to catch silent state corruption
        CHECK(got.st_raw.size() == ref.st_raw.size(), "%s: state buffer count mismatch", tc.name);
        for (size_t k = 0; k < got.st_raw.size() && k < ref.st_raw.size(); ++k) {
            CHECK(got.st_raw[k].size() == ref.st_raw[k].size(), "%s: state[%zu] byte size mismatch", tc.name, k);
            if (!is_quant && (got.st_raw[k].size() % sizeof(float) == 0)) {
                const size_t nf = got.st_raw[k].size() / sizeof(float);
                std::vector<float> gs(nf), rs(nf);
                std::memcpy(gs.data(), got.st_raw[k].data(), got.st_raw[k].size());
                std::memcpy(rs.data(), ref.st_raw[k].data(), ref.st_raw[k].size());
                // For BF16/F16 Schedule-Free without master weights, x is rounded each step so z tracks rounded x within BF16 precision
                const double st_tol = (tc.ptype != GGML_TYPE_F32 && !tc.use_master && tc.rule == GGML_OPT_STEP_RULE_SCHEDULE_FREE) ? 0.06 : 1e-4;
                compare_f32(tc.name, gs, rs, st_tol);
            }
        }
    }
    std::printf("  opt_step_ex Vulkan vs CPU parity: %s\n", g_fail ? "FAIL" : "ok");
}

int main() {
    ggml_backend_load_all();

    ggml_backend_dev_t vk_dev = find_vulkan_dev();
    if (!vk_dev) {
        std::printf("SKIP: no Vulkan device available\n");
        return 0;
    }

    ggml_backend_t vk_be  = ggml_backend_dev_init(vk_dev, nullptr);
    ggml_backend_t cpu_be = ggml_backend_cpu_init();
    if (!vk_be || !cpu_be) {
        std::fprintf(stderr, "FAIL: could not initialize Vulkan/CPU backends\n");
        if (vk_be)  ggml_backend_free(vk_be);
        if (cpu_be) ggml_backend_free(cpu_be);
        return 1;
    }

    std::printf("test-vulkan-littlebit-opt: device=%s\n", ggml_backend_dev_name(vk_dev));

    test_littlebit_plain(vk_dev, vk_be, cpu_be);
    test_littlebit_id(vk_dev, vk_be, cpu_be);
    test_opt_step_ex(vk_dev, vk_be, cpu_be);

    ggml_backend_free(vk_be);
    ggml_backend_free(cpu_be);

    if (g_fail) {
        std::printf("test-vulkan-littlebit-opt: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("test-vulkan-littlebit-opt: OK\n");
    return 0;
}
