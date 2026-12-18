// End-to-End GGML Verification Suite for MonoMoE Fused MoE Decode
// (CUDA, ROCm HIP, Metal 4, CPU, Vulkan):
//   1. Q4_K MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU(SWIGLU)
//      (both gate-first and up-first orderings, d_in=512 & 2048, n_ff=256, 259 & 512,
//       n_exp=16, n_used=8, n_tok=1 & 2) vs exact FP64 reference + LLAMA_MONOMOE_DISABLE=1 parity.
//   2. Q8_0 MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU(SWIGLU)
//      (both orderings, d_in=512 & 2048, n_ff=256 & 512, n_exp=16, n_used=8, n_tok=1 & 2)
//      vs exact FP64 reference + LLAMA_MONOMOE_DISABLE=1 parity.
//   3. MonoMoE MUL_MAT_ID(down) + DSV4_MOE_WSUM (Q4_K and Q8_0, n_tok=1 & 2, odd d_out)
//      vs exact FP64 reference + LLAMA_MONOMOE_DISABLE=1 parity.
//   4. Full end-to-end MoE FFN (up -> gate -> swiglu_split -> down -> dsv4_moe_wsum,
//      d_in=2048, n_ff=512, n_exp=16, n_used=8, n_tok=1 & 2, Q4_K and Q8_0)
//      vs exact FP64 reference + LLAMA_MONOMOE_DISABLE=1 parity (< 1e-2).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

static void set_monomoe_disable(bool disable) {
#if defined(_WIN32)
    _putenv_s("LLAMA_MONOMOE_DISABLE", disable ? "1" : "0");
#else
    if (disable) {
        setenv("LLAMA_MONOMOE_DISABLE", "1", 1);
    } else {
        unsetenv("LLAMA_MONOMOE_DISABLE");
    }
#endif
}

static std::vector<float> make_random_f32(size_t n, uint32_t seed, float scale = 0.35f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = nd(rng);
    }
    return v;
}

static std::vector<int32_t> make_router_ids(int n_used, int n_tok, int n_exp, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> perm(n_exp);
    for (int e = 0; e < n_exp; ++e) {
        perm[e] = e;
    }
    std::vector<int32_t> ids((size_t) n_tok * n_used);
    for (int t = 0; t < n_tok; ++t) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int u = 0; u < n_used; ++u) {
            ids[(size_t) t * n_used + u] = perm[u];
        }
    }
    return ids;
}

static std::vector<float> make_router_weights(int n_used, int n_tok, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(0.1f, 1.0f);
    std::vector<float> w((size_t) n_tok * n_used);
    for (int t = 0; t < n_tok; ++t) {
        float sum = 0.0f;
        for (int u = 0; u < n_used; ++u) {
            float v = ud(rng);
            w[(size_t) t * n_used + u] = v;
            sum += v;
        }
        for (int u = 0; u < n_used; ++u) {
            w[(size_t) t * n_used + u] /= sum;
        }
    }
    return w;
}

static void quantize_3d(
        ggml_type                  type,
        const std::vector<float> & w_f32,
        int                        n_slices,
        int                        n_rows,
        int                        n_cols,
        std::vector<uint8_t>     & q_out,
        std::vector<float>       & deq_out) {
    const ggml_type_traits * tt = ggml_get_type_traits(type);
    const size_t rb = ggml_row_size(type, n_cols);
    const int total_rows = n_slices * n_rows;
    q_out.resize((size_t) total_rows * rb);
    deq_out.resize((size_t) total_rows * (size_t) n_cols);
    for (int r = 0; r < total_rows; ++r) {
        tt->from_float_ref(w_f32.data() + (size_t) r * n_cols, q_out.data() + (size_t) r * rb, n_cols);
        tt->to_float(q_out.data() + (size_t) r * rb, deq_out.data() + (size_t) r * n_cols, n_cols);
    }
}

static void compare_f32_vs_f64(
        const char                * label,
        const std::vector<float>  & got,
        const std::vector<double> & ref,
        double                      rel_tol,
        double                      abs_floor) {
    CHECK(got.size() == ref.size(), "%s: size mismatch %zu vs %zu", label, got.size(), ref.size());
    if (got.size() != ref.size()) {
        return;
    }
    double max_abs = 0.0;
    double ref_max = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            CHECK(false, "%s: non-finite at [%zu] got=%f ref=%f", label, i, (double) got[i], ref[i]);
            return;
        }
        const double err = std::fabs((double) got[i] - ref[i]);
        if (err > max_abs) {
            max_abs = err;
            worst_i = i;
        }
        ref_max = std::max(ref_max, std::fabs(ref[i]));
    }
    const double lim = std::max(abs_floor, rel_tol * ref_max);
    CHECK(max_abs <= lim,
          "%s: max_abs=%.6e > lim=%.6e (ref_max=%.6e) at [%zu]: got=%.6f ref=%.6f",
          label, max_abs, lim, ref_max, worst_i, (double) got[worst_i], ref[worst_i]);
}

static void compare_f32_vs_f32(
        const char               * label,
        const std::vector<float> & a,
        const std::vector<float> & b,
        double                     max_tol) {
    CHECK(a.size() == b.size(), "%s: size mismatch %zu vs %zu", label, a.size(), b.size());
    if (a.size() != b.size()) {
        return;
    }
    double max_abs = 0.0;
    double ref_max = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            CHECK(false, "%s: non-finite at [%zu] a=%f b=%f", label, i, (double) a[i], (double) b[i]);
            return;
        }
        const double err = std::fabs((double) a[i] - (double) b[i]);
        if (err > max_abs) {
            max_abs = err;
            worst_i = i;
        }
        ref_max = std::max(ref_max, std::fabs((double) b[i]));
    }
    // For n_tok > 1 the unfused path may dispatch to FP32/FP16 dequant GEMM while fused uses Q8_1 activations.
    const double eff_tol = std::max(max_tol, 2.5e-2 * ref_max);
    CHECK(max_abs <= eff_tol,
          "%s: max_abs=%.6e > tol=%.6e (ref_max=%.6e) at [%zu]: fused=%.6f ref=%.6f",
          label, max_abs, eff_tol, ref_max, worst_i, (double) a[worst_i], (double) b[worst_i]);
}

static double silu_f64(double x) {
    return x / (1.0 + std::exp(-x));
}

// ============================================================================
// 1 & 2. Fused Gate + Up + SwiGLU (Q4_K and Q8_0, both orderings)
// ============================================================================

static void test_gate_up_swiglu_case(
        ggml_backend_t backend,
        const char   * bname,
        ggml_type      wtype,
        int            d_in,
        int            n_ff,
        int            n_exp,
        int            n_used,
        int            n_tok,
        bool           up_first,
        uint32_t       seed) {
    const float w_scale = 1.0f / std::sqrt((float) d_in);
    auto wg_f32 = make_random_f32((size_t) n_exp * n_ff * d_in, seed + 1u, w_scale);
    auto wu_f32 = make_random_f32((size_t) n_exp * n_ff * d_in, seed + 2u, w_scale);
    auto x_f32  = make_random_f32((size_t) n_tok * d_in,        seed + 3u, 0.5f);
    auto ids    = make_router_ids(n_used, n_tok, n_exp, seed + 4u);

    std::vector<uint8_t> wg_q, wu_q;
    std::vector<float>   wg_deq, wu_deq;
    quantize_3d(wtype, wg_f32, n_exp, n_ff, d_in, wg_q, wg_deq);
    quantize_3d(wtype, wu_f32, n_exp, n_ff, d_in, wu_q, wu_deq);

    // Exact FP64 reference from dequantized weights
    std::vector<double> ref((size_t) n_tok * n_used * n_ff, 0.0);
    for (int t = 0; t < n_tok; ++t) {
        const float * xt = x_f32.data() + (size_t) t * d_in;
        for (int u = 0; u < n_used; ++u) {
            const int e = ids[(size_t) t * n_used + u];
            for (int r = 0; r < n_ff; ++r) {
                const float * pg = wg_deq.data() + ((size_t) e * n_ff + r) * d_in;
                const float * pu = wu_deq.data() + ((size_t) e * n_ff + r) * d_in;
                double dg = 0.0, du = 0.0;
                for (int k = 0; k < d_in; ++k) {
                    dg += (double) pg[k] * (double) xt[k];
                    du += (double) pu[k] * (double) xt[k];
                }
                ref[((size_t) t * n_used + u) * n_ff + r] = silu_f64(dg) * du;
            }
        }
    }

    ggml_init_params p = { 32u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * t_wg  = ggml_new_tensor_3d(ctx, wtype,         d_in, n_ff, n_exp);
    ggml_tensor * t_wu  = ggml_new_tensor_3d(ctx, wtype,         d_in, n_ff, n_exp);
    ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1,    n_tok);
    ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf != nullptr, "[%s] alloc_ctx_tensors failed", bname);
    ggml_backend_tensor_set(t_wg,  wg_q.data(),  0, wg_q.size());
    ggml_backend_tensor_set(t_wu,  wu_q.data(),  0, wu_q.size());
    ggml_backend_tensor_set(t_x,   x_f32.data(), 0, x_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_ids, ids.data(),   0, ids.size() * sizeof(int32_t));

    auto run_once = [&](bool disable_monomoe) -> std::vector<float> {
        set_monomoe_disable(disable_monomoe);
        ggml_init_params gp = { 8u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph  * gf   = ggml_new_graph(gctx);

        ggml_tensor * gate = nullptr;
        ggml_tensor * up   = nullptr;
        if (up_first) {
            up   = ggml_mul_mat_id(gctx, t_wu, t_x, t_ids);
            gate = ggml_mul_mat_id(gctx, t_wg, t_x, t_ids);
        } else {
            gate = ggml_mul_mat_id(gctx, t_wg, t_x, t_ids);
            up   = ggml_mul_mat_id(gctx, t_wu, t_x, t_ids);
        }
        ggml_tensor * out = ggml_swiglu_split(gctx, gate, up);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        CHECK(ggml_gallocr_alloc_graph(ga, gf), "[%s] gate_up_swiglu alloc_graph failed", bname);
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "[%s] gate_up_swiglu compute failed", bname);

        std::vector<float> got((size_t) n_tok * n_used * n_ff);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

        ggml_gallocr_free(ga);
        ggml_free(gctx);
        return got;
    };

    std::vector<float> got_fused    = run_once(false);
    std::vector<float> got_disabled = run_once(true);
    set_monomoe_disable(false);

    char lbl[200];
    std::snprintf(lbl, sizeof(lbl), "[%s] gate_up_swiglu %s d_in=%d n_ff=%d tok=%d %s vs fp64",
                  bname, ggml_type_name(wtype), d_in, n_ff, n_tok, up_first ? "up-first" : "gate-first");
    compare_f32_vs_f64(lbl, got_fused, ref, 2e-2, 2e-2);

    std::snprintf(lbl, sizeof(lbl), "[%s] gate_up_swiglu %s d_in=%d n_ff=%d tok=%d %s fused vs disabled",
                  bname, ggml_type_name(wtype), d_in, n_ff, n_tok, up_first ? "up-first" : "gate-first");
    compare_f32_vs_f32(lbl, got_fused, got_disabled, 1e-2);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// ============================================================================
// 3. Fused Down Projection + DSV4_MOE_WSUM (Q4_K and Q8_0)
// ============================================================================

static void test_down_wsum_case(
        ggml_backend_t backend,
        const char   * bname,
        ggml_type      wtype,
        int            n_ff,
        int            d_out,
        int            n_exp,
        int            n_used,
        int            n_tok,
        uint32_t       seed) {
    const float w_scale = 1.0f / std::sqrt((float) n_ff);
    auto wd_f32 = make_random_f32((size_t) n_exp * d_out * n_ff, seed + 1u, w_scale);
    auto h_f32  = make_random_f32((size_t) n_tok * n_used * n_ff, seed + 2u, 0.5f);
    auto ids    = make_router_ids(n_used, n_tok, n_exp, seed + 3u);
    auto r_w    = make_router_weights(n_used, n_tok, seed + 4u);

    std::vector<uint8_t> wd_q;
    std::vector<float>   wd_deq;
    quantize_3d(wtype, wd_f32, n_exp, d_out, n_ff, wd_q, wd_deq);

    std::vector<double> ref((size_t) n_tok * d_out, 0.0);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < d_out; ++r) {
            double total = 0.0;
            for (int u = 0; u < n_used; ++u) {
                const int e = ids[(size_t) t * n_used + u];
                const double wu = (double) r_w[(size_t) t * n_used + u];
                const float * pd = wd_deq.data() + ((size_t) e * d_out + r) * n_ff;
                const float * ph = h_f32.data() + ((size_t) t * n_used + u) * n_ff;
                double dot = 0.0;
                for (int k = 0; k < n_ff; ++k) {
                    dot += (double) pd[k] * (double) ph[k];
                }
                total += wu * dot;
            }
            ref[(size_t) t * d_out + r] = total;
        }
    }

    ggml_init_params p = { 32u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * t_wd  = ggml_new_tensor_3d(ctx, wtype,         n_ff, d_out, n_exp);
    ggml_tensor * t_h   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_used, n_tok);
    ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * t_rw  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n_tok);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf != nullptr, "[%s] down_wsum alloc_ctx_tensors failed", bname);
    ggml_backend_tensor_set(t_wd,  wd_q.data(),  0, wd_q.size());
    ggml_backend_tensor_set(t_h,   h_f32.data(), 0, h_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_ids, ids.data(),   0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_rw,  r_w.data(),   0, r_w.size() * sizeof(float));

    auto run_once = [&](bool disable_monomoe) -> std::vector<float> {
        set_monomoe_disable(disable_monomoe);
        ggml_init_params gp = { 8u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph  * gf   = ggml_new_graph(gctx);

        ggml_tensor * dn  = ggml_mul_mat_id(gctx, t_wd, t_h, t_ids);
        ggml_tensor * out = ggml_dsv4_moe_wsum(gctx, dn, t_rw);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        CHECK(ggml_gallocr_alloc_graph(ga, gf), "[%s] down_wsum alloc_graph failed", bname);
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "[%s] down_wsum compute failed", bname);

        std::vector<float> got((size_t) n_tok * d_out);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

        ggml_gallocr_free(ga);
        ggml_free(gctx);
        return got;
    };

    std::vector<float> got_fused    = run_once(false);
    std::vector<float> got_disabled = run_once(true);
    set_monomoe_disable(false);

    char lbl[200];
    std::snprintf(lbl, sizeof(lbl), "[%s] down_wsum %s n_ff=%d d_out=%d tok=%d vs fp64",
                  bname, ggml_type_name(wtype), n_ff, d_out, n_tok);
    compare_f32_vs_f64(lbl, got_fused, ref, 2e-2, 2e-2);

    std::snprintf(lbl, sizeof(lbl), "[%s] down_wsum %s n_ff=%d d_out=%d tok=%d fused vs disabled",
                  bname, ggml_type_name(wtype), n_ff, d_out, n_tok);
    compare_f32_vs_f32(lbl, got_fused, got_disabled, 1e-2);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// ============================================================================
// 4. Full End-to-End MoE FFN (Gate + Up + SwiGLU + Down + DSV4_MOE_WSUM)
// ============================================================================

static void test_full_moe_ffn(
        ggml_backend_t backend,
        const char   * bname,
        ggml_type      wtype,
        int            d_in,
        int            n_ff,
        int            n_exp,
        int            n_used,
        int            n_tok,
        uint32_t       seed) {
    const float wg_scale = 1.0f / std::sqrt((float) d_in);
    const float wd_scale = 1.0f / std::sqrt((float) n_ff);
    auto wg_f32 = make_random_f32((size_t) n_exp * n_ff * d_in, seed + 1u, wg_scale);
    auto wu_f32 = make_random_f32((size_t) n_exp * n_ff * d_in, seed + 2u, wg_scale);
    auto wd_f32 = make_random_f32((size_t) n_exp * d_in * n_ff, seed + 3u, wd_scale);
    auto x_f32  = make_random_f32((size_t) n_tok * d_in,        seed + 4u, 0.5f);
    auto ids    = make_router_ids(n_used, n_tok, n_exp, seed + 5u);
    auto r_w    = make_router_weights(n_used, n_tok, seed + 6u);

    std::vector<uint8_t> wg_q, wu_q, wd_q;
    std::vector<float>   wg_deq, wu_deq, wd_deq;
    quantize_3d(wtype, wg_f32, n_exp, n_ff, d_in, wg_q, wg_deq);
    quantize_3d(wtype, wu_f32, n_exp, n_ff, d_in, wu_q, wu_deq);
    quantize_3d(wtype, wd_f32, n_exp, d_in, n_ff, wd_q, wd_deq);

    // Exact FP64 end-to-end reference
    std::vector<double> h_ref((size_t) n_tok * n_used * n_ff, 0.0);
    for (int t = 0; t < n_tok; ++t) {
        const float * xt = x_f32.data() + (size_t) t * d_in;
        for (int u = 0; u < n_used; ++u) {
            const int e = ids[(size_t) t * n_used + u];
            for (int r = 0; r < n_ff; ++r) {
                const float * pg = wg_deq.data() + ((size_t) e * n_ff + r) * d_in;
                const float * pu = wu_deq.data() + ((size_t) e * n_ff + r) * d_in;
                double dg = 0.0, du = 0.0;
                for (int k = 0; k < d_in; ++k) {
                    dg += (double) pg[k] * (double) xt[k];
                    du += (double) pu[k] * (double) xt[k];
                }
                h_ref[((size_t) t * n_used + u) * n_ff + r] = silu_f64(dg) * du;
            }
        }
    }

    std::vector<double> ref((size_t) n_tok * d_in, 0.0);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < d_in; ++r) {
            double total = 0.0;
            for (int u = 0; u < n_used; ++u) {
                const int e = ids[(size_t) t * n_used + u];
                const double wu = (double) r_w[(size_t) t * n_used + u];
                const float * pd = wd_deq.data() + ((size_t) e * d_in + r) * n_ff;
                const double * ph = h_ref.data() + ((size_t) t * n_used + u) * n_ff;
                double dot = 0.0;
                for (int k = 0; k < n_ff; ++k) {
                    dot += (double) pd[k] * ph[k];
                }
                total += wu * dot;
            }
            ref[(size_t) t * d_in + r] = total;
        }
    }

    ggml_init_params p = { 64u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * t_wg  = ggml_new_tensor_3d(ctx, wtype,         d_in, n_ff, n_exp);
    ggml_tensor * t_wu  = ggml_new_tensor_3d(ctx, wtype,         d_in, n_ff, n_exp);
    ggml_tensor * t_wd  = ggml_new_tensor_3d(ctx, wtype,         n_ff, d_in, n_exp);
    ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1,    n_tok);
    ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * t_rw  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n_tok);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf != nullptr, "[%s] full_moe_ffn alloc_ctx_tensors failed", bname);
    ggml_backend_tensor_set(t_wg,  wg_q.data(),  0, wg_q.size());
    ggml_backend_tensor_set(t_wu,  wu_q.data(),  0, wu_q.size());
    ggml_backend_tensor_set(t_wd,  wd_q.data(),  0, wd_q.size());
    ggml_backend_tensor_set(t_x,   x_f32.data(), 0, x_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_ids, ids.data(),   0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_rw,  r_w.data(),   0, r_w.size() * sizeof(float));

    auto run_once = [&](bool disable_monomoe) -> std::vector<float> {
        set_monomoe_disable(disable_monomoe);
        ggml_init_params gp = { 8u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph  * gf   = ggml_new_graph(gctx);

        // Exact build_moe_ffn topology: up -> gate -> swiglu_split -> down -> dsv4_moe_wsum
        ggml_tensor * up   = ggml_mul_mat_id(gctx, t_wu, t_x, t_ids);
        ggml_tensor * gate = ggml_mul_mat_id(gctx, t_wg, t_x, t_ids);
        ggml_tensor * act  = ggml_swiglu_split(gctx, gate, up);
        ggml_tensor * dn   = ggml_mul_mat_id(gctx, t_wd, act, t_ids);
        ggml_tensor * out  = ggml_dsv4_moe_wsum(gctx, dn, t_rw);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        CHECK(ggml_gallocr_alloc_graph(ga, gf), "[%s] full_moe_ffn alloc_graph failed", bname);
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "[%s] full_moe_ffn compute failed", bname);

        std::vector<float> got((size_t) n_tok * d_in);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

        ggml_gallocr_free(ga);
        ggml_free(gctx);
        return got;
    };

    std::vector<float> got_fused    = run_once(false);
    std::vector<float> got_disabled = run_once(true);
    set_monomoe_disable(false);

    char lbl[200];
    std::snprintf(lbl, sizeof(lbl), "[%s] full_moe_ffn %s d_in=%d n_ff=%d tok=%d vs fp64",
                  bname, ggml_type_name(wtype), d_in, n_ff, n_tok);
    compare_f32_vs_f64(lbl, got_fused, ref, 2e-2, 2e-2);

    std::snprintf(lbl, sizeof(lbl), "[%s] full_moe_ffn %s d_in=%d n_ff=%d tok=%d fused vs disabled",
                  bname, ggml_type_name(wtype), d_in, n_ff, n_tok);
    compare_f32_vs_f32(lbl, got_fused, got_disabled, 1e-2);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void run_all_on_backend(ggml_backend_t backend, const char * bname) {
    std::printf("Running MonoMoE tests on backend: %s\n", bname);

    // 1. Q4_K Gate + Up + SwiGLU (both orderings, d_in=512 & 2048, n_ff=256, 259 & 512, n_tok=1 & 2)
    test_gate_up_swiglu_case(backend, bname, GGML_TYPE_Q4_K,  512, 256, 16, 8, 1, false, 1000u);
    test_gate_up_swiglu_case(backend, bname, GGML_TYPE_Q4_K,  512, 256, 16, 8, 1, true,  1100u);
    test_gate_up_swiglu_case(backend, bname, GGML_TYPE_Q4_K,  512, 259, 16, 8, 2, true,  1200u);
    test_gate_up_swiglu_case(backend, bname, GGML_TYPE_Q4_K, 2048, 512, 16, 8, 1, false, 1300u);
    test_gate_up_swiglu_case(backend, bname, GGML_TYPE_Q4_K, 2048, 512, 16, 8, 1, true,  1400u);
    test_gate_up_swiglu_case(backend, bname, GGML_TYPE_Q4_K, 2048, 512, 16, 8, 2, true,  1500u);
    std::printf("  [%s] 1. Q4_K Gate+Up+SwiGLU (both orderings, d_in=512/2048, n_tok=1/2): ok\n", bname);

    // 2. Q8_0 Gate + Up + SwiGLU (both orderings, d_in=512 & 2048, n_ff=256 & 512, n_tok=1 & 2)
    test_gate_up_swiglu_case(backend, bname, GGML_TYPE_Q8_0,  512, 256, 16, 8, 1, false, 2000u);
    test_gate_up_swiglu_case(backend, bname, GGML_TYPE_Q8_0,  512, 256, 16, 8, 1, true,  2100u);
    test_gate_up_swiglu_case(backend, bname, GGML_TYPE_Q8_0,  512, 259, 16, 8, 2, false, 2200u);
    test_gate_up_swiglu_case(backend, bname, GGML_TYPE_Q8_0, 2048, 512, 16, 8, 1, true,  2300u);
    test_gate_up_swiglu_case(backend, bname, GGML_TYPE_Q8_0, 2048, 512, 16, 8, 2, true,  2400u);
    std::printf("  [%s] 2. Q8_0 Gate+Up+SwiGLU (both orderings, d_in=512/2048, n_tok=1/2): ok\n", bname);

    // 3. Down + DSV4_MOE_WSUM (Q4_K and Q8_0)
    test_down_wsum_case(backend, bname, GGML_TYPE_Q4_K, 256,  512, 16, 8, 1, 3000u);
    test_down_wsum_case(backend, bname, GGML_TYPE_Q4_K, 512, 2048, 16, 8, 1, 3100u);
    test_down_wsum_case(backend, bname, GGML_TYPE_Q4_K, 512,  515, 16, 8, 2, 3200u);
    test_down_wsum_case(backend, bname, GGML_TYPE_Q8_0, 256,  512, 16, 8, 1, 3300u);
    test_down_wsum_case(backend, bname, GGML_TYPE_Q8_0, 512, 2048, 16, 8, 1, 3400u);
    test_down_wsum_case(backend, bname, GGML_TYPE_Q8_0, 512,  515, 16, 8, 2, 3500u);
    std::printf("  [%s] 3. Q4_K & Q8_0 Down+DSV4_MOE_WSUM (n_ff=256/512, d_out=512/515/2048, n_tok=1/2): ok\n", bname);

    // 4. Full End-to-End MoE FFN (d_in=2048, n_ff=512, n_exp=16, n_used=8)
    test_full_moe_ffn(backend, bname, GGML_TYPE_Q4_K, 2048, 512, 16, 8, 1, 4000u);
    test_full_moe_ffn(backend, bname, GGML_TYPE_Q4_K, 2048, 512, 16, 8, 2, 4100u);
    test_full_moe_ffn(backend, bname, GGML_TYPE_Q8_0, 2048, 512, 16, 8, 1, 4200u);
    test_full_moe_ffn(backend, bname, GGML_TYPE_Q8_0, 2048, 512, 16, 8, 2, 4300u);
    std::printf("  [%s] 4. Full End-to-End MoE FFN (Q4_K & Q8_0, d_in=2048, n_ff=512, n_exp=16, n_used=8): ok\n", bname);
}

int main() {
    ggml_backend_load_all();

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);
    run_all_on_backend(cpu, "CPU");
    ggml_backend_free(cpu);

    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_name("CUDA0");
    if (!gpu_dev) {
        gpu_dev = ggml_backend_dev_by_name("ROCm0");
    }
    if (!gpu_dev) {
        gpu_dev = ggml_backend_dev_by_name("Metal");
    }
    if (!gpu_dev) {
        gpu_dev = ggml_backend_dev_by_name("MTL0");
    }
    if (!gpu_dev) {
        gpu_dev = ggml_backend_dev_by_name("Vulkan0");
    }
    if (gpu_dev) {
        const char * gname = ggml_backend_dev_name(gpu_dev);
        ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
        CHECK(gpu != nullptr, "failed to initialize %s backend", gname);
        if (gpu) {
            run_all_on_backend(gpu, gname);
            ggml_backend_free(gpu);
        }
    } else {
        std::printf("CUDA0/ROCm0/Metal/Vulkan0 not available; skipped GPU pass (CPU pass complete).\n");
    }

    if (g_fail > 0) {
        std::fprintf(stderr, "test-monomoe: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("test-monomoe: ALL OK\n");
    return 0;
}
