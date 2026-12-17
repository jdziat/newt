// Cross-backend unit tests for:
//   [1] TD-MoE 3D Cross-Expert Tucker amortized 3-step GGML graph (V_shared -> Core[e] -> U_shared + SE + lb.bias)
//   [2] FlatQuant + OSTQuant online Kronecker activation transform ((P_L (x) P_R) x) + folded linear equivalence
//   [3] ScaleSearch NVFP4 (E2M1 + E4M3 block-16) C/C++ codec (MSE improvement vs naive absmax + dot product accuracy)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama-nvfp4-scalesearch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                     \
            std::fprintf(stderr, "\n");                                            \
            ++g_fail;                                                              \
        }                                                                          \
    } while (0)

static std::vector<float> rand_f32(size_t n, uint32_t seed, float scale = 0.3f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

static void compare_vs_ref(const char * label, const std::vector<float> & got, const std::vector<double> & ref,
                           double abs_tol, double rel_tol) {
    CHECK(got.size() == ref.size(), "%s: size mismatch %zu vs %zu", label, got.size(), ref.size());
    if (got.size() != ref.size()) {
        return;
    }
    double max_abs = 0.0;
    double ref_max = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        CHECK(std::isfinite(got[i]), "%s: non-finite value at %zu", label, i);
        const double d = std::fabs((double) got[i] - ref[i]);
        if (d > max_abs) {
            max_abs = d;
            worst = i;
        }
        ref_max = std::max(ref_max, std::fabs(ref[i]));
    }
    const double lim = std::max(abs_tol, rel_tol * ref_max);
    CHECK(max_abs <= lim, "%s: max_abs=%.6e > lim=%.6e (ref_max=%.6e) at [%zu]: got=%.6f ref=%.6f",
          label, max_abs, lim, ref_max, worst, got[worst], ref[worst]);
}

// ----------------------------------------------------------------------------
// 1. TD-MoE Amortized 3-Step Tucker Graph (matches build_littlebit_mm_id)
// ----------------------------------------------------------------------------
static void test_tdmoe_graph(ggml_backend_t backend, const char * bname) {
    const int d_in = 256, d_out = 192, r_in = 64, r_out = 48;
    const int n_exp = 8, n_used = 4, n_tok = 2;

    // Row-major weights matching td_moe.py export_tdmoe_to_gguf_tensors:
    //   v:    row-major [r_in, d_in]       -> GGML [d_in, r_in]
    //   core: row-major [n_exp, r_out, r_in] -> GGML [r_in, r_out, n_exp]
    //   u:    row-major [d_out, r_out]     -> GGML [r_out, d_out]
    auto v_f32    = rand_f32((size_t) r_in * d_in,           1001u, 0.2f);
    auto core_f32 = rand_f32((size_t) n_exp * r_out * r_in,  1002u, 0.2f);
    auto u_f32    = rand_f32((size_t) d_out * r_out,         1003u, 0.2f);
    auto bias_f32 = rand_f32((size_t) n_exp * d_out,         1004u, 0.1f);
    auto x_f32    = rand_f32((size_t) n_tok * d_in,          1005u, 0.5f);
    const std::vector<int32_t> ids = { 0, 2, 5, 7,  1, 3, 4, 6 };

    // FP64 reference: y[t, slot, o] = (U @ Core[e] @ V @ x[t])[o] + bias[e, o]
    std::vector<double> ref((size_t) n_tok * n_used * d_out, 0.0);
    for (int t = 0; t < n_tok; ++t) {
        std::vector<double> xp(r_in, 0.0);
        for (int ri = 0; ri < r_in; ++ri) {
            double s = 0.0;
            for (int k = 0; k < d_in; ++k) {
                s += (double) v_f32[(size_t) ri * d_in + k] * (double) x_f32[(size_t) t * d_in + k];
            }
            xp[ri] = s;
        }
        for (int slot = 0; slot < n_used; ++slot) {
            const int e = ids[(size_t) t * n_used + slot];
            std::vector<double> z(r_out, 0.0);
            for (int ro = 0; ro < r_out; ++ro) {
                double s = 0.0;
                for (int ri = 0; ri < r_in; ++ri) {
                    s += (double) core_f32[((size_t) e * r_out + ro) * r_in + ri] * xp[ri];
                }
                z[ro] = s;
            }
            for (int o = 0; o < d_out; ++o) {
                double s = (double) bias_f32[(size_t) e * d_out + o];
                for (int ro = 0; ro < r_out; ++ro) {
                    s += (double) u_f32[(size_t) o * r_out + ro] * z[ro];
                }
                ref[((size_t) t * n_used + slot) * d_out + o] = s;
            }
        }
    }

    ggml_init_params p = { 32u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * t_v    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in,  r_in);
    ggml_tensor * t_core = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, r_in,  r_out, n_exp);
    ggml_tensor * t_u    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r_out, d_out);
    ggml_tensor * t_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_exp);
    ggml_tensor * t_x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in,  1, n_tok);
    ggml_tensor * t_ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_v,    v_f32.data(),    0, v_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_core, core_f32.data(), 0, core_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_u,    u_f32.data(),    0, u_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_bias, bias_f32.data(), 0, bias_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_x,    x_f32.data(),    0, x_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_ids,  ids.data(),      0, ids.size() * sizeof(int32_t));

    ggml_context * gctx = ggml_init(p);
    ggml_cgraph  * gf   = ggml_new_graph(gctx);

    ggml_tensor * x_proj   = ggml_mul_mat(gctx, t_v, t_x);
    ggml_tensor * z        = ggml_mul_mat_id(gctx, t_core, x_proj, t_ids);
    ggml_tensor * y        = ggml_mul_mat(gctx, t_u, z);
    ggml_tensor * ids_flat = ggml_reshape_1d(gctx, t_ids, n_used * n_tok);
    ggml_tensor * bias_sel = ggml_reshape_3d(gctx, ggml_get_rows(gctx, t_bias, ids_flat), d_out, n_used, n_tok);
    ggml_tensor * y_out    = ggml_add(gctx, y, bias_sel);
    ggml_build_forward_expand(gf, y_out);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    CHECK(ggml_gallocr_alloc_graph(ga, gf), "[%s] tdmoe alloc_graph failed", bname);
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "[%s] tdmoe compute failed", bname);

    std::vector<float> got((size_t) n_tok * n_used * d_out);
    ggml_backend_tensor_get(y_out, got.data(), 0, got.size() * sizeof(float));
    char lbl[128];
    std::snprintf(lbl, sizeof(lbl), "[%s] tdmoe_3step", bname);
    compare_vs_ref(lbl, got, ref, 1e-3, 1e-3);

    ggml_gallocr_free(ga);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("  [%s] 1. TD-MoE Amortized 3-Step Tucker + Bias Graph: ok\n", bname);
}

// ----------------------------------------------------------------------------
// 2. FlatQuant + OSTQuant Kronecker Activation Transform (matches apply_flatquant_ost)
// ----------------------------------------------------------------------------
static void test_flatquant_ost_graph(ggml_backend_t backend, const char * bname) {
    const int d_l = 16, d_r = 16, d_in = d_l * d_r, n_tok = 3;
    auto pl_f32    = rand_f32((size_t) d_l * d_l, 2001u, 0.25f);
    auto pr_f32    = rand_f32((size_t) d_r * d_r, 2002u, 0.25f);
    auto pre_f32   = rand_f32((size_t) d_in,      2003u, 0.5f);
    auto post_f32  = rand_f32((size_t) d_in,      2004u, 0.5f);
    auto x_f32     = rand_f32((size_t) n_tok * d_in, 2005u, 0.5f);

    // FP64 reference: y = post * vec(P_L @ reshape(pre * x, [d_l, d_r]) @ P_R^T)
    std::vector<double> ref((size_t) n_tok * d_in, 0.0);
    for (int t = 0; t < n_tok; ++t) {
        std::vector<double> tmp((size_t) d_l * d_r, 0.0);
        for (int l = 0; l < d_l; ++l) {
            for (int ro = 0; ro < d_r; ++ro) {
                double s = 0.0;
                for (int ri = 0; ri < d_r; ++ri) {
                    const double xv = (double) x_f32[(size_t) t * d_in + (size_t) l * d_r + ri] *
                                      (double) pre_f32[(size_t) l * d_r + ri];
                    s += xv * (double) pr_f32[(size_t) ro * d_r + ri];
                }
                tmp[(size_t) l * d_r + ro] = s;
            }
        }
        for (int lo = 0; lo < d_l; ++lo) {
            for (int ro = 0; ro < d_r; ++ro) {
                double s = 0.0;
                for (int li = 0; li < d_l; ++li) {
                    s += (double) pl_f32[(size_t) lo * d_l + li] * tmp[(size_t) li * d_r + ro];
                }
                const size_t c = (size_t) lo * d_r + ro;
                ref[(size_t) t * d_in + c] = s * (double) post_f32[c];
            }
        }
    }

    ggml_init_params p = { 32u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * t_pl   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_l, d_l);
    ggml_tensor * t_pr   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_r, d_r);
    ggml_tensor * t_pre  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_in);
    ggml_tensor * t_post = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_in);
    ggml_tensor * t_x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_pl,   pl_f32.data(),   0, pl_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_pr,   pr_f32.data(),   0, pr_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_pre,  pre_f32.data(),  0, pre_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_post, post_f32.data(), 0, post_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_x,    x_f32.data(),    0, x_f32.size() * sizeof(float));

    ggml_context * gctx = ggml_init(p);
    ggml_cgraph  * gf   = ggml_new_graph(gctx);

    ggml_tensor * xs = ggml_mul(gctx, t_x, t_pre);
    ggml_tensor * xm = ggml_reshape_3d(gctx, xs, d_r, d_l, n_tok);
    ggml_tensor * y1 = ggml_mul_mat(gctx, t_pr, xm);
    ggml_tensor * yt = ggml_cont(gctx, ggml_permute(gctx, y1, 1, 0, 2, 3));
    ggml_tensor * y2 = ggml_mul_mat(gctx, t_pl, yt);
    ggml_tensor * y  = ggml_cont(gctx, ggml_permute(gctx, y2, 1, 0, 2, 3));
    y = ggml_reshape_2d(gctx, y, d_in, n_tok);
    ggml_tensor * y_out = ggml_mul(gctx, y, t_post);
    ggml_build_forward_expand(gf, y_out);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    CHECK(ggml_gallocr_alloc_graph(ga, gf), "[%s] flatquant_ost alloc_graph failed", bname);
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "[%s] flatquant_ost compute failed", bname);

    std::vector<float> got((size_t) n_tok * d_in);
    ggml_backend_tensor_get(y_out, got.data(), 0, got.size() * sizeof(float));
    char lbl[128];
    std::snprintf(lbl, sizeof(lbl), "[%s] flatquant_ost_kronecker", bname);
    // Allow 2e-3 for FP16 cooperative-matrix (KHR_coopmat) matmul paths on Vulkan/GPU.
    compare_vs_ref(lbl, got, ref, 2e-3, 2e-3);

    ggml_gallocr_free(ga);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("  [%s] 2. FlatQuant + OSTQuant Kronecker Activation Graph: ok\n", bname);
}

// ----------------------------------------------------------------------------
// 3. ScaleSearch NVFP4 C/C++ Codec (block-16 E2M1 + E4M3)
// ----------------------------------------------------------------------------
static void test_nvfp4_scalesearch_cpp() {
    const int64_t n = 4096;
    auto w = rand_f32((size_t) n, 3001u, 1.0f);
    auto x = rand_f32((size_t) n, 3002u, 0.5f);

    const size_t nb = llama_nvfp4_n_blocks((size_t) n);
    std::vector<llama_block_nvfp4> blk_naive(nb), blk_ss(nb);
    const float sg_naive = llama_nvfp4_quantize_naive(w.data(), blk_naive.data(), (size_t) n);
    const float sg_ss    = llama_nvfp4_quantize_scalesearch(w.data(), blk_ss.data(), (size_t) n, 0.0f, 0.0f, 0);
    CHECK(sg_naive > 0.0f && std::isfinite(sg_naive), "invalid naive scale");
    CHECK(sg_ss > 0.0f && std::isfinite(sg_ss), "invalid scalesearch scale");

    std::vector<float> dq_naive((size_t) n), dq_ss((size_t) n);
    llama_nvfp4_dequantize(blk_naive.data(), sg_naive, dq_naive.data(), (size_t) n);
    llama_nvfp4_dequantize(blk_ss.data(),    sg_ss,    dq_ss.data(),    (size_t) n);

    double mse_naive = 0.0, mse_ss = 0.0;
    double dot_ref = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double dn = (double) w[i] - (double) dq_naive[i];
        const double ds = (double) w[i] - (double) dq_ss[i];
        mse_naive += dn * dn;
        mse_ss    += ds * ds;
        dot_ref   += (double) dq_ss[i] * (double) x[i];
    }
    mse_naive /= (double) n;
    mse_ss    /= (double) n;
    const double reduction = 1.0 - (mse_ss / mse_naive);
    CHECK(reduction > 0.10, "ScaleSearch MSE reduction %.2f%% <= 10%% (naive=%.6f ss=%.6f)",
          reduction * 100.0, mse_naive, mse_ss);

    const float dot_fast = llama_nvfp4_dot_f32(blk_ss.data(), sg_ss, x.data(), (size_t) n);
    CHECK(std::fabs((double) dot_fast - dot_ref) < 1e-3,
          "nvfp4_dot_f32 mismatch: got=%.6f ref=%.6f", dot_fast, dot_ref);

    std::printf("  [CPU] 3. ScaleSearch NVFP4 C++ Codec (MSE -%.1f%% vs naive absmax): ok\n", reduction * 100.0);
}

int main() {
    ggml_backend_load_all();
    test_nvfp4_scalesearch_cpp();

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);
    test_tdmoe_graph(cpu, "CPU");
    test_flatquant_ost_graph(cpu, "CPU");
    ggml_backend_free(cpu);

    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_name("CUDA0");
    if (!gpu_dev) gpu_dev = ggml_backend_dev_by_name("ROCm0");
    if (!gpu_dev) gpu_dev = ggml_backend_dev_by_name("Metal");
    if (!gpu_dev) gpu_dev = ggml_backend_dev_by_name("MTL0");
    if (!gpu_dev) gpu_dev = ggml_backend_dev_by_name("Vulkan0");
    if (gpu_dev) {
        const char * gname = ggml_backend_dev_name(gpu_dev);
        ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
        CHECK(gpu != nullptr, "failed to init %s", gname);
        if (gpu) {
            test_tdmoe_graph(gpu, gname);
            test_flatquant_ost_graph(gpu, gname);
            ggml_backend_free(gpu);
        }
    }

    if (g_fail > 0) {
        std::fprintf(stderr, "test-tdmoe-flatquant-nvfp4: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("test-tdmoe-flatquant-nvfp4: ALL OK\n");
    return 0;
}
