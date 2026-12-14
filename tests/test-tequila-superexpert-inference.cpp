// Tier 2 C++ & CUDA Inference Engine Extensions verification suite:
//   1. GGML_OP_TEQUILA_MUL_MAT (2D TQ1_58: odd d_in=73 and d_in=512, with & without folded bias,
//      F16 & F32 scales, per-row & per-tensor scale, batch n=1 & n=32)
//   2. GGML_OP_TEQUILA_MUL_MAT_ID (3D MoE TQ1_58: n_exp=16, n_used=4, n_tok=1 & 16,
//      both bcast_x=1 and bcast_x=0, odd d_in=73 & 256, with & without folded bias, strided ids)
//   3. GGML_OP_SPARSE_CSR_MUL_MAT & GGML_OP_SPARSE_CSR_MUL_MAT_ID (SpQR / Apple Super-Weights:
//      F16 & F32 val, empty rows, variable nnz per expert including 0-nnz experts, bcast_x=1 & 0)
//   4. GGML_OP_SUPER_EXPERT_ROUTE + mixed-precision Super-Expert bypass (verifies routed super-experts
//      match exact dense high-precision MUL_MAT_ID output while non-SE experts match LittleBit output)
//   5. Channel-wise affine bias correction + sparse CSR residual parity on 2D and 3D LittleBit graphs
//   6. BITCOS zero-density ternary packing (~1.48 bpw) + direct matvec parity vs TQ1_58
//   7. GGML_OP_BITCOS_MUL_MAT (2D) & GGML_OP_BITCOS_MUL_MAT_ID (3D MoE, -1 skip slots, folded bias,
//      SpQR CSR overlay, and Super-Expert bypass) graph-level parity vs TEQUILA_MUL_MAT[_ID] & F32/F64 ref
//
// Runs on CPU always, and automatically tests CUDA0/ROCm0 when available. All outputs are checked against
// independent exact FP64 references (and BITCOS vs TQ1_58 parity).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama-tequila.h"

#ifdef GGML_USE_CUDA
extern "C" int ggml_cuda_bitcos_matvec_f32(
        const uint8_t  * bitmap,
        const uint8_t  * signs,
        const uint32_t * row_nz_off,
        const float    * scales,
        const float    * bias,
        const float    * x,
        float          * y,
        int64_t          d_in,
        int64_t          d_out,
        int64_t          n_tok,
        bool             per_row_scale,
        void           * stream);
#endif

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

static void compare_f32_vs_f64(
        const char * label,
        const std::vector<float> & got,
        const std::vector<double> & ref,
        double rel_tol = 1e-4,
        double abs_floor = 1e-5) {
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
        const double mag = std::fabs(ref[i]);
        if (mag > ref_max) {
            ref_max = mag;
        }
    }
    const double lim = std::max(abs_floor, rel_tol * ref_max);
    CHECK(max_abs <= lim,
          "%s: max_abs=%.6e > lim=%.6e (ref_max=%.6e) at [%zu]: got=%.6f ref=%.6f",
          label, max_abs, lim, ref_max, worst_i, (double) got[worst_i], ref[worst_i]);
}

// Pack one row of `d_in` trits in {-1, 0, +1} into `(d_in + 4) / 5` bytes (TQ1_58 base-3 encoding).
static void pack_trits_row(const int8_t * trits, int64_t d_in, uint8_t * out_packed) {
    static constexpr uint32_t kPow3[5] = { 1u, 3u, 9u, 27u, 81u };
    const int64_t pcols = (d_in + 4) / 5;
    for (int64_t b = 0; b < pcols; ++b) {
        uint32_t acc = 0u;
        for (int64_t m = 0; m < 5; ++m) {
            const int64_t col = b * 5 + m;
            // Deliberately store non-zero padding trits past d_in to verify kernels mask the tail!
            const int t = (col < d_in) ? (int) trits[col] : ((int) ((b + m) % 3) - 1);
            acc += (uint32_t) (t + 1) * kPow3[m];
        }
        out_packed[b] = (uint8_t) acc;
    }
}

static std::vector<float> run_graph_f32(
        ggml_backend_t backend,
        ggml_cgraph * gf,
        ggml_tensor * out) {
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    CHECK(ggml_gallocr_alloc_graph(allocr, gf), "gallocr_alloc_graph failed");
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph_compute failed");
    std::vector<float> res((size_t) ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
    ggml_gallocr_free(allocr);
    return res;
}

static std::vector<int32_t> run_graph_i32(
        ggml_backend_t backend,
        ggml_cgraph * gf,
        ggml_tensor * out) {
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    CHECK(ggml_gallocr_alloc_graph(allocr, gf), "gallocr_alloc_graph failed");
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph_compute failed");
    std::vector<int32_t> res((size_t) ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(int32_t));
    ggml_gallocr_free(allocr);
    return res;
}

// Helper: LittleBit F64 reference for one expert (or 2D linear with e=0).
static void littlebit_ref_row(
        int64_t d_out, int64_t d_in, int64_t r,
        const uint8_t * u_e, const uint8_t * v_e,
        const float * h_e, const float * g_e, const float * l_e,
        const float * x, double * y) {
    const int64_t rb = (r + 7) / 8;
    std::vector<double> a((size_t) r, 0.0);
    for (int64_t j = 0; j < r; ++j) {
        double sum = 0.0;
        for (int64_t i = 0; i < d_in; ++i) {
            const double vs = ((v_e[i * rb + (j >> 3)] >> (j & 7)) & 1u) ? 1.0 : -1.0;
            sum += vs * (double) g_e[i] * (double) x[i];
        }
        a[(size_t) j] = (double) l_e[j] * sum;
    }
    for (int64_t k = 0; k < d_out; ++k) {
        double sum = 0.0;
        for (int64_t j = 0; j < r; ++j) {
            const double us = ((u_e[k * rb + (j >> 3)] >> (j & 7)) & 1u) ? 1.0 : -1.0;
            sum += us * a[(size_t) j];
        }
        y[k] = (double) h_e[k] * sum;
    }
}

// ================================================================================================
// 1. GGML_OP_TEQUILA_MUL_MAT (2D)
// ================================================================================================

static void test_tequila_2d(ggml_backend_t backend, const char * bname) {
    std::mt19937 rng(1001);
    std::uniform_int_distribution<int> trit_dist(-1, 1);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sdist(0.05f, 1.5f);

    struct cfg_t {
        int64_t d_in, d_out, n_tok;
        bool scales_f16;
        bool per_row_scale;
        bool has_bias;
        bool bias_f16;
    };

    const cfg_t cfgs[] = {
        {  73,  41,  1, true,  true,  false, false },
        {  73,  41, 32, true,  true,  true,  false },
        {  73,  41, 32, false, true,  true,  true  },
        {  73,  41,  7, true,  false, true,  false }, // per-tensor scale
        { 512, 128,  1, true,  true,  true,  false },
        { 512, 128, 32, false, true,  false, false },
        { 512, 128, 32, true,  true,  true,  true  },
    };

    for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
        const auto & c = cfgs[ci];
        const int64_t pcols = (c.d_in + 4) / 5;

        std::vector<int8_t>  trits((size_t) (c.d_out * c.d_in));
        std::vector<uint8_t> packed((size_t) (c.d_out * pcols));
        for (int64_t r = 0; r < c.d_out; ++r) {
            for (int64_t j = 0; j < c.d_in; ++j) {
                trits[(size_t) (r * c.d_in + j)] = (int8_t) trit_dist(rng);
            }
            pack_trits_row(&trits[(size_t) (r * c.d_in)], c.d_in, &packed[(size_t) (r * pcols)]);
        }

        const int64_t n_sc = c.per_row_scale ? c.d_out : 1;
        std::vector<float> scales_f32((size_t) n_sc);
        std::vector<ggml_fp16_t> scales_f16((size_t) n_sc);
        for (int64_t i = 0; i < n_sc; ++i) {
            float v = sdist(rng);
            scales_f16[(size_t) i] = ggml_fp32_to_fp16(v);
            scales_f32[(size_t) i] = c.scales_f16 ? ggml_fp16_to_fp32(scales_f16[(size_t) i]) : v;
        }

        std::vector<float> bias_f32((size_t) c.d_out, 0.0f);
        std::vector<ggml_fp16_t> bias_f16((size_t) c.d_out);
        for (int64_t r = 0; r < c.d_out; ++r) {
            float v = fdist(rng);
            bias_f16[(size_t) r] = ggml_fp32_to_fp16(v);
            bias_f32[(size_t) r] = c.has_bias ? (c.bias_f16 ? ggml_fp16_to_fp32(bias_f16[(size_t) r]) : v) : 0.0f;
        }

        std::vector<float> x((size_t) (c.d_in * c.n_tok));
        for (auto & v : x) v = fdist(rng);

        // Exact FP64 reference
        std::vector<double> ref((size_t) (c.d_out * c.n_tok), 0.0);
        for (int64_t t = 0; t < c.n_tok; ++t) {
            for (int64_t r = 0; r < c.d_out; ++r) {
                double dot = 0.0;
                for (int64_t j = 0; j < c.d_in; ++j) {
                    dot += (double) trits[(size_t) (r * c.d_in + j)] * (double) x[(size_t) (t * c.d_in + j)];
                }
                const double sc = (double) scales_f32[(size_t) (c.per_row_scale ? r : 0)];
                ref[(size_t) (t * c.d_out + r)] = sc * dot + (double) bias_f32[(size_t) r];
            }
        }

        // Build and run ggml graph
        ggml_init_params ip = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * t_p = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, pcols, c.d_out);
        ggml_tensor * t_s = ggml_new_tensor_1d(ctx, c.scales_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, n_sc);
        ggml_tensor * t_b = c.has_bias ? ggml_new_tensor_1d(ctx, c.bias_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, c.d_out) : nullptr;
        ggml_tensor * t_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.d_in, c.n_tok);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(buf != nullptr, "[%s] alloc inputs failed", bname);
        ggml_backend_tensor_set(t_p, packed.data(), 0, packed.size());
        if (c.scales_f16) ggml_backend_tensor_set(t_s, scales_f16.data(), 0, scales_f16.size() * sizeof(ggml_fp16_t));
        else              ggml_backend_tensor_set(t_s, scales_f32.data(), 0, scales_f32.size() * sizeof(float));
        if (t_b) {
            if (c.bias_f16) ggml_backend_tensor_set(t_b, bias_f16.data(), 0, bias_f16.size() * sizeof(ggml_fp16_t));
            else            ggml_backend_tensor_set(t_b, bias_f32.data(), 0, bias_f32.size() * sizeof(float));
        }
        ggml_backend_tensor_set(t_x, x.data(), 0, x.size() * sizeof(float));

        ggml_init_params gp = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * y = ggml_tequila_mul_mat(gctx, t_p, t_s, t_b, t_x, c.d_in);
        CHECK(ggml_backend_supports_op(backend, y), "[%s] backend must support TEQUILA_MUL_MAT", bname);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y);

        std::vector<float> got = run_graph_f32(backend, gf, y);
        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "[%s] tequila_2d[%zu] d_in=%lld d_out=%lld n=%lld sf16=%d b=%d bf16=%d",
                      bname, ci, (long long) c.d_in, (long long) c.d_out, (long long) c.n_tok,
                      (int) c.scales_f16, (int) c.has_bias, (int) c.bias_f16);
        compare_f32_vs_f64(lbl, got, ref, 1e-4);

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("  [%s] 1. GGML_OP_TEQUILA_MUL_MAT (2D): ok\n", bname);
}

// ================================================================================================
// 2. GGML_OP_TEQUILA_MUL_MAT_ID (3D MoE)
// ================================================================================================

static void test_tequila_id(ggml_backend_t backend, const char * bname) {
    std::mt19937 rng(2002);
    std::uniform_int_distribution<int> trit_dist(-1, 1);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sdist(0.05f, 1.5f);

    struct cfg_t {
        int64_t d_in, d_out, n_exp, n_used, n_x, n_tok;
        bool scales_f16;
        bool has_bias;
        bool bias_f16;
        bool strided_ids;
    };

    const cfg_t cfgs[] = {
        {  73, 47, 16, 4, 1,  1, true,  false, false, false }, // bcast_x=1, decode
        {  73, 47, 16, 4, 4,  1, true,  true,  false, false }, // bcast_x=0, decode
        {  73, 47, 16, 4, 1, 16, false, true,  true,  true  }, // strided ids, prefill
        { 256, 64, 16, 4, 1, 16, true,  true,  false, false },
        { 256, 64, 16, 4, 4, 16, true,  false, false, true  },
    };

    for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
        const auto & c = cfgs[ci];
        const int64_t pcols = (c.d_in + 4) / 5;

        std::vector<int8_t>  trits((size_t) (c.n_exp * c.d_out * c.d_in));
        std::vector<uint8_t> packed((size_t) (c.n_exp * c.d_out * pcols));
        for (int64_t e = 0; e < c.n_exp; ++e) {
            for (int64_t r = 0; r < c.d_out; ++r) {
                const int64_t row_idx = e * c.d_out + r;
                for (int64_t j = 0; j < c.d_in; ++j) {
                    trits[(size_t) (row_idx * c.d_in + j)] = (int8_t) trit_dist(rng);
                }
                pack_trits_row(&trits[(size_t) (row_idx * c.d_in)], c.d_in, &packed[(size_t) (row_idx * pcols)]);
            }
        }

        std::vector<float> scales_f32((size_t) (c.n_exp * c.d_out));
        std::vector<ggml_fp16_t> scales_f16((size_t) (c.n_exp * c.d_out));
        for (size_t i = 0; i < scales_f32.size(); ++i) {
            float v = sdist(rng);
            scales_f16[i] = ggml_fp32_to_fp16(v);
            scales_f32[i] = c.scales_f16 ? ggml_fp16_to_fp32(scales_f16[i]) : v;
        }

        std::vector<float> bias_f32((size_t) (c.n_exp * c.d_out), 0.0f);
        std::vector<ggml_fp16_t> bias_f16((size_t) (c.n_exp * c.d_out));
        for (size_t i = 0; i < bias_f32.size(); ++i) {
            float v = fdist(rng);
            bias_f16[i] = ggml_fp32_to_fp16(v);
            bias_f32[i] = c.has_bias ? (c.bias_f16 ? ggml_fp16_to_fp32(bias_f16[i]) : v) : 0.0f;
        }

        std::vector<float> x((size_t) (c.d_in * c.n_x * c.n_tok));
        for (auto & v : x) v = fdist(rng);

        const int64_t ids_cols = c.strided_ids ? (c.n_used + 3) : c.n_used;
        std::vector<int32_t> ids_raw((size_t) (ids_cols * c.n_tok), 0);
        std::uniform_int_distribution<int32_t> edist(0, (int32_t) c.n_exp - 1);
        for (int64_t t = 0; t < c.n_tok; ++t) {
            for (int64_t s = 0; s < ids_cols; ++s) {
                ids_raw[(size_t) (t * ids_cols + s)] = edist(rng);
            }
        }

        // Exact FP64 reference
        std::vector<double> ref((size_t) (c.d_out * c.n_used * c.n_tok), 0.0);
        for (int64_t t = 0; t < c.n_tok; ++t) {
            for (int64_t s = 0; s < c.n_used; ++s) {
                const int32_t e = ids_raw[(size_t) (t * ids_cols + s)];
                const int64_t ix1 = s % c.n_x;
                const float * x_col = &x[(size_t) ((t * c.n_x + ix1) * c.d_in)];
                for (int64_t r = 0; r < c.d_out; ++r) {
                    const int64_t row_idx = (int64_t) e * c.d_out + r;
                    double dot = 0.0;
                    for (int64_t j = 0; j < c.d_in; ++j) {
                        dot += (double) trits[(size_t) (row_idx * c.d_in + j)] * (double) x_col[j];
                    }
                    ref[(size_t) ((t * c.n_used + s) * c.d_out + r)] =
                        (double) scales_f32[(size_t) row_idx] * dot + (double) bias_f32[(size_t) row_idx];
                }
            }
        }

        ggml_init_params ip = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * t_p   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, pcols, c.d_out, c.n_exp);
        ggml_tensor * t_s   = ggml_new_tensor_2d(ctx, c.scales_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, c.d_out, c.n_exp);
        ggml_tensor * t_b   = c.has_bias ? ggml_new_tensor_2d(ctx, c.bias_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, c.d_out, c.n_exp) : nullptr;
        ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.d_in, c.n_x, c.n_tok);
        ggml_tensor * t_ids_full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ids_cols, c.n_tok);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(buf != nullptr, "[%s] alloc inputs failed", bname);
        ggml_backend_tensor_set(t_p, packed.data(), 0, packed.size());
        if (c.scales_f16) ggml_backend_tensor_set(t_s, scales_f16.data(), 0, scales_f16.size() * sizeof(ggml_fp16_t));
        else              ggml_backend_tensor_set(t_s, scales_f32.data(), 0, scales_f32.size() * sizeof(float));
        if (t_b) {
            if (c.bias_f16) ggml_backend_tensor_set(t_b, bias_f16.data(), 0, bias_f16.size() * sizeof(ggml_fp16_t));
            else            ggml_backend_tensor_set(t_b, bias_f32.data(), 0, bias_f32.size() * sizeof(float));
        }
        ggml_backend_tensor_set(t_x, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(t_ids_full, ids_raw.data(), 0, ids_raw.size() * sizeof(int32_t));

        ggml_init_params gp = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * t_ids = c.strided_ids
            ? ggml_view_2d(gctx, t_ids_full, c.n_used, c.n_tok, t_ids_full->nb[1], 0)
            : t_ids_full;
        ggml_tensor * y = ggml_tequila_mul_mat_id(gctx, t_p, t_s, t_b, t_x, t_ids, c.d_in);
        CHECK(ggml_backend_supports_op(backend, y), "[%s] backend must support TEQUILA_MUL_MAT_ID", bname);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y);

        std::vector<float> got = run_graph_f32(backend, gf, y);
        char lbl[180];
        std::snprintf(lbl, sizeof(lbl), "[%s] tequila_id[%zu] d_in=%lld d_out=%lld n_x=%lld tok=%lld strided=%d",
                      bname, ci, (long long) c.d_in, (long long) c.d_out, (long long) c.n_x,
                      (long long) c.n_tok, (int) c.strided_ids);
        compare_f32_vs_f64(lbl, got, ref, 1e-4);

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("  [%s] 2. GGML_OP_TEQUILA_MUL_MAT_ID (3D MoE): ok\n", bname);
}

// ================================================================================================
// 3. GGML_OP_SPARSE_CSR_MUL_MAT & GGML_OP_SPARSE_CSR_MUL_MAT_ID
// ================================================================================================

static void test_sparse_csr(ggml_backend_t backend, const char * bname) {
    std::mt19937 rng(3003);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);

    // 3a. 2D Sparse CSR (with empty rows, F16 and F32 vals)
    for (int f16_mode = 0; f16_mode < 2; ++f16_mode) {
        const bool val_f16 = (f16_mode == 1);
        const int64_t d_in = 97, d_out = 64, n_tok = 11;
        std::vector<int32_t> row_ptr((size_t) (d_out + 1), 0);
        std::vector<int32_t> col_idx;
        std::vector<float>   val_f32;
        std::vector<ggml_fp16_t> val_h;
        std::uniform_int_distribution<int> cdist(0, (int) d_in - 1);
        std::uniform_int_distribution<int> kdist(0, 8);

        for (int64_t r = 0; r < d_out; ++r) {
            row_ptr[(size_t) r] = (int32_t) col_idx.size();
            // Force several completely empty rows (r % 5 == 0)
            const int nnz_r = (r % 5 == 0) ? 0 : kdist(rng);
            for (int k = 0; k < nnz_r; ++k) {
                col_idx.push_back(cdist(rng));
                float v = fdist(rng);
                ggml_fp16_t vh = ggml_fp32_to_fp16(v);
                val_h.push_back(vh);
                val_f32.push_back(val_f16 ? ggml_fp16_to_fp32(vh) : v);
            }
        }
        row_ptr[(size_t) d_out] = (int32_t) col_idx.size();

        std::vector<float> x((size_t) (d_in * n_tok));
        for (auto & v : x) v = fdist(rng);

        std::vector<double> ref((size_t) (d_out * n_tok), 0.0);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t r = 0; r < d_out; ++r) {
                double acc = 0.0;
                for (int32_t p = row_ptr[(size_t) r]; p < row_ptr[(size_t) (r + 1)]; ++p) {
                    acc += (double) val_f32[(size_t) p] * (double) x[(size_t) (t * d_in + col_idx[(size_t) p])];
                }
                ref[(size_t) (t * d_out + r)] = acc;
            }
        }

        ggml_init_params ip = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_rp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) row_ptr.size());
        ggml_tensor * t_ci = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) col_idx.size());
        ggml_tensor * t_vl = ggml_new_tensor_1d(ctx, val_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, (int64_t) col_idx.size());
        ggml_tensor * t_x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_rp, row_ptr.data(), 0, row_ptr.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_ci, col_idx.data(), 0, col_idx.size() * sizeof(int32_t));
        if (val_f16) ggml_backend_tensor_set(t_vl, val_h.data(),   0, val_h.size()   * sizeof(ggml_fp16_t));
        else         ggml_backend_tensor_set(t_vl, val_f32.data(), 0, val_f32.size() * sizeof(float));
        ggml_backend_tensor_set(t_x, x.data(), 0, x.size() * sizeof(float));

        ggml_init_params gp = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * y = ggml_sparse_csr_mul_mat(gctx, t_rp, t_ci, t_vl, t_x, d_out);
        CHECK(ggml_backend_supports_op(backend, y), "[%s] backend must support SPARSE_CSR_MUL_MAT", bname);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y);

        std::vector<float> got = run_graph_f32(backend, gf, y);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "[%s] sparse_csr_2d val_f16=%d", bname, (int) val_f16);
        compare_f32_vs_f64(lbl, got, ref, 1e-4);

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 3b. 3D MoE Sparse CSR (variable nnz per expert, empty experts, bcast_x=1 & bcast_x=0)
    for (int mode = 0; mode < 2; ++mode) {
        const bool val_f16 = (mode == 1);
        const int64_t d_in = 80, d_out = 48, n_exp = 12, n_used = 4, n_tok = 9;
        const int64_t n_x = (mode == 0) ? 1 : n_used;

        std::vector<int32_t> row_ptr((size_t) (d_out * n_exp + 1), 0);
        std::vector<int32_t> col_idx;
        std::vector<float>   val_f32;
        std::vector<ggml_fp16_t> val_h;
        std::uniform_int_distribution<int> cdist(0, (int) d_in - 1);

        for (int64_t e = 0; e < n_exp; ++e) {
            for (int64_t r = 0; r < d_out; ++r) {
                const int64_t gr = e * d_out + r;
                row_ptr[(size_t) gr] = (int32_t) col_idx.size();
                // Expert 3 and 7 have ZERO nonzeros; other experts have varying density
                int nnz_r = 0;
                if (e != 3 && e != 7 && (r % 3 != 0)) {
                    nnz_r = (int) ((e + r) % 7);
                }
                for (int k = 0; k < nnz_r; ++k) {
                    col_idx.push_back(cdist(rng));
                    float v = fdist(rng);
                    ggml_fp16_t vh = ggml_fp32_to_fp16(v);
                    val_h.push_back(vh);
                    val_f32.push_back(val_f16 ? ggml_fp16_to_fp32(vh) : v);
                }
            }
        }
        row_ptr[(size_t) (d_out * n_exp)] = (int32_t) col_idx.size();

        std::vector<float> x((size_t) (d_in * n_x * n_tok));
        for (auto & v : x) v = fdist(rng);

        std::vector<int32_t> ids((size_t) (n_used * n_tok));
        std::uniform_int_distribution<int32_t> edist(0, (int32_t) n_exp - 1);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = edist(rng);
        // Ensure empty expert 3 is explicitly routed!
        ids[0] = 3;
        ids[1] = 7;

        std::vector<double> ref((size_t) (d_out * n_used * n_tok), 0.0);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_used; ++s) {
                const int32_t e = ids[(size_t) (t * n_used + s)];
                const int64_t ix1 = s % n_x;
                const float * x_col = &x[(size_t) ((t * n_x + ix1) * d_in)];
                for (int64_t r = 0; r < d_out; ++r) {
                    const int64_t gr = (int64_t) e * d_out + r;
                    double acc = 0.0;
                    for (int32_t p = row_ptr[(size_t) gr]; p < row_ptr[(size_t) (gr + 1)]; ++p) {
                        acc += (double) val_f32[(size_t) p] * (double) x_col[col_idx[(size_t) p]];
                    }
                    ref[(size_t) ((t * n_used + s) * d_out + r)] = acc;
                }
            }
        }

        ggml_init_params ip = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_rp  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) row_ptr.size());
        ggml_tensor * t_ci  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) col_idx.size());
        ggml_tensor * t_vl  = ggml_new_tensor_1d(ctx, val_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, (int64_t) col_idx.size());
        ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, n_x, n_tok);
        ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_rp, row_ptr.data(), 0, row_ptr.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_ci, col_idx.data(), 0, col_idx.size() * sizeof(int32_t));
        if (val_f16) ggml_backend_tensor_set(t_vl, val_h.data(),   0, val_h.size()   * sizeof(ggml_fp16_t));
        else         ggml_backend_tensor_set(t_vl, val_f32.data(), 0, val_f32.size() * sizeof(float));
        ggml_backend_tensor_set(t_x,   x.data(),   0, x.size()   * sizeof(float));
        ggml_backend_tensor_set(t_ids, ids.data(), 0, ids.size() * sizeof(int32_t));

        ggml_init_params gp = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * y = ggml_sparse_csr_mul_mat_id(gctx, t_rp, t_ci, t_vl, t_x, t_ids, d_out);
        CHECK(ggml_backend_supports_op(backend, y), "[%s] backend must support SPARSE_CSR_MUL_MAT_ID", bname);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y);

        std::vector<float> got = run_graph_f32(backend, gf, y);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "[%s] sparse_csr_id val_f16=%d n_x=%lld", bname, (int) val_f16, (long long) n_x);
        compare_f32_vs_f64(lbl, got, ref, 1e-4);

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("  [%s] 3. GGML_OP_SPARSE_CSR_MUL_MAT[_ID]: ok\n", bname);
}

// ================================================================================================
// 4. GGML_OP_SUPER_EXPERT_ROUTE + Mixed-Precision Super-Expert Bypass
// ================================================================================================

static void test_super_expert_bypass(ggml_backend_t backend, const char * bname) {
    std::mt19937 rng(4004);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    const int64_t d_in = 64, d_out = 48, r = 16, rb = (r + 7) / 8;
    const int64_t n_exp = 16, n_used = 4, n_tok = 8;
    const std::vector<int32_t> se_ids = { 2, 7, 13 };
    const int64_t n_se = (int64_t) se_ids.size();

    // LittleBit factors for all 16 experts
    std::vector<uint8_t> u((size_t) (n_exp * d_out * rb));
    std::vector<uint8_t> v((size_t) (n_exp * d_in  * rb));
    for (auto & b : u) b = (uint8_t) bdist(rng);
    for (auto & b : v) b = (uint8_t) bdist(rng);
    std::vector<float> h_f((size_t) (n_exp * d_out)), g_f((size_t) (n_exp * d_in)), l_f((size_t) (n_exp * r));
    std::vector<ggml_fp16_t> h_h(h_f.size()), g_h(g_f.size()), l_h(l_f.size());
    for (size_t i = 0; i < h_f.size(); ++i) { h_h[i] = ggml_fp32_to_fp16(fdist(rng)); h_f[i] = ggml_fp16_to_fp32(h_h[i]); }
    for (size_t i = 0; i < g_f.size(); ++i) { g_h[i] = ggml_fp32_to_fp16(fdist(rng)); g_f[i] = ggml_fp16_to_fp32(g_h[i]); }
    for (size_t i = 0; i < l_f.size(); ++i) { l_h[i] = ggml_fp32_to_fp16(fdist(rng)); l_f[i] = ggml_fp16_to_fp32(l_h[i]); }

    // High-precision dense se_weights [d_in, d_out, n_se] (F16) with very distinct scale so any bug is unmistakable
    std::vector<float> se_w_f((size_t) (n_se * d_out * d_in));
    std::vector<ggml_fp16_t> se_w_h(se_w_f.size());
    for (size_t i = 0; i < se_w_f.size(); ++i) {
        se_w_h[i] = ggml_fp32_to_fp16(3.0f * fdist(rng));
        se_w_f[i] = ggml_fp16_to_fp32(se_w_h[i]);
    }

    // Routed IDs: mix of super-experts {2, 7, 13} and normal experts
    std::vector<int32_t> ids((size_t) (n_used * n_tok));
    for (int64_t t = 0; t < n_tok; ++t) {
        // Place se_ids[0] (expert 2) in slot 0 on even tokens and in slot 2 on t=1,3 after non-SE slots
        // (leaving t=5,7 with all slots skipped as -1) to cover both slot>=1 SE hits and all-skipped tokens.
        ids[(size_t) (t * n_used + 0)] = (t % 2 == 0) ? 2 : 0;
        ids[(size_t) (t * n_used + 1)] = (t % 3 == 0) ? 7 : 5;
        ids[(size_t) (t * n_used + 2)] = (t == 1 || t == 3) ? 2 : ((t == 4) ? 13 : 9);
        ids[(size_t) (t * n_used + 3)] = (int32_t) ((t * 3 + 1) % n_exp);
    }

    // 4a. Direct check of ggml_super_expert_route_ids & ggml_super_expert_route_mask
    {
        ggml_init_params ip = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * t_se_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_se);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_ids,    ids.data(),    0, ids.size()    * sizeof(int32_t));
        ggml_backend_tensor_set(t_se_ids, se_ids.data(), 0, se_ids.size() * sizeof(int32_t));

        ggml_init_params gp = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * r_ids  = ggml_super_expert_route_ids (gctx, t_ids, t_se_ids);
        ggml_tensor * r_mask = ggml_super_expert_route_mask(gctx, t_ids, t_se_ids);
        CHECK(ggml_backend_supports_op(backend, r_ids),  "[%s] must support SUPER_EXPERT_ROUTE ids",  bname);
        CHECK(ggml_backend_supports_op(backend, r_mask), "[%s] must support SUPER_EXPERT_ROUTE mask", bname);

        ggml_cgraph * gf1 = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf1, r_ids);
        std::vector<int32_t> got_ids = run_graph_i32(backend, gf1, r_ids);

        ggml_cgraph * gf2 = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf2, r_mask);
        std::vector<float> got_mask = run_graph_f32(backend, gf2, r_mask);

        for (size_t i = 0; i < ids.size(); ++i) {
            int32_t exp_slot = -1;
            float   exp_mask = 0.0f;
            for (int64_t k = 0; k < n_se; ++k) {
                if (se_ids[(size_t) k] == ids[i]) {
                    exp_slot = (int32_t) k;
                    exp_mask = 1.0f;
                    break;
                }
            }
            CHECK(got_ids[i] == exp_slot, "[%s] route_ids[%zu] got=%d exp=%d", bname, i, got_ids[i], exp_slot);
            CHECK(got_mask[i] == exp_mask, "[%s] route_mask[%zu] got=%.1f exp=%.1f", bname, i, (double) got_mask[i], (double) exp_mask);
        }

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 4b. Full mixed-precision bypass graph (for both n_x=1 and n_x=n_used)
    for (int bcast_x = 0; bcast_x <= 1; ++bcast_x) {
        const int64_t n_x = bcast_x ? 1 : n_used;
        std::vector<float> x((size_t) (d_in * n_x * n_tok));
        for (auto & val : x) val = fdist(rng);

        // Exact FP64 reference: dense W_se[k] @ x for SE experts, LittleBit_e @ x for others
        std::vector<double> ref((size_t) (d_out * n_used * n_tok), 0.0);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_used; ++s) {
                const int32_t e = ids[(size_t) (t * n_used + s)];
                const int64_t ix1 = s % n_x;
                const float * x_col = &x[(size_t) ((t * n_x + ix1) * d_in)];
                double * out_col = &ref[(size_t) ((t * n_used + s) * d_out)];
                int64_t se_k = -1;
                for (int64_t k = 0; k < n_se; ++k) {
                    if (se_ids[(size_t) k] == e) { se_k = k; break; }
                }
                if (se_k >= 0) {
                    const float * wk = &se_w_f[(size_t) (se_k * d_out * d_in)];
                    for (int64_t row = 0; row < d_out; ++row) {
                        double acc = 0.0;
                        for (int64_t j = 0; j < d_in; ++j) {
                            acc += (double) wk[(size_t) (row * d_in + j)] * (double) x_col[j];
                        }
                        out_col[row] = acc;
                    }
                } else {
                    littlebit_ref_row(
                        d_out, d_in, r,
                        &u[(size_t) (e * d_out * rb)], &v[(size_t) (e * d_in * rb)],
                        &h_f[(size_t) (e * d_out)], &g_f[(size_t) (e * d_in)], &l_f[(size_t) (e * r)],
                        x_col, out_col);
                }
            }
        }

        ggml_init_params ip = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_u      = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  rb, d_out, n_exp);
        ggml_tensor * t_v      = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  rb, d_in,  n_exp);
        ggml_tensor * t_h      = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_out, n_exp);
        ggml_tensor * t_g      = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_in,  n_exp);
        ggml_tensor * t_l      = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, r,     n_exp);
        ggml_tensor * t_x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, n_x, n_tok);
        ggml_tensor * t_ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * t_se_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_se);
        ggml_tensor * t_se_w   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_in, d_out, n_se);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_u,      u.data(),      0, u.size());
        ggml_backend_tensor_set(t_v,      v.data(),      0, v.size());
        ggml_backend_tensor_set(t_h,      h_h.data(),    0, h_h.size()    * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_g,      g_h.data(),    0, g_h.size()    * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_l,      l_h.data(),    0, l_h.size()    * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_x,      x.data(),      0, x.size()      * sizeof(float));
        ggml_backend_tensor_set(t_ids,    ids.data(),    0, ids.size()    * sizeof(int32_t));
        ggml_backend_tensor_set(t_se_ids, se_ids.data(), 0, se_ids.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_se_w,   se_w_h.data(), 0, se_w_h.size() * sizeof(ggml_fp16_t));

        ggml_init_params gp = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * y_lb        = ggml_littlebit_mul_mat_id(gctx, t_u, t_x, t_v, t_h, t_g, t_l, t_ids);
        ggml_tensor * se_slot_ids = ggml_super_expert_route_ids (gctx, t_ids, t_se_ids);
        ggml_tensor * se_mask     = ggml_super_expert_route_mask(gctx, t_ids, t_se_ids);
        ggml_tensor * y_se        = ggml_mul_mat_id(gctx, t_se_w, t_x, se_slot_ids);
        ggml_tensor * inv_mask    = ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f);
        ggml_tensor * y_out       = ggml_add(gctx, ggml_mul(gctx, y_lb, inv_mask), ggml_mul(gctx, y_se, se_mask));

        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y_out);

        std::vector<float> got = run_graph_f32(backend, gf, y_out);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "[%s] super_expert_bypass bcast_x=%d", bname, bcast_x);
        compare_f32_vs_f64(lbl, got, ref, 1e-3);

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("  [%s] 4. GGML_OP_SUPER_EXPERT_ROUTE + Super-Expert bypass: ok\n", bname);
}

// ================================================================================================
// 5. Channel-Wise Affine Bias Correction + Sparse CSR Residual on 2D and 3D LittleBit Outputs
// ================================================================================================

static void test_affine_bias_and_sparse_littlebit(ggml_backend_t backend, const char * bname) {
    std::mt19937 rng(5005);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    // 5a. 2D LittleBit + Sparse CSR + Channel-Wise Bias (F16 and F32 bias)
    for (int bias_f16 = 0; bias_f16 <= 1; ++bias_f16) {
        const int64_t d_in = 64, d_out = 40, r = 16, rb = (r + 7) / 8, n_tok = 6;
        std::vector<uint8_t> u((size_t) (d_out * rb)), v((size_t) (d_in * rb));
        for (auto & b : u) b = (uint8_t) bdist(rng);
        for (auto & b : v) b = (uint8_t) bdist(rng);
        std::vector<float> h_f((size_t) d_out), g_f((size_t) d_in), l_f((size_t) r), bias_f((size_t) d_out);
        std::vector<ggml_fp16_t> h_h((size_t) d_out), g_h((size_t) d_in), l_h((size_t) r), bias_h((size_t) d_out);
        for (int64_t i = 0; i < d_out; ++i) {
            h_h[(size_t) i] = ggml_fp32_to_fp16(fdist(rng)); h_f[(size_t) i] = ggml_fp16_to_fp32(h_h[(size_t) i]);
            float bv = fdist(rng);
            bias_h[(size_t) i] = ggml_fp32_to_fp16(bv);
            bias_f[(size_t) i] = bias_f16 ? ggml_fp16_to_fp32(bias_h[(size_t) i]) : bv;
        }
        for (int64_t i = 0; i < d_in; ++i) { g_h[(size_t) i] = ggml_fp32_to_fp16(fdist(rng)); g_f[(size_t) i] = ggml_fp16_to_fp32(g_h[(size_t) i]); }
        for (int64_t i = 0; i < r;    ++i) { l_h[(size_t) i] = ggml_fp32_to_fp16(fdist(rng)); l_f[(size_t) i] = ggml_fp16_to_fp32(l_h[(size_t) i]); }

        // Sparse residual
        std::vector<int32_t> row_ptr((size_t) (d_out + 1), 0);
        std::vector<int32_t> col_idx;
        std::vector<float>   val_f;
        std::vector<ggml_fp16_t> val_h;
        for (int64_t row = 0; row < d_out; ++row) {
            row_ptr[(size_t) row] = (int32_t) col_idx.size();
            if (row % 2 == 0) {
                col_idx.push_back((int32_t) ((row * 7) % d_in));
                ggml_fp16_t vh = ggml_fp32_to_fp16(fdist(rng));
                val_h.push_back(vh);
                val_f.push_back(ggml_fp16_to_fp32(vh));
            }
        }
        row_ptr[(size_t) d_out] = (int32_t) col_idx.size();

        std::vector<float> x((size_t) (d_in * n_tok));
        for (auto & xv : x) xv = fdist(rng);

        std::vector<double> ref((size_t) (d_out * n_tok), 0.0);
        for (int64_t t = 0; t < n_tok; ++t) {
            double * out_col = &ref[(size_t) (t * d_out)];
            littlebit_ref_row(d_out, d_in, r, u.data(), v.data(), h_f.data(), g_f.data(), l_f.data(), &x[(size_t) (t * d_in)], out_col);
            for (int64_t row = 0; row < d_out; ++row) {
                for (int32_t p = row_ptr[(size_t) row]; p < row_ptr[(size_t) (row + 1)]; ++p) {
                    out_col[row] += (double) val_f[(size_t) p] * (double) x[(size_t) (t * d_in + col_idx[(size_t) p])];
                }
                out_col[row] += (double) bias_f[(size_t) row];
            }
        }

        ggml_init_params ip = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_u  = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  rb, d_out);
        ggml_tensor * t_v  = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  rb, d_in);
        ggml_tensor * t_h  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, d_out);
        ggml_tensor * t_g  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, d_in);
        ggml_tensor * t_l  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, r);
        ggml_tensor * t_rp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) row_ptr.size());
        ggml_tensor * t_ci = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) col_idx.size());
        ggml_tensor * t_vl = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, (int64_t) col_idx.size());
        ggml_tensor * t_b  = ggml_new_tensor_1d(ctx, bias_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, d_out);
        ggml_tensor * t_x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_u,  u.data(),       0, u.size());
        ggml_backend_tensor_set(t_v,  v.data(),       0, v.size());
        ggml_backend_tensor_set(t_h,  h_h.data(),     0, h_h.size()     * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_g,  g_h.data(),     0, g_h.size()     * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_l,  l_h.data(),     0, l_h.size()     * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_rp, row_ptr.data(), 0, row_ptr.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_ci, col_idx.data(), 0, col_idx.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_vl, val_h.data(),   0, val_h.size()   * sizeof(ggml_fp16_t));
        if (bias_f16) ggml_backend_tensor_set(t_b, bias_h.data(), 0, bias_h.size() * sizeof(ggml_fp16_t));
        else          ggml_backend_tensor_set(t_b, bias_f.data(), 0, bias_f.size() * sizeof(float));
        ggml_backend_tensor_set(t_x,  x.data(),       0, x.size()       * sizeof(float));

        ggml_init_params gp = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * y = ggml_littlebit_mul_mat(gctx, t_u, t_x, t_v, t_h, t_g, t_l);
        y = ggml_add(gctx, y, ggml_sparse_csr_mul_mat(gctx, t_rp, t_ci, t_vl, t_x, d_out));
        ggml_tensor * b32 = (t_b->type == GGML_TYPE_F32) ? t_b : ggml_cast(gctx, t_b, GGML_TYPE_F32);
        y = ggml_add(gctx, y, b32);

        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y);

        std::vector<float> got = run_graph_f32(backend, gf, y);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "[%s] littlebit_2d_sparse_bias bias_f16=%d", bname, bias_f16);
        compare_f32_vs_f64(lbl, got, ref, 1e-3);

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 5b. 3D MoE LittleBit + Sparse CSR + Per-Expert Channel-Wise Affine Bias (F16 and F32 bias)
    for (int bias_f16 = 0; bias_f16 <= 1; ++bias_f16) {
        const int64_t d_in = 64, d_out = 36, r = 16, rb = (r + 7) / 8;
        const int64_t n_exp = 8, n_used = 3, n_tok = 5;

        std::vector<uint8_t> u((size_t) (n_exp * d_out * rb)), v((size_t) (n_exp * d_in * rb));
        for (auto & b : u) b = (uint8_t) bdist(rng);
        for (auto & b : v) b = (uint8_t) bdist(rng);
        std::vector<float> h_f((size_t) (n_exp * d_out)), g_f((size_t) (n_exp * d_in)), l_f((size_t) (n_exp * r)), bias_f((size_t) (n_exp * d_out));
        std::vector<ggml_fp16_t> h_h(h_f.size()), g_h(g_f.size()), l_h(l_f.size()), bias_h(bias_f.size());
        for (size_t i = 0; i < h_f.size(); ++i) {
            h_h[i] = ggml_fp32_to_fp16(fdist(rng)); h_f[i] = ggml_fp16_to_fp32(h_h[i]);
            float bv = fdist(rng);
            bias_h[i] = ggml_fp32_to_fp16(bv);
            bias_f[i] = bias_f16 ? ggml_fp16_to_fp32(bias_h[i]) : bv;
        }
        for (size_t i = 0; i < g_f.size(); ++i) { g_h[i] = ggml_fp32_to_fp16(fdist(rng)); g_f[i] = ggml_fp16_to_fp32(g_h[i]); }
        for (size_t i = 0; i < l_f.size(); ++i) { l_h[i] = ggml_fp32_to_fp16(fdist(rng)); l_f[i] = ggml_fp16_to_fp32(l_h[i]); }

        std::vector<int32_t> row_ptr((size_t) (d_out * n_exp + 1), 0);
        std::vector<int32_t> col_idx;
        std::vector<float>   val_f;
        std::vector<ggml_fp16_t> val_h;
        for (int64_t e = 0; e < n_exp; ++e) {
            for (int64_t row = 0; row < d_out; ++row) {
                const int64_t gr = e * d_out + row;
                row_ptr[(size_t) gr] = (int32_t) col_idx.size();
                if ((e + row) % 3 == 0) {
                    col_idx.push_back((int32_t) ((e * 11 + row * 5) % d_in));
                    ggml_fp16_t vh = ggml_fp32_to_fp16(fdist(rng));
                    val_h.push_back(vh);
                    val_f.push_back(ggml_fp16_to_fp32(vh));
                }
            }
        }
        row_ptr[(size_t) (d_out * n_exp)] = (int32_t) col_idx.size();

        std::vector<float> x((size_t) (d_in * n_tok));
        for (auto & xv : x) xv = fdist(rng);
        std::vector<int32_t> ids((size_t) (n_used * n_tok));
        std::uniform_int_distribution<int32_t> edist(0, (int32_t) n_exp - 1);
        for (auto & id : ids) id = edist(rng);

        std::vector<double> ref((size_t) (d_out * n_used * n_tok), 0.0);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_used; ++s) {
                const int32_t e = ids[(size_t) (t * n_used + s)];
                const float * x_col = &x[(size_t) (t * d_in)];
                double * out_col = &ref[(size_t) ((t * n_used + s) * d_out)];
                littlebit_ref_row(
                    d_out, d_in, r,
                    &u[(size_t) (e * d_out * rb)], &v[(size_t) (e * d_in * rb)],
                    &h_f[(size_t) (e * d_out)], &g_f[(size_t) (e * d_in)], &l_f[(size_t) (e * r)],
                    x_col, out_col);
                for (int64_t row = 0; row < d_out; ++row) {
                    const int64_t gr = (int64_t) e * d_out + row;
                    for (int32_t p = row_ptr[(size_t) gr]; p < row_ptr[(size_t) (gr + 1)]; ++p) {
                        out_col[row] += (double) val_f[(size_t) p] * (double) x_col[col_idx[(size_t) p]];
                    }
                    out_col[row] += (double) bias_f[(size_t) gr];
                }
            }
        }

        ggml_init_params ip = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_u   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  rb, d_out, n_exp);
        ggml_tensor * t_v   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  rb, d_in,  n_exp);
        ggml_tensor * t_h   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_out, n_exp);
        ggml_tensor * t_g   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_in,  n_exp);
        ggml_tensor * t_l   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, r,     n_exp);
        ggml_tensor * t_rp  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) row_ptr.size());
        ggml_tensor * t_ci  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) col_idx.size());
        ggml_tensor * t_vl  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, (int64_t) col_idx.size());
        ggml_tensor * t_b   = ggml_new_tensor_2d(ctx, bias_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, d_out, n_exp);
        ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1, n_tok);
        ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_u,   u.data(),       0, u.size());
        ggml_backend_tensor_set(t_v,   v.data(),       0, v.size());
        ggml_backend_tensor_set(t_h,   h_h.data(),     0, h_h.size()     * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_g,   g_h.data(),     0, g_h.size()     * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_l,   l_h.data(),     0, l_h.size()     * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_rp,  row_ptr.data(), 0, row_ptr.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_ci,  col_idx.data(), 0, col_idx.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_vl,  val_h.data(),   0, val_h.size()   * sizeof(ggml_fp16_t));
        if (bias_f16) ggml_backend_tensor_set(t_b, bias_h.data(), 0, bias_h.size() * sizeof(ggml_fp16_t));
        else          ggml_backend_tensor_set(t_b, bias_f.data(), 0, bias_f.size() * sizeof(float));
        ggml_backend_tensor_set(t_x,   x.data(),       0, x.size()       * sizeof(float));
        ggml_backend_tensor_set(t_ids, ids.data(),     0, ids.size()     * sizeof(int32_t));

        ggml_init_params gp = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * y = ggml_littlebit_mul_mat_id(gctx, t_u, t_x, t_v, t_h, t_g, t_l, t_ids);
        y = ggml_add(gctx, y, ggml_sparse_csr_mul_mat_id(gctx, t_rp, t_ci, t_vl, t_x, t_ids, d_out));
        ggml_tensor * ids_flat = ggml_reshape_1d(gctx, ggml_cont(gctx, t_ids), n_used * n_tok);
        ggml_tensor * b_sel    = ggml_get_rows(gctx, t_b, ids_flat);
        if (b_sel->type != GGML_TYPE_F32) {
            b_sel = ggml_cast(gctx, b_sel, GGML_TYPE_F32);
        }
        b_sel = ggml_reshape_3d(gctx, b_sel, d_out, n_used, n_tok);
        y = ggml_add(gctx, y, b_sel);

        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y);

        std::vector<float> got = run_graph_f32(backend, gf, y);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "[%s] littlebit_3d_sparse_bias bias_f16=%d", bname, bias_f16);
        compare_f32_vs_f64(lbl, got, ref, 1e-3);

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("  [%s] 5. Channel-wise affine bias + sparse CSR on 2D/3D LittleBit: ok\n", bname);
}

// ================================================================================================
// 6. BITCOS Zero-Density Ternary Packing (~1.48 bpw) + CPU & CUDA/HIP Matvec Parity vs TQ1_58
// ================================================================================================

static void test_bitcos(ggml_backend_t backend, const char * bname) {
    std::mt19937 rng(6006);
    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sdist(0.05f, 1.5f);

    struct cfg_t {
        int64_t d_in, d_out, n_tok;
        bool    per_row_scale;
        bool    has_bias;
        bool    check_sub_152_bpw;
    };

    const cfg_t cfgs[] = {
        {   73,  41, 7, true,  true,  false }, // odd non-multiple of 8/32/5 + empty rows
        {  512,  64, 8, false, false, false }, // per-tensor scale, no bias
        { 2048, 128, 4, true,  true,  true  }, // 52% zero sparsity -> < 1.52 bpw total
    };

    for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
        const auto & c = cfgs[ci];
        std::vector<int8_t> trits((size_t) (c.d_out * c.d_in), 0);
        for (int64_t r = 0; r < c.d_out; ++r) {
            // Exercise all-zero row on ci == 0, r == 3
            if (ci == 0 && r == 3) {
                continue;
            }
            for (int64_t j = 0; j < c.d_in; ++j) {
                const float u = udist(rng);
                if (u < 0.52f) {
                    trits[(size_t) (r * c.d_in + j)] = 0;
                } else if (u < 0.76f) {
                    trits[(size_t) (r * c.d_in + j)] = 1;
                } else {
                    trits[(size_t) (r * c.d_in + j)] = -1;
                }
            }
        }

        const int64_t n_sc = c.per_row_scale ? c.d_out : 1;
        std::vector<float> scales((size_t) n_sc);
        for (int64_t i = 0; i < n_sc; ++i) scales[(size_t) i] = sdist(rng);

        std::vector<float> bias((size_t) c.d_out, 0.0f);
        if (c.has_bias) {
            for (int64_t r = 0; r < c.d_out; ++r) bias[(size_t) r] = fdist(rng);
        }

        const llama_bitcos_matrix mat = llama_bitcos_pack_matrix(
                trits.data(), c.d_out, c.d_in,
                scales.data(), c.per_row_scale,
                c.has_bias ? bias.data() : nullptr);

        // 6a. Bit-exact reconstruction parity vs input trits & TQ1_58
        const std::vector<uint8_t> tq_packed = llama_tequila_pack_trits(trits.data(), trits.size());
        const std::vector<int8_t>  tq_unpacked = llama_tequila_unpack_trits(tq_packed.data(), tq_packed.size(), trits.size());
        std::vector<int8_t> row_unpacked((size_t) c.d_in, 0);
        for (int64_t r = 0; r < c.d_out; ++r) {
            llama_bitcos_unpack_row(
                    mat.bitmap.data() + (size_t) r * (size_t) mat.bm_row_bytes,
                    mat.signs.empty() ? nullptr : mat.signs.data(),
                    mat.row_nz_off[(size_t) r],
                    c.d_in,
                    row_unpacked.data());
            for (int64_t j = 0; j < c.d_in; ++j) {
                const int8_t exp_t = tq_unpacked[(size_t) (r * c.d_in + j)];
                CHECK(row_unpacked[(size_t) j] == exp_t,
                      "[%s] bitcos unpack mismatch ci=%zu r=%lld j=%lld got=%d exp=%d",
                      bname, ci, (long long) r, (long long) j, (int) row_unpacked[(size_t) j], (int) exp_t);
            }
        }

        if (c.check_sub_152_bpw) {
            CHECK(mat.payload_bpw < 1.50, "[%s] bitcos payload_bpw=%.4f >= 1.50 (zero_frac=%.4f)",
                  bname, mat.payload_bpw, mat.zero_frac);
            CHECK(mat.effective_bpw < 1.52, "[%s] bitcos effective_bpw=%.4f >= 1.52 (zero_frac=%.4f)",
                  bname, mat.effective_bpw, mat.zero_frac);
            std::printf("  [%s] 6. BITCOS (52%% zeros): zero_frac=%.4f payload_bpw=%.4f effective_bpw=%.4f (< 1.52)\n",
                        bname, mat.zero_frac, mat.payload_bpw, mat.effective_bpw);
        }

        // 6b. Exact FP64 reference matvec
        std::vector<float> x((size_t) (c.d_in * c.n_tok));
        for (auto & v : x) v = fdist(rng);

        std::vector<double> ref((size_t) (c.d_out * c.n_tok), 0.0);
        for (int64_t t = 0; t < c.n_tok; ++t) {
            for (int64_t r = 0; r < c.d_out; ++r) {
                double dot = 0.0;
                for (int64_t j = 0; j < c.d_in; ++j) {
                    dot += (double) trits[(size_t) (r * c.d_in + j)] * (double) x[(size_t) (t * c.d_in + j)];
                }
                const double sc = (double) scales[(size_t) (c.per_row_scale ? r : 0)];
                ref[(size_t) (t * c.d_out + r)] = sc * dot + (c.has_bias ? (double) bias[(size_t) r] : 0.0);
            }
        }

        if (std::strcmp(bname, "CPU") == 0) {
            std::vector<float> y_cpu((size_t) (c.d_out * c.n_tok), 0.0f);
            llama_bitcos_matvec(mat, x.data(), y_cpu.data(), c.n_tok, c.has_bias);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "[%s] bitcos_matvec[%zu]", bname, ci);
            compare_f32_vs_f64(lbl, y_cpu, ref, 1e-4);
        } else {
#ifdef GGML_USE_CUDA
            ggml_init_params ip = { 4u * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            const size_t signs_bytes = std::max<size_t>(1u, mat.signs.size());
            ggml_tensor * t_bm   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  (int64_t) mat.bitmap.size());
            ggml_tensor * t_sg   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  (int64_t) signs_bytes);
            ggml_tensor * t_off  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) mat.row_nz_off.size());
            ggml_tensor * t_sc   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_sc);
            ggml_tensor * t_bias = c.has_bias ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.d_out) : nullptr;
            ggml_tensor * t_x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.d_in, c.n_tok);
            ggml_tensor * t_y    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.d_out, c.n_tok);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            CHECK(buf != nullptr, "[%s] bitcos alloc failed", bname);
            ggml_backend_tensor_set(t_bm,  mat.bitmap.data(),     0, mat.bitmap.size());
            if (!mat.signs.empty()) {
                ggml_backend_tensor_set(t_sg, mat.signs.data(), 0, mat.signs.size());
            }
            ggml_backend_tensor_set(t_off, mat.row_nz_off.data(), 0, mat.row_nz_off.size() * sizeof(uint32_t));
            ggml_backend_tensor_set(t_sc,  scales.data(),         0, scales.size() * sizeof(float));
            if (t_bias) {
                ggml_backend_tensor_set(t_bias, bias.data(),      0, bias.size() * sizeof(float));
            }
            ggml_backend_tensor_set(t_x,   x.data(),              0, x.size() * sizeof(float));

            const int rc = ggml_cuda_bitcos_matvec_f32(
                    (const uint8_t  *) t_bm->data,
                    (const uint8_t  *) t_sg->data,
                    (const uint32_t *) t_off->data,
                    (const float    *) t_sc->data,
                    t_bias ? (const float *) t_bias->data : nullptr,
                    (const float    *) t_x->data,
                    (float          *) t_y->data,
                    c.d_in, c.d_out, c.n_tok, c.per_row_scale, nullptr);
            CHECK(rc == 0, "[%s] ggml_cuda_bitcos_matvec_f32 returned rc=%d", bname, rc);
            ggml_backend_synchronize(backend);

            std::vector<float> y_gpu((size_t) (c.d_out * c.n_tok), 0.0f);
            ggml_backend_tensor_get(t_y, y_gpu.data(), 0, y_gpu.size() * sizeof(float));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "[%s] bitcos_gpu_matvec[%zu]", bname, ci);
            compare_f32_vs_f64(lbl, y_gpu, ref, 1e-4);

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
#else
            (void) backend;
#endif
        }
    }
    std::printf("  [%s] 6. BITCOS bit-exact parity vs TQ1_58 & matvec: ok\n", bname);
}

// ================================================================================================
// 7. Native Graph Ops: GGML_OP_BITCOS_MUL_MAT (2D) & GGML_OP_BITCOS_MUL_MAT_ID (3D MoE + Tier 2)
// ================================================================================================

// Pack a 2D or 3D ternary array `trits[n_exp, d_out, d_in]` into BITCOS GGUF tensor buffers.
// Deliberately sets garbage bits past `d_in` in the tail byte of each bitmap row to verify tail masking.
static void pack_bitcos_3d(
        const int8_t         * trits,
        int64_t                n_exp,
        int64_t                d_out,
        int64_t                d_in,
        std::vector<uint8_t> & bitmap,
        std::vector<uint8_t> & signs,
        std::vector<int32_t> & row_nz_off) {
    const int64_t bm_row_bytes = (d_in + 7) / 8;
    const int64_t total_rows   = n_exp * d_out;
    bitmap.assign((size_t) (total_rows * bm_row_bytes), (uint8_t) 0u);
    row_nz_off.assign((size_t) total_rows + 1u, 0);
    signs.clear();

    uint32_t nz_cursor = 0u;
    const int rem_bits = (int) (d_in & 7);
    const uint8_t tail_garbage = (rem_bits > 0) ? (uint8_t) (~((1u << rem_bits) - 1u)) : (uint8_t) 0u;

    for (int64_t gr = 0; gr < total_rows; ++gr) {
        row_nz_off[(size_t) gr] = (int32_t) nz_cursor;
        uint8_t * bm_row = bitmap.data() + (size_t) gr * (size_t) bm_row_bytes;
        const uint32_t row_nz = llama_bitcos_pack_row(
                trits + (size_t) gr * (size_t) d_in,
                d_in,
                bm_row,
                signs,
                nz_cursor);
        if (tail_garbage != 0u) {
            bm_row[(size_t) bm_row_bytes - 1u] |= tail_garbage;
        }
        nz_cursor += row_nz;
    }
    row_nz_off[(size_t) total_rows] = (int32_t) nz_cursor;
    if (signs.empty()) {
        signs.push_back((uint8_t) 0u);
    }
}

static void compare_f32_vs_f32(
        const char * label,
        const std::vector<float> & a,
        const std::vector<float> & b,
        double rel_tol = 1e-4,
        double abs_floor = 1e-5) {
    std::vector<double> b64(b.size());
    for (size_t i = 0; i < b.size(); ++i) {
        b64[i] = (double) b[i];
    }
    compare_f32_vs_f64(label, a, b64, rel_tol, abs_floor);
}

static void test_bitcos_op_2d(ggml_backend_t backend, const char * bname) {
    std::mt19937 rng(7007);
    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sdist(0.05f, 1.5f);

    struct cfg_t {
        int64_t d_in, d_out, n_tok;
        bool    scales_f16;
        bool    per_row_scale;
        bool    has_bias;
        bool    bias_f16;
        bool    all_zero;
    };

    const cfg_t cfgs[] = {
        { 131, 45,  1, true,  true,  false, false, false }, // odd d_in, no bias, decode
        { 131, 45,  8, true,  true,  true,  false, false }, // odd d_in, F32 folded bias
        { 131, 45,  4, false, false, true,  true,  false }, // odd d_in, per-tensor F32 scale, F16 bias
        { 256, 64,  1, true,  true,  true,  false, false }, // aligned d_in=256, with bias
        { 256, 64, 16, false, true,  false, false, false }, // aligned d_in=256, no bias, batched
        { 131, 16,  3, true,  true,  true,  false, true  }, // all-zero matrix edge case (total_nz == 0)
    };

    for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
        const auto & c = cfgs[ci];
        const int64_t pcols        = (c.d_in + 4) / 5;
        const int64_t bm_row_bytes = (c.d_in + 7) / 8;

        std::vector<int8_t>  trits((size_t) (c.d_out * c.d_in), 0);
        std::vector<uint8_t> tq_packed((size_t) (c.d_out * pcols));
        for (int64_t r = 0; r < c.d_out; ++r) {
            if (!c.all_zero && !(ci == 0 && r == 3)) {
                for (int64_t j = 0; j < c.d_in; ++j) {
                    const float u = udist(rng);
                    trits[(size_t) (r * c.d_in + j)] = (u < 0.52f) ? (int8_t) 0 : ((u < 0.76f) ? (int8_t) 1 : (int8_t) -1);
                }
            }
            pack_trits_row(&trits[(size_t) (r * c.d_in)], c.d_in, &tq_packed[(size_t) (r * pcols)]);
        }

        std::vector<uint8_t> bm, signs;
        std::vector<int32_t> row_nz_off;
        pack_bitcos_3d(trits.data(), 1, c.d_out, c.d_in, bm, signs, row_nz_off);

        const int64_t n_sc = c.per_row_scale ? c.d_out : 1;
        std::vector<float> scales_f32((size_t) n_sc);
        std::vector<ggml_fp16_t> scales_f16((size_t) n_sc);
        for (int64_t i = 0; i < n_sc; ++i) {
            float v = sdist(rng);
            scales_f16[(size_t) i] = ggml_fp32_to_fp16(v);
            scales_f32[(size_t) i] = c.scales_f16 ? ggml_fp16_to_fp32(scales_f16[(size_t) i]) : v;
        }

        std::vector<float> bias_f32((size_t) c.d_out, 0.0f);
        std::vector<ggml_fp16_t> bias_f16((size_t) c.d_out);
        for (int64_t r = 0; r < c.d_out; ++r) {
            float v = fdist(rng);
            bias_f16[(size_t) r] = ggml_fp32_to_fp16(v);
            bias_f32[(size_t) r] = c.has_bias ? (c.bias_f16 ? ggml_fp16_to_fp32(bias_f16[(size_t) r]) : v) : 0.0f;
        }

        std::vector<float> x((size_t) (c.d_in * c.n_tok));
        for (auto & v : x) v = fdist(rng);

        // Exact FP64 reference
        std::vector<double> ref((size_t) (c.d_out * c.n_tok), 0.0);
        for (int64_t t = 0; t < c.n_tok; ++t) {
            for (int64_t r = 0; r < c.d_out; ++r) {
                double dot = 0.0;
                for (int64_t j = 0; j < c.d_in; ++j) {
                    dot += (double) trits[(size_t) (r * c.d_in + j)] * (double) x[(size_t) (t * c.d_in + j)];
                }
                const double sc = (double) scales_f32[(size_t) (c.per_row_scale ? r : 0)];
                ref[(size_t) (t * c.d_out + r)] = sc * dot + (double) bias_f32[(size_t) r];
            }
        }

        ggml_init_params ip = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_bm   = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  bm_row_bytes, c.d_out);
        ggml_tensor * t_sg   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  (int64_t) signs.size());
        ggml_tensor * t_off  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) row_nz_off.size());
        ggml_tensor * t_tq   = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  pcols, c.d_out);
        ggml_tensor * t_s    = ggml_new_tensor_1d(ctx, c.scales_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, n_sc);
        ggml_tensor * t_b    = c.has_bias ? ggml_new_tensor_1d(ctx, c.bias_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, c.d_out) : nullptr;
        ggml_tensor * t_x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.d_in, c.n_tok);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(buf != nullptr, "[%s] bitcos_2d alloc failed", bname);
        ggml_backend_tensor_set(t_bm,  bm.data(),         0, bm.size());
        ggml_backend_tensor_set(t_sg,  signs.data(),      0, signs.size());
        ggml_backend_tensor_set(t_off, row_nz_off.data(), 0, row_nz_off.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_tq,  tq_packed.data(),  0, tq_packed.size());
        if (c.scales_f16) ggml_backend_tensor_set(t_s, scales_f16.data(), 0, scales_f16.size() * sizeof(ggml_fp16_t));
        else              ggml_backend_tensor_set(t_s, scales_f32.data(), 0, scales_f32.size() * sizeof(float));
        if (t_b) {
            if (c.bias_f16) ggml_backend_tensor_set(t_b, bias_f16.data(), 0, bias_f16.size() * sizeof(ggml_fp16_t));
            else            ggml_backend_tensor_set(t_b, bias_f32.data(), 0, bias_f32.size() * sizeof(float));
        }
        ggml_backend_tensor_set(t_x, x.data(), 0, x.size() * sizeof(float));

        ggml_init_params gp = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * y_bc = ggml_bitcos_mul_mat(gctx, t_bm, t_sg, t_off, t_s, t_b, t_x, c.d_in);
        ggml_tensor * y_tq = ggml_tequila_mul_mat(gctx, t_tq, t_s, t_b, t_x, c.d_in);
        CHECK(ggml_backend_supports_op(backend, y_bc), "[%s] backend must support BITCOS_MUL_MAT", bname);

        ggml_cgraph * gf_bc = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf_bc, y_bc);
        std::vector<float> got_bc = run_graph_f32(backend, gf_bc, y_bc);

        ggml_cgraph * gf_tq = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf_tq, y_tq);
        std::vector<float> got_tq = run_graph_f32(backend, gf_tq, y_tq);

        char lbl[180];
        std::snprintf(lbl, sizeof(lbl), "[%s] bitcos_op_2d[%zu] d_in=%lld d_out=%lld n=%lld b=%d zero=%d",
                      bname, ci, (long long) c.d_in, (long long) c.d_out, (long long) c.n_tok,
                      (int) c.has_bias, (int) c.all_zero);
        compare_f32_vs_f64(lbl, got_bc, ref, 1e-4);
        std::snprintf(lbl, sizeof(lbl), "[%s] bitcos_op_2d_vs_tq[%zu]", bname, ci);
        compare_f32_vs_f32(lbl, got_bc, got_tq, 1e-4);

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("  [%s] 7a. GGML_OP_BITCOS_MUL_MAT (2D vs TQ1_58 & F64 ref): ok\n", bname);
}

static void test_bitcos_op_id(ggml_backend_t backend, const char * bname) {
    std::mt19937 rng(8008);
    std::uniform_real_distribution<float> udist(0.0f, 1.0f);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sdist(0.05f, 1.5f);

    // 7b-1. Direct GGML_OP_BITCOS_MUL_MAT_ID (n_tok=4, k=2, odd d_in=131 & aligned d_in=256,
    //       n_x=1 & n_x=k, strided ids, F16/F32 scales & bias, parity vs TEQUILA_MUL_MAT_ID,
    //       plus -1 Super-Expert skip slots!)
    struct cfg_t {
        int64_t d_in, d_out, n_exp, n_used, n_x, n_tok;
        bool    scales_f16;
        bool    has_bias;
        bool    bias_f16;
        bool    strided_ids;
    };

    const cfg_t cfgs[] = {
        { 131, 48, 8, 2, 1, 4, true,  true,  false, false }, // odd d_in, bcast_x=1, F32 bias
        { 131, 48, 8, 2, 2, 4, false, true,  true,  true  }, // odd d_in, bcast_x=0, strided ids, F16 bias
        { 256, 64, 8, 2, 1, 4, true,  false, false, false }, // aligned d_in=256, no bias
        { 256, 64, 8, 2, 2, 4, true,  true,  false, true  }, // aligned d_in=256, bcast_x=0, strided ids
    };

    for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
        const auto & c = cfgs[ci];
        const int64_t pcols        = (c.d_in + 4) / 5;
        const int64_t bm_row_bytes = (c.d_in + 7) / 8;

        std::vector<int8_t>  trits((size_t) (c.n_exp * c.d_out * c.d_in), 0);
        std::vector<uint8_t> tq_packed((size_t) (c.n_exp * c.d_out * pcols));
        for (int64_t e = 0; e < c.n_exp; ++e) {
            for (int64_t r = 0; r < c.d_out; ++r) {
                const int64_t gr = e * c.d_out + r;
                // Leave expert 3 completely all-zero to test empty expert rows
                if (e != 3) {
                    for (int64_t j = 0; j < c.d_in; ++j) {
                        const float u = udist(rng);
                        trits[(size_t) (gr * c.d_in + j)] = (u < 0.52f) ? (int8_t) 0 : ((u < 0.76f) ? (int8_t) 1 : (int8_t) -1);
                    }
                }
                pack_trits_row(&trits[(size_t) (gr * c.d_in)], c.d_in, &tq_packed[(size_t) (gr * pcols)]);
            }
        }

        std::vector<uint8_t> bm, signs;
        std::vector<int32_t> row_nz_off;
        pack_bitcos_3d(trits.data(), c.n_exp, c.d_out, c.d_in, bm, signs, row_nz_off);

        std::vector<float> scales_f32((size_t) (c.n_exp * c.d_out));
        std::vector<ggml_fp16_t> scales_f16((size_t) (c.n_exp * c.d_out));
        for (size_t i = 0; i < scales_f32.size(); ++i) {
            float v = sdist(rng);
            scales_f16[i] = ggml_fp32_to_fp16(v);
            scales_f32[i] = c.scales_f16 ? ggml_fp16_to_fp32(scales_f16[i]) : v;
        }

        std::vector<float> bias_f32((size_t) (c.n_exp * c.d_out), 0.0f);
        std::vector<ggml_fp16_t> bias_f16((size_t) (c.n_exp * c.d_out));
        for (size_t i = 0; i < bias_f32.size(); ++i) {
            float v = fdist(rng);
            bias_f16[i] = ggml_fp32_to_fp16(v);
            bias_f32[i] = c.has_bias ? (c.bias_f16 ? ggml_fp16_to_fp32(bias_f16[i]) : v) : 0.0f;
        }

        std::vector<float> x((size_t) (c.d_in * c.n_x * c.n_tok));
        for (auto & v : x) v = fdist(rng);

        const int64_t ids_cols = c.strided_ids ? (c.n_used + 2) : c.n_used;
        std::vector<int32_t> ids_valid((size_t) (ids_cols * c.n_tok), 0);
        std::uniform_int_distribution<int32_t> edist(0, (int32_t) c.n_exp - 1);
        for (int64_t t = 0; t < c.n_tok; ++t) {
            for (int64_t s = 0; s < ids_cols; ++s) {
                ids_valid[(size_t) (t * ids_cols + s)] = edist(rng);
            }
        }
        // Route empty expert 3 explicitly on t=0, slot=0
        ids_valid[0] = 3;

        // Also build a skip-masked version with -1 Super-Expert skip slots:
        //   t=0: slot 0 = -1, slot 1 = valid
        //   t=1: slot 0 = valid, slot 1 = -1
        //   t=2: slot 0 = -1, slot 1 = -1 (all-skipped token)
        //   t=3: both valid
        std::vector<int32_t> ids_skip = ids_valid;
        ids_skip[(size_t) (0 * ids_cols + 0)] = -1;
        ids_skip[(size_t) (1 * ids_cols + 1)] = -1;
        ids_skip[(size_t) (2 * ids_cols + 0)] = -1;
        ids_skip[(size_t) (2 * ids_cols + 1)] = -1;

        auto make_ref = [&](const std::vector<int32_t> & idv) {
            std::vector<double> ref((size_t) (c.d_out * c.n_used * c.n_tok), 0.0);
            for (int64_t t = 0; t < c.n_tok; ++t) {
                for (int64_t s = 0; s < c.n_used; ++s) {
                    const int32_t e = idv[(size_t) (t * ids_cols + s)];
                    if (e < 0 || e >= c.n_exp) {
                        continue;
                    }
                    const int64_t ix1 = s % c.n_x;
                    const float * x_col = &x[(size_t) ((t * c.n_x + ix1) * c.d_in)];
                    for (int64_t r = 0; r < c.d_out; ++r) {
                        const int64_t gr = (int64_t) e * c.d_out + r;
                        double dot = 0.0;
                        for (int64_t j = 0; j < c.d_in; ++j) {
                            dot += (double) trits[(size_t) (gr * c.d_in + j)] * (double) x_col[j];
                        }
                        ref[(size_t) ((t * c.n_used + s) * c.d_out + r)] =
                            (double) scales_f32[(size_t) gr] * dot + (double) bias_f32[(size_t) gr];
                    }
                }
            }
            return ref;
        };

        const std::vector<double> ref_valid = make_ref(ids_valid);
        const std::vector<double> ref_skip  = make_ref(ids_skip);

        ggml_init_params ip = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_bm   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  bm_row_bytes, c.d_out, c.n_exp);
        ggml_tensor * t_sg   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  (int64_t) signs.size());
        ggml_tensor * t_off  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) row_nz_off.size());
        ggml_tensor * t_tq   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  pcols, c.d_out, c.n_exp);
        ggml_tensor * t_s    = ggml_new_tensor_2d(ctx, c.scales_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, c.d_out, c.n_exp);
        ggml_tensor * t_b    = c.has_bias ? ggml_new_tensor_2d(ctx, c.bias_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, c.d_out, c.n_exp) : nullptr;
        ggml_tensor * t_x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.d_in, c.n_x, c.n_tok);
        ggml_tensor * t_id_v = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ids_cols, c.n_tok);
        ggml_tensor * t_id_s = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ids_cols, c.n_tok);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(buf != nullptr, "[%s] bitcos_id alloc failed", bname);
        ggml_backend_tensor_set(t_bm,   bm.data(),         0, bm.size());
        ggml_backend_tensor_set(t_sg,   signs.data(),      0, signs.size());
        ggml_backend_tensor_set(t_off,  row_nz_off.data(), 0, row_nz_off.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_tq,   tq_packed.data(),  0, tq_packed.size());
        if (c.scales_f16) ggml_backend_tensor_set(t_s, scales_f16.data(), 0, scales_f16.size() * sizeof(ggml_fp16_t));
        else              ggml_backend_tensor_set(t_s, scales_f32.data(), 0, scales_f32.size() * sizeof(float));
        if (t_b) {
            if (c.bias_f16) ggml_backend_tensor_set(t_b, bias_f16.data(), 0, bias_f16.size() * sizeof(ggml_fp16_t));
            else            ggml_backend_tensor_set(t_b, bias_f32.data(), 0, bias_f32.size() * sizeof(float));
        }
        ggml_backend_tensor_set(t_x,    x.data(),         0, x.size()         * sizeof(float));
        ggml_backend_tensor_set(t_id_v, ids_valid.data(), 0, ids_valid.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_id_s, ids_skip.data(),  0, ids_skip.size()  * sizeof(int32_t));

        auto eval_single = [&](int mode) {
            ggml_init_params gp = { 4u * 1024 * 1024, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * ids_v = c.strided_ids ? ggml_view_2d(gctx, t_id_v, c.n_used, c.n_tok, t_id_v->nb[1], 0) : t_id_v;
            ggml_tensor * ids_s = c.strided_ids ? ggml_view_2d(gctx, t_id_s, c.n_used, c.n_tok, t_id_s->nb[1], 0) : t_id_s;
            ggml_tensor * y = nullptr;
            if (mode == 0) {
                y = ggml_bitcos_mul_mat_id(gctx, t_bm, t_sg, t_off, t_s, t_b, t_x, ids_v, c.d_in);
                CHECK(ggml_backend_supports_op(backend, y), "[%s] backend must support BITCOS_MUL_MAT_ID", bname);
            } else if (mode == 1) {
                y = ggml_tequila_mul_mat_id(gctx, t_tq, t_s, t_b, t_x, ids_v, c.d_in);
            } else {
                y = ggml_bitcos_mul_mat_id(gctx, t_bm, t_sg, t_off, t_s, t_b, t_x, ids_s, c.d_in);
            }
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, y);
            std::vector<float> out = run_graph_f32(backend, gf, y);
            ggml_free(gctx);
            return out;
        };

        std::vector<float> got_bc = eval_single(0);
        std::vector<float> got_tq = eval_single(1);
        std::vector<float> got_sk = eval_single(2);

        char lbl[180];
        std::snprintf(lbl, sizeof(lbl), "[%s] bitcos_op_id[%zu] d_in=%lld n_x=%lld", bname, ci, (long long) c.d_in, (long long) c.n_x);
        compare_f32_vs_f64(lbl, got_bc, ref_valid, 1e-4);
        std::snprintf(lbl, sizeof(lbl), "[%s] bitcos_op_id_vs_tq[%zu]", bname, ci);
        compare_f32_vs_f32(lbl, got_bc, got_tq, 1e-4);
        std::snprintf(lbl, sizeof(lbl), "[%s] bitcos_op_id_skip[%zu]", bname, ci);
        compare_f32_vs_f64(lbl, got_sk, ref_skip, 1e-4);

        // Verify skipped slots are strictly 0.0f
        for (int64_t t = 0; t < c.n_tok; ++t) {
            for (int64_t s = 0; s < c.n_used; ++s) {
                if (ids_skip[(size_t) (t * ids_cols + s)] < 0) {
                    for (int64_t r = 0; r < c.d_out; ++r) {
                        const float v = got_sk[(size_t) ((t * c.n_used + s) * c.d_out + r)];
                        CHECK(v == 0.0f, "[%s] bitcos_op_id_skip[%zu] t=%lld s=%lld r=%lld got=%f != 0.0f",
                              bname, ci, (long long) t, (long long) s, (long long) r, (double) v);
                    }
                }
            }
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 7b-2. Full BITCOS MoE Tier-2 composite graph:
    //   BITCOS_MUL_MAT_ID (zero-overhead folded tequila_bias + kbvq_bias)
    //   + SpQR CSR residual (SPARSE_CSR_MUL_MAT_ID)
    //   + Super-Expert dense bypass (SUPER_EXPERT_ROUTE + MUL_MAT_ID)
    //   verified against both FP64 reference AND unfused TEQUILA_MUL_MAT_ID + get_rows(kbvq_bias) + CSR + SE bypass!
    {
        const int64_t d_in = 131, d_out = 48, n_exp = 8, n_used = 2, n_tok = 4;
        const int64_t pcols        = (d_in + 4) / 5;
        const int64_t bm_row_bytes = (d_in + 7) / 8;
        const std::vector<int32_t> se_ids = { 2, 5 };
        const int64_t n_se = (int64_t) se_ids.size();

        std::vector<int8_t>  trits((size_t) (n_exp * d_out * d_in), 0);
        std::vector<uint8_t> tq_packed((size_t) (n_exp * d_out * pcols));
        for (int64_t e = 0; e < n_exp; ++e) {
            for (int64_t r = 0; r < d_out; ++r) {
                const int64_t gr = e * d_out + r;
                for (int64_t j = 0; j < d_in; ++j) {
                    const float u = udist(rng);
                    trits[(size_t) (gr * d_in + j)] = (u < 0.52f) ? (int8_t) 0 : ((u < 0.76f) ? (int8_t) 1 : (int8_t) -1);
                }
                pack_trits_row(&trits[(size_t) (gr * d_in)], d_in, &tq_packed[(size_t) (gr * pcols)]);
            }
        }

        std::vector<uint8_t> bm, signs;
        std::vector<int32_t> row_nz_off;
        pack_bitcos_3d(trits.data(), n_exp, d_out, d_in, bm, signs, row_nz_off);

        std::vector<ggml_fp16_t> scales_h((size_t) (n_exp * d_out));
        std::vector<float>       scales_f((size_t) (n_exp * d_out));
        std::vector<float>       tq_bias((size_t) (n_exp * d_out));
        std::vector<float>       kbvq_bias((size_t) (n_exp * d_out));
        std::vector<float>       folded_bias((size_t) (n_exp * d_out));
        for (size_t i = 0; i < scales_f.size(); ++i) {
            scales_h[i]    = ggml_fp32_to_fp16(sdist(rng));
            scales_f[i]    = ggml_fp16_to_fp32(scales_h[i]);
            tq_bias[i]     = fdist(rng);
            kbvq_bias[i]   = fdist(rng);
            folded_bias[i] = tq_bias[i] + kbvq_bias[i];
        }

        // SpQR CSR sparse residual
        std::vector<int32_t>     csr_rp((size_t) (n_exp * d_out + 1), 0);
        std::vector<int32_t>     csr_ci;
        std::vector<ggml_fp16_t> csr_vh;
        std::vector<float>       csr_vf;
        for (int64_t e = 0; e < n_exp; ++e) {
            for (int64_t r = 0; r < d_out; ++r) {
                const int64_t gr = e * d_out + r;
                csr_rp[(size_t) gr] = (int32_t) csr_ci.size();
                if ((e + r) % 3 == 0) {
                    csr_ci.push_back((int32_t) ((e * 17 + r * 9) % d_in));
                    ggml_fp16_t vh = ggml_fp32_to_fp16(fdist(rng));
                    csr_vh.push_back(vh);
                    csr_vf.push_back(ggml_fp16_to_fp32(vh));
                }
            }
        }
        csr_rp[(size_t) (n_exp * d_out)] = (int32_t) csr_ci.size();

        // Super-Expert dense weights [d_in, d_out, n_se] (F16)
        std::vector<ggml_fp16_t> se_w_h((size_t) (n_se * d_out * d_in));
        std::vector<float>       se_w_f(se_w_h.size());
        for (size_t i = 0; i < se_w_h.size(); ++i) {
            se_w_h[i] = ggml_fp32_to_fp16(2.5f * fdist(rng));
            se_w_f[i] = ggml_fp16_to_fp32(se_w_h[i]);
        }

        std::vector<float> x((size_t) (d_in * n_tok));
        for (auto & v : x) v = fdist(rng);

        // Mix of Super-Experts {2, 5} and regular experts across n_tok=4, k=2
        const std::vector<int32_t> ids = {
            2, 1,  // t=0: slot 0 is SE(2), slot 1 is regular(1)
            0, 5,  // t=1: slot 0 is regular(0), slot 1 is SE(5)
            3, 7,  // t=2: both regular (all-skipped in SE path!)
            5, 2,  // t=3: both SE
        };

        // Exact FP64 reference
        std::vector<double> ref((size_t) (d_out * n_used * n_tok), 0.0);
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * x_col = &x[(size_t) (t * d_in)];
            for (int64_t s = 0; s < n_used; ++s) {
                const int32_t e = ids[(size_t) (t * n_used + s)];
                double * out_col = &ref[(size_t) ((t * n_used + s) * d_out)];
                int64_t se_k = -1;
                for (int64_t k = 0; k < n_se; ++k) {
                    if (se_ids[(size_t) k] == e) { se_k = k; break; }
                }
                if (se_k >= 0) {
                    const float * wk = &se_w_f[(size_t) (se_k * d_out * d_in)];
                    for (int64_t r = 0; r < d_out; ++r) {
                        double acc = 0.0;
                        for (int64_t j = 0; j < d_in; ++j) {
                            acc += (double) wk[(size_t) (r * d_in + j)] * (double) x_col[j];
                        }
                        out_col[r] = acc;
                    }
                } else {
                    for (int64_t r = 0; r < d_out; ++r) {
                        const int64_t gr = (int64_t) e * d_out + r;
                        double dot = 0.0;
                        for (int64_t j = 0; j < d_in; ++j) {
                            dot += (double) trits[(size_t) (gr * d_in + j)] * (double) x_col[j];
                        }
                        double acc = (double) scales_f[(size_t) gr] * dot + (double) folded_bias[(size_t) gr];
                        for (int32_t p = csr_rp[(size_t) gr]; p < csr_rp[(size_t) (gr + 1)]; ++p) {
                            acc += (double) csr_vf[(size_t) p] * (double) x_col[csr_ci[(size_t) p]];
                        }
                        out_col[r] = acc;
                    }
                }
            }
        }

        ggml_init_params ip = { 4u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_bm     = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  bm_row_bytes, d_out, n_exp);
        ggml_tensor * t_sg     = ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  (int64_t) signs.size());
        ggml_tensor * t_off    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) row_nz_off.size());
        ggml_tensor * t_tq     = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  pcols, d_out, n_exp);
        ggml_tensor * t_s      = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_out, n_exp);
        ggml_tensor * t_bfold  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_exp);
        ggml_tensor * t_btq    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_exp);
        ggml_tensor * t_bkbvq  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_exp);
        ggml_tensor * t_rp     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) csr_rp.size());
        ggml_tensor * t_ci     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) csr_ci.size());
        ggml_tensor * t_vl     = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, (int64_t) csr_vh.size());
        ggml_tensor * t_se_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_se);
        ggml_tensor * t_se_w   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_in, d_out, n_se);
        ggml_tensor * t_x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1, n_tok);
        ggml_tensor * t_ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(buf != nullptr, "[%s] bitcos_tier2 alloc failed", bname);
        ggml_backend_tensor_set(t_bm,     bm.data(),          0, bm.size());
        ggml_backend_tensor_set(t_sg,     signs.data(),       0, signs.size());
        ggml_backend_tensor_set(t_off,    row_nz_off.data(),  0, row_nz_off.size()  * sizeof(int32_t));
        ggml_backend_tensor_set(t_tq,     tq_packed.data(),   0, tq_packed.size());
        ggml_backend_tensor_set(t_s,      scales_h.data(),    0, scales_h.size()    * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_bfold,  folded_bias.data(), 0, folded_bias.size() * sizeof(float));
        ggml_backend_tensor_set(t_btq,    tq_bias.data(),     0, tq_bias.size()     * sizeof(float));
        ggml_backend_tensor_set(t_bkbvq,  kbvq_bias.data(),   0, kbvq_bias.size()   * sizeof(float));
        ggml_backend_tensor_set(t_rp,     csr_rp.data(),      0, csr_rp.size()      * sizeof(int32_t));
        ggml_backend_tensor_set(t_ci,     csr_ci.data(),      0, csr_ci.size()      * sizeof(int32_t));
        ggml_backend_tensor_set(t_vl,     csr_vh.data(),      0, csr_vh.size()      * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_se_ids, se_ids.data(),      0, se_ids.size()      * sizeof(int32_t));
        ggml_backend_tensor_set(t_se_w,   se_w_h.data(),      0, se_w_h.size()      * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_x,      x.data(),           0, x.size()           * sizeof(float));
        ggml_backend_tensor_set(t_ids,    ids.data(),         0, ids.size()         * sizeof(int32_t));

        // Graph A: BITCOS with zero-overhead folded bias + SpQR CSR + Super-Expert bypass (isolated gctx)
        std::vector<float> got_bc;
        {
            ggml_init_params gp = { 4u * 1024 * 1024, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * y_bc = ggml_bitcos_mul_mat_id(gctx, t_bm, t_sg, t_off, t_s, t_bfold, t_x, t_ids, d_in);
            y_bc = ggml_add(gctx, y_bc, ggml_sparse_csr_mul_mat_id(gctx, t_rp, t_ci, t_vl, t_x, t_ids, d_out));
            ggml_tensor * se_slot_ids = ggml_super_expert_route_ids (gctx, t_ids, t_se_ids);
            ggml_tensor * se_mask     = ggml_super_expert_route_mask(gctx, t_ids, t_se_ids);
            ggml_tensor * y_se        = ggml_mul_mat_id(gctx, t_se_w, t_x, se_slot_ids);
            ggml_tensor * inv_mask    = ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f);
            ggml_tensor * y_bc_out    = ggml_add(gctx, ggml_mul(gctx, y_bc, inv_mask), ggml_mul(gctx, y_se, se_mask));
            ggml_cgraph * gf_bc = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf_bc, y_bc_out);
            got_bc = run_graph_f32(backend, gf_bc, y_bc_out);
            ggml_free(gctx);
        }

        // Graph B: TQ1_58 with separate get_rows(kbvq_bias) + SpQR CSR + Super-Expert bypass (isolated gctx)
        std::vector<float> got_tq;
        {
            ggml_init_params gp = { 4u * 1024 * 1024, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * y_tq = ggml_tequila_mul_mat_id(gctx, t_tq, t_s, t_btq, t_x, t_ids, d_in);
            y_tq = ggml_add(gctx, y_tq, ggml_sparse_csr_mul_mat_id(gctx, t_rp, t_ci, t_vl, t_x, t_ids, d_out));
            ggml_tensor * ids_flat = ggml_reshape_1d(gctx, ggml_cont(gctx, t_ids), n_used * n_tok);
            ggml_tensor * b_sel    = ggml_reshape_3d(gctx, ggml_get_rows(gctx, t_bkbvq, ids_flat), d_out, n_used, n_tok);
            y_tq = ggml_add(gctx, y_tq, b_sel);
            ggml_tensor * se_slot_ids = ggml_super_expert_route_ids (gctx, t_ids, t_se_ids);
            ggml_tensor * se_mask     = ggml_super_expert_route_mask(gctx, t_ids, t_se_ids);
            ggml_tensor * y_se        = ggml_mul_mat_id(gctx, t_se_w, t_x, se_slot_ids);
            ggml_tensor * inv_mask    = ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f);
            ggml_tensor * y_tq_out = ggml_add(gctx, ggml_mul(gctx, y_tq, inv_mask), ggml_mul(gctx, y_se, se_mask));
            ggml_cgraph * gf_tq = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf_tq, y_tq_out);
            got_tq = run_graph_f32(backend, gf_tq, y_tq_out);
            ggml_free(gctx);
        }

        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "[%s] bitcos_id_folded_csr_se_vs_ref", bname);
        // Includes F16 Super-Expert ggml_mul_mat_id (which casts x to F16 internally; matches test_super_expert_bypass 1e-3 tol)
        compare_f32_vs_f64(lbl, got_bc, ref, 1e-3);
        std::snprintf(lbl, sizeof(lbl), "[%s] bitcos_id_folded_csr_se_vs_tq", bname);
        compare_f32_vs_f32(lbl, got_bc, got_tq, 1e-4);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("  [%s] 7b. GGML_OP_BITCOS_MUL_MAT_ID (3D MoE + -1 skip + folded bias + CSR + SE bypass): ok\n", bname);
}

static void run_all_on_backend(ggml_backend_t backend, const char * bname) {
    std::printf("Running Tier 2 inference tests on backend: %s\n", bname);
    test_tequila_2d(backend, bname);
    test_tequila_id(backend, bname);
    test_sparse_csr(backend, bname);
    test_super_expert_bypass(backend, bname);
    test_affine_bias_and_sparse_littlebit(backend, bname);
    test_bitcos(backend, bname);
    test_bitcos_op_2d(backend, bname);
    test_bitcos_op_id(backend, bname);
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
    if (gpu_dev) {
        const char * gname = ggml_backend_dev_name(gpu_dev);
        ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
        CHECK(gpu != nullptr, "failed to initialize %s backend", gname);
        if (gpu) {
            run_all_on_backend(gpu, gname);
            ggml_backend_free(gpu);
        }
    } else {
        std::printf("CUDA0/ROCm0/Metal not available; skipped GPU pass (CPU pass complete).\n");
    }

    if (g_fail > 0) {
        std::fprintf(stderr, "test-tequila-superexpert-inference: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("test-tequila-superexpert-inference: ALL OK\n");
    return 0;
}
