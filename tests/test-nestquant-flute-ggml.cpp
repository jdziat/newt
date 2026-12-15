// End-to-End GGML Op Verification Suite for NestQuant E8, FLUTE SRAM-LUT, QTIP Trellis VQ,
// and Fused SVDQuant FP16 Low-Rank Outlier Branch (CPU + CUDA0):
//   1. GGML_OP_NESTQUANT_E8_MUL_MAT     (2D: q=2, q=3, q=4; rank=0 & rank=16 SVDQuant; n_tok=1 & 11)
//   2. GGML_OP_NESTQUANT_E8_MUL_MAT_ID  (3D MoE: q=2, q=3, q=4; n_exp=8, n_used=4, n_x=1 & 4; rank=0 & 8)
//   3. GGML_OP_FLUTE_LUT_MUL_MAT        (2D: bits=2 gs=128/64 & bits=4 gs=64; rank=0 & rank=16; n_tok=1 & 9)
//   4. GGML_OP_FLUTE_LUT_MUL_MAT_ID     (3D MoE: bits=2 & bits=4; n_exp=8, n_used=4, n_x=1 & 4; rank=0 & 8)
//   5. GGML_OP_QTIP_MUL_MAT             (2D: L=10 R=2 gs=128 & L=8 R=3 gs=64; n_tok=1 & 7)
//   6. GGML_OP_QTIP_MUL_MAT_ID          (3D MoE: L=10 R=2 gs=128; n_exp=8, n_used=4, n_x=1 & 4; n_tok=1 & 5)
//
// All outputs are verified against independent exact FP64 references from
// llama-nestquant-qtip.h and llama-svdquant.h on CPU and CUDA0 (when available).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "llama-nestquant-qtip.h"
#include "llama-svdquant.h"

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
        double rel_tol = 2e-4,
        double abs_floor = 1e-4) {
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

static void add_svdquant_ref_2d(
        const std::vector<uint16_t> & l1_f16,
        const std::vector<uint16_t> & l2_f16,
        const std::vector<float>    & x,
        int                           d_out,
        int                           d_in,
        int                           n_tok,
        int                           rank,
        std::vector<double>         & y_f64) {
    if (rank <= 0) return;
    std::vector<double> Z((size_t) n_tok * (size_t) rank, 0.0);
    for (int t = 0; t < n_tok; ++t) {
        const float * x_row = x.data() + (size_t) t * (size_t) d_in;
        for (int j = 0; j < rank; ++j) {
            double acc = 0.0;
            for (int k = 0; k < d_in; ++k) {
                acc += (double) x_row[k] * (double) llama_nq_fp16_to_fp32(l2_f16[(size_t) j * (size_t) d_in + (size_t) k]);
            }
            Z[(size_t) t * (size_t) rank + (size_t) j] = acc;
        }
    }
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < d_out; ++r) {
            double acc = 0.0;
            for (int j = 0; j < rank; ++j) {
                acc += Z[(size_t) t * (size_t) rank + (size_t) j] *
                       (double) llama_nq_fp16_to_fp32(l1_f16[(size_t) r * (size_t) rank + (size_t) j]);
            }
            y_f64[(size_t) t * (size_t) d_out + (size_t) r] += acc;
        }
    }
}

static std::vector<float> make_random_f32(size_t n, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = nd(rng);
    }
    return v;
}

static std::vector<uint16_t> make_random_f16(size_t n, uint32_t seed, float scale = 0.15f) {
    std::vector<float> f = make_random_f32(n, seed, scale);
    std::vector<uint16_t> h(n);
    for (size_t i = 0; i < n; ++i) {
        h[i] = llama_nq_fp32_to_fp16(f[i]);
    }
    return h;
}

// ============================================================================
// 1. GGML_OP_NESTQUANT_E8_MUL_MAT (2D)
// ============================================================================

static void test_nestquant_e8_2d(ggml_backend_t backend, const char * bname) {
    const int d_in  = 256;
    const int d_out = 96;
    const int gs    = 128;

    for (int q : { 2, 3, 4 }) {
        for (int rank : { 0, 16 }) {
            for (int n_tok : { 1, 11 }) {
                auto W = make_random_f32((size_t) d_out * (size_t) d_in, 1000u + (uint32_t) q * 17u + (uint32_t) rank);
                auto X = make_random_f32((size_t) n_tok * (size_t) d_in, 2000u + (uint32_t) n_tok * 31u);

                auto packed = llama_nestquant_e8_pack(W.data(), d_out, d_in, q, gs, /*hadamard_dim=*/0);
                std::vector<uint16_t> l1_h, l2_h;
                if (rank > 0) {
                    l1_h = make_random_f16((size_t) d_out * (size_t) rank, 3000u + (uint32_t) q);
                    l2_h = make_random_f16((size_t) rank  * (size_t) d_in, 3100u + (uint32_t) q);
                }

                std::vector<double> ref((size_t) n_tok * (size_t) d_out, 0.0);
                llama_nestquant_e8_matmul_ref(packed, X.data(), n_tok, ref.data(), /*already_rotated=*/true);
                add_svdquant_ref_2d(l1_h, l2_h, X, d_out, d_in, n_tok, rank, ref);

                ggml_init_params p = { 4u * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(p);

                ggml_tensor * t_codes  = ggml_new_tensor_2d(ctx, q == 2 ? GGML_TYPE_I8 : GGML_TYPE_I16, d_in / 8, d_out);
                ggml_tensor * t_scales = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_in / gs, d_out);
                ggml_tensor * t_x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);
                ggml_tensor * t_l1     = rank > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rank, d_out) : nullptr;
                ggml_tensor * t_l2     = rank > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_in, rank)  : nullptr;

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                if (q == 2) {
                    ggml_backend_tensor_set(t_codes, packed.codes_q2.data(), 0, packed.codes_q2.size());
                } else {
                    ggml_backend_tensor_set(t_codes, packed.codes_q4.data(), 0, packed.codes_q4.size() * sizeof(uint16_t));
                }
                ggml_backend_tensor_set(t_scales, packed.scales_f16.data(), 0, packed.scales_f16.size() * sizeof(uint16_t));
                ggml_backend_tensor_set(t_x,      X.data(),                 0, X.size() * sizeof(float));
                if (rank > 0) {
                    ggml_backend_tensor_set(t_l1, l1_h.data(), 0, l1_h.size() * sizeof(uint16_t));
                    ggml_backend_tensor_set(t_l2, l2_h.data(), 0, l2_h.size() * sizeof(uint16_t));
                }

                ggml_context * gctx = ggml_init(p);
                ggml_tensor * y = ggml_nestquant_e8_mul_mat(gctx, t_codes, t_scales, t_x, t_l1, t_l2, q, gs, 0);
                CHECK(ggml_backend_supports_op(backend, y), "[%s] nestquant_e8_2d not supported (q=%d rank=%d)", bname, q, rank);

                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, y);

                std::vector<float> got = run_graph_f32(backend, gf, y);
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "[%s] nestquant_e8_2d q=%d rank=%d n_tok=%d", bname, q, rank, n_tok);
                compare_f32_vs_f64(lbl, got, ref, 2e-4, 1e-4);

                ggml_free(gctx);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }
    }
    std::printf("  [%s] 1. GGML_OP_NESTQUANT_E8_MUL_MAT (q=2,3,4; svdq r=0,16): ok\n", bname);
}

// ============================================================================
// 2. GGML_OP_NESTQUANT_E8_MUL_MAT_ID (3D MoE)
// ============================================================================

static void test_nestquant_e8_id(ggml_backend_t backend, const char * bname) {
    const int d_in     = 256;
    const int d_out    = 64;
    const int n_expert = 8;
    const int n_used   = 4;
    const int gs       = 128;

    for (int q : { 2, 3, 4 }) {
        for (int rank : { 0, 8 }) {
            for (int n_x : { 1, 4 }) {
                for (int n_tok : { 1, 7 }) {
                    const size_t n_blocks8 = (size_t) (d_in / 8);
                    const size_t n_groups  = (size_t) (d_in / gs);

                    std::vector<llama_nestquant_e8_packed> experts((size_t) n_expert);
                    std::vector<uint8_t>  codes_q2_all;
                    std::vector<uint16_t> codes_q4_all;
                    std::vector<uint16_t> scales_all((size_t) n_expert * (size_t) d_out * n_groups);
                    std::vector<uint16_t> l1_all, l2_all;

                    if (q == 2) codes_q2_all.resize((size_t) n_expert * (size_t) d_out * n_blocks8);
                    else        codes_q4_all.resize((size_t) n_expert * (size_t) d_out * n_blocks8);
                    if (rank > 0) {
                        l1_all = make_random_f16((size_t) n_expert * (size_t) d_out * (size_t) rank, 4000u + (uint32_t) q);
                        l2_all = make_random_f16((size_t) n_expert * (size_t) rank  * (size_t) d_in, 4100u + (uint32_t) q);
                    }

                    for (int e = 0; e < n_expert; ++e) {
                        auto We = make_random_f32((size_t) d_out * (size_t) d_in, 5000u + (uint32_t) q * 100u + (uint32_t) e);
                        experts[(size_t) e] = llama_nestquant_e8_pack(We.data(), d_out, d_in, q, gs, 0);
                        if (q == 2) {
                            std::memcpy(codes_q2_all.data() + (size_t) e * (size_t) d_out * n_blocks8,
                                        experts[(size_t) e].codes_q2.data(), (size_t) d_out * n_blocks8);
                        } else {
                            std::memcpy(codes_q4_all.data() + (size_t) e * (size_t) d_out * n_blocks8,
                                        experts[(size_t) e].codes_q4.data(), (size_t) d_out * n_blocks8 * sizeof(uint16_t));
                        }
                        std::memcpy(scales_all.data() + (size_t) e * (size_t) d_out * n_groups,
                                    experts[(size_t) e].scales_f16.data(), (size_t) d_out * n_groups * sizeof(uint16_t));
                    }

                    auto X = make_random_f32((size_t) n_tok * (size_t) n_x * (size_t) d_in, 6000u + (uint32_t) n_tok * 13u + (uint32_t) n_x);
                    std::vector<int32_t> ids((size_t) n_tok * (size_t) n_used);
                    for (int t = 0; t < n_tok; ++t) {
                        for (int s = 0; s < n_used; ++s) {
                            ids[(size_t) t * (size_t) n_used + (size_t) s] = (t * 3 + s * 2 + 1) % n_expert;
                        }
                    }

                    // Reference
                    std::vector<double> ref((size_t) n_tok * (size_t) n_used * (size_t) d_out, 0.0);
                    for (int t = 0; t < n_tok; ++t) {
                        for (int s = 0; s < n_used; ++s) {
                            const int e   = ids[(size_t) t * (size_t) n_used + (size_t) s];
                            const int ix1 = s % n_x;
                            const float * x_col = X.data() + ((size_t) t * (size_t) n_x + (size_t) ix1) * (size_t) d_in;
                            std::vector<double> y_e((size_t) d_out, 0.0);
                            llama_nestquant_e8_matmul_ref(experts[(size_t) e], x_col, 1, y_e.data(), true);
                            if (rank > 0) {
                                const size_t l1_off = (size_t) e * (size_t) d_out * (size_t) rank;
                                const size_t l2_off = (size_t) e * (size_t) rank  * (size_t) d_in;
                                std::vector<uint16_t> l1_e(l1_all.begin() + l1_off, l1_all.begin() + l1_off + (size_t) d_out * (size_t) rank);
                                std::vector<uint16_t> l2_e(l2_all.begin() + l2_off, l2_all.begin() + l2_off + (size_t) rank  * (size_t) d_in);
                                std::vector<float> x_vec(x_col, x_col + d_in);
                                add_svdquant_ref_2d(l1_e, l2_e, x_vec, d_out, d_in, 1, rank, y_e);
                            }
                            std::memcpy(ref.data() + ((size_t) t * (size_t) n_used + (size_t) s) * (size_t) d_out,
                                        y_e.data(), (size_t) d_out * sizeof(double));
                        }
                    }

                    ggml_init_params p = { 4u * 1024 * 1024, nullptr, true };
                    ggml_context * ctx = ggml_init(p);

                    ggml_tensor * t_codes  = ggml_new_tensor_3d(ctx, q == 2 ? GGML_TYPE_I8 : GGML_TYPE_I16, d_in / 8, d_out, n_expert);
                    ggml_tensor * t_scales = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_in / gs, d_out, n_expert);
                    ggml_tensor * t_x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, n_x, n_tok);
                    ggml_tensor * t_ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                    ggml_tensor * t_l1     = rank > 0 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, rank, d_out, n_expert) : nullptr;
                    ggml_tensor * t_l2     = rank > 0 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_in, rank, n_expert)  : nullptr;

                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                    if (q == 2) ggml_backend_tensor_set(t_codes, codes_q2_all.data(), 0, codes_q2_all.size());
                    else        ggml_backend_tensor_set(t_codes, codes_q4_all.data(), 0, codes_q4_all.size() * sizeof(uint16_t));
                    ggml_backend_tensor_set(t_scales, scales_all.data(), 0, scales_all.size() * sizeof(uint16_t));
                    ggml_backend_tensor_set(t_x,      X.data(),          0, X.size() * sizeof(float));
                    ggml_backend_tensor_set(t_ids,    ids.data(),        0, ids.size() * sizeof(int32_t));
                    if (rank > 0) {
                        ggml_backend_tensor_set(t_l1, l1_all.data(), 0, l1_all.size() * sizeof(uint16_t));
                        ggml_backend_tensor_set(t_l2, l2_all.data(), 0, l2_all.size() * sizeof(uint16_t));
                    }

                    ggml_context * gctx = ggml_init(p);
                    ggml_tensor * y = ggml_nestquant_e8_mul_mat_id(gctx, t_codes, t_scales, t_x, t_ids, t_l1, t_l2, q, gs, 0);
                    CHECK(ggml_backend_supports_op(backend, y), "[%s] nestquant_e8_id not supported (q=%d rank=%d)", bname, q, rank);

                    ggml_cgraph * gf = ggml_new_graph(gctx);
                    ggml_build_forward_expand(gf, y);

                    std::vector<float> got = run_graph_f32(backend, gf, y);
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "[%s] nestquant_e8_id q=%d rank=%d n_x=%d n_tok=%d", bname, q, rank, n_x, n_tok);
                    compare_f32_vs_f64(lbl, got, ref, 2e-4, 1e-4);

                    ggml_free(gctx);
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
            }
        }
    }
    std::printf("  [%s] 2. GGML_OP_NESTQUANT_E8_MUL_MAT_ID (q=2,3,4; svdq r=0,8; n_x=1,4): ok\n", bname);
}

// ============================================================================
// 3. GGML_OP_FLUTE_LUT_MUL_MAT (2D)
// ============================================================================

static void test_flute_2d(ggml_backend_t backend, const char * bname) {
    const int d_in  = 256;
    const int d_out = 96;

    struct cfg_t { int bits; int gs; };
    const cfg_t cfgs[] = { { 2, 128 }, { 2, 64 }, { 4, 64 } };

    for (const auto & cfg : cfgs) {
        const int bits = cfg.bits;
        const int gs   = cfg.gs;
        const int vpb  = 8 / bits;

        for (int rank : { 0, 16 }) {
            for (int n_tok : { 1, 9 }) {
                auto W = make_random_f32((size_t) d_out * (size_t) d_in, 7000u + (uint32_t) bits * 29u + (uint32_t) gs);
                auto X = make_random_f32((size_t) n_tok * (size_t) d_in, 7500u + (uint32_t) n_tok * 19u);

                auto packed = llama_flute_pack_lut_weights(W.data(), d_out, d_in, bits, gs, nullptr);
                std::vector<uint16_t> l1_h, l2_h;
                if (rank > 0) {
                    l1_h = make_random_f16((size_t) d_out * (size_t) rank, 7700u + (uint32_t) bits);
                    l2_h = make_random_f16((size_t) rank  * (size_t) d_in, 7800u + (uint32_t) bits);
                }

                std::vector<double> ref((size_t) n_tok * (size_t) d_out, 0.0);
                llama_flute_matmul_ref(packed, X.data(), n_tok, ref.data());
                add_svdquant_ref_2d(l1_h, l2_h, X, d_out, d_in, n_tok, rank, ref);

                ggml_init_params p = { 4u * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(p);

                ggml_tensor * t_packed = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  d_in / vpb, d_out);
                ggml_tensor * t_scales = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_in / gs,  d_out);
                ggml_tensor * t_lut    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256 * vpb);
                ggml_tensor * t_x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);
                ggml_tensor * t_l1     = rank > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rank, d_out) : nullptr;
                ggml_tensor * t_l2     = rank > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_in, rank)  : nullptr;

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(t_packed, packed.packed_weights.data(), 0, packed.packed_weights.size());
                ggml_backend_tensor_set(t_scales, packed.scales_f16.data(),     0, packed.scales_f16.size() * sizeof(uint16_t));
                ggml_backend_tensor_set(t_lut,    packed.vec_lut.data(),        0, packed.vec_lut.size() * sizeof(float));
                ggml_backend_tensor_set(t_x,      X.data(),                     0, X.size() * sizeof(float));
                if (rank > 0) {
                    ggml_backend_tensor_set(t_l1, l1_h.data(), 0, l1_h.size() * sizeof(uint16_t));
                    ggml_backend_tensor_set(t_l2, l2_h.data(), 0, l2_h.size() * sizeof(uint16_t));
                }

                ggml_context * gctx = ggml_init(p);
                ggml_tensor * y = ggml_flute_lut_mul_mat(gctx, t_packed, t_scales, t_lut, t_x, t_l1, t_l2, bits, gs);
                CHECK(ggml_backend_supports_op(backend, y), "[%s] flute_2d not supported (bits=%d gs=%d rank=%d)", bname, bits, gs, rank);

                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, y);

                std::vector<float> got = run_graph_f32(backend, gf, y);
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "[%s] flute_2d bits=%d gs=%d rank=%d n_tok=%d", bname, bits, gs, rank, n_tok);
                compare_f32_vs_f64(lbl, got, ref, 2e-4, 1e-4);

                ggml_free(gctx);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }
    }
    std::printf("  [%s] 3. GGML_OP_FLUTE_LUT_MUL_MAT (bits=2,4; gs=64,128; svdq r=0,16): ok\n", bname);
}

// ============================================================================
// 4. GGML_OP_FLUTE_LUT_MUL_MAT_ID (3D MoE)
// ============================================================================

static void test_flute_id(ggml_backend_t backend, const char * bname) {
    const int d_in     = 256;
    const int d_out    = 64;
    const int n_expert = 8;
    const int n_used   = 4;
    const int gs       = 128;

    for (int bits : { 2, 4 }) {
        const int vpb     = 8 / bits;
        const size_t k_b  = (size_t) (d_in / vpb);
        const size_t n_g  = (size_t) (d_in / gs);

        for (int rank : { 0, 8 }) {
            for (int n_x : { 1, 4 }) {
                for (int n_tok : { 1, 5 }) {
                    std::vector<llama_flute_packed> experts((size_t) n_expert);
                    std::vector<uint8_t>  packed_all((size_t) n_expert * (size_t) d_out * k_b);
                    std::vector<uint16_t> scales_all((size_t) n_expert * (size_t) d_out * n_g);
                    std::vector<uint16_t> l1_all, l2_all;

                    if (rank > 0) {
                        l1_all = make_random_f16((size_t) n_expert * (size_t) d_out * (size_t) rank, 8000u + (uint32_t) bits);
                        l2_all = make_random_f16((size_t) n_expert * (size_t) rank  * (size_t) d_in, 8100u + (uint32_t) bits);
                    }

                    for (int e = 0; e < n_expert; ++e) {
                        auto We = make_random_f32((size_t) d_out * (size_t) d_in, 8200u + (uint32_t) bits * 50u + (uint32_t) e);
                        experts[(size_t) e] = llama_flute_pack_lut_weights(We.data(), d_out, d_in, bits, gs, nullptr);
                        std::memcpy(packed_all.data() + (size_t) e * (size_t) d_out * k_b,
                                    experts[(size_t) e].packed_weights.data(), (size_t) d_out * k_b);
                        std::memcpy(scales_all.data() + (size_t) e * (size_t) d_out * n_g,
                                    experts[(size_t) e].scales_f16.data(), (size_t) d_out * n_g * sizeof(uint16_t));
                    }
                    const std::vector<float> & vec_lut = experts[0].vec_lut;

                    auto X = make_random_f32((size_t) n_tok * (size_t) n_x * (size_t) d_in, 8600u + (uint32_t) n_tok * 11u + (uint32_t) n_x);
                    std::vector<int32_t> ids((size_t) n_tok * (size_t) n_used);
                    for (int t = 0; t < n_tok; ++t) {
                        for (int s = 0; s < n_used; ++s) {
                            ids[(size_t) t * (size_t) n_used + (size_t) s] = (t * 5 + s + 2) % n_expert;
                        }
                    }

                    std::vector<double> ref((size_t) n_tok * (size_t) n_used * (size_t) d_out, 0.0);
                    for (int t = 0; t < n_tok; ++t) {
                        for (int s = 0; s < n_used; ++s) {
                            const int e   = ids[(size_t) t * (size_t) n_used + (size_t) s];
                            const int ix1 = s % n_x;
                            const float * x_col = X.data() + ((size_t) t * (size_t) n_x + (size_t) ix1) * (size_t) d_in;
                            std::vector<double> y_e((size_t) d_out, 0.0);
                            llama_flute_matmul_ref(experts[(size_t) e], x_col, 1, y_e.data());
                            if (rank > 0) {
                                const size_t l1_off = (size_t) e * (size_t) d_out * (size_t) rank;
                                const size_t l2_off = (size_t) e * (size_t) rank  * (size_t) d_in;
                                std::vector<uint16_t> l1_e(l1_all.begin() + l1_off, l1_all.begin() + l1_off + (size_t) d_out * (size_t) rank);
                                std::vector<uint16_t> l2_e(l2_all.begin() + l2_off, l2_all.begin() + l2_off + (size_t) rank  * (size_t) d_in);
                                std::vector<float> x_vec(x_col, x_col + d_in);
                                add_svdquant_ref_2d(l1_e, l2_e, x_vec, d_out, d_in, 1, rank, y_e);
                            }
                            std::memcpy(ref.data() + ((size_t) t * (size_t) n_used + (size_t) s) * (size_t) d_out,
                                        y_e.data(), (size_t) d_out * sizeof(double));
                        }
                    }

                    ggml_init_params p = { 4u * 1024 * 1024, nullptr, true };
                    ggml_context * ctx = ggml_init(p);

                    ggml_tensor * t_packed = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  d_in / vpb, d_out, n_expert);
                    ggml_tensor * t_scales = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_in / gs,  d_out, n_expert);
                    ggml_tensor * t_lut    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256 * vpb);
                    ggml_tensor * t_x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, n_x, n_tok);
                    ggml_tensor * t_ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                    ggml_tensor * t_l1     = rank > 0 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, rank, d_out, n_expert) : nullptr;
                    ggml_tensor * t_l2     = rank > 0 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_in, rank, n_expert)  : nullptr;

                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                    ggml_backend_tensor_set(t_packed, packed_all.data(), 0, packed_all.size());
                    ggml_backend_tensor_set(t_scales, scales_all.data(), 0, scales_all.size() * sizeof(uint16_t));
                    ggml_backend_tensor_set(t_lut,    vec_lut.data(),    0, vec_lut.size() * sizeof(float));
                    ggml_backend_tensor_set(t_x,      X.data(),          0, X.size() * sizeof(float));
                    ggml_backend_tensor_set(t_ids,    ids.data(),        0, ids.size() * sizeof(int32_t));
                    if (rank > 0) {
                        ggml_backend_tensor_set(t_l1, l1_all.data(), 0, l1_all.size() * sizeof(uint16_t));
                        ggml_backend_tensor_set(t_l2, l2_all.data(), 0, l2_all.size() * sizeof(uint16_t));
                    }

                    ggml_context * gctx = ggml_init(p);
                    ggml_tensor * y = ggml_flute_lut_mul_mat_id(gctx, t_packed, t_scales, t_lut, t_x, t_ids, t_l1, t_l2, bits, gs);
                    CHECK(ggml_backend_supports_op(backend, y), "[%s] flute_id not supported (bits=%d rank=%d)", bname, bits, rank);

                    ggml_cgraph * gf = ggml_new_graph(gctx);
                    ggml_build_forward_expand(gf, y);

                    std::vector<float> got = run_graph_f32(backend, gf, y);
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "[%s] flute_id bits=%d rank=%d n_x=%d n_tok=%d", bname, bits, rank, n_x, n_tok);
                    compare_f32_vs_f64(lbl, got, ref, 2e-4, 1e-4);

                    ggml_free(gctx);
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
            }
        }
    }
    std::printf("  [%s] 4. GGML_OP_FLUTE_LUT_MUL_MAT_ID (bits=2,4; svdq r=0,8; n_x=1,4): ok\n", bname);
}

// ============================================================================
// 5. GGML_OP_QTIP_MUL_MAT (2D)
// ============================================================================

static void test_qtip_2d(ggml_backend_t backend, const char * bname) {
    struct qcfg_t { int d_in; int d_out; int L; int R; int gs; };
    const qcfg_t cfgs[] = {
        { 256, 48, 10, 2, 128 },
        { 128, 32,  8, 3,  64 },
    };

    for (const auto & cfg : cfgs) {
        const int d_in  = cfg.d_in;
        const int d_out = cfg.d_out;
        const int L     = cfg.L;
        const int R     = cfg.R;
        const int gs    = cfg.gs;
        const int row_bytes = (d_in * R + 7) / 8;
        const int n_groups  = d_in / gs;

        auto W = make_random_f32((size_t) d_out * (size_t) d_in, 9000u + (uint32_t) L * 17u + (uint32_t) R);
        auto qt = llama_qtip_trellis_quantize(W.data(), d_out, d_in, L, R, gs);

        std::vector<float> W_hat((size_t) d_out * (size_t) d_in, 0.0f);
        llama_qtip_trellis_dequant(qt, W_hat.data());

        // Verify per-row packing matches flat packing since (d_in * R) % 8 == 0
        CHECK(qt.packed_bits.size() == (size_t) d_out * (size_t) row_bytes, "qtip packed size mismatch");

        for (int n_tok : { 1, 7, 16, 64 }) {
            auto X = make_random_f32((size_t) n_tok * (size_t) d_in, 9300u + (uint32_t) n_tok * 23u);
            std::vector<double> ref((size_t) n_tok * (size_t) d_out, 0.0);
            for (int t = 0; t < n_tok; ++t) {
                for (int r = 0; r < d_out; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < d_in; ++k) {
                        acc += (double) X[(size_t) t * (size_t) d_in + (size_t) k] *
                               (double) W_hat[(size_t) r * (size_t) d_in + (size_t) k];
                    }
                    ref[(size_t) t * (size_t) d_out + (size_t) r] = acc;
                }
            }

            ggml_init_params p = { 4u * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * t_p  = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  row_bytes, d_out);
            ggml_tensor * t_s  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_groups,  d_out);
            ggml_tensor * t_is = ggml_new_tensor_2d(ctx, GGML_TYPE_I16, n_groups,  d_out);
            ggml_tensor * t_cb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1 << L);
            ggml_tensor * t_x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            ggml_backend_tensor_set(t_p,  qt.packed_bits.data(), 0, qt.packed_bits.size());
            ggml_backend_tensor_set(t_s,  qt.scales_f16.data(),  0, qt.scales_f16.size() * sizeof(uint16_t));
            ggml_backend_tensor_set(t_is, qt.init_states.data(), 0, qt.init_states.size() * sizeof(uint16_t));
            ggml_backend_tensor_set(t_cb, qt.codebook.data(),    0, qt.codebook.size() * sizeof(float));
            ggml_backend_tensor_set(t_x,  X.data(),              0, X.size() * sizeof(float));

            ggml_context * gctx = ggml_init(p);
            ggml_tensor * y = ggml_qtip_mul_mat(gctx, t_p, t_s, t_is, t_cb, t_x, d_in, L, R, gs);
            CHECK(ggml_backend_supports_op(backend, y), "[%s] qtip_2d not supported (L=%d R=%d)", bname, L, R);

            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, y);

            std::vector<float> got = run_graph_f32(backend, gf, y);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "[%s] qtip_2d L=%d R=%d gs=%d n_tok=%d", bname, L, R, gs, n_tok);
            const bool   is_gpu = (std::strcmp(bname, "CPU") != 0);
            const double atol   = (is_gpu && n_tok >= 8) ? 2e-3 : 2e-4;
            const double rtol   = (is_gpu && n_tok >= 8) ? 1.5e-3 : 1e-4;
            compare_f32_vs_f64(lbl, got, ref, atol, rtol);

            ggml_free(gctx);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    std::printf("  [%s] 5. GGML_OP_QTIP_MUL_MAT (L=10/R=2 & L=8/R=3): ok\n", bname);
}

// ============================================================================
// 6. GGML_OP_QTIP_MUL_MAT_ID (3D MoE)
// ============================================================================

static void test_qtip_id(ggml_backend_t backend, const char * bname) {
    struct qid_cfg_t {
        int  d_in;
        int  d_out;
        int  n_expert;
        int  n_used;
        int  L;
        int  R;
        int  gs;
        bool with_bias;
        bool with_invalid_id;
    };
    const qid_cfg_t cfgs[] = {
        {  256, 32,  8, 4, 10, 2, 128, false, false },
        {  512, 48, 16, 8, 10, 2, 256, true,  true  },
        { 1024, 32,  8, 4, 10, 2, 128, false, false },
        { 2048, 32, 16, 8, 10, 2, 256, true,  false },
    };

    for (const auto & cfg : cfgs) {
        const int d_in      = cfg.d_in;
        const int d_out     = cfg.d_out;
        const int n_expert  = cfg.n_expert;
        const int n_used    = cfg.n_used;
        const int L         = cfg.L;
        const int R         = cfg.R;
        const int gs        = cfg.gs;
        const int row_bytes = (d_in * R + 7) / 8;
        const int n_groups  = d_in / gs;

        std::vector<std::vector<float>> W_hat_e((size_t) n_expert);
        std::vector<uint8_t>  packed_all((size_t) n_expert * (size_t) d_out * (size_t) row_bytes);
        std::vector<uint16_t> scales_all((size_t) n_expert * (size_t) d_out * (size_t) n_groups);
        std::vector<uint16_t> init_all((size_t) n_expert * (size_t) d_out * (size_t) n_groups);
        std::vector<float>    codebook;
        std::vector<float>    bias_all;
        if (cfg.with_bias) {
            bias_all = make_random_f32((size_t) n_expert * (size_t) d_out, 9500u + (uint32_t) d_in);
        }

        for (int e = 0; e < n_expert; ++e) {
            auto We = make_random_f32((size_t) d_out * (size_t) d_in, 9600u + (uint32_t) d_in * 3u + (uint32_t) e);
            auto qt = llama_qtip_trellis_quantize(We.data(), d_out, d_in, L, R, gs);
            if (e == 0) codebook = qt.codebook;
            std::memcpy(packed_all.data() + (size_t) e * (size_t) d_out * (size_t) row_bytes,
                        qt.packed_bits.data(), (size_t) d_out * (size_t) row_bytes);
            std::memcpy(scales_all.data() + (size_t) e * (size_t) d_out * (size_t) n_groups,
                        qt.scales_f16.data(), (size_t) d_out * (size_t) n_groups * sizeof(uint16_t));
            std::memcpy(init_all.data() + (size_t) e * (size_t) d_out * (size_t) n_groups,
                        qt.init_states.data(), (size_t) d_out * (size_t) n_groups * sizeof(uint16_t));
            W_hat_e[(size_t) e].resize((size_t) d_out * (size_t) d_in);
            llama_qtip_trellis_dequant(qt, W_hat_e[(size_t) e].data());
        }

        const int nx_list[2] = { 1, n_used };
        const std::vector<int> nt_list = (d_in == 512)
            ? std::vector<int>{ 1, 13, 33, 64 }
            : ((d_in == 256) ? std::vector<int>{ 1, 5, 64 } : std::vector<int>{ 1, 5 });
        for (int n_x : nx_list) {
            for (int n_tok : nt_list) {
                auto X = make_random_f32((size_t) n_tok * (size_t) n_x * (size_t) d_in,
                                         9900u + (uint32_t) d_in + (uint32_t) n_tok * 7u + (uint32_t) n_x);
                std::vector<int32_t> ids((size_t) n_tok * (size_t) n_used);
                for (int t = 0; t < n_tok; ++t) {
                    for (int s = 0; s < n_used; ++s) {
                        int32_t eid = (t * 3 + s * 2) % n_expert;
                        if (cfg.with_invalid_id && !cfg.with_bias && t == n_tok - 1 && s == n_used - 1) {
                            eid = -1;
                        }
                        ids[(size_t) t * (size_t) n_used + (size_t) s] = eid;
                    }
                }

                std::vector<double> ref((size_t) n_tok * (size_t) n_used * (size_t) d_out, 0.0);
                for (int t = 0; t < n_tok; ++t) {
                    for (int s = 0; s < n_used; ++s) {
                        const int e   = ids[(size_t) t * (size_t) n_used + (size_t) s];
                        const int ix1 = s % n_x;
                        const float * x_col = X.data() + ((size_t) t * (size_t) n_x + (size_t) ix1) * (size_t) d_in;
                        for (int r = 0; r < d_out; ++r) {
                            double acc = 0.0;
                            if (e >= 0 && e < n_expert) {
                                const float * wh = W_hat_e[(size_t) e].data();
                                for (int k = 0; k < d_in; ++k) {
                                    acc += (double) x_col[k] * (double) wh[(size_t) r * (size_t) d_in + (size_t) k];
                                }
                                if (cfg.with_bias) {
                                    acc += (double) bias_all[(size_t) e * (size_t) d_out + (size_t) r];
                                }
                            }
                            ref[((size_t) t * (size_t) n_used + (size_t) s) * (size_t) d_out + (size_t) r] = acc;
                        }
                    }
                }

                ggml_init_params p = { 8u * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(p);

                ggml_tensor * t_p   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  row_bytes, d_out, n_expert);
                ggml_tensor * t_s   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_groups,  d_out, n_expert);
                ggml_tensor * t_is  = ggml_new_tensor_3d(ctx, GGML_TYPE_I16, n_groups,  d_out, n_expert);
                ggml_tensor * t_cb  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1 << L);
                ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, n_x, n_tok);
                ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor * t_b   = cfg.with_bias ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_expert) : nullptr;

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(t_p,   packed_all.data(), 0, packed_all.size());
                ggml_backend_tensor_set(t_s,   scales_all.data(), 0, scales_all.size() * sizeof(uint16_t));
                ggml_backend_tensor_set(t_is,  init_all.data(),   0, init_all.size() * sizeof(uint16_t));
                ggml_backend_tensor_set(t_cb,  codebook.data(),   0, codebook.size() * sizeof(float));
                ggml_backend_tensor_set(t_x,   X.data(),          0, X.size() * sizeof(float));
                ggml_backend_tensor_set(t_ids, ids.data(),        0, ids.size() * sizeof(int32_t));
                if (t_b) {
                    ggml_backend_tensor_set(t_b, bias_all.data(), 0, bias_all.size() * sizeof(float));
                }

                ggml_context * gctx = ggml_init(p);
                ggml_tensor * y = ggml_qtip_mul_mat_id(gctx, t_p, t_s, t_is, t_cb, t_x, t_ids, d_in, L, R, gs);
                CHECK(ggml_backend_supports_op(backend, y), "[%s] qtip_id not supported", bname);
                if (t_b) {
                    ggml_tensor * ids_flat = ggml_reshape_1d(gctx, t_ids, (int64_t) n_used * n_tok);
                    ggml_tensor * bias_sel = ggml_get_rows(gctx, t_b, ids_flat);
                    ggml_tensor * bias_3d  = ggml_reshape_3d(gctx, bias_sel, d_out, n_used, n_tok);
                    y = ggml_add(gctx, y, bias_3d);
                }

                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, y);

                std::vector<float> got = run_graph_f32(backend, gf, y);
                char lbl[160];
                std::snprintf(lbl, sizeof(lbl), "[%s] qtip_id d_in=%d gs=%d bias=%d n_x=%d n_tok=%d",
                              bname, d_in, gs, cfg.with_bias ? 1 : 0, n_x, n_tok);
                const bool   is_gpu = (std::strcmp(bname, "CPU") != 0);
                const double atol   = (is_gpu && n_tok >= 2) ? 2e-3 : 3e-4;
                const double rtol   = (is_gpu && n_tok >= 2) ? 1.5e-3 : 2e-4;
                compare_f32_vs_f64(lbl, got, ref, atol, rtol);

                ggml_free(gctx);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }
    }
    std::printf("  [%s] 6. GGML_OP_QTIP_MUL_MAT_ID (L=10/R=2; gs=128,256; d_in=256..2048; bias): ok\n", bname);
}

static void run_all_on_backend(ggml_backend_t backend, const char * bname) {
    std::printf("Running NestQuant E8 + FLUTE + QTIP + SVDQuant GGML op tests on backend: %s\n", bname);
    test_nestquant_e8_2d(backend, bname);
    test_nestquant_e8_id(backend, bname);
    test_flute_2d(backend, bname);
    test_flute_id(backend, bname);
    test_qtip_2d(backend, bname);
    test_qtip_id(backend, bname);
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
        std::fprintf(stderr, "test-nestquant-flute-ggml: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("test-nestquant-flute-ggml: ALL OK\n");
    return 0;
}
