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
    const cfg_t cfgs[] = { { 2, 128 }, { 2, 64 }, { 4, 64 }, { 6, 128 }, { 6, 64 }, { 8, 128 }, { 8, 64 } };

    const bool is_kiln = (std::strncmp(bname, "KILN", 4) == 0);
    for (const auto & cfg : cfgs) {
        const int bits      = cfg.bits;
        if (is_kiln && bits != 2 && bits != 4) {
            continue; // KILN implements 2-bit and 4-bit FLUTE kernels only
        }
        const int gs        = cfg.gs;
        const int k_bytes   = llama_flute_row_bytes(d_in, bits);
        const int lut_elems = (int) llama_flute_lut_elems(bits);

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

                ggml_tensor * t_packed = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  k_bytes,   d_out);
                ggml_tensor * t_scales = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_in / gs, d_out);
                ggml_tensor * t_lut    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, lut_elems);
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
                // KILN 4-bit FLUTE WMMA (n_tok >= 8) converts inputs to FP16 (~2^-11 rounding).
                const bool   use_wmma_tol = (is_kiln && bits == 4 && n_tok >= 8);
                const double rtol         = use_wmma_tol ? 2e-3 : 2e-4;
                const double atol         = use_wmma_tol ? 1.5e-3 : 1e-4;
                compare_f32_vs_f64(lbl, got, ref, rtol, atol);

                ggml_free(gctx);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }
    }
    std::printf("  [%s] 3. GGML_OP_FLUTE_LUT_MUL_MAT (bits=2,4,6,8; gs=64,128; svdq r=0,16): ok\n", bname);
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

    const bool is_kiln = (std::strncmp(bname, "KILN", 4) == 0);
    for (int bits : { 2, 4, 6, 8 }) {
        if (is_kiln && bits != 2 && bits != 4) {
            continue; // KILN implements 2-bit and 4-bit FLUTE kernels only
        }
        const size_t k_b       = (size_t) llama_flute_row_bytes(d_in, bits);
        const int    lut_elems = (int) llama_flute_lut_elems(bits);
        const size_t n_g       = (size_t) (d_in / gs);

        for (int rank : { 0, 8 }) {
            for (int n_x : { 1, 4 }) {
                for (int n_tok : { 1, 5, 16 }) {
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

                    ggml_tensor * t_packed = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  (int64_t) k_b, d_out, n_expert);
                    ggml_tensor * t_scales = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_in / gs,     d_out, n_expert);
                    ggml_tensor * t_lut    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, lut_elems);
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
                    // GPU prefill paths (Metal 4 NAX tensor cores for n_tok >= 4 and CUDA/HIP FP16 BLAS GEMM)
                    // evaluate matmul in FP16 (~2^-11 relative rounding); keep strict F32 tolerance on CPU & decode.
                    const bool   is_gpu = (std::strcmp(bname, "CPU") != 0);
                    const double rtol   = (is_gpu && n_tok >= 4) ? 2e-3 : 2e-4;
                    const double atol   = (is_gpu && n_tok >= 4) ? 1e-3 : 1e-4;
                    compare_f32_vs_f64(lbl, got, ref, rtol, atol);

                    ggml_free(gctx);
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
            }
        }
    }
    std::printf("  [%s] 4. GGML_OP_FLUTE_LUT_MUL_MAT_ID (bits=2,4,6,8; svdq r=0,8; n_x=1,4; n_tok=1,5,16): ok\n", bname);
}

// ============================================================================
// 5. GGML_OP_QTIP_MUL_MAT (2D)
// ============================================================================

static void test_qtip_2d(ggml_backend_t backend, const char * bname) {
    struct qcfg_t { int d_in; int d_out; int L; int R; int gs; };
    const qcfg_t cfgs[] = {
        {  256,  48, 10, 2, 128 },
        { 1024, 128, 10, 2, 256 },
        {  256,  48, 10, 4, 128 },
        { 256, 48, 10, 6, 128 },
        { 128, 32,  8, 6,  64 },
        { 256, 48, 10, 8, 128 },
        { 128, 32,  8, 8,  64 },
        { 128, 32,  8, 3,  64 },
    };

    const bool is_kiln = (std::strncmp(bname, "KILN", 4) == 0);
    for (const auto & cfg : cfgs) {
        const int d_in  = cfg.d_in;
        const int d_out = cfg.d_out;
        const int L     = cfg.L;
        const int R     = cfg.R;
        const int gs    = cfg.gs;
        if (is_kiln && (R != 2 && R != 4)) {
            continue; // KILN implements R=2 and R=4 QTIP kernels only
        }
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
            const bool   is_gpu       = (std::strcmp(bname, "CPU") != 0);
            const bool   use_wmma_tol = (is_gpu && n_tok >= 8) || (is_kiln && R == 2 && n_tok >= 4);
            const double atol         = use_wmma_tol ? 2e-3 : 2e-4;
            const double rtol         = use_wmma_tol ? 1.5e-3 : 1e-4;
            compare_f32_vs_f64(lbl, got, ref, atol, rtol);

            ggml_free(gctx);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    std::printf("  [%s] 5. GGML_OP_QTIP_MUL_MAT (L=10/R=2,4,6,8 & L=8/R=3,6,8): ok\n", bname);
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
        {  256, 32,  8, 4, 10, 6, 128, true,  true  },
        {  256, 32,  8, 4, 10, 8, 128, true,  true  },
        { 1024, 32,  8, 4, 10, 2, 128, false, false },
        { 2048, 32, 16, 8, 10, 2, 256, true,  false },
    };

    const bool is_kiln = (std::strncmp(bname, "KILN", 4) == 0);
    for (const auto & cfg : cfgs) {
        const int d_in      = cfg.d_in;
        const int d_out     = cfg.d_out;
        const int n_expert  = cfg.n_expert;
        const int n_used    = cfg.n_used;
        const int L         = cfg.L;
        const int R         = cfg.R;
        const int gs        = cfg.gs;
        if (is_kiln && (R != 2 && R != 4)) {
            continue; // KILN implements R=2 and R=4 QTIP kernels only
        }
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
    std::printf("  [%s] 6. GGML_OP_QTIP_MUL_MAT_ID (L=10/R=2,6,8; gs=128,256; d_in=256..2048; bias): ok\n", bname);
}

// ============================================================================
// 7. Qwen4Exp HC Mix BF16 Fusion Buffer-Aliasing Regression Test
//    Exercises w_down(BF16)->scale->silu -> w_up(BF16)->sigmoid->mul(xn)->reshape->dsv4_moe_wsum
//    under ggml_gallocr where `wsum` (dst) reuses `lo`'s freed buffer slot.
// ============================================================================

static void test_q4x_hc_up_aliasing(ggml_backend_t backend, const char * bname) {
    const int n_embd = 512;
    const int hc     = 4;
    const int k_mid  = 128;
    const int hc_dim = n_embd * hc;

    auto make_bf16 = [](const std::vector<float> & src) {
        std::vector<ggml_bf16_t> out(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            out[i] = ggml_fp32_to_bf16(src[i]);
        }
        return out;
    };

    auto w_down_f32 = make_random_f32((size_t) k_mid * (size_t) hc_dim, 17101u);
    auto w_up_f32   = make_random_f32((size_t) hc_dim * (size_t) k_mid, 17102u);
    auto w_down_bf  = make_bf16(w_down_f32);
    auto w_up_bf    = make_bf16(w_up_f32);
    // Use exact BF16-rounded values for the FP64 reference.
    for (size_t i = 0; i < w_down_f32.size(); ++i) {
        w_down_f32[i] = ggml_bf16_to_fp32(w_down_bf[i]);
    }
    for (size_t i = 0; i < w_up_f32.size(); ++i) {
        w_up_f32[i] = ggml_bf16_to_fp32(w_up_bf[i]);
    }

    for (int nt : { 1, 2, 4, 8 }) {
        auto xn_f32 = make_random_f32((size_t) hc_dim * (size_t) nt, 17200u + (uint32_t) nt);
        std::vector<float> w_mean_f32((size_t) hc * (size_t) nt, 1.0f / (float) hc);

        // Exact FP64 reference:
        //   lo   = silu((w_down @ xn) / hc)
        //   gate = sigmoid(w_up @ lo)
        //   out  = mean_c(xn_c * gate_c)
        std::vector<double> lo_ref((size_t) k_mid * (size_t) nt, 0.0);
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < k_mid; ++r) {
                double acc = 0.0;
                for (int k = 0; k < hc_dim; ++k) {
                    acc += (double) w_down_f32[(size_t) r * (size_t) hc_dim + (size_t) k] *
                           (double) xn_f32[(size_t) t * (size_t) hc_dim + (size_t) k];
                }
                const double v = acc / (double) hc;
                lo_ref[(size_t) t * (size_t) k_mid + (size_t) r] = v / (1.0 + std::exp(-v));
            }
        }
        std::vector<double> out_ref((size_t) n_embd * (size_t) nt, 0.0);
        for (int t = 0; t < nt; ++t) {
            for (int e = 0; e < n_embd; ++e) {
                double sum = 0.0;
                for (int c = 0; c < hc; ++c) {
                    const int row = c * n_embd + e;
                    double dot = 0.0;
                    for (int k = 0; k < k_mid; ++k) {
                        dot += (double) w_up_f32[(size_t) row * (size_t) k_mid + (size_t) k] *
                               lo_ref[(size_t) t * (size_t) k_mid + (size_t) k];
                    }
                    const double g  = 1.0 / (1.0 + std::exp(-dot));
                    const double xv = (double) xn_f32[(size_t) t * (size_t) hc_dim + (size_t) row];
                    sum += (xv * g) / (double) hc;
                }
                out_ref[(size_t) t * (size_t) n_embd + (size_t) e] = sum;
            }
        }

        ggml_init_params p = { 8u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * t_wd = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, hc_dim, k_mid);
        ggml_tensor * t_wu = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k_mid,  hc_dim);
        ggml_tensor * t_xn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  hc_dim, nt);
        ggml_tensor * t_wm = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,  1, hc, nt);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_wd, w_down_bf.data(),  0, w_down_bf.size()  * sizeof(ggml_bf16_t));
        ggml_backend_tensor_set(t_wu, w_up_bf.data(),    0, w_up_bf.size()    * sizeof(ggml_bf16_t));
        ggml_backend_tensor_set(t_xn, xn_f32.data(),     0, xn_f32.size()     * sizeof(float));
        ggml_backend_tensor_set(t_wm, w_mean_f32.data(), 0, w_mean_f32.size() * sizeof(float));

        ggml_context * gctx = ggml_init(p);
        ggml_cgraph  * gf   = ggml_new_graph(gctx);

        // Match src/models/qwen4exp.cpp build_hc_mix graph topology so ggml_gallocr
        // frees `lo` right after w_up and aliases `wsum` onto `lo`.
        ggml_tensor * lo    = ggml_silu(gctx, ggml_scale(gctx, ggml_mul_mat(gctx, t_wd, t_xn), 1.0f / (float) hc));
        ggml_build_forward_expand(gf, lo);
        ggml_tensor * gate  = ggml_sigmoid(gctx, ggml_mul_mat(gctx, t_wu, lo));
        ggml_tensor * gated = ggml_reshape_3d(gctx, ggml_mul(gctx, t_xn, gate), n_embd, hc, nt);
        ggml_tensor * out   = ggml_dsv4_moe_wsum(gctx, gated, t_wm);
        ggml_build_forward_expand(gf, out);

        std::vector<float> got = run_graph_f32(backend, gf, out);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "[%s] q4x_hc_up_aliasing nt=%d", bname, nt);
        // CPU BF16 matmul quantizes F32 activations to BF16 (7-bit mantissa),
        // whereas GPU kernels keep activations in F32.
        const double tol = (std::strcmp(bname, "CPU") == 0) ? 1.5e-2 : 5e-4;
        compare_f32_vs_f64(lbl, got, out_ref, tol, tol);

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("  [%s] 7. Qwen4Exp HC Mix BF16 Fusion Aliasing (nt=1,2,4,8): ok\n", bname);
}

// ============================================================================
// 8. GGML_OP_QTIP_MUL_MAT_ID + lb.bias + Super-Expert Bypass (Q4_K & Q8_0)
// ============================================================================

static void test_qtip_id_se_bias(ggml_backend_t backend, const char * bname) {
    struct se_cfg_t {
        int       d_in;
        int       d_out;
        int       n_expert;
        int       n_used;
        int       n_se;
        ggml_type se_type;
    };
    const se_cfg_t cfgs[] = {
        {  512,  64, 12, 6, 4, GGML_TYPE_Q4_K },
        { 2048,  64,  8, 6, 3, GGML_TYPE_Q4_K },
        {  512,  64, 12, 6, 4, GGML_TYPE_Q8_0 },
    };
    const int L = 10, R = 2, gs = 256;

    for (const auto & cfg : cfgs) {
        const int d_in      = cfg.d_in;
        const int d_out     = cfg.d_out;
        const int n_expert  = cfg.n_expert;
        const int n_used    = cfg.n_used;
        const int n_se      = cfg.n_se;
        const int row_bytes = (d_in * R + 7) / 8;
        const int n_groups  = d_in / gs;

        std::vector<std::vector<float>> W_hat_e((size_t) n_expert);
        std::vector<uint8_t>  packed_all((size_t) n_expert * (size_t) d_out * (size_t) row_bytes);
        std::vector<uint16_t> scales_all((size_t) n_expert * (size_t) d_out * (size_t) n_groups);
        std::vector<uint16_t> init_all((size_t) n_expert * (size_t) d_out * (size_t) n_groups);
        std::vector<float>    codebook;
        auto bias_all = make_random_f32((size_t) n_expert * (size_t) d_out, 18100u + (uint32_t) d_in);

        for (int e = 0; e < n_expert; ++e) {
            auto We = make_random_f32((size_t) d_out * (size_t) d_in, 18200u + (uint32_t) d_in * 7u + (uint32_t) e);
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

        std::vector<int32_t> se_ids;
        for (int k = 0; k < n_se; ++k) {
            se_ids.push_back((k * 3 + 1) % n_expert);
        }
        const size_t se_row_bytes = ggml_row_size(cfg.se_type, d_in);
        std::vector<uint8_t> se_q_all((size_t) n_se * (size_t) d_out * se_row_bytes);
        std::vector<std::vector<float>> W_se_deq((size_t) n_se);
        const ggml_type_traits * tt = ggml_get_type_traits(cfg.se_type);
        for (int k = 0; k < n_se; ++k) {
            auto Wse = make_random_f32((size_t) d_out * (size_t) d_in, 18500u + (uint32_t) d_in + (uint32_t) k);
            W_se_deq[(size_t) k].resize((size_t) d_out * (size_t) d_in);
            for (int r = 0; r < d_out; ++r) {
                uint8_t * dst_row = se_q_all.data() + ((size_t) k * (size_t) d_out + (size_t) r) * se_row_bytes;
                tt->from_float_ref(Wse.data() + (size_t) r * (size_t) d_in, dst_row, d_in);
                tt->to_float(dst_row, W_se_deq[(size_t) k].data() + (size_t) r * (size_t) d_in, d_in);
            }
        }

        for (int n_tok : { 1, 5, 16 }) {
            const int n_x = (d_in == 512) ? n_used : 1;
            auto X = make_random_f32((size_t) n_tok * (size_t) n_x * (size_t) d_in,
                                     18800u + (uint32_t) d_in + (uint32_t) n_tok * 13u);
            std::vector<int32_t> ids((size_t) n_tok * (size_t) n_used);
            for (int t = 0; t < n_tok; ++t) {
                for (int s = 0; s < n_used; ++s) {
                    ids[(size_t) t * (size_t) n_used + (size_t) s] = (t * 3 + s) % n_expert;
                }
            }

            std::vector<double> ref((size_t) n_tok * (size_t) n_used * (size_t) d_out, 0.0);
            for (int t = 0; t < n_tok; ++t) {
                for (int s = 0; s < n_used; ++s) {
                    const int e   = ids[(size_t) t * (size_t) n_used + (size_t) s];
                    const int ix1 = s % n_x;
                    const float * x_col = X.data() + ((size_t) t * (size_t) n_x + (size_t) ix1) * (size_t) d_in;
                    int se_slot = -1;
                    for (int k = 0; k < n_se; ++k) {
                        if (se_ids[(size_t) k] == e) { se_slot = k; break; }
                    }
                    for (int r = 0; r < d_out; ++r) {
                        double acc = 0.0;
                        if (se_slot >= 0) {
                            const float * wse = W_se_deq[(size_t) se_slot].data();
                            for (int k = 0; k < d_in; ++k) {
                                acc += (double) x_col[k] * (double) wse[(size_t) r * (size_t) d_in + (size_t) k];
                            }
                        } else {
                            const float * wh = W_hat_e[(size_t) e].data();
                            for (int k = 0; k < d_in; ++k) {
                                acc += (double) x_col[k] * (double) wh[(size_t) r * (size_t) d_in + (size_t) k];
                            }
                            acc += (double) bias_all[(size_t) e * (size_t) d_out + (size_t) r];
                        }
                        ref[((size_t) t * (size_t) n_used + (size_t) s) * (size_t) d_out + (size_t) r] = acc;
                    }
                }
            }

            ggml_init_params p = { 16u * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * t_p   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  row_bytes, d_out, n_expert);
            ggml_tensor * t_s   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_groups,  d_out, n_expert);
            ggml_tensor * t_is  = ggml_new_tensor_3d(ctx, GGML_TYPE_I16, n_groups,  d_out, n_expert);
            ggml_tensor * t_cb  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1 << L);
            ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, n_x, n_tok);
            ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * t_b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_expert);
            ggml_tensor * t_sei = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_se);
            ggml_tensor * t_sew = ggml_new_tensor_3d(ctx, cfg.se_type,   d_in, d_out, n_se);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            ggml_backend_tensor_set(t_p,   packed_all.data(), 0, packed_all.size());
            ggml_backend_tensor_set(t_s,   scales_all.data(), 0, scales_all.size() * sizeof(uint16_t));
            ggml_backend_tensor_set(t_is,  init_all.data(),   0, init_all.size() * sizeof(uint16_t));
            ggml_backend_tensor_set(t_cb,  codebook.data(),   0, codebook.size() * sizeof(float));
            ggml_backend_tensor_set(t_x,   X.data(),          0, X.size() * sizeof(float));
            ggml_backend_tensor_set(t_ids, ids.data(),        0, ids.size() * sizeof(int32_t));
            ggml_backend_tensor_set(t_b,   bias_all.data(),   0, bias_all.size() * sizeof(float));
            ggml_backend_tensor_set(t_sei, se_ids.data(),     0, se_ids.size() * sizeof(int32_t));
            ggml_backend_tensor_set(t_sew, se_q_all.data(),   0, se_q_all.size());

            ggml_context * gctx = ggml_init(p);
            ggml_cgraph  * gf   = ggml_new_graph(gctx);

            ggml_tensor * y        = ggml_qtip_mul_mat_id(gctx, t_p, t_s, t_is, t_cb, t_x, t_ids, d_in, L, R, gs);
            ggml_tensor * ids_flat = ggml_reshape_1d(gctx, t_ids, (int64_t) n_used * n_tok);
            ggml_tensor * bias_sel = ggml_get_rows(gctx, t_b, ids_flat);
            ggml_tensor * bias_3d  = ggml_reshape_3d(gctx, bias_sel, d_out, n_used, n_tok);
            y = ggml_add(gctx, y, bias_3d);

            ggml_tensor * se_slot = ggml_super_expert_route_ids(gctx, t_ids, t_sei);
            ggml_tensor * y_se    = ggml_mul_mat_id(gctx, t_sew, t_x, se_slot);
            ggml_build_forward_expand(gf, y);
            ggml_build_forward_expand(gf, y_se);
            ggml_tensor * se_mask  = ggml_super_expert_route_mask(gctx, t_ids, t_sei);
            ggml_tensor * m_se     = ggml_mul(gctx, y_se, se_mask);
            ggml_tensor * inv_mask = ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f);
            ggml_tensor * m_low    = ggml_mul(gctx, y, inv_mask);
            ggml_tensor * out      = ggml_add(gctx, m_se, m_low);
            ggml_build_forward_expand(gf, out);

            std::vector<float> got = run_graph_f32(backend, gf, out);
            char lbl[160];
            std::snprintf(lbl, sizeof(lbl), "[%s] qtip_id_se_bias d_in=%d se=%s n_tok=%d",
                          bname, d_in, ggml_type_name(cfg.se_type), n_tok);
            // Q4_K / Q8_0 SE unfused MMQ/MMVQ paths quantize x to Q8_1 (~0.5-1% relative error).
            compare_f32_vs_f64(lbl, got, ref, 1.5e-2, 1.5e-2);

            ggml_free(gctx);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    std::printf("  [%s] 8. GGML_OP_QTIP_MUL_MAT_ID + lb.bias + Super-Expert Bypass (Q4_K & Q8_0): ok\n", bname);
}

// ============================================================================
// 9. ZAYA1.5 v9.5 QTIP 4b (L=10, R=4, gs=256) + CSR + lb.bias + Q8_0 SE + SwiGLU
// ============================================================================

static void test_qtip_r4_zaya_v95(ggml_backend_t backend, const char * bname) {
    const int d_in      = 2048;
    const int d_out     = 64;
    const int n_expert  = 16;
    const int n_used    = 1;
    const int n_se      = 2;
    const int L         = 10;
    const int R         = 4;
    const int gs        = 256;
    const int row_bytes = (d_in * R) / 8;
    const int n_groups  = d_in / gs;
    const int cb_size   = 1 << L;

    auto make_qtip_weights = [&](uint32_t seed,
                                 std::vector<uint8_t> & packed_all,
                                 std::vector<uint16_t> & scales_all,
                                 std::vector<uint16_t> & init_all,
                                 std::vector<float> & codebook,
                                 std::vector<std::vector<float>> & W_hat_e) {
        codebook = make_random_f32((size_t) cb_size, seed);
        packed_all.resize((size_t) n_expert * (size_t) d_out * (size_t) row_bytes);
        scales_all.resize((size_t) n_expert * (size_t) d_out * (size_t) n_groups);
        init_all.resize((size_t) n_expert * (size_t) d_out * (size_t) n_groups);
        W_hat_e.resize((size_t) n_expert);
        uint32_t rng = seed ^ 0x9E3779B9u;
        auto next_u32 = [&]() {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
        };
        for (int e = 0; e < n_expert; ++e) {
            llama_qtip_trellis_packed qt;
            qt.d_out      = d_out;
            qt.d_in       = d_in;
            qt.L          = L;
            qt.R          = R;
            qt.group_size = gs;
            qt.codebook   = codebook;
            qt.packed_bits.resize((size_t) d_out * (size_t) row_bytes);
            qt.scales_f16.resize((size_t) d_out * (size_t) n_groups);
            qt.init_states.resize((size_t) d_out * (size_t) n_groups);
            for (size_t i = 0; i < qt.packed_bits.size(); ++i) {
                qt.packed_bits[i] = (uint8_t) (next_u32() & 0xFFu);
            }
            for (size_t i = 0; i < qt.scales_f16.size(); ++i) {
                const float sc = 0.05f + 0.15f * (float) (next_u32() & 0xFFu) / 255.0f;
                qt.scales_f16[i] = ggml_fp32_to_fp16(sc);
            }
            for (size_t i = 0; i < qt.init_states.size(); ++i) {
                qt.init_states[i] = (uint16_t) (next_u32() & (cb_size - 1));
            }
            std::memcpy(packed_all.data() + (size_t) e * qt.packed_bits.size(),
                        qt.packed_bits.data(), qt.packed_bits.size());
            std::memcpy(scales_all.data() + (size_t) e * qt.scales_f16.size(),
                        qt.scales_f16.data(), qt.scales_f16.size() * sizeof(uint16_t));
            std::memcpy(init_all.data() + (size_t) e * qt.init_states.size(),
                        qt.init_states.data(), qt.init_states.size() * sizeof(uint16_t));
            W_hat_e[(size_t) e].resize((size_t) d_out * (size_t) d_in);
            llama_qtip_trellis_dequant(qt, W_hat_e[(size_t) e].data());
        }
    };

    auto make_csr = [&](uint32_t seed,
                        std::vector<int32_t> & row_ptr,
                        std::vector<int32_t> & col_idx,
                        std::vector<uint16_t> & vals_f16) {
        const int n_rows = n_expert * d_out;
        row_ptr.assign((size_t) n_rows + 1, 0);
        uint32_t rng = seed ^ 0xA5A55A5Au;
        auto next_u32 = [&]() {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
        };
        for (int gr = 0; gr < n_rows; ++gr) {
            const int nnz = (int) (next_u32() % 4u);
            for (int q = 0; q < nnz; ++q) {
                col_idx.push_back((int32_t) (next_u32() % (uint32_t) d_in));
                const float v = ((float) (int32_t) (next_u32() % 200u) - 100.0f) * 0.005f;
                vals_f16.push_back(ggml_fp32_to_fp16(v));
            }
            row_ptr[(size_t) gr + 1] = (int32_t) col_idx.size();
        }
    };

    std::vector<uint8_t>  p_gate, p_up;
    std::vector<uint16_t> s_gate, s_up, is_gate, is_up;
    std::vector<float>    cb_gate, cb_up;
    std::vector<std::vector<float>> W_gate, W_up;
    make_qtip_weights(19101u, p_gate, s_gate, is_gate, cb_gate, W_gate);
    make_qtip_weights(19201u, p_up,   s_up,   is_up,   cb_up,   W_up);

    std::vector<int32_t>  rp_g, ci_g, rp_u, ci_u;
    std::vector<uint16_t> cv_g, cv_u;
    make_csr(19301u, rp_g, ci_g, cv_g);
    make_csr(19401u, rp_u, ci_u, cv_u);

    auto bias_g = make_random_f32((size_t) n_expert * (size_t) d_out, 19501u);
    auto bias_u = make_random_f32((size_t) n_expert * (size_t) d_out, 19601u);

    std::vector<int32_t> se_ids = { 2, 11 };
    const size_t se_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, d_in);
    const ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_Q8_0);
    auto make_se = [&](uint32_t seed, std::vector<uint8_t> & se_q, std::vector<std::vector<float>> & W_se) {
        se_q.resize((size_t) n_se * (size_t) d_out * se_row_bytes);
        W_se.resize((size_t) n_se);
        for (int k = 0; k < n_se; ++k) {
            auto W = make_random_f32((size_t) d_out * (size_t) d_in, seed + (uint32_t) k);
            W_se[(size_t) k].resize((size_t) d_out * (size_t) d_in);
            for (int r = 0; r < d_out; ++r) {
                uint8_t * dst_row = se_q.data() + ((size_t) k * (size_t) d_out + (size_t) r) * se_row_bytes;
                tt->from_float_ref(W.data() + (size_t) r * (size_t) d_in, dst_row, d_in);
                tt->to_float(dst_row, W_se[(size_t) k].data() + (size_t) r * (size_t) d_in, d_in);
            }
        }
    };
    std::vector<uint8_t> se_g_q, se_u_q;
    std::vector<std::vector<float>> W_se_g, W_se_u;
    make_se(19701u, se_g_q, W_se_g);
    make_se(19801u, se_u_q, W_se_u);

    for (int n_tok : { 1, 4, 32, 64 }) {
        auto X = make_random_f32((size_t) n_tok * (size_t) d_in, 19900u + (uint32_t) n_tok);
        std::vector<int32_t> ids((size_t) n_tok * (size_t) n_used);
        for (int t = 0; t < n_tok; ++t) {
            ids[(size_t) t] = (t * 5 + 2) % n_expert;
        }

        auto eval_proj_ref = [&](const std::vector<std::vector<float>> & Wh,
                                 const std::vector<int32_t> & rp,
                                 const std::vector<int32_t> & ci,
                                 const std::vector<uint16_t> & cv,
                                 const std::vector<float> & bias,
                                 const std::vector<std::vector<float>> & Wse) {
            std::vector<double> out((size_t) n_tok * (size_t) d_out, 0.0);
            for (int t = 0; t < n_tok; ++t) {
                const int e = ids[(size_t) t];
                const float * x_col = X.data() + (size_t) t * (size_t) d_in;
                int se_slot = -1;
                for (int k = 0; k < n_se; ++k) {
                    if (se_ids[(size_t) k] == e) { se_slot = k; break; }
                }
                for (int r = 0; r < d_out; ++r) {
                    double acc = 0.0;
                    if (se_slot >= 0) {
                        const float * ws = Wse[(size_t) se_slot].data();
                        for (int k = 0; k < d_in; ++k) {
                            acc += (double) x_col[k] * (double) ws[(size_t) r * (size_t) d_in + (size_t) k];
                        }
                    } else {
                        const float * wh = Wh[(size_t) e].data();
                        for (int k = 0; k < d_in; ++k) {
                            acc += (double) x_col[k] * (double) wh[(size_t) r * (size_t) d_in + (size_t) k];
                        }
                        const int gr = e * d_out + r;
                        for (int q = rp[(size_t) gr]; q < rp[(size_t) gr + 1]; ++q) {
                            acc += (double) ggml_fp16_to_fp32(cv[(size_t) q]) * (double) x_col[ci[(size_t) q]];
                        }
                        acc += (double) bias[(size_t) gr];
                    }
                    out[(size_t) t * (size_t) d_out + (size_t) r] = acc;
                }
            }
            return out;
        };

        auto ref_g = eval_proj_ref(W_gate, rp_g, ci_g, cv_g, bias_g, W_se_g);
        auto ref_u = eval_proj_ref(W_up,   rp_u, ci_u, cv_u, bias_u, W_se_u);
        std::vector<double> ref_sw((size_t) n_tok * (size_t) d_out, 0.0);
        for (size_t i = 0; i < ref_sw.size(); ++i) {
            const double g = ref_g[i];
            ref_sw[i] = (g / (1.0 + std::exp(-g))) * ref_u[i];
        }

        ggml_init_params p = { 32u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        auto alloc_proj = [&](ggml_tensor *& tp, ggml_tensor *& ts, ggml_tensor *& tis, ggml_tensor *& tcb,
                              ggml_tensor *& trp, ggml_tensor *& tci, ggml_tensor *& tcv,
                              ggml_tensor *& tb, ggml_tensor *& tsew, size_t nnz) {
            tp   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  row_bytes, d_out, n_expert);
            ts   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_groups,  d_out, n_expert);
            tis  = ggml_new_tensor_3d(ctx, GGML_TYPE_I16, n_groups,  d_out, n_expert);
            tcb  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cb_size);
            trp  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) n_expert * d_out + 1);
            tci  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) std::max<size_t>(1, nnz));
            tcv  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, (int64_t) std::max<size_t>(1, nnz));
            tb   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_expert);
            tsew = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, d_in, d_out, n_se);
        };

        ggml_tensor *tpg, *tsg, *tisg, *tcbg, *trpg, *tcig, *tcvg, *tbg, *tsewg;
        ggml_tensor *tpu, *tsu, *tisu, *tcbu, *trpu, *tciu, *tcvu, *tbu, *tsewu;
        alloc_proj(tpg, tsg, tisg, tcbg, trpg, tcig, tcvg, tbg, tsewg, ci_g.size());
        alloc_proj(tpu, tsu, tisu, tcbu, trpu, tciu, tcvu, tbu, tsewu, ci_u.size());
        ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1, n_tok);
        ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * t_sei = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_se);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        auto set_proj = [&](ggml_tensor * tp, ggml_tensor * ts, ggml_tensor * tis, ggml_tensor * tcb,
                            ggml_tensor * trp, ggml_tensor * tci, ggml_tensor * tcv,
                            ggml_tensor * tb, ggml_tensor * tsew,
                            const std::vector<uint8_t> & pa, const std::vector<uint16_t> & sa,
                            const std::vector<uint16_t> & isa, const std::vector<float> & cb,
                            const std::vector<int32_t> & rp, const std::vector<int32_t> & ci,
                            const std::vector<uint16_t> & cv, const std::vector<float> & b,
                            const std::vector<uint8_t> & seq) {
            ggml_backend_tensor_set(tp,   pa.data(),  0, pa.size());
            ggml_backend_tensor_set(ts,   sa.data(),  0, sa.size() * sizeof(uint16_t));
            ggml_backend_tensor_set(tis,  isa.data(), 0, isa.size() * sizeof(uint16_t));
            ggml_backend_tensor_set(tcb,  cb.data(),  0, cb.size() * sizeof(float));
            ggml_backend_tensor_set(trp,  rp.data(),  0, rp.size() * sizeof(int32_t));
            if (!ci.empty()) {
                ggml_backend_tensor_set(tci, ci.data(), 0, ci.size() * sizeof(int32_t));
                ggml_backend_tensor_set(tcv, cv.data(), 0, cv.size() * sizeof(uint16_t));
            }
            ggml_backend_tensor_set(tb,   b.data(),   0, b.size() * sizeof(float));
            ggml_backend_tensor_set(tsew, seq.data(), 0, seq.size());
        };
        set_proj(tpg, tsg, tisg, tcbg, trpg, tcig, tcvg, tbg, tsewg, p_gate, s_gate, is_gate, cb_gate, rp_g, ci_g, cv_g, bias_g, se_g_q);
        set_proj(tpu, tsu, tisu, tcbu, trpu, tciu, tcvu, tbu, tsewu, p_up,   s_up,   is_up,   cb_up,   rp_u, ci_u, cv_u, bias_u, se_u_q);
        ggml_backend_tensor_set(t_x,   X.data(),      0, X.size() * sizeof(float));
        ggml_backend_tensor_set(t_ids, ids.data(),    0, ids.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_sei, se_ids.data(), 0, se_ids.size() * sizeof(int32_t));

        ggml_context * gctx = ggml_init(p);
        ggml_cgraph  * gf   = ggml_new_graph(gctx);

        auto build_proj = [&](ggml_tensor * tp, ggml_tensor * ts, ggml_tensor * tis, ggml_tensor * tcb,
                              ggml_tensor * trp, ggml_tensor * tci, ggml_tensor * tcv,
                              ggml_tensor * tb, ggml_tensor * tsew) {
            ggml_tensor * y   = ggml_qtip_mul_mat_id(gctx, tp, ts, tis, tcb, t_x, t_ids, d_in, L, R, gs);
            ggml_tensor * csr = ggml_sparse_csr_mul_mat_id(gctx, trp, tci, tcv, t_x, t_ids, d_out);
            y = ggml_add(gctx, y, csr);
            ggml_tensor * ids_flat = ggml_reshape_1d(gctx, t_ids, (int64_t) n_used * n_tok);
            ggml_tensor * bias_sel = ggml_get_rows(gctx, tb, ids_flat);
            ggml_tensor * bias_3d  = ggml_reshape_3d(gctx, bias_sel, d_out, n_used, n_tok);
            y = ggml_add(gctx, y, bias_3d);
            ggml_tensor * se_slot  = ggml_super_expert_route_ids(gctx, t_ids, t_sei);
            ggml_tensor * y_se     = ggml_mul_mat_id(gctx, tsew, t_x, se_slot);
            ggml_tensor * se_mask  = ggml_super_expert_route_mask(gctx, t_ids, t_sei);
            ggml_tensor * m_se     = ggml_mul(gctx, y_se, se_mask);
            ggml_tensor * inv_mask = ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f);
            ggml_tensor * m_low    = ggml_mul(gctx, y, inv_mask);
            return ggml_add(gctx, m_se, m_low);
        };

        ggml_tensor * y_gate = build_proj(tpg, tsg, tisg, tcbg, trpg, tcig, tcvg, tbg, tsewg);
        ggml_tensor * y_up   = build_proj(tpu, tsu, tisu, tcbu, trpu, tciu, tcvu, tbu, tsewu);
        ggml_tensor * y_sw   = ggml_swiglu_split(gctx, y_gate, y_up);
        ggml_build_forward_expand(gf, y_sw);

        std::vector<float> got = run_graph_f32(backend, gf, y_sw);
        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "[%s] qtip_r4_zaya_v95 n_tok=%d", bname, n_tok);
        // Accounts for FP16 GEMM/NAX prefill + Q8_0 SE quantization on d_in=2048 SwiGLU products.
        compare_f32_vs_f64(lbl, got, ref_sw, 2.5e-2, 2.5e-2);

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("  [%s] 9. ZAYA1.5 v9.5 QTIP 4b (L=10, R=4, gs=256) + CSR + bias + Q8_0 SE + SwiGLU: ok\n", bname);
}

// ============================================================================
// 10. ZAYA1.5 v9.5 FLUTE 4b (bits=4, gs=128, SVDQ r=16) + CSR + lb.bias + Q8_0 SE
// ============================================================================

static void test_flute_4b_zaya_v95(ggml_backend_t backend, const char * bname) {
    const int d_in     = 2048;
    const int d_out    = 64;
    const int n_expert = 16;
    const int n_used   = 1;
    const int n_se     = 2;
    const int bits     = 4;
    const int gs       = 128;
    const int rank     = 16;
    const int vpb      = 8 / bits;

    std::vector<llama_flute_packed> experts((size_t) n_expert);
    std::vector<uint8_t>  packed_all((size_t) n_expert * (size_t) d_out * (size_t) (d_in / vpb));
    std::vector<uint16_t> scales_all((size_t) n_expert * (size_t) d_out * (size_t) (d_in / gs));
    std::vector<float>    vec_lut;

    for (int e = 0; e < n_expert; ++e) {
        auto We = make_random_f32((size_t) d_out * (size_t) d_in, 20100u + (uint32_t) e);
        experts[(size_t) e] = llama_flute_pack_lut_weights(We.data(), d_out, d_in, bits, gs, nullptr);
        if (e == 0) vec_lut = experts[(size_t) e].vec_lut;
        std::memcpy(packed_all.data() + (size_t) e * experts[(size_t) e].packed_weights.size(),
                    experts[(size_t) e].packed_weights.data(), experts[(size_t) e].packed_weights.size());
        std::memcpy(scales_all.data() + (size_t) e * experts[(size_t) e].scales_f16.size(),
                    experts[(size_t) e].scales_f16.data(), experts[(size_t) e].scales_f16.size() * sizeof(uint16_t));
    }

    auto l1_all = make_random_f16((size_t) n_expert * (size_t) d_out * (size_t) rank, 20201u, 0.05f);
    auto l2_all = make_random_f16((size_t) n_expert * (size_t) rank  * (size_t) d_in, 20301u, 0.05f);
    auto bias_all = make_random_f32((size_t) n_expert * (size_t) d_out, 20401u);

    std::vector<int32_t>  rp((size_t) n_expert * (size_t) d_out + 1, 0);
    std::vector<int32_t>  ci;
    std::vector<uint16_t> cv;
    {
        uint32_t rng = 20501u;
        auto next_u32 = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
        for (int gr = 0; gr < n_expert * d_out; ++gr) {
            const int nnz = (int) (next_u32() % 4u);
            for (int q = 0; q < nnz; ++q) {
                ci.push_back((int32_t) (next_u32() % (uint32_t) d_in));
                const float v = ((float) (int32_t) (next_u32() % 200u) - 100.0f) * 0.005f;
                cv.push_back(ggml_fp32_to_fp16(v));
            }
            rp[(size_t) gr + 1] = (int32_t) ci.size();
        }
    }

    std::vector<int32_t> se_ids = { 3, 12 };
    const size_t se_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, d_in);
    const ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<uint8_t> se_q((size_t) n_se * (size_t) d_out * se_row_bytes);
    std::vector<std::vector<float>> W_se((size_t) n_se);
    for (int k = 0; k < n_se; ++k) {
        auto W = make_random_f32((size_t) d_out * (size_t) d_in, 20601u + (uint32_t) k);
        W_se[(size_t) k].resize((size_t) d_out * (size_t) d_in);
        for (int r = 0; r < d_out; ++r) {
            uint8_t * dst_row = se_q.data() + ((size_t) k * (size_t) d_out + (size_t) r) * se_row_bytes;
            tt->from_float_ref(W.data() + (size_t) r * (size_t) d_in, dst_row, d_in);
            tt->to_float(dst_row, W_se[(size_t) k].data() + (size_t) r * (size_t) d_in, d_in);
        }
    }

    for (int n_tok : { 1, 4, 32, 64 }) {
        auto X = make_random_f32((size_t) n_tok * (size_t) d_in, 20700u + (uint32_t) n_tok);
        std::vector<int32_t> ids((size_t) n_tok * (size_t) n_used);
        for (int t = 0; t < n_tok; ++t) {
            ids[(size_t) t] = (t * 3 + 1) % n_expert;
        }

        std::vector<double> ref((size_t) n_tok * (size_t) d_out, 0.0);
        for (int t = 0; t < n_tok; ++t) {
            const int e = ids[(size_t) t];
            const float * x_col = X.data() + (size_t) t * (size_t) d_in;
            int se_slot = -1;
            for (int k = 0; k < n_se; ++k) {
                if (se_ids[(size_t) k] == e) { se_slot = k; break; }
            }
            if (se_slot >= 0) {
                const float * ws = W_se[(size_t) se_slot].data();
                for (int r = 0; r < d_out; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < d_in; ++k) {
                        acc += (double) x_col[k] * (double) ws[(size_t) r * (size_t) d_in + (size_t) k];
                    }
                    ref[(size_t) t * (size_t) d_out + (size_t) r] = acc;
                }
            } else {
                std::vector<double> y_e((size_t) d_out, 0.0);
                llama_flute_matmul_ref(experts[(size_t) e], x_col, 1, y_e.data());
                const size_t l1_off = (size_t) e * (size_t) d_out * (size_t) rank;
                const size_t l2_off = (size_t) e * (size_t) rank  * (size_t) d_in;
                std::vector<uint16_t> l1_e(l1_all.begin() + l1_off, l1_all.begin() + l1_off + (size_t) d_out * (size_t) rank);
                std::vector<uint16_t> l2_e(l2_all.begin() + l2_off, l2_all.begin() + l2_off + (size_t) rank  * (size_t) d_in);
                std::vector<float> x_vec(x_col, x_col + d_in);
                add_svdquant_ref_2d(l1_e, l2_e, x_vec, d_out, d_in, 1, rank, y_e);
                for (int r = 0; r < d_out; ++r) {
                    const int gr = e * d_out + r;
                    for (int q = rp[(size_t) gr]; q < rp[(size_t) gr + 1]; ++q) {
                        y_e[(size_t) r] += (double) ggml_fp16_to_fp32(cv[(size_t) q]) * (double) x_col[ci[(size_t) q]];
                    }
                    y_e[(size_t) r] += (double) bias_all[(size_t) gr];
                    ref[(size_t) t * (size_t) d_out + (size_t) r] = y_e[(size_t) r];
                }
            }
        }

        ggml_init_params p = { 24u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * t_p   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  d_in / vpb, d_out, n_expert);
        ggml_tensor * t_s   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_in / gs,  d_out, n_expert);
        ggml_tensor * t_lut = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256 * vpb);
        ggml_tensor * t_x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1, n_tok);
        ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * t_l1  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, rank, d_out, n_expert);
        ggml_tensor * t_l2  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_in, rank, n_expert);
        ggml_tensor * t_rp  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) n_expert * d_out + 1);
        ggml_tensor * t_ci  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) std::max<size_t>(1, ci.size()));
        ggml_tensor * t_cv  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, (int64_t) std::max<size_t>(1, cv.size()));
        ggml_tensor * t_b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_expert);
        ggml_tensor * t_sei = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_se);
        ggml_tensor * t_sew = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, d_in, d_out, n_se);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_p,   packed_all.data(), 0, packed_all.size());
        ggml_backend_tensor_set(t_s,   scales_all.data(), 0, scales_all.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(t_lut, vec_lut.data(),    0, vec_lut.size() * sizeof(float));
        ggml_backend_tensor_set(t_x,   X.data(),          0, X.size() * sizeof(float));
        ggml_backend_tensor_set(t_ids, ids.data(),        0, ids.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_l1,  l1_all.data(),     0, l1_all.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(t_l2,  l2_all.data(),     0, l2_all.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(t_rp,  rp.data(),         0, rp.size() * sizeof(int32_t));
        if (!ci.empty()) {
            ggml_backend_tensor_set(t_ci, ci.data(), 0, ci.size() * sizeof(int32_t));
            ggml_backend_tensor_set(t_cv, cv.data(), 0, cv.size() * sizeof(uint16_t));
        }
        ggml_backend_tensor_set(t_b,   bias_all.data(),   0, bias_all.size() * sizeof(float));
        ggml_backend_tensor_set(t_sei, se_ids.data(),     0, se_ids.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_sew, se_q.data(),       0, se_q.size());

        ggml_context * gctx = ggml_init(p);
        ggml_cgraph  * gf   = ggml_new_graph(gctx);

        ggml_tensor * y   = ggml_flute_lut_mul_mat_id(gctx, t_p, t_s, t_lut, t_x, t_ids, t_l1, t_l2, bits, gs);
        ggml_tensor * csr = ggml_sparse_csr_mul_mat_id(gctx, t_rp, t_ci, t_cv, t_x, t_ids, d_out);
        y = ggml_add(gctx, y, csr);
        ggml_tensor * ids_flat = ggml_reshape_1d(gctx, t_ids, (int64_t) n_used * n_tok);
        ggml_tensor * bias_sel = ggml_get_rows(gctx, t_b, ids_flat);
        ggml_tensor * bias_3d  = ggml_reshape_3d(gctx, bias_sel, d_out, n_used, n_tok);
        y = ggml_add(gctx, y, bias_3d);
        ggml_tensor * se_slot  = ggml_super_expert_route_ids(gctx, t_ids, t_sei);
        ggml_tensor * y_se     = ggml_mul_mat_id(gctx, t_sew, t_x, se_slot);
        ggml_tensor * se_mask  = ggml_super_expert_route_mask(gctx, t_ids, t_sei);
        ggml_tensor * m_se     = ggml_mul(gctx, y_se, se_mask);
        ggml_tensor * inv_mask = ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f);
        ggml_tensor * m_low    = ggml_mul(gctx, y, inv_mask);
        ggml_tensor * out      = ggml_add(gctx, m_se, m_low);
        ggml_build_forward_expand(gf, out);

        std::vector<float> got = run_graph_f32(backend, gf, out);
        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "[%s] flute_4b_zaya_v95 n_tok=%d", bname, n_tok);
        compare_f32_vs_f64(lbl, got, ref, 1.5e-2, 1.5e-2);

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("  [%s] 10. ZAYA1.5 v9.5 FLUTE 4b (bits=4, gs=128, SVDQ r=16) + CSR + bias + Q8_0 SE: ok\n", bname);
}

// ============================================================================
// 11. FLUTE 4b/6b/8b MoE Gate+Up+SwiGLU Fusion (Plain Model E & + bias + Q8_0 SE)
// ============================================================================

static void test_flute_4b_gate_up_swiglu(ggml_backend_t backend, const char * bname) {
    const int d_in      = 256;
    const int d_out     = 64;
    const int n_expert  = 8;
    const int n_used    = 4;
    const int n_se      = 2;
    const int gs        = 64;
    const int n_groups  = d_in / gs;

    for (int bits : { 4, 6, 8 }) {
    const int packed_c  = (d_in * bits) / 8;
    const int lut_elems = (int) llama_flute_lut_elems(bits);

    auto build_flute_stack = [&](uint32_t seed,
                                 std::vector<uint8_t> & packed_all,
                                 std::vector<uint16_t> & scales_all,
                                 std::vector<float> & vec_lut,
                                 std::vector<std::vector<float>> & W_hat_e) {
        packed_all.resize((size_t) n_expert * d_out * packed_c);
        scales_all.resize((size_t) n_expert * d_out * n_groups);
        W_hat_e.resize((size_t) n_expert);
        for (int e = 0; e < n_expert; ++e) {
            auto We = make_random_f32((size_t) d_out * d_in, seed + (uint32_t) e * 17u);
            auto fl = llama_flute_pack_lut_weights(We.data(), d_out, d_in, bits, gs, nullptr);
            if (e == 0) vec_lut = fl.vec_lut;
            std::memcpy(packed_all.data() + (size_t) e * d_out * packed_c, fl.packed_weights.data(), (size_t) d_out * packed_c);
            std::memcpy(scales_all.data() + (size_t) e * d_out * n_groups, fl.scales_f16.data(), (size_t) d_out * n_groups * sizeof(uint16_t));
            W_hat_e[(size_t) e].resize((size_t) d_out * d_in);
            llama_flute_dequant(fl, W_hat_e[(size_t) e].data());
        }
    };

    std::vector<uint8_t>  up_p, gt_p;
    std::vector<uint16_t> up_s, gt_s;
    std::vector<float>    up_lut, gt_lut;
    std::vector<std::vector<float>> up_W, gt_W;
    build_flute_stack(21100u, up_p, up_s, up_lut, up_W);
    build_flute_stack(21200u, gt_p, gt_s, gt_lut, gt_W);

    auto up_bias = make_random_f32((size_t) n_expert * d_out, 21300u, 0.25f);
    auto gt_bias = make_random_f32((size_t) n_expert * d_out, 21310u, 0.25f);
    std::vector<int32_t> se_ids = { 1, 5 };

    const ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const size_t se_row_bytes   = ggml_row_size(GGML_TYPE_Q8_0, d_in);
    auto build_se = [&](uint32_t seed, std::vector<uint8_t> & se_q, std::vector<std::vector<float>> & W_se_deq) {
        se_q.resize((size_t) n_se * d_out * se_row_bytes);
        W_se_deq.resize((size_t) n_se);
        for (int k = 0; k < n_se; ++k) {
            auto Wse = make_random_f32((size_t) d_out * d_in, seed + (uint32_t) k * 19u);
            W_se_deq[(size_t) k].resize((size_t) d_out * d_in);
            for (int r = 0; r < d_out; ++r) {
                uint8_t * dst_r = se_q.data() + ((size_t) k * d_out + (size_t) r) * se_row_bytes;
                tt->from_float_ref(Wse.data() + (size_t) r * d_in, dst_r, d_in);
                tt->to_float(dst_r, W_se_deq[(size_t) k].data() + (size_t) r * d_in, d_in);
            }
        }
    };
    std::vector<uint8_t> up_se_q, gt_se_q;
    std::vector<std::vector<float>> up_se_W, gt_se_W;
    build_se(21400u, up_se_q, up_se_W);
    build_se(21500u, gt_se_q, gt_se_W);

    for (bool with_overlays : { false, true }) {
        for (int n_tok : { 1, 4 }) {
            auto X = make_random_f32((size_t) n_tok * d_in, 21600u + (uint32_t) n_tok + (with_overlays ? 100u : 0u));
            std::vector<int32_t> ids((size_t) n_tok * n_used);
            for (int t = 0; t < n_tok; ++t) {
                for (int s = 0; s < n_used; ++s) {
                    ids[(size_t) t * n_used + (size_t) s] = (t * 2 + s) % n_expert;
                }
            }

            std::vector<double> ref((size_t) n_tok * n_used * d_out, 0.0);
            for (int t = 0; t < n_tok; ++t) {
                const float * x_col = X.data() + (size_t) t * d_in;
                for (int s = 0; s < n_used; ++s) {
                    const int e = ids[(size_t) t * n_used + (size_t) s];
                    int se_slot = -1;
                    if (with_overlays) {
                        for (int k = 0; k < n_se; ++k) if (se_ids[(size_t) k] == e) se_slot = k;
                    }
                    for (int r = 0; r < d_out; ++r) {
                        double u = 0.0, g = 0.0;
                        if (se_slot >= 0) {
                            for (int k = 0; k < d_in; ++k) {
                                u += (double) x_col[k] * (double) up_se_W[(size_t) se_slot][(size_t) r * d_in + k];
                                g += (double) x_col[k] * (double) gt_se_W[(size_t) se_slot][(size_t) r * d_in + k];
                            }
                        } else {
                            for (int k = 0; k < d_in; ++k) {
                                u += (double) x_col[k] * (double) up_W[(size_t) e][(size_t) r * d_in + k];
                                g += (double) x_col[k] * (double) gt_W[(size_t) e][(size_t) r * d_in + k];
                            }
                            if (with_overlays) {
                                u += (double) up_bias[(size_t) e * d_out + r];
                                g += (double) gt_bias[(size_t) e * d_out + r];
                            }
                        }
                        const double sg = g / (1.0 + std::exp(-g));
                        ref[((size_t) t * n_used + (size_t) s) * d_out + r] = sg * u;
                    }
                }
            }

            ggml_init_params p = { 32u * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * t_up_p   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  packed_c, d_out, n_expert);
            ggml_tensor * t_up_s   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_groups, d_out, n_expert);
            ggml_tensor * t_up_lut = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, lut_elems);
            ggml_tensor * t_gt_p   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  packed_c, d_out, n_expert);
            ggml_tensor * t_gt_s   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_groups, d_out, n_expert);
            ggml_tensor * t_gt_lut = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, lut_elems);
            ggml_tensor * t_x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1, n_tok);
            ggml_tensor * t_ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * t_up_b   = with_overlays ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_expert) : nullptr;
            ggml_tensor * t_gt_b   = with_overlays ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_expert) : nullptr;
            ggml_tensor * t_sei    = with_overlays ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_se) : nullptr;
            ggml_tensor * t_up_se  = with_overlays ? ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, d_in, d_out, n_se) : nullptr;
            ggml_tensor * t_gt_se  = with_overlays ? ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, d_in, d_out, n_se) : nullptr;

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            ggml_backend_tensor_set(t_up_p,   up_p.data(),   0, up_p.size());
            ggml_backend_tensor_set(t_up_s,   up_s.data(),   0, up_s.size() * sizeof(uint16_t));
            ggml_backend_tensor_set(t_up_lut, up_lut.data(), 0, up_lut.size() * sizeof(float));
            ggml_backend_tensor_set(t_gt_p,   gt_p.data(),   0, gt_p.size());
            ggml_backend_tensor_set(t_gt_s,   gt_s.data(),   0, gt_s.size() * sizeof(uint16_t));
            ggml_backend_tensor_set(t_gt_lut, gt_lut.data(), 0, gt_lut.size() * sizeof(float));
            ggml_backend_tensor_set(t_x,      X.data(),      0, X.size() * sizeof(float));
            ggml_backend_tensor_set(t_ids,    ids.data(),    0, ids.size() * sizeof(int32_t));
            if (with_overlays) {
                ggml_backend_tensor_set(t_up_b,  up_bias.data(), 0, up_bias.size() * sizeof(float));
                ggml_backend_tensor_set(t_gt_b,  gt_bias.data(), 0, gt_bias.size() * sizeof(float));
                ggml_backend_tensor_set(t_sei,   se_ids.data(),  0, se_ids.size() * sizeof(int32_t));
                ggml_backend_tensor_set(t_up_se, up_se_q.data(), 0, up_se_q.size());
                ggml_backend_tensor_set(t_gt_se, gt_se_q.data(), 0, gt_se_q.size());
            }

            ggml_context * gctx = ggml_init(p);
            ggml_cgraph  * gf   = ggml_new_graph(gctx);

            auto build_proj = [&](ggml_tensor * tp, ggml_tensor * ts, ggml_tensor * tlut,
                                  ggml_tensor * tb, ggml_tensor * tse) -> ggml_tensor * {
                ggml_tensor * y = ggml_flute_lut_mul_mat_id(gctx, tp, ts, tlut, t_x, t_ids, nullptr, nullptr, bits, gs);
                if (with_overlays) {
                    ggml_tensor * ids_flat = ggml_reshape_1d(gctx, t_ids, (int64_t) n_used * n_tok);
                    ggml_tensor * b_sel    = ggml_get_rows(gctx, tb, ids_flat);
                    ggml_tensor * b_3d     = ggml_reshape_3d(gctx, b_sel, d_out, n_used, n_tok);
                    y = ggml_add(gctx, y, b_3d);
                    ggml_tensor * se_slot  = ggml_super_expert_route_ids(gctx, t_ids, t_sei);
                    ggml_tensor * y_se     = ggml_mul_mat_id(gctx, tse, t_x, se_slot);
                    ggml_build_forward_expand(gf, y);
                    ggml_build_forward_expand(gf, y_se);
                    ggml_tensor * se_mask  = ggml_super_expert_route_mask(gctx, t_ids, t_sei);
                    ggml_tensor * m_se     = ggml_mul(gctx, y_se, se_mask);
                    ggml_tensor * inv_mask = ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f);
                    ggml_tensor * m_low    = ggml_mul(gctx, y, inv_mask);
                    y = ggml_add(gctx, m_se, m_low);
                    ggml_build_forward_expand(gf, y);
                }
                return y;
            };
            ggml_tensor * up  = build_proj(t_up_p, t_up_s, t_up_lut, t_up_b, t_up_se);
            ggml_tensor * gt  = build_proj(t_gt_p, t_gt_s, t_gt_lut, t_gt_b, t_gt_se);
            ggml_tensor * out = ggml_swiglu_split(gctx, gt, up);
            ggml_build_forward_expand(gf, out);

            std::vector<float> got = run_graph_f32(backend, gf, out);
            char lbl[160];
            std::snprintf(lbl, sizeof(lbl), "[%s] flute_%db_gate_up_swiglu overlays=%d n_tok=%d", bname, bits, (int) with_overlays, n_tok);
            compare_f32_vs_f64(lbl, got, ref, with_overlays ? 2.5e-2 : 5e-3, with_overlays ? 2.5e-2 : 5e-3);

            ggml_free(gctx);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    }
    std::printf("  [%s] 11. FLUTE 4b/6b/8b MoE Gate+Up+SwiGLU Fusion (Plain & +bias+Q8_0 SE): ok\n", bname);
}

// ============================================================================
// 12. Generalized QTIP R=2 & R=4 MoE Gate+Up+SwiGLU Fusion (no CSR: +bias+SE)
// ============================================================================

static void test_qtip_gen_gate_up_swiglu(ggml_backend_t backend, const char * bname) {
    const int d_in     = 512;
    const int d_out    = 64;
    const int n_expert = 8;
    const int n_used   = 4;
    const int n_se     = 2;
    const int L        = 10;
    const int gs       = 256;
    const int cb_size  = 1 << L;

    for (int R : { 2, 4, 6, 8 }) {
        const int row_bytes = (d_in * R) / 8;
        const int n_groups  = d_in / gs;
        auto build_qtip_stack = [&](uint32_t seed,
                                    std::vector<uint8_t> & packed_all,
                                    std::vector<uint16_t> & scales_all,
                                    std::vector<uint16_t> & init_all,
                                    std::vector<float> & codebook,
                                    std::vector<std::vector<float>> & W_hat_e) {
            packed_all.resize((size_t) n_expert * d_out * row_bytes);
            scales_all.resize((size_t) n_expert * d_out * n_groups);
            init_all.resize((size_t) n_expert * d_out * n_groups);
            W_hat_e.resize((size_t) n_expert);
            for (int e = 0; e < n_expert; ++e) {
                auto We = make_random_f32((size_t) d_out * d_in, seed + (uint32_t) e * 13u);
                auto qt = llama_qtip_trellis_quantize(We.data(), d_out, d_in, L, R, gs);
                if (e == 0) codebook = qt.codebook;
                std::memcpy(packed_all.data() + (size_t) e * d_out * row_bytes, qt.packed_bits.data(), (size_t) d_out * row_bytes);
                std::memcpy(scales_all.data() + (size_t) e * d_out * n_groups, qt.scales_f16.data(), (size_t) d_out * n_groups * sizeof(uint16_t));
                std::memcpy(init_all.data()   + (size_t) e * d_out * n_groups, qt.init_states.data(), (size_t) d_out * n_groups * sizeof(uint16_t));
                W_hat_e[(size_t) e].resize((size_t) d_out * d_in);
                llama_qtip_trellis_dequant(qt, W_hat_e[(size_t) e].data());
            }
        };

        std::vector<uint8_t>  up_p, gt_p;
        std::vector<uint16_t> up_s, gt_s, up_i, gt_i;
        std::vector<float>    up_cb, gt_cb;
        std::vector<std::vector<float>> up_W, gt_W;
        build_qtip_stack(22100u + (uint32_t) R * 100u, up_p, up_s, up_i, up_cb, up_W);
        build_qtip_stack(22500u + (uint32_t) R * 100u, gt_p, gt_s, gt_i, gt_cb, gt_W);

        auto up_bias = make_random_f32((size_t) n_expert * d_out, 22900u, 0.25f);
        auto gt_bias = make_random_f32((size_t) n_expert * d_out, 22910u, 0.25f);
        std::vector<int32_t> se_ids = { 0, 3 };

        const ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_Q8_0);
        const size_t se_row_bytes   = ggml_row_size(GGML_TYPE_Q8_0, d_in);
        auto build_se = [&](uint32_t seed, std::vector<uint8_t> & se_q, std::vector<std::vector<float>> & W_se_deq) {
            se_q.resize((size_t) n_se * d_out * se_row_bytes);
            W_se_deq.resize((size_t) n_se);
            for (int k = 0; k < n_se; ++k) {
                auto Wse = make_random_f32((size_t) d_out * d_in, seed + (uint32_t) k * 17u);
                W_se_deq[(size_t) k].resize((size_t) d_out * d_in);
                for (int r = 0; r < d_out; ++r) {
                    uint8_t * dst_r = se_q.data() + ((size_t) k * d_out + (size_t) r) * se_row_bytes;
                    tt->from_float_ref(Wse.data() + (size_t) r * d_in, dst_r, d_in);
                    tt->to_float(dst_r, W_se_deq[(size_t) k].data() + (size_t) r * d_in, d_in);
                }
            }
        };
        std::vector<uint8_t> up_se_q, gt_se_q;
        std::vector<std::vector<float>> up_se_W, gt_se_W;
        build_se(23100u, up_se_q, up_se_W);
        build_se(23200u, gt_se_q, gt_se_W);

        const int n_tok = 2;
        auto X = make_random_f32((size_t) n_tok * d_in, 23300u + (uint32_t) R);
        std::vector<int32_t> ids = { 0, 1, 3, 6, 2, 3, 5, 7 };

        std::vector<double> ref((size_t) n_tok * n_used * d_out, 0.0);
        for (int t = 0; t < n_tok; ++t) {
            const float * x_col = X.data() + (size_t) t * d_in;
            for (int s = 0; s < n_used; ++s) {
                const int e = ids[(size_t) t * n_used + (size_t) s];
                int se_slot = -1;
                for (int k = 0; k < n_se; ++k) if (se_ids[(size_t) k] == e) se_slot = k;
                for (int r = 0; r < d_out; ++r) {
                    double u = 0.0, g = 0.0;
                    if (se_slot >= 0) {
                        for (int k = 0; k < d_in; ++k) {
                            u += (double) x_col[k] * (double) up_se_W[(size_t) se_slot][(size_t) r * d_in + k];
                            g += (double) x_col[k] * (double) gt_se_W[(size_t) se_slot][(size_t) r * d_in + k];
                        }
                    } else {
                        for (int k = 0; k < d_in; ++k) {
                            u += (double) x_col[k] * (double) up_W[(size_t) e][(size_t) r * d_in + k];
                            g += (double) x_col[k] * (double) gt_W[(size_t) e][(size_t) r * d_in + k];
                        }
                        u += (double) up_bias[(size_t) e * d_out + r];
                        g += (double) gt_bias[(size_t) e * d_out + r];
                    }
                    const double sg = g / (1.0 + std::exp(-g));
                    ref[((size_t) t * n_used + (size_t) s) * d_out + r] = sg * u;
                }
            }
        }

        ggml_init_params p = { 32u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * t_up_p  = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  row_bytes, d_out, n_expert);
        ggml_tensor * t_up_s  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_groups,  d_out, n_expert);
        ggml_tensor * t_up_i  = ggml_new_tensor_3d(ctx, GGML_TYPE_I16, n_groups,  d_out, n_expert);
        ggml_tensor * t_up_cb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cb_size);
        ggml_tensor * t_gt_p  = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  row_bytes, d_out, n_expert);
        ggml_tensor * t_gt_s  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_groups,  d_out, n_expert);
        ggml_tensor * t_gt_i  = ggml_new_tensor_3d(ctx, GGML_TYPE_I16, n_groups,  d_out, n_expert);
        ggml_tensor * t_gt_cb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cb_size);
        ggml_tensor * t_x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1, n_tok);
        ggml_tensor * t_ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * t_up_b  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_expert);
        ggml_tensor * t_gt_b  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, n_expert);
        ggml_tensor * t_sei   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_se);
        ggml_tensor * t_up_se = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, d_in, d_out, n_se);
        ggml_tensor * t_gt_se = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, d_in, d_out, n_se);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_up_p,  up_p.data(),    0, up_p.size());
        ggml_backend_tensor_set(t_up_s,  up_s.data(),    0, up_s.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(t_up_i,  up_i.data(),    0, up_i.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(t_up_cb, up_cb.data(),   0, up_cb.size() * sizeof(float));
        ggml_backend_tensor_set(t_gt_p,  gt_p.data(),    0, gt_p.size());
        ggml_backend_tensor_set(t_gt_s,  gt_s.data(),    0, gt_s.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(t_gt_i,  gt_i.data(),    0, gt_i.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(t_gt_cb, gt_cb.data(),   0, gt_cb.size() * sizeof(float));
        ggml_backend_tensor_set(t_x,     X.data(),       0, X.size() * sizeof(float));
        ggml_backend_tensor_set(t_ids,   ids.data(),     0, ids.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_up_b,  up_bias.data(), 0, up_bias.size() * sizeof(float));
        ggml_backend_tensor_set(t_gt_b,  gt_bias.data(), 0, gt_bias.size() * sizeof(float));
        ggml_backend_tensor_set(t_sei,   se_ids.data(),  0, se_ids.size() * sizeof(int32_t));
        ggml_backend_tensor_set(t_up_se, up_se_q.data(), 0, up_se_q.size());
        ggml_backend_tensor_set(t_gt_se, gt_se_q.data(), 0, gt_se_q.size());

        ggml_context * gctx = ggml_init(p);
        ggml_cgraph  * gf   = ggml_new_graph(gctx);

        auto build_qtip_proj = [&](ggml_tensor * tp, ggml_tensor * ts, ggml_tensor * ti, ggml_tensor * tcb,
                                   ggml_tensor * tb, ggml_tensor * tse) -> ggml_tensor * {
            ggml_tensor * y        = ggml_qtip_mul_mat_id(gctx, tp, ts, ti, tcb, t_x, t_ids, d_in, L, R, gs);
            ggml_tensor * ids_flat = ggml_reshape_1d(gctx, t_ids, (int64_t) n_used * n_tok);
            ggml_tensor * b_sel    = ggml_get_rows(gctx, tb, ids_flat);
            ggml_tensor * b_3d     = ggml_reshape_3d(gctx, b_sel, d_out, n_used, n_tok);
            y = ggml_add(gctx, y, b_3d);
            ggml_tensor * se_slot  = ggml_super_expert_route_ids(gctx, t_ids, t_sei);
            ggml_tensor * y_se     = ggml_mul_mat_id(gctx, tse, t_x, se_slot);
            ggml_build_forward_expand(gf, y);
            ggml_build_forward_expand(gf, y_se);
            ggml_tensor * se_mask  = ggml_super_expert_route_mask(gctx, t_ids, t_sei);
            ggml_tensor * m_se     = ggml_mul(gctx, y_se, se_mask);
            ggml_tensor * inv_mask = ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f);
            ggml_tensor * m_low    = ggml_mul(gctx, y, inv_mask);
            y = ggml_add(gctx, m_se, m_low);
            ggml_build_forward_expand(gf, y);
            return y;
        };
        ggml_tensor * up  = build_qtip_proj(t_up_p, t_up_s, t_up_i, t_up_cb, t_up_b, t_up_se);
        ggml_tensor * gt  = build_qtip_proj(t_gt_p, t_gt_s, t_gt_i, t_gt_cb, t_gt_b, t_gt_se);
        ggml_tensor * out = ggml_swiglu_split(gctx, gt, up);
        ggml_build_forward_expand(gf, out);

        std::vector<float> got = run_graph_f32(backend, gf, out);
        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "[%s] qtip_gen_gate_up_swiglu R=%d", bname, R);
        compare_f32_vs_f64(lbl, got, ref, 2.5e-2, 2.5e-2);

        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("  [%s] 12. Generalized QTIP R=2,4,6,8 MoE Gate+Up+SwiGLU (+bias+SE, no CSR): ok\n", bname);
}

// ============================================================================
// 13. Single-Stream KDA Conv (ggml_kda_conv_1) + In-Place KDA_CONV/KDA_STEP CPY
// ============================================================================

static void test_kda_conv_1_and_inplace_kda_step(ggml_backend_t backend, const char * bname) {
    // Part A: ggml_kda_conv_1 in-place CPY (n_t=1, strided cache row) + multi-token snapshots (n_t=4, n_snap=3)
    const int d_conv    = 4;
    const int hist      = d_conv - 1;
    const int d_inner   = 256;
    const int conv_len  = hist * d_inner;
    const int row_width = conv_len + 128; // wider row (like qwen4exp's GDN + PLE tail)
    const int n_rows    = 3;
    const int head_row  = 1;

    for (int n_t : { 1, 4 }) {
        const int n_snap = (n_t > 1) ? (n_t - 1) : 0;
        auto cache_init = make_random_f32((size_t) n_rows * row_width, 24100u + (uint32_t) n_t);
        auto x_in       = make_random_f32((size_t) n_t * d_inner,      24200u + (uint32_t) n_t);
        auto w_in       = make_random_f32((size_t) d_inner * d_conv,   24300u + (uint32_t) n_t);

        std::vector<double> ref_y((size_t) n_t * d_inner, 0.0);
        std::vector<double> ref_st((size_t) conv_len, 0.0);
        std::vector<double> ref_snap((size_t) n_snap * conv_len, 0.0);
        for (int ch = 0; ch < d_inner; ++ch) {
            double win[4] = {};
            for (int i = 0; i < hist; ++i) {
                win[i] = cache_init[(size_t) head_row * row_width + (size_t) ch * hist + i];
            }
            for (int t = 0; t < n_t; ++t) {
                win[hist] = x_in[(size_t) t * d_inner + ch];
                double sum = 0.0;
                for (int i = 0; i < d_conv; ++i) sum += (double) w_in[(size_t) ch * d_conv + i] * win[i];
                ref_y[(size_t) t * d_inner + ch] = sum / (1.0 + std::exp(-sum));
                for (int i = 0; i < hist; ++i) win[i] = win[i + 1];
                if (t < n_snap) {
                    for (int i = 0; i < hist; ++i) ref_snap[(size_t) t * conv_len + (size_t) ch * hist + i] = win[i];
                }
            }
            for (int i = 0; i < hist; ++i) ref_st[(size_t) ch * hist + i] = win[i];
        }

        ggml_init_params p = { 16u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * t_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row_width, n_rows);
        ggml_tensor * t_x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_inner, n_t);
        ggml_tensor * t_w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, d_inner);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_cache, cache_init.data(), 0, cache_init.size() * sizeof(float));
        ggml_backend_tensor_set(t_x,     x_in.data(),       0, x_in.size() * sizeof(float));
        ggml_backend_tensor_set(t_w,     w_in.data(),       0, w_in.size() * sizeof(float));

        ggml_context * gctx = ggml_init(p);
        ggml_cgraph  * gf   = ggml_new_graph(gctx);

        const size_t r_bytes = (size_t) row_width * sizeof(float);
        ggml_tensor * st_view = ggml_view_2d(gctx, t_cache, conv_len, 1, r_bytes, (size_t) head_row * r_bytes);
        ggml_tensor * packed  = ggml_kda_conv_1(gctx, st_view, t_x, t_w, n_snap);
        ggml_tensor * y_view  = ggml_view_2d(gctx, packed, d_inner, n_t, (size_t) d_inner * sizeof(float), 0);
        ggml_tensor * s_new   = ggml_view_2d(gctx, packed, conv_len, 1, (size_t) conv_len * sizeof(float),
                                             (size_t) d_inner * (size_t) n_t * sizeof(float));
        ggml_tensor * dst_st  = ggml_view_2d(gctx, t_cache, conv_len, 1, r_bytes, (size_t) head_row * r_bytes);
        ggml_build_forward_expand(gf, ggml_cpy(gctx, s_new, dst_st));
        ggml_tensor * y_out   = ggml_cont(gctx, y_view);
        ggml_build_forward_expand(gf, y_out);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        CHECK(ggml_gallocr_alloc_graph(ga, gf), "[%s] kda_conv_1 alloc_graph failed", bname);
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "[%s] kda_conv_1 graph_compute failed", bname);

        std::vector<float> got_y((size_t) n_t * d_inner);
        std::vector<float> got_cache((size_t) n_rows * row_width);
        ggml_backend_tensor_get(y_out,   got_y.data(),     0, got_y.size() * sizeof(float));
        ggml_backend_tensor_get(t_cache, got_cache.data(), 0, got_cache.size() * sizeof(float));
        std::vector<float> got_st(got_cache.begin() + (size_t) head_row * row_width,
                                  got_cache.begin() + (size_t) head_row * row_width + conv_len);

        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "[%s] kda_conv_1 y n_t=%d", bname, n_t);
        compare_f32_vs_f64(lbl, got_y, ref_y, 1e-4, 1e-4);
        std::snprintf(lbl, sizeof(lbl), "[%s] kda_conv_1 state_inplace n_t=%d", bname, n_t);
        compare_f32_vs_f64(lbl, got_st, ref_st, 1e-5, 1e-5);
        // Verify trailing PLE tail bytes in the same cache row were not clobbered!
        for (int i = conv_len; i < row_width; ++i) {
            CHECK(got_cache[(size_t) head_row * row_width + i] == cache_init[(size_t) head_row * row_width + i],
                  "[%s] kda_conv_1 clobbered tail element %d", bname, i);
        }
        if (n_snap > 0) {
            std::vector<float> got_snap((size_t) n_snap * conv_len);
            ggml_backend_tensor_get(packed, got_snap.data(),
                                    (size_t) (d_inner * n_t + conv_len) * sizeof(float),
                                    got_snap.size() * sizeof(float));
            std::snprintf(lbl, sizeof(lbl), "[%s] kda_conv_1 snapshots n_t=%d", bname, n_t);
            compare_f32_vs_f64(lbl, got_snap, ref_snap, 1e-5, 1e-5);
        }

        ggml_gallocr_free(ga);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Part B: KDA_STEP + CPY in-place state write (S=128, H=4, H_k=2, scalar_g)
    const int S = 128, H = 4, H_k = 2;
    const float eps = 1e-6f;
    const float scale = 1.0f / std::sqrt((float) S);
    auto st_init = make_random_f32((size_t) S * S * H, 24500u, 0.2f);
    auto q_in    = make_random_f32((size_t) S * H_k,   24510u, 0.5f);
    auto k_in    = make_random_f32((size_t) S * H_k,   24520u, 0.5f);
    auto v_in    = make_random_f32((size_t) S * H,     24530u, 0.5f);
    auto g_in    = make_random_f32((size_t) H,         24540u, 0.5f);
    auto b_in    = make_random_f32((size_t) H,         24550u, 0.5f);

    std::vector<double> ref_o((size_t) S * H, 0.0);
    std::vector<double> ref_s((size_t) S * S * H, 0.0);
    for (int h = 0; h < H; ++h) {
        const int hk = h % H_k;
        double qq = 0.0, kk = 0.0;
        for (int i = 0; i < S; ++i) {
            qq += (double) q_in[(size_t) hk * S + i] * q_in[(size_t) hk * S + i];
            kk += (double) k_in[(size_t) hk * S + i] * k_in[(size_t) hk * S + i];
        }
        const double qd = std::sqrt(qq + eps), kd = std::sqrt(kk + eps);
        const double eg = std::exp((double) g_in[h]);
        const double bt = 1.0 / (1.0 + std::exp(-(double) b_in[h]));
        std::vector<double> qn(S), kn(S);
        for (int i = 0; i < S; ++i) {
            qn[i] = (double) q_in[(size_t) hk * S + i] * ((double) scale / qd);
            kn[i] = (double) k_in[(size_t) hk * S + i] / kd;
        }
        for (int r = 0; r < S; ++r) {
            double kst = 0.0;
            for (int c = 0; c < S; ++c) {
                const double sv = (double) st_init[((size_t) h * S + c) * S + r] * eg;
                kst += sv * kn[c];
            }
            const double coef = bt * ((double) v_in[(size_t) h * S + r] - kst);
            double oo = 0.0;
            for (int c = 0; c < S; ++c) {
                const double ns = (double) st_init[((size_t) h * S + c) * S + r] * eg + coef * kn[c];
                ref_s[((size_t) h * S + c) * S + r] = ns;
                oo += ns * qn[c];
            }
            ref_o[(size_t) h * S + r] = oo;
        }
    }

    {
        ggml_init_params p = { 16u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * t_s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, 1);
        ggml_tensor * t_q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, 1, 1);
        ggml_tensor * t_k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, 1, 1);
        ggml_tensor * t_v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, 1, 1);
        ggml_tensor * t_g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, 1, 1);
        ggml_tensor * t_b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, 1, 1, 1);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_s, st_init.data(), 0, st_init.size() * sizeof(float));
        ggml_backend_tensor_set(t_q, q_in.data(),    0, q_in.size() * sizeof(float));
        ggml_backend_tensor_set(t_k, k_in.data(),    0, k_in.size() * sizeof(float));
        ggml_backend_tensor_set(t_v, v_in.data(),    0, v_in.size() * sizeof(float));
        ggml_backend_tensor_set(t_g, g_in.data(),    0, g_in.size() * sizeof(float));
        ggml_backend_tensor_set(t_b, b_in.data(),    0, b_in.size() * sizeof(float));

        ggml_context * gctx = ggml_init(p);
        ggml_cgraph  * gf   = ggml_new_graph(gctx);
        ggml_tensor * packed = ggml_kda_step(gctx, t_s, t_q, t_k, t_v, t_g, t_b, eps, scale);
        ggml_tensor * o_view = ggml_view_2d(gctx, packed, S, H, (size_t) S * sizeof(float), 0);
        ggml_tensor * s_new  = ggml_view_4d(gctx, packed, S, S, H, 1,
                                            (size_t) S * sizeof(float), (size_t) S * S * sizeof(float),
                                            (size_t) S * S * H * sizeof(float), (size_t) S * H * sizeof(float));
        ggml_build_forward_expand(gf, ggml_cpy(gctx, s_new, ggml_view_1d(gctx, t_s, (int64_t) S * S * H, 0)));
        ggml_tensor * o_out = ggml_cont(gctx, o_view);
        ggml_build_forward_expand(gf, o_out);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        CHECK(ggml_gallocr_alloc_graph(ga, gf), "[%s] kda_step_inplace alloc_graph failed", bname);
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "[%s] kda_step_inplace graph_compute failed", bname);

        std::vector<float> got_o((size_t) S * H);
        std::vector<float> got_s((size_t) S * S * H);
        ggml_backend_tensor_get(o_out, got_o.data(), 0, got_o.size() * sizeof(float));
        ggml_backend_tensor_get(t_s,   got_s.data(), 0, got_s.size() * sizeof(float));

        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "[%s] kda_step_inplace out", bname);
        compare_f32_vs_f64(lbl, got_o, ref_o, 1e-4, 1e-4);
        std::snprintf(lbl, sizeof(lbl), "[%s] kda_step_inplace state", bname);
        compare_f32_vs_f64(lbl, got_s, ref_s, 1e-4, 1e-4);

        ggml_gallocr_free(ga);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("  [%s] 13. Single-Stream KDA Conv + In-Place KDA_CONV/KDA_STEP CPY: ok\n", bname);
}

// ============================================================================
// 14. Qwen4Exp Q8_0 HC Down/Up + 11-Node MoE+ShExp+HC Combine Fusion
// ============================================================================

static void test_q4x_hc_q8_0_and_moe_shexp_hc_combine(ggml_backend_t backend, const char * bname) {
    const int n_embd = 256;
    const int hc     = 4;
    const int K_down = n_embd * hc;
    const int n_down = 64;
    const int nt     = 2;

    const ggml_type_traits * tt_q8   = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const ggml_type_traits * tt_bf16 = ggml_get_type_traits(GGML_TYPE_BF16);

    auto quantize_rows = [](const ggml_type_traits * tt, ggml_type type, const std::vector<float> & w_f32,
                            int n_rows, int n_cols, std::vector<uint8_t> & q_out, std::vector<float> & deq_out) {
        const size_t rb = ggml_row_size(type, n_cols);
        q_out.resize((size_t) n_rows * rb);
        deq_out.resize((size_t) n_rows * n_cols);
        for (int r = 0; r < n_rows; ++r) {
            tt->from_float_ref(w_f32.data() + (size_t) r * n_cols, q_out.data() + (size_t) r * rb, n_cols);
            tt->to_float(q_out.data() + (size_t) r * rb, deq_out.data() + (size_t) r * n_cols, n_cols);
        }
    };

    auto xn_f32   = make_random_f32((size_t) K_down * nt, 25100u, 0.5f);
    auto wd_f32   = make_random_f32((size_t) n_down * K_down, 25110u, 0.2f);
    auto wi_f32   = make_random_f32((size_t) hc * K_down, 25120u, 0.2f);
    auto wu_f32   = make_random_f32((size_t) K_down * n_down, 25130u, 0.2f);
    std::vector<uint8_t> wd_q8, wi_bf16, wu_q8;
    std::vector<float>   wd_deq, wi_deq, wu_deq;
    quantize_rows(tt_q8,   GGML_TYPE_Q8_0, wd_f32, n_down, K_down, wd_q8,   wd_deq);
    quantize_rows(tt_bf16, GGML_TYPE_BF16, wi_f32, hc,     K_down, wi_bf16, wi_deq);
    quantize_rows(tt_q8,   GGML_TYPE_Q8_0, wu_f32, K_down, n_down, wu_q8,   wu_deq);

    std::vector<float> w_mean((size_t) hc * nt, 1.0f / (float) hc);
    auto R_in     = make_random_f32((size_t) n_embd * hc * nt, 25200u, 0.5f);
    auto moe_in   = make_random_f32((size_t) n_embd * nt,      25210u, 0.5f);
    auto shexp_in = make_random_f32((size_t) n_embd * nt,      25220u, 0.5f);
    auto sgate_in = make_random_f32((size_t) nt,               25230u, 0.5f);

    // Reference: HC down (Q8_0) + scale + SiLU + inject (BF16) -> HC up (Q8_0) + sigmoid + mul + mean -> MoE + ShExp + HC combine
    std::vector<double> ref_lo((size_t) n_down * nt, 0.0);
    std::vector<double> ref_inj((size_t) hc * nt, 0.0);
    std::vector<double> ref_x((size_t) n_embd * nt, 0.0);
    std::vector<double> ref_R((size_t) n_embd * hc * nt, 0.0);
    for (int t = 0; t < nt; ++t) {
        for (int r = 0; r < n_down; ++r) {
            double v = 0.0;
            for (int k = 0; k < K_down; ++k) v += (double) wd_deq[(size_t) r * K_down + k] * (double) xn_f32[(size_t) t * K_down + k];
            v /= (double) hc;
            ref_lo[(size_t) t * n_down + r] = v / (1.0 + std::exp(-v));
        }
        for (int c = 0; c < hc; ++c) {
            double v = 0.0;
            for (int k = 0; k < K_down; ++k) v += (double) wi_deq[(size_t) c * K_down + k] * (double) xn_f32[(size_t) t * K_down + k];
            ref_inj[(size_t) t * hc + c] = v;
        }
        for (int e = 0; e < n_embd; ++e) {
            double acc = 0.0;
            for (int c = 0; c < hc; ++c) {
                const int row = c * n_embd + e;
                double d = 0.0;
                for (int k = 0; k < n_down; ++k) d += (double) wu_deq[(size_t) row * n_down + k] * ref_lo[(size_t) t * n_down + k];
                const double g = 1.0 / (1.0 + std::exp(-d));
                acc += (1.0 / (double) hc) * (double) xn_f32[(size_t) t * K_down + row] * g;
            }
            ref_x[(size_t) t * n_embd + e] = acc;
        }
        const double g_sh = 1.0 / (1.0 + std::exp(-(double) sgate_in[t]));
        for (int c = 0; c < hc; ++c) {
            const double g_hc = 2.0 / (1.0 + std::exp(-ref_inj[(size_t) t * hc + c] / (double) hc));
            for (int e = 0; e < n_embd; ++e) {
                const double y = (double) moe_in[(size_t) t * n_embd + e] + (double) shexp_in[(size_t) t * n_embd + e] * g_sh;
                const size_t idx = ((size_t) t * hc + (size_t) c) * n_embd + e;
                ref_R[idx] = (double) R_in[idx] + g_hc * y;
            }
        }
    }

    ggml_init_params p = { 32u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * t_xn    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K_down, nt);
    ggml_tensor * t_wd    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, K_down, n_down);
    ggml_tensor * t_wi    = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K_down, hc);
    ggml_tensor * t_wu    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_down, K_down);
    ggml_tensor * t_wm    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,  1, hc, nt);
    ggml_tensor * t_R     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,  n_embd, hc, nt);
    ggml_tensor * t_moe   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  n_embd, nt);
    ggml_tensor * t_shexp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  n_embd, nt);
    ggml_tensor * t_sgate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  1, nt);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_xn,    xn_f32.data(),   0, xn_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_wd,    wd_q8.data(),    0, wd_q8.size());
    ggml_backend_tensor_set(t_wi,    wi_bf16.data(),  0, wi_bf16.size());
    ggml_backend_tensor_set(t_wu,    wu_q8.data(),    0, wu_q8.size());
    ggml_backend_tensor_set(t_wm,    w_mean.data(),   0, w_mean.size() * sizeof(float));
    ggml_backend_tensor_set(t_R,     R_in.data(),     0, R_in.size() * sizeof(float));
    ggml_backend_tensor_set(t_moe,   moe_in.data(),   0, moe_in.size() * sizeof(float));
    ggml_backend_tensor_set(t_shexp, shexp_in.data(), 0, shexp_in.size() * sizeof(float));
    ggml_backend_tensor_set(t_sgate, sgate_in.data(), 0, sgate_in.size() * sizeof(float));

    ggml_context * gctx = ggml_init(p);
    ggml_cgraph  * gf   = ggml_new_graph(gctx);

    ggml_tensor * lo  = ggml_silu(gctx, ggml_scale(gctx, ggml_mul_mat(gctx, t_wd, t_xn), 1.0f / (float) hc));
    ggml_build_forward_expand(gf, lo);
    ggml_tensor * inj = ggml_mul_mat(gctx, t_wi, t_xn);
    ggml_build_forward_expand(gf, inj);
    ggml_tensor * gate  = ggml_sigmoid(gctx, ggml_mul_mat(gctx, t_wu, lo));
    ggml_tensor * gated = ggml_reshape_3d(gctx, ggml_mul(gctx, t_xn, gate), n_embd, hc, nt);
    ggml_tensor * x_out = ggml_dsv4_moe_wsum(gctx, gated, t_wm);
    ggml_build_forward_expand(gf, x_out);

    ggml_tensor * ffn_out = ggml_add(gctx, t_moe, ggml_mul(gctx, t_shexp, ggml_sigmoid(gctx, t_sgate)));
    ggml_tensor * y_3d    = ggml_reshape_3d(gctx, ffn_out, n_embd, 1, nt);
    ggml_build_forward_expand(gf, y_3d);
    ggml_tensor * w_hc    = ggml_reshape_3d(gctx, ggml_scale(gctx, ggml_sigmoid(gctx, ggml_scale(gctx, inj, 1.0f / (float) hc)), 2.0f), 1, hc, nt);
    ggml_tensor * b_hc    = ggml_repeat_4d(gctx, y_3d, n_embd, hc, nt, 1);
    ggml_tensor * R_out   = ggml_add(gctx, t_R, ggml_mul(gctx, b_hc, w_hc));
    ggml_build_forward_expand(gf, R_out);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    CHECK(ggml_gallocr_alloc_graph(ga, gf), "[%s] q4x_hc_q8_0 alloc_graph failed", bname);
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "[%s] q4x_hc_q8_0 graph_compute failed", bname);

    std::vector<float> got_x((size_t) n_embd * nt);
    std::vector<float> got_R((size_t) n_embd * hc * nt);
    ggml_backend_tensor_get(x_out, got_x.data(), 0, got_x.size() * sizeof(float));
    ggml_backend_tensor_get(R_out, got_R.data(), 0, got_R.size() * sizeof(float));

    char lbl[160];
    std::snprintf(lbl, sizeof(lbl), "[%s] q4x_hc_q8_0 x_out", bname);
    compare_f32_vs_f64(lbl, got_x, ref_x, 2e-2, 2e-2);
    std::snprintf(lbl, sizeof(lbl), "[%s] q4x_moe_shexp_hc_combine R_out", bname);
    compare_f32_vs_f64(lbl, got_R, ref_R, 5e-3, 5e-3);

    ggml_gallocr_free(ga);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("  [%s] 14. Qwen4Exp Q8_0 HC Down/Up + 11-Node MoE+ShExp+HC Combine: ok\n", bname);
}

// ============================================================================
// 15. Native Q4_K 3D MoE MUL_MAT_ID + Q8_0 Super-Expert Bypass + lb.bias
// ============================================================================

static void test_native_q4k_moe_se_and_bias(ggml_backend_t backend, const char * bname) {
    const int d_in = 256, d_out = 128, n_exp = 8, n_se = 2, n_used = 4, n_tok = 2;
    const std::vector<int32_t> se_ids = { 1, 5 };
    const std::vector<int32_t> ids = { 0, 1, 3, 5,  2, 5, 6, 7 };

    const ggml_type_traits * tt_q4k = ggml_get_type_traits(GGML_TYPE_Q4_K);
    const ggml_type_traits * tt_q8  = ggml_get_type_traits(GGML_TYPE_Q8_0);
    auto quantize_3d = [](const ggml_type_traits * tt, ggml_type type, const std::vector<float> & w_f32,
                          int n_slices, int n_rows, int n_cols, std::vector<uint8_t> & q_out, std::vector<float> & deq_out) {
        const size_t rb = ggml_row_size(type, n_cols);
        const int total_rows = n_slices * n_rows;
        q_out.resize((size_t) total_rows * rb);
        deq_out.resize((size_t) total_rows * n_cols);
        for (int r = 0; r < total_rows; ++r) {
            tt->from_float_ref(w_f32.data() + (size_t) r * n_cols, q_out.data() + (size_t) r * rb, n_cols);
            tt->to_float(q_out.data() + (size_t) r * rb, deq_out.data() + (size_t) r * n_cols, n_cols);
        }
    };

    auto w_q4k_f32 = make_random_f32((size_t) n_exp * d_out * d_in, 26100u, 0.25f);
    auto w_se_f32  = make_random_f32((size_t) n_se  * d_out * d_in, 26200u, 0.25f);
    auto bias_f32  = make_random_f32((size_t) n_exp * d_out,        26300u, 0.15f);
    auto x_f32     = make_random_f32((size_t) n_tok * n_used * d_in, 26400u, 0.5f);

    std::vector<uint8_t> w_q4k_q, w_se_q;
    std::vector<float>   w_q4k_deq, w_se_deq;
    quantize_3d(tt_q4k, GGML_TYPE_Q4_K, w_q4k_f32, n_exp, d_out, d_in, w_q4k_q, w_q4k_deq);
    quantize_3d(tt_q8,  GGML_TYPE_Q8_0, w_se_f32,  n_se,  d_out, d_in, w_se_q,  w_se_deq);

    // Reference matches build_littlebit_mm_id:
    //   y_base = Q4_K[e] @ x + bias[e]; if e == se_ids[slot], replace with Q8_0_SE[slot] @ x.
    std::vector<double> ref((size_t) n_tok * n_used * d_out, 0.0);
    for (int t = 0; t < n_tok; ++t) {
        for (int u = 0; u < n_used; ++u) {
            const int e = ids[(size_t) t * n_used + u];
            int se_slot = -1;
            for (int s = 0; s < n_se; ++s) {
                if (se_ids[s] == e) { se_slot = s; break; }
            }
            const float * xp = x_f32.data() + ((size_t) t * n_used + u) * d_in;
            for (int r = 0; r < d_out; ++r) {
                double acc = 0.0;
                if (se_slot >= 0) {
                    const float * wp = w_se_deq.data() + ((size_t) se_slot * d_out + r) * d_in;
                    for (int k = 0; k < d_in; ++k) acc += (double) wp[k] * (double) xp[k];
                } else {
                    const float * wp = w_q4k_deq.data() + ((size_t) e * d_out + r) * d_in;
                    for (int k = 0; k < d_in; ++k) acc += (double) wp[k] * (double) xp[k];
                    acc += (double) bias_f32[(size_t) e * d_out + r];
                }
                ref[((size_t) t * n_used + u) * d_out + r] = acc;
            }
        }
    }

    ggml_init_params p = { 32u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * t_w     = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, d_in, d_out, n_exp);
    ggml_tensor * t_se_w  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, d_in, d_out, n_se);
    ggml_tensor * t_se_id = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_se);
    ggml_tensor * t_bias  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  d_out, n_exp);
    ggml_tensor * t_x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,  d_in, n_used, n_tok);
    ggml_tensor * t_ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,  n_used, n_tok);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_w,     w_q4k_q.data(),  0, w_q4k_q.size());
    ggml_backend_tensor_set(t_se_w,  w_se_q.data(),   0, w_se_q.size());
    ggml_backend_tensor_set(t_se_id, se_ids.data(),   0, se_ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_bias,  bias_f32.data(), 0, bias_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_x,     x_f32.data(),    0, x_f32.size() * sizeof(float));
    ggml_backend_tensor_set(t_ids,   ids.data(),      0, ids.size() * sizeof(int32_t));

    ggml_context * gctx = ggml_init(p);
    ggml_cgraph  * gf   = ggml_new_graph(gctx);

    ggml_tensor * y        = ggml_mul_mat_id(gctx, t_w, t_x, t_ids);
    ggml_tensor * ids_flat = ggml_reshape_1d(gctx, t_ids, n_used * n_tok);
    ggml_tensor * bias_sel = ggml_reshape_3d(gctx, ggml_get_rows(gctx, t_bias, ids_flat), d_out, n_used, n_tok);
    y = ggml_add(gctx, y, bias_sel);
    ggml_tensor * se_slots = ggml_super_expert_route_ids(gctx, t_ids, t_se_id);
    ggml_tensor * y_se     = ggml_mul_mat_id(gctx, t_se_w, t_x, se_slots);
    ggml_build_forward_expand(gf, y);
    ggml_build_forward_expand(gf, y_se);
    ggml_tensor * se_mask  = ggml_super_expert_route_mask(gctx, t_ids, t_se_id);
    ggml_tensor * m_se     = ggml_mul(gctx, y_se, se_mask);
    ggml_tensor * inv_mask = ggml_scale_bias(gctx, se_mask, -1.0f, 1.0f);
    ggml_tensor * m_low    = ggml_mul(gctx, y, inv_mask);
    ggml_tensor * y_out    = ggml_add(gctx, m_se, m_low);
    ggml_build_forward_expand(gf, y_out);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    CHECK(ggml_gallocr_alloc_graph(ga, gf), "[%s] native_q4k_se_bias alloc_graph failed", bname);
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "[%s] native_q4k_se_bias graph_compute failed", bname);

    std::vector<float> got((size_t) n_tok * n_used * d_out);
    ggml_backend_tensor_get(y_out, got.data(), 0, got.size() * sizeof(float));
    char lbl[160];
    std::snprintf(lbl, sizeof(lbl), "[%s] native_q4k_se_bias", bname);
    compare_f32_vs_f64(lbl, got, ref, 1.5e-2, 1.5e-2);

    ggml_gallocr_free(ga);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("  [%s] 15. Native Q4_K 3D MoE + Q8_0 Super-Expert Bypass + lb.bias: ok\n", bname);
}

// ============================================================================
// 16. Zero-Compute Skip-Expert Negative ID Sentinel (e == -1) on FLUTE, QTIP, E8
// ============================================================================

static void test_skip_expert_neg_id(ggml_backend_t backend, const char * bname) {
    const int d_in = 128, d_out = 32, n_expert = 4, n_used = 2, n_tok = 3, gs = 64;
    const auto X = make_random_f32((size_t) n_tok * d_in, 8801u);
    const std::vector<int32_t> ids = { 0, -1, -1, 2, 3, -1 };

    // (a) FLUTE 4b & 6b with e = -1 skip sentinel
    for (int bits : { 4, 6 }) {
        const int packed_c  = (d_in * bits) / 8;
        const int n_groups  = d_in / gs;
        const int lut_elems = (int) llama_flute_lut_elems(bits);
        std::vector<uint8_t>  packed_all((size_t) n_expert * d_out * packed_c);
        std::vector<uint16_t> scales_all((size_t) n_expert * d_out * n_groups);
        std::vector<float>    vec_lut;
        std::vector<std::vector<float>> W_hat((size_t) n_expert);
        for (int e = 0; e < n_expert; ++e) {
            auto We = make_random_f32((size_t) d_out * d_in, 8810u + (uint32_t) e + (uint32_t) bits * 31u);
            auto fl = llama_flute_pack_lut_weights(We.data(), d_out, d_in, bits, gs, nullptr);
            if (e == 0) vec_lut = fl.vec_lut;
            std::memcpy(packed_all.data() + (size_t) e * d_out * packed_c, fl.packed_weights.data(), (size_t) d_out * packed_c);
            std::memcpy(scales_all.data() + (size_t) e * d_out * n_groups, fl.scales_f16.data(), (size_t) d_out * n_groups * sizeof(uint16_t));
            W_hat[(size_t) e].resize((size_t) d_out * d_in);
            llama_flute_dequant(fl, W_hat[(size_t) e].data());
        }
        std::vector<double> ref((size_t) n_tok * n_used * d_out, 0.0);
        for (int t = 0; t < n_tok; ++t) {
            for (int s = 0; s < n_used; ++s) {
                const int e = ids[(size_t) t * n_used + s];
                if (e < 0 || e >= n_expert) continue;
                for (int r = 0; r < d_out; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < d_in; ++c) {
                        acc += (double) W_hat[(size_t) e][(size_t) r * d_in + c] * (double) X[(size_t) t * d_in + c];
                    }
                    ref[((size_t) t * n_used + s) * d_out + r] = acc;
                }
            }
        }
        ggml_init_params p = { 8u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * tp   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  packed_c, d_out, n_expert);
        ggml_tensor * ts   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_groups, d_out, n_expert);
        ggml_tensor * tlut = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, lut_elems);
        ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1, n_tok);
        ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(tp,   packed_all.data(), 0, packed_all.size());
        ggml_backend_tensor_set(ts,   scales_all.data(), 0, scales_all.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(tlut, vec_lut.data(),    0, vec_lut.size() * sizeof(float));
        ggml_backend_tensor_set(tx,   X.data(),          0, X.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(),        0, ids.size() * sizeof(int32_t));
        ggml_context * gctx = ggml_init(p);
        ggml_cgraph  * gf   = ggml_new_graph(gctx);
        ggml_tensor  * y    = ggml_flute_lut_mul_mat_id(gctx, tp, ts, tlut, tx, tids, nullptr, nullptr, bits, gs);
        ggml_build_forward_expand(gf, y);
        std::vector<float> got = run_graph_f32(backend, gf, y);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "[%s] skip_neg_id flute_%db", bname, bits);
        compare_f32_vs_f64(lbl, got, ref, 1e-3, 1e-3);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // (b) QTIP R=4 & R=6 with e = -1 skip sentinel
    for (int R : { 4, 6 }) {
        const int L = 10, qgs = 128;
        const int row_bytes = (d_in * R + 7) / 8;
        const int n_groups  = d_in / qgs;
        std::vector<uint8_t>  packed_all((size_t) n_expert * d_out * row_bytes);
        std::vector<uint16_t> scales_all((size_t) n_expert * d_out * n_groups);
        std::vector<uint16_t> init_all  ((size_t) n_expert * d_out * n_groups);
        std::vector<float>    cb;
        std::vector<std::vector<float>> W_hat((size_t) n_expert);
        for (int e = 0; e < n_expert; ++e) {
            auto We = make_random_f32((size_t) d_out * d_in, 8910u + (uint32_t) e * 13u + (uint32_t) R * 7u);
            auto qt = llama_qtip_trellis_quantize(We.data(), d_out, d_in, L, R, qgs);
            if (e == 0) cb = qt.codebook;
            std::memcpy(packed_all.data() + (size_t) e * d_out * row_bytes, qt.packed_bits.data(), (size_t) d_out * row_bytes);
            std::memcpy(scales_all.data() + (size_t) e * d_out * n_groups,  qt.scales_f16.data(),  (size_t) d_out * n_groups * sizeof(uint16_t));
            std::memcpy(init_all.data()   + (size_t) e * d_out * n_groups,  qt.init_states.data(), (size_t) d_out * n_groups * sizeof(uint16_t));
            W_hat[(size_t) e].resize((size_t) d_out * d_in);
            llama_qtip_trellis_dequant(qt, W_hat[(size_t) e].data());
        }
        std::vector<double> ref((size_t) n_tok * n_used * d_out, 0.0);
        for (int t = 0; t < n_tok; ++t) {
            for (int s = 0; s < n_used; ++s) {
                const int e = ids[(size_t) t * n_used + s];
                if (e < 0 || e >= n_expert) continue;
                for (int r = 0; r < d_out; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < d_in; ++c) {
                        acc += (double) W_hat[(size_t) e][(size_t) r * d_in + c] * (double) X[(size_t) t * d_in + c];
                    }
                    ref[((size_t) t * n_used + s) * d_out + r] = acc;
                }
            }
        }
        ggml_init_params p = { 8u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * tp   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  row_bytes, d_out, n_expert);
        ggml_tensor * ts   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_groups,  d_out, n_expert);
        ggml_tensor * ti   = ggml_new_tensor_3d(ctx, GGML_TYPE_I16, n_groups,  d_out, n_expert);
        ggml_tensor * tcb  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) cb.size());
        ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1, n_tok);
        ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(tp,   packed_all.data(), 0, packed_all.size());
        ggml_backend_tensor_set(ts,   scales_all.data(), 0, scales_all.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(ti,   init_all.data(),   0, init_all.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(tcb,  cb.data(),         0, cb.size() * sizeof(float));
        ggml_backend_tensor_set(tx,   X.data(),          0, X.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(),        0, ids.size() * sizeof(int32_t));
        ggml_context * gctx = ggml_init(p);
        ggml_cgraph  * gf   = ggml_new_graph(gctx);
        ggml_tensor  * y    = ggml_qtip_mul_mat_id(gctx, tp, ts, ti, tcb, tx, tids, d_in, L, R, qgs);
        ggml_build_forward_expand(gf, y);
        std::vector<float> got = run_graph_f32(backend, gf, y);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "[%s] skip_neg_id qtip_r%d", bname, R);
        compare_f32_vs_f64(lbl, got, ref, 1e-3, 1e-3);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // (c) NestQuant E8 q=2 with e = -1 skip sentinel (non-Vulkan backends)
    if (std::strncmp(bname, "Vulkan", 6) != 0) {
        const int q = 2, e8_gs = 64;
        const int n_blks8  = d_in / 8;
        const int n_groups = d_in / e8_gs;
        std::vector<llama_nestquant_e8_packed> experts((size_t) n_expert);
        std::vector<uint8_t>  codes_all((size_t) n_expert * d_out * n_blks8);
        std::vector<uint16_t> scales_all((size_t) n_expert * d_out * n_groups);
        for (int e = 0; e < n_expert; ++e) {
            auto We = make_random_f32((size_t) d_out * d_in, 8960u + (uint32_t) e * 17u);
            experts[(size_t) e] = llama_nestquant_e8_pack(We.data(), d_out, d_in, q, e8_gs, 0);
            std::memcpy(codes_all.data()  + (size_t) e * d_out * n_blks8,  experts[(size_t) e].codes_q2.data(),   (size_t) d_out * n_blks8);
            std::memcpy(scales_all.data() + (size_t) e * d_out * n_groups, experts[(size_t) e].scales_f16.data(), (size_t) d_out * n_groups * sizeof(uint16_t));
        }
        std::vector<double> ref((size_t) n_tok * n_used * d_out, 0.0);
        for (int t = 0; t < n_tok; ++t) {
            for (int s = 0; s < n_used; ++s) {
                const int e = ids[(size_t) t * n_used + s];
                if (e < 0 || e >= n_expert) continue;
                std::vector<double> y_e((size_t) d_out, 0.0);
                llama_nestquant_e8_matmul_ref(experts[(size_t) e], X.data() + (size_t) t * d_in, 1, y_e.data(), true);
                std::memcpy(ref.data() + ((size_t) t * n_used + s) * d_out, y_e.data(), (size_t) d_out * sizeof(double));
            }
        }
        ggml_init_params p = { 8u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * tc   = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  n_blks8,  d_out, n_expert);
        ggml_tensor * ts   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_groups, d_out, n_expert);
        ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, 1, n_tok);
        ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(tc,   codes_all.data(),  0, codes_all.size());
        ggml_backend_tensor_set(ts,   scales_all.data(), 0, scales_all.size() * sizeof(uint16_t));
        ggml_backend_tensor_set(tx,   X.data(),          0, X.size() * sizeof(float));
        ggml_backend_tensor_set(tids, ids.data(),        0, ids.size() * sizeof(int32_t));
        ggml_context * gctx = ggml_init(p);
        ggml_cgraph  * gf   = ggml_new_graph(gctx);
        ggml_tensor  * y    = ggml_nestquant_e8_mul_mat_id(gctx, tc, ts, tx, tids, nullptr, nullptr, q, e8_gs, 0);
        ggml_build_forward_expand(gf, y);
        std::vector<float> got = run_graph_f32(backend, gf, y);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "[%s] skip_neg_id nestquant_e8_q2", bname);
        compare_f32_vs_f64(lbl, got, ref, 1e-3, 1e-3);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    std::printf("  [%s] 16. Zero-Compute Skip-Expert Negative ID Sentinel (e=-1 on FLUTE 4b/6b, QTIP R=4/6 & NestQuant E8): ok\n", bname);
}

static void run_all_on_backend(ggml_backend_t backend, const char * bname) {
    std::printf("Running NestQuant E8 + FLUTE + QTIP + SVDQuant GGML op tests on backend: %s\n", bname);
    const bool is_vulkan = (std::strncmp(bname, "Vulkan", 6) == 0);
    const bool is_kiln   = (std::strncmp(bname, "KILN", 4) == 0);
    if (!is_vulkan && !is_kiln) {
        test_nestquant_e8_2d(backend, bname);
        test_nestquant_e8_id(backend, bname);
    }
    test_flute_2d(backend, bname);
    test_flute_id(backend, bname);
    test_qtip_2d(backend, bname);
    test_qtip_id(backend, bname);
    if (is_kiln) {
        std::printf("  [%s] note: tests 1-2 (NestQuant E8) and 7-16 (HC/SE/ZAYA/KDA/native-Q4K suites) are skipped on KILN\n", bname);
        return;
    }
    test_q4x_hc_up_aliasing(backend, bname);
    test_qtip_id_se_bias(backend, bname);
    test_qtip_r4_zaya_v95(backend, bname);
    test_flute_4b_zaya_v95(backend, bname);
    test_flute_4b_gate_up_swiglu(backend, bname);
    test_qtip_gen_gate_up_swiglu(backend, bname);
    test_kda_conv_1_and_inplace_kda_step(backend, bname);
    test_q4x_hc_q8_0_and_moe_shexp_hc_combine(backend, bname);
    test_native_q4k_moe_se_and_bias(backend, bname);
    test_skip_expert_neg_id(backend, bname);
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
    if (!gpu_dev) {
        gpu_dev = ggml_backend_dev_by_name("KILN0");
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
        std::fprintf(stderr, "test-nestquant-flute-ggml: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("test-nestquant-flute-ggml: ALL OK\n");
    return 0;
}
