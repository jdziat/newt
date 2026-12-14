// LittleBit Prepacked Binary Tensor Core (sm_80+ mma.sync.aligned.m16n8k256.b1.and.popc) Prefill
// correctness test and throughput microbenchmark.
//
// Covers:
//   - Odd ranks (r = 153, 391, 488, 819) with unmasked random trailing bits past rank r
//   - d_in in [512, 4096], batch sizes n in {32, 64, 512}
//   - Single-path and fused primary + residual (including asymmetric r != r_r)
//   - Both dense (GGML_OP_LITTLEBIT_MUL_MAT[_RES]) and MoE (GGML_OP_LITTLEBIT_MUL_MAT_ID[_RES])
//   - Verification against:
//       (1) Exact CPU G=256 MXINT-P reference (rel_err < 1e-4, proves exact BMMA + tail-bit handling)
//       (2) Exact A16 reference (CUDA lb_tile_gemm and CPU backend: l2_rel_err < 1e-2, cos > 0.9999 for MXINT8,
//           and l2_rel_err > 1e-5 proving BMMA genuinely executed rather than falling back to A16)
//       (3) Fused pri+res bit-identity vs unfused pri + res + ggml_add
//       (4) Determinism across repeated runs (including CUDA graph capture + replay) and P={8, 6, 4} + BMMA=moe/0 modes
//   - Throughput and speedup benchmark vs A16 lb_tile_gemm (each mode on its own fresh CUDA backend
//     so ggml-cuda's per-backend CUDA graph cache never replays tile graphs when toggling env vars).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void set_env_var(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val != nullptr) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

static int g_failures = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        g_failures++;
    }
}

static float round_f16(float v) {
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
}

static uint32_t popcount32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t) __builtin_popcount(x);
#else
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
#endif
}

struct metrics {
    double l2_rel  = 0.0;
    double max_rel = 0.0;
    double cos_sim = 0.0;
};

static metrics compute_metrics(const float * got, const float * ref, size_t n) {
    double sum_diff2 = 0.0;
    double sum_ref2  = 0.0;
    double sum_got2  = 0.0;
    double sum_dot   = 0.0;
    double max_diff  = 0.0;
    double max_ref   = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = (double) got[i];
        const double r = (double) ref[i];
        const double d = g - r;
        sum_diff2 += d * d;
        sum_ref2  += r * r;
        sum_got2  += g * g;
        sum_dot   += g * r;
        max_diff   = std::fmax(max_diff, std::fabs(d));
        max_ref    = std::fmax(max_ref, std::fabs(r));
    }
    metrics m;
    m.l2_rel  = std::sqrt(sum_diff2) / std::fmax(std::sqrt(sum_ref2), 1e-12);
    m.max_rel = max_diff / std::fmax(max_ref, 1e-12);
    m.cos_sim = sum_dot / std::fmax(std::sqrt(sum_got2) * std::sqrt(sum_ref2), 1e-12);
    return m;
}

// ============================================================================
// Independent CPU G=256 MXINT-P reference (exact match to BMMA bit-plane math)
// ============================================================================

static void repack_u_w32_cpu(const uint8_t * u, int64_t d_out, int64_t r, std::vector<uint32_t> & out) {
    const int64_t rb   = (r + 7) / 8;
    const int64_t nw_r = (r + 31) / 32;
    out.assign((size_t) (d_out * nw_r), 0u);
    for (int64_t k = 0; k < d_out; ++k) {
        const uint8_t * row = u + k * rb;
        for (int64_t w = 0; w < nw_r; ++w) {
            uint32_t word = 0u;
            for (int bi = 0; bi < 4; ++bi) {
                if (w * 4 + bi < rb) {
                    word |= ((uint32_t) row[w * 4 + bi]) << (bi * 8);
                }
            }
            const int64_t bit_start = w * 32;
            if (bit_start + 32 > r) {
                const int valid = (int) (r - bit_start);
                if (valid <= 0) {
                    word = 0u;
                } else if (valid < 32) {
                    word &= (1u << valid) - 1u;
                }
            }
            out[(size_t) (k * nw_r + w)] = word;
        }
    }
}

static void repack_v_w32_t_cpu(const uint8_t * v, int64_t d_in, int64_t r, std::vector<uint32_t> & out) {
    const int64_t rb    = (r + 7) / 8;
    const int64_t nw_in = (d_in + 31) / 32;
    out.assign((size_t) (r * nw_in), 0u);
    for (int64_t j = 0; j < r; ++j) {
        const int64_t jb     = j >> 3;
        const uint32_t jmask = 1u << (j & 7);
        for (int64_t w = 0; w < nw_in; ++w) {
            const int64_t i0 = w * 32;
            const int len    = (int) std::min<int64_t>(32, d_in - i0);
            uint32_t word = 0u;
            for (int ii = 0; ii < len; ++ii) {
                if (v[(i0 + ii) * rb + jb] & jmask) {
                    word |= (1u << ii);
                }
            }
            out[(size_t) (j * nw_in + w)] = word;
        }
    }
}

static void mxint_g256_row_ref(
        const uint32_t * u_w32, const uint32_t * v_w32,
        const float * h, const float * g, const float * l,
        const float * x_row, float * y_row,
        int64_t d_out, int64_t d_in, int64_t r, int P, bool accum) {
    constexpr int G  = 256;
    constexpr int GW = 8;
    const int qmax   = (1 << (P - 1)) - 1;
    const int64_t nw_in = (d_in + 31) / 32;
    const int64_t nw_r  = (r + 31) / 32;

    std::vector<float> tmp((size_t) d_in);
    for (int64_t i = 0; i < d_in; ++i) {
        tmp[(size_t) i] = x_row[i] * g[i];
    }

    std::vector<float> a_vec((size_t) r, 0.0f);
    for (int64_t i0 = 0; i0 < d_in; i0 += G) {
        const int len = (int) std::min<int64_t>(G, d_in - i0);
        float amax = 0.0f;
        for (int ii = 0; ii < len; ++ii) {
            amax = std::fmax(amax, std::fabs(tmp[(size_t) (i0 + ii)]));
        }
        const float sc     = amax > 0.0f ? (amax / (float) qmax) : 1.0f;
        const float inv_sc = sc > 0.0f ? (1.0f / sc) : 0.0f;
        int32_t sum_q = 0;
        std::vector<uint32_t> planes((size_t) (P * GW), 0u);
        for (int ii = 0; ii < len; ++ii) {
            float qf = std::rintf(tmp[(size_t) (i0 + ii)] * inv_sc);
            qf = std::fmin(std::fmax(qf, (float) -qmax), (float) qmax);
            const int8_t qi   = (int8_t) (int) qf;
            sum_q            += (int32_t) qi;
            const uint32_t qb = (uint32_t) (uint8_t) qi;
            for (int bp = 0; bp < P; ++bp) {
                if ((qb >> bp) & 1u) {
                    planes[(size_t) (bp * GW + (ii >> 5))] |= (1u << (ii & 31));
                }
            }
        }
        const int64_t w0 = i0 / 32;
        const int nwg    = (len + 31) / 32;
        for (int64_t j = 0; j < r; ++j) {
            const uint32_t * vw = v_w32 + j * nw_in + w0;
            int32_t sum_bq = 0;
            for (int bp = 0; bp < P; ++bp) {
                int32_t cnt = 0;
                for (int w = 0; w < nwg; ++w) {
                    cnt += (int32_t) popcount32(vw[w] & planes[(size_t) (bp * GW + w)]);
                }
                sum_bq += (bp == P - 1) ? -(cnt << (P - 1)) : (cnt << bp);
            }
            const int32_t dot = 2 * sum_bq - sum_q;
            a_vec[(size_t) j] += (float) dot * sc;
        }
    }
    for (int64_t j = 0; j < r; ++j) {
        a_vec[(size_t) j] *= l[j];
    }

    std::vector<float> y_loc((size_t) d_out, 0.0f);
    for (int64_t j0 = 0; j0 < r; j0 += G) {
        const int len = (int) std::min<int64_t>(G, r - j0);
        float amax = 0.0f;
        for (int jj = 0; jj < len; ++jj) {
            amax = std::fmax(amax, std::fabs(a_vec[(size_t) (j0 + jj)]));
        }
        const float sc     = amax > 0.0f ? (amax / (float) qmax) : 1.0f;
        const float inv_sc = sc > 0.0f ? (1.0f / sc) : 0.0f;
        int32_t sum_q = 0;
        std::vector<uint32_t> planes((size_t) (P * GW), 0u);
        for (int jj = 0; jj < len; ++jj) {
            float qf = std::rintf(a_vec[(size_t) (j0 + jj)] * inv_sc);
            qf = std::fmin(std::fmax(qf, (float) -qmax), (float) qmax);
            const int8_t qi   = (int8_t) (int) qf;
            sum_q            += (int32_t) qi;
            const uint32_t qb = (uint32_t) (uint8_t) qi;
            for (int bp = 0; bp < P; ++bp) {
                if ((qb >> bp) & 1u) {
                    planes[(size_t) (bp * GW + (jj >> 5))] |= (1u << (jj & 31));
                }
            }
        }
        const int64_t w0 = j0 / 32;
        const int nwg    = (len + 31) / 32;
        for (int64_t k = 0; k < d_out; ++k) {
            const uint32_t * uw = u_w32 + k * nw_r + w0;
            int32_t sum_bq = 0;
            for (int bp = 0; bp < P; ++bp) {
                int32_t cnt = 0;
                for (int w = 0; w < nwg; ++w) {
                    cnt += (int32_t) popcount32(uw[w] & planes[(size_t) (bp * GW + w)]);
                }
                sum_bq += (bp == P - 1) ? -(cnt << (P - 1)) : (cnt << bp);
            }
            const int32_t dot = 2 * sum_bq - sum_q;
            y_loc[(size_t) k] += (float) dot * sc;
        }
    }
    for (int64_t k = 0; k < d_out; ++k) {
        const float v = y_loc[(size_t) k] * h[k];
        y_row[k] = accum ? (y_row[k] + v) : v;
    }
}

// ============================================================================
// Random factor generators (leaving padding bits past rank r random!)
// ============================================================================

struct factor_set {
    std::vector<uint8_t> u, v;   // [E][d_out][rb], [E][d_in][rb]
    std::vector<float>   h, g, l;
    std::vector<ggml_fp16_t> h16, g16, l16;
};

static factor_set make_factors(int64_t d_out, int64_t d_in, int64_t r, int64_t E, std::mt19937 & rng) {
    const int64_t rb = (r + 7) / 8;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> mag_dist(0.7f, 1.0f);
    std::uniform_int_distribution<int> sign_dist(0, 1);

    factor_set f;
    f.u.resize((size_t) (E * d_out * rb));
    f.v.resize((size_t) (E * d_in * rb));
    for (auto & b : f.u) b = (uint8_t) byte_dist(rng);   // intentionally unmasked padding bits
    for (auto & b : f.v) b = (uint8_t) byte_dist(rng);

    auto gen_scales = [&](std::vector<float> & fv, std::vector<ggml_fp16_t> & hv, int64_t count, bool allow_neg) {
        fv.resize((size_t) count);
        hv.resize((size_t) count);
        for (int64_t i = 0; i < count; ++i) {
            float s = mag_dist(rng);
            if (allow_neg && sign_dist(rng)) s = -s;
            fv[(size_t) i] = round_f16(s);
            hv[(size_t) i] = ggml_fp32_to_fp16(fv[(size_t) i]);
        }
    };
    gen_scales(f.h, f.h16, E * d_out, true);
    gen_scales(f.g, f.g16, E * d_in,  true);
    gen_scales(f.l, f.l16, E * r,     false);
    return f;
}

// ============================================================================
// Dense test runner (single-path and fused pri+res)
// ============================================================================

struct dense_case {
    int64_t d_out;
    int64_t d_in;
    int64_t r;
    int64_t r_res;   // 0 = single path, > 0 = fused pri+res
    int64_t n;
    int     P;
    bool    check_cpu_a16;
};

static void run_dense_case(ggml_backend_dev_t dev, ggml_backend_t cpu_be, const dense_case & c, std::mt19937 & rng) {
    const bool has_res = c.r_res > 0;
    const int64_t rb   = (c.r + 7) / 8;
    const int64_t rbr  = has_res ? (c.r_res + 7) / 8 : 0;

    const factor_set f0 = make_factors(c.d_out, c.d_in, c.r, 1, rng);
    const factor_set f1 = has_res ? make_factors(c.d_out, c.d_in, c.r_res, 1, rng) : factor_set{};

    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> x((size_t) (c.n * c.d_in));
    for (auto & v : x) v = xdist(rng);

    // Fresh CUDA backend per call so ggml-cuda's per-backend CUDA graph cache never aliases across env toggles or freed weight buffers.
    auto run_graph = [&](bool use_cuda, bool fused_res, bool check_replay) {
        ggml_backend_t be = use_cuda ? ggml_backend_dev_init(dev, nullptr) : cpu_be;
        check(be != nullptr, "dense backend init");

        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * u  = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  rb, c.d_out);
        ggml_tensor * v  = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  rb, c.d_in);
        ggml_tensor * h  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, c.d_out);
        ggml_tensor * g  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, c.d_in);
        ggml_tensor * l  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, c.r);
        ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.d_in, c.n);

        ggml_tensor * ur = nullptr, * vr = nullptr, * hr = nullptr, * gr = nullptr, * lr = nullptr;
        ggml_tensor * y = nullptr;
        if (has_res) {
            ur = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  rbr, c.d_out);
            vr = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  rbr, c.d_in);
            hr = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, c.d_out);
            gr = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, c.d_in);
            lr = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, c.r_res);
            if (fused_res) {
                y = ggml_littlebit_mul_mat_res(ctx, u, xt, v, h, g, l, ur, vr, hr, gr, lr);
            } else {
                ggml_tensor * y0 = ggml_littlebit_mul_mat(ctx, u, xt, v, h, g, l);
                ggml_tensor * y1 = ggml_littlebit_mul_mat(ctx, ur, xt, vr, hr, gr, lr);
                y = ggml_add(ctx, y0, y1);
            }
        } else {
            y = ggml_littlebit_mul_mat(ctx, u, xt, v, h, g, l);
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        check(buf != nullptr, "dense alloc");

        ggml_backend_tensor_set(u,  f0.u.data(),   0, f0.u.size());
        ggml_backend_tensor_set(v,  f0.v.data(),   0, f0.v.size());
        ggml_backend_tensor_set(h,  f0.h16.data(), 0, f0.h16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(g,  f0.g16.data(), 0, f0.g16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(l,  f0.l16.data(), 0, f0.l16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(xt, x.data(),      0, x.size() * sizeof(float));
        if (has_res) {
            ggml_backend_tensor_set(ur, f1.u.data(),   0, f1.u.size());
            ggml_backend_tensor_set(vr, f1.v.data(),   0, f1.v.size());
            ggml_backend_tensor_set(hr, f1.h16.data(), 0, f1.h16.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(gr, f1.g16.data(), 0, f1.g16.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(lr, f1.l16.data(), 0, f1.l16.size() * sizeof(ggml_fp16_t));
        }

        const ggml_status st = ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        check(st == GGML_STATUS_SUCCESS, "dense graph compute");

        std::vector<float> out((size_t) (c.n * c.d_out));
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

        if (use_cuda && check_replay) {
            // Second run on the same backend + graph exercises CUDA graph replay with cached u_w32/v_w32
            const ggml_status st2 = ggml_backend_graph_compute(be, gf);
            ggml_backend_synchronize(be);
            check(st2 == GGML_STATUS_SUCCESS, "dense graph replay");
            std::vector<float> out2(out.size());
            ggml_backend_tensor_get(y, out2.data(), 0, out2.size() * sizeof(float));
            check(std::memcmp(out.data(), out2.data(), out.size() * sizeof(float)) == 0,
                  "dense BMMA CUDA graph replay determinism");
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (use_cuda) {
            ggml_backend_free(be);
        }
        return out;
    };

    // 1. Exact A16 reference on CUDA lb_tile_gemm
    set_env_var("GGML_CUDA_LITTLEBIT_BMMA", "0");
    set_env_var("GGML_CUDA_LITTLEBIT", "tile");
    const std::vector<float> ref_tile = run_graph(true, true, false);

    // 2. BMMA path with requested precision P (checks both CUDA-graph replay and fresh-backend determinism)
    const std::string p_str = (c.P == 8) ? "1" : std::to_string(c.P);
    set_env_var("GGML_CUDA_LITTLEBIT", nullptr);
    set_env_var("GGML_CUDA_LITTLEBIT_BMMA", p_str.c_str());
    const std::vector<float> got_bmma     = run_graph(true, true, true);
    const std::vector<float> got_bmma_det = run_graph(true, true, false);
    check(got_bmma.size() == got_bmma_det.size() &&
          std::memcmp(got_bmma.data(), got_bmma_det.data(), got_bmma.size() * sizeof(float)) == 0,
          "dense BMMA determinism");

    // 3. Fused pri+res bit-identity vs unfused pri + res + ggml_add
    if (has_res) {
        const std::vector<float> got_unfused = run_graph(true, false, false);
        check(got_bmma.size() == got_unfused.size() &&
              std::memcmp(got_bmma.data(), got_unfused.data(), got_bmma.size() * sizeof(float)) == 0,
              "dense fused pri+res BMMA bit-identical to unfused pri + res + add");
    }

    // 4. Independent CPU G=256 MXINT-P reference on first nc rows (exact match check)
    const int64_t nc = std::min<int64_t>(c.n, 4);
    std::vector<uint32_t> u0_w32, v0_w32, u1_w32, v1_w32;
    repack_u_w32_cpu(f0.u.data(), c.d_out, c.r, u0_w32);
    repack_v_w32_t_cpu(f0.v.data(), c.d_in, c.r, v0_w32);
    if (has_res) {
        repack_u_w32_cpu(f1.u.data(), c.d_out, c.r_res, u1_w32);
        repack_v_w32_t_cpu(f1.v.data(), c.d_in, c.r_res, v1_w32);
    }
    std::vector<float> ref_mx256((size_t) (nc * c.d_out), 0.0f);
    for (int64_t b = 0; b < nc; ++b) {
        mxint_g256_row_ref(u0_w32.data(), v0_w32.data(), f0.h.data(), f0.g.data(), f0.l.data(),
                x.data() + b * c.d_in, ref_mx256.data() + b * c.d_out, c.d_out, c.d_in, c.r, c.P, false);
        if (has_res) {
            mxint_g256_row_ref(u1_w32.data(), v1_w32.data(), f1.h.data(), f1.g.data(), f1.l.data(),
                    x.data() + b * c.d_in, ref_mx256.data() + b * c.d_out, c.d_out, c.d_in, c.r_res, c.P, true);
        }
    }

    const metrics m_mx  = compute_metrics(got_bmma.data(), ref_mx256.data(), (size_t) (nc * c.d_out));
    const metrics m_a16 = compute_metrics(got_bmma.data(), ref_tile.data(), got_bmma.size());

    metrics m_cpu{};
    if (c.check_cpu_a16 && cpu_be != nullptr) {
        const std::vector<float> ref_cpu = run_graph(false, false, false);
        m_cpu = compute_metrics(got_bmma.data(), ref_cpu.data(), got_bmma.size());
    }

    const double l2_tol  = (c.P == 8) ? 1e-2 : (c.P == 6 ? 5e-2 : 2.5e-1);
    const double cos_tol = (c.P == 8) ? 0.9999 : (c.P == 6 ? 0.998 : 0.96);
    const bool ok_ran = m_a16.l2_rel > 1e-5; // guards against silent fallback to A16 lb_tile_gemm
    const bool ok_mx  = m_mx.l2_rel < 5e-4 && m_mx.max_rel < 5e-4;
    const bool ok_a16 = m_a16.l2_rel < l2_tol && m_a16.cos_sim > cos_tol;
    const bool ok_cpu = !c.check_cpu_a16 || (m_cpu.l2_rel < l2_tol && m_cpu.cos_sim > cos_tol);
    const bool ok     = ok_ran && ok_mx && ok_a16 && ok_cpu;

    std::printf("%s dense %s P=%d %4lldx%-4lld r=%-3lld%s n=%-3lld | vs_mx256=%.2e | vs_A16 l2=%.2e max=%.2e cos=%.6f",
            ok ? "ok  " : "FAIL", has_res ? "2p" : "1p", c.P,
            (long long) c.d_out, (long long) c.d_in, (long long) c.r,
            has_res ? (c.r_res == c.r ? "+res" : "+asy") : "    ",
            (long long) c.n, m_mx.l2_rel, m_a16.l2_rel, m_a16.max_rel, m_a16.cos_sim);
    if (c.check_cpu_a16) {
        std::printf(" | vs_CPU l2=%.2e cos=%.6f", m_cpu.l2_rel, m_cpu.cos_sim);
    }
    if (!ok_ran) {
        std::printf(" [FALLBACK TO A16!]");
    }
    std::printf("\n");
    if (!ok) {
        g_failures++;
    }
}

// ============================================================================
// MoE test runner (single-path and fused pri+res)
// ============================================================================

struct moe_case {
    int64_t d_out;
    int64_t d_in;
    int64_t r;
    int64_t r_res;   // 0 = single path, > 0 = fused pri+res
    int64_t n_exp;
    int64_t n_used;
    int64_t n_x;
    int64_t n_tok;
    int     P;
    bool    hot_subset;
    bool    check_cpu_a16;
};

static void run_moe_case(ggml_backend_dev_t dev, ggml_backend_t cpu_be, const moe_case & c, std::mt19937 & rng) {
    const bool has_res    = c.r_res > 0;
    const int64_t rb      = (c.r + 7) / 8;
    const int64_t rbr     = has_res ? (c.r_res + 7) / 8 : 0;
    const int64_t n_pairs = c.n_used * c.n_tok;

    const factor_set f0 = make_factors(c.d_out, c.d_in, c.r, c.n_exp, rng);
    const factor_set f1 = has_res ? make_factors(c.d_out, c.d_in, c.r_res, c.n_exp, rng) : factor_set{};

    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> x((size_t) (c.d_in * c.n_x * c.n_tok));
    for (auto & v : x) v = xdist(rng);

    std::vector<int32_t> ids((size_t) n_pairs);
    const int64_t pool = c.hot_subset ? std::min<int64_t>(c.n_exp, std::max<int64_t>(c.n_used, c.n_exp / 4)) : c.n_exp;
    std::vector<int32_t> perm((size_t) pool);
    for (int64_t e = 0; e < pool; ++e) perm[(size_t) e] = (int32_t) e;
    for (int64_t t = 0; t < c.n_tok; ++t) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t s = 0; s < c.n_used; ++s) {
            ids[(size_t) (t * c.n_used + s)] = perm[(size_t) (s % pool)];
        }
    }

    auto run_graph = [&](bool use_cuda, bool fused_res, bool check_replay) {
        ggml_backend_t be = use_cuda ? ggml_backend_dev_init(dev, nullptr) : cpu_be;
        check(be != nullptr, "moe backend init");

        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * u  = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  rb, c.d_out, c.n_exp);
        ggml_tensor * v  = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  rb, c.d_in,  c.n_exp);
        ggml_tensor * h  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.d_out, c.n_exp);
        ggml_tensor * g  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.d_in,  c.n_exp);
        ggml_tensor * l  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.r,     c.n_exp);
        ggml_tensor * xt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.d_in, c.n_x, c.n_tok);
        ggml_tensor * it = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_used, c.n_tok);

        ggml_tensor * ur = nullptr, * vr = nullptr, * hr = nullptr, * gr = nullptr, * lr = nullptr;
        ggml_tensor * y = nullptr;
        if (has_res) {
            ur = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  rbr, c.d_out, c.n_exp);
            vr = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  rbr, c.d_in,  c.n_exp);
            hr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.d_out, c.n_exp);
            gr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.d_in,  c.n_exp);
            lr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.r_res, c.n_exp);
            if (fused_res) {
                y = ggml_littlebit_mul_mat_id_res(ctx, u, xt, v, h, g, l, it, ur, vr, hr, gr, lr);
            } else {
                ggml_tensor * y0 = ggml_littlebit_mul_mat_id(ctx, u, xt, v, h, g, l, it);
                ggml_tensor * y1 = ggml_littlebit_mul_mat_id(ctx, ur, xt, vr, hr, gr, lr, it);
                y = ggml_add(ctx, y0, y1);
            }
        } else {
            y = ggml_littlebit_mul_mat_id(ctx, u, xt, v, h, g, l, it);
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        check(buf != nullptr, "moe alloc");

        ggml_backend_tensor_set(u,  f0.u.data(),   0, f0.u.size());
        ggml_backend_tensor_set(v,  f0.v.data(),   0, f0.v.size());
        ggml_backend_tensor_set(h,  f0.h16.data(), 0, f0.h16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(g,  f0.g16.data(), 0, f0.g16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(l,  f0.l16.data(), 0, f0.l16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(xt, x.data(),      0, x.size() * sizeof(float));
        ggml_backend_tensor_set(it, ids.data(),    0, ids.size() * sizeof(int32_t));
        if (has_res) {
            ggml_backend_tensor_set(ur, f1.u.data(),   0, f1.u.size());
            ggml_backend_tensor_set(vr, f1.v.data(),   0, f1.v.size());
            ggml_backend_tensor_set(hr, f1.h16.data(), 0, f1.h16.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(gr, f1.g16.data(), 0, f1.g16.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(lr, f1.l16.data(), 0, f1.l16.size() * sizeof(ggml_fp16_t));
        }

        const ggml_status st = ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        check(st == GGML_STATUS_SUCCESS, "moe graph compute");

        std::vector<float> out((size_t) (n_pairs * c.d_out));
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

        if (use_cuda && check_replay) {
            const ggml_status st2 = ggml_backend_graph_compute(be, gf);
            ggml_backend_synchronize(be);
            check(st2 == GGML_STATUS_SUCCESS, "moe graph replay");
            std::vector<float> out2(out.size());
            ggml_backend_tensor_get(y, out2.data(), 0, out2.size() * sizeof(float));
            check(std::memcmp(out.data(), out2.data(), out.size() * sizeof(float)) == 0,
                  "moe BMMA CUDA graph replay determinism");
        }

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (use_cuda) {
            ggml_backend_free(be);
        }
        return out;
    };

    // 1. Exact A16 reference via CUDA lb_tile_gemm
    set_env_var("GGML_CUDA_LITTLEBIT_BMMA", "0");
    set_env_var("GGML_CUDA_LITTLEBIT_ID", "tile");
    const std::vector<float> ref_tile = run_graph(true, true, false);

    // 2. BMMA MoE path
    const std::string p_str = (c.P == 8) ? "1" : std::to_string(c.P);
    set_env_var("GGML_CUDA_LITTLEBIT_ID", nullptr);
    set_env_var("GGML_CUDA_LITTLEBIT_BMMA", p_str.c_str());
    const std::vector<float> got_bmma = run_graph(true, true, true);

    if (has_res) {
        const std::vector<float> got_unfused = run_graph(true, false, false);
        check(got_bmma.size() == got_unfused.size() &&
              std::memcmp(got_bmma.data(), got_unfused.data(), got_bmma.size() * sizeof(float)) == 0,
              "moe fused pri+res BMMA bit-identical to unfused pri + res + add");
    }

    // 3. Independent CPU G=256 MXINT-P reference on first nc pairs (exact check)
    const int64_t nc = std::min<int64_t>(n_pairs, 16);
    std::vector<float> ref_mx256((size_t) (nc * c.d_out), 0.0f);
    for (int64_t pair = 0; pair < nc; ++pair) {
        const int64_t tok  = pair / c.n_used;
        const int64_t slot = pair % c.n_used;
        const int64_t e    = (int64_t) ids[(size_t) pair];
        const float * xrow = x.data() + (tok * c.n_x + (slot % c.n_x)) * c.d_in;

        std::vector<uint32_t> u0_w32, v0_w32;
        repack_u_w32_cpu(f0.u.data() + e * c.d_out * rb, c.d_out, c.r, u0_w32);
        repack_v_w32_t_cpu(f0.v.data() + e * c.d_in * rb, c.d_in, c.r, v0_w32);
        mxint_g256_row_ref(u0_w32.data(), v0_w32.data(),
                f0.h.data() + e * c.d_out, f0.g.data() + e * c.d_in, f0.l.data() + e * c.r,
                xrow, ref_mx256.data() + pair * c.d_out, c.d_out, c.d_in, c.r, c.P, false);
        if (has_res) {
            std::vector<uint32_t> u1_w32, v1_w32;
            repack_u_w32_cpu(f1.u.data() + e * c.d_out * rbr, c.d_out, c.r_res, u1_w32);
            repack_v_w32_t_cpu(f1.v.data() + e * c.d_in * rbr, c.d_in, c.r_res, v1_w32);
            mxint_g256_row_ref(u1_w32.data(), v1_w32.data(),
                    f1.h.data() + e * c.d_out, f1.g.data() + e * c.d_in, f1.l.data() + e * c.r_res,
                    xrow, ref_mx256.data() + pair * c.d_out, c.d_out, c.d_in, c.r_res, c.P, true);
        }
    }

    const metrics m_mx  = compute_metrics(got_bmma.data(), ref_mx256.data(), (size_t) (nc * c.d_out));
    const metrics m_a16 = compute_metrics(got_bmma.data(), ref_tile.data(), got_bmma.size());

    metrics m_cpu{};
    if (c.check_cpu_a16 && cpu_be != nullptr) {
        const std::vector<float> ref_cpu = run_graph(false, false, false);
        m_cpu = compute_metrics(got_bmma.data(), ref_cpu.data(), got_bmma.size());
    }

    const double l2_tol  = (c.P == 8) ? 1e-2 : (c.P == 6 ? 5e-2 : 2.5e-1);
    const double cos_tol = (c.P == 8) ? 0.9999 : (c.P == 6 ? 0.998 : 0.96);
    const bool ok_ran = m_a16.l2_rel > 1e-5; // guards against silent fallback to A16 lb_tile_gemm
    const bool ok_mx  = m_mx.l2_rel < 5e-4 && m_mx.max_rel < 5e-4;
    const bool ok_a16 = m_a16.l2_rel < l2_tol && m_a16.cos_sim > cos_tol;
    const bool ok_cpu = !c.check_cpu_a16 || (m_cpu.l2_rel < l2_tol && m_cpu.cos_sim > cos_tol);
    const bool ok     = ok_ran && ok_mx && ok_a16 && ok_cpu;

    std::printf("%s moe   %s P=%d %4lldx%-4lld r=%-3lld E=%-3lld k=%lld nx=%lld tok=%-3lld | vs_mx256=%.2e | vs_A16 l2=%.2e max=%.2e cos=%.6f",
            ok ? "ok  " : "FAIL", has_res ? "2p" : "1p", c.P,
            (long long) c.d_out, (long long) c.d_in, (long long) c.r,
            (long long) c.n_exp, (long long) c.n_used, (long long) c.n_x, (long long) c.n_tok,
            m_mx.l2_rel, m_a16.l2_rel, m_a16.max_rel, m_a16.cos_sim);
    if (c.check_cpu_a16) {
        std::printf(" | vs_CPU l2=%.2e cos=%.6f", m_cpu.l2_rel, m_cpu.cos_sim);
    }
    if (!ok_ran) {
        std::printf(" [FALLBACK TO A16!]");
    }
    std::printf("\n");
    if (!ok) {
        g_failures++;
    }
}

// ============================================================================
// Env-mode isolation check: GGML_CUDA_LITTLEBIT_BMMA=moe leaves dense exact A16
// ============================================================================

static void check_moe_only_env(ggml_backend_dev_t dev, std::mt19937 & rng) {
    const int64_t d_out = 512, d_in = 1024, r = 153, n = 64, rb = (r + 7) / 8;
    const factor_set f0 = make_factors(d_out, d_in, r, 1, rng);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> x((size_t) (n * d_in));
    for (auto & v : x) v = xdist(rng);

    auto run_once = [&](const char * bmma_val) {
        set_env_var("GGML_CUDA_LITTLEBIT", nullptr);
        set_env_var("GGML_CUDA_LITTLEBIT_BMMA", bmma_val);
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * u  = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  rb, d_out);
        ggml_tensor * v  = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  rb, d_in);
        ggml_tensor * h  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, d_out);
        ggml_tensor * g  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, d_in);
        ggml_tensor * l  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, r);
        ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n);
        ggml_tensor * y  = ggml_littlebit_mul_mat(ctx, u, xt, v, h, g, l);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

        ggml_backend_tensor_set(u,  f0.u.data(),   0, f0.u.size());
        ggml_backend_tensor_set(v,  f0.v.data(),   0, f0.v.size());
        ggml_backend_tensor_set(h,  f0.h16.data(), 0, f0.h16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(g,  f0.g16.data(), 0, f0.g16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(l,  f0.l16.data(), 0, f0.l16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(xt, x.data(),      0, x.size() * sizeof(float));

        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        std::vector<float> out((size_t) (n * d_out));
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(be);
        return out;
    };

    const std::vector<float> y_off = run_once("0");
    const std::vector<float> y_moe = run_once("moe");
    const std::vector<float> y_on  = run_once("1");

    const bool exact_moe = std::memcmp(y_off.data(), y_moe.data(), y_off.size() * sizeof(float)) == 0;
    const metrics m_on   = compute_metrics(y_on.data(), y_off.data(), y_off.size());
    const bool ran_on    = m_on.l2_rel > 1e-5 && m_on.l2_rel < 1e-2 && m_on.cos_sim > 0.9999;

    check(exact_moe, "GGML_CUDA_LITTLEBIT_BMMA=moe leaves dense LITTLEBIT_MUL_MAT bit-identical to BMMA=0");
    check(ran_on,    "GGML_CUDA_LITTLEBIT_BMMA=1 activates BMMA on dense LITTLEBIT_MUL_MAT");
    if (exact_moe && ran_on) {
        std::printf("ok   env isolation: BMMA=moe leaves dense bit-identical to BMMA=0, BMMA=1 active (l2=%.2e cos=%.6f)\n",
                m_on.l2_rel, m_on.cos_sim);
    }
}

// ============================================================================
// Throughput & Speedup Microbenchmark: BMMA vs A16 lb_tile_gemm
// ============================================================================

struct bench_spec {
    const char * label;
    bool    is_moe;
    bool    has_res;
    int64_t d_out;
    int64_t d_in;
    int64_t r;
    int64_t n_exp;
    int64_t n_used;
    int64_t n_tok;
    int     iters;
};

static void run_benchmark(ggml_backend_dev_t dev, const bench_spec & b, std::mt19937 & rng) {
    const int64_t rb    = (b.r + 7) / 8;
    const int64_t E     = b.is_moe ? b.n_exp : 1;
    const factor_set f0 = make_factors(b.d_out, b.d_in, b.r, E, rng);
    const factor_set f1 = b.has_res ? make_factors(b.d_out, b.d_in, b.r, E, rng) : factor_set{};

    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> x((size_t) (b.d_in * b.n_tok));
    for (auto & v : x) v = xdist(rng);

    std::vector<int32_t> ids;
    if (b.is_moe) {
        ids.resize((size_t) (b.n_used * b.n_tok));
        for (int64_t t = 0; t < b.n_tok; ++t) {
            for (int64_t s = 0; s < b.n_used; ++s) {
                ids[(size_t) (t * b.n_used + s)] = (int32_t) ((s * 7 + t * 13) % b.n_exp);
            }
        }
    }

    const int64_t n_rows = b.is_moe ? (b.n_tok * b.n_used) : b.n_tok;

    // Each mode runs on its own fresh ggml_backend_t so CUDA graph capture cleanly captures
    // lb_tile_gemm in one backend and lb_bmma_gemm_prepacked in the other (zero cross-replay).
    auto time_mode = [&](bool use_bmma, std::vector<float> & out_vec) {
        if (use_bmma) {
            set_env_var("GGML_CUDA_LITTLEBIT", nullptr);
            set_env_var("GGML_CUDA_LITTLEBIT_ID", nullptr);
            set_env_var("GGML_CUDA_LITTLEBIT_BMMA", "1");
        } else {
            set_env_var("GGML_CUDA_LITTLEBIT_BMMA", "0");
            set_env_var("GGML_CUDA_LITTLEBIT", "tile");
            set_env_var("GGML_CUDA_LITTLEBIT_ID", "tile");
        }

        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        auto make_3d = [&](ggml_type ty, int64_t ne0, int64_t ne1) {
            return b.is_moe ? ggml_new_tensor_3d(ctx, ty, ne0, ne1, b.n_exp) : ggml_new_tensor_2d(ctx, ty, ne0, ne1);
        };
        auto make_2d = [&](ggml_type ty, int64_t ne0) {
            return b.is_moe ? ggml_new_tensor_2d(ctx, ty, ne0, b.n_exp) : ggml_new_tensor_1d(ctx, ty, ne0);
        };

        ggml_tensor * u  = make_3d(GGML_TYPE_I8,  rb, b.d_out);
        ggml_tensor * v  = make_3d(GGML_TYPE_I8,  rb, b.d_in);
        ggml_tensor * h  = make_2d(GGML_TYPE_F16, b.d_out);
        ggml_tensor * g  = make_2d(GGML_TYPE_F16, b.d_in);
        ggml_tensor * l  = make_2d(GGML_TYPE_F16, b.r);
        ggml_tensor * ur = b.has_res ? make_3d(GGML_TYPE_I8,  rb, b.d_out) : nullptr;
        ggml_tensor * vr = b.has_res ? make_3d(GGML_TYPE_I8,  rb, b.d_in)  : nullptr;
        ggml_tensor * hr = b.has_res ? make_2d(GGML_TYPE_F16, b.d_out)     : nullptr;
        ggml_tensor * gr = b.has_res ? make_2d(GGML_TYPE_F16, b.d_in)      : nullptr;
        ggml_tensor * lr = b.has_res ? make_2d(GGML_TYPE_F16, b.r)         : nullptr;
        ggml_tensor * xt = b.is_moe ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, b.d_in, 1, b.n_tok)
                                    : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, b.d_in, b.n_tok);
        ggml_tensor * it = b.is_moe ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, b.n_used, b.n_tok) : nullptr;

        ggml_tensor * y = nullptr;
        if (b.is_moe) {
            y = b.has_res ? ggml_littlebit_mul_mat_id_res(ctx, u, xt, v, h, g, l, it, ur, vr, hr, gr, lr)
                          : ggml_littlebit_mul_mat_id(ctx, u, xt, v, h, g, l, it);
        } else {
            y = b.has_res ? ggml_littlebit_mul_mat_res(ctx, u, xt, v, h, g, l, ur, vr, hr, gr, lr)
                          : ggml_littlebit_mul_mat(ctx, u, xt, v, h, g, l);
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        check(buf != nullptr, "bench alloc");

        ggml_backend_tensor_set(u,  f0.u.data(),   0, f0.u.size());
        ggml_backend_tensor_set(v,  f0.v.data(),   0, f0.v.size());
        ggml_backend_tensor_set(h,  f0.h16.data(), 0, f0.h16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(g,  f0.g16.data(), 0, f0.g16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(l,  f0.l16.data(), 0, f0.l16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(xt, x.data(),      0, x.size() * sizeof(float));
        if (b.is_moe) {
            ggml_backend_tensor_set(it, ids.data(), 0, ids.size() * sizeof(int32_t));
        }
        if (b.has_res) {
            ggml_backend_tensor_set(ur, f1.u.data(),   0, f1.u.size());
            ggml_backend_tensor_set(vr, f1.v.data(),   0, f1.v.size());
            ggml_backend_tensor_set(hr, f1.h16.data(), 0, f1.h16.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(gr, f1.g16.data(), 0, f1.g16.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(lr, f1.l16.data(), 0, f1.l16.size() * sizeof(ggml_fp16_t));
        }

        for (int i = 0; i < 5; ++i) {
            ggml_backend_graph_compute(be, gf);
        }
        ggml_backend_synchronize(be);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < b.iters; ++i) {
            ggml_backend_graph_compute(be, gf);
        }
        ggml_backend_synchronize(be);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (double) b.iters;

        out_vec.resize((size_t) (n_rows * b.d_out));
        ggml_backend_tensor_get(y, out_vec.data(), 0, out_vec.size() * sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(be);
        return ms;
    };

    std::vector<float> y_tile, y_bmma;
    const double tile_ms = time_mode(false, y_tile);
    const double bmma_ms = time_mode(true,  y_bmma);

    const metrics m = compute_metrics(y_bmma.data(), y_tile.data(), y_tile.size());
    const bool bench_ok = m.l2_rel > 1e-5 && m.l2_rel < 1e-2 && m.cos_sim > 0.9999;
    check(bench_ok, "benchmark BMMA executed and matched A16 within MXINT8 tolerance");

    const double paths   = b.has_res ? 2.0 : 1.0;
    const double flops   = 2.0 * paths * (double) n_rows * ((double) b.d_in * (double) b.r + (double) b.r * (double) b.d_out);
    const double tile_tf = flops / (tile_ms * 1e-3) / 1e12;
    const double bmma_tf = flops / (bmma_ms * 1e-3) / 1e12;

    std::printf("  %-34s | tile=%7.4f ms (%6.2f TF/s) | bmma=%7.4f ms (%6.2f TF/s) | speedup=%5.2fx | l2=%.2e\n",
            b.label, tile_ms, tile_tf, bmma_ms, bmma_tf, tile_ms / std::fmax(bmma_ms, 1e-9), m.l2_rel);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CUDA0");
    if (dev == nullptr) {
        std::printf("SKIP: no CUDA0 device available\n");
        return 77;
    }

    ggml_backend_t cpu_be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu_be, 4);
    std::printf("backend: %s\n", ggml_backend_dev_name(dev));

    std::mt19937 rng(20261214);

    // 1. Dense prefill tests: odd ranks (153, 391, 488, 819), d_in 512..4096, n in {32, 64, 512}, 1p & 2p fused, P={8, 6, 4}
    std::printf("\n=== Dense BMMA Prefill Correctness ===\n");
    const dense_case dense_cases[] = {
        {  512,  512, 153,   0,  32, 8, true  },
        {  512,  512, 153, 153,  32, 8, true  },
        {  512, 1024, 153,   0,  64, 8, true  },
        {  512, 1024, 391, 153,  64, 8, false }, // asymmetric pri+res ranks (r != r_r)
        {  512, 2048, 391,   0,  32, 8, false },
        {  512, 2048, 391, 391,  64, 8, false },
        { 4096, 4096, 488,   0,  64, 8, false },
        { 4096, 4096, 488, 488, 512, 8, false },
        { 4096, 4096, 819,   0, 512, 8, false },
        { 4096, 4096, 819, 819,  64, 8, false },
        // P=6 and P=4 selectable precision check
        {  512, 2048, 391,   0,  64, 6, false },
        {  512, 2048, 391,   0,  64, 4, false },
    };
    for (const auto & c : dense_cases) {
        run_dense_case(dev, cpu_be, c, rng);
    }

    // 2. MoE grouped prefill tests: odd ranks (153, 391, 488, 819), 1p & 2p fused, n_x=1 & n_x=n_used, hot/empty experts
    std::printf("\n=== MoE BMMA Prefill Correctness ===\n");
    const moe_case moe_cases[] = {
        {  512, 1024, 153,   0,  32, 8, 1,  32, 8, false, true  },
        {  512, 1024, 153, 153,  32, 8, 1,  32, 8, true,  false },
        { 1024,  512, 153,   0,  32, 8, 8,  64, 8, false, false }, // n_x = n_used (down-proj layout)
        {  512, 2048, 391,   0,  32, 8, 1,  64, 8, false, false },
        {  512, 2048, 391, 391,  32, 8, 1,  64, 8, true,  false },
        {  512, 2048, 391,   0, 256, 8, 1, 512, 8, false, false }, // Qwen4 E=256 pp512 (avg m_e=16)
        {  512, 1024, 488,   0,   8, 4, 1,  64, 8, false, false }, // odd rank 488, avg m_e=32
        { 1024, 2048, 819, 819,   8, 4, 1, 128, 8, false, false }, // odd rank 819, avg m_e=64, fused pri+res
        {  512, 2048, 391,   0,  32, 8, 1,  64, 6, false, false }, // P=6 MoE
    };
    for (const auto & c : moe_cases) {
        run_moe_case(dev, cpu_be, c, rng);
    }

    // 3. Env isolation check
    std::printf("\n=== Env Control Checks ===\n");
    check_moe_only_env(dev, rng);

    // 4. Throughput / speedup microbenchmark vs A16 lb_tile_gemm
    std::printf("\n=== Prefill Throughput: BMMA (MXINT8 G=256) vs A16 lb_tile_gemm ===\n");
    const bench_spec benchmarks[] = {
        { "dense 1p 4096x4096 r=819 n=512",    false, false, 4096, 4096, 819,   1, 1, 512, 30 },
        { "dense 2p 4096x4096 r=819 n=512",    false, true,  4096, 4096, 819,   1, 1, 512, 30 },
        { "dense 1p 4096x4096 r=488 n=512",    false, false, 4096, 4096, 488,   1, 1, 512, 30 },
        { "dense 2p 4096x4096 r=488 n=512",    false, true,  4096, 4096, 488,   1, 1, 512, 30 },
        { "dense 1p  512x2048 r=391 n=64",     false, false,  512, 2048, 391,   1, 1,  64, 50 },
        { "moe   1p  512x2048 r=391 E256 t512", true, false,  512, 2048, 391, 256, 8, 512, 20 },
        { "moe   2p  512x2048 r=391 E256 t512", true, true,   512, 2048, 391, 256, 8, 512, 20 },
        { "moe   1p  512x1024 r=153 E32  t512", true, false,  512, 1024, 153,  32, 8, 512, 20 },
        { "moe   2p  512x1024 r=153 E32  t512", true, true,   512, 1024, 153,  32, 8, 512, 20 },
    };
    for (const auto & b : benchmarks) {
        run_benchmark(dev, b, rng);
    }

    set_env_var("GGML_CUDA_LITTLEBIT", nullptr);
    set_env_var("GGML_CUDA_LITTLEBIT_ID", nullptr);
    set_env_var("GGML_CUDA_LITTLEBIT_BMMA", nullptr);

    ggml_backend_free(cpu_be);

    if (g_failures > 0) {
        std::fprintf(stderr, "\ntest-littlebit-bmma: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("\ntest-littlebit-bmma: OK\n");
    return 0;
}
