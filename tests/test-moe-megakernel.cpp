// Comprehensive Verification Suite for:
//   1. Single-Launch MoE-Block Megakernel (CUDA/ROCm cooperative + PDL split, AND Metal 4):
//      Q4_K & Q8_0, F32 & F16 norm/router weights, Softmax & Sigmoid + bias,
//      with and without MoE-Skip (top_p, skip_beta, min_k, exp_id == -1),
//      with and without residual add (including residual == x alias),
//      shapes (d_in=512/2048, n_ff=256/512, n_exp=16/64, n_used=4/8) vs exact FP64 & GGML graph ref.
//   2. Metal 4 Skinny-M NAX (n_tok = 4, 8, 12, 16, 32) on F16, Q4_K, QTIP, and FLUTE vs CPU ref
//      + LLAMA_METAL_SKINNY_NAX_DISABLE=1 A/B parity + MoE-Skip exp_id=-1 guard.
//   3. Metal 4 Fused FA-TurboQuant-QJL + DuoAttention (kernel_fattn_tq_qjl_f32)
//      vs exact CPU llama_tq_qjl_* + llama_duo_attn_* reference.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include "llama-turboquant-qjl.h"
#include "llama-duo-shadowkv.h"

#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
#include "ggml-cuda.h"
#include "moe-megakernel.cuh"
#endif

#if defined(GGML_USE_METAL)
#include "ggml-metal.h"
#include "ggml-metal-impl.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

static void set_env_flag(const char * name, bool enable) {
#if defined(_WIN32)
    _putenv_s(name, enable ? "1" : "");
#else
    if (enable) {
        setenv(name, "1", 1);
    } else {
        unsetenv(name);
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

static void quantize_tensor_rows(
        ggml_type                  type,
        const std::vector<float> & w_f32,
        int                        total_rows,
        int                        n_cols,
        std::vector<uint8_t>     & q_out,
        std::vector<float>       & deq_out) {
    const ggml_type_traits * tt = ggml_get_type_traits(type);
    const size_t rb = ggml_row_size(type, n_cols);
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
        double                     rel_tol,
        double                     abs_floor) {
    std::vector<double> b64(b.begin(), b.end());
    compare_f32_vs_f64(label, a, b64, rel_tol, abs_floor);
}

// ============================================================================
// Exact FP64 Reference for Single-Launch MoE-Block Megakernel
// ============================================================================

struct moe_ref_config {
    int     d_in                  = 512;
    int     n_ff                  = 256;
    int     d_out                 = 512;
    int     n_exp                 = 16;
    int     n_used                = 4;
    ggml_type wtype               = GGML_TYPE_Q4_K;
    bool    norm_f16              = false;
    bool    router_f16            = false;
    bool    has_norm              = true;
    bool    apply_rmsnorm         = true;
    bool    use_sigmoid           = false;
    bool    has_router_bias       = false;
    bool    delayed_softmax       = false;
    bool    renormalize           = true;
    bool    has_residual          = false;
    bool    alias_residual_x      = false;
    float   rms_eps               = 1e-6f;
    float   norm_clamp            = 1e-20f;
    float   routed_scaling_factor = 1.0f;
    float   skip_top_p            = 0.0f;
    float   skip_beta             = 0.0f;
    int32_t min_k                 = 1;
    uint32_t seed                 = 42;
};

struct moe_ref_result {
    std::vector<double>  y;
    std::vector<int32_t> ids;
    std::vector<float>   weights;
    int                  n_skipped = 0;
};

// Fast, high-entropy 3D quantized weight generator: quantizes `bank_rows` distinct random rows
// once, then assigns each `(expert, row)` a deterministic permuted row from the bank so even
// large 64-expert 2048x512 tensors initialize in milliseconds while exercising full GPU memory.
static void make_quantized_3d_bank(
        ggml_type              type,
        int                    n_exp,
        int                    n_rows,
        int                    n_cols,
        uint32_t               seed,
        float                  scale,
        std::vector<uint8_t> & q_out,
        std::vector<float>   & bank_deq_out,
        std::vector<int>     & row_map_out) {
    const int bank_rows = std::min(n_exp * n_rows, 256);
    const auto bank_f32 = make_random_f32((size_t) bank_rows * n_cols, seed, scale);

    std::vector<uint8_t> bank_q;
    quantize_tensor_rows(type, bank_f32, bank_rows, n_cols, bank_q, bank_deq_out);

    const size_t rb = ggml_row_size(type, n_cols);
    const int total_rows = n_exp * n_rows;
    q_out.resize((size_t) total_rows * rb);
    row_map_out.resize((size_t) total_rows);

    uint32_t h = seed ^ 0x9e3779b9u;
    for (int r = 0; r < total_rows; ++r) {
        h ^= h << 13;
        h ^= h >> 17;
        h ^= h << 5;
        const int idx = (int) (h % (uint32_t) bank_rows);
        row_map_out[r] = idx;
        std::memcpy(q_out.data() + (size_t) r * rb, bank_q.data() + (size_t) idx * rb, rb);
    }
}

static moe_ref_result compute_moe_block_ref_f64(
        const moe_ref_config     & cfg,
        const std::vector<float> & x,
        const std::vector<float> & w_norm_deq,
        const std::vector<float> & w_router_deq,
        const std::vector<float> & router_bias,
        const std::vector<float> & wg_bank_deq,
        const std::vector<int>   & wg_row_map,
        const std::vector<float> & wu_bank_deq,
        const std::vector<int>   & wu_row_map,
        const std::vector<float> & wd_bank_deq,
        const std::vector<int>   & wd_row_map,
        const std::vector<float> & residual) {
    moe_ref_result res;
    res.y.assign((size_t) cfg.d_out, 0.0);
    res.ids.resize((size_t) cfg.n_used, -1);
    res.weights.resize((size_t) cfg.n_used, 0.0f);

    // Phase 1: RMSNorm
    std::vector<double> xn((size_t) cfg.d_in, 0.0);
    double inv_rms = 1.0;
    if (cfg.apply_rmsnorm) {
        double sq = 0.0;
        for (int i = 0; i < cfg.d_in; ++i) {
            sq += (double) x[i] * (double) x[i];
        }
        inv_rms = 1.0 / std::sqrt(sq / (double) cfg.d_in + (double) cfg.rms_eps);
    }
    for (int i = 0; i < cfg.d_in; ++i) {
        const double wn = cfg.has_norm ? (double) w_norm_deq[i] : 1.0;
        xn[i] = (double) x[i] * inv_rms * wn;
    }

    // Phase 2a: Router GEMV
    std::vector<double> logits((size_t) cfg.n_exp, 0.0);
    for (int e = 0; e < cfg.n_exp; ++e) {
        double acc = 0.0;
        for (int i = 0; i < cfg.d_in; ++i) {
            acc += (double) w_router_deq[(size_t) e * cfg.d_in + i] * xn[i];
        }
        logits[e] = acc;
    }

    // Phase 2b: Softmax / Sigmoid + Top-K + MoE-Skip
    std::vector<double> wt = logits;
    if (!cfg.delayed_softmax) {
        if (cfg.use_sigmoid) {
            for (int e = 0; e < cfg.n_exp; ++e) {
                wt[e] = 1.0 / (1.0 + std::exp(-wt[e]));
            }
        } else {
            double max_v = -std::numeric_limits<double>::infinity();
            for (int e = 0; e < cfg.n_exp; ++e) {
                max_v = std::max(max_v, wt[e]);
            }
            double sum_v = 0.0;
            for (int e = 0; e < cfg.n_exp; ++e) {
                wt[e] = std::exp(wt[e] - max_v);
                sum_v += wt[e];
            }
            for (int e = 0; e < cfg.n_exp; ++e) {
                wt[e] /= sum_v;
            }
        }
    }

    std::vector<double> sel = wt;
    if (cfg.has_router_bias) {
        for (int e = 0; e < cfg.n_exp; ++e) {
            sel[e] += (double) router_bias[e];
        }
    }

    std::vector<double> top_w((size_t) cfg.n_used, 0.0);
    for (int k = 0; k < cfg.n_used; ++k) {
        int    best_e = -1;
        double best_s = -std::numeric_limits<double>::infinity();
        for (int e = 0; e < cfg.n_exp; ++e) {
            if (sel[e] > best_s) {
                best_s = sel[e];
                best_e = e;
            }
        }
        res.ids[k] = best_e;
        top_w[k]   = wt[best_e];
        sel[best_e] = -std::numeric_limits<double>::infinity();
    }

    if (cfg.delayed_softmax) {
        double max_v = -std::numeric_limits<double>::infinity();
        for (int u = 0; u < cfg.n_used; ++u) {
            max_v = std::max(max_v, top_w[u]);
        }
        double sum_v = 0.0;
        for (int u = 0; u < cfg.n_used; ++u) {
            top_w[u] = std::exp(top_w[u] - max_v);
            sum_v += top_w[u];
        }
        for (int u = 0; u < cfg.n_used; ++u) {
            top_w[u] /= sum_v;
        }
    }

    const bool do_top_p = (cfg.skip_top_p > 0.0f && cfg.skip_top_p < 1.0f);
    const bool do_beta  = (cfg.skip_beta > 0.0f);
    if (do_top_p || do_beta) {
        const int eff_min_k = std::min(std::max<int>(1, cfg.min_k), cfg.n_used);

        std::vector<int> order((size_t) cfg.n_used);
        for (int u = 0; u < cfg.n_used; ++u) {
            order[u] = u;
        }
        std::sort(order.begin(), order.end(), [&top_w](int a, int b) {
            if (top_w[a] != top_w[b]) {
                return top_w[a] > top_w[b];
            }
            return a < b;
        });

        const double w0 = top_w[order[0]];
        double topk_sum = 0.0;
        for (int r = 0; r < cfg.n_used; ++r) {
            topk_sum += top_w[order[r]];
        }
        const double top_p_thresh = (double) cfg.skip_top_p * topk_sum;
        const double beta_thresh  = (double) cfg.skip_beta * w0;

        double cum = 0.0;
        for (int r = 0; r < cfg.n_used; ++r) {
            const int    idx = order[r];
            const double w   = top_w[idx];
            bool drop = false;
            if (r >= eff_min_k) {
                const bool skip_p = do_top_p && (topk_sum > 0.0) && (cum >= top_p_thresh);
                const bool skip_b = do_beta  && (w0 > 0.0)       && (w < beta_thresh);
                drop = skip_p || skip_b;
            }
            if (drop) {
                res.ids[idx] = -1;
                top_w[idx]   = 0.0;
                res.n_skipped++;
            } else {
                cum += w;
            }
        }
    }

    if (cfg.renormalize) {
        double kept_sum = 0.0;
        for (int u = 0; u < cfg.n_used; ++u) {
            if (res.ids[u] >= 0) {
                kept_sum += top_w[u];
            }
        }
        const double inv = 1.0 / std::max(kept_sum, (double) cfg.norm_clamp);
        for (int u = 0; u < cfg.n_used; ++u) {
            if (res.ids[u] >= 0) {
                top_w[u] *= inv;
            }
        }
    }

    for (int u = 0; u < cfg.n_used; ++u) {
        res.weights[u] = (res.ids[u] >= 0) ? (float) (top_w[u] * (double) cfg.routed_scaling_factor) : 0.0f;
    }

    // Phase 3 & 4: Gate + Up + SwiGLU -> Down + WSum + Residual
    if (cfg.has_residual) {
        for (int c = 0; c < cfg.d_out; ++c) {
            res.y[c] = (double) (cfg.alias_residual_x ? x[c] : residual[c]);
        }
    }

    std::vector<double> h((size_t) cfg.n_ff, 0.0);
    for (int u = 0; u < cfg.n_used; ++u) {
        const int32_t e = res.ids[u];
        const double wu = (double) res.weights[u];
        if (e < 0 || wu == 0.0) {
            continue;
        }
        for (int r = 0; r < cfg.n_ff; ++r) {
            double g = 0.0, up = 0.0;
            const int    row_id = e * cfg.n_ff + r;
            const size_t g_base = (size_t) wg_row_map[row_id] * cfg.d_in;
            const size_t u_base = (size_t) wu_row_map[row_id] * cfg.d_in;
            for (int i = 0; i < cfg.d_in; ++i) {
                g  += (double) wg_bank_deq[g_base + i] * xn[i];
                up += (double) wu_bank_deq[u_base + i] * xn[i];
            }
            h[r] = (g / (1.0 + std::exp(-g))) * up;
        }
        for (int c = 0; c < cfg.d_out; ++c) {
            double dval = 0.0;
            const int    row_id = e * cfg.d_out + c;
            const size_t d_base = (size_t) wd_row_map[row_id] * cfg.n_ff;
            for (int r = 0; r < cfg.n_ff; ++r) {
                dval += (double) wd_bank_deq[d_base + r] * h[r];
            }
            res.y[c] += wu * dval;
        }
    }

    return res;
}

// ============================================================================
// Test 1: MoE-Block Megakernel (CUDA/ROCm & Metal 4)
// ============================================================================

static void run_moe_megakernel_case(
        const char           * label,
        ggml_backend_t         backend,
        const moe_ref_config & cfg) {
    std::printf("  [case] %s ...\n", label);
    std::fflush(stdout);
    const auto x_f32       = make_random_f32((size_t) cfg.d_in, cfg.seed + 1, 0.50f);
    const auto wn_f32      = make_random_f32((size_t) cfg.d_in, cfg.seed + 2, 0.40f);
    // Make router weights slightly higher variance so top-k margins are clean and deterministic.
    auto wr_f32            = make_random_f32((size_t) cfg.n_exp * cfg.d_in, cfg.seed + 3, 0.65f);
    auto rbias_f32         = make_random_f32((size_t) cfg.n_exp, cfg.seed + 4, 0.25f);
    const auto res_f32     = make_random_f32((size_t) cfg.d_out, cfg.seed + 8, 0.30f);

    // For MoE-Skip test cases, boost expert 0 and expert 1 router rows so pruning triggers deterministically.
    if (cfg.skip_top_p > 0.0f || cfg.skip_beta > 0.0f) {
        if (cfg.has_router_bias && cfg.n_exp >= 3) {
            // Adversarial bias-vs-raw-weight inversion:
            // Make experts 0 & 1 have strong positive logits (high raw wt) and expert 2 have a
            // strong negative logit (tiny raw wt), while giving expert 2 a huge positive router bias
            // so it wins slot 0 in (wt + bias) order. MoE-Skip MUST rank by raw wt and prune slot 0!
            for (int i = 0; i < cfg.d_in; ++i) {
                const float xi  = x_f32[i] * (cfg.has_norm ? wn_f32[i] : 1.0f);
                const float sgn = (xi >= 0.0f) ? 1.0f : -1.0f;
                wr_f32[(size_t) 0 * cfg.d_in + i] += 0.35f * sgn;
                wr_f32[(size_t) 1 * cfg.d_in + i] += 0.25f * sgn;
                wr_f32[(size_t) 2 * cfg.d_in + i] -= 0.40f * sgn;
            }
            rbias_f32[2] = 10.0f;
        } else {
            for (int i = 0; i < cfg.d_in; ++i) {
                wr_f32[(size_t) 0 * cfg.d_in + i] += 0.35f * (x_f32[i] >= 0.0f ? 1.0f : -1.0f);
                wr_f32[(size_t) 1 * cfg.d_in + i] += 0.22f * (x_f32[i] >= 0.0f ? 1.0f : -1.0f);
            }
        }
    }

    std::vector<uint8_t> wg_q, wu_q, wd_q;
    std::vector<float>   wg_bank_deq, wu_bank_deq, wd_bank_deq;
    std::vector<int>     wg_row_map, wu_row_map, wd_row_map;
    make_quantized_3d_bank(cfg.wtype, cfg.n_exp, cfg.n_ff,  cfg.d_in, cfg.seed + 5, 0.20f, wg_q, wg_bank_deq, wg_row_map);
    make_quantized_3d_bank(cfg.wtype, cfg.n_exp, cfg.n_ff,  cfg.d_in, cfg.seed + 6, 0.20f, wu_q, wu_bank_deq, wu_row_map);
    make_quantized_3d_bank(cfg.wtype, cfg.n_exp, cfg.d_out, cfg.n_ff, cfg.seed + 7, 0.20f, wd_q, wd_bank_deq, wd_row_map);

    std::vector<ggml_fp16_t> wn_f16, wr_f16;
    std::vector<float> wn_deq = wn_f32;
    std::vector<float> wr_deq = wr_f32;
    if (cfg.norm_f16) {
        wn_f16.resize((size_t) cfg.d_in);
        for (int i = 0; i < cfg.d_in; ++i) {
            wn_f16[i] = ggml_fp32_to_fp16(wn_f32[i]);
            wn_deq[i] = ggml_fp16_to_fp32(wn_f16[i]);
        }
    }
    if (cfg.router_f16) {
        wr_f16.resize((size_t) cfg.n_exp * cfg.d_in);
        for (size_t i = 0; i < wr_f16.size(); ++i) {
            wr_f16[i] = ggml_fp32_to_fp16(wr_f32[i]);
            wr_deq[i] = ggml_fp16_to_fp32(wr_f16[i]);
        }
    }

    const moe_ref_result ref = compute_moe_block_ref_f64(
        cfg, x_f32, wn_deq, wr_deq, rbias_f32,
        wg_bank_deq, wg_row_map, wu_bank_deq, wu_row_map, wd_bank_deq, wd_row_map, res_f32);
    if (cfg.skip_top_p > 0.0f || cfg.skip_beta > 0.0f) {
        CHECK(ref.n_skipped > 0, "%s: expected MoE-Skip to prune at least 1 expert (got 0)", label);
        if (cfg.has_router_bias && cfg.n_exp >= 3) {
            CHECK(ref.ids[0] == -1 && ref.weights[0] == 0.0f,
                  "%s: expected bias-inverted slot 0 to be pruned (got id=%d w=%f)",
                  label, ref.ids[0], (double) ref.weights[0]);
        }
    }

    // Allocate tensors on backend
    const size_t ctx_size = ggml_tensor_overhead() * 32;
    struct ggml_init_params ip = { ctx_size, nullptr, true };
    ggml_context * gctx = ggml_init(ip);

    ggml_tensor * t_x      = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, cfg.d_in, 1);
    ggml_tensor * t_wn     = cfg.has_norm ? ggml_new_tensor_1d(gctx, cfg.norm_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, cfg.d_in) : nullptr;
    ggml_tensor * t_wr     = ggml_new_tensor_2d(gctx, cfg.router_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, cfg.d_in, cfg.n_exp);
    ggml_tensor * t_rbias  = cfg.has_router_bias ? ggml_new_tensor_1d(gctx, GGML_TYPE_F32, cfg.n_exp) : nullptr;
    ggml_tensor * t_wg     = ggml_new_tensor_3d(gctx, cfg.wtype, cfg.d_in, cfg.n_ff, cfg.n_exp);
    ggml_tensor * t_wu     = ggml_new_tensor_3d(gctx, cfg.wtype, cfg.d_in, cfg.n_ff, cfg.n_exp);
    ggml_tensor * t_wd     = ggml_new_tensor_3d(gctx, cfg.wtype, cfg.n_ff, cfg.d_out, cfg.n_exp);
    ggml_tensor * t_res    = (cfg.has_residual && !cfg.alias_residual_x) ? ggml_new_tensor_2d(gctx, GGML_TYPE_F32, cfg.d_out, 1) : nullptr;
    ggml_tensor * t_dst    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, cfg.d_out, 1);
    ggml_tensor * t_oids   = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, cfg.n_used);
    ggml_tensor * t_owts   = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, cfg.n_used);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(gctx, backend);
    CHECK(buf != nullptr, "%s: failed to allocate backend tensors", label);

    ggml_backend_tensor_set(t_x, x_f32.data(), 0, ggml_nbytes(t_x));
    if (t_wn) {
        if (cfg.norm_f16) {
            ggml_backend_tensor_set(t_wn, wn_f16.data(), 0, ggml_nbytes(t_wn));
        } else {
            ggml_backend_tensor_set(t_wn, wn_f32.data(), 0, ggml_nbytes(t_wn));
        }
    }
    if (cfg.router_f16) {
        ggml_backend_tensor_set(t_wr, wr_f16.data(), 0, ggml_nbytes(t_wr));
    } else {
        ggml_backend_tensor_set(t_wr, wr_f32.data(), 0, ggml_nbytes(t_wr));
    }
    if (t_rbias) {
        ggml_backend_tensor_set(t_rbias, rbias_f32.data(), 0, ggml_nbytes(t_rbias));
    }
    ggml_backend_tensor_set(t_wg, wg_q.data(), 0, ggml_nbytes(t_wg));
    ggml_backend_tensor_set(t_wu, wu_q.data(), 0, ggml_nbytes(t_wu));
    ggml_backend_tensor_set(t_wd, wd_q.data(), 0, ggml_nbytes(t_wd));
    if (t_res) {
        ggml_backend_tensor_set(t_res, res_f32.data(), 0, ggml_nbytes(t_res));
    }

    const ggml_tensor * eff_res = cfg.has_residual ? (cfg.alias_residual_x ? t_x : t_res) : nullptr;
#if !defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) && !defined(GGML_USE_METAL)
    (void) t_dst;
    (void) t_oids;
    (void) t_owts;
    (void) eff_res;
#endif

    // First compute unfused GGML backend graph (using ref.ids & ref.weights) as GPU reference
    // and to cross-check MoE-Skip exp_id=-1 handling in backend MUL_MAT_ID + GLU + DSV4_MOE_WSUM!
    std::vector<float> got_unfused((size_t) cfg.d_out);
    {
        const size_t gsz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
        struct ggml_init_params gip = { gsz, nullptr, true };
        ggml_context * c2 = ggml_init(gip);

        ggml_tensor * gx   = ggml_new_tensor_2d(c2, GGML_TYPE_F32, cfg.d_in, 1);
        ggml_tensor * gwn  = cfg.has_norm ? ggml_new_tensor_1d(c2, GGML_TYPE_F32, cfg.d_in) : nullptr;
        ggml_tensor * gwg  = ggml_new_tensor_3d(c2, cfg.wtype, cfg.d_in, cfg.n_ff, cfg.n_exp);
        ggml_tensor * gwu  = ggml_new_tensor_3d(c2, cfg.wtype, cfg.d_in, cfg.n_ff, cfg.n_exp);
        ggml_tensor * gwd  = ggml_new_tensor_3d(c2, cfg.wtype, cfg.n_ff, cfg.d_out, cfg.n_exp);
        ggml_tensor * gids = ggml_new_tensor_2d(c2, GGML_TYPE_I32, cfg.n_used, 1);
        ggml_tensor * gwts = ggml_new_tensor_3d(c2, GGML_TYPE_F32, 1, cfg.n_used, 1);
        ggml_tensor * gres = cfg.has_residual ? ggml_new_tensor_2d(c2, GGML_TYPE_F32, cfg.d_out, 1) : nullptr;

        ggml_tensor * cur = cfg.apply_rmsnorm ? ggml_rms_norm(c2, gx, cfg.rms_eps) : gx;
        if (gwn) {
            cur = ggml_mul(c2, cur, gwn);
        }
        ggml_tensor * cur3 = ggml_reshape_3d(c2, cur, cfg.d_in, 1, 1);
        ggml_tensor * gg   = ggml_mul_mat_id(c2, gwg, cur3, gids);
        ggml_tensor * gu   = ggml_mul_mat_id(c2, gwu, cur3, gids);
        ggml_tensor * glu  = ggml_swiglu_split(c2, gg, gu);
        ggml_tensor * gd   = ggml_mul_mat_id(c2, gwd, glu, gids);
        ggml_tensor * gws  = ggml_dsv4_moe_wsum(c2, gd, gwts);
        ggml_tensor * gout = gres ? ggml_add(c2, gws, gres) : gws;

        ggml_cgraph * gf = ggml_new_graph(c2);
        ggml_build_forward_expand(gf, gout);

        ggml_backend_buffer_t b2 = ggml_backend_alloc_ctx_tensors(c2, backend);
        ggml_backend_tensor_set(gx, x_f32.data(), 0, ggml_nbytes(gx));
        if (gwn) { ggml_backend_tensor_set(gwn, wn_deq.data(), 0, ggml_nbytes(gwn)); }
        ggml_backend_tensor_set(gwg, wg_q.data(), 0, ggml_nbytes(gwg));
        ggml_backend_tensor_set(gwu, wu_q.data(), 0, ggml_nbytes(gwu));
        ggml_backend_tensor_set(gwd, wd_q.data(), 0, ggml_nbytes(gwd));
        ggml_backend_tensor_set(gids, ref.ids.data(), 0, ggml_nbytes(gids));
        ggml_backend_tensor_set(gwts, ref.weights.data(), 0, ggml_nbytes(gwts));
        if (gres) {
            const auto & rv = cfg.alias_residual_x ? x_f32 : res_f32;
            ggml_backend_tensor_set(gres, rv.data(), 0, ggml_nbytes(gres));
        }

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        CHECK(st == GGML_STATUS_SUCCESS, "%s [ggml-graph]: compute failed", label);
        ggml_backend_tensor_get(gout, got_unfused.data(), 0, ggml_nbytes(gout));
        char sub[256];
        std::snprintf(sub, sizeof(sub), "%s [ggml-unfused-graph vs FP64]", label);
        compare_f32_vs_f64(sub, got_unfused, ref.y, 2.5e-2, 2.5e-2);

        ggml_backend_buffer_free(b2);
        ggml_free(c2);
    }

#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
    if (ggml_backend_is_cuda(backend)) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
        ggml_cuda_moe_megakernel_params mp;
        mp.rms_eps               = cfg.rms_eps;
        mp.apply_rmsnorm         = cfg.apply_rmsnorm;
        mp.use_sigmoid           = cfg.use_sigmoid;
        mp.delayed_softmax       = cfg.delayed_softmax;
        mp.renormalize           = cfg.renormalize;
        mp.norm_clamp            = cfg.norm_clamp;
        mp.routed_scaling_factor = cfg.routed_scaling_factor;
        mp.skip_top_p            = cfg.skip_top_p;
        mp.skip_beta             = cfg.skip_beta;
        mp.min_k                 = cfg.min_k;

        // Verify kill-switch returns false cleanly.
        set_env_flag("LLAMA_MOE_MEGAKERNEL_DISABLE", true);
        CHECK(!ggml_cuda_op_moe_block_megakernel(
                  *cuda_ctx, t_x, t_wn, t_wr, t_rbias, t_wg, t_wu, t_wd, eff_res, t_dst, cfg.n_used, mp, t_oids, t_owts),
              "%s: disable kill-switch did not return false", label);
        set_env_flag("LLAMA_MOE_MEGAKERNEL_DISABLE", false);

        // Run BOTH Path A (cooperative single launch) and Path B (PDL-chained split).
        std::vector<float> got_coop;
        for (int mode = 0; mode < 2; ++mode) {
            const bool force_split = (mode == 1);
            set_env_flag("LLAMA_MOE_MEGAKERNEL_FORCE_PDL_SPLIT", force_split);
            const bool ok = ggml_cuda_op_moe_block_megakernel(
                *cuda_ctx, t_x, t_wn, t_wr, t_rbias, t_wg, t_wu, t_wd, eff_res, t_dst, cfg.n_used, mp, t_oids, t_owts);
            ggml_backend_synchronize(backend);
            set_env_flag("LLAMA_MOE_MEGAKERNEL_FORCE_PDL_SPLIT", false);

            char sub[256];
            std::snprintf(sub, sizeof(sub), "%s [%s]", label, force_split ? "PDL-split" : "coop-1launch");
            CHECK(ok, "%s: ggml_cuda_op_moe_block_megakernel returned false", sub);

            std::vector<float>   got_y((size_t) cfg.d_out);
            std::vector<int32_t> got_ids((size_t) cfg.n_used);
            std::vector<float>   got_w((size_t) cfg.n_used);
            ggml_backend_tensor_get(t_dst,  got_y.data(),   0, ggml_nbytes(t_dst));
            ggml_backend_tensor_get(t_oids, got_ids.data(), 0, ggml_nbytes(t_oids));
            ggml_backend_tensor_get(t_owts, got_w.data(),   0, ggml_nbytes(t_owts));

            for (int u = 0; u < cfg.n_used; ++u) {
                CHECK(got_ids[u] == ref.ids[u], "%s: slot %d id=%d expected=%d", sub, u, got_ids[u], ref.ids[u]);
                if (ref.ids[u] < 0) {
                    CHECK(got_w[u] == 0.0f, "%s: skipped slot %d weight=%f expected 0.0", sub, u, (double) got_w[u]);
                } else {
                    CHECK(std::fabs(got_w[u] - ref.weights[u]) <= 1e-4f,
                          "%s: slot %d weight=%f expected=%f", sub, u, (double) got_w[u], (double) ref.weights[u]);
                }
            }
            // Exact parity vs unfused GGML Q8_1 graph (< 1e-3) + Q8_1 vs FP64 (< 2.5%).
            compare_f32_vs_f32(sub, got_y, got_unfused, 1e-3, 1e-3);
            compare_f32_vs_f64(sub, got_y, ref.y, 2.5e-2, 2.5e-2);
            if (!force_split) {
                got_coop = got_y;
            } else {
                char sub2[256];
                std::snprintf(sub2, sizeof(sub2), "%s [coop vs PDL-split]", label);
                compare_f32_vs_f32(sub2, got_y, got_coop, 1e-5, 1e-5);
            }
        }
    }
#endif

#if defined(GGML_USE_METAL)
    if (ggml_backend_is_metal(backend)) {
        ggml_metal_kargs_moe_megakernel ka = {};
        ka.d_in                  = cfg.d_in;
        ka.n_ff                  = cfg.n_ff;
        ka.d_out                 = cfg.d_out;
        ka.n_expert              = cfg.n_exp;
        ka.n_used                = cfg.n_used;
        ka.has_norm              = cfg.has_norm ? 1 : 0;
        ka.norm_is_f16           = cfg.norm_f16 ? 1 : 0;
        ka.apply_rmsnorm         = cfg.apply_rmsnorm ? 1 : 0;
        ka.router_is_f16         = cfg.router_f16 ? 1 : 0;
        ka.has_router_bias       = cfg.has_router_bias ? 1 : 0;
        ka.use_sigmoid           = cfg.use_sigmoid ? 1 : 0;
        ka.delayed_softmax       = cfg.delayed_softmax ? 1 : 0;
        ka.renormalize           = cfg.renormalize ? 1 : 0;
        ka.min_k                 = cfg.min_k;
        ka.has_residual          = cfg.has_residual ? 1 : 0;
        ka.has_out_route         = 1;
        ka.rms_eps               = cfg.rms_eps;
        ka.norm_clamp            = cfg.norm_clamp;
        ka.routed_scaling_factor = cfg.routed_scaling_factor;
        ka.skip_top_p            = cfg.skip_top_p;
        ka.skip_beta             = cfg.skip_beta;
        ka.nb_r1                 = (uint64_t) t_wr->nb[1];
        ka.nb_g1                 = (uint64_t) t_wg->nb[1];
        ka.nb_g2                 = (uint64_t) t_wg->nb[2];
        ka.nb_u1                 = (uint64_t) t_wu->nb[1];
        ka.nb_u2                 = (uint64_t) t_wu->nb[2];
        ka.nb_d1                 = (uint64_t) t_wd->nb[1];
        ka.nb_d2                 = (uint64_t) t_wd->nb[2];

        const bool ok = ggml_metal_moe_megakernel_decode(
            nullptr, &ka,
            t_x, t_wn, t_wr, t_rbias, t_wg, t_wu, t_wd, eff_res, t_dst, t_oids, t_owts);
        char sub[256];
        std::snprintf(sub, sizeof(sub), "%s [Metal4-1pass]", label);
        CHECK(ok, "%s: ggml_metal_moe_megakernel_decode returned false", sub);

        std::vector<float>   got_y((size_t) cfg.d_out);
        std::vector<int32_t> got_ids((size_t) cfg.n_used);
        std::vector<float>   got_w((size_t) cfg.n_used);
        ggml_backend_tensor_get(t_dst,  got_y.data(),   0, ggml_nbytes(t_dst));
        ggml_backend_tensor_get(t_oids, got_ids.data(), 0, ggml_nbytes(t_oids));
        ggml_backend_tensor_get(t_owts, got_w.data(),   0, ggml_nbytes(t_owts));

        for (int u = 0; u < cfg.n_used; ++u) {
            CHECK(got_ids[u] == ref.ids[u], "%s: slot %d id=%d expected=%d", sub, u, got_ids[u], ref.ids[u]);
            if (ref.ids[u] < 0) {
                CHECK(got_w[u] == 0.0f, "%s: skipped slot %d weight=%f expected 0.0", sub, u, (double) got_w[u]);
            } else {
                CHECK(std::fabs(got_w[u] - ref.weights[u]) <= 1e-4f,
                      "%s: slot %d weight=%f expected=%f", sub, u, (double) got_w[u], (double) ref.weights[u]);
            }
        }
        compare_f32_vs_f32(sub, got_y, got_unfused, 1e-3, 1e-3);
        compare_f32_vs_f64(sub, got_y, ref.y, 5e-3, 1e-2);
    }
#endif

    ggml_backend_buffer_free(buf);
    ggml_free(gctx);
}

static void test_moe_megakernel_suite(ggml_backend_t backend) {
    std::printf("--- Test 1: MoE-Block Megakernel (Q4_K & Q8_0, MoE-Skip, Residual) ---\n");

#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
    // Verify Universal PDL helper behavior across compute capabilities.
    CHECK(!llama_cuda_pdl_launch_supported(800), "SM80 should not report PDL supported");
    CHECK(!llama_cuda_pdl_launch_supported(0x1000000 + 0x942), "AMD CDNA3 should not report CUDA PDL supported");
#endif

    // Case 1: Q4_K, d_in=512, n_ff=256, n_exp=16, n_used=4, F32 norm/router, Softmax, no skip, no residual
    {
        moe_ref_config c;
        c.d_in = 512; c.n_ff = 256; c.d_out = 512; c.n_exp = 16; c.n_used = 4;
        c.wtype = GGML_TYPE_Q4_K; c.seed = 101;
        run_moe_megakernel_case("MoE-Mega Q4_K 512/256 E16K4", backend, c);
    }

    // Case 2: Q4_K, d_in=2048, n_ff=512, n_exp=64, n_used=8, F16 norm/router, MoE-Skip + Residual (alias x)
    {
        moe_ref_config c;
        c.d_in = 2048; c.n_ff = 512; c.d_out = 2048; c.n_exp = 64; c.n_used = 8;
        c.wtype = GGML_TYPE_Q4_K; c.norm_f16 = true; c.router_f16 = true;
        c.has_residual = true; c.alias_residual_x = true;
        c.skip_top_p = 0.72f; c.skip_beta = 0.15f; c.min_k = 2;
        c.routed_scaling_factor = 1.25f; c.seed = 202;
        run_moe_megakernel_case("MoE-Mega Q4_K 2048/512 E64K8 Skip+Res", backend, c);
    }

    // Case 3: Q8_0, d_in=512, n_ff=256, n_exp=16, n_used=4, Sigmoid + router bias + Residual
    {
        moe_ref_config c;
        c.d_in = 512; c.n_ff = 256; c.d_out = 512; c.n_exp = 16; c.n_used = 4;
        c.wtype = GGML_TYPE_Q8_0; c.use_sigmoid = true; c.has_router_bias = true;
        c.has_residual = true; c.seed = 303;
        run_moe_megakernel_case("MoE-Mega Q8_0 512/256 E16K4 Sigmoid+Bias+Res", backend, c);
    }

    // Case 4: Q8_0, d_in=2048, n_ff=512, n_exp=64, n_used=8, F16 norm/router, MoE-Skip + Residual
    {
        moe_ref_config c;
        c.d_in = 2048; c.n_ff = 512; c.d_out = 2048; c.n_exp = 64; c.n_used = 8;
        c.wtype = GGML_TYPE_Q8_0; c.norm_f16 = true; c.router_f16 = true;
        c.has_residual = true; c.skip_top_p = 0.70f; c.min_k = 2; c.seed = 404;
        run_moe_megakernel_case("MoE-Mega Q8_0 2048/512 E64K8 Skip+Res", backend, c);
    }

    // Case 5: Q4_K, Sigmoid + Router Bias + MoE-Skip (bias places low-raw-wt expert at slot 0)
    {
        moe_ref_config c;
        c.d_in = 512; c.n_ff = 256; c.d_out = 512; c.n_exp = 16; c.n_used = 4;
        c.wtype = GGML_TYPE_Q4_K; c.use_sigmoid = true; c.has_router_bias = true;
        c.has_residual = true;
        c.skip_top_p = 0.75f; c.skip_beta = 0.25f; c.min_k = 2;
        c.routed_scaling_factor = 1.5f; c.seed = 505;
        run_moe_megakernel_case("MoE-Mega Q4_K 512/256 E16K4 Sigmoid+Bias+Skip", backend, c);
    }
}

// ============================================================================
// Test 2: Skinny-M NAX (n_tok = 4, 8, 12, 16, 32) for F16, Q4_K, QTIP, FLUTE
// ============================================================================

static void test_skinny_nax_mul_mat(ggml_backend_t backend, ggml_type wtype, int d_in, int d_out, int n_tok, uint32_t seed) {
    const auto w_f32 = make_random_f32((size_t) d_out * d_in, seed + 1, 0.25f);
    const auto x_f32 = make_random_f32((size_t) n_tok * d_in, seed + 2, 0.40f);

    std::vector<uint8_t> w_q;
    std::vector<float>   w_deq;
    quantize_tensor_rows(wtype, w_f32, d_out, d_in, w_q, w_deq);

    std::vector<double> ref((size_t) n_tok * d_out, 0.0);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < d_out; ++r) {
            double acc = 0.0;
            for (int k = 0; k < d_in; ++k) {
                acc += (double) w_deq[(size_t) r * d_in + k] * (double) x_f32[(size_t) t * d_in + k];
            }
            ref[(size_t) t * d_out + r] = acc;
        }
    }

    auto run_once = [&](bool disable_skinny) -> std::vector<float> {
        set_env_flag("LLAMA_METAL_SKINNY_NAX_DISABLE", disable_skinny);
        const size_t sz = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
        struct ggml_init_params ip = { sz, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * tw = ggml_new_tensor_2d(ctx, wtype, d_in, d_out);
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);
        ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ty);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(tw, w_q.data(), 0, ggml_nbytes(tw));
        ggml_backend_tensor_set(tx, x_f32.data(), 0, ggml_nbytes(tx));
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "mul_mat compute failed");
        std::vector<float> out((size_t) n_tok * d_out);
        ggml_backend_tensor_get(ty, out.data(), 0, ggml_nbytes(ty));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    const auto out_on  = run_once(false);
    const auto out_off = run_once(true);
    set_env_flag("LLAMA_METAL_SKINNY_NAX_DISABLE", false);

    char lbl[128];
    std::snprintf(lbl, sizeof(lbl), "SkinnyNAX %s %dx%d n_tok=%d vs FP64", ggml_type_name(wtype), d_out, d_in, n_tok);
    compare_f32_vs_f64(lbl, out_on, ref, (wtype == GGML_TYPE_F16) ? 2e-3 : 1.5e-2, 2e-2);
    std::snprintf(lbl, sizeof(lbl), "SkinnyNAX %s %dx%d n_tok=%d ON vs OFF", ggml_type_name(wtype), d_out, d_in, n_tok);
    compare_f32_vs_f32(lbl, out_on, out_off, 1.5e-2, 2e-2);
}

static void test_skinny_nax_flute(ggml_backend_t backend, int d_in, int d_out, int n_tok, int bits, uint32_t seed) {
    const int group_size = 64;
    const int vals_per_byte = 8 / bits;
    const int packed_cols = d_in / vals_per_byte;
    const int n_groups = d_in / group_size;

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::vector<int8_t> packed((size_t) d_out * packed_cols);
    for (auto & b : packed) { b = (int8_t) byte_dist(rng); }

    const auto scales_f32 = make_random_f32((size_t) d_out * n_groups, seed + 1, 0.3f);
    std::vector<ggml_fp16_t> scales_f16(scales_f32.size());
    for (size_t i = 0; i < scales_f32.size(); ++i) {
        scales_f16[i] = ggml_fp32_to_fp16(scales_f32[i]);
    }
    const auto lut = make_random_f32((size_t) 256 * vals_per_byte, seed + 2, 1.0f);
    const auto x_f32 = make_random_f32((size_t) n_tok * d_in, seed + 3, 0.35f);

    // Exact FP64 CPU reference
    std::vector<double> ref((size_t) n_tok * d_out, 0.0);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < d_out; ++r) {
            double acc = 0.0;
            for (int b = 0; b < packed_cols; ++b) {
                const uint8_t code = (uint8_t) packed[(size_t) r * packed_cols + b];
                const int k0 = b * vals_per_byte;
                const double sc = (double) ggml_fp16_to_fp32(scales_f16[(size_t) r * n_groups + (k0 / group_size)]);
                for (int v = 0; v < vals_per_byte; ++v) {
                    const double w = sc * (double) lut[(size_t) code * vals_per_byte + v];
                    acc += w * (double) x_f32[(size_t) t * d_in + k0 + v];
                }
            }
            ref[(size_t) t * d_out + r] = acc;
        }
    }

    auto run_once = [&](bool disable_skinny) -> std::vector<float> {
        set_env_flag("LLAMA_METAL_SKINNY_NAX_DISABLE", disable_skinny);
        const size_t sz = ggml_tensor_overhead() * 12 + ggml_graph_overhead();
        struct ggml_init_params ip = { sz, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * tp = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, packed_cols, d_out);
        ggml_tensor * ts = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_groups, d_out);
        ggml_tensor * tl = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256 * vals_per_byte);
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);
        ggml_tensor * ty = ggml_flute_lut_mul_mat(ctx, tp, ts, tl, tx, nullptr, nullptr, bits, group_size);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ty);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(tp, packed.data(), 0, ggml_nbytes(tp));
        ggml_backend_tensor_set(ts, scales_f16.data(), 0, ggml_nbytes(ts));
        ggml_backend_tensor_set(tl, lut.data(), 0, ggml_nbytes(tl));
        ggml_backend_tensor_set(tx, x_f32.data(), 0, ggml_nbytes(tx));
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "FLUTE compute failed");
        std::vector<float> out((size_t) n_tok * d_out);
        ggml_backend_tensor_get(ty, out.data(), 0, ggml_nbytes(ty));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    const auto out_on  = run_once(false);
    const auto out_off = run_once(true);
    set_env_flag("LLAMA_METAL_SKINNY_NAX_DISABLE", false);

    char lbl[128];
    std::snprintf(lbl, sizeof(lbl), "SkinnyNAX FLUTE-%db %dx%d n_tok=%d vs FP64", bits, d_out, d_in, n_tok);
    compare_f32_vs_f64(lbl, out_on, ref, 3e-3, 1e-2);
    std::snprintf(lbl, sizeof(lbl), "SkinnyNAX FLUTE-%db %dx%d n_tok=%d ON vs OFF", bits, d_out, d_in, n_tok);
    compare_f32_vs_f32(lbl, out_on, out_off, 3e-3, 1e-2);
}

static void test_skinny_nax_qtip(ggml_backend_t backend, int d_in, int d_out, int n_tok, uint32_t seed) {
    const int L = 8;
    const int R = 2;
    const int group_size = 64;
    const int packed_bytes = (d_in * R + 7) / 8;
    const int n_groups = d_in / group_size;

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::vector<int8_t> packed((size_t) d_out * packed_bytes);
    for (auto & b : packed) { b = (int8_t) byte_dist(rng); }

    const auto scales_f32 = make_random_f32((size_t) d_out * n_groups, seed + 1, 0.3f);
    std::vector<ggml_fp16_t> scales_f16(scales_f32.size());
    for (size_t i = 0; i < scales_f32.size(); ++i) {
        scales_f16[i] = ggml_fp32_to_fp16(scales_f32[i]);
    }
    std::vector<int16_t> init_states((size_t) d_out * n_groups);
    for (auto & s : init_states) { s = (int16_t) (byte_dist(rng) & ((1 << L) - 1)); }
    const auto codebook = make_random_f32((size_t) (1 << L), seed + 2, 1.0f);
    const auto x_f32    = make_random_f32((size_t) n_tok * d_in, seed + 3, 0.35f);

    // Exact FP64 CPU reference
    const uint32_t state_mask = (1u << L) - 1u;
    const uint32_t sym_mask   = (1u << R) - 1u;
    std::vector<double> ref((size_t) n_tok * d_out, 0.0);
    for (int r = 0; r < d_out; ++r) {
        std::vector<double> wrow((size_t) d_in, 0.0);
        uint32_t st = 0;
        double sc = 0.0;
        for (int k = 0; k < d_in; ++k) {
            if ((k % group_size) == 0) {
                const int g = k / group_size;
                st = (uint32_t) (uint16_t) init_states[(size_t) r * n_groups + g] & state_mask;
                sc = (double) ggml_fp16_to_fp32(scales_f16[(size_t) r * n_groups + g]);
            }
            const int bit_pos = k * R;
            const int bi = bit_pos >> 3;
            const int bo = bit_pos & 7;
            uint32_t word = (uint8_t) packed[(size_t) r * packed_bytes + bi];
            if (bo + R > 8) {
                word |= (uint32_t) (uint8_t) packed[(size_t) r * packed_bytes + bi + 1] << 8u;
            }
            const uint32_t sym = (word >> bo) & sym_mask;
            st = ((st << R) | sym) & state_mask;
            wrow[k] = sc * (double) codebook[st];
        }
        for (int t = 0; t < n_tok; ++t) {
            double acc = 0.0;
            for (int k = 0; k < d_in; ++k) {
                acc += wrow[k] * (double) x_f32[(size_t) t * d_in + k];
            }
            ref[(size_t) t * d_out + r] = acc;
        }
    }

    auto run_once = [&](bool disable_skinny) -> std::vector<float> {
        set_env_flag("LLAMA_METAL_SKINNY_NAX_DISABLE", disable_skinny);
        const size_t sz = ggml_tensor_overhead() * 12 + ggml_graph_overhead();
        struct ggml_init_params ip = { sz, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * tp  = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  packed_bytes, d_out);
        ggml_tensor * ts  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_groups, d_out);
        ggml_tensor * tst = ggml_new_tensor_2d(ctx, GGML_TYPE_I16, n_groups, d_out);
        ggml_tensor * tcb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1 << L);
        ggml_tensor * tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);
        ggml_tensor * ty  = ggml_qtip_mul_mat(ctx, tp, ts, tst, tcb, tx, d_in, L, R, group_size);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ty);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(tp,  packed.data(),      0, ggml_nbytes(tp));
        ggml_backend_tensor_set(ts,  scales_f16.data(),  0, ggml_nbytes(ts));
        ggml_backend_tensor_set(tst, init_states.data(), 0, ggml_nbytes(tst));
        ggml_backend_tensor_set(tcb, codebook.data(),    0, ggml_nbytes(tcb));
        ggml_backend_tensor_set(tx,  x_f32.data(),       0, ggml_nbytes(tx));
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "QTIP compute failed");
        std::vector<float> out((size_t) n_tok * d_out);
        ggml_backend_tensor_get(ty, out.data(), 0, ggml_nbytes(ty));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    const auto out_on  = run_once(false);
    const auto out_off = run_once(true);
    set_env_flag("LLAMA_METAL_SKINNY_NAX_DISABLE", false);

    char lbl[128];
    std::snprintf(lbl, sizeof(lbl), "SkinnyNAX QTIP %dx%d n_tok=%d vs FP64", d_out, d_in, n_tok);
    compare_f32_vs_f64(lbl, out_on, ref, 3e-3, 1e-2);
    std::snprintf(lbl, sizeof(lbl), "SkinnyNAX QTIP %dx%d n_tok=%d ON vs OFF", d_out, d_in, n_tok);
    compare_f32_vs_f32(lbl, out_on, out_off, 3e-3, 1e-2);
}

static void test_skinny_nax_suite(ggml_backend_t backend) {
    std::printf("--- Test 2: Skinny-M NAX (n_tok = 4, 8, 12, 16, 32) on F16, Q4_K, QTIP, FLUTE ---\n");

    const int toks_mm[] = { 4, 8, 12, 16, 32 };
    for (int n_tok : toks_mm) {
        test_skinny_nax_mul_mat(backend, GGML_TYPE_F16,  512, 195, n_tok, 1000u + (uint32_t) n_tok);
        test_skinny_nax_mul_mat(backend, GGML_TYPE_Q4_K, 512, 195, n_tok, 2000u + (uint32_t) n_tok);
    }

    const int toks_q[] = { 4, 8, 12, 16 };
    for (int n_tok : toks_q) {
        test_skinny_nax_flute(backend, 256, 130, n_tok, 2, 3000u + (uint32_t) n_tok);
        test_skinny_nax_flute(backend, 256, 130, n_tok, 4, 3500u + (uint32_t) n_tok);
        test_skinny_nax_qtip (backend, 256, 130, n_tok,    4000u + (uint32_t) n_tok);
    }
}

// ============================================================================
// Test 3: Metal 4 FA-TurboQuant-QJL + DuoAttention vs CPU Reference
// ============================================================================

static void test_fattn_tq_qjl_case(
        ggml_backend_t backend,
        int            head_dim,
        int            n_heads_q,
        int            n_heads_kv,
        int            n_kv,
        int            k_bits,
        int            v_bits,
        bool           k_with_qjl,
        bool           v_with_qjl,
        bool           use_duo,
        uint32_t       seed) {
    const uint64_t base_seed = 0x54514A4C4B563031ULL ^ (uint64_t) seed;
    const int32_t  layer     = 3;
    const int32_t  n_sink    = 4;
    const int32_t  n_window  = 16;
    const int32_t  q_pos     = n_kv - 1;
    const float    scale     = 1.0f / std::sqrt((float) head_dim);

    const size_t k_stride = llama_tq_qjl_vec_bytes(head_dim, k_bits, k_with_qjl);
    const size_t v_stride = llama_tq_qjl_vec_bytes(head_dim, v_bits, v_with_qjl);
    CHECK(k_stride > 0 && v_stride > 0, "invalid TQ-QJL stride");

    const auto q_f32 = make_random_f32((size_t) n_heads_q  * head_dim, seed + 1, 0.50f);
    const auto k_f32 = make_random_f32((size_t) n_heads_kv * n_kv * head_dim, seed + 2, 0.45f);
    const auto v_f32 = make_random_f32((size_t) n_heads_kv * n_kv * head_dim, seed + 3, 0.45f);

    std::vector<uint8_t> k_packed((size_t) n_heads_kv * n_kv * k_stride, 0);
    std::vector<uint8_t> v_packed((size_t) n_heads_kv * n_kv * v_stride, 0);
    std::vector<uint8_t> duo_is_ret((size_t) n_heads_kv, 1);
    if (use_duo && n_heads_kv >= 2) {
        for (int h = 0; h < n_heads_kv; ++h) {
            duo_is_ret[h] = (uint8_t) ((h % 2 == 0) ? 1 : 0);
        }
    }

    for (int h = 0; h < n_heads_kv; ++h) {
        const uint64_t kr = llama_tq_head_seed(base_seed, layer, h, false, false);
        const uint64_t kj = llama_tq_head_seed(base_seed, layer, h, true,  false);
        const uint64_t vr = llama_tq_head_seed(base_seed, layer, h, false, true);
        const uint64_t vj = llama_tq_head_seed(base_seed, layer, h, true,  true);
        for (int j = 0; j < n_kv; ++j) {
            const float * kp = k_f32.data() + ((size_t) h * n_kv + j) * head_dim;
            const float * vp = v_f32.data() + ((size_t) h * n_kv + j) * head_dim;
            uint8_t * kdst = k_packed.data() + ((size_t) h * n_kv + j) * k_stride;
            uint8_t * vdst = v_packed.data() + ((size_t) h * n_kv + j) * v_stride;
            CHECK(llama_tq_qjl_quantize(kp, head_dim, k_bits, k_with_qjl, kr, kj, kdst, k_stride), "quant K failed");
            CHECK(llama_tq_qjl_quantize(vp, head_dim, v_bits, v_with_qjl, vr, vj, vdst, v_stride), "quant V failed");
        }
    }

    // Exact CPU reference using llama_tq_qjl_* + llama_duo_attn_build_mask_for_type
    llama_duo_attn_config dcfg = llama_duo_attn_default_config();
    dcfg.n_layers   = layer + 1;
    dcfg.n_heads    = n_heads_q;
    dcfg.n_heads_kv = n_heads_kv;
    dcfg.n_sink     = n_sink;
    dcfg.n_window   = n_window;

    std::vector<float> ref_out((size_t) n_heads_q * head_dim, 0.0f);
    const int gqa_grp = n_heads_q / n_heads_kv;
    for (int qh = 0; qh < n_heads_q; ++qh) {
        const int kvh = qh / gqa_grp;
        const uint64_t kr = llama_tq_head_seed(base_seed, layer, kvh, false, false);
        const uint64_t kj = llama_tq_head_seed(base_seed, layer, kvh, true,  false);
        const uint64_t vr = llama_tq_head_seed(base_seed, layer, kvh, false, true);
        const uint64_t vj = llama_tq_head_seed(base_seed, layer, kvh, true,  true);

        std::vector<float> scores((size_t) n_kv, 0.0f);
        CHECK(llama_tq_qjl_score_batch(
                  q_f32.data() + (size_t) qh * head_dim,
                  k_packed.data() + (size_t) kvh * n_kv * k_stride,
                  n_kv, head_dim, k_bits, k_with_qjl, kr, kj, scale, scores.data()),
              "CPU score_batch failed");

        std::vector<float> mask((size_t) n_kv, 0.0f);
        const bool is_ret = !use_duo || (duo_is_ret[kvh] != 0);
        CHECK(llama_duo_attn_build_mask_for_type(&dcfg, is_ret, q_pos, n_kv, mask.data()),
              "CPU duo mask failed");

        float max_s = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < n_kv; ++j) {
            scores[j] += mask[j];
            max_s = std::max(max_s, scores[j]);
        }
        std::vector<float> probs((size_t) n_kv, 0.0f);
        double sum_p = 0.0;
        for (int j = 0; j < n_kv; ++j) {
            const float p = std::isfinite(scores[j]) ? std::exp(scores[j] - max_s) : 0.0f;
            probs[j] = p;
            sum_p += (double) p;
        }
        for (int j = 0; j < n_kv; ++j) {
            probs[j] = (float) ((double) probs[j] / sum_p);
        }

        CHECK(llama_tq_qjl_weighted_sum_v(
                  probs.data(),
                  v_packed.data() + (size_t) kvh * n_kv * v_stride,
                  n_kv, head_dim, v_bits, v_with_qjl, vr, vj,
                  ref_out.data() + (size_t) qh * head_dim),
              "CPU weighted_sum_v failed");
    }

    // Sanity check CPU reference produces finite values.
    for (float v : ref_out) {
        CHECK(std::isfinite(v), "CPU FA-TQ-QJL ref produced non-finite value");
    }

#if defined(GGML_USE_METAL)
    if (ggml_backend_is_metal(backend)) {
        const size_t sz = ggml_tensor_overhead() * 12;
        struct ggml_init_params ip = { sz, nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * tq   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_dim, n_heads_q);
        ggml_tensor * tk   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  (int64_t) k_packed.size());
        ggml_tensor * tv   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  (int64_t) v_packed.size());
        ggml_tensor * tduo = ggml_new_tensor_1d(ctx, GGML_TYPE_I8,  n_heads_kv);
        ggml_tensor * tdst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_dim, n_heads_q);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(tq,   q_f32.data(),      0, ggml_nbytes(tq));
        ggml_backend_tensor_set(tk,   k_packed.data(),   0, ggml_nbytes(tk));
        ggml_backend_tensor_set(tv,   v_packed.data(),   0, ggml_nbytes(tv));
        ggml_backend_tensor_set(tduo, duo_is_ret.data(), 0, ggml_nbytes(tduo));

        ggml_metal_kargs_fattn_tq_qjl ka = {};
        ka.head_dim           = head_dim;
        ka.n_heads_q          = n_heads_q;
        ka.n_heads_kv         = n_heads_kv;
        ka.n_kv               = n_kv;
        ka.k_bits             = k_bits;
        ka.v_bits             = v_bits;
        ka.k_with_qjl         = k_with_qjl ? 1 : 0;
        ka.v_with_qjl         = v_with_qjl ? 1 : 0;
        ka.k_stride           = (int32_t) k_stride;
        ka.v_stride           = (int32_t) v_stride;
        ka.layer              = layer;
        ka.use_explicit_seeds = 0;
        ka.duo_has_mask       = use_duo ? 1 : 0;
        ka.duo_n_sink         = n_sink;
        ka.duo_n_window       = n_window;
        ka.q_pos              = q_pos;
        ka.scale              = scale;
        ka.base_seed          = base_seed;
        ka.q_nb1              = (uint64_t) tq->nb[1];
        ka.k_head_stride      = (uint64_t) n_kv * (uint64_t) k_stride;
        ka.v_head_stride      = (uint64_t) n_kv * (uint64_t) v_stride;
        ka.dst_nb1            = (uint64_t) tdst->nb[1];

        const bool ok = ggml_metal_fattn_tq_qjl_decode(
            nullptr, &ka, tq, tk, tv, use_duo ? tduo : nullptr, tdst);
        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "Metal4 FA-TQ-QJL d=%d k%db(qjl=%d) v%db(qjl=%d) duo=%d",
                      head_dim, k_bits, k_with_qjl ? 1 : 0, v_bits, v_with_qjl ? 1 : 0, use_duo ? 1 : 0);
        CHECK(ok, "%s: launcher returned false", lbl);

        std::vector<float> got((size_t) n_heads_q * head_dim);
        ggml_backend_tensor_get(tdst, got.data(), 0, ggml_nbytes(tdst));
        compare_f32_vs_f32(lbl, got, ref_out, 2e-3, 1e-3);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
#else
    (void) backend;
#endif
}

static void test_fattn_tq_qjl_suite(ggml_backend_t backend) {
    std::printf("--- Test 3: FA-TurboQuant-QJL + DuoAttention ---\n");
    test_fattn_tq_qjl_case(backend,  64, 4, 2,  64, 2, 2, true,  true,  false, 5001);
    test_fattn_tq_qjl_case(backend, 128, 8, 2, 128, 3, 3, true,  true,  true,  5002);
    test_fattn_tq_qjl_case(backend, 128, 8, 2, 128, 3, 2, true,  false, true,  5003);
    test_fattn_tq_qjl_case(backend,  64, 4, 2,  96, 2, 3, false, true,  true,  5004);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t backend = nullptr;

    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu_dev != nullptr) {
        backend = ggml_backend_dev_init(gpu_dev, nullptr);
    }
#if defined(GGML_USE_METAL)
    if (!backend) {
        backend = ggml_backend_metal_init();
    }
#endif
#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
    if (!backend) {
        backend = ggml_backend_cuda_init(0);
    }
#endif
    if (!backend) {
        backend = ggml_backend_cpu_init();
    }

    CHECK(backend != nullptr, "failed to initialize any ggml backend");
    std::printf("test-moe-megakernel: using backend = %s\n", ggml_backend_name(backend));

    test_moe_megakernel_suite(backend);
    test_skinny_nax_suite(backend);
    test_fattn_tq_qjl_suite(backend);

    ggml_backend_free(backend);

    if (g_fail > 0) {
        std::fprintf(stderr, "test-moe-megakernel: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("test-moe-megakernel: ALL OK\n");
    return 0;
}
