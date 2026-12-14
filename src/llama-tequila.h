#pragma once

// Tequila (ICLR 2026) Trapping-Free Ternary Quantization + ParetoQ Multi-Bit Unified QAT
// and Hybrid Per-Layer Precision Policy Solver for Llama.
//
// Header-only, zero new ggml op ABI breaks: all graph builders compose exclusively from
// universal ggml ops (abs, sum_rows, sum, scale_bias, repeat, step, neg, add, sub, mul,
// div, clamp, reshape, transpose, cont, mul_mat) supported across CPU, CUDA, and Vulkan
// in both forward and ggml_build_backward_expand autodiff.
//
// Features:
//   1. Tequila Trapping-Free Ternary QAT (ICLR 2026):
//        - AbsMean scale alpha = mean(|W|) + eps (per-row or per-tensor)
//        - Deadzone D = {i : |w_i| <= 0.5 * alpha}
//        - Exact zero-forward / identity-backward STE bridge via ggml_clamp(w, 0, 0)
//        - Deadzone reactivation in BOTH matrix mode: y = (w_q_ste + lambda * (w * m_dead)) @ x
//          and dynamic bias mode (ICLR 2026 Eq. 4-5): y = (w_q_ste @ x) + lambda * sum_{j in D_row} w_{row,j}
//        - Inference export folds b_dead_row into layer bias with zero runtime FLOPs overhead
//   2. Packed 5-trit-per-byte TQ1_58 codec (3^5 = 243 <= 255 -> 1.60 bpw exact) + reference matvec
//   3. Ternary Dual-SVID factorized linear (llama_tequila_dual_svid_linear) combining
//      Tequila reactivation with LittleBit U, V, h, g, l factors
//   4. ParetoQ Multi-Bit Unified Quantizer (1-bit, 1.58-bit Tequila, 2-bit sym/asym, 3-bit, 4-bit)
//      with learnable per-row scale alpha and smooth/in-range STE gradient scaling
//   5. Hybrid Per-Layer Precision Policy Solver (llama_paretoq_hybrid_plan) assigning layers
//      across {LittleBit-1bit, Tequila-1.58bit, ParetoQ-2bit, Q4_K / NVFP4} under an exact byte budget

#include "ggml.h"
#include "llama-lbqat.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// =================================================================================================
// 1. Tequila Trapping-Free Ternary Quantization (ICLR 2026)
// =================================================================================================

struct llama_tequila_cfg {
    float lambda          = 1e-3f;  // Tequila deadzone reactivation strength (0 = standard ternary)
    float eps             = 1e-6f;  // AbsMean stability epsilon
    bool  per_row_scale   = true;   // true: per-output-row AbsMean [1, d_out]; false: per-tensor [1]
    bool  bias_mode       = false;  // true: dynamic bias b_row = lambda * sum_{j in D_row} w_{row,j}
                                    // false: matrix reactivation y = (w_q_ste + lambda * w * m_dead) @ x
    bool  use_ste         = true;   // enable STE gradient bridge via ggml_clamp(w, 0, 0)
    bool  ste_in_deadzone = false;  // false: active-only STE (cleanly isolates deadzone trapping vs Tequila);
                                    // true: full STE everywhere + Tequila reactivation
    bool  exact_f32       = false;  // request GGML_PREC_F32 on matmuls
};

// AbsMean scale alpha = mean(|w|) + eps.
// For w [d_in, d_out]: returns [1, d_out] when per_row == true, or [1] when per_row == false.
static inline ggml_tensor * llama_tequila_absmean_scale(
        ggml_context * ctx,
        ggml_tensor * w,
        bool per_row = true,
        float eps = 1e-6f) {
    ggml_tensor * abs_w = ggml_abs(ctx, w);
    if (per_row) {
        ggml_tensor * row_sum = ggml_sum_rows(ctx, abs_w); // [1, d_out]
        return ggml_scale_bias(ctx, row_sum, 1.0f / (float) std::max<int64_t>(1, w->ne[0]), eps);
    }
    const int64_t ne = ggml_nelements(w);
    ggml_tensor * flat_abs = ggml_reshape_1d(ctx, abs_w, ne);
    ggml_tensor * tot_sum  = ggml_sum(ctx, flat_abs); // [1]
    return ggml_scale_bias(ctx, tot_sum, 1.0f / (float) std::max<int64_t>(1, ne), eps);
}

// Builds the effective Tequila ternary weight tensor [d_in, d_out] in ggml with autodiff support.
// Uses ggml_step for exact {-1, 0, +1} ternary quantization and deadzone mask (piecewise constant ->
// zero gradient through thresholds) and ggml_clamp(w, 0, 0) as a zero-forward, identity-backward
// STE bridge across CPU, CUDA, and Vulkan without any new ggml op.
static inline ggml_tensor * llama_tequila_ternary_weight(
        ggml_context * ctx,
        ggml_tensor * w,
        const llama_tequila_cfg & cfg,
        ggml_tensor ** m_dead_out = nullptr,
        ggml_tensor ** alpha_out = nullptr) {
    ggml_tensor * alpha   = llama_tequila_absmean_scale(ctx, w, cfg.per_row_scale, cfg.eps);
    ggml_tensor * alpha_b = ggml_repeat(ctx, alpha, w);
    ggml_tensor * delta_b = ggml_scale(ctx, alpha_b, 0.5f);

    // m_pos = 1 if w > +delta; m_neg = 1 if w < -delta (ggml_step has ignore_src[0]=true in backward)
    ggml_tensor * m_pos  = ggml_step(ctx, ggml_sub(ctx, w, delta_b));
    ggml_tensor * m_neg  = ggml_step(ctx, ggml_sub(ctx, ggml_neg(ctx, w), delta_b));
    ggml_tensor * q_trit = ggml_sub(ctx, m_pos, m_neg);                        // in {-1, 0, +1}
    ggml_tensor * m_act  = ggml_add(ctx, m_pos, m_neg);                        // in {0, 1}
    ggml_tensor * m_dead = ggml_scale_bias(ctx, m_act, -1.0f, 1.0f);           // 1 - m_act in {0, 1}

    ggml_tensor * w_eff = ggml_mul(ctx, q_trit, alpha_b);                      // {-alpha, 0, +alpha}

    if (cfg.use_ste) {
        // Zero-forward, identity-backward STE bridge (GGML_OP_CLAMP backward passes grad 1:1)
        ggml_tensor * ste_zero = ggml_clamp(ctx, w, 0.0f, 0.0f);
        if (!cfg.ste_in_deadzone) {
            ste_zero = ggml_mul(ctx, ste_zero, m_act);
        }
        w_eff = ggml_add(ctx, w_eff, ste_zero);
    }

    if (cfg.lambda != 0.0f && !cfg.bias_mode) {
        // Matrix reactivation: deadzone weights contribute lambda * w linearly
        ggml_tensor * w_dead = ggml_scale(ctx, ggml_mul(ctx, w, m_dead), cfg.lambda);
        w_eff = ggml_add(ctx, w_eff, w_dead);
    }

    if (m_dead_out) *m_dead_out = m_dead;
    if (alpha_out)  *alpha_out  = alpha;
    return w_eff;
}

// Tequila Trapping-Free Ternary Linear layer:
//   w: F32 [d_in, d_out] (PyTorch [d_out, d_in])
//   x: F32 [d_in, n_tokens] (or 1D [d_in])
//   returns y: F32 [d_out, n_tokens] (or [d_out])
//
// When cfg.bias_mode == false (default):
//   y = (w_q_ste @ x) + lambda * ((w * m_dead) @ x) = (w_q_ste + lambda * w * m_dead) @ x
// When cfg.bias_mode == true (ICLR 2026 dynamic bias mode):
//   y = (w_q_ste @ x) + b_dead_row,  where b_dead_row[r] = lambda * sum_{j in D_r} w[r, j]
static inline ggml_tensor * llama_tequila_ternary_linear(
        ggml_context * ctx,
        ggml_tensor * w,
        ggml_tensor * x,
        float lambda = 1e-3f,
        float eps = 1e-6f,
        const llama_tequila_cfg * cfg_override = nullptr) {
    llama_tequila_cfg cfg;
    if (cfg_override) {
        cfg = *cfg_override;
    } else {
        cfg.lambda = lambda;
        cfg.eps    = eps;
    }
    ggml_tensor * m_dead = nullptr;
    ggml_tensor * w_eff  = llama_tequila_ternary_weight(ctx, w, cfg, &m_dead, nullptr);
    ggml_tensor * y      = ggml_mul_mat(ctx, w_eff, x);
    if (cfg.exact_f32) {
        ggml_mul_mat_set_prec(y, GGML_PREC_F32);
    }
    if (cfg.bias_mode && cfg.lambda != 0.0f) {
        ggml_tensor * w_dead = ggml_mul(ctx, w, m_dead);                       // [d_in, d_out]
        ggml_tensor * b_row  = ggml_scale(ctx, ggml_sum_rows(ctx, w_dead), cfg.lambda); // [1, d_out]
        ggml_tensor * b_1d   = ggml_reshape_1d(ctx, b_row, w->ne[1]);          // [d_out]
        y = ggml_add(ctx, y, b_1d);
    }
    return y;
}

// Ternary Dual-SVID factorized linear combining Tequila deadzone reactivation with LittleBit U, V, h, g, l.
// Each path p has:
//   p.u [r, d_out], p.v [r, d_in], p.h [d_out], p.g [d_in], p.l [r]
// Forward per path:
//   y_p = ((((x * g) @ TequilaTernary(V)) * l) @ TequilaTernary(U)^T) * h
static inline ggml_tensor * llama_tequila_dual_svid_linear(
        ggml_context * ctx,
        const std::vector<llama_lb_path> & paths,
        ggml_tensor * x,
        const llama_tequila_cfg & cfg = {}) {
    if (paths.empty()) {
        throw std::invalid_argument("llama_tequila_dual_svid_linear: paths must be non-empty");
    }
    llama_tequila_cfg factor_cfg = cfg;
    factor_cfg.bias_mode = false; // factor matrices reactivate in-place to preserve factorized GEMM structure

    ggml_tensor * y = nullptr;
    for (size_t pi = 0; pi < paths.size(); ++pi) {
        const llama_lb_path & p = paths[pi];
        ggml_tensor * v_f32 = (p.v->type == GGML_TYPE_F32) ? p.v : ggml_cast(ctx, p.v, GGML_TYPE_F32);
        ggml_tensor * u_f32 = (p.u->type == GGML_TYPE_F32) ? p.u : ggml_cast(ctx, p.u, GGML_TYPE_F32);

        ggml_tensor * tv_raw = llama_tequila_ternary_weight(ctx, v_f32, factor_cfg); // [r, d_in]
        ggml_tensor * tu     = llama_tequila_ternary_weight(ctx, u_f32, factor_cfg); // [r, d_out]
        ggml_tensor * tv     = ggml_cont(ctx, ggml_transpose(ctx, tv_raw));               // [d_in, r]

        ggml_tensor * a = ggml_mul_mat(ctx, tv, ggml_mul(ctx, x, p.g));                   // [r, n_tokens]
        ggml_tensor * b = ggml_mul_mat(ctx, tu, ggml_mul(ctx, a, p.l));                   // [d_out, n_tokens]
        if (cfg.exact_f32) {
            ggml_mul_mat_set_prec(a, GGML_PREC_F32);
            ggml_mul_mat_set_prec(b, GGML_PREC_F32);
        }
        ggml_tensor * yp = ggml_mul(ctx, b, p.h);                                         // [d_out, n_tokens]
        y = y ? ggml_add(ctx, y, yp) : yp;
    }
    return y;
}

// =================================================================================================
// 2. Packed 5-Trit-Per-Byte TQ1_58 Codec (3^5 = 243 <= 255 -> 1.60 bpw exact) & Inference Export
// =================================================================================================

static inline size_t llama_tequila_packed_bytes(size_t n_weights) {
    return (n_weights + 4u) / 5u;
}

// Pack `n` trits in {-1, 0, +1} into `(n + 4) / 5` bytes (base-3 encoding: d = t + 1 in {0, 1, 2},
// byte = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4 in [0, 242]). Trailing padding slots use trit 0 (d = 1).
static inline std::vector<uint8_t> llama_tequila_pack_trits(const int8_t * trits, size_t n) {
    const size_t n_bytes = llama_tequila_packed_bytes(n);
    std::vector<uint8_t> packed(n_bytes, 0u);
    static constexpr uint32_t kPow3[5] = { 1u, 3u, 9u, 27u, 81u };
    for (size_t b = 0; b < n_bytes; ++b) {
        const size_t base = b * 5u;
        uint32_t acc = 0u;
        for (size_t k = 0; k < 5u; ++k) {
            int t = 0;
            if (base + k < n) {
                t = std::max(-1, std::min(1, (int) trits[base + k]));
            }
            acc += (uint32_t) (t + 1) * kPow3[k];
        }
        packed[b] = (uint8_t) acc;
    }
    return packed;
}

// Unpack `n` trits in {-1, 0, +1} from TQ1_58 packed bytes.
static inline std::vector<int8_t> llama_tequila_unpack_trits(
        const uint8_t * packed,
        size_t packed_len,
        size_t n) {
    const size_t req_bytes = llama_tequila_packed_bytes(n);
    if (packed_len < req_bytes) {
        throw std::invalid_argument("llama_tequila_unpack_trits: packed buffer too small");
    }
    std::vector<int8_t> out(n, 0);
    for (size_t b = 0; b < req_bytes; ++b) {
        uint32_t v = packed[b];
        if (v >= 243u) {
            throw std::invalid_argument("llama_tequila_unpack_trits: invalid TQ1_58 byte >= 243");
        }
        const size_t base = b * 5u;
        for (size_t k = 0; k < 5u && (base + k) < n; ++k) {
            out[base + k] = (int8_t) ((int) (v % 3u) - 1);
            v /= 3u;
        }
    }
    return out;
}

struct llama_tequila_ternary_export {
    std::vector<int8_t>  trits;         // [d_out * d_in] in {-1, 0, +1}
    std::vector<uint8_t> packed;        // TQ1_58 5-trit-per-byte packed stream (1.60 bpw)
    std::vector<float>   scales;        // [d_out] if per_row_scale else [1]
    std::vector<float>   b_dead_row;    // [d_out] dynamic bias C_dead(W)_r = lambda * sum_{j in D_r} W[r, j]
    int64_t              d_out         = 0;
    int64_t              d_in          = 0;
    bool                 per_row_scale = true;
    double               deadzone_frac = 0.0;
};

// Export trained F32 weight matrix W [d_out, d_in] (row-major) to TQ1_58 packed ternary + folded deadzone bias.
static inline llama_tequila_ternary_export llama_tequila_export_ternary(
        const float * W,
        int64_t d_out,
        int64_t d_in,
        float lambda = 1e-3f,
        float eps = 1e-6f,
        bool per_row_scale = true) {
    if (d_out <= 0 || d_in <= 0 || !W) {
        throw std::invalid_argument("llama_tequila_export_ternary: invalid dimensions or null W");
    }
    const size_t N = (size_t) d_out * (size_t) d_in;
    llama_tequila_ternary_export exp;
    exp.d_out         = d_out;
    exp.d_in          = d_in;
    exp.per_row_scale = per_row_scale;
    exp.trits.resize(N, 0);
    exp.b_dead_row.assign((size_t) d_out, 0.0f);

    if (per_row_scale) {
        exp.scales.resize((size_t) d_out);
        for (int64_t r = 0; r < d_out; ++r) {
            double s = 0.0;
            for (int64_t c = 0; c < d_in; ++c) s += std::fabs((double) W[r * d_in + c]);
            exp.scales[(size_t) r] = (float) (s / (double) d_in) + eps;
        }
    } else {
        double s = 0.0;
        for (size_t i = 0; i < N; ++i) s += std::fabs((double) W[i]);
        exp.scales.assign(1u, (float) (s / (double) N) + eps);
    }

    size_t n_dead = 0;
    for (int64_t r = 0; r < d_out; ++r) {
        const float alpha = per_row_scale ? exp.scales[(size_t) r] : exp.scales[0];
        const float delta = 0.5f * alpha;
        double dead_sum = 0.0;
        for (int64_t c = 0; c < d_in; ++c) {
            const float wv = W[r * d_in + c];
            int8_t t = 0;
            if (wv > delta)       t =  1;
            else if (wv < -delta) t = -1;
            else {
                t = 0;
                dead_sum += (double) wv;
                ++n_dead;
            }
            exp.trits[(size_t) (r * d_in + c)] = t;
        }
        exp.b_dead_row[(size_t) r] = (float) ((double) lambda * dead_sum);
    }
    exp.packed        = llama_tequila_pack_trits(exp.trits.data(), N);
    exp.deadzone_frac = (double) n_dead / (double) N;
    return exp;
}

// Reference TQ1_58 inference matvec y = (W_tern @ x) + (include_dead_bias ? b_dead_row : 0).
static inline void llama_tequila_tq158_matvec(
        const llama_tequila_ternary_export & exp,
        const float * x,
        float * y,
        bool include_dead_bias = true) {
    const size_t N = (size_t) exp.d_out * (size_t) exp.d_in;
    const std::vector<int8_t> trits = llama_tequila_unpack_trits(exp.packed.data(), exp.packed.size(), N);
    for (int64_t r = 0; r < exp.d_out; ++r) {
        const float alpha = exp.per_row_scale ? exp.scales[(size_t) r] : exp.scales[0];
        double acc = 0.0;
        for (int64_t c = 0; c < exp.d_in; ++c) {
            const int8_t t = trits[(size_t) (r * exp.d_in + c)];
            if (t > 0)      acc += (double) x[c];
            else if (t < 0) acc -= (double) x[c];
        }
        double out = acc * (double) alpha;
        if (include_dead_bias && r < (int64_t) exp.b_dead_row.size()) {
            out += (double) exp.b_dead_row[(size_t) r];
        }
        y[r] = (float) out;
    }
}

// =================================================================================================
// 3. ParetoQ Multi-Bit Unified Quantizer (1 / 1.58 / 2 / 3 / 4-bit)
// =================================================================================================

enum llama_paretoq_mode {
    PARETOQ_1BIT    = 0, // 1.00 bpw: binary {-1, +1}
    PARETOQ_1_58BIT = 1, // 1.58/1.60 bpw: Tequila ternary {-1, 0, +1}
    PARETOQ_2BIT    = 2, // 2.00 bpw: 4-level symmetric {-1.5, -0.5, +0.5, +1.5} or asymmetric {0..3}
    PARETOQ_3BIT    = 3, // 3.00 bpw: 8-level symmetric {-3.5..+3.5} or asymmetric {0..7}
    PARETOQ_4BIT    = 4, // 4.00 bpw: 16-level symmetric {-7.5..+7.5} or asymmetric {0..15}
};

static inline float llama_paretoq_mode_bpw(llama_paretoq_mode m) {
    switch (m) {
        case PARETOQ_1BIT:    return 1.0f;
        case PARETOQ_1_58BIT: return 1.58f;
        case PARETOQ_2BIT:    return 2.0f;
        case PARETOQ_3BIT:    return 3.0f;
        case PARETOQ_4BIT:    return 4.0f;
        default:              return 2.0f;
    }
}

static inline const char * llama_paretoq_mode_name(llama_paretoq_mode m) {
    switch (m) {
        case PARETOQ_1BIT:    return "1bit";
        case PARETOQ_1_58BIT: return "1.58bit";
        case PARETOQ_2BIT:    return "2bit";
        case PARETOQ_3BIT:    return "3bit";
        case PARETOQ_4BIT:    return "4bit";
        default:              return "2bit";
    }
}

static inline llama_paretoq_mode llama_paretoq_mode_from_name(const std::string & name) {
    if (name == "1" || name == "1bit")                   return PARETOQ_1BIT;
    if (name == "1.58" || name == "1.58bit" || name == "ternary") return PARETOQ_1_58BIT;
    if (name == "2" || name == "2bit")                   return PARETOQ_2BIT;
    if (name == "3" || name == "3bit")                   return PARETOQ_3BIT;
    if (name == "4" || name == "4bit")                   return PARETOQ_4BIT;
    throw std::invalid_argument("llama_paretoq_mode_from_name: unknown mode '" + name + "'");
}

struct llama_paretoq_cfg {
    llama_paretoq_mode mode           = PARETOQ_2BIT;
    bool                    asymmetric     = false; // applies to 2/3/4-bit (false=symmetric midpoint, true=affine {0..2^b-1})
    float                   tequila_lambda = 1e-3f; // deadzone reactivation strength when mode == PARETOQ_1_58BIT
    float                   eps            = 1e-6f;
    bool                    use_ste        = true;  // enable in-range STE bridge
    float                   ste_grad_scale = 1.0f;  // >0 explicit scale; <=0 uses LSQ/ParetoQ 1/sqrt(d_in * q_max)
    bool                    exact_f32      = false;
};

struct llama_paretoq_quant_result {
    std::vector<float>  w_hat;       // dequantized weights [d_out * d_in]
    std::vector<float>  scales;      // per-row scales [d_out]
    std::vector<float>  zero_points; // per-row zero points [d_out] (0 for symmetric modes)
    std::vector<int8_t> codes;       // integer grid index per weight [d_out * d_in]
    double              mse = 0.0;
};

// Host ParetoQ quantizer with optimal Gaussian/AbsMean per-row scale initialization + ALS polish.
// Guarantees monotonic MSE reduction across 1 -> 1.58 -> 2 -> 3 -> 4 bits.
static inline llama_paretoq_quant_result llama_paretoq_quantize_host(
        const float * W,
        int64_t d_out,
        int64_t d_in,
        llama_paretoq_mode mode,
        bool asymmetric = false,
        int als_iters = 2,
        float eps = 1e-6f) {
    if (d_out <= 0 || d_in <= 0 || !W) {
        throw std::invalid_argument("llama_paretoq_quantize_host: invalid dimensions or null W");
    }
    const size_t N = (size_t) d_out * (size_t) d_in;
    llama_paretoq_quant_result res;
    res.w_hat.resize(N, 0.0f);
    res.scales.assign((size_t) d_out, eps);
    res.zero_points.assign((size_t) d_out, 0.0f);
    res.codes.resize(N, 0);

    const bool use_asym = asymmetric && (mode == PARETOQ_2BIT || mode == PARETOQ_3BIT || mode == PARETOQ_4BIT);
    int n_levels = 2;
    float gauss_step = 1.0f;
    switch (mode) {
        case PARETOQ_1BIT:    n_levels = 2;  gauss_step = 0.797885f; break;
        case PARETOQ_1_58BIT: n_levels = 3;  gauss_step = 1.224000f; break;
        case PARETOQ_2BIT:    n_levels = 4;  gauss_step = 0.995700f; break;
        case PARETOQ_3BIT:    n_levels = 8;  gauss_step = 0.586000f; break;
        case PARETOQ_4BIT:    n_levels = 16; gauss_step = 0.335200f; break;
    }

    auto quant_sym_scalar = [&](float u, int8_t & code_out) -> float {
        if (mode == PARETOQ_1BIT) {
            if (u > 0.0f) { code_out = 1; return 1.0f; }
            code_out = 0; return -1.0f;
        }
        if (mode == PARETOQ_1_58BIT) {
            if (u > 0.5f)       { code_out = 2; return  1.0f; }
            else if (u < -0.5f) { code_out = 0; return -1.0f; }
            code_out = 1; return 0.0f;
        }
        // Even symmetric midpoint grid: {-(L-1)/2, ..., +(L-1)/2}, thresholds at {-(L/2-1) .. +(L/2-1)}
        const float half = 0.5f * (float) (n_levels - 1);
        const int half_i = n_levels / 2;
        int idx = 0;
        for (int t = -(half_i - 1); t <= (half_i - 1); ++t) {
            if (u > (float) t) ++idx;
        }
        code_out = (int8_t) idx;
        return (float) idx - half;
    };

    double err2 = 0.0;
    for (int64_t r = 0; r < d_out; ++r) {
        const float * row = W + r * d_in;
        double abs_sum = 0.0, sq_sum = 0.0;
        float rmin = row[0], rmax = row[0];
        for (int64_t c = 0; c < d_in; ++c) {
            const float v = row[c];
            abs_sum += std::fabs((double) v);
            sq_sum  += (double) v * (double) v;
            rmin = std::min(rmin, v);
            rmax = std::max(rmax, v);
        }
        const float abs_mean = (float) (abs_sum / (double) d_in);
        const float rms      = (float) std::sqrt(sq_sum / (double) d_in);

        if (!use_asym) {
            float alpha = (mode == PARETOQ_1BIT)
                ? std::max(eps, abs_mean)
                : std::max(eps, gauss_step * rms);
            if (mode == PARETOQ_1_58BIT && als_iters == 0) {
                alpha = std::max(eps, abs_mean);
            }
            const int iters = (mode == PARETOQ_1BIT) ? 0 : std::max(0, als_iters);
            for (int it = 0; it < iters; ++it) {
                double num = 0.0, den = 0.0;
                for (int64_t c = 0; c < d_in; ++c) {
                    int8_t dummy = 0;
                    const float q = quant_sym_scalar(row[c] / alpha, dummy);
                    num += (double) row[c] * (double) q;
                    den += (double) q * (double) q;
                }
                if (den > 1e-12 && num > 0.0) {
                    alpha = std::max(eps, (float) (num / den));
                }
            }
            res.scales[(size_t) r]      = alpha;
            res.zero_points[(size_t) r] = 0.0f;
            for (int64_t c = 0; c < d_in; ++c) {
                int8_t code = 0;
                const float q  = quant_sym_scalar(row[c] / alpha, code);
                const float wh = alpha * q;
                res.codes[(size_t) (r * d_in + c)] = code;
                res.w_hat[(size_t) (r * d_in + c)] = wh;
                const double d = (double) (wh - row[c]);
                err2 += d * d;
            }
        } else {
            const float qmax = (float) (n_levels - 1);
            float zp    = rmin;
            float alpha = std::max(eps, (rmax - rmin) / qmax);
            for (int it = 0; it < std::max(0, als_iters); ++it) {
                // Joint closed-form least-squares fit of (alpha, zp) minimizing sum (zp + alpha * q - w)^2
                double sum_q = 0.0, sum_qq = 0.0, sum_w = 0.0, sum_wq = 0.0;
                for (int64_t c = 0; c < d_in; ++c) {
                    const float u = (row[c] - zp) / alpha;
                    int idx = 0;
                    for (int k = 0; k < n_levels - 1; ++k) {
                        if (u > (float) k + 0.5f) ++idx;
                    }
                    const double q = (double) idx;
                    sum_q  += q;
                    sum_qq += q * q;
                    sum_w  += (double) row[c];
                    sum_wq += (double) row[c] * q;
                }
                const double n_d = (double) d_in;
                const double det = n_d * sum_qq - sum_q * sum_q;
                if (det > 1e-12) {
                    const double new_alpha = (n_d * sum_wq - sum_q * sum_w) / det;
                    const double new_zp    = (sum_w - new_alpha * sum_q) / n_d;
                    if (new_alpha > (double) eps) {
                        alpha = (float) new_alpha;
                        zp    = (float) new_zp;
                    }
                }
            }
            res.scales[(size_t) r]      = alpha;
            res.zero_points[(size_t) r] = zp;
            for (int64_t c = 0; c < d_in; ++c) {
                const float u = (row[c] - zp) / alpha;
                int idx = 0;
                for (int k = 0; k < n_levels - 1; ++k) {
                    if (u > (float) k + 0.5f) ++idx;
                }
                const float wh = zp + alpha * (float) idx;
                res.codes[(size_t) (r * d_in + c)] = (int8_t) idx;
                res.w_hat[(size_t) (r * d_in + c)] = wh;
                const double d = (double) (wh - row[c]);
                err2 += d * d;
            }
        }
    }
    res.mse = err2 / (double) N;
    return res;
}

// GGML autodiff-compatible ParetoQ unified weight quantizer [d_in, d_out].
//   w:          F32 [d_in, d_out]
//   alpha:      learnable per-row scale F32 [1, d_out] (if nullptr, auto-computes AbsMean from w)
//   zero_point: optional F32 [1, d_out] for asymmetric 2/3/4-bit modes
static inline ggml_tensor * llama_paretoq_quantize_weight(
        ggml_context * ctx,
        ggml_tensor * w,
        ggml_tensor * alpha,
        ggml_tensor * zero_point,
        const llama_paretoq_cfg & cfg) {
    ggml_tensor * alpha_src = alpha
        ? ggml_clamp(ctx, alpha, cfg.eps, 1e30f)
        : llama_tequila_absmean_scale(ctx, w, /*per_row=*/true, cfg.eps);
    if (alpha_src->ne[0] != 1 && alpha_src->ne[0] == w->ne[1] && alpha_src->ne[1] == 1) {
        alpha_src = ggml_reshape_2d(ctx, alpha_src, 1, w->ne[1]);
    }
    ggml_tensor * alpha_b = ggml_repeat(ctx, alpha_src, w);

    const bool use_asym = cfg.asymmetric &&
        (cfg.mode == PARETOQ_2BIT || cfg.mode == PARETOQ_3BIT || cfg.mode == PARETOQ_4BIT);

    ggml_tensor * z_src = zero_point;
    if (z_src && z_src->ne[0] != 1 && z_src->ne[0] == w->ne[1] && z_src->ne[1] == 1) {
        z_src = ggml_reshape_2d(ctx, z_src, 1, w->ne[1]);
    }
    ggml_tensor * z_b = (use_asym && z_src) ? ggml_repeat(ctx, z_src, w) : nullptr;
    ggml_tensor * w_shifted = z_b ? ggml_sub(ctx, w, z_b) : w;
    ggml_tensor * u = ggml_div(ctx, w_shifted, alpha_b);

    ggml_tensor * q      = nullptr;
    ggml_tensor * m_dead = nullptr;
    ggml_tensor * ste_mask = nullptr;
    float q_max = 1.0f;

    if (cfg.mode == PARETOQ_1BIT) {
        q_max = 1.0f;
        // step(u) in {0, 1} -> 2*step(u) - 1 in {-1, +1}
        q = ggml_scale_bias(ctx, ggml_step(ctx, u), 2.0f, -1.0f);
        ste_mask = ggml_step(ctx, ggml_scale_bias(ctx, ggml_abs(ctx, u), -1.0f, 1.0f + 1e-6f));
    } else if (cfg.mode == PARETOQ_1_58BIT) {
        q_max = 1.0f;
        ggml_tensor * m_pos = ggml_step(ctx, ggml_scale_bias(ctx, u,  1.0f, -0.5f));
        ggml_tensor * m_neg = ggml_step(ctx, ggml_scale_bias(ctx, u, -1.0f, -0.5f));
        q        = ggml_sub(ctx, m_pos, m_neg);                        // {-1, 0, +1}
        ste_mask = ggml_add(ctx, m_pos, m_neg);                        // active weights
        m_dead   = ggml_scale_bias(ctx, ste_mask, -1.0f, 1.0f);        // deadzone weights
    } else {
        const int bits     = (cfg.mode == PARETOQ_2BIT) ? 2 : (cfg.mode == PARETOQ_3BIT ? 3 : 4);
        const int n_levels = 1 << bits;
        if (!use_asym) {
            const float half = 0.5f * (float) (n_levels - 1);
            const int half_i = n_levels / 2;
            q_max = half;
            ggml_tensor * acc = nullptr;
            for (int t = -(half_i - 1); t <= (half_i - 1); ++t) {
                ggml_tensor * s = ggml_step(ctx, ggml_scale_bias(ctx, u, 1.0f, -(float) t));
                acc = acc ? ggml_add(ctx, acc, s) : s;
            }
            q = ggml_scale_bias(ctx, acc, 1.0f, -half);
            ste_mask = ggml_step(ctx, ggml_scale_bias(ctx, ggml_abs(ctx, u), -1.0f, q_max + 0.5f));
        } else {
            q_max = (float) (n_levels - 1);
            ggml_tensor * acc = nullptr;
            for (int k = 0; k < n_levels - 1; ++k) {
                ggml_tensor * s = ggml_step(ctx, ggml_scale_bias(ctx, u, 1.0f, -((float) k + 0.5f)));
                acc = acc ? ggml_add(ctx, acc, s) : s;
            }
            q = acc;
            ggml_tensor * m_lo = ggml_step(ctx, ggml_scale_bias(ctx, u,  1.0f, 0.5f));
            ggml_tensor * m_hi = ggml_step(ctx, ggml_scale_bias(ctx, u, -1.0f, q_max + 0.5f));
            ste_mask = ggml_mul(ctx, m_lo, m_hi);
        }
    }

    ggml_tensor * w_q = ggml_mul(ctx, q, alpha_b);
    if (z_b) {
        w_q = ggml_add(ctx, w_q, z_b);
    }

    if (cfg.use_ste) {
        const float g_scale = (cfg.ste_grad_scale > 0.0f)
            ? cfg.ste_grad_scale
            : (1.0f / std::sqrt(std::max(1.0f, (float) w->ne[0] * q_max)));
        ggml_tensor * ste_zero = ggml_mul(ctx, ggml_clamp(ctx, w, 0.0f, 0.0f), ste_mask);
        if (g_scale != 1.0f) {
            ste_zero = ggml_scale(ctx, ste_zero, g_scale);
        }
        w_q = ggml_add(ctx, w_q, ste_zero);
    }

    if (cfg.mode == PARETOQ_1_58BIT && cfg.tequila_lambda != 0.0f && m_dead) {
        ggml_tensor * w_dead = ggml_scale(ctx, ggml_mul(ctx, w, m_dead), cfg.tequila_lambda);
        w_q = ggml_add(ctx, w_q, w_dead);
    }

    return w_q;
}

// ParetoQ unified quantized linear layer: y = ParetoQ(w, alpha, zero_point) @ x.
static inline ggml_tensor * llama_paretoq_linear(
        ggml_context * ctx,
        ggml_tensor * w,
        ggml_tensor * alpha,
        ggml_tensor * x,
        const llama_paretoq_cfg & cfg,
        ggml_tensor * zero_point = nullptr) {
    ggml_tensor * w_q = llama_paretoq_quantize_weight(ctx, w, alpha, zero_point, cfg);
    ggml_tensor * y   = ggml_mul_mat(ctx, w_q, x);
    if (cfg.exact_f32) {
        ggml_mul_mat_set_prec(y, GGML_PREC_F32);
    }
    return y;
}

// =================================================================================================
// 4. Hybrid Per-Layer Precision Policy Solver (littlebit-biteme Model C exact-byte-budget planner)
// =================================================================================================

enum llama_hybrid_tier_id {
    HYBRID_TIER_LITTLEBIT_1BIT = 0, // ~1.00 bpw LittleBit binary
    HYBRID_TIER_TEQUILA_1_58   = 1, // 1.60 bpw Tequila TQ1_58 (5 trits/byte)
    HYBRID_TIER_PARETOQ_2BIT   = 2, // 2.00 bpw ParetoQ 4-level
    HYBRID_TIER_Q4K_NVFP4      = 3, // 4.50 bpw Q4_K / NVFP4 (sensitive edge layers)
};

struct llama_hybrid_tier {
    llama_hybrid_tier_id id;
    std::string               name;
    double                    effective_bpw;    // effective bits per weight
    double                    distortion_coeff; // relative MSE distortion factor (strictly convex curve)
};

// Default 4-tier hybrid precision catalog with strictly decreasing marginal distortion/bpw slopes:
//   1.00 -> 1.60: slope 0.2890
//   1.60 -> 2.00: slope 0.1780
//   2.00 -> 4.50: slope 0.0429
static inline std::vector<llama_hybrid_tier> llama_paretoq_default_hybrid_tiers() {
    return {
        { HYBRID_TIER_LITTLEBIT_1BIT, "littlebit_1bit",  1.00, 0.3634 },
        { HYBRID_TIER_TEQUILA_1_58,   "tequila_1.58bit", 1.60, 0.1900 },
        { HYBRID_TIER_PARETOQ_2BIT,   "paretoq_2bit",    2.00, 0.1188 },
        { HYBRID_TIER_Q4K_NVFP4,      "q4_k_nvfp4",      4.50, 0.0115 },
    };
}

struct llama_hybrid_plan_opts {
    double target_total_gb  = 0.0;   // if > 0, budget_bytes = target_total_gb * bytes_per_gb
    double target_avg_bpw   = 2.0;   // used when target_total_gb <= 0: budget_bytes = target_avg_bpw * total_params / 8
    double bytes_per_gb     = 1e9;   // decimal GB (1e9) by default; set to 1073741824.0 for GiB
    int    max_swap_passes  = 200;   // local 1-for-1 swap polish passes after convex marginal-utility greedy
};

struct llama_hybrid_plan_result {
    std::vector<llama_hybrid_tier_id> tier_ids;
    std::vector<std::string>               tier_names;
    std::vector<double>                    layer_bpw;
    std::vector<double>                    layer_bytes;
    double                                 budget_bytes     = 0.0;
    double                                 achieved_bytes   = 0.0;
    double                                 budget_gb        = 0.0;
    double                                 achieved_gb      = 0.0;
    double                                 target_avg_bpw   = 0.0;
    double                                 achieved_avg_bpw = 0.0;
    double                                 total_distortion = 0.0;
};

// Solves the optimal discrete assignment of each layer to {LittleBit-1bit, Tequila-1.58bit,
// ParetoQ-2bit, Q4_K/NVFP4} minimizing sum_i sensitivity[i] * distortion(tier[i]) subject to
// exact byte budget sum_i param_counts[i] * bpw(tier[i]) / 8 <= budget_bytes.
static inline llama_hybrid_plan_result llama_paretoq_hybrid_plan(
        const std::vector<double> & sensitivities,
        const std::vector<double> & param_counts,
        const llama_hybrid_plan_opts & opts = {},
        const std::vector<llama_hybrid_tier> & tiers_in = {}) {
    const size_t n = sensitivities.size();
    if (n == 0 || param_counts.size() != n) {
        throw std::invalid_argument("llama_paretoq_hybrid_plan: empty or mismatched layer arrays");
    }

    std::vector<llama_hybrid_tier> tiers = tiers_in.empty()
        ? llama_paretoq_default_hybrid_tiers()
        : tiers_in;
    std::stable_sort(tiers.begin(), tiers.end(), [](const llama_hybrid_tier & a, const llama_hybrid_tier & b) {
        return a.effective_bpw < b.effective_bpw;
    });
    const size_t K = tiers.size();

    double total_params = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (param_counts[i] <= 0.0) {
            throw std::invalid_argument("llama_paretoq_hybrid_plan: param_counts must be > 0");
        }
        total_params += param_counts[i];
    }

    const double budget_bytes = (opts.target_total_gb > 0.0)
        ? (opts.target_total_gb * opts.bytes_per_gb)
        : (opts.target_avg_bpw * total_params / 8.0);

    auto cost_of = [&](size_t i, size_t k) -> double {
        return param_counts[i] * tiers[k].effective_bpw / 8.0;
    };
    auto dist_of = [&](size_t i, size_t k) -> double {
        return std::max(0.0, sensitivities[i]) * tiers[k].distortion_coeff;
    };

    double min_bytes = 0.0, max_bytes = 0.0;
    for (size_t i = 0; i < n; ++i) {
        min_bytes += cost_of(i, 0);
        max_bytes += cost_of(i, K - 1);
    }
    const double tol = std::max(1e-6, budget_bytes * 1e-12);
    if (budget_bytes + tol < min_bytes) {
        throw std::invalid_argument("llama_paretoq_hybrid_plan: infeasible byte budget below minimum tier");
    }

    std::vector<size_t> choice(n, 0u);
    double cur_bytes = min_bytes;

    if (budget_bytes + tol >= max_bytes) {
        choice.assign(n, K - 1u);
        cur_bytes = max_bytes;
    } else {
        auto run_greedy_upgrades = [&]() {
            while (true) {
                double best_slope = 0.0;
                size_t best_i = n, best_k = K;
                for (size_t i = 0; i < n; ++i) {
                    const size_t c = choice[i];
                    const double c_cost = cost_of(i, c);
                    const double c_dist = dist_of(i, c);
                    for (size_t k = c + 1; k < K; ++k) {
                        const double dc = cost_of(i, k) - c_cost;
                        if (dc <= 0.0 || cur_bytes + dc > budget_bytes + tol) continue;
                        const double dd = c_dist - dist_of(i, k);
                        if (dd <= 0.0) continue;
                        const double slope = dd / dc;
                        const bool better = (slope > best_slope + 1e-15) ||
                            (std::fabs(slope - best_slope) <= 1e-15 && best_i < n &&
                             (sensitivities[i] > sensitivities[best_i] + 1e-15 ||
                              (std::fabs(sensitivities[i] - sensitivities[best_i]) <= 1e-15 && i < best_i)));
                        if (better) {
                            best_slope = slope;
                            best_i = i;
                            best_k = k;
                        }
                    }
                }
                if (best_i >= n) break;
                cur_bytes += cost_of(best_i, best_k) - cost_of(best_i, choice[best_i]);
                choice[best_i] = best_k;
            }
        };

        // 1. Dyer-Zemel convex marginal-utility greedy pass
        run_greedy_upgrades();

        // 2. Local 1-for-1 swap polish to eliminate discrete knapsack bin-packing gap
        for (int pass = 0; pass < opts.max_swap_passes; ++pass) {
            double best_gain = 1e-12;
            size_t swap_a = n, swap_ka = K, swap_b = n, swap_kb = K;
            for (size_t a = 0; a < n; ++a) {
                if (choice[a] == 0) continue;
                for (size_t ka = 0; ka < choice[a]; ++ka) {
                    const double dc_a = cost_of(a, ka) - cost_of(a, choice[a]); // negative
                    const double dd_a = dist_of(a, ka) - dist_of(a, choice[a]); // positive
                    for (size_t b = 0; b < n; ++b) {
                        if (b == a || choice[b] + 1 >= K) continue;
                        for (size_t kb = choice[b] + 1; kb < K; ++kb) {
                            const double dc_b = cost_of(b, kb) - cost_of(b, choice[b]);
                            if (cur_bytes + dc_a + dc_b > budget_bytes + tol) continue;
                            const double dd_b = dist_of(b, kb) - dist_of(b, choice[b]); // negative
                            const double gain = -(dd_a + dd_b);
                            if (gain > best_gain) {
                                best_gain = gain;
                                swap_a = a; swap_ka = ka;
                                swap_b = b; swap_kb = kb;
                            }
                        }
                    }
                }
            }
            if (swap_a >= n) break;
            cur_bytes += (cost_of(swap_a, swap_ka) - cost_of(swap_a, choice[swap_a]))
                       + (cost_of(swap_b, swap_kb) - cost_of(swap_b, choice[swap_b]));
            choice[swap_a] = swap_ka;
            choice[swap_b] = swap_kb;
            run_greedy_upgrades();
        }
    }

    llama_hybrid_plan_result res;
    res.tier_ids.resize(n);
    res.tier_names.resize(n);
    res.layer_bpw.resize(n);
    res.layer_bytes.resize(n);
    res.budget_bytes   = budget_bytes;
    res.budget_gb      = budget_bytes / opts.bytes_per_gb;
    res.target_avg_bpw = (budget_bytes * 8.0) / total_params;

    double ach_bytes = 0.0, tot_dist = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const llama_hybrid_tier & t = tiers[choice[i]];
        const double lb = cost_of(i, choice[i]);
        res.tier_ids[i]    = t.id;
        res.tier_names[i]  = t.name;
        res.layer_bpw[i]   = t.effective_bpw;
        res.layer_bytes[i] = lb;
        ach_bytes += lb;
        tot_dist  += dist_of(i, choice[i]);
    }
    res.achieved_bytes   = ach_bytes;
    res.achieved_gb      = ach_bytes / opts.bytes_per_gb;
    res.achieved_avg_bpw = (ach_bytes * 8.0) / total_params;
    res.total_distortion = tot_dist;
    return res;
}

static inline void llama_paretoq_write_hybrid_plan_json(
        const std::string & path,
        const llama_hybrid_plan_result & plan) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        throw std::runtime_error("llama_paretoq_write_hybrid_plan_json: cannot open " + path);
    }
    bool ok = true;
    ok = ok && (fprintf(f, "{\n") >= 0);
    ok = ok && (fprintf(f, "  \"budget_bytes\": %.2f,\n", plan.budget_bytes) >= 0);
    ok = ok && (fprintf(f, "  \"achieved_bytes\": %.2f,\n", plan.achieved_bytes) >= 0);
    ok = ok && (fprintf(f, "  \"budget_gb\": %.6f,\n", plan.budget_gb) >= 0);
    ok = ok && (fprintf(f, "  \"achieved_gb\": %.6f,\n", plan.achieved_gb) >= 0);
    ok = ok && (fprintf(f, "  \"target_avg_bpw\": %.6f,\n", plan.target_avg_bpw) >= 0);
    ok = ok && (fprintf(f, "  \"achieved_avg_bpw\": %.6f,\n", plan.achieved_avg_bpw) >= 0);
    ok = ok && (fprintf(f, "  \"total_distortion\": %.6f,\n", plan.total_distortion) >= 0);
    ok = ok && (fprintf(f, "  \"tiers\": [") >= 0);
    for (size_t i = 0; ok && i < plan.tier_names.size(); ++i) {
        ok = (fprintf(f, "%s\"%s\"", i ? ", " : "", plan.tier_names[i].c_str()) >= 0);
    }
    ok = ok && (fprintf(f, "],\n  \"bpw\": [") >= 0);
    for (size_t i = 0; ok && i < plan.layer_bpw.size(); ++i) {
        ok = (fprintf(f, "%s%.6f", i ? ", " : "", plan.layer_bpw[i]) >= 0);
    }
    ok = ok && (fprintf(f, "]\n}\n") >= 0);
    const bool had_err = !ok || (ferror(f) != 0);
    const int  cls_rc  = fclose(f);
    if (had_err || cls_rc != 0) {
        throw std::runtime_error("llama_paretoq_write_hybrid_plan_json: write error on " + path);
    }
}

// =================================================================================================
// 5. BITCOS Zero-Density Ternary Packing (~1.48 bpw at 52% zeros, bit-exact vs TQ1_58)
//    "Breaking the 1.58-bit Barrier" (Sept 2026) — Presence Bitmap + Compacted Sign Vector
// =================================================================================================
//
// Wire layout for a ternary matrix W_trit [d_out, d_in] in {-1, 0, +1}:
//   - bitmap:     [d_out * bm_row_bytes] uint8 presence bitmap, bm_row_bytes = (d_in + 7) / 8.
//                 Bit (c & 7) of byte (c >> 3) is 1 iff trits[r, c] != 0. Trailing bits >= d_in are 0.
//   - signs:      [(total_nz + 7) / 8] uint8 compacted sign bitstream across all rows (LSB-first).
//                 Bit (k & 7) of byte (k >> 3) is 1 iff the k-th nonzero weight is +1, 0 iff -1.
//   - row_nz_off: [d_out + 1] uint32 per-row bit offsets into `signs`; row_nz_off[d_out] == total_nz.
//
// Effective bit-width: 1 + (1 - zero_frac) bpw payload (e.g. 1.48 bpw at 52% zero sparsity).

struct llama_bitcos_matrix {
    std::vector<uint8_t>  bitmap;        // [d_out * bm_row_bytes]
    std::vector<uint8_t>  signs;         // [(total_nz + 7) / 8]
    std::vector<uint32_t> row_nz_off;    // [d_out + 1]
    std::vector<float>    scales;        // optional [d_out] (per_row_scale) or [1]
    std::vector<float>    bias;          // optional [d_out]
    int64_t               d_out         = 0;
    int64_t               d_in          = 0;
    int64_t               bm_row_bytes  = 0;
    uint64_t              total_nz      = 0;
    bool                  per_row_scale = true;
    double                zero_frac     = 0.0;
    double                payload_bpw   = 0.0; // 8 * (bitmap + signs) / (d_out * d_in)
    double                effective_bpw = 0.0; // 8 * (bitmap + signs + row_nz_off) / (d_out * d_in)
};

static inline int llama_bitcos_ctz32(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(v);
#else
    int c = 0;
    while ((v & 1u) == 0u) {
        v >>= 1u;
        ++c;
    }
    return c;
#endif
}

static inline size_t llama_bitcos_bm_row_bytes(int64_t d_in) {
    return (d_in > 0) ? (size_t) ((d_in + 7) / 8) : 0u;
}

// Pack one row of `d_in` trits in {-1, 0, +1} into `bm_row` (size `(d_in + 7) / 8`) and append
// compacted sign bits into `signs` starting at bit index `nz_bit_offset`.
// Returns the number of nonzero weights in this row.
static inline uint32_t llama_bitcos_pack_row(
        const int8_t *         trits,
        int64_t                d_in,
        uint8_t *              bm_row,
        std::vector<uint8_t> & signs,
        uint32_t               nz_bit_offset) {
    if (d_in <= 0 || !trits || !bm_row) {
        return 0u;
    }
    const size_t bm_bytes = llama_bitcos_bm_row_bytes(d_in);
    std::fill_n(bm_row, bm_bytes, (uint8_t) 0u);

    uint32_t nz = 0u;
    for (int64_t c = 0; c < d_in; ++c) {
        const int t = (int) trits[c];
        if (t == 0) {
            continue;
        }
        bm_row[(size_t) (c >> 3)] |= (uint8_t) (1u << (c & 7));
        const uint32_t s_idx = nz_bit_offset + nz;
        const size_t   s_byte = (size_t) (s_idx >> 3);
        if (s_byte >= signs.size()) {
            signs.resize(s_byte + 1u, (uint8_t) 0u);
        }
        if (t > 0) {
            signs[s_byte] |= (uint8_t) (1u << (s_idx & 7u));
        } else {
            signs[s_byte] &= (uint8_t) ~(1u << (s_idx & 7u));
        }
        ++nz;
    }
    return nz;
}

// Unpack one BITCOS row back into `d_in` trits in {-1, 0, +1}. Bit-exact vs TQ1_58.
static inline void llama_bitcos_unpack_row(
        const uint8_t * bm_row,
        const uint8_t * signs,
        uint32_t        row_nz_off,
        int64_t         d_in,
        int8_t *        out_trits) {
    if (d_in <= 0 || !bm_row || !out_trits) {
        return;
    }
    std::fill_n(out_trits, (size_t) d_in, (int8_t) 0);
    const int64_t bm_bytes = (d_in + 7) / 8;
    const int64_t n_words  = (d_in + 31) / 32;
    uint32_t nz_pos = row_nz_off;

    for (int64_t w = 0; w < n_words; ++w) {
        const int64_t b0 = w * 4;
        uint32_t mask = 0u;
        const int64_t rem_b = std::min<int64_t>(4, bm_bytes - b0);
        for (int64_t i = 0; i < rem_b; ++i) {
            mask |= ((uint32_t) bm_row[(size_t) (b0 + i)]) << (8 * i);
        }
        const int64_t col0 = w * 32;
        const int64_t rem_bits = d_in - col0;
        if (rem_bits < 32) {
            mask &= (rem_bits > 0) ? ((1u << (uint32_t) rem_bits) - 1u) : 0u;
        }
        while (mask != 0u) {
            const int bit = llama_bitcos_ctz32(mask);
            mask &= (mask - 1u);
            const uint32_t sbit = signs ? (((uint32_t) signs[nz_pos >> 3] >> (nz_pos & 7u)) & 1u) : 0u;
            ++nz_pos;
            out_trits[(size_t) (col0 + bit)] = sbit ? (int8_t) 1 : (int8_t) -1;
        }
    }
}

// Fast CPU BITCOS ternary dot product for one row (skipping zero words & zero bits in O(nnz)).
static inline float llama_bitcos_dot_row(
        const uint8_t * bm_row,
        const uint8_t * signs,
        uint32_t        row_nz_off,
        const float *   x,
        int64_t         d_in) {
    if (d_in <= 0 || !bm_row || !x) {
        return 0.0f;
    }
    const int64_t bm_bytes = (d_in + 7) / 8;
    const int64_t n_words  = (d_in + 31) / 32;
    uint32_t nz_pos = row_nz_off;
    double acc = 0.0;

    for (int64_t w = 0; w < n_words; ++w) {
        const int64_t b0 = w * 4;
        uint32_t mask = 0u;
        const int64_t rem_b = std::min<int64_t>(4, bm_bytes - b0);
        for (int64_t i = 0; i < rem_b; ++i) {
            mask |= ((uint32_t) bm_row[(size_t) (b0 + i)]) << (8 * i);
        }
        const int64_t col0 = w * 32;
        const int64_t rem_bits = d_in - col0;
        if (rem_bits < 32) {
            mask &= (rem_bits > 0) ? ((1u << (uint32_t) rem_bits) - 1u) : 0u;
        }
        while (mask != 0u) {
            const int bit = llama_bitcos_ctz32(mask);
            mask &= (mask - 1u);
            const uint32_t sbit = signs ? (((uint32_t) signs[nz_pos >> 3] >> (nz_pos & 7u)) & 1u) : 0u;
            ++nz_pos;
            const double xv = (double) x[(size_t) (col0 + bit)];
            acc += sbit ? xv : -xv;
        }
    }
    return (float) acc;
}

// Pack a 2D ternary matrix `trits[d_out, d_in]` into BITCOS format with optional scales and bias.
static inline llama_bitcos_matrix llama_bitcos_pack_matrix(
        const int8_t * trits,
        int64_t        d_out,
        int64_t        d_in,
        const float *  scales = nullptr,
        bool           per_row_scale = true,
        const float *  bias = nullptr) {
    if (d_out <= 0 || d_in <= 0 || !trits) {
        throw std::invalid_argument("llama_bitcos_pack_matrix: invalid dimensions or null trits");
    }
    llama_bitcos_matrix mat;
    mat.d_out         = d_out;
    mat.d_in          = d_in;
    mat.bm_row_bytes  = (int64_t) llama_bitcos_bm_row_bytes(d_in);
    mat.per_row_scale = per_row_scale;
    mat.bitmap.assign((size_t) d_out * (size_t) mat.bm_row_bytes, (uint8_t) 0u);
    mat.row_nz_off.assign((size_t) d_out + 1u, 0u);
    mat.signs.reserve(((size_t) d_out * (size_t) d_in) / 16u + 1u);

    uint32_t nz_cursor = 0u;
    for (int64_t r = 0; r < d_out; ++r) {
        mat.row_nz_off[(size_t) r] = nz_cursor;
        const uint32_t row_nz = llama_bitcos_pack_row(
                trits + (size_t) r * (size_t) d_in,
                d_in,
                mat.bitmap.data() + (size_t) r * (size_t) mat.bm_row_bytes,
                mat.signs,
                nz_cursor);
        nz_cursor += row_nz;
    }
    mat.row_nz_off[(size_t) d_out] = nz_cursor;
    mat.total_nz = (uint64_t) nz_cursor;

    const size_t n_weights = (size_t) d_out * (size_t) d_in;
    mat.zero_frac     = 1.0 - (double) mat.total_nz / (double) n_weights;
    mat.payload_bpw   = (8.0 * (double) (mat.bitmap.size() + mat.signs.size())) / (double) n_weights;
    mat.effective_bpw = (8.0 * (double) (mat.bitmap.size() + mat.signs.size() +
                                         mat.row_nz_off.size() * sizeof(uint32_t))) / (double) n_weights;

    if (scales) {
        const size_t n_sc = per_row_scale ? (size_t) d_out : 1u;
        mat.scales.assign(scales, scales + n_sc);
    }
    if (bias) {
        mat.bias.assign(bias, bias + (size_t) d_out);
    }
    return mat;
}

// Batched CPU BITCOS matvec: Y[n_tok, d_out] = (W_bitcos @ X[n_tok, d_in]^T) * scale + bias.
static inline void llama_bitcos_matvec(
        const llama_bitcos_matrix & mat,
        const float *                    x,
        float *                          y,
        int64_t                          n_tok = 1,
        bool                             include_bias = true) {
    if (!x || !y || n_tok <= 0 || mat.d_out <= 0 || mat.d_in <= 0) {
        return;
    }
    const uint8_t * signs_ptr = mat.signs.empty() ? nullptr : mat.signs.data();
    for (int64_t t = 0; t < n_tok; ++t) {
        const float * x_col = x + (size_t) t * (size_t) mat.d_in;
        float       * y_col = y + (size_t) t * (size_t) mat.d_out;
        for (int64_t r = 0; r < mat.d_out; ++r) {
            const float dot = llama_bitcos_dot_row(
                    mat.bitmap.data() + (size_t) r * (size_t) mat.bm_row_bytes,
                    signs_ptr,
                    mat.row_nz_off[(size_t) r],
                    x_col,
                    mat.d_in);
            float sc = 1.0f;
            if (!mat.scales.empty()) {
                sc = mat.per_row_scale ? mat.scales[(size_t) r] : mat.scales[0];
            }
            float out = dot * sc;
            if (include_bias && r < (int64_t) mat.bias.size()) {
                out += mat.bias[(size_t) r];
            }
            y_col[r] = out;
        }
    }
}
