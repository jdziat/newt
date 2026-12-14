#pragma once

// GGML_OP_OPT_STEP_EX: shared definitions of the extended optimizer step (CPU reference and CUDA kernels include this file, so the
// rounding and the random numbers are BIT-IDENTICAL on every backend).
//
// STOCHASTIC ROUNDING RNG (counter based, no state)
//   r = ggml_opt_sr_rand(seed, salt, step, stream, idx)
//     seed   the user seed (ggml_opt_set_param_precision), the same on every rank
//     salt   hash of the PARAMETER NAME (FNV-1a, op_params), so a parameter draws the same numbers on every rank and in every process
//     step   the optimizer step counter (ggml_opt_context::iter, 1-based; params[PAR_STEP_U32])
//     stream 0 = the rounding of the parameter, 1 / 2 = the rounding of the 8-bit first / second moment
//     idx    the GLOBAL flat element index (elem_offset + i), so a shard of a parameter (ZeRO) draws exactly the numbers the whole
//            tensor would draw for the same elements
//   Every DP rank sees the same (seed, salt, step, idx) and the same gradient, so every rank writes the same bits; nothing is
//   communicated and a resume at step s continues the same stream (the step counter is checkpointed with the optimizer state).

#include <stdint.h>
#include <math.h>

#if defined(__HIPCC__)
#    define GGML_OPT_HD static __host__ __device__ __attribute__((always_inline)) inline
#elif defined(__CUDACC__)
#    define GGML_OPT_HD static __host__ __device__ __forceinline__
#else
#    define GGML_OPT_HD static inline
#endif

// the rule of GGML_OP_OPT_STEP_EX (op_params[0])
enum ggml_opt_step_rule {
    GGML_OPT_STEP_RULE_ADAMW     = 0, // F32 m, v (flat)
    GGML_OPT_STEP_RULE_SGDM      = 1, // F32 momentum buffer
    GGML_OPT_STEP_RULE_LION      = 2, // F32 momentum
    GGML_OPT_STEP_RULE_ADAFACTOR = 3, // row [L*R], col [L*C], scratch [L*(R+2)]
    GGML_OPT_STEP_RULE_ADAMW8BIT = 4, // m_q i8 [nb*B], m_s f32 [nb], v_q u8 (stored as i8) [nb*B], v_s f32 [nb]
    // Matrix rules (docs/littlebit/qat.md "Muon family"): every [R, C] slice (one per leading index, so a 3-D expert stack is per expert)
    // is one matrix. The update orthogonalises the momentum with 5 quintic Newton-Schulz steps on the thin side.
    GGML_OPT_STEP_RULE_MEQMUON   = 5, // momentum F32 [numel]            B = mu B + G; U = NS5(B); row or column RMS by CV; W -= rho lr U~
    GGML_OPT_STEP_RULE_NORMUON   = 6, // momentum F32 [numel], v F32 [L*R]  M = b1 M + (1-b1) G; O = NS5(M); per-row second moment; W -= rho lr sqrt(RC)/||Oh|| Oh
    // ResQAdam (arXiv 2611.08924): BF16 dense momentum [numel], F32 top-r bases U [L*R*r], V [L*C*r], F32 projected Adam moments [2*L*r*r].
    // op_params[GGML_OPT_STEP_OP_BLOCK] carries the requested rank r (clamped to min(R, C)).
    GGML_OPT_STEP_RULE_RESQADAM  = 7,
    // ZIP-SR 4-bit AdamW (arXiv 2610.12444): packed 4-bit NF4 m_q4 [nb*B/2], m_s f32 [nb], packed 4-bit v_q4 [nb*B/2] (preconditioner-space SR), v_s f32 [nb].
    GGML_OPT_STEP_RULE_ADAMW4BIT = 8,
    // 8-bit & 4-bit Lion (IST-DASLab/GSQ style 1-moment sign optimizer): m_q i8 [nb*B] or m_q4 i8 [nb*B/2], m_s f32 [nb].
    GGML_OPT_STEP_RULE_LION8BIT  = 9,
    GGML_OPT_STEP_RULE_LION4BIT  = 10,
    // ADOPT (NeurIPS 2024): F32 m [numel], v [numel]; preconditions by sqrt(v_{t-1}) before updating v_t.
    GGML_OPT_STEP_RULE_ADOPT     = 11,
    // APOLLO-Mini (MLSys 2025): stateless Rademacher projection P [r, R], F32 m_sub [L*r*C], v_sub [L*r*C].
    GGML_OPT_STEP_RULE_APOLLO    = 12,
    // Dion (2025): F32 error-feedback momentum M [numel], F32 warm-start right basis Q [L*C*r].
    GGML_OPT_STEP_RULE_DION      = 13,
    // Dion3 (2025/2026): Polar Express Gram Newton-Schulz + warm-start low-rank orthonormalization with error-feedback momentum M [numel] and right basis Q [L*C*r].
    GGML_OPT_STEP_RULE_DION3     = 14,
    // MARS-M (2025): variance-reduced AdamW via scaled stochastic recursive momentum: F32 m [numel], v [numel], g_prev [numel].
    GGML_OPT_STEP_RULE_MARS_M    = 15,
    // Schedule-Free AdamW (Defazio et al. 2024): F32 base iterate z [numel], F32 second moment v [numel]; param holds interpolated y (train) or averaged x (eval).
    GGML_OPT_STEP_RULE_SCHEDULE_FREE = 16,
};

// Newton-Schulz coefficients and the iteration count of the matrix rules (Muon, Jordan et al.; the same numbers as qat_opt.py NS_COEFFS)
#define GGML_OPT_NS_A      3.4445f
#define GGML_OPT_NS_B     (-4.7750f)
#define GGML_OPT_NS_C      2.0315f
#define GGML_OPT_NS_STEPS  5
#define GGML_OPT_DION3_GRAM_STEPS 7
#define GGML_OPT_NS_EPS    1e-7f

// Polar Express (Amsel et al. 2025/2026) 5-step minimax-optimal degree-5 odd polynomial schedule on [1e-3, 1] with safety factor 1.01,
// followed by asymptotic quintic Newton-Schulz polish (1.875, -1.25, 0.375) for step >= 5 (used by Dion3 Gram ortho).
// p_k(x) = a_k * x + b_k * x^3 + c_k * x^5. Shared between CPU, CUDA, and Python for bit-identical trajectories.
GGML_OPT_HD void ggml_opt_polar_express_coeffs(int step, float * a, float * b, float * c) {
    switch (step) {
        case 0:  *a = 8.3864642f; *b = -24.3696499f; *c = 17.7251165f; break;
        case 1:  *a = 4.1423074f; *b =  -3.0181404f; *c =  0.5525975f; break;
        case 2:  *a = 3.9285941f; *b =  -2.8723305f; *c =  0.5365259f; break;
        case 3:  *a = 3.2762506f; *b =  -2.4117832f; *c =  0.4860086f; break;
        case 4:  *a = 2.3018249f; *b =  -1.6762778f; *c =  0.4229524f; break;
        default: *a = 1.8750000f; *b =  -1.2500000f; *c =  0.3750000f; break;
    }
}

GGML_OPT_HD void ggml_opt_ns_step_coeffs(int step, bool polar_express, float * a, float * b, float * c) {
    if (polar_express) {
        ggml_opt_polar_express_coeffs(step, a, b, c);
    } else {
        *a = GGML_OPT_NS_A;
        *b = GGML_OPT_NS_B;
        *c = GGML_OPT_NS_C;
    }
}

// Decoupled weight decay helper supporting Cautious Weight Decay (CWD, ICLR 2026):
// when cwd != false and wd > 0, weight decay is applied ONLY where upd_dir * w >= 0.0f.
// When cwd == false, preserves the exact w * (1.0f - lr * wd) - step_delta expression.
GGML_OPT_HD float ggml_opt_apply_update(float w, float lr, float wd, bool cwd, float upd_dir, float step_delta) {
    if (cwd) {
        if (wd > 0.0f && (upd_dir * w >= 0.0f)) {
            return w - lr * wd * w - step_delta;
        }
        return w - step_delta;
    }
    return w * (1.0f - lr * wd) - step_delta;
}

// how the new value is written back to a non-F32 parameter (op_params[1])
enum ggml_opt_step_round {
    GGML_OPT_STEP_ROUND_NEAREST    = 0,
    GGML_OPT_STEP_ROUND_STOCHASTIC = 1,
};

// op_params (int32 words)
#define GGML_OPT_STEP_OP_RULE     0
#define GGML_OPT_STEP_OP_ROUND    1
#define GGML_OPT_STEP_OP_SEED     2   // uint32
#define GGML_OPT_STEP_OP_SALT     3   // uint32
#define GGML_OPT_STEP_OP_OFF_LO   4   // global element offset of this tensor's element 0 (shards), low / high 32 bits
#define GGML_OPT_STEP_OP_OFF_HI   5
#define GGML_OPT_STEP_OP_BLOCK    6   // 8-bit AdamW block size
#define GGML_OPT_STEP_OP_HAS_MASTER 7 // src[3] is an F32 master copy of the parameter

// the F32 parameter vector (src[2])
#define GGML_OPT_STEP_N_PARS   20
#define GGML_OPT_STEP_PAR_LR            0
#define GGML_OPT_STEP_PAR_BETA1         1
#define GGML_OPT_STEP_PAR_BETA2         2
#define GGML_OPT_STEP_PAR_EPS           3
#define GGML_OPT_STEP_PAR_WD            4
#define GGML_OPT_STEP_PAR_BETA1H        5   // 1 / (1 - beta1^t)
#define GGML_OPT_STEP_PAR_BETA2H        6   // 1 / (1 - beta2^t)
#define GGML_OPT_STEP_PAR_STEP_F        7   // t as a float (Adafactor decay)
#define GGML_OPT_STEP_PAR_STEP_U32      8   // t as the BITS of a uint32 (the RNG counter; exact for any step count)
#define GGML_OPT_STEP_PAR_CLIP_D        9   // Adafactor update clipping threshold d
#define GGML_OPT_STEP_PAR_MOMENTUM      10  // SGD momentum
#define GGML_OPT_STEP_PAR_ACTIVE        11  // 0: not a step ubatch, the op is the identity (state untouched)
#define GGML_OPT_STEP_PAR_RHO           12  // matrix rules: update scale rho (0.2); BETA1 is mu (MeqMuon) or b1 (NorMuon), BETA2 is b2, EPS is the NorMuon eps
#define GGML_OPT_STEP_PAR_INTERVAL      13  // ResQAdam: subspace refresh interval tau (steps; <= 0 -> 400)
#define GGML_OPT_STEP_PAR_CAUTIOUS      14  // Cautious Optimizers (arXiv 2411.16085): non-zero masks updates where upd*g <= 0 and rescales by 1/mean(mask)
#define GGML_OPT_STEP_PAR_CWD           15  // Cautious Weight Decay (ICLR 2026): non-zero applies decoupled WD only where upd * w >= 0
#define GGML_OPT_STEP_PAR_POLAR_EXPRESS 16  // Polar Express (2025/2026): non-zero uses 5-step minimax polynomial schedule in MeqMuon/NorMuon
#define GGML_OPT_STEP_PAR_MARS_GAMMA    17  // MARS-M: recursive momentum variance-reduction scaling gamma (default 0.025)
#define GGML_OPT_STEP_PAR_SF_BETA       18  // Schedule-Free AdamW: interpolation weight beta (default 0.9)
#define GGML_OPT_STEP_PAR_SF_MODE       19  // Schedule-Free AdamW: 0 = train step, >0 = train->eval (y->x), <0 = eval->train (x->y)

#define GGML_OPT_RESQADAM_Q_ITER    4   // subspace iteration steps for top-r SVD of M_t

// ---------------------------------------------------------------------------------------------------------------------------------
// counter based RNG

GGML_OPT_HD uint64_t ggml_opt_sr_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

GGML_OPT_HD uint32_t ggml_opt_sr_rand(uint32_t seed, uint32_t salt, uint32_t step, uint32_t stream, uint64_t idx) {
    const uint64_t k = ((uint64_t) seed << 32 | salt) ^ ((uint64_t) step * 0x9E3779B97F4A7C15ULL + (uint64_t) stream * 0xD1B54A32D192ED03ULL);
    return (uint32_t) (ggml_opt_sr_mix64(ggml_opt_sr_mix64(k) + idx * 0x9E3779B97F4A7C15ULL) >> 32);
}

// FNV-1a of a parameter name -> the salt
static inline uint32_t ggml_opt_name_salt(const char * name) {
    uint32_t h = 2166136261u;
    for (; name && *name; ++name) {
        h = (h ^ (uint8_t) *name) * 16777619u;
    }
    return h;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// bit level conversions (no library calls, so CPU == CUDA)

GGML_OPT_HD uint32_t ggml_opt_f2u(float f) { union { float f; uint32_t u; } c; c.f = f; return c.u; }
GGML_OPT_HD float    ggml_opt_u2f(uint32_t u) { union { float f; uint32_t u; } c; c.u = u; return c.f; }

GGML_OPT_HD uint16_t ggml_opt_f32_to_bf16_rn(float f) {
    uint32_t u = ggml_opt_f2u(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t) ((u >> 16) | 64);   // NaN stays NaN
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

GGML_OPT_HD float ggml_opt_bf16_to_f32(uint16_t h) { return ggml_opt_u2f((uint32_t) h << 16); }

// bf16, stochastic: round up with probability (low 16 bits) / 65536, so E[result] == f exactly
GGML_OPT_HD uint16_t ggml_opt_f32_to_bf16_sr(float f, uint32_t rnd) {
    const uint32_t u = ggml_opt_f2u(f);
    if ((u & 0x7fffffffu) >= 0x7f800000u) {
        return ggml_opt_f32_to_bf16_rn(f);   // inf / NaN
    }
    const uint32_t r = u + (rnd & 0xffffu);
    if ((r & 0x7fffffffu) >= 0x7f800000u) {
        return ggml_opt_f32_to_bf16_rn(f);   // would carry into inf: keep the nearest
    }
    return (uint16_t) (r >> 16);
}

GGML_OPT_HD float ggml_opt_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    if (e == 0) {
        if (m == 0) {
            return ggml_opt_u2f(sign);
        }
        // subnormal: normalise
        int s = 0;
        while (!(m & 0x400u)) { m <<= 1; ++s; }
        m &= 0x3ffu;
        return ggml_opt_u2f(sign | ((uint32_t) (127 - 15 - s + 1) << 23) | (m << 13));
    }
    if (e == 31) {
        return ggml_opt_u2f(sign | 0x7f800000u | (m << 13));
    }
    return ggml_opt_u2f(sign | ((e + 127 - 15) << 23) | (m << 13));
}

// round to nearest even
GGML_OPT_HD uint16_t ggml_opt_f32_to_f16_rn(float f) {
    const uint32_t u    = ggml_opt_f2u(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t a    = u & 0x7fffffffu;
    if (a > 0x7f800000u) {
        return (uint16_t) (sign | 0x7e00u);
    }
    if (a >= 0x477ff000u) {                // >= 65520 rounds to inf
        return (uint16_t) (sign | 0x7c00u);
    }
    if (a < 0x38800000u) {                 // below the smallest normal half (2^-14): subnormal or zero
        if (a < 0x33000000u) {             // < 2^-25: rounds to zero (2^-25 itself is the tie to even = 0)
            return (uint16_t) sign;
        }
        const uint32_t e   = a >> 23;      // 102..112
        const uint32_t man = (a & 0x7fffffu) | 0x800000u;
        const uint32_t sh  = 126 - e;      // shift so that the result is in units of 2^-24
        uint32_t q = man >> sh;
        const uint32_t rem  = man & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (q & 1u))) {
            ++q;
        }
        return (uint16_t) (sign | q);
    }
    uint32_t h = ((a >> 13) - ((127 - 15) << 10));
    const uint32_t rem = a & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        ++h;                               // may carry into the exponent / inf, which is correct
    }
    return (uint16_t) (sign | h);
}

// f16, stochastic: the two neighbours of f, the upper one with probability (f - lo) / (hi - lo)
GGML_OPT_HD uint16_t ggml_opt_f32_to_f16_sr(float f, uint32_t rnd) {
    const uint16_t h = ggml_opt_f32_to_f16_rn(f);
    if ((h & 0x7c00u) == 0x7c00u) {
        return h;                          // inf / NaN (overflow saturates to the nearest)
    }
    const float y = ggml_opt_f16_to_f32(h);
    if (y == f) {
        return h;
    }
    uint16_t lo, hi;
    const bool neg = (h & 0x8000u) != 0;
    // the neighbour on the other side of f than y: toward +inf is mag+1 for positives, mag-1 for negatives
    uint16_t other;
    if ((y < f) == !neg) {
        other = (uint16_t) (h + 1);        // away from zero
    } else {
        other = (h & 0x7fffu) == 0 ? (uint16_t) ((h ^ 0x8000u) | 1u) : (uint16_t) (h - 1);   // toward zero (through zero: smallest of the other sign)
    }
    if (y < f) { lo = h; hi = other; } else { lo = other; hi = h; }
    if ((hi & 0x7c00u) == 0x7c00u) {
        return h;
    }
    const float flo = ggml_opt_f16_to_f32(lo);
    const float fhi = ggml_opt_f16_to_f32(hi);
    const float p   = (f - flo) / (fhi - flo);
    const float u   = (float) (rnd >> 8) * (1.0f / 16777216.0f);
    return u < p ? hi : lo;
}

// 8-bit block code of the AdamW moments: value = sign * absmax * (q / levels)^2, stochastic rounding of q (see scripts/littlebit/qat_opt.py)
GGML_OPT_HD int ggml_opt_q8_encode(float x, float absmax, float levels, bool is_signed, uint32_t rnd) {
    const float a = fabsf(x);
    float y = sqrtf(a / fmaxf(absmax, 1e-30f)) * levels;
    const float u = (float) (rnd >> 8) * (1.0f / 16777216.0f);
    float q = floorf(y + u);
    q = fminf(fmaxf(q, 0.0f), levels);
    return is_signed ? (x < 0.0f ? -(int) q : (int) q) : (int) q;
}

GGML_OPT_HD float ggml_opt_q8_decode(int q, float absmax, float levels) {
    const float f = (float) q / levels;
    return (f < 0.0f ? -f * f : f * f) * absmax;
}

// the smallest nonzero level of the second moment is (1/255)^2: floor the dequantised v at a quarter of it (qat_opt.py)
#define GGML_OPT_Q8_V_FLOOR ((0.5f / 255.0f) * (0.5f / 255.0f))

// ---------------------------------------------------------------------------------------------------------------------------------
// 4-bit ZIP-SR AdamW helpers (arXiv 2610.12444): NF4 first moment + zero-inclusive 4-bit second moment with preconditioner-space SR

GGML_OPT_HD float ggml_opt_nf4_level(int code) {
    static const float tbl[16] = {
        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
        -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
         0.07958029955625534f,  0.16093020141124725f,  0.24611230194568634f, 0.33791524171829224f,
         0.44070982933044434f,  0.5626170039176941f,   0.7229568362236023f,  1.0f,
    };
    return tbl[code & 15];
}

GGML_OPT_HD float ggml_opt_nf4_decode(int code, float scale) {
    return ggml_opt_nf4_level(code) * scale;
}

GGML_OPT_HD int ggml_opt_nf4_encode(float x, float absmax) {
    if (absmax <= 1e-30f) return 7;
    float xn = x / absmax;
    if (xn <= -1.0f) return 0;
    if (xn >=  1.0f) return 15;
    int lo = 0, hi = 15;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (ggml_opt_nf4_level(mid) <= xn) lo = mid; else hi = mid;
    }
    return (xn - ggml_opt_nf4_level(lo)) >= (ggml_opt_nf4_level(hi) - xn) ? hi : lo;
}

GGML_OPT_HD float ggml_opt_v4_decode(int code, float vmax) {
    const float f = (float) (code & 15) * (1.0f / 15.0f);
    return f * f * vmax;
}

// Zero-Inclusive Preconditioner-Space Stochastic Rounding (ZIP-SR, arXiv 2610.12444)
GGML_OPT_HD int ggml_opt_v4_encode_zipsr(float v, float vmax, float inv_sqrt_bc2, float eps, uint32_t rnd) {
    if (v <= 0.0f || vmax <= 1e-30f) return 0;
    const float vn = v / vmax;
    if (vn >= 1.0f) return 15;
    int k_lo = (int) floorf(sqrtf(vn) * 15.0f);
    if (k_lo < 0) k_lo = 0;
    if (k_lo > 14) k_lo = 14;
    const int k_hi = k_lo + 1;
    const float f_lo = (float) k_lo * (1.0f / 15.0f);
    const float f_hi = (float) k_hi * (1.0f / 15.0f);
    const float v_lo = f_lo * f_lo * vmax;
    const float v_hi = f_hi * f_hi * vmax;
    const float phi_lo = 1.0f / (sqrtf(v_lo) * inv_sqrt_bc2 + eps);
    const float phi_hi = 1.0f / (sqrtf(v_hi) * inv_sqrt_bc2 + eps);
    const float phi_v  = 1.0f / (sqrtf(v)    * inv_sqrt_bc2 + eps);
    const float denom  = phi_lo - phi_hi;
    float p_hi = denom > 1e-30f ? (phi_lo - phi_v) / denom : 0.0f;
    if (p_hi < 0.0f) p_hi = 0.0f;
    if (p_hi > 1.0f) p_hi = 1.0f;
    const float u = (float) (rnd >> 8) * (1.0f / 16777216.0f);
    return u < p_hi ? k_hi : k_lo;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// ResQAdam shared helpers (exact r x r symmetric Jacobi eigendecomposition, Rayleigh-Ritz W_U, LDAdam transport, projected Adam)
// All small r x r algebra runs in double precision and is shared between CPU and CUDA so both backends match closely.

GGML_OPT_HD int64_t ggml_opt_resqadam_eff_rank(int64_t R, int64_t C, int rank) {
    const int64_t mn = R < C ? R : C;
    const int64_t r  = rank > 0 ? (int64_t) rank : 32;
    return r < mn ? r : mn;
}

GGML_OPT_HD int64_t ggml_opt_apollo_eff_rank(int64_t R, int64_t C, int rank) {
    (void) C;
    int64_t r = rank > 0 ? (int64_t) rank : 1;
    if (r > R) r = R;
    if (r > 32) r = 32;
    return r > 0 ? r : 1;
}

GGML_OPT_HD int64_t ggml_opt_dion_eff_rank(int64_t R, int64_t C, int rank) {
    const int64_t mn = R < C ? R : C;
    int64_t r = rank > 0 ? (int64_t) rank : 16;
    if (r > mn) r = mn;
    return r > 0 ? r : 1;
}

// Stateless Rademacher entry (+1/-1)/sqrt(r) for APOLLO-Mini projection P[l, k, row] (stream 4).
GGML_OPT_HD float ggml_opt_apollo_proj_val(
        uint32_t seed, uint32_t salt, uint32_t refresh_id, uint64_t flat_idx, float inv_sqrt_r) {
    const uint32_t rnd = ggml_opt_sr_rand(seed, salt, refresh_id, 4u, flat_idx);
    return (rnd & 1u) ? inv_sqrt_r : -inv_sqrt_r;
}

// Deterministic uniform [-1, 1] entry for initial ResQAdam subspace sketch (stream 3)
GGML_OPT_HD float ggml_opt_resqadam_sketch_val(uint32_t seed, uint32_t salt, uint32_t step, uint64_t idx) {
    const int32_t s = (int32_t) ggml_opt_sr_rand(seed, salt, step, 3u, idx);
    return (float) s * (1.0f / 2147483648.0f);
}

// Cyclic Jacobi eigendecomposition of symmetric r x r matrix S (row-major, overwritten with eigenvalues on diagonal).
// V (row-major r x r) receives orthonormal eigenvectors as COLUMNS, sorted by descending eigenvalue.
GGML_OPT_HD void ggml_opt_resqadam_jacobi_sym(int r, double * S, double * V) {
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            V[i*r + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    const int max_sweeps = 32;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < r; ++p) {
            for (int q = p + 1; q < r; ++q) {
                const double spq = S[p*r + q];
                off += spq * spq;
            }
        }
        if (off <= 1e-28) {
            break;
        }
        for (int p = 0; p < r; ++p) {
            for (int q = p + 1; q < r; ++q) {
                const double apq = S[p*r + q];
                if (fabs(apq) <= 1e-18) {
                    continue;
                }
                const double app = S[p*r + p];
                const double aqq = S[q*r + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t   = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                                : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                const double c   = 1.0 / sqrt(1.0 + t * t);
                const double s   = t * c;
                S[p*r + p] = app - t * apq;
                S[q*r + q] = aqq + t * apq;
                S[p*r + q] = 0.0;
                S[q*r + p] = 0.0;
                for (int k = 0; k < r; ++k) {
                    if (k == p || k == q) {
                        continue;
                    }
                    const double skp = S[k*r + p];
                    const double skq = S[k*r + q];
                    const double np  = c * skp - s * skq;
                    const double nq  = s * skp + c * skq;
                    S[k*r + p] = np; S[p*r + k] = np;
                    S[k*r + q] = nq; S[q*r + k] = nq;
                }
                for (int k = 0; k < r; ++k) {
                    const double vkp = V[k*r + p];
                    const double vkq = V[k*r + q];
                    V[k*r + p] = c * vkp - s * vkq;
                    V[k*r + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    // Sort eigenvalues descending (selection sort keeps swap count <= r)
    for (int i = 0; i < r - 1; ++i) {
        int best = i;
        double best_v = S[i*r + i];
        for (int j = i + 1; j < r; ++j) {
            if (S[j*r + j] > best_v) {
                best_v = S[j*r + j];
                best = j;
            }
        }
        if (best != i) {
            const double tmp = S[i*r + i];
            S[i*r + i] = S[best*r + best];
            S[best*r + best] = tmp;
            for (int k = 0; k < r; ++k) {
                const double tv = V[k*r + i];
                V[k*r + i] = V[k*r + best];
                V[k*r + best] = tv;
            }
        }
    }
}

// Compute exact SVD of small r x r core B (row-major float[r*r]): B = W_U * diag(sigma) * W_V^T.
// Uses double scratch S_d[r*r], V_d[r*r], U_d[r*r]; writes orthonormal row-major float W_U[r*r], W_V[r*r].
GGML_OPT_HD void ggml_opt_resqadam_core_svd(int r, const float * B, float * W_U, float * W_V, double * S_d, double * V_d, double * U_d) {
    // S = B^T B
    for (int i = 0; i < r; ++i) {
        for (int j = i; j < r; ++j) {
            double s = 0.0;
            for (int k = 0; k < r; ++k) {
                s += (double) B[k*r + i] * (double) B[k*r + j];
            }
            S_d[i*r + j] = s;
            S_d[j*r + i] = s;
        }
    }
    ggml_opt_resqadam_jacobi_sym(r, S_d, V_d);
    // U_d = B * V_d, then orthonormalise columns with double-MGS + canonical basis completion
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            double s = 0.0;
            for (int k = 0; k < r; ++k) {
                s += (double) B[i*r + k] * V_d[k*r + j];
            }
            U_d[i*r + j] = s;
        }
    }
    for (int j = 0; j < r; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < j; ++p) {
                double dot = 0.0;
                for (int i = 0; i < r; ++i) dot += U_d[i*r + p] * U_d[i*r + j];
                for (int i = 0; i < r; ++i) U_d[i*r + j] -= dot * U_d[i*r + p];
            }
        }
        double nrm = 0.0;
        for (int i = 0; i < r; ++i) nrm += U_d[i*r + j] * U_d[i*r + j];
        nrm = sqrt(nrm);
        if (nrm > 1e-12) {
            const double inv = 1.0 / nrm;
            for (int i = 0; i < r; ++i) U_d[i*r + j] *= inv;
        } else {
            for (int c = 0; c < r; ++c) {
                for (int i = 0; i < r; ++i) U_d[i*r + j] = (i == c) ? 1.0 : 0.0;
                for (int pass = 0; pass < 2; ++pass) {
                    for (int p = 0; p < j; ++p) {
                        double dot = 0.0;
                        for (int i = 0; i < r; ++i) dot += U_d[i*r + p] * U_d[i*r + j];
                        for (int i = 0; i < r; ++i) U_d[i*r + j] -= dot * U_d[i*r + p];
                    }
                }
                nrm = 0.0;
                for (int i = 0; i < r; ++i) nrm += U_d[i*r + j] * U_d[i*r + j];
                nrm = sqrt(nrm);
                if (nrm > 0.1) {
                    const double inv = 1.0 / nrm;
                    for (int i = 0; i < r; ++i) U_d[i*r + j] *= inv;
                    break;
                }
            }
        }
    }
    for (int i = 0; i < r * r; ++i) {
        W_U[i] = (float) U_d[i];
        W_V[i] = (float) V_d[i];
    }
}

// LDAdam statistical state transport (arXiv 2611.08924 Appendix A Eqs. 11-16):
// P = U_new^T U_old, Q = V_old^T V_new (row-major r x r float).
// Updates m_sub, v_sub in place using previous step t_prev = step - 1 >= 1.
// Uses double scratch T1[r*r], T2[r*r], T3[r*r].
GGML_OPT_HD void ggml_opt_resqadam_transport(
        int r, const float * P, const float * Q, float * m_sub, float * v_sub,
        double b1, double b2, uint32_t t_prev, double * T1, double * T2, double * T3) {
    const double bc1 = 1.0 - pow(b1, (double) t_prev);
    const double bc2 = 1.0 - pow(b2, (double) t_prev);
    const double ibc1 = bc1 > 0.0 ? 1.0 / bc1 : 1.0;
    const double ibc2 = bc2 > 0.0 ? 1.0 / bc2 : 1.0;
    // T1 = m_hat_old, T3 = var_old = v_hat_old - m_hat_old^2
    for (int i = 0; i < r * r; ++i) {
        const double mh = (double) m_sub[i] * ibc1;
        const double vh = (double) v_sub[i] * ibc2;
        T1[i] = mh;
        T3[i] = vh - mh * mh;
    }
    // T2 = P * m_hat_old
    for (int a = 0; a < r; ++a) {
        for (int j = 0; j < r; ++j) {
            double s = 0.0;
            for (int i = 0; i < r; ++i) s += (double) P[a*r + i] * T1[i*r + j];
            T2[a*r + j] = s;
        }
    }
    // T1 = m_hat_new = T2 * Q
    for (int a = 0; a < r; ++a) {
        for (int b = 0; b < r; ++b) {
            double s = 0.0;
            for (int j = 0; j < r; ++j) s += T2[a*r + j] * (double) Q[j*r + b];
            T1[a*r + b] = s;
        }
    }
    // T2 = P^2 * var_old
    for (int a = 0; a < r; ++a) {
        for (int j = 0; j < r; ++j) {
            double s = 0.0;
            for (int i = 0; i < r; ++i) {
                const double p = (double) P[a*r + i];
                s += (p * p) * T3[i*r + j];
            }
            T2[a*r + j] = s;
        }
    }
    // v_hat_new = max(T2 * Q^2 + m_hat_new^2, 0), then reapply bias factors
    for (int a = 0; a < r; ++a) {
        for (int b = 0; b < r; ++b) {
            double s = 0.0;
            for (int j = 0; j < r; ++j) {
                const double q = (double) Q[j*r + b];
                s += T2[a*r + j] * (q * q);
            }
            const double mh_new = T1[a*r + b];
            const double vh_new = s + mh_new * mh_new;
            m_sub[a*r + b] = (float) (bc1 * mh_new);
            v_sub[a*r + b] = (float) (bc2 * (vh_new > 0.0 ? vh_new : 0.0));
        }
    }
}

// Projected Adam in the r x r principal coordinate space (Eqs. 17-19, Algorithm 2).
GGML_OPT_HD void ggml_opt_resqadam_proj_adam(
        int r, const float * G_par, float * m_sub, float * v_sub, float * A_hat,
        float b1, float b2, float b1h, float b2h, float eps) {
    const int rr = r * r;
    for (int i = 0; i < rr; ++i) {
        const float gp = G_par[i];
        const float m  = b1 * m_sub[i] + (1.0f - b1) * gp;
        const float v  = b2 * v_sub[i] + (1.0f - b2) * gp * gp;
        m_sub[i] = m;
        v_sub[i] = v;
        const float mh = m * b1h;
        const float vh = v * b2h;
        A_hat[i] = mh / (sqrtf(vh > 0.0f ? vh : 0.0f) + eps);
    }
}
