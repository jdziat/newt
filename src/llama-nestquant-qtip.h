#pragma once

// ============================================================================
// Llama NestQuant (8D Gosset E8 Nested Lattice) + QTIP (Bitshift Trellis
// VQ with Viterbi DP) + FLUTE (Pre-Expanded SRAM-LUT Packing)
//
// Header-only C++17 implementation with zero external dependencies:
//   1. Exact 8D Gosset E8 Conway-Sloane (1982) Algorithm 2 closest-point
//      quantizer, unimodular generator G_E8 / G_E8^{-1}, and exact integer
//      Voronoi coset decoder (bit-identical to CUDA device decoder).
//   2. NestQuant nested lattice codec (E8 / q*E8 for q = 2 -> 1.0 bpw,
//      q = 3 -> ~1.58 bpw, q = 4 -> 2.0 bpw) with optional 8D/16D randomized
//      Walsh-Hadamard incoherence rotation and FP16 per-group scaling.
//   3. QTIP-style L-bit shift-register trellis VQ with deterministic stratified
//      Gaussian-matched codebook and exact Viterbi dynamic programming encoder
//      (plus greedy baseline encoder for verification).
//   4. FLUTE-style packed K-bit (2-bit / 4-bit) weights + FP16 group scales +
//      256-entry pre-expanded vector LUT ([256, 4] for 2-bit, [256, 2] for
//      4-bit) for zero-bitshift SRAM-LUT mpGEMM.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace llama_nq_detail {

static inline uint64_t splitmix64(uint64_t & state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline int32_t floor_div_pos(int32_t a, int32_t d) {
    const int32_t q = a / d;
    const int32_t r = a % d;
    return q - (r < 0 ? 1 : 0);
}

static inline int32_t pos_mod(int32_t a, int32_t m) {
    const int32_t r = a % m;
    return r < 0 ? (r + m) : r;
}

// Acklam's rational approximation to the inverse standard normal CDF Phi^{-1}(p),
// accurate to < 1.15e-9 across (0, 1).
static inline double inv_norm_cdf(double p) {
    if (p <= 0.0) return -8.0;
    if (p >= 1.0) return  8.0;

    static constexpr double a[6] = {
        -3.969683028665376e+01,  2.209460984245205e+02,
        -2.759285104469687e+02,  1.383577518672690e+02,
        -3.066479806614716e+01,  2.506628277459239e+00
    };
    static constexpr double b[5] = {
        -5.447609879822406e+01,  1.615858368580409e+02,
        -1.556989798598866e+02,  6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static constexpr double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00,  2.938163982698783e+00
    };
    static constexpr double d[4] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00
    };

    const double p_low  = 0.02425;
    const double p_high = 1.0 - p_low;

    if (p < p_low) {
        const double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    if (p <= p_high) {
        const double q = p - 0.5;
        const double r = q * q;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    }
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
}

// Exact integer D8 closest-point helper for scaled rational vector y_num / D,
// where D = 2 * q > 0. Returns exact squared distance in units of 1 / D^2.
static inline int32_t d8_closest_int_scaled(
        const int32_t y_num[8],
        int32_t       q,
        int32_t       f_out[8]) {
    const int32_t D = 2 * q;
    int32_t err[8];
    int32_t sum_f = 0;

    for (int i = 0; i < 8; ++i) {
        const int32_t fi = floor_div_pos(y_num[i] + q, D);
        f_out[i] = fi;
        err[i]   = y_num[i] - D * fi; // in [-q, q - 1]
        sum_f   += fi;
    }

    if ((sum_f % 2) != 0) {
        int     best_k   = 0;
        int32_t best_abs = -1;
        for (int i = 0; i < 8; ++i) {
            const int32_t ae = err[i] < 0 ? -err[i] : err[i];
            if (ae > best_abs) {
                best_abs = ae;
                best_k   = i;
            }
        }
        f_out[best_k] += (err[best_k] >= 0 ? 1 : -1);
    }

    int32_t dist2 = 0;
    for (int i = 0; i < 8; ++i) {
        const int32_t e = y_num[i] - D * f_out[i];
        dist2 += e * e;
    }
    return dist2;
}

} // namespace llama_nq_detail

// ============================================================================
// IEEE-754 Binary16 (FP16) Conversion Helpers (Exact Round-to-Nearest-Even)
// ============================================================================

static inline uint16_t llama_nq_fp32_to_fp16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t frac = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        if (frac == 0u) {
            return (uint16_t) (sign | 0x7C00u);
        }
        return (uint16_t) (sign | 0x7E00u | (frac >> 13));
    }

    const int32_t new_exp = (int32_t) exp - 127 + 15;
    if (new_exp >= 31) {
        // Clamp overflow to max finite FP16 (65504.0) to avoid Inf in scales/weights
        return (uint16_t) (sign | 0x7BFFu);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return (uint16_t) sign;
        }
        const uint32_t mant = frac | 0x800000u;
        const uint32_t shift = (uint32_t) (14 - new_exp);
        uint32_t half_mant = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half_mant & 1u) != 0u)) {
            ++half_mant;
        }
        return (uint16_t) (sign | half_mant);
    }

    uint32_t h_exp  = (uint32_t) new_exp;
    uint32_t h_frac = frac >> 13;
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u) != 0u)) {
        ++h_frac;
        if (h_frac == 0x400u) {
            h_frac = 0u;
            ++h_exp;
            if (h_exp >= 31u) {
                return (uint16_t) (sign | 0x7BFFu);
            }
        }
    }
    return (uint16_t) (sign | (h_exp << 10) | h_frac);
}

static inline float llama_nq_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;

    uint32_t bits = 0;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t m = frac;
            int32_t  e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// ============================================================================
// 1. Exact 8D Gosset E8 Conway-Sloane (1982) Closest-Point Lattice Quantizer
// ============================================================================

// Exact closest point in D8 = { z in Z^8 : sum(z) is even }.
static inline void llama_d8_closest_point(const float x[8], float p[8]) {
    double f[8];
    double delta[8];
    int64_t sum_int = 0;

    for (int i = 0; i < 8; ++i) {
        const double xi = (double) x[i];
        const double fi = std::floor(xi + 0.5);
        f[i]     = fi;
        delta[i] = xi - fi; // in [-0.5, 0.5)
        sum_int += (int64_t) fi;
    }

    if ((sum_int % 2) != 0) {
        int    best_k   = 0;
        double best_abs = -1.0;
        for (int i = 0; i < 8; ++i) {
            const double ad = std::fabs(delta[i]);
            if (ad > best_abs) {
                best_abs = ad;
                best_k   = i;
            }
        }
        f[best_k] += (delta[best_k] >= 0.0 ? 1.0 : -1.0);
    }

    for (int i = 0; i < 8; ++i) {
        p[i] = (float) f[i];
    }
}

// Conway & Sloane (1982) Algorithm 2: exact closest point in E8 = D8 U (D8 + 1/2).
static inline void llama_e8_closest_point(const float x[8], float p[8]) {
    float p0[8];
    llama_d8_closest_point(x, p0);

    float x_shift[8];
    for (int i = 0; i < 8; ++i) {
        x_shift[i] = x[i] - 0.5f;
    }
    float q1[8];
    llama_d8_closest_point(x_shift, q1);

    float p1[8];
    double d0 = 0.0;
    double d1 = 0.0;
    for (int i = 0; i < 8; ++i) {
        p1[i] = q1[i] + 0.5f;
        const double e0 = (double) x[i] - (double) p0[i];
        const double e1 = (double) x[i] - (double) p1[i];
        d0 += e0 * e0;
        d1 += e1 * e1;
    }

    const float * best = (d0 <= d1) ? p0 : p1;
    for (int i = 0; i < 8; ++i) {
        p[i] = best[i];
    }
}

// Verify exact E8 lattice membership: all integer coords with even sum,
// or all half-integer coords with even sum.
static inline bool llama_e8_is_lattice_point(const float p[8], float tol = 1e-5f) {
    bool all_int  = true;
    bool all_half = true;
    int64_t sum_int  = 0;
    int64_t sum_half = 0;

    for (int i = 0; i < 8; ++i) {
        const double v  = (double) p[i];
        const double ri = std::round(v);
        if (std::fabs(v - ri) > (double) tol) {
            all_int = false;
        } else {
            sum_int += (int64_t) ri;
        }

        const double vh = v - 0.5;
        const double rh = std::round(vh);
        if (std::fabs(vh - rh) > (double) tol) {
            all_half = false;
        } else {
            sum_half += (int64_t) rh;
        }
    }

    if (all_int && (sum_int % 2) == 0) {
        return true;
    }
    // sum(p_i) = sum(rh_i) + 4, which is even iff sum(rh_i) is even
    if (all_half && (sum_half % 2) == 0) {
        return true;
    }
    return false;
}

// Exact unimodular basis coordinates c = p * G_E8^{-1} in Z^8 for p in E8.
// Generator G_E8 (det = 1):
//   row 0: ( 2,  0,  0,  0,  0,  0,  0,  0)
//   row 1: (-1,  1,  0,  0,  0,  0,  0,  0)
//   ...
//   row 6: ( 0,  0,  0,  0,  0, -1,  1,  0)
//   row 7: (1/2, 1/2, 1/2, 1/2, 1/2, 1/2, 1/2, 1/2)
static inline void llama_e8_point_to_coords(const float p[8], int32_t c[8]) {
    int32_t p2[8];
    for (int i = 0; i < 8; ++i) {
        p2[i] = (int32_t) std::llround(2.0 * (double) p[i]);
    }
    c[7] = p2[7];
    c[6] = (p2[6] - c[7]) / 2;
    c[5] = (p2[5] + 2 * c[6] - c[7]) / 2;
    c[4] = (p2[4] + 2 * c[5] - c[7]) / 2;
    c[3] = (p2[3] + 2 * c[4] - c[7]) / 2;
    c[2] = (p2[2] + 2 * c[3] - c[7]) / 2;
    c[1] = (p2[1] + 2 * c[2] - c[7]) / 2;
    c[0] = (p2[0] + 2 * c[1] - c[7]) / 4;
}

// Exact lattice point p = c * G_E8 in E8 from integer coordinates c in Z^8.
static inline void llama_e8_coords_to_point(const int32_t c[8], float p[8]) {
    const int32_t h = c[7];
    p[0] = 0.5f * (float) (4 * c[0] - 2 * c[1] + h);
    p[1] = 0.5f * (float) (2 * c[1] - 2 * c[2] + h);
    p[2] = 0.5f * (float) (2 * c[2] - 2 * c[3] + h);
    p[3] = 0.5f * (float) (2 * c[3] - 2 * c[4] + h);
    p[4] = 0.5f * (float) (2 * c[4] - 2 * c[5] + h);
    p[5] = 0.5f * (float) (2 * c[5] - 2 * c[6] + h);
    p[6] = 0.5f * (float) (2 * c[6]            + h);
    p[7] = 0.5f * (float) (                      h);
}

// Exact integer Conway-Sloane Voronoi decoder for E8 / (q * E8):
// Computes p = v - q * Q_E8(v / q) where v = u * G_E8, using pure integer
// arithmetic so CPU and CUDA (-use_fast_math) agree bit-for-bit on all cosets.
static inline void llama_e8_voronoi_decode(const uint8_t u[8], int q, float p[8]) {
    const int32_t h = (int32_t) u[7];
    int32_t y_2q[8];
    y_2q[0] = 4 * (int32_t) u[0] - 2 * (int32_t) u[1] + h;
    y_2q[1] = 2 * (int32_t) u[1] - 2 * (int32_t) u[2] + h;
    y_2q[2] = 2 * (int32_t) u[2] - 2 * (int32_t) u[3] + h;
    y_2q[3] = 2 * (int32_t) u[3] - 2 * (int32_t) u[4] + h;
    y_2q[4] = 2 * (int32_t) u[4] - 2 * (int32_t) u[5] + h;
    y_2q[5] = 2 * (int32_t) u[5] - 2 * (int32_t) u[6] + h;
    y_2q[6] = 2 * (int32_t) u[6]                      + h;
    y_2q[7] =                                           h;

    int32_t f0[8];
    const int32_t d0 = llama_nq_detail::d8_closest_int_scaled(y_2q, q, f0);

    int32_t y_half[8];
    for (int i = 0; i < 8; ++i) {
        y_half[i] = y_2q[i] - q;
    }
    int32_t g1[8];
    const int32_t d1 = llama_nq_detail::d8_closest_int_scaled(y_half, q, g1);

    if (d0 <= d1) {
        for (int i = 0; i < 8; ++i) {
            p[i] = 0.5f * (float) (y_2q[i] - q * (2 * f0[i]));
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            p[i] = 0.5f * (float) (y_2q[i] - q * (2 * g1[i] + 1));
        }
    }
}

static inline void llama_e8_unpack_q2_code(uint8_t code, uint8_t u[8]) {
    for (int i = 0; i < 8; ++i) {
        u[i] = (uint8_t) ((code >> i) & 1u);
    }
}

static inline uint8_t llama_e8_pack_q2_code(const uint8_t u[8]) {
    uint8_t code = 0;
    for (int i = 0; i < 8; ++i) {
        code |= (uint8_t) ((u[i] & 1u) << i);
    }
    return code;
}

static inline void llama_e8_unpack_q4_code(uint16_t code, uint8_t u[8]) {
    for (int i = 0; i < 8; ++i) {
        u[i] = (uint8_t) ((code >> (2 * i)) & 3u);
    }
}

static inline uint16_t llama_e8_pack_q4_code(const uint8_t u[8]) {
    uint16_t code = 0;
    for (int i = 0; i < 8; ++i) {
        code |= (uint16_t) (((uint16_t) (u[i] & 3u)) << (2 * i));
    }
    return code;
}

static inline uint16_t llama_e8_pack_q3_code(const uint8_t u[8]) {
    uint16_t code = 0;
    uint16_t mul  = 1;
    for (int i = 0; i < 8; ++i) {
        code = (uint16_t) (code + (uint16_t) u[i] * mul);
        mul  = (uint16_t) (mul * 3u);
    }
    return code;
}

static inline void llama_e8_unpack_q3_code(uint16_t code, uint8_t u[8]) {
    uint16_t v = code;
    for (int i = 0; i < 8; ++i) {
        u[i] = (uint8_t) (v % 3u);
        v    = (uint16_t) (v / 3u);
    }
}

// Build the exact 256-entry E8 / 2E8 Voronoi codeword table [256, 8] (8 KB).
static inline void llama_e8_build_q2_lut(float lut[256 * 8]) {
    for (int code = 0; code < 256; ++code) {
        uint8_t u[8];
        llama_e8_unpack_q2_code((uint8_t) code, u);
        llama_e8_voronoi_decode(u, 2, lut + code * 8);
    }
}

// Encode an 8D scaled vector y into the best Voronoi coset codeword in E8 / q*E8.
// Uses exact Conway-Sloane nearest point in the granular region and overload-safe
// radial search (or exact 256-codebook scan for q == 2) when outside V(q * E8).
static inline void llama_e8_coset_encode(
        const float y[8],
        int         q,
        uint8_t     u_out[8],
        float       p_out[8],
        const float * q2_lut = nullptr) {
    auto dist2_8 = [](const float a[8], const float b[8]) -> double {
        double s = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double d = (double) a[i] - (double) b[i];
            s += d * d;
        }
        return s;
    };

    if (q == 2 && q2_lut != nullptr) {
        int    best_code = 0;
        double best_d2   = std::numeric_limits<double>::infinity();
        for (int c = 0; c < 256; ++c) {
            const double d2 = dist2_8(y, q2_lut + c * 8);
            if (d2 < best_d2) {
                best_d2   = d2;
                best_code = c;
            }
        }
        llama_e8_unpack_q2_code((uint8_t) best_code, u_out);
        for (int i = 0; i < 8; ++i) {
            p_out[i] = q2_lut[best_code * 8 + i];
        }
        return;
    }

    auto try_point = [&](const float cand_y[8], uint8_t u_cand[8], float p_cand[8], bool & in_voronoi) {
        float p_raw[8];
        llama_e8_closest_point(cand_y, p_raw);
        int32_t coords[8];
        llama_e8_point_to_coords(p_raw, coords);
        for (int i = 0; i < 8; ++i) {
            u_cand[i] = (uint8_t) llama_nq_detail::pos_mod(coords[i], q);
        }
        llama_e8_voronoi_decode(u_cand, q, p_cand);
        in_voronoi = true;
        for (int i = 0; i < 8; ++i) {
            if (std::fabs(p_cand[i] - p_raw[i]) > 1e-3f) {
                in_voronoi = false;
                break;
            }
        }
    };

    // Fast path: check if Q_E8(y) already lies inside V(q * E8) (~96% of Gaussian blocks at q=4).
    bool in_v = false;
    try_point(y, u_out, p_out, in_v);
    if (in_v) {
        return;
    }

    // Overload path: find closest valid Voronoi boundary codeword along and near the ray t * y.
    double best_d2 = dist2_8(y, p_out);

    // Binary search for largest scale t in (0, 1) whose Q_E8(t * y) stays in V(q * E8).
    float lo = 0.0f;
    float hi = 1.0f;
    for (int iter = 0; iter < 10; ++iter) {
        const float mid = 0.5f * (lo + hi);
        float ym[8];
        for (int i = 0; i < 8; ++i) ym[i] = y[i] * mid;
        uint8_t um[8];
        float   pm[8];
        bool    ok = false;
        try_point(ym, um, pm, ok);
        const double d2 = dist2_8(y, pm);
        if (d2 < best_d2) {
            best_d2 = d2;
            std::memcpy(u_out, um, 8);
            std::memcpy(p_out, pm, 8 * sizeof(float));
        }
        if (ok) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    // Also evaluate fine radial samples around lo to catch adjacent Voronoi boundary shells.
    static constexpr float offsets[6] = { 0.85f, 0.92f, 0.97f, 1.02f, 1.06f, 1.12f };
    for (float mult : offsets) {
        const float t = lo * mult;
        if (t <= 0.0f || t >= 1.0f) continue;
        float yt[8];
        for (int i = 0; i < 8; ++i) yt[i] = y[i] * t;
        uint8_t ut[8];
        float   pt[8];
        bool    ok = false;
        try_point(yt, ut, pt, ok);
        const double d2 = dist2_8(y, pt);
        if (d2 < best_d2) {
            best_d2 = d2;
            std::memcpy(u_out, ut, 8);
            std::memcpy(p_out, pt, 8 * sizeof(float));
        }
    }
}

// ============================================================================
// 2. Walsh-Hadamard Incoherence Rotation (8D / 16D Involutory)
// ============================================================================

static inline void llama_fwht_8(float v[8]) {
    // Stage 1 (stride 1)
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    // Stage 2 (stride 2)
    for (int i = 0; i < 8; i += 4) {
        for (int j = 0; j < 2; ++j) {
            const float a = v[i + j], b = v[i + j + 2];
            v[i + j] = a + b; v[i + j + 2] = a - b;
        }
    }
    // Stage 3 (stride 4)
    const float inv = 0.35355339059327376f; // 1 / sqrt(8)
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j]     = (a + b) * inv;
        v[j + 4] = (a - b) * inv;
    }
}

static inline void llama_fwht_16(float v[16]) {
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j], b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv = 0.25f; // 1 / sqrt(16)
    for (int i = 0; i < 16; ++i) {
        v[i] *= inv;
    }
}

// Apply blockwise randomized orthogonal Walsh-Hadamard transform to each row:
//   forward: row <- (row * D) * H_d
//   inverse: row <- (row * H_d) * D
// Because H_d^T = H_d = H_d^{-1} and D^2 = I, inverse(forward(x)) == x.
static inline void llama_fwht_apply_rows(
        float *  data,
        int      rows,
        int      cols,
        int      block_dim,
        uint64_t seed,
        bool     inverse) {
    if (block_dim != 8 && block_dim != 16) {
        return;
    }
    if ((cols % block_dim) != 0) {
        return;
    }

    std::vector<float> signs((size_t) cols);
    uint64_t st = seed ^ 0x484144414D415244ULL;
    for (int c = 0; c < cols; ++c) {
        signs[(size_t) c] = (llama_nq_detail::splitmix64(st) & 1ULL) ? 1.0f : -1.0f;
    }

    for (int r = 0; r < rows; ++r) {
        float * row = data + (size_t) r * (size_t) cols;
        if (!inverse) {
            for (int c = 0; c < cols; ++c) {
                row[c] *= signs[(size_t) c];
            }
            for (int c = 0; c < cols; c += block_dim) {
                if (block_dim == 8) llama_fwht_8(row + c);
                else                llama_fwht_16(row + c);
            }
        } else {
            for (int c = 0; c < cols; c += block_dim) {
                if (block_dim == 8) llama_fwht_8(row + c);
                else                llama_fwht_16(row + c);
            }
            for (int c = 0; c < cols; ++c) {
                row[c] *= signs[(size_t) c];
            }
        }
    }
}

// ============================================================================
// 3. NestQuant Nested Lattice Codec (E8 / q*E8, q in {2, 3, 4})
// ============================================================================

struct llama_nestquant_e8_packed {
    int      d_out         = 0;
    int      d_in          = 0;
    int      q             = 4;   // 2 -> 1.0 bpw, 3 -> ~1.58 bpw, 4 -> 2.0 bpw
    int      group_size    = 128; // multiple of 8, divides d_in
    int      hadamard_dim  = 0;   // 0 (none), 8, or 16
    uint64_t hadamard_seed = 0;

    std::vector<uint8_t>  codes_q2;   // [d_out, d_in/8] when q == 2
    std::vector<uint16_t> codes_q4;   // [d_out, d_in/8] when q == 3 or q == 4
    std::vector<uint16_t> scales_f16; // [d_out, d_in/group_size]
    std::vector<float>    q2_lut;     // [256 * 8] when q == 2

    double bits_per_weight_payload() const {
        return std::log2((double) q);
    }

    double bits_per_weight_effective() const {
        return std::log2((double) q) + 16.0 / (double) group_size;
    }
};

static inline llama_nestquant_e8_packed llama_nestquant_e8_pack(
        const float * W,
        int           d_out,
        int           d_in,
        int           q             = 4,
        int           group_size    = 128,
        int           hadamard_dim  = 0,
        uint64_t      hadamard_seed = 0xE8E81234ULL) {
    llama_nestquant_e8_packed out;
    if (W == nullptr || d_out <= 0 || d_in <= 0 || (q != 2 && q != 3 && q != 4) ||
        (d_in % 8) != 0 || group_size <= 0 || (group_size % 8) != 0 || (d_in % group_size) != 0) {
        return out;
    }
    out.d_out         = d_out;
    out.d_in          = d_in;
    out.q             = q;
    out.group_size    = group_size;
    out.hadamard_dim  = hadamard_dim;
    out.hadamard_seed = hadamard_seed;

    std::vector<float> W_rot(W, W + (size_t) d_out * (size_t) d_in);
    if (hadamard_dim == 8 || hadamard_dim == 16) {
        llama_fwht_apply_rows(W_rot.data(), d_out, d_in, hadamard_dim, hadamard_seed, /*inverse=*/false);
    }

    const int n_blocks8 = d_in / 8;
    const int n_groups  = d_in / group_size;
    const int grp_blks8 = group_size / 8;

    if (q == 2) {
        out.codes_q2.resize((size_t) d_out * (size_t) n_blocks8, 0);
        out.q2_lut.resize(256 * 8);
        llama_e8_build_q2_lut(out.q2_lut.data());
    } else {
        out.codes_q4.resize((size_t) d_out * (size_t) n_blocks8, 0);
    }
    out.scales_f16.resize((size_t) d_out * (size_t) n_groups, 0);

    // Analytical base scale factor beta0 = c_q * rms(group) tailored to E8 / q*E8 Voronoi radius.
    const float c_q = (q == 2) ? 1.85f : (q == 3 ? 1.22f : (q == 4 ? 0.90f : (3.6f / (float) q)));
    static constexpr float scale_mults[7] = { 0.72f, 0.82f, 0.91f, 1.00f, 1.10f, 1.22f, 1.38f };

    std::vector<uint8_t>  tmp_q2((size_t) grp_blks8);
    std::vector<uint16_t> tmp_q4((size_t) grp_blks8);
    std::vector<uint8_t>  best_q2((size_t) grp_blks8);
    std::vector<uint16_t> best_q4((size_t) grp_blks8);

    const float * q2_lut_ptr = (q == 2) ? out.q2_lut.data() : nullptr;

    for (int m = 0; m < d_out; ++m) {
        const float * row = W_rot.data() + (size_t) m * (size_t) d_in;
        for (int g = 0; g < n_groups; ++g) {
            const float * grp = row + (size_t) g * (size_t) group_size;

            double sum2 = 0.0;
            for (int i = 0; i < group_size; ++i) {
                sum2 += (double) grp[i] * (double) grp[i];
            }
            const float rms = (float) std::sqrt(sum2 / (double) group_size);
            if (rms < 1e-12f) {
                out.scales_f16[(size_t) m * (size_t) n_groups + (size_t) g] = 0;
                continue;
            }

            uint16_t best_sc_h = llama_nq_fp32_to_fp16(c_q * rms);
            double   best_mse  = std::numeric_limits<double>::infinity();

            for (float mult : scale_mults) {
                const uint16_t sc_h = llama_nq_fp32_to_fp16(c_q * rms * mult);
                const float    sc   = llama_nq_fp16_to_fp32(sc_h);
                if (sc <= 0.0f) continue;
                const float inv_sc = 1.0f / sc;

                double grp_mse = 0.0;
                for (int b = 0; b < grp_blks8; ++b) {
                    float y[8];
                    const float * x8 = grp + b * 8;
                    for (int i = 0; i < 8; ++i) y[i] = x8[i] * inv_sc;

                    uint8_t u[8];
                    float   p[8];
                    llama_e8_coset_encode(y, q, u, p, q2_lut_ptr);

                    if (q == 2) {
                        tmp_q2[(size_t) b] = llama_e8_pack_q2_code(u);
                    } else if (q == 3) {
                        tmp_q4[(size_t) b] = llama_e8_pack_q3_code(u);
                    } else {
                        tmp_q4[(size_t) b] = llama_e8_pack_q4_code(u);
                    }

                    for (int i = 0; i < 8; ++i) {
                        const double diff = (double) x8[i] - (double) (sc * p[i]);
                        grp_mse += diff * diff;
                    }
                }

                if (grp_mse < best_mse) {
                    best_mse  = grp_mse;
                    best_sc_h = sc_h;
                    if (q == 2) best_q2 = tmp_q2;
                    else        best_q4 = tmp_q4;
                }
            }

            out.scales_f16[(size_t) m * (size_t) n_groups + (size_t) g] = best_sc_h;
            const size_t blk_base = (size_t) m * (size_t) n_blocks8 + (size_t) g * (size_t) grp_blks8;
            if (q == 2) {
                std::memcpy(out.codes_q2.data() + blk_base, best_q2.data(), (size_t) grp_blks8);
            } else {
                std::memcpy(out.codes_q4.data() + blk_base, best_q4.data(), (size_t) grp_blks8 * sizeof(uint16_t));
            }
        }
    }

    return out;
}

static inline void llama_nestquant_e8_dequant(
        const llama_nestquant_e8_packed & packed,
        float *                                W_out,
        bool                                   invert_hadamard = true) {
    if (W_out == nullptr || packed.d_out <= 0 || packed.d_in <= 0 ||
        (packed.q != 2 && packed.q != 3 && packed.q != 4) ||
        packed.group_size <= 0 || (packed.d_in % 8) != 0 ||
        (packed.group_size % 8) != 0 || (packed.d_in % packed.group_size) != 0) {
        return;
    }
    const int d_out     = packed.d_out;
    const int d_in      = packed.d_in;
    const int n_blocks8 = d_in / 8;
    const int n_groups  = d_in / packed.group_size;
    const int grp_blks8 = packed.group_size / 8;
    if (packed.scales_f16.size() < (size_t) d_out * (size_t) n_groups) {
        return;
    }
    if (packed.q == 2 && packed.codes_q2.size() < (size_t) d_out * (size_t) n_blocks8) {
        return;
    }
    if (packed.q != 2 && packed.codes_q4.size() < (size_t) d_out * (size_t) n_blocks8) {
        return;
    }

    for (int m = 0; m < d_out; ++m) {
        float * row = W_out + (size_t) m * (size_t) d_in;
        for (int g = 0; g < n_groups; ++g) {
            const float sc = llama_nq_fp16_to_fp32(
                packed.scales_f16[(size_t) m * (size_t) n_groups + (size_t) g]);
            for (int b = 0; b < grp_blks8; ++b) {
                const size_t idx = (size_t) m * (size_t) n_blocks8 + (size_t) g * (size_t) grp_blks8 + (size_t) b;
                float p[8];
                if (packed.q == 2) {
                    const uint8_t code = packed.codes_q2[idx];
                    if (packed.q2_lut.size() == 256 * 8) {
                        std::memcpy(p, packed.q2_lut.data() + (size_t) code * 8, 8 * sizeof(float));
                    } else {
                        uint8_t u[8];
                        llama_e8_unpack_q2_code(code, u);
                        llama_e8_voronoi_decode(u, 2, p);
                    }
                } else {
                    uint8_t u[8];
                    if (packed.q == 3) llama_e8_unpack_q3_code(packed.codes_q4[idx], u);
                    else               llama_e8_unpack_q4_code(packed.codes_q4[idx], u);
                    llama_e8_voronoi_decode(u, packed.q, p);
                }
                float * dst = row + (size_t) (g * grp_blks8 + b) * 8;
                for (int i = 0; i < 8; ++i) {
                    dst[i] = sc * p[i];
                }
            }
        }
    }

    if (invert_hadamard && (packed.hadamard_dim == 8 || packed.hadamard_dim == 16)) {
        llama_fwht_apply_rows(W_out, d_out, d_in, packed.hadamard_dim, packed.hadamard_seed, /*inverse=*/true);
    }
}

// FP64 reference GEMM: Y[N, d_out] = X[N, d_in] @ W_e8^T (without materializing W_e8).
// Note: if weights were Hadamard-rotated (hadamard_dim > 0), X is assumed to be in the same
// rotated basis when calling the GPU kernel directly; pass already_rotated=false to rotate X here.
static inline void llama_nestquant_e8_matmul_ref(
        const llama_nestquant_e8_packed & packed,
        const float *                          X,
        int                                    N,
        double *                               Y_f64,
        bool                                   already_rotated = true) {
    if (X == nullptr || Y_f64 == nullptr || N <= 0 || packed.d_out <= 0 || packed.d_in <= 0 ||
        (packed.q != 2 && packed.q != 3 && packed.q != 4) ||
        packed.group_size <= 0 || (packed.d_in % 8) != 0 ||
        (packed.group_size % 8) != 0 || (packed.d_in % packed.group_size) != 0) {
        return;
    }
    const int d_out     = packed.d_out;
    const int d_in      = packed.d_in;
    const int n_blocks8 = d_in / 8;
    const int n_groups  = d_in / packed.group_size;
    const int grp_blks8 = packed.group_size / 8;
    if (packed.scales_f16.size() < (size_t) d_out * (size_t) n_groups) {
        return;
    }
    if (packed.q == 2 && packed.codes_q2.size() < (size_t) d_out * (size_t) n_blocks8) {
        return;
    }
    if (packed.q != 2 && packed.codes_q4.size() < (size_t) d_out * (size_t) n_blocks8) {
        return;
    }

    std::vector<float> X_rot;
    const float * X_use = X;
    if (!already_rotated && (packed.hadamard_dim == 8 || packed.hadamard_dim == 16)) {
        X_rot.assign(X, X + (size_t) N * (size_t) d_in);
        llama_fwht_apply_rows(X_rot.data(), N, d_in, packed.hadamard_dim, packed.hadamard_seed, /*inverse=*/false);
        X_use = X_rot.data();
    }

    for (int n = 0; n < N; ++n) {
        const float * x_row = X_use + (size_t) n * (size_t) d_in;
        for (int m = 0; m < d_out; ++m) {
            double acc = 0.0;
            for (int g = 0; g < n_groups; ++g) {
                const double sc = (double) llama_nq_fp16_to_fp32(
                    packed.scales_f16[(size_t) m * (size_t) n_groups + (size_t) g]);
                for (int b = 0; b < grp_blks8; ++b) {
                    const size_t idx = (size_t) m * (size_t) n_blocks8 + (size_t) g * (size_t) grp_blks8 + (size_t) b;
                    float p[8];
                    if (packed.q == 2) {
                        const uint8_t code = packed.codes_q2[idx];
                        if (packed.q2_lut.size() == 256 * 8) {
                            std::memcpy(p, packed.q2_lut.data() + (size_t) code * 8, 8 * sizeof(float));
                        } else {
                            uint8_t u[8];
                            llama_e8_unpack_q2_code(code, u);
                            llama_e8_voronoi_decode(u, 2, p);
                        }
                    } else {
                        uint8_t u[8];
                        if (packed.q == 3) llama_e8_unpack_q3_code(packed.codes_q4[idx], u);
                        else               llama_e8_unpack_q4_code(packed.codes_q4[idx], u);
                        llama_e8_voronoi_decode(u, packed.q, p);
                    }
                    const float * x8 = x_row + (size_t) (g * grp_blks8 + b) * 8;
                    double dot8 = 0.0;
                    for (int i = 0; i < 8; ++i) {
                        dot8 += (double) x8[i] * (double) p[i];
                    }
                    acc += sc * dot8;
                }
            }
            Y_f64[(size_t) n * (size_t) d_out + (size_t) m] = acc;
        }
    }
}

// ============================================================================
// 4. QTIP Bitshift Trellis VQ (Viterbi Dynamic Programming + Greedy Baseline)
// ============================================================================

struct llama_qtip_trellis_packed {
    int      d_out         = 0;
    int      d_in          = 0;
    int      L             = 10;  // shift-register state width (2^L states)
    int      R             = 2;   // bits shifted in per weight (2 -> 2.0 bpw)
    int      group_size    = 256;
    uint64_t codebook_seed = 0x51544950ULL;

    std::vector<float>    codebook;    // [2^L] deterministic Gaussian-matched codebook
    std::vector<uint16_t> init_states; // [d_out * (d_in / group_size)]
    std::vector<uint16_t> scales_f16;  // [d_out * (d_in / group_size)]
    std::vector<uint8_t>  packed_bits; // packed R-bit symbols
};

// Build deterministic stratified Gaussian-matched codebook C[state] (mean=0, var=1).
static inline std::vector<float> llama_qtip_build_gaussian_codebook(int L, uint64_t seed) {
    const size_t n_states = (size_t) 1u << (unsigned) L;
    std::vector<double> vals(n_states);
    double mean = 0.0;
    for (size_t i = 0; i < n_states; ++i) {
        const double u = ((double) i + 0.5) / (double) n_states;
        vals[i] = llama_nq_detail::inv_norm_cdf(u);
        mean += vals[i];
    }
    mean /= (double) n_states;
    double var = 0.0;
    for (double & v : vals) {
        v -= mean;
        var += v * v;
    }
    const double inv_std = 1.0 / std::sqrt(var / (double) n_states);

    std::vector<float> cb(n_states);
    for (size_t i = 0; i < n_states; ++i) {
        cb[i] = (float) (vals[i] * inv_std);
    }

    // Deterministic Fisher-Yates permutation so consecutive shift states are uncorrelated.
    uint64_t st = seed ^ 0xA5A5A5A55A5A5A5AULL;
    for (size_t i = n_states - 1; i > 0; --i) {
        const size_t j = (size_t) (llama_nq_detail::splitmix64(st) % (i + 1));
        std::swap(cb[i], cb[j]);
    }
    return cb;
}

static inline void llama_qtip_write_symbol(
        std::vector<uint8_t> & buf,
        size_t                 symbol_idx,
        int                    R,
        uint8_t                sym) {
    const size_t bit_pos = symbol_idx * (size_t) R;
    for (int b = 0; b < R; ++b) {
        if ((sym >> b) & 1u) {
            const size_t bp = bit_pos + (size_t) b;
            buf[bp >> 3] |= (uint8_t) (1u << (bp & 7u));
        }
    }
}

static inline uint8_t llama_qtip_read_symbol(
        const std::vector<uint8_t> & buf,
        size_t                       symbol_idx,
        int                          R) {
    const size_t bit_pos = symbol_idx * (size_t) R;
    uint8_t sym = 0;
    for (int b = 0; b < R; ++b) {
        const size_t bp = bit_pos + (size_t) b;
        if ((buf[bp >> 3] >> (bp & 7u)) & 1u) {
            sym |= (uint8_t) (1u << b);
        }
    }
    return sym;
}

// Exact Viterbi DP encoder for QTIP bitshift trellis:
//   state_{t+1} = ((state_t << R) | bits_t) & ((1 << L) - 1)
//   w_hat_t     = scale * C[state_{t+1}]
static inline llama_qtip_trellis_packed llama_qtip_trellis_quantize(
        const float * W,
        int           d_out,
        int           d_in,
        int           L             = 10,
        int           R             = 2,
        int           group_size    = 256,
        uint64_t      codebook_seed = 0x51544950ULL) {
    llama_qtip_trellis_packed out;
    if (W == nullptr || d_out <= 0 || d_in <= 0 || L < R || L > 12 || R < 1 || R > 8 ||
        group_size <= 0 || (d_in % group_size) != 0) {
        return out;
    }
    out.d_out         = d_out;
    out.d_in          = d_in;
    out.L             = L;
    out.R             = R;
    out.group_size    = group_size;
    out.codebook_seed = codebook_seed;

    out.codebook = llama_qtip_build_gaussian_codebook(L, codebook_seed);
    const size_t n_states   = (size_t) 1u << (unsigned) L;
    const int    n_branch   = 1 << R;
    const int    sym_mask   = n_branch - 1;
    const int    hi_shift   = L - R;
    const int    n_groups   = d_in / group_size;
    const size_t total_w    = (size_t) d_out * (size_t) d_in;
    const size_t total_bits = total_w * (size_t) R;

    out.init_states.resize((size_t) d_out * (size_t) n_groups, 0);
    out.scales_f16.resize((size_t) d_out * (size_t) n_groups, 0);
    out.packed_bits.assign((total_bits + 7u) / 8u, 0);

    std::vector<float>    dp_prev(n_states);
    std::vector<float>    dp_curr(n_states);
    const size_t          n_low = n_states >> (unsigned) R;
    std::vector<float>    best_c_low(n_low);
    std::vector<uint16_t> best_p_low(n_low);
    std::vector<uint16_t> backptr((size_t) group_size * n_states);
    std::vector<uint8_t>  seq_syms((size_t) group_size);
    std::vector<float>    seq_vals((size_t) group_size);

    for (int m = 0; m < d_out; ++m) {
        const float * row = W + (size_t) m * (size_t) d_in;
        for (int g = 0; g < n_groups; ++g) {
            const float * grp = row + (size_t) g * (size_t) group_size;
            const size_t  gidx = (size_t) m * (size_t) n_groups + (size_t) g;

            double sum2 = 0.0;
            for (int t = 0; t < group_size; ++t) {
                sum2 += (double) grp[t] * (double) grp[t];
            }
            const float rms = (float) std::sqrt(sum2 / (double) group_size);
            if (rms < 1e-12f) {
                out.scales_f16[gidx]  = 0;
                out.init_states[gidx] = 0;
                continue;
            }

            // Two-pass Viterbi + closed-form least-squares FP16 scale refinement.
            float scale = llama_nq_fp16_to_fp32(llama_nq_fp32_to_fp16(rms));
            uint16_t init_st = 0;

            for (int pass = 0; pass < 2; ++pass) {
                if (scale <= 0.0f) break;
                const float inv_sc = 1.0f / scale;

                std::fill(dp_prev.begin(), dp_prev.end(), 0.0f);

                for (int t = 0; t < group_size; ++t) {
                    const float y_t = grp[t] * inv_sc;
                    uint16_t * bp_t = backptr.data() + (size_t) t * n_states;

                    for (size_t base_prev = 0; base_prev < n_low; ++base_prev) {
                        float    best_c = std::numeric_limits<float>::infinity();
                        uint16_t best_p = (uint16_t) base_prev;
                        for (int h = 0; h < n_branch; ++h) {
                            const size_t ps = base_prev | ((size_t) h << (unsigned) hi_shift);
                            const float  c  = dp_prev[ps];
                            if (c < best_c) {
                                best_c = c;
                                best_p = (uint16_t) ps;
                            }
                        }
                        best_c_low[base_prev] = best_c;
                        best_p_low[base_prev] = best_p;
                    }

                    for (size_t s_next = 0; s_next < n_states; ++s_next) {
                        const size_t base_prev = s_next >> (unsigned) R;
                        const float  diff      = y_t - out.codebook[s_next];
                        dp_curr[s_next] = best_c_low[base_prev] + diff * diff;
                        bp_t[s_next]    = best_p_low[base_prev];
                    }
                    std::swap(dp_prev, dp_curr);
                }

                // Backtrack globally optimal Viterbi path.
                size_t cur_s = 0;
                float  best_end = dp_prev[0];
                for (size_t s = 1; s < n_states; ++s) {
                    if (dp_prev[s] < best_end) {
                        best_end = dp_prev[s];
                        cur_s    = s;
                    }
                }

                for (int t = group_size - 1; t >= 0; --t) {
                    seq_syms[(size_t) t] = (uint8_t) (cur_s & (size_t) sym_mask);
                    seq_vals[(size_t) t] = out.codebook[cur_s];
                    cur_s = backptr[(size_t) t * n_states + cur_s];
                }
                init_st = (uint16_t) cur_s;

                // Optimal closed-form least-squares scale update.
                double num = 0.0;
                double den = 0.0;
                for (int t = 0; t < group_size; ++t) {
                    num += (double) grp[t] * (double) seq_vals[(size_t) t];
                    den += (double) seq_vals[(size_t) t] * (double) seq_vals[(size_t) t];
                }
                if (den > 1e-12 && num > 0.0) {
                    const uint16_t next_h = llama_nq_fp32_to_fp16((float) (num / den));
                    scale = llama_nq_fp16_to_fp32(next_h);
                }
            }

            out.scales_f16[gidx]  = llama_nq_fp32_to_fp16(scale);
            out.init_states[gidx] = init_st;

            const size_t sym_base = ((size_t) m * (size_t) d_in) + (size_t) g * (size_t) group_size;
            for (int t = 0; t < group_size; ++t) {
                llama_qtip_write_symbol(out.packed_bits, sym_base + (size_t) t, R, seq_syms[(size_t) t]);
            }
        }
    }

    return out;
}

// Greedy (1-step lookahead) encoder on the exact same QTIP shift-register trellis
// for direct verification that Viterbi DP strictly beats greedy quantization.
static inline llama_qtip_trellis_packed llama_qtip_greedy_quantize(
        const float * W,
        int           d_out,
        int           d_in,
        int           L             = 10,
        int           R             = 2,
        int           group_size    = 256,
        uint64_t      codebook_seed = 0x51544950ULL) {
    llama_qtip_trellis_packed out;
    if (W == nullptr || d_out <= 0 || d_in <= 0 || L < R || L > 12 || R < 1 || R > 8 ||
        group_size <= 0 || (d_in % group_size) != 0) {
        return out;
    }
    out.d_out         = d_out;
    out.d_in          = d_in;
    out.L             = L;
    out.R             = R;
    out.group_size    = group_size;
    out.codebook_seed = codebook_seed;

    out.codebook = llama_qtip_build_gaussian_codebook(L, codebook_seed);
    const size_t state_mask = ((size_t) 1u << (unsigned) L) - 1u;
    const int    n_branch   = 1 << R;
    const int    n_groups   = d_in / group_size;
    const size_t total_bits = (size_t) d_out * (size_t) d_in * (size_t) R;

    out.init_states.resize((size_t) d_out * (size_t) n_groups, 0);
    out.scales_f16.resize((size_t) d_out * (size_t) n_groups, 0);
    out.packed_bits.assign((total_bits + 7u) / 8u, 0);

    for (int m = 0; m < d_out; ++m) {
        const float * row = W + (size_t) m * (size_t) d_in;
        for (int g = 0; g < n_groups; ++g) {
            const float * grp  = row + (size_t) g * (size_t) group_size;
            const size_t  gidx = (size_t) m * (size_t) n_groups + (size_t) g;

            double sum2 = 0.0;
            for (int t = 0; t < group_size; ++t) {
                sum2 += (double) grp[t] * (double) grp[t];
            }
            const float rms = (float) std::sqrt(sum2 / (double) group_size);
            if (rms < 1e-12f) continue;

            const uint16_t sc_h = llama_nq_fp32_to_fp16(rms);
            const float    sc   = llama_nq_fp16_to_fp32(sc_h);
            const float    inv_sc = 1.0f / sc;

            size_t state = 0;
            out.init_states[gidx] = 0;
            out.scales_f16[gidx]  = sc_h;

            const size_t sym_base = ((size_t) m * (size_t) d_in) + (size_t) g * (size_t) group_size;
            for (int t = 0; t < group_size; ++t) {
                const float y_t = grp[t] * inv_sc;
                int   best_b  = 0;
                float best_e2 = std::numeric_limits<float>::infinity();
                for (int b = 0; b < n_branch; ++b) {
                    const size_t ns = ((state << (unsigned) R) | (size_t) b) & state_mask;
                    const float  d  = y_t - out.codebook[ns];
                    const float  e2 = d * d;
                    if (e2 < best_e2) {
                        best_e2 = e2;
                        best_b  = b;
                    }
                }
                state = ((state << (unsigned) R) | (size_t) best_b) & state_mask;
                llama_qtip_write_symbol(out.packed_bits, sym_base + (size_t) t, R, (uint8_t) best_b);
            }
        }
    }

    return out;
}

static inline void llama_qtip_trellis_dequant(
        const llama_qtip_trellis_packed & packed,
        float *                                W_out) {
    if (W_out == nullptr || packed.d_out <= 0 || packed.d_in <= 0 ||
        packed.group_size <= 0 || (packed.d_in % packed.group_size) != 0 ||
        packed.L < packed.R || packed.L > 12 || packed.R < 1 || packed.R > 8) {
        return;
    }
    const int    d_out      = packed.d_out;
    const int    d_in       = packed.d_in;
    const int    n_groups   = d_in / packed.group_size;
    const size_t n_states   = (size_t) 1u << (unsigned) packed.L;
    const size_t req_groups = (size_t) d_out * (size_t) n_groups;
    const size_t req_bytes  = ((size_t) d_out * (size_t) d_in * (size_t) packed.R + 7u) / 8u;
    if (packed.scales_f16.size() < req_groups || packed.init_states.size() < req_groups ||
        packed.codebook.size() < n_states || packed.packed_bits.size() < req_bytes) {
        return;
    }
    const size_t state_mask = n_states - 1u;

    for (int m = 0; m < d_out; ++m) {
        float * row = W_out + (size_t) m * (size_t) d_in;
        for (int g = 0; g < n_groups; ++g) {
            const size_t gidx = (size_t) m * (size_t) n_groups + (size_t) g;
            const float  sc   = llama_nq_fp16_to_fp32(packed.scales_f16[gidx]);
            size_t       st   = packed.init_states[gidx];

            const size_t sym_base = ((size_t) m * (size_t) d_in) + (size_t) g * (size_t) packed.group_size;
            float * dst = row + (size_t) g * (size_t) packed.group_size;
            for (int t = 0; t < packed.group_size; ++t) {
                const uint8_t sym = llama_qtip_read_symbol(packed.packed_bits, sym_base + (size_t) t, packed.R);
                st     = ((st << (unsigned) packed.R) | (size_t) sym) & state_mask;
                dst[t] = sc * packed.codebook[st];
            }
        }
    }
}

// ============================================================================
// 5. FLUTE-Style Pre-Expanded SRAM-LUT Packing (2-bit, 4-bit, 6-bit & 8-bit)
// ============================================================================

static inline bool llama_flute_valid_bits(int bits) {
    return bits == 2 || bits == 4 || bits == 6 || bits == 8;
}

static inline size_t llama_flute_lut_elems(int bits) {
    if (bits == 2) return 256u * 4u;
    if (bits == 4) return 256u * 2u;
    if (bits == 6) return 64u;
    if (bits == 8) return 256u;
    return 0u;
}

static inline int llama_flute_row_bytes(int d_in, int bits) {
    return (int) (((int64_t) d_in * (int64_t) bits) / 8);
}

struct llama_flute_packed {
    int d_out      = 0;
    int d_in       = 0;
    int bits       = 2;   // 2 (4 w/B, lut 1024), 4 (2 w/B, lut 512), 6 (4 w/3B, lut 64), or 8 (1 w/B, lut 256)
    int group_size = 128; // multiple of 4, divides d_in

    std::vector<float>    scalar_lut;     // [2^bits]
    std::vector<float>    vec_lut;        // [lut_elems(bits)] pre-expanded byte -> vector LUT (or scalar LUT for 6/8-bit)
    std::vector<uint8_t>  packed_weights; // [d_out, d_in * bits / 8]
    std::vector<uint16_t> scales_f16;     // [d_out, d_in / group_size]

    int vals_per_byte() const { return (bits == 2) ? 4 : (bits == 4) ? 2 : (bits == 8) ? 1 : 0; }
};

static inline std::vector<float> llama_flute_default_codebook(int bits) {
    if (bits == 2) {
        // Exact 2-bit Gaussian Lloyd-Max optimal centroids (Max 1960)
        return { -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f };
    }
    if (bits == 4) {
        // Exact 4-bit Gaussian Lloyd-Max optimal centroids (Max 1960, 16 levels)
        return {
            -2.7325900f, -2.0690100f, -1.6180400f, -1.2562000f,
            -0.9423400f, -0.6567600f, -0.3880500f, -0.1284000f,
             0.1284000f,  0.3880500f,  0.6567600f,  0.9423400f,
             1.2562000f,  1.6180400f,  2.0690100f,  2.7325900f
        };
    }
    // Exact 6-bit (64-level) or 8-bit (256-level) Gaussian Lloyd-Max optimal centroids
    const int K = 1 << bits;
    std::vector<double> c((size_t) K);
    for (int i = 0; i < K; ++i) {
        c[(size_t) i] = llama_nq_detail::inv_norm_cdf(((double) i + 0.5) / (double) K);
    }
    constexpr double inv_sqrt2   = 0.70710678118654752440;
    constexpr double inv_sqrt2pi = 0.39894228040143267794;
    auto norm_prob_interval = [&](double a, double b, bool a_neg_inf, bool b_pos_inf) -> double {
        if (a_neg_inf) {
            return (b <= 0.0) ? (0.5 * std::erfc(-b * inv_sqrt2)) : (1.0 - 0.5 * std::erfc(b * inv_sqrt2));
        }
        if (b_pos_inf) {
            return (a >= 0.0) ? (0.5 * std::erfc(a * inv_sqrt2)) : (1.0 - 0.5 * std::erfc(-a * inv_sqrt2));
        }
        if (a >= 0.0) {
            return 0.5 * (std::erfc(a * inv_sqrt2) - std::erfc(b * inv_sqrt2));
        }
        if (b <= 0.0) {
            return 0.5 * (std::erfc(-b * inv_sqrt2) - std::erfc(-a * inv_sqrt2));
        }
        return 1.0 - 0.5 * std::erfc(-a * inv_sqrt2) - 0.5 * std::erfc(b * inv_sqrt2);
    };
    std::vector<double> t((size_t) K + 1, 0.0);
    for (int iter = 0; iter < 40; ++iter) {
        for (int i = 1; i < K; ++i) {
            t[(size_t) i] = 0.5 * (c[(size_t) i - 1] + c[(size_t) i]);
        }
        for (int i = 0; i < K; ++i) {
            const bool a_inf = (i == 0);
            const bool b_inf = (i == K - 1);
            const double a   = t[(size_t) i];
            const double b   = t[(size_t) i + 1];
            const double pa  = a_inf ? 0.0 : (inv_sqrt2pi * std::exp(-0.5 * a * a));
            const double pb  = b_inf ? 0.0 : (inv_sqrt2pi * std::exp(-0.5 * b * b));
            const double mass = norm_prob_interval(a, b, a_inf, b_inf);
            if (mass > 1e-15) {
                c[(size_t) i] = (pa - pb) / mass;
            }
        }
    }
    std::vector<float> out((size_t) K);
    for (int i = 0; i < K / 2; ++i) {
        const double sym = 0.5 * (c[(size_t) (K - 1 - i)] - c[(size_t) i]);
        out[(size_t) i]           = (float) (-sym);
        out[(size_t) (K - 1 - i)] = (float) ( sym);
    }
    return out;
}

static inline std::vector<float> llama_flute_build_vec_lut(const float * scalar_lut, int bits) {
    if (bits == 2) {
        std::vector<float> v(256 * 4);
        for (int b = 0; b < 256; ++b) {
            v[(size_t) b * 4 + 0] = scalar_lut[(b >> 0) & 3];
            v[(size_t) b * 4 + 1] = scalar_lut[(b >> 2) & 3];
            v[(size_t) b * 4 + 2] = scalar_lut[(b >> 4) & 3];
            v[(size_t) b * 4 + 3] = scalar_lut[(b >> 6) & 3];
        }
        return v;
    }
    if (bits == 4) {
        std::vector<float> v(256 * 2);
        for (int b = 0; b < 256; ++b) {
            v[(size_t) b * 2 + 0] = scalar_lut[(b >> 0) & 15];
            v[(size_t) b * 2 + 1] = scalar_lut[(b >> 4) & 15];
        }
        return v;
    }
    if (bits == 6) {
        return std::vector<float>(scalar_lut, scalar_lut + 64);
    }
    if (bits == 8) {
        return std::vector<float>(scalar_lut, scalar_lut + 256);
    }
    return {};
}

static inline llama_flute_packed llama_flute_pack_lut_weights(
        const float * W,
        int           d_out,
        int           d_in,
        int           bits       = 2,
        int           group_size = 128,
        const float * custom_lut = nullptr) {
    llama_flute_packed out;
    if (W == nullptr || d_out <= 0 || d_in <= 0 || !llama_flute_valid_bits(bits) ||
        group_size <= 0 || (group_size % 4) != 0 || (d_in % group_size) != 0) {
        return out;
    }
    out.d_out      = d_out;
    out.d_in       = d_in;
    out.bits       = bits;
    out.group_size = group_size;

    const int n_levels = 1 << bits;
    if (custom_lut != nullptr) {
        out.scalar_lut.assign(custom_lut, custom_lut + n_levels);
    } else {
        out.scalar_lut = llama_flute_default_codebook(bits);
    }
    out.vec_lut = llama_flute_build_vec_lut(out.scalar_lut.data(), bits);

    const int k_bytes   = llama_flute_row_bytes(d_in, bits);
    const int n_groups  = d_in / group_size;
    const int grp_bytes = llama_flute_row_bytes(group_size, bits);

    out.packed_weights.assign((size_t) d_out * (size_t) k_bytes, 0);
    out.scales_f16.assign((size_t) d_out * (size_t) n_groups, 0);

    // Compute codebook RMS to initialize group scale cleanly for arbitrary custom codebooks.
    double cb_rms2 = 0.0;
    for (int j = 0; j < n_levels; ++j) {
        cb_rms2 += (double) out.scalar_lut[(size_t) j] * (double) out.scalar_lut[(size_t) j];
    }
    const float cb_rms = (float) std::sqrt(std::max(cb_rms2 / (double) n_levels, 1e-6));

    std::vector<uint8_t> idx_buf((size_t) group_size);

    for (int m = 0; m < d_out; ++m) {
        const float * row = W + (size_t) m * (size_t) d_in;
        for (int g = 0; g < n_groups; ++g) {
            const float * grp  = row + (size_t) g * (size_t) group_size;
            const size_t  gidx = (size_t) m * (size_t) n_groups + (size_t) g;

            double sum2 = 0.0;
            for (int i = 0; i < group_size; ++i) {
                sum2 += (double) grp[i] * (double) grp[i];
            }
            const float rms = (float) std::sqrt(sum2 / (double) group_size);
            if (rms < 1e-12f) {
                out.scales_f16[gidx] = 0;
                continue;
            }

            // 3 iterations of alternating nearest-centroid + closed-form optimal scale.
            float scale = rms / cb_rms;
            for (int iter = 0; iter < 3; ++iter) {
                scale = llama_nq_fp16_to_fp32(llama_nq_fp32_to_fp16(scale));
                if (scale <= 0.0f) {
                    scale = 1e-6f;
                }
                const float inv_sc = 1.0f / scale;

                double num = 0.0;
                double den = 0.0;
                for (int i = 0; i < group_size; ++i) {
                    const float y = grp[i] * inv_sc;
                    int   best_j = 0;
                    float best_d = std::fabs(y - out.scalar_lut[0]);
                    for (int j = 1; j < n_levels; ++j) {
                        const float d = std::fabs(y - out.scalar_lut[(size_t) j]);
                        if (d < best_d) {
                            best_d = d;
                            best_j = j;
                        }
                    }
                    idx_buf[(size_t) i] = (uint8_t) best_j;
                    const double c = (double) out.scalar_lut[(size_t) best_j];
                    num += (double) grp[i] * c;
                    den += c * c;
                }

                if (den > 1e-12 && num > 0.0) {
                    scale = (float) (num / den);
                }
            }

            // Final assignment with exact FP16-rounded scale.
            const uint16_t sc_h = llama_nq_fp32_to_fp16(scale);
            const float    sc   = llama_nq_fp16_to_fp32(sc_h);
            out.scales_f16[gidx] = sc_h;

            if (sc > 0.0f) {
                const float inv_sc = 1.0f / sc;
                for (int i = 0; i < group_size; ++i) {
                    const float y = grp[i] * inv_sc;
                    int   best_j = 0;
                    float best_d = std::fabs(y - out.scalar_lut[0]);
                    for (int j = 1; j < n_levels; ++j) {
                        const float d = std::fabs(y - out.scalar_lut[(size_t) j]);
                        if (d < best_d) {
                            best_d = d;
                            best_j = j;
                        }
                    }
                    idx_buf[(size_t) i] = (uint8_t) best_j;
                }
            } else {
                std::fill(idx_buf.begin(), idx_buf.end(), 0);
            }

            uint8_t * dst = out.packed_weights.data() + (size_t) m * (size_t) k_bytes + (size_t) g * (size_t) grp_bytes;
            if (bits == 2) {
                for (int b = 0; b < grp_bytes; ++b) {
                    dst[b] = (uint8_t) ((idx_buf[(size_t) b * 4 + 0] & 3u) |
                                       ((idx_buf[(size_t) b * 4 + 1] & 3u) << 2) |
                                       ((idx_buf[(size_t) b * 4 + 2] & 3u) << 4) |
                                       ((idx_buf[(size_t) b * 4 + 3] & 3u) << 6));
                }
            } else if (bits == 4) {
                for (int b = 0; b < grp_bytes; ++b) {
                    dst[b] = (uint8_t) ((idx_buf[(size_t) b * 2 + 0] & 15u) |
                                       ((idx_buf[(size_t) b * 2 + 1] & 15u) << 4));
                }
            } else if (bits == 6) {
                const int n_quads = group_size / 4;
                for (int q = 0; q < n_quads; ++q) {
                    const uint32_t u =
                         ((uint32_t) (idx_buf[(size_t) q * 4 + 0] & 63u)) |
                        (((uint32_t) (idx_buf[(size_t) q * 4 + 1] & 63u)) << 6) |
                        (((uint32_t) (idx_buf[(size_t) q * 4 + 2] & 63u)) << 12) |
                        (((uint32_t) (idx_buf[(size_t) q * 4 + 3] & 63u)) << 18);
                    dst[q * 3 + 0] = (uint8_t) ( u        & 0xFFu);
                    dst[q * 3 + 1] = (uint8_t) ((u >>  8) & 0xFFu);
                    dst[q * 3 + 2] = (uint8_t) ((u >> 16) & 0xFFu);
                }
            } else {
                for (int b = 0; b < grp_bytes; ++b) {
                    dst[b] = idx_buf[(size_t) b];
                }
            }
        }
    }

    return out;
}

static inline void llama_flute_dequant(
        const llama_flute_packed & packed,
        float *                         W_out) {
    if (W_out == nullptr || packed.d_out <= 0 || packed.d_in <= 0 ||
        !llama_flute_valid_bits(packed.bits) ||
        packed.group_size <= 0 || (packed.group_size % 4) != 0 || (packed.d_in % packed.group_size) != 0) {
        return;
    }
    const int    k_bytes   = llama_flute_row_bytes(packed.d_in, packed.bits);
    const int    n_groups  = packed.d_in / packed.group_size;
    const int    grp_bytes = llama_flute_row_bytes(packed.group_size, packed.bits);
    const size_t req_lut   = llama_flute_lut_elems(packed.bits);
    if (packed.packed_weights.size() < (size_t) packed.d_out * (size_t) k_bytes ||
        packed.scales_f16.size() < (size_t) packed.d_out * (size_t) n_groups ||
        packed.vec_lut.size() < req_lut) {
        return;
    }

    for (int m = 0; m < packed.d_out; ++m) {
        float *         dst_row = W_out + (size_t) m * (size_t) packed.d_in;
        const uint8_t * src_row = packed.packed_weights.data() + (size_t) m * (size_t) k_bytes;

        for (int g = 0; g < n_groups; ++g) {
            const float sc = llama_nq_fp16_to_fp32(
                packed.scales_f16[(size_t) m * (size_t) n_groups + (size_t) g]);
            if (packed.bits == 6) {
                const int n_quads = packed.group_size / 4;
                const uint8_t * src_g = src_row + (size_t) g * (size_t) grp_bytes;
                float *         dst_g = dst_row + (size_t) g * (size_t) packed.group_size;
                for (int q = 0; q < n_quads; ++q) {
                    const uint32_t u = (uint32_t) src_g[q * 3 + 0] |
                                      ((uint32_t) src_g[q * 3 + 1] << 8) |
                                      ((uint32_t) src_g[q * 3 + 2] << 16);
                    dst_g[q * 4 + 0] = sc * packed.vec_lut[ u        & 63u];
                    dst_g[q * 4 + 1] = sc * packed.vec_lut[(u >>  6) & 63u];
                    dst_g[q * 4 + 2] = sc * packed.vec_lut[(u >> 12) & 63u];
                    dst_g[q * 4 + 3] = sc * packed.vec_lut[(u >> 18) & 63u];
                }
            } else {
                const int vals_per_byte = packed.vals_per_byte();
                for (int b = 0; b < grp_bytes; ++b) {
                    const uint8_t code = src_row[(size_t) g * (size_t) grp_bytes + (size_t) b];
                    const float * lv   = packed.vec_lut.data() + (size_t) code * (size_t) vals_per_byte;
                    float *       outp = dst_row + (size_t) (g * grp_bytes + b) * (size_t) vals_per_byte;
                    for (int j = 0; j < vals_per_byte; ++j) {
                        outp[j] = sc * lv[j];
                    }
                }
            }
        }
    }
}

// FP64 reference GEMM: Y[N, d_out] = X[N, d_in] @ W_flute^T directly via packed LUT.
static inline void llama_flute_matmul_ref(
        const llama_flute_packed & packed,
        const float *                   X,
        int                             N,
        double *                        Y_f64) {
    if (X == nullptr || Y_f64 == nullptr || N <= 0 || packed.d_out <= 0 || packed.d_in <= 0 ||
        !llama_flute_valid_bits(packed.bits) ||
        packed.group_size <= 0 || (packed.group_size % 4) != 0 || (packed.d_in % packed.group_size) != 0) {
        return;
    }
    const int    k_bytes   = llama_flute_row_bytes(packed.d_in, packed.bits);
    const int    n_groups  = packed.d_in / packed.group_size;
    const int    grp_bytes = llama_flute_row_bytes(packed.group_size, packed.bits);
    const size_t req_lut   = llama_flute_lut_elems(packed.bits);
    if (packed.packed_weights.size() < (size_t) packed.d_out * (size_t) k_bytes ||
        packed.scales_f16.size() < (size_t) packed.d_out * (size_t) n_groups ||
        packed.vec_lut.size() < req_lut) {
        return;
    }

    for (int n = 0; n < N; ++n) {
        const float * x_row = X + (size_t) n * (size_t) packed.d_in;
        for (int m = 0; m < packed.d_out; ++m) {
            const uint8_t * w_row = packed.packed_weights.data() + (size_t) m * (size_t) k_bytes;
            double acc = 0.0;
            for (int g = 0; g < n_groups; ++g) {
                const double sc = (double) llama_nq_fp16_to_fp32(
                    packed.scales_f16[(size_t) m * (size_t) n_groups + (size_t) g]);
                double gsum = 0.0;
                if (packed.bits == 6) {
                    const int n_quads = packed.group_size / 4;
                    const uint8_t * wg = w_row + (size_t) g * (size_t) grp_bytes;
                    const float *   xg = x_row + (size_t) g * (size_t) packed.group_size;
                    for (int q = 0; q < n_quads; ++q) {
                        const uint32_t u = (uint32_t) wg[q * 3 + 0] |
                                          ((uint32_t) wg[q * 3 + 1] << 8) |
                                          ((uint32_t) wg[q * 3 + 2] << 16);
                        gsum += (double) xg[q * 4 + 0] * (double) packed.vec_lut[ u        & 63u]
                              + (double) xg[q * 4 + 1] * (double) packed.vec_lut[(u >>  6) & 63u]
                              + (double) xg[q * 4 + 2] * (double) packed.vec_lut[(u >> 12) & 63u]
                              + (double) xg[q * 4 + 3] * (double) packed.vec_lut[(u >> 18) & 63u];
                    }
                } else {
                    const int vals_per_byte = packed.vals_per_byte();
                    for (int b = 0; b < grp_bytes; ++b) {
                        const uint8_t code = w_row[(size_t) g * (size_t) grp_bytes + (size_t) b];
                        const float * lv   = packed.vec_lut.data() + (size_t) code * (size_t) vals_per_byte;
                        const float * xv   = x_row + (size_t) (g * grp_bytes + b) * (size_t) vals_per_byte;
                        for (int j = 0; j < vals_per_byte; ++j) {
                            gsum += (double) xv[j] * (double) lv[j];
                        }
                    }
                }
                acc += sc * gsum;
            }
            Y_f64[(size_t) n * (size_t) packed.d_out + (size_t) m] = acc;
        }
    }
}
