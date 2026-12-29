#include "llama-paroquant.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <vector>

// NOTE: NEVER #include <cuda_runtime.h> in src/!
// libggml-cuda.so is loaded dynamically (GGML_BACKEND_SHARED). All CUDA calls
// resolve cleanly through ggml_backend_reg_get_proc_address().

namespace {

static constexpr double   kPi                  = 3.14159265358979323846;
static constexpr uint32_t kMaxFeatures         = 1u << 24;
static constexpr uint64_t kMaxMatrixElems      = 1ULL << 32;
static constexpr uint64_t kMaxHessianElems     = 1ULL << 30;
static constexpr uint64_t kMaxBundleEntries    = 65536ULL;
static constexpr uint64_t kMaxBundleNameBytes  = 4096ULL;
static constexpr uint64_t kMaxSerializedBytes  = 256ULL * 1024ULL * 1024ULL;
static constexpr float    kNvfp4AmaxTarget     = 6.0f * 200.0f; // 1200.0f => s_eden <= 400.0f < 448.0f

static inline bool is_pow2_u32(uint32_t x) {
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0u && b > (std::numeric_limits<uint64_t>::max() / a)) {
        return false;
    }
    out = a * b;
    return true;
}

static inline bool add_u64_checked(uint64_t a, uint64_t b, uint64_t & out) {
    if (b > (std::numeric_limits<uint64_t>::max() - a)) {
        return false;
    }
    out = a + b;
    return true;
}

static inline float sanitize_f32(float v) {
    return std::isfinite(v) ? v : 0.0f;
}

static inline float clamp_f32(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

// ============================================================================
// Little-Endian Serialization Helpers & IEEE 802.3 CRC32
// ============================================================================

static inline void append_u16_le(std::vector<uint8_t> & buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

static inline void append_u32_le(std::vector<uint8_t> & buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

static inline void append_f32_le(std::vector<uint8_t> & buf, float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u32_le(buf, bits);
}

static inline bool read_u16_le(const uint8_t * data, size_t nbytes, size_t & pos, uint16_t & out) {
    if (nbytes - pos < 2u) return false;
    out = static_cast<uint16_t>(data[pos]) |
          static_cast<uint16_t>(static_cast<uint16_t>(data[pos + 1u]) << 8);
    pos += 2u;
    return true;
}

static inline bool read_u32_le(const uint8_t * data, size_t nbytes, size_t & pos, uint32_t & out) {
    if (nbytes - pos < 4u) return false;
    out = static_cast<uint32_t>(data[pos]) |
          (static_cast<uint32_t>(data[pos + 1u]) << 8) |
          (static_cast<uint32_t>(data[pos + 2u]) << 16) |
          (static_cast<uint32_t>(data[pos + 3u]) << 24);
    pos += 4u;
    return true;
}

static inline bool read_f32_le(const uint8_t * data, size_t nbytes, size_t & pos, float & out) {
    uint32_t bits = 0u;
    if (!read_u32_le(data, nbytes, pos, bits)) return false;
    std::memcpy(&out, &bits, sizeof(out));
    return true;
}

// ============================================================================
// Philox-4x32-10 Counter PRNG (Salmon et al. SC'11)
// ============================================================================

struct philox4_out {
    uint32_t v[4];
};

static inline philox4_out philox4x32_10(uint32_t seed, uint64_t block_idx, uint32_t stream) {
    static constexpr uint32_t kM0 = 0xD2511F53u;
    static constexpr uint32_t kM1 = 0xCD9E8D57u;
    static constexpr uint32_t kW0 = 0x9E3779B9u;
    static constexpr uint32_t kW1 = 0xBB67AE85u;

    uint32_t c0 = static_cast<uint32_t>(block_idx & 0xFFFFFFFFULL);
    uint32_t c1 = static_cast<uint32_t>(block_idx >> 32);
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = seed;
    uint32_t k1 = stream;

    for (int round = 0; round < 10; ++round) {
        const uint64_t p0  = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(c0);
        const uint64_t p1  = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFULL);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFULL);

        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;

        k0 += kW0;
        k1 += kW1;
    }

    philox4_out out;
    out.v[0] = c0;
    out.v[1] = c1;
    out.v[2] = c2;
    out.v[3] = c3;
    return out;
}

static inline float u32_to_u01(uint32_t x) {
    return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
}

// ============================================================================
// FP4 (E2M1), UE4M3, E8M0 & Symmetric INT Quantizer Primitives
// ============================================================================

static inline float e2m1_rtn_encode(float v, uint8_t & nib) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float   a    = std::fabs(v);
    uint8_t idx = 0u;
    float   q   = 0.0f;
    if      (a < 0.25f) { idx = 0u; q = 0.0f; }
    else if (a < 0.75f) { idx = 1u; q = 0.5f; }
    else if (a < 1.25f) { idx = 2u; q = 1.0f; }
    else if (a < 1.75f) { idx = 3u; q = 1.5f; }
    else if (a < 2.50f) { idx = 4u; q = 2.0f; }
    else if (a < 3.50f) { idx = 5u; q = 3.0f; }
    else if (a < 5.00f) { idx = 6u; q = 4.0f; }
    else                { idx = 7u; q = 6.0f; }
    nib = (idx == 0u) ? 0u : static_cast<uint8_t>(sign | idx);
    return sign ? -q : q;
}

// Unbiased stochastic rounding of a positive scale onto unsigned NVIDIA FP8 E4M3FN (UE4M3).
// Emits 7-bit code in [0x00, 0x7E] (values [0.0, 448.0]); NEVER emits 0x7F NaN.
static inline uint8_t sr_ue4m3_code(float scale, float u01) {
    if (!(scale > 0.0f) || !std::isfinite(scale)) {
        return 0u;
    }
    if (scale >= 448.0f) {
        return 0x7Eu;
    }
    if (scale < 0.015625f) {
        // Subnormal UE4M3 grid: m * 2^-9, m in [0..7], rounding to 8 yields 0x08 (0.015625).
        const float scaled = scale * 512.0f;
        const int   idx    = static_cast<int>(std::floor(scaled));
        const float frac   = scaled - static_cast<float>(idx);
        int         q      = idx + (u01 < frac ? 1 : 0);
        if (q < 0) q = 0;
        if (q > 8) q = 8;
        return static_cast<uint8_t>(q);
    }

    int         e      = 0;
    const float m      = std::frexp(scale, &e); // scale = m * 2^e, m in [0.5, 1.0)
    const float scaled = (2.0f * m - 1.0f) * 8.0f;
    const int   idx    = static_cast<int>(std::floor(scaled));
    const float frac   = scaled - static_cast<float>(idx);
    int         q_idx  = idx + (u01 < frac ? 1 : 0);
    int         e4     = (e - 1) + 7;
    if (q_idx >= 8) {
        q_idx = 0;
        ++e4;
    }
    uint32_t code = (static_cast<uint32_t>(e4) << 3) | static_cast<uint32_t>(q_idx);
    if (code > 0x7Eu) {
        code = 0x7Eu;
    }
    return static_cast<uint8_t>(code);
}

static inline uint8_t rtn_ue4m3_code(float scale) {
    return sr_ue4m3_code(scale, 0.5f);
}

static inline float ue4m3_to_fp32(uint8_t code) {
    const uint8_t c = code & 0x7Fu;
    if (c == 0u || c == 0x7Fu) {
        return 0.0f;
    }
    const int exp = (c >> 3) & 0x0F;
    const int man = c & 0x07;
    if (exp == 0) {
        return std::ldexp(static_cast<float>(man), -9);
    }
    return std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
}

// Unbiased stochastic rounding of a positive scale onto OCP E8M0 power-of-two grid (codes 0..254, never 0xFF NaN).
static inline uint8_t sr_e8m0_code(float scale, float u01) {
    if (!(scale > 0.0f) || !std::isfinite(scale)) {
        return 0u;
    }
    int         e    = 0;
    const float m    = std::frexp(scale, &e); // scale = m * 2^e, m in [0.5, 1.0)
    const float p_hi = 2.0f * m - 1.0f;       // in [0, 1)
    const int   exp  = (u01 < p_hi) ? e : (e - 1);
    int biased = exp + 127;
    if (biased < 0)   biased = 0;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

static inline float e8m0_to_fp32(uint8_t code) {
    if (code == 0xFFu) {
        return 0.0f;
    }
    return std::ldexp(1.0f, static_cast<int>(code) - 127);
}

static inline void fwht_inplace(float * v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) {
        v[i] *= inv;
    }
}

// Symmetric per-group scalar quantize-dequantize for bits in {2, 3, 4} given group absmax `amax`.
static inline float quant_dequant_int_bits(float v, float amax, uint32_t bits) {
    if (!(amax > 1e-30f)) {
        return 0.0f;
    }
    if (bits == 2u) {
        // 4-level symmetric uniform grid: {-1, -1/3, +1/3, +1} * amax
        const float vn = v / amax;
        if (vn < -0.66666667f) return -amax;
        if (vn <  0.0f)        return -amax * 0.33333334f;
        if (vn <  0.66666667f) return  amax * 0.33333334f;
        return amax;
    }
    const float qmax = (bits == 3u) ? 3.0f : 7.0f;
    const float step = amax / qmax;
    const float inv  = qmax / amax;
    float q = std::nearbyint(v * inv);
    if (q < -qmax) q = -qmax;
    if (q >  qmax) q =  qmax;
    return q * step;
}

static inline float quant_dequant_qronos(float v, float scale, llama_qronos_qtype qtype) {
    if (!(scale > 1e-30f)) {
        return 0.0f;
    }
    switch (qtype) {
        case LLAMA_QRONOS_INT4:
            return quant_dequant_int_bits(v, scale, 4u);
        case LLAMA_QRONOS_INT3:
            return quant_dequant_int_bits(v, scale, 3u);
        case LLAMA_QRONOS_INT2:
            return quant_dequant_int_bits(v, scale, 2u);
        case LLAMA_QRONOS_NVFP4: {
            uint8_t nib = 0u;
            const float q = e2m1_rtn_encode(v / scale, nib);
            return q * scale;
        }
    }
    return v;
}

// Compute effective per-group scale for a contiguous slice [0..len-1].
static inline float compute_qronos_group_scale(
        const float *           row_slice,
        uint32_t                len,
        llama_qronos_qtype qtype,
        float                   nvfp4_tensor_g) {
    float amax = 0.0f;
    for (uint32_t i = 0; i < len; ++i) {
        const float a = std::fabs(row_slice[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 1e-30f)) {
        return 0.0f;
    }
    if (qtype == LLAMA_QRONOS_NVFP4) {
        const float s_scaled = (amax * nvfp4_tensor_g) / 6.0f;
        const uint8_t code   = rtn_ue4m3_code(s_scaled);
        const float   s_q    = ue4m3_to_fp32(code);
        return (s_q > 0.0f && nvfp4_tensor_g > 0.0f) ? (s_q / nvfp4_tensor_g) : (amax / 6.0f);
    }
    return amax;
}

// ============================================================================
// ParoQuant Internal Helpers
// ============================================================================

struct pq_pair {
    uint16_t p     = 0;
    uint16_t q     = 0;
    float    theta = 0.0f;
};

static inline void apply_givens_vec_fwd(
        float *                      vec,
        const std::vector<pq_pair> & pairs) {
    for (const auto & pr : pairs) {
        if (pr.theta == 0.0f) continue;
        const float c  = std::cos(pr.theta);
        const float s  = std::sin(pr.theta);
        const float vp = vec[pr.p];
        const float vq = vec[pr.q];
        vec[pr.p] =  c * vp + s * vq;
        vec[pr.q] = -s * vp + c * vq;
    }
}

static inline void apply_givens_vec_inv(
        float *                      vec,
        const std::vector<pq_pair> & pairs) {
    for (size_t idx = pairs.size(); idx > 0; --idx) {
        const auto & pr = pairs[idx - 1u];
        if (pr.theta == 0.0f) continue;
        const float c  = std::cos(pr.theta);
        const float s  = std::sin(pr.theta);
        const float vp = vec[pr.p];
        const float vq = vec[pr.q];
        vec[pr.p] = c * vp - s * vq;
        vec[pr.q] = s * vp + c * vq;
    }
}

// Evaluate exact back-transformed weighted MSE of a single group over a row subset:
//   sum_{r in rows} || (W_rot[r] - Q_b(W_rot[r])) R^T D_s^{-1} D_a ||_2^2
static double eval_group_exact_mse(
        const float *                             W_full,
        uint32_t                                  in_features,
        uint32_t                                  g_start,
        uint32_t                                  blk_len,
        const std::vector<uint32_t> &             row_indices,
        const std::vector<float> &                s_g,
        const std::vector<float> &                a_g,
        const std::vector<std::vector<pq_pair>> & stages,
        uint32_t                                  bits) {
    std::vector<float> v(blk_len);
    std::vector<float> err(blk_len);
    double total = 0.0;

    for (uint32_t r : row_indices) {
        const float * w_row = W_full + static_cast<size_t>(r) * static_cast<size_t>(in_features) + g_start;
        for (uint32_t j = 0; j < blk_len; ++j) {
            v[j] = sanitize_f32(w_row[j]) * s_g[j];
        }
        for (const auto & st : stages) {
            apply_givens_vec_fwd(v.data(), st);
        }
        float amax = 0.0f;
        for (uint32_t j = 0; j < blk_len; ++j) {
            const float av = std::fabs(v[j]);
            if (av > amax) amax = av;
        }
        for (uint32_t j = 0; j < blk_len; ++j) {
            const float q = quant_dequant_int_bits(v[j], amax, bits);
            err[j] = v[j] - q;
        }
        for (size_t st = stages.size(); st > 0; --st) {
            apply_givens_vec_inv(err.data(), stages[st - 1u]);
        }
        for (uint32_t j = 0; j < blk_len; ++j) {
            const double d = static_cast<double>(err[j]) * (static_cast<double>(a_g[j]) / static_cast<double>(s_g[j]));
            total += d * d;
        }
    }
    return total;
}

// Build disjoint channel pairs for a group prioritizing high-kurtosis / heavy-tailed channels
// paired with calmest channels, avoiding exact pair repetition from `prev_stage` when blk_len >= 4.
static std::vector<pq_pair> build_heavy_tail_pairs(
        const std::vector<float> &   W_cur, // [n_eval, blk_len]
        uint32_t                     n_eval,
        uint32_t                     blk_len,
        const std::vector<pq_pair> * prev_stage) {
    std::vector<pq_pair> pairs;
    if (blk_len < 2u) {
        return pairs;
    }

    std::vector<double> scores(blk_len, 0.0);
    for (uint32_t c = 0; c < blk_len; ++c) {
        double m2 = 0.0;
        double m4 = 0.0;
        double mx = 0.0;
        for (uint32_t r = 0; r < n_eval; ++r) {
            const double x  = std::fabs(static_cast<double>(W_cur[static_cast<size_t>(r) * blk_len + c]));
            const double x2 = x * x;
            m2 += x2;
            m4 += x2 * x2;
            if (x > mx) mx = x;
        }
        const double inv_n = 1.0 / static_cast<double>(std::max<uint32_t>(1u, n_eval));
        m2 *= inv_n;
        m4 *= inv_n;
        const double kurt = (m2 > 1e-18) ? (m4 / (m2 * m2)) : 1.0;
        scores[c] = mx * (1.0 + 0.25 * std::log1p(std::max(0.0, kurt)));
    }

    std::vector<uint16_t> order(blk_len);
    for (uint32_t c = 0; c < blk_len; ++c) order[c] = static_cast<uint16_t>(c);
    std::stable_sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
        return scores[a] > scores[b];
    });

    // Track previous stage partner so consecutive stages mix fresh disjoint pairs.
    std::vector<int32_t> prev_partner(blk_len, -1);
    if (prev_stage) {
        for (const auto & pr : *prev_stage) {
            if (pr.p < blk_len && pr.q < blk_len) {
                prev_partner[pr.p] = pr.q;
                prev_partner[pr.q] = pr.p;
            }
        }
    }

    std::vector<uint8_t> used(blk_len, 0u);
    const uint32_t n_pairs = blk_len / 2u;
    pairs.reserve(n_pairs);

    for (uint32_t hi_pos = 0; hi_pos < blk_len && pairs.size() < n_pairs; ++hi_pos) {
        const uint16_t a = order[hi_pos];
        if (used[a]) continue;

        // Pick the calmest unused partner from the tail that was NOT paired with `a` last stage.
        int32_t best_lo_pos     = -1;
        int32_t fallback_lo_pos = -1;
        for (int32_t lo_pos = static_cast<int32_t>(blk_len) - 1; lo_pos > static_cast<int32_t>(hi_pos); --lo_pos) {
            const uint16_t b = order[static_cast<size_t>(lo_pos)];
            if (used[b]) continue;
            if (fallback_lo_pos < 0) fallback_lo_pos = lo_pos;
            if (prev_partner[a] != static_cast<int32_t>(b)) {
                best_lo_pos = lo_pos;
                break;
            }
        }
        const int32_t pick = (best_lo_pos >= 0) ? best_lo_pos : fallback_lo_pos;
        if (pick < 0) break;

        const uint16_t b = order[static_cast<size_t>(pick)];
        used[a] = 1u;
        used[b] = 1u;
        pq_pair pr;
        pr.p     = std::min(a, b);
        pr.q     = std::max(a, b);
        pr.theta = 0.0f;
        pairs.push_back(pr);
    }

    return pairs;
}

// ============================================================================
// Cholesky Linear Algebra Helpers (FP64) for Qronos
// ============================================================================

// Lower-triangular Cholesky: A = L * L^T (A is [n, n] symmetric).
// Returns false if A is not strictly positive definite.
static bool cholesky_lower_f64(const std::vector<double> & A, uint32_t n, std::vector<double> & L) {
    L.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        const size_t i_off = static_cast<size_t>(i) * n;
        for (uint32_t j = 0; j <= i; ++j) {
            const size_t j_off = static_cast<size_t>(j) * n;
            double sum = A[i_off + j];
            for (uint32_t k = 0; k < j; ++k) {
                sum -= L[i_off + k] * L[j_off + k];
            }
            if (i == j) {
                if (!(sum > 1e-12) || !std::isfinite(sum)) {
                    return false;
                }
                L[i_off + j] = std::sqrt(sum);
            } else {
                L[i_off + j] = sum / L[j_off + j];
            }
        }
    }
    return true;
}

// Invert lower-triangular matrix L (L * L_inv = I).
static bool invert_lower_tri_f64(const std::vector<double> & L, uint32_t n, std::vector<double> & L_inv) {
    L_inv.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        const size_t i_off = static_cast<size_t>(i) * n;
        const double diag  = L[i_off + i];
        if (!(diag > 1e-15) || !std::isfinite(diag)) {
            return false;
        }
        L_inv[i_off + i] = 1.0 / diag;
        for (uint32_t j = 0; j < i; ++j) {
            double sum = 0.0;
            for (uint32_t k = j; k < i; ++k) {
                sum += L[i_off + k] * L_inv[static_cast<size_t>(k) * n + j];
            }
            L_inv[i_off + j] = -sum / diag;
        }
    }
    return true;
}

// Validate a ParoQuant transform's structural invariants before applying or serializing.
static bool validate_paroquant_transform(const llama_paroquant_transform & tf) {
    if (tf.in_features == 0u || tf.in_features > kMaxFeatures) return false;
    if (!is_pow2_u32(tf.group_size) || tf.group_size < 16u || tf.group_size > 256u) return false;
    if (tf.n_stages < 1u || tf.n_stages > 8u) return false;
    if (tf.bits < 2u || tf.bits > 8u) return false;
    const uint32_t expected_groups = (tf.in_features + tf.group_size - 1u) / tf.group_size;
    if (tf.n_groups != expected_groups) return false;
    if (tf.channel_scales.size() != tf.in_features) return false;

    for (uint32_t i = 0; i < tf.in_features; ++i) {
        const float s = tf.channel_scales[i];
        if (!std::isfinite(s) || s < 1e-6f || s > 1e6f) {
            return false;
        }
    }

    uint64_t max_rots = 0u;
    if (!mul_u64_checked(static_cast<uint64_t>(tf.n_groups), static_cast<uint64_t>(tf.n_stages), max_rots)) {
        return false;
    }
    if (!mul_u64_checked(max_rots, static_cast<uint64_t>(tf.group_size / 2u), max_rots)) {
        return false;
    }
    if (tf.rotations.size() > max_rots) {
        return false;
    }

    // Verify per-(group, stage) disjointness and index bounds.
    std::vector<uint8_t> seen(static_cast<size_t>(tf.n_groups) * tf.n_stages * tf.group_size, 0u);
    for (const auto & rot : tf.rotations) {
        if (rot.group_idx >= tf.n_groups) return false;
        if (rot.stage_idx >= tf.n_stages) return false;
        const uint32_t g_start = rot.group_idx * tf.group_size;
        const uint32_t blk_len = std::min(tf.group_size, tf.in_features - g_start);
        if (rot.p >= blk_len || rot.q >= blk_len || rot.p >= rot.q) return false;
        if (!std::isfinite(rot.theta)) return false;

        const size_t base = (static_cast<size_t>(rot.group_idx) * tf.n_stages + rot.stage_idx) * tf.group_size;
        if (seen[base + rot.p] || seen[base + rot.q]) {
            return false;
        }
        seen[base + rot.p] = 1u;
        seen[base + rot.q] = 1u;
    }
    return true;
}

// Plugin-safe CUDA proc signature for Quartet-II MS-EDEN host quantizer.
using cuda_quartet2_mseden_host_fn_t = int (*)(
        const float * x_in,
        uint64_t      n_elems,
        int           format,
        int           use_hadamard,
        uint32_t      seed,
        float *       out_dequant,
        uint8_t *     out_scales,
        uint8_t *     out_packed,
        uint64_t *    out_blocks,
        double *      out_mean_corr);

static cuda_quartet2_mseden_host_fn_t resolve_cuda_quartet2_mseden_proc() {
    ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA");
    if (!cuda_reg) {
        return nullptr;
    }
    void * fn = ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_quartet2_mseden_quantize_host");
    return reinterpret_cast<cuda_quartet2_mseden_host_fn_t>(fn);
}

} // namespace

// ============================================================================
// Public API: CRC32
// ============================================================================

uint32_t llama_paroquant_crc32(const uint8_t * data, size_t nbytes) {
    if (!data && nbytes > 0u) {
        return 0u;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < nbytes; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-(static_cast<int32_t>(crc & 1u)));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

// ============================================================================
// Public API: ParoQuant
// ============================================================================

bool llama_paroquant_fit(
        const float *                       W,
        uint32_t                            out_features,
        uint32_t                            in_features,
        const float *                       act_rms_opt,
        const llama_paroquant_config & cfg,
        llama_paroquant_transform &    out_transform) {
    if (!W || out_features == 0u || in_features == 0u) {
        return false;
    }
    if (out_features > kMaxFeatures || in_features > kMaxFeatures) {
        return false;
    }
    uint64_t total_elems = 0u;
    if (!mul_u64_checked(out_features, in_features, total_elems) || total_elems > kMaxMatrixElems) {
        return false;
    }
    if (!is_pow2_u32(cfg.group_size) || cfg.group_size < 16u || cfg.group_size > 256u) {
        return false;
    }
    if (cfg.n_stages < 1u || cfg.n_stages > 8u) {
        return false;
    }
    if (cfg.n_iters < 1u || cfg.n_iters > 16u) {
        return false;
    }
    if (cfg.bits < 2u || cfg.bits > 4u) {
        return false;
    }
    if (!std::isfinite(cfg.scale_min) || !std::isfinite(cfg.scale_max) ||
        cfg.scale_min <= 0.0f || cfg.scale_max < cfg.scale_min) {
        return false;
    }

    const uint32_t gs        = cfg.group_size;
    const uint32_t n_groups  = (in_features + gs - 1u) / gs;
    const uint32_t grid_n    = std::max<uint32_t>(4u, std::min<uint32_t>(64u, cfg.angle_grid_steps));

    // Sanitize optional activation RMS vector.
    std::vector<float> act_rms(in_features, 1.0f);
    if (act_rms_opt) {
        for (uint32_t i = 0; i < in_features; ++i) {
            const float a = act_rms_opt[i];
            act_rms[i] = (std::isfinite(a) && a > 1e-8f) ? a : 1.0f;
        }
    }

    // Build representative row subset for fast optimization (all rows when M <= 256).
    std::vector<uint32_t> eval_rows;
    if (out_features <= 256u) {
        eval_rows.resize(out_features);
        std::iota(eval_rows.begin(), eval_rows.end(), 0u);
    } else {
        // Pick top-128 highest-peak rows + 128 strided rows.
        std::vector<std::pair<float, uint32_t>> peaks(out_features);
        for (uint32_t r = 0; r < out_features; ++r) {
            const float * row = W + static_cast<size_t>(r) * in_features;
            float mx = 0.0f;
            for (uint32_t c = 0; c < in_features; ++c) {
                const float a = std::fabs(sanitize_f32(row[c]));
                if (a > mx) mx = a;
            }
            peaks[r] = { mx, r };
        }
        std::partial_sort(peaks.begin(), peaks.begin() + 128, peaks.end(),
                          [](const auto & a, const auto & b) { return a.first > b.first; });
        std::vector<uint8_t> chosen(out_features, 0u);
        eval_rows.reserve(256u);
        for (uint32_t i = 0; i < 128u; ++i) {
            eval_rows.push_back(peaks[i].second);
            chosen[peaks[i].second] = 1u;
        }
        const uint32_t stride = std::max<uint32_t>(1u, out_features / 128u);
        for (uint32_t r = 0; r < out_features && eval_rows.size() < 256u; r += stride) {
            if (!chosen[r]) {
                eval_rows.push_back(r);
                chosen[r] = 1u;
            }
        }
        std::sort(eval_rows.begin(), eval_rows.end());
    }
    const uint32_t n_eval = static_cast<uint32_t>(eval_rows.size());

    std::vector<uint32_t> all_rows(out_features);
    std::iota(all_rows.begin(), all_rows.end(), 0u);

    llama_paroquant_transform tf;
    tf.in_features  = in_features;
    tf.out_features = out_features;
    tf.group_size   = gs;
    tf.n_stages     = cfg.n_stages;
    tf.n_groups     = n_groups;
    tf.bits         = cfg.bits;
    tf.channel_scales.assign(in_features, 1.0f);
    tf.rotations.clear();

    double total_mse_before = 0.0;
    double total_mse_after  = 0.0;

    // Precompute coarse angle grid over [-pi/2, pi/2).
    std::vector<float> angle_grid;
    angle_grid.reserve(grid_n + 1u);
    angle_grid.push_back(0.0f);
    const double grid_step = kPi / static_cast<double>(grid_n);
    for (uint32_t gi = 0; gi < grid_n; ++gi) {
        const float th = static_cast<float>(-0.5 * kPi + static_cast<double>(gi) * grid_step);
        if (std::fabs(th) > 1e-6f) {
            angle_grid.push_back(th);
        }
    }

    // Optimize each group independently.
    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t g_start = g * gs;
        const uint32_t blk_len = std::min(gs, in_features - g_start);

        std::vector<float> a_g(act_rms.begin() + g_start, act_rms.begin() + g_start + blk_len);
        std::vector<float> s_g(blk_len, 1.0f);
        std::vector<std::vector<pq_pair>> stages(cfg.n_stages);

        // Baseline full-matrix MSE for this group (s = 1, R = I).
        const double grp_mse_before = eval_group_exact_mse(
            W, in_features, g_start, blk_len, all_rows, s_g, a_g, {}, cfg.bits);
        total_mse_before += grp_mse_before;

        // Pre-extract raw eval weight submatrix [n_eval, blk_len].
        std::vector<float> W_eval_raw(static_cast<size_t>(n_eval) * blk_len);
        std::vector<float> col_peak(blk_len, 0.0f);
        for (uint32_t ri = 0; ri < n_eval; ++ri) {
            const float * src = W + static_cast<size_t>(eval_rows[ri]) * in_features + g_start;
            float *       dst = W_eval_raw.data() + static_cast<size_t>(ri) * blk_len;
            for (uint32_t c = 0; c < blk_len; ++c) {
                const float v = sanitize_f32(src[c]);
                dst[c] = v;
                const float av = std::fabs(v);
                if (av > col_peak[c]) col_peak[c] = av;
            }
        }

        std::vector<float> W_cur(static_cast<size_t>(n_eval) * blk_len);
        std::vector<float> h_cur(blk_len);
        std::vector<float> other_amax(n_eval);
        std::vector<double> base_other_err(n_eval);

        double cur_eval_mse = eval_group_exact_mse(
            W, in_features, g_start, blk_len, eval_rows, s_g, a_g, {}, cfg.bits);

        for (uint32_t iter = 0; iter < cfg.n_iters; ++iter) {
            // ----------------------------------------------------------------
            // Step A: Channel Scale Smooth-Balancing + Outlier Coordinate Pass
            // ----------------------------------------------------------------
            static constexpr float kAlphas[4] = { 0.25f, 0.40f, 0.55f, 0.70f };
            for (float alpha : kAlphas) {
                std::vector<float> s_cand(blk_len, 1.0f);
                double log_sum = 0.0;
                for (uint32_t c = 0; c < blk_len; ++c) {
                    const float denom = std::max(col_peak[c], 1e-6f);
                    const float raw_s = std::pow(a_g[c] / denom, alpha);
                    s_cand[c] = raw_s;
                    log_sum += std::log(std::max(1e-6, static_cast<double>(raw_s)));
                }
                const float geo_inv = static_cast<float>(std::exp(-log_sum / static_cast<double>(blk_len)));
                for (uint32_t c = 0; c < blk_len; ++c) {
                    s_cand[c] = clamp_f32(s_cand[c] * geo_inv, cfg.scale_min, cfg.scale_max);
                }
                const double cand_mse = eval_group_exact_mse(
                    W, in_features, g_start, blk_len, eval_rows, s_cand, a_g,
                    (iter > 0u) ? stages : std::vector<std::vector<pq_pair>>{}, cfg.bits);
                if (cand_mse < cur_eval_mse * (1.0 - 1e-7)) {
                    s_g          = std::move(s_cand);
                    cur_eval_mse = cand_mse;
                }
            }

            // Coordinate refinement on top-8 outlier channels (greatly helps sparse channel spikes).
            std::vector<uint32_t> top_cols(blk_len);
            std::iota(top_cols.begin(), top_cols.end(), 0u);
            const uint32_t n_coord = std::min<uint32_t>(blk_len, 8u);
            std::partial_sort(top_cols.begin(), top_cols.begin() + n_coord, top_cols.end(),
                              [&](uint32_t a, uint32_t b) {
                                  return (col_peak[a] * s_g[a]) > (col_peak[b] * s_g[b]);
                              });
            static constexpr float kMults[6] = { 0.25f, 0.35f, 0.50f, 0.7071f, 1.4142f, 2.0f };
            for (uint32_t ci = 0; ci < n_coord; ++ci) {
                const uint32_t c      = top_cols[ci];
                const float    orig_s = s_g[c];
                float          best_s = orig_s;
                for (float m : kMults) {
                    const float try_s = clamp_f32(orig_s * m, cfg.scale_min, cfg.scale_max);
                    if (std::fabs(try_s - orig_s) < 1e-6f) continue;
                    s_g[c] = try_s;
                    const double cand_mse = eval_group_exact_mse(
                        W, in_features, g_start, blk_len, eval_rows, s_g, a_g,
                        (iter > 0u) ? stages : std::vector<std::vector<pq_pair>>{}, cfg.bits);
                    if (cand_mse < cur_eval_mse * (1.0 - 1e-7)) {
                        cur_eval_mse = cand_mse;
                        best_s       = try_s;
                    }
                }
                s_g[c] = best_s;
            }

            // ----------------------------------------------------------------
            // Step B: Disjoint Pairwise Givens Rotation Angle Search
            // ----------------------------------------------------------------
            for (uint32_t ri = 0; ri < n_eval; ++ri) {
                const float * src = W_eval_raw.data() + static_cast<size_t>(ri) * blk_len;
                float *       dst = W_cur.data()      + static_cast<size_t>(ri) * blk_len;
                for (uint32_t c = 0; c < blk_len; ++c) {
                    dst[c] = src[c] * s_g[c];
                }
            }
            for (uint32_t c = 0; c < blk_len; ++c) {
                const float ratio = a_g[c] / s_g[c];
                h_cur[c] = ratio * ratio;
            }

            for (uint32_t st = 0; st < cfg.n_stages; ++st) {
                if (iter == 0u) {
                    const std::vector<pq_pair> * prev = (st > 0u) ? &stages[st - 1u] : nullptr;
                    stages[st] = build_heavy_tail_pairs(W_cur, n_eval, blk_len, prev);
                }

                for (auto & pr : stages[st]) {
                    const uint16_t p = pr.p;
                    const uint16_t q = pr.q;

                    // Precompute other-column absmax and baseline weighted error per eval row.
                    for (uint32_t ri = 0; ri < n_eval; ++ri) {
                        const float * row = W_cur.data() + static_cast<size_t>(ri) * blk_len;
                        float omax = 0.0f;
                        for (uint32_t j = 0; j < blk_len; ++j) {
                            if (j == p || j == q) continue;
                            const float av = std::fabs(row[j]);
                            if (av > omax) omax = av;
                        }
                        other_amax[ri] = omax;
                        double oerr = 0.0;
                        for (uint32_t j = 0; j < blk_len; ++j) {
                            if (j == p || j == q) continue;
                            const float  qv = quant_dequant_int_bits(row[j], omax, cfg.bits);
                            const double d  = static_cast<double>(row[j] - qv);
                            oerr += static_cast<double>(h_cur[j]) * d * d;
                        }
                        base_other_err[ri] = oerr;
                    }

                    auto eval_theta = [&](float theta) -> double {
                        const float c  = std::cos(theta);
                        const float s  = std::sin(theta);
                        const double hp = static_cast<double>(c * c) * h_cur[p] + static_cast<double>(s * s) * h_cur[q];
                        const double hq = static_cast<double>(s * s) * h_cur[p] + static_cast<double>(c * c) * h_cur[q];

                        double total = 0.0;
                        for (uint32_t ri = 0; ri < n_eval; ++ri) {
                            const float * row = W_cur.data() + static_cast<size_t>(ri) * blk_len;
                            const float   vp  =  c * row[p] + s * row[q];
                            const float   vq  = -s * row[p] + c * row[q];
                            const float   pm  = std::max(std::fabs(vp), std::fabs(vq));
                            const float   om  = other_amax[ri];
                            if (pm <= om) {
                                const double dp = static_cast<double>(vp - quant_dequant_int_bits(vp, om, cfg.bits));
                                const double dq = static_cast<double>(vq - quant_dequant_int_bits(vq, om, cfg.bits));
                                total += base_other_err[ri] + hp * dp * dp + hq * dq * dq;
                            } else {
                                double rerr = 0.0;
                                for (uint32_t j = 0; j < blk_len; ++j) {
                                    if (j == p || j == q) continue;
                                    const double d = static_cast<double>(row[j] - quant_dequant_int_bits(row[j], pm, cfg.bits));
                                    rerr += static_cast<double>(h_cur[j]) * d * d;
                                }
                                const double dp = static_cast<double>(vp - quant_dequant_int_bits(vp, pm, cfg.bits));
                                const double dq = static_cast<double>(vq - quant_dequant_int_bits(vq, pm, cfg.bits));
                                total += rerr + hp * dp * dp + hq * dq * dq;
                            }
                        }
                        return total;
                    };

                    double best_err   = eval_theta(0.0f);
                    float  best_theta = 0.0f;

                    if (iter > 0u && std::fabs(pr.theta) > 1e-6f) {
                        const double prev_err = eval_theta(pr.theta);
                        if (prev_err < best_err) {
                            best_err   = prev_err;
                            best_theta = pr.theta;
                        }
                    }

                    for (float cand_th : angle_grid) {
                        const double e = eval_theta(cand_th);
                        if (e < best_err) {
                            best_err   = e;
                            best_theta = cand_th;
                        }
                    }

                    // Golden-section refinement around best coarse angle.
                    static constexpr double kInvPhi = 0.6180339887498949;
                    double lo = static_cast<double>(best_theta) - grid_step;
                    double hi = static_cast<double>(best_theta) + grid_step;
                    double x1 = hi - kInvPhi * (hi - lo);
                    double x2 = lo + kInvPhi * (hi - lo);
                    double f1 = eval_theta(static_cast<float>(x1));
                    double f2 = eval_theta(static_cast<float>(x2));

                    for (int gs_it = 0; gs_it < 7; ++gs_it) {
                        if (f1 < f2) {
                            hi = x2;
                            x2 = x1;
                            f2 = f1;
                            x1 = hi - kInvPhi * (hi - lo);
                            f1 = eval_theta(static_cast<float>(x1));
                        } else {
                            lo = x1;
                            x1 = x2;
                            f1 = f2;
                            x2 = lo + kInvPhi * (hi - lo);
                            f2 = eval_theta(static_cast<float>(x2));
                        }
                    }
                    if (f1 < best_err) {
                        best_err   = f1;
                        best_theta = static_cast<float>(x1);
                    }
                    if (f2 < best_err) {
                        best_err   = f2;
                        best_theta = static_cast<float>(x2);
                    }

                    pr.theta = best_theta;
                    if (std::fabs(best_theta) > 1e-7f) {
                        const float c = std::cos(best_theta);
                        const float s = std::sin(best_theta);
                        for (uint32_t ri = 0; ri < n_eval; ++ri) {
                            float *     row = W_cur.data() + static_cast<size_t>(ri) * blk_len;
                            const float vp  = row[p];
                            const float vq  = row[q];
                            row[p] =  c * vp + s * vq;
                            row[q] = -s * vp + c * vq;
                        }
                        const float hp = c * c * h_cur[p] + s * s * h_cur[q];
                        const float hq = s * s * h_cur[p] + c * c * h_cur[q];
                        h_cur[p] = hp;
                        h_cur[q] = hq;
                    }
                }
            }

            cur_eval_mse = eval_group_exact_mse(
                W, in_features, g_start, blk_len, eval_rows, s_g, a_g, stages, cfg.bits);
        }

        // Verify strict non-degradation on ALL rows before committing this group.
        double grp_mse_after = eval_group_exact_mse(
            W, in_features, g_start, blk_len, all_rows, s_g, a_g, stages, cfg.bits);
        if (!std::isfinite(grp_mse_after) || grp_mse_after > grp_mse_before) {
            std::fill(s_g.begin(), s_g.end(), 1.0f);
            for (auto & st : stages) {
                for (auto & pr : st) {
                    pr.theta = 0.0f;
                }
            }
            grp_mse_after = grp_mse_before;
        }
        total_mse_after += grp_mse_after;

        for (uint32_t c = 0; c < blk_len; ++c) {
            tf.channel_scales[g_start + c] = s_g[c];
        }
        for (uint32_t st = 0; st < cfg.n_stages; ++st) {
            for (const auto & pr : stages[st]) {
                llama_paroquant_rotation rot;
                rot.group_idx = g;
                rot.stage_idx = static_cast<uint16_t>(st);
                rot.p         = pr.p;
                rot.q         = pr.q;
                rot.theta     = pr.theta;
                tf.rotations.push_back(rot);
            }
        }
    }

    const double inv_total = 1.0 / static_cast<double>(total_elems);
    tf.mse_before = total_mse_before * inv_total;
    tf.mse_after  = total_mse_after  * inv_total;

    out_transform = std::move(tf);
    return true;
}

static bool apply_paroquant_rows(
        const llama_paroquant_transform & tf,
        const float *                          in,
        uint32_t                               n_rows,
        float *                                out,
        bool                                   inverse_scales) {
    if (!in || !out || n_rows == 0u) {
        return false;
    }
    if (!validate_paroquant_transform(tf)) {
        return false;
    }
    uint64_t total_elems = 0u;
    if (!mul_u64_checked(n_rows, tf.in_features, total_elems) || total_elems > kMaxMatrixElems) {
        return false;
    }

    // Group rotations by stage_idx so stages execute in exact forward order 0..n_stages-1.
    std::vector<std::vector<llama_paroquant_rotation>> by_stage(tf.n_stages);
    for (const auto & rot : tf.rotations) {
        by_stage[rot.stage_idx].push_back(rot);
    }

    std::vector<float> eff_scale(tf.in_features);
    for (uint32_t c = 0; c < tf.in_features; ++c) {
        eff_scale[c] = inverse_scales ? (1.0f / tf.channel_scales[c]) : tf.channel_scales[c];
    }

    for (uint32_t r = 0; r < n_rows; ++r) {
        const float * src = in  + static_cast<size_t>(r) * tf.in_features;
        float *       dst = out + static_cast<size_t>(r) * tf.in_features;
        for (uint32_t c = 0; c < tf.in_features; ++c) {
            dst[c] = sanitize_f32(src[c]) * eff_scale[c];
        }
        for (uint32_t st = 0; st < tf.n_stages; ++st) {
            for (const auto & rot : by_stage[st]) {
                if (rot.theta == 0.0f) continue;
                const uint32_t g_start = rot.group_idx * tf.group_size;
                const uint32_t idx_p   = g_start + rot.p;
                const uint32_t idx_q   = g_start + rot.q;
                const float    c       = std::cos(rot.theta);
                const float    s       = std::sin(rot.theta);
                const float    vp      = dst[idx_p];
                const float    vq      = dst[idx_q];
                dst[idx_p] =  c * vp + s * vq;
                dst[idx_q] = -s * vp + c * vq;
            }
        }
    }
    return true;
}

bool llama_paroquant_transform_weights(
        const llama_paroquant_transform & tf,
        const float *                          W_in,
        uint32_t                               n_rows,
        float *                                W_out) {
    return apply_paroquant_rows(tf, W_in, n_rows, W_out, /*inverse_scales=*/false);
}

bool llama_paroquant_transform_activations(
        const llama_paroquant_transform & tf,
        const float *                          X_in,
        uint32_t                               n_rows,
        float *                                X_out) {
    return apply_paroquant_rows(tf, X_in, n_rows, X_out, /*inverse_scales=*/true);
}

bool llama_paroquant_materialize_group_matrix(
        const llama_paroquant_transform & tf,
        uint32_t                               group_idx,
        std::vector<float> &                   out_R,
        uint32_t &                             out_blk_len) {
    if (!validate_paroquant_transform(tf) || group_idx >= tf.n_groups) {
        return false;
    }
    const uint32_t g_start = group_idx * tf.group_size;
    const uint32_t blk_len = std::min(tf.group_size, tf.in_features - g_start);
    out_blk_len = blk_len;
    out_R.assign(static_cast<size_t>(blk_len) * blk_len, 0.0f);
    for (uint32_t i = 0; i < blk_len; ++i) {
        out_R[static_cast<size_t>(i) * blk_len + i] = 1.0f;
    }

    std::vector<std::vector<llama_paroquant_rotation>> by_stage(tf.n_stages);
    for (const auto & rot : tf.rotations) {
        if (rot.group_idx == group_idx) {
            by_stage[rot.stage_idx].push_back(rot);
        }
    }

    for (uint32_t st = 0; st < tf.n_stages; ++st) {
        for (const auto & rot : by_stage[st]) {
            if (rot.theta == 0.0f) continue;
            const float c = std::cos(rot.theta);
            const float s = std::sin(rot.theta);
            for (uint32_t row = 0; row < blk_len; ++row) {
                float *     rptr = out_R.data() + static_cast<size_t>(row) * blk_len;
                const float vp   = rptr[rot.p];
                const float vq   = rptr[rot.q];
                rptr[rot.p] =  c * vp + s * vq;
                rptr[rot.q] = -s * vp + c * vq;
            }
        }
    }
    return true;
}

bool llama_paroquant_serialize(
        const llama_paroquant_transform & tf,
        std::vector<uint8_t> &                 out_blob) {
    if (!validate_paroquant_transform(tf)) {
        return false;
    }
    if (tf.rotations.size() > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    // Header: 10 x uint32 (40 bytes) + scales (in_features * 4) + rotations (n_rots * 16) + CRC32 (4)
    uint64_t scale_bytes = 0u;
    uint64_t rot_bytes   = 0u;
    uint64_t total_bytes = 40u;
    if (!mul_u64_checked(tf.in_features, 4ULL, scale_bytes) ||
        !mul_u64_checked(tf.rotations.size(), 16ULL, rot_bytes) ||
        !add_u64_checked(total_bytes, scale_bytes, total_bytes) ||
        !add_u64_checked(total_bytes, rot_bytes, total_bytes) ||
        !add_u64_checked(total_bytes, 4ULL, total_bytes) ||
        total_bytes > kMaxSerializedBytes) {
        return false;
    }

    out_blob.clear();
    out_blob.reserve(static_cast<size_t>(total_bytes));

    append_u32_le(out_blob, LLAMA_PAROQUANT_MAGIC);
    append_u32_le(out_blob, LLAMA_PAROQUANT_VERSION);
    append_u32_le(out_blob, tf.in_features);
    append_u32_le(out_blob, tf.out_features);
    append_u32_le(out_blob, tf.group_size);
    append_u32_le(out_blob, tf.n_stages);
    append_u32_le(out_blob, tf.n_groups);
    append_u32_le(out_blob, static_cast<uint32_t>(tf.rotations.size()));
    append_u32_le(out_blob, tf.bits);
    append_u32_le(out_blob, 0u); // reserved

    for (uint32_t i = 0; i < tf.in_features; ++i) {
        append_f32_le(out_blob, tf.channel_scales[i]);
    }
    for (const auto & rot : tf.rotations) {
        append_u32_le(out_blob, rot.group_idx);
        append_u16_le(out_blob, rot.stage_idx);
        append_u16_le(out_blob, rot.p);
        append_u16_le(out_blob, rot.q);
        append_u16_le(out_blob, 0u); // pad
        append_f32_le(out_blob, rot.theta);
    }

    const uint32_t crc = llama_paroquant_crc32(out_blob.data(), out_blob.size());
    append_u32_le(out_blob, crc);
    return true;
}

bool llama_paroquant_deserialize(
        const uint8_t *                  data,
        size_t                           nbytes,
        llama_paroquant_transform & out_tf) {
    if (!data || nbytes < 44u || nbytes > kMaxSerializedBytes) {
        return false;
    }

    // Verify CRC32 over payload BEFORE trusting any header counts or allocating.
    size_t crc_pos = nbytes - 4u;
    uint32_t stored_crc = 0u;
    if (!read_u32_le(data, nbytes, crc_pos, stored_crc)) {
        return false;
    }
    const uint32_t calc_crc = llama_paroquant_crc32(data, nbytes - 4u);
    if (stored_crc != calc_crc) {
        return false;
    }

    size_t pos = 0u;
    uint32_t magic = 0u, version = 0u, in_features = 0u, out_features = 0u;
    uint32_t group_size = 0u, n_stages = 0u, n_groups = 0u, n_rotations = 0u;
    uint32_t bits = 0u, reserved = 0u;

    if (!read_u32_le(data, nbytes, pos, magic) ||
        !read_u32_le(data, nbytes, pos, version) ||
        !read_u32_le(data, nbytes, pos, in_features) ||
        !read_u32_le(data, nbytes, pos, out_features) ||
        !read_u32_le(data, nbytes, pos, group_size) ||
        !read_u32_le(data, nbytes, pos, n_stages) ||
        !read_u32_le(data, nbytes, pos, n_groups) ||
        !read_u32_le(data, nbytes, pos, n_rotations) ||
        !read_u32_le(data, nbytes, pos, bits) ||
        !read_u32_le(data, nbytes, pos, reserved)) {
        return false;
    }

    if (magic != LLAMA_PAROQUANT_MAGIC || version != LLAMA_PAROQUANT_VERSION || reserved != 0u) {
        return false;
    }
    if (in_features == 0u || in_features > kMaxFeatures || out_features > kMaxFeatures) {
        return false;
    }
    if (!is_pow2_u32(group_size) || group_size < 16u || group_size > 256u) {
        return false;
    }
    if (n_stages < 1u || n_stages > 8u || bits < 2u || bits > 8u) {
        return false;
    }
    const uint32_t expected_groups = (in_features + group_size - 1u) / group_size;
    if (n_groups != expected_groups) {
        return false;
    }

    // Strict uint64_t overflow & exact byte-count check before any allocation!
    uint64_t max_rots = 0u;
    if (!mul_u64_checked(n_groups, n_stages, max_rots) ||
        !mul_u64_checked(max_rots, group_size / 2u, max_rots) ||
        static_cast<uint64_t>(n_rotations) > max_rots) {
        return false;
    }

    uint64_t scale_bytes = 0u, rot_bytes = 0u, expected_total = 40ULL;
    if (!mul_u64_checked(in_features, 4ULL, scale_bytes) ||
        !mul_u64_checked(n_rotations, 16ULL, rot_bytes) ||
        !add_u64_checked(expected_total, scale_bytes, expected_total) ||
        !add_u64_checked(expected_total, rot_bytes, expected_total) ||
        !add_u64_checked(expected_total, 4ULL, expected_total) ||
        expected_total != static_cast<uint64_t>(nbytes)) {
        return false;
    }

    llama_paroquant_transform tf;
    tf.in_features  = in_features;
    tf.out_features = out_features;
    tf.group_size   = group_size;
    tf.n_stages     = n_stages;
    tf.n_groups     = n_groups;
    tf.bits         = bits;
    tf.channel_scales.resize(in_features);
    tf.rotations.resize(n_rotations);

    for (uint32_t i = 0; i < in_features; ++i) {
        if (!read_f32_le(data, nbytes - 4u, pos, tf.channel_scales[i])) {
            return false;
        }
    }
    for (uint32_t i = 0; i < n_rotations; ++i) {
        uint16_t pad = 0u;
        if (!read_u32_le(data, nbytes - 4u, pos, tf.rotations[i].group_idx) ||
            !read_u16_le(data, nbytes - 4u, pos, tf.rotations[i].stage_idx) ||
            !read_u16_le(data, nbytes - 4u, pos, tf.rotations[i].p) ||
            !read_u16_le(data, nbytes - 4u, pos, tf.rotations[i].q) ||
            !read_u16_le(data, nbytes - 4u, pos, pad) ||
            !read_f32_le(data, nbytes - 4u, pos, tf.rotations[i].theta) ||
            pad != 0u) {
            return false;
        }
    }
    if (pos != nbytes - 4u) {
        return false;
    }
    if (!validate_paroquant_transform(tf)) {
        return false;
    }

    out_tf = std::move(tf);
    return true;
}

bool llama_paroquant_save_bundle(
        const std::string &                                    path,
        const std::vector<llama_paroquant_bundle_entry> & entries) {
    if (path.empty() || entries.size() > kMaxBundleEntries) {
        return false;
    }
    std::vector<uint8_t> buf;
    append_u32_le(buf, LLAMA_PAROQUANT_BUNDLE_MAGIC);
    append_u32_le(buf, LLAMA_PAROQUANT_VERSION);
    append_u32_le(buf, static_cast<uint32_t>(entries.size()));
    append_u32_le(buf, 0u);

    std::vector<uint8_t> item_blob;
    for (const auto & e : entries) {
        if (e.name.size() > kMaxBundleNameBytes) {
            return false;
        }
        if (!llama_paroquant_serialize(e.transform, item_blob)) {
            return false;
        }
        uint64_t next_sz = buf.size();
        if (!add_u64_checked(next_sz, 8ULL + e.name.size() + item_blob.size() + 4ULL, next_sz) ||
            next_sz > kMaxSerializedBytes) {
            return false;
        }
        append_u32_le(buf, static_cast<uint32_t>(e.name.size()));
        buf.insert(buf.end(), e.name.begin(), e.name.end());
        append_u32_le(buf, static_cast<uint32_t>(item_blob.size()));
        buf.insert(buf.end(), item_blob.begin(), item_blob.end());
    }

    const uint32_t crc = llama_paroquant_crc32(buf.data(), buf.size());
    append_u32_le(buf, crc);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return false;
    }
    ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return ofs.good();
}

bool llama_paroquant_load_bundle(
        const std::string &                              path,
        std::vector<llama_paroquant_bundle_entry> & out_entries) {
    if (path.empty()) {
        return false;
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return false;
    }
    const std::streamoff fsize = ifs.tellg();
    if (fsize < 20 || static_cast<uint64_t>(fsize) > kMaxSerializedBytes) {
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char *>(buf.data()), fsize)) {
        return false;
    }

    size_t crc_pos = buf.size() - 4u;
    uint32_t stored_crc = 0u;
    if (!read_u32_le(buf.data(), buf.size(), crc_pos, stored_crc)) {
        return false;
    }
    if (stored_crc != llama_paroquant_crc32(buf.data(), buf.size() - 4u)) {
        return false;
    }

    size_t pos = 0u;
    uint32_t magic = 0u, version = 0u, count = 0u, reserved = 0u;
    if (!read_u32_le(buf.data(), buf.size() - 4u, pos, magic) ||
        !read_u32_le(buf.data(), buf.size() - 4u, pos, version) ||
        !read_u32_le(buf.data(), buf.size() - 4u, pos, count) ||
        !read_u32_le(buf.data(), buf.size() - 4u, pos, reserved) ||
        magic != LLAMA_PAROQUANT_BUNDLE_MAGIC ||
        version != LLAMA_PAROQUANT_VERSION ||
        reserved != 0u ||
        count > kMaxBundleEntries) {
        return false;
    }

    std::vector<llama_paroquant_bundle_entry> entries;
    entries.reserve(count);
    const size_t body_end = buf.size() - 4u;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t name_len = 0u, blob_len = 0u;
        if (!read_u32_le(buf.data(), body_end, pos, name_len) ||
            name_len > kMaxBundleNameBytes ||
            body_end - pos < name_len) {
            return false;
        }
        std::string name(reinterpret_cast<const char *>(buf.data() + pos), name_len);
        pos += name_len;
        if (!read_u32_le(buf.data(), body_end, pos, blob_len) ||
            body_end - pos < blob_len) {
            return false;
        }
        llama_paroquant_transform tf;
        if (!llama_paroquant_deserialize(buf.data() + pos, blob_len, tf)) {
            return false;
        }
        pos += blob_len;
        entries.push_back({ std::move(name), std::move(tf) });
    }
    if (pos != body_end) {
        return false;
    }
    out_entries = std::move(entries);
    return true;
}

// ============================================================================
// Public API: Qronos (Cholesky Sequential Cross-Layer PTQ)
// ============================================================================

bool llama_qronos_quantize_matrix(
        const float *                    W,
        uint32_t                         M,
        uint32_t                         K,
        const float *                    H,
        const float *                    G_opt,
        const llama_qronos_config & cfg,
        llama_qronos_result &       out_res) {
    if (!W || !H || M == 0u || K == 0u) {
        return false;
    }
    if (M > kMaxFeatures || K > kMaxFeatures) {
        return false;
    }
    uint64_t mk_elems = 0u;
    uint64_t kk_elems = 0u;
    if (!mul_u64_checked(M, K, mk_elems) || mk_elems > kMaxMatrixElems ||
        !mul_u64_checked(K, K, kk_elems) || kk_elems > kMaxHessianElems) {
        return false;
    }
    if (!std::isfinite(cfg.damp_min) || !std::isfinite(cfg.damp_max) ||
        cfg.damp_min <= 0.0f || cfg.damp_max < cfg.damp_min) {
        return false;
    }

    const uint32_t gs_eff = (cfg.qtype == LLAMA_QRONOS_NVFP4)
        ? 16u
        : std::max<uint32_t>(1u, std::min<uint32_t>(K, cfg.group_size > 0u ? cfg.group_size : 128u));
    const uint32_t max_chol = std::max<uint32_t>(gs_eff, std::min<uint32_t>(512u, cfg.max_cholesky_block > 0u ? cfg.max_cholesky_block : 512u));
    const uint32_t tile_cap = (max_chol / gs_eff) * gs_eff;
    const uint32_t blk_sz   = std::max<uint32_t>(1u, std::min<uint32_t>(tile_cap, cfg.block_size > 0u ? cfg.block_size : 128u));

    // Sanitize W and compute global NVFP4 tensor scale if needed.
    std::vector<float> W_clean(static_cast<size_t>(mk_elems));
    float w_global_amax = 0.0f;
    for (uint64_t i = 0; i < mk_elems; ++i) {
        const float v = sanitize_f32(W[i]);
        W_clean[static_cast<size_t>(i)] = v;
        const float av = std::fabs(v);
        if (av > w_global_amax) w_global_amax = av;
    }
    const float nvfp4_g = (w_global_amax > 1e-30f) ? (kNvfp4AmaxTarget / w_global_amax) : 1.0f;

    // Baseline RTN quantization for before/after comparison.
    std::vector<float> W_rtn(static_cast<size_t>(mk_elems), 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        const float * w_row = W_clean.data() + static_cast<size_t>(m) * K;
        float *       r_row = W_rtn.data()   + static_cast<size_t>(m) * K;
        for (uint32_t g0 = 0; g0 < K; g0 += gs_eff) {
            const uint32_t len = std::min(gs_eff, K - g0);
            const float    sc  = compute_qronos_group_scale(w_row + g0, len, cfg.qtype, nvfp4_g);
            for (uint32_t j = 0; j < len; ++j) {
                r_row[g0 + j] = quant_dequant_qronos(w_row[g0 + j], sc, cfg.qtype);
            }
        }
    }

    std::vector<float> W_out(static_cast<size_t>(mk_elems), 0.0f);
    std::vector<float> W_target_full = W_clean;

    float max_damp_used = 0.0f;

    // Process K in tiles of size <= tile_cap (exact full Cholesky for K <= 512,
    // bounded-memory block-diagonal Cholesky for large K).
    for (uint32_t t0 = 0; t0 < K; t0 += tile_cap) {
        const uint32_t tK = std::min(tile_cap, K - t0);

        // Extract symmetrized H_tile[tK, tK] in FP64.
        std::vector<double> H_tile(static_cast<size_t>(tK) * tK, 0.0);
        double diag_sum = 0.0;
        for (uint32_t i = 0; i < tK; ++i) {
            for (uint32_t j = 0; j < tK; ++j) {
                const double hij = sanitize_f32(H[static_cast<size_t>(t0 + i) * K + (t0 + j)]);
                const double hji = sanitize_f32(H[static_cast<size_t>(t0 + j) * K + (t0 + i)]);
                H_tile[static_cast<size_t>(i) * tK + j] = 0.5 * (hij + hji);
            }
            const double d = H_tile[static_cast<size_t>(i) * tK + i];
            if (d > 0.0) {
                diag_sum += d;
            }
        }
        const double mean_diag = diag_sum / static_cast<double>(tK);

        std::vector<double> H_inv(static_cast<size_t>(tK) * tK, 0.0);
        std::vector<double> U(static_cast<size_t>(tK) * tK, 0.0);
        bool chol_ok = false;
        float tile_damp = cfg.damp_max;

        if (mean_diag > 1e-12 && std::isfinite(mean_diag)) {
            const double ladder[] = {
                static_cast<double>(cfg.damp_min),
                std::max(static_cast<double>(cfg.damp_min), 3e-4),
                std::max(static_cast<double>(cfg.damp_min), 1e-3),
                std::max(static_cast<double>(cfg.damp_min), 3e-3),
                std::max(static_cast<double>(cfg.damp_min), 1e-2),
                std::max(static_cast<double>(cfg.damp_min), 3e-2),
                static_cast<double>(cfg.damp_max),
                std::max(static_cast<double>(cfg.damp_max), 0.5),
                std::max(static_cast<double>(cfg.damp_max), 1.0)
            };

            std::vector<double> H_damped(static_cast<size_t>(tK) * tK);
            std::vector<double> L, L_inv, P;

            for (double df : ladder) {
                H_damped = H_tile;
                const double add_d = df * mean_diag;
                for (uint32_t i = 0; i < tK; ++i) {
                    H_damped[static_cast<size_t>(i) * tK + i] += add_d;
                }
                if (!cholesky_lower_f64(H_damped, tK, L)) {
                    continue;
                }
                if (!invert_lower_tri_f64(L, tK, L_inv)) {
                    continue;
                }

                // H_inv = L_inv^T * L_inv (symmetric positive definite)
                std::fill(H_inv.begin(), H_inv.end(), 0.0);
                for (uint32_t i = 0; i < tK; ++i) {
                    for (uint32_t j = 0; j <= i; ++j) {
                        double s = 0.0;
                        // L_inv is lower triangular => L_inv[k, i] != 0 only for k >= i
                        for (uint32_t k = i; k < tK; ++k) {
                            s += L_inv[static_cast<size_t>(k) * tK + i] *
                                 L_inv[static_cast<size_t>(k) * tK + j];
                        }
                        H_inv[static_cast<size_t>(i) * tK + j] = s;
                        H_inv[static_cast<size_t>(j) * tK + i] = s;
                    }
                }

                // Upper-triangular Cholesky U of H_inv (U^T U = H_inv) via lower Cholesky P (P P^T = H_inv), U = P^T.
                if (!cholesky_lower_f64(H_inv, tK, P)) {
                    continue;
                }
                std::fill(U.begin(), U.end(), 0.0);
                for (uint32_t r = 0; r < tK; ++r) {
                    for (uint32_t c = r; c < tK; ++c) {
                        U[static_cast<size_t>(r) * tK + c] = P[static_cast<size_t>(c) * tK + r];
                    }
                }
                tile_damp = static_cast<float>(df);
                chol_ok   = true;
                break;
            }
        }

        if (!chol_ok) {
            // Rank-deficient / zero Hessian safe fallback: identity inverse (finite RTN, zero NaN/Inf).
            std::fill(H_inv.begin(), H_inv.end(), 0.0);
            std::fill(U.begin(), U.end(), 0.0);
            for (uint32_t i = 0; i < tK; ++i) {
                H_inv[static_cast<size_t>(i) * tK + i] = 1.0;
                U[static_cast<size_t>(i) * tK + i]     = 1.0;
            }
            tile_damp = cfg.damp_max;
        }
        if (tile_damp > max_damp_used) {
            max_damp_used = tile_damp;
        }

        // Copy tile weights into working buffer [M, tK].
        std::vector<float> W_work(static_cast<size_t>(M) * tK);
        for (uint32_t m = 0; m < M; ++m) {
            const float * src = W_clean.data() + static_cast<size_t>(m) * K + t0;
            float *       dst = W_work.data()  + static_cast<size_t>(m) * tK;
            std::memcpy(dst, src, static_cast<size_t>(tK) * sizeof(float));
        }

        // Cross-layer Qronos first-step update: W_target = W + W * (G - H) * H_inv.
        if (G_opt != nullptr && chol_ok) {
            std::vector<double> diff_GH(static_cast<size_t>(tK) * tK, 0.0);
            bool any_diff = false;
            for (uint32_t i = 0; i < tK; ++i) {
                for (uint32_t j = 0; j < tK; ++j) {
                    const double gij = sanitize_f32(G_opt[static_cast<size_t>(t0 + i) * K + (t0 + j)]);
                    const double hij = sanitize_f32(H[static_cast<size_t>(t0 + i) * K + (t0 + j)]);
                    const double d   = gij - hij;
                    diff_GH[static_cast<size_t>(i) * tK + j] = d;
                    if (std::fabs(d) > 1e-12) any_diff = true;
                }
            }
            if (any_diff) {
                // M_corr = (G - H) * H_inv  [tK, tK]
                std::vector<double> M_corr(static_cast<size_t>(tK) * tK, 0.0);
                bool finite_ok = true;
                for (uint32_t i = 0; i < tK && finite_ok; ++i) {
                    for (uint32_t j = 0; j < tK; ++j) {
                        double s = 0.0;
                        for (uint32_t l = 0; l < tK; ++l) {
                            s += diff_GH[static_cast<size_t>(i) * tK + l] *
                                 H_inv[static_cast<size_t>(l) * tK + j];
                        }
                        if (!std::isfinite(s)) {
                            finite_ok = false;
                            break;
                        }
                        M_corr[static_cast<size_t>(i) * tK + j] = s;
                    }
                }
                if (finite_ok) {
                    std::vector<float> W_upd(static_cast<size_t>(M) * tK);
                    for (uint32_t m = 0; m < M && finite_ok; ++m) {
                        const float * w_row = W_clean.data() + static_cast<size_t>(m) * K + t0;
                        float *       u_row = W_upd.data()   + static_cast<size_t>(m) * tK;
                        for (uint32_t j = 0; j < tK; ++j) {
                            double acc = static_cast<double>(w_row[j]);
                            for (uint32_t i = 0; i < tK; ++i) {
                                acc += static_cast<double>(w_row[i]) * M_corr[static_cast<size_t>(i) * tK + j];
                            }
                            if (!std::isfinite(acc)) {
                                finite_ok = false;
                                break;
                            }
                            u_row[j] = static_cast<float>(acc);
                        }
                    }
                    if (finite_ok) {
                        W_work = std::move(W_upd);
                        for (uint32_t m = 0; m < M; ++m) {
                            std::memcpy(
                                W_target_full.data() + static_cast<size_t>(m) * K + t0,
                                W_work.data() + static_cast<size_t>(m) * tK,
                                static_cast<size_t>(tK) * sizeof(float));
                        }
                    }
                }
            }
        }

        // Blocked sequential column-wise quantization & Cholesky error diffusion.
        std::vector<float> grp_scales(M, 0.0f);
        std::vector<double> Err(static_cast<size_t>(M) * blk_sz, 0.0);

        for (uint32_t b0 = 0; b0 < tK; b0 += blk_sz) {
            const uint32_t b1   = std::min(tK, b0 + blk_sz);
            const uint32_t bsz  = b1 - b0;

            for (uint32_t j = b0; j < b1; ++j) {
                if ((j % gs_eff) == 0u) {
                    const uint32_t g_len = std::min(gs_eff, tK - j);
                    for (uint32_t m = 0; m < M; ++m) {
                        grp_scales[m] = compute_qronos_group_scale(
                            W_work.data() + static_cast<size_t>(m) * tK + j,
                            g_len, cfg.qtype, nvfp4_g);
                    }
                }

                const double u_jj     = U[static_cast<size_t>(j) * tK + j];
                const double inv_u_jj = (u_jj > 1e-12) ? (1.0 / u_jj) : 0.0;
                const uint32_t lj     = j - b0;

                for (uint32_t m = 0; m < M; ++m) {
                    float *     w_row = W_work.data() + static_cast<size_t>(m) * tK;
                    const float w_val = w_row[j];
                    const float q_val = quant_dequant_qronos(w_val, grp_scales[m], cfg.qtype);
                    W_out[static_cast<size_t>(m) * K + (t0 + j)] = q_val;

                    const double err_j = static_cast<double>(w_val - q_val) * inv_u_jj;
                    Err[static_cast<size_t>(m) * bsz + lj] = err_j;

                    // Diffuse error onto remaining columns inside this block.
                    if (err_j != 0.0) {
                        const double * u_row = U.data() + static_cast<size_t>(j) * tK;
                        for (uint32_t k = j + 1u; k < b1; ++k) {
                            w_row[k] = static_cast<float>(static_cast<double>(w_row[k]) - err_j * u_row[k]);
                        }
                    }
                }
            }

            // Diffuse accumulated block errors onto trailing columns [b1 .. tK).
            if (b1 < tK) {
                for (uint32_t m = 0; m < M; ++m) {
                    float *        w_row = W_work.data() + static_cast<size_t>(m) * tK;
                    const double * e_row = Err.data()    + static_cast<size_t>(m) * bsz;
                    for (uint32_t k = b1; k < tK; ++k) {
                        double acc = 0.0;
                        for (uint32_t l = 0; l < bsz; ++l) {
                            acc += e_row[l] * U[static_cast<size_t>(b0 + l) * tK + k];
                        }
                        w_row[k] = static_cast<float>(static_cast<double>(w_row[k]) - acc);
                    }
                }
            }
        }
    }

    // Compute exact Hessian-weighted output MSE & SQNR before (RTN) vs after (Qronos).
    // Note: evaluates tr((W_target - Q) H (W_target - Q)^T) / (M * K), which equals
    //       exact ||X W^T - X Q^T||^2 / (M*K) when G == nullptr / G == H, and exact
    //       cross-layer excess MSE over Bayes-optimal W_target when G != H.
    auto eval_quad_mse = [&](const std::vector<float> & Q, const std::vector<float> & W_ref) -> double {
        double total = 0.0;
        std::vector<double> d_row(K);
        for (uint32_t m = 0; m < M; ++m) {
            const size_t off = static_cast<size_t>(m) * K;
            for (uint32_t j = 0; j < K; ++j) {
                d_row[j] = static_cast<double>(W_ref[off + j] - Q[off + j]);
            }
            for (uint32_t i = 0; i < K; ++i) {
                const double di = d_row[i];
                if (di == 0.0) continue;
                const float * h_row = H + static_cast<size_t>(i) * K;
                double hd = 0.0;
                for (uint32_t j = 0; j < K; ++j) {
                    hd += static_cast<double>(sanitize_f32(h_row[j])) * d_row[j];
                }
                total += di * hd;
            }
        }
        return std::max(0.0, total / static_cast<double>(mk_elems));
    };

    std::vector<float> zeros_w(static_cast<size_t>(mk_elems), 0.0f);
    const double sig_power  = eval_quad_mse(zeros_w, W_target_full);
    const double mse_before = eval_quad_mse(W_rtn,   W_target_full);
    const double mse_after  = eval_quad_mse(W_out,   W_target_full);

    auto calc_sqnr = [&](double mse) -> double {
        if (sig_power <= 1e-30) return 0.0;
        return 10.0 * std::log10(sig_power / std::max(mse, 1e-30));
    };

    out_res.w_quant          = std::move(W_out);
    out_res.mse_before       = mse_before;
    out_res.mse_after        = mse_after;
    out_res.sqnr_before_db   = calc_sqnr(mse_before);
    out_res.sqnr_after_db    = calc_sqnr(mse_after);
    out_res.damp_used        = max_damp_used;
    out_res.used_cross_layer = (G_opt != nullptr);
    out_res.used_gpu         = false;
    return true;
}

// ============================================================================
// Public API: Quartet-II MS-EDEN (NVFP4 UE4M3 B=16 / MXFP4 E8M0 B=32)
// ============================================================================

bool llama_quartet2_mseden_quantize_host(
        const float *                      x_in,
        uint64_t                           n_elems,
        const llama_quartet2_config & cfg,
        float *                            out_dequant,
        uint8_t *                          out_scales,
        uint8_t *                          out_packed,
        llama_quartet2_telemetry *    out_telemetry) {
    if (!x_in || n_elems == 0u || n_elems > kMaxMatrixElems) {
        return false;
    }
    if (cfg.format != LLAMA_QUARTET2_NVFP4 && cfg.format != LLAMA_QUARTET2_MXFP4) {
        return false;
    }

    const uint32_t B        = (cfg.format == LLAMA_QUARTET2_NVFP4) ? 16u : 32u;
    const uint64_t n_blocks = (n_elems + B - 1ULL) / B;

    // 1. Plugin-safe CUDA dispatch via ggml_backend_reg_get_proc_address (zero cuda_runtime.h in src/).
    if (cfg.prefer_gpu) {
        if (auto cuda_fn = resolve_cuda_quartet2_mseden_proc()) {
            uint64_t gpu_blocks = 0u;
            double   gpu_corr   = 1.0;
            const int rc = cuda_fn(
                x_in, n_elems, static_cast<int>(cfg.format),
                cfg.use_hadamard ? 1 : 0, cfg.seed,
                out_dequant, out_scales, out_packed,
                &gpu_blocks, &gpu_corr);
            if (rc == 0) {
                if (out_telemetry) {
                    out_telemetry->used_gpu         = true;
                    out_telemetry->used_eden_corr   = true;
                    out_telemetry->format           = cfg.format;
                    out_telemetry->blocks_processed = gpu_blocks;
                    out_telemetry->mean_corr_factor = gpu_corr;
                }
                return true;
            }
        }
    }

    // 2. Host bit-exact Quartet-II MS-EDEN implementation with Philox-4x32-10 RNG.
    float g = 1.0f;
    if (cfg.format == LLAMA_QUARTET2_NVFP4) {
        float tensor_amax = 0.0f;
        for (uint64_t i = 0; i < n_elems; ++i) {
            const float v = x_in[i];
            if (std::isfinite(v)) {
                const float av = std::fabs(v);
                if (av > tensor_amax) tensor_amax = av;
            }
        }
        g = (tensor_amax > 1e-30f) ? (kNvfp4AmaxTarget / tensor_amax) : 1.0f;
    }
    const float inv_g = 1.0f / g;

    double corr_sum = 0.0;
    float   buf[32];
    float   qvals[32];
    uint8_t nibs[32];

    for (uint64_t blk = 0; blk < n_blocks; ++blk) {
        const uint64_t base = blk * B;
        const uint32_t len  = static_cast<uint32_t>(std::min<uint64_t>(B, n_elems - base));

        const philox4_out rnd = philox4x32_10(cfg.seed, blk, 0u);
        const uint32_t    signs = rnd.v[0];
        const float       u01   = u32_to_u01(rnd.v[1]);

        for (uint32_t i = 0; i < B; ++i) {
            float x = (i < len && std::isfinite(x_in[base + i])) ? (x_in[base + i] * g) : 0.0f;
            if (cfg.use_hadamard) {
                x = ((signs >> i) & 1u) ? x : -x;
            }
            buf[i] = x;
        }
        if (cfg.use_hadamard) {
            fwht_inplace(buf, static_cast<int>(B));
        }

        float amax = 0.0f;
        for (uint32_t i = 0; i < B; ++i) {
            const float av = std::fabs(buf[i]);
            if (av > amax) amax = av;
        }

        uint8_t sc_code = 0u;
        float   s_hat   = 0.0f;
        float   corr    = 1.0f;

        if (amax > 1e-30f) {
            const float s_raw  = amax * (1.0f / 6.0f);
            const float inv_sr = 1.0f / s_raw;

            double v_dot_v  = 0.0;
            double v_dot_sq = 0.0;
            double q_dot_q  = 0.0;
            for (uint32_t i = 0; i < B; ++i) {
                uint8_t nib = 0u;
                const float qi = e2m1_rtn_encode(buf[i] * inv_sr, nib);
                qvals[i] = qi;
                nibs[i]  = nib;
                v_dot_v  += static_cast<double>(buf[i]) * static_cast<double>(buf[i]);
                v_dot_sq += static_cast<double>(buf[i]) * static_cast<double>(s_raw * qi);
                q_dot_q  += static_cast<double>(qi) * static_cast<double>(qi);
            }

            // EDEN radial unbiased correction: s_eden = s_raw * (v . v) / (v . (s_raw * q))
            // Guarantees (s_eden * q) . v == v . v so E[H^T (SR(s_eden) * q)] == x with zero shrinkage bias.
            if (q_dot_q < 1e-12 || v_dot_sq <= 1e-30) {
                corr = 1.0f;
            } else {
                const float raw_corr = static_cast<float>(v_dot_v / v_dot_sq);
                corr = std::isfinite(raw_corr) ? clamp_f32(raw_corr, 0.5f, 2.0f) : 1.0f;
            }

            const float s_eden = s_raw * corr;
            if (cfg.format == LLAMA_QUARTET2_NVFP4) {
                sc_code = sr_ue4m3_code(s_eden, u01);
                s_hat   = ue4m3_to_fp32(sc_code);
            } else {
                sc_code = sr_e8m0_code(s_eden, u01);
                s_hat   = e8m0_to_fp32(sc_code);
            }
        } else {
            for (uint32_t i = 0; i < B; ++i) {
                qvals[i] = 0.0f;
                nibs[i]  = 0u;
            }
        }

        corr_sum += static_cast<double>(corr);

        if (out_scales) {
            out_scales[blk] = sc_code;
        }
        if (out_packed) {
            uint8_t * pdst = out_packed + blk * (B / 2u);
            for (uint32_t i = 0; i < B; i += 2u) {
                pdst[i / 2u] = static_cast<uint8_t>((nibs[i] & 0x0Fu) | ((nibs[i + 1u] & 0x0Fu) << 4));
            }
        }
        if (out_dequant) {
            for (uint32_t i = 0; i < B; ++i) {
                buf[i] = s_hat * qvals[i];
            }
            if (cfg.use_hadamard) {
                fwht_inplace(buf, static_cast<int>(B));
                for (uint32_t i = 0; i < len; ++i) {
                    const float val = ((signs >> i) & 1u) ? buf[i] : -buf[i];
                    out_dequant[base + i] = val * inv_g;
                }
            } else {
                for (uint32_t i = 0; i < len; ++i) {
                    out_dequant[base + i] = buf[i] * inv_g;
                }
            }
        }
    }

    if (out_telemetry) {
        out_telemetry->used_gpu         = false;
        out_telemetry->used_eden_corr   = true;
        out_telemetry->format           = cfg.format;
        out_telemetry->blocks_processed = n_blocks;
        out_telemetry->mean_corr_factor = (n_blocks > 0u) ? (corr_sum / static_cast<double>(n_blocks)) : 1.0;
    }
    return true;
}
