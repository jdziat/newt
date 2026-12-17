#include "../include/llama-turboquant-qjl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr float kSqrtPiOver2 = 1.2533141373155002512f; // sqrt(pi / 2)
constexpr float kSqrt2OverPi = 0.79788456080286535588f; // sqrt(2 / pi)

// Exact N(0, 1) Lloyd-Max centroids and decision boundaries.
static constexpr float kCentroids2[4] = {
    -1.510418f, -0.452780f, 0.452780f, 1.510418f
};
static constexpr float kBoundaries2[3] = {
    -0.981599f, 0.0f, 0.981599f
};

static constexpr float kCentroids3[8] = {
    -2.151946f, -1.343909f, -0.756005f, -0.245094f,
     0.245094f,  0.756005f,  1.343909f,  2.151946f
};
static constexpr float kBoundaries3[7] = {
    -1.747927f, -1.049957f, -0.500550f, 0.0f,
     0.500550f,  1.049957f,  1.747927f
};

inline bool is_power_of_two(int32_t d) {
    return d >= 2 && (d & (d - 1)) == 0;
}

inline bool is_valid_tq_dim(int32_t d) {
    // Packed 3-bit uses 8 values / 3 bytes and 1-bit QJL uses 8 bits / byte -> requires d >= 8, power of 2.
    return d >= 8 && (d & (d - 1)) == 0;
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Generate deterministic +/-1 sign for coordinate `idx` from `seed` (64 signs per splitmix64 call).
inline void apply_deterministic_signs(float * x, int32_t d, uint64_t seed, float scale) {
    int32_t i = 0;
    uint64_t block = 0;
    while (i < d) {
        const uint64_t bits = splitmix64(seed ^ (block * 0x517cc1b727220a95ULL));
        const int32_t n = std::min<int32_t>(64, d - i);
        for (int32_t b = 0; b < n; ++b) {
            const float sgn = ((bits >> b) & 1ULL) ? scale : -scale;
            x[i + b] *= sgn;
        }
        i += n;
        ++block;
    }
}

// In-place unnormalized Fast Walsh-Hadamard Transform (H_d * x).
inline void fwht_butterfly_inplace(float * x, int32_t d) {
    for (int32_t len = 1; len < d; len <<= 1) {
        const int32_t step = len << 1;
        for (int32_t i = 0; i < d; i += step) {
            for (int32_t j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

// Self-contained IEEE-754 FP32 <-> FP16 (round-to-nearest-even, clamps finite overflow to max finite FP16).
inline uint16_t fp32_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));

    const uint16_t sign = (uint16_t) ((bits >> 16) & 0x8000U);
    const uint32_t exp  = (bits >> 23) & 0xFFU;
    const uint32_t mant = bits & 0x007FFFFFU;

    if (exp == 255U) {
        if (mant == 0U) {
            return (uint16_t) (sign | 0x7C00U); // +/-Inf
        }
        return (uint16_t) (sign | 0x7E00U | (uint16_t) (mant >> 13)); // NaN
    }

    const int32_t new_exp = (int32_t) exp - 127 + 15;
    if (new_exp >= 31) {
        // Clamp finite overflow to max finite FP16 (65504.0) to prevent Inf * 0 = NaN in norms.
        return (uint16_t) (sign | 0x7BFFU);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return sign; // Underflow to +/-0
        }
        const uint32_t full_mant = mant | 0x00800000U;
        const uint32_t shift = (uint32_t) (14 - new_exp);
        const uint32_t half_lsb = 1U << (shift - 1U);
        const uint32_t mask = (1U << shift) - 1U;
        const uint32_t rem = full_mant & mask;
        uint32_t res = full_mant >> shift;
        if (rem > half_lsb || (rem == half_lsb && (res & 1U))) {
            ++res;
        }
        return (uint16_t) (sign | (uint16_t) res);
    }

    uint32_t res_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (res_mant & 1U))) {
        ++res_mant;
        if (res_mant == 0x0400U) {
            res_mant = 0;
            if (new_exp + 1 >= 31) {
                return (uint16_t) (sign | 0x7BFFU);
            }
            return (uint16_t) (sign | (uint16_t) ((new_exp + 1) << 10));
        }
    }
    return (uint16_t) (sign | (uint16_t) (new_exp << 10) | (uint16_t) res_mant);
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000U) << 16;
    const uint32_t exp  = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;

    uint32_t bits = 0;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            // Subnormal
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400U) == 0U) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            bits = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void write_u16_le(uint8_t * dst, uint16_t v) {
    dst[0] = (uint8_t) (v & 0xFFU);
    dst[1] = (uint8_t) ((v >> 8) & 0xFFU);
}

inline uint16_t read_u16_le(const uint8_t * src) {
    return (uint16_t) ((uint16_t) src[0] | ((uint16_t) src[1] << 8));
}

inline uint8_t quantize_scalar_2bit(float z) {
    if (z < kBoundaries2[1]) {
        return (z < kBoundaries2[0]) ? 0U : 1U;
    }
    return (z < kBoundaries2[2]) ? 2U : 3U;
}

inline uint8_t quantize_scalar_3bit(float z) {
    if (z < kBoundaries3[3]) {
        if (z < kBoundaries3[1]) {
            return (z < kBoundaries3[0]) ? 0U : 1U;
        }
        return (z < kBoundaries3[2]) ? 2U : 3U;
    }
    if (z < kBoundaries3[5]) {
        return (z < kBoundaries3[4]) ? 4U : 5U;
    }
    return (z < kBoundaries3[6]) ? 6U : 7U;
}

// Scratch buffer avoiding heap allocation for head_dim <= 512.
struct float_scratch {
    float              stack[512];
    std::vector<float> heap;
    float            * ptr = nullptr;

    explicit float_scratch(int32_t n) {
        if (n <= 512) {
            ptr = stack;
        } else {
            heap.resize((size_t) n);
            ptr = heap.data();
        }
    }
};

} // namespace

// -------------------------------------------------------------------------------------------------
// C API Implementation
// -------------------------------------------------------------------------------------------------

uint64_t llama_tq_head_seed(
        uint64_t base_seed,
        int32_t  layer,
        int32_t  kv_head,
        bool     is_jl,
        bool     is_value) {
    uint64_t h = splitmix64(base_seed);
    h ^= splitmix64((uint64_t) (uint32_t) layer * 0x9e3779b97f4a7c15ULL + 0x100000001b3ULL);
    h ^= splitmix64((uint64_t) (uint32_t) kv_head * 0xbf58476d1ce4e5b9ULL + 0x517cc1b727220a95ULL);
    if (is_jl) {
        h ^= 0xd6e8feb86659fd93ULL;
    }
    if (is_value) {
        h ^= 0xa5a3564e27f8862dULL;
    }
    return splitmix64(h);
}

bool llama_tq_fwht_rotate(float * x, int32_t d, uint64_t seed) {
    if (x == nullptr || !is_power_of_two(d)) {
        return false;
    }
    apply_deterministic_signs(x, d, seed, 1.0f);
    fwht_butterfly_inplace(x, d);
    const float inv_sqrt_d = 1.0f / std::sqrt((float) d);
    for (int32_t i = 0; i < d; ++i) {
        x[i] *= inv_sqrt_d;
    }
    return true;
}

bool llama_tq_fwht_unrotate(float * x, int32_t d, uint64_t seed) {
    if (x == nullptr || !is_power_of_two(d)) {
        return false;
    }
    fwht_butterfly_inplace(x, d);
    const float inv_sqrt_d = 1.0f / std::sqrt((float) d);
    apply_deterministic_signs(x, d, seed, inv_sqrt_d);
    return true;
}

bool llama_tq_jl_project(float * x, int32_t d, uint64_t jl_seed) {
    if (x == nullptr || !is_power_of_two(d)) {
        return false;
    }
    apply_deterministic_signs(x, d, jl_seed, 1.0f);
    fwht_butterfly_inplace(x, d);
    return true;
}

bool llama_tq_jl_adjoint(float * x, int32_t d, uint64_t jl_seed) {
    if (x == nullptr || !is_power_of_two(d)) {
        return false;
    }
    fwht_butterfly_inplace(x, d);
    apply_deterministic_signs(x, d, jl_seed, 1.0f);
    return true;
}

bool llama_tq_qjl_prepare_query(
        const float * q,
        float       * q_rot_out,
        float       * q_jl_out,
        int32_t       d,
        uint64_t      rot_seed,
        uint64_t      jl_seed) {
    if (q == nullptr || q_rot_out == nullptr || !is_power_of_two(d)) {
        return false;
    }
    std::memcpy(q_rot_out, q, (size_t) d * sizeof(float));
    if (!llama_tq_fwht_rotate(q_rot_out, d, rot_seed)) {
        return false;
    }
    if (q_jl_out != nullptr) {
        std::memcpy(q_jl_out, q_rot_out, (size_t) d * sizeof(float));
        if (!llama_tq_jl_project(q_jl_out, d, jl_seed)) {
            return false;
        }
    }
    return true;
}

size_t llama_tq_qjl_vec_bytes(int32_t d, int32_t bits, bool with_qjl) {
    if (!is_valid_tq_dim(d) || (bits != 2 && bits != 3)) {
        return 0;
    }
    const size_t idx_bytes  = (bits == 2) ? ((size_t) d / 4U) : (((size_t) d * 3U) / 8U);
    const size_t qjl_bytes  = with_qjl ? ((size_t) d / 8U) : 0U;
    const size_t meta_bytes = with_qjl ? 4U : 2U; // FP16 norm_x (+ FP16 norm_r when with_qjl)
    return meta_bytes + idx_bytes + qjl_bytes;
}

const float * llama_tq_lloyd_max_centroids(int32_t bits) {
    if (bits == 2) {
        return kCentroids2;
    }
    if (bits == 3) {
        return kCentroids3;
    }
    return nullptr;
}

bool llama_tq_qjl_quantize(
        const float * x,
        int32_t       d,
        int32_t       bits,
        bool          with_qjl,
        uint64_t      rot_seed,
        uint64_t      jl_seed,
        uint8_t     * dst,
        size_t        dst_bytes) {
    if (x == nullptr || dst == nullptr) {
        return false;
    }
    const size_t req_bytes = llama_tq_qjl_vec_bytes(d, bits, with_qjl);
    if (req_bytes == 0 || dst_bytes < req_bytes) {
        return false;
    }

    double norm_sq = 0.0;
    for (int32_t i = 0; i < d; ++i) {
        norm_sq += (double) x[i] * (double) x[i];
    }
    const float norm_x = (float) std::sqrt(norm_sq);

    if (norm_x <= 0.0f || !std::isfinite(norm_x)) {
        std::memset(dst, 0, req_bytes);
        return true;
    }

    float_scratch u_buf(d);
    std::memcpy(u_buf.ptr, x, (size_t) d * sizeof(float));
    if (!llama_tq_fwht_rotate(u_buf.ptr, d, rot_seed)) {
        return false;
    }

    const float inv_norm = 1.0f / norm_x;
    for (int32_t i = 0; i < d; ++i) {
        u_buf.ptr[i] *= inv_norm;
    }

    const float sqrt_d     = std::sqrt((float) d);
    const float inv_sqrt_d = 1.0f / sqrt_d;

    write_u16_le(dst, fp32_to_fp16(norm_x));
    const size_t idx_offset = with_qjl ? 4U : 2U;
    uint8_t * idx_dst = dst + idx_offset;

    float_scratch r_buf(with_qjl ? d : 1);
    double r_norm_sq = 0.0;

    if (bits == 2) {
        for (int32_t i = 0; i < d; i += 4) {
            uint8_t packed = 0;
            for (int32_t k = 0; k < 4; ++k) {
                const float u_val = u_buf.ptr[i + k];
                const uint8_t q_idx = quantize_scalar_2bit(u_val * sqrt_d);
                packed |= (uint8_t) (q_idx << (k * 2));
                if (with_qjl) {
                    const float u_hat = kCentroids2[q_idx] * inv_sqrt_d;
                    const float rv = u_val - u_hat;
                    r_buf.ptr[i + k] = rv;
                    r_norm_sq += (double) rv * (double) rv;
                }
            }
            idx_dst[i / 4] = packed;
        }
    } else {
        // 3-bit packing: 8 values -> 3 bytes (24 bits little-endian)
        uint8_t * out_p = idx_dst;
        for (int32_t i = 0; i < d; i += 8) {
            uint32_t w = 0;
            for (int32_t k = 0; k < 8; ++k) {
                const float u_val = u_buf.ptr[i + k];
                const uint8_t q_idx = quantize_scalar_3bit(u_val * sqrt_d);
                w |= ((uint32_t) q_idx << (k * 3));
                if (with_qjl) {
                    const float u_hat = kCentroids3[q_idx] * inv_sqrt_d;
                    const float rv = u_val - u_hat;
                    r_buf.ptr[i + k] = rv;
                    r_norm_sq += (double) rv * (double) rv;
                }
            }
            out_p[0] = (uint8_t) (w & 0xFFU);
            out_p[1] = (uint8_t) ((w >> 8) & 0xFFU);
            out_p[2] = (uint8_t) ((w >> 16) & 0xFFU);
            out_p += 3;
        }
    }

    if (with_qjl) {
        const float norm_r = (float) std::sqrt(r_norm_sq);
        write_u16_le(dst + 2U, fp32_to_fp16(norm_r));

        const size_t idx_bytes = (bits == 2) ? ((size_t) d / 4U) : (((size_t) d * 3U) / 8U);
        uint8_t * qjl_dst = dst + 4U + idx_bytes;

        if (norm_r <= 0.0f || !std::isfinite(norm_r)) {
            std::memset(qjl_dst, 0, (size_t) d / 8U);
        } else {
            if (!llama_tq_jl_project(r_buf.ptr, d, jl_seed)) {
                return false;
            }
            for (int32_t i = 0; i < d; i += 8) {
                uint8_t s_byte = 0;
                for (int32_t k = 0; k < 8; ++k) {
                    if (r_buf.ptr[i + k] >= 0.0f) {
                        s_byte |= (uint8_t) (1U << k);
                    }
                }
                qjl_dst[i / 8] = s_byte;
            }
        }
    }

    return true;
}

float llama_tq_qjl_dot(
        const float   * q_rot,
        const float   * q_jl,
        const uint8_t * packed_k,
        int32_t         d,
        int32_t         bits,
        bool            with_qjl) {
    if (q_rot == nullptr || packed_k == nullptr || !is_valid_tq_dim(d) || (bits != 2 && bits != 3)) {
        return 0.0f;
    }

    const float norm_x = fp16_to_fp32(read_u16_le(packed_k));
    if (norm_x == 0.0f) {
        return 0.0f;
    }

    const float inv_sqrt_d = 1.0f / std::sqrt((float) d);
    const size_t idx_offset = with_qjl ? 4U : 2U;
    const uint8_t * idx_src = packed_k + idx_offset;

    float mse_dot = 0.0f;
    if (bits == 2) {
        for (int32_t i = 0; i < d; i += 4) {
            const uint8_t p = idx_src[i / 4];
            mse_dot += q_rot[i + 0] * kCentroids2[(p >> 0) & 3U]
                     + q_rot[i + 1] * kCentroids2[(p >> 2) & 3U]
                     + q_rot[i + 2] * kCentroids2[(p >> 4) & 3U]
                     + q_rot[i + 3] * kCentroids2[(p >> 6) & 3U];
        }
    } else {
        const uint8_t * in_p = idx_src;
        for (int32_t i = 0; i < d; i += 8) {
            const uint32_t w = (uint32_t) in_p[0]
                             | ((uint32_t) in_p[1] << 8)
                             | ((uint32_t) in_p[2] << 16);
            in_p += 3;
            mse_dot += q_rot[i + 0] * kCentroids3[(w >>  0) & 7U]
                     + q_rot[i + 1] * kCentroids3[(w >>  3) & 7U]
                     + q_rot[i + 2] * kCentroids3[(w >>  6) & 7U]
                     + q_rot[i + 3] * kCentroids3[(w >>  9) & 7U]
                     + q_rot[i + 4] * kCentroids3[(w >> 12) & 7U]
                     + q_rot[i + 5] * kCentroids3[(w >> 15) & 7U]
                     + q_rot[i + 6] * kCentroids3[(w >> 18) & 7U]
                     + q_rot[i + 7] * kCentroids3[(w >> 21) & 7U];
        }
    }

    float result = norm_x * inv_sqrt_d * mse_dot;

    if (with_qjl && q_jl != nullptr) {
        const float norm_r = fp16_to_fp32(read_u16_le(packed_k + 2U));
        if (norm_r > 0.0f) {
            const size_t idx_bytes = (bits == 2) ? ((size_t) d / 4U) : (((size_t) d * 3U) / 8U);
            const uint8_t * qjl_src = packed_k + 4U + idx_bytes;

            float qjl_sum = 0.0f;
            for (int32_t i = 0; i < d; i += 8) {
                const uint8_t s_byte = qjl_src[i / 8];
                for (int32_t k = 0; k < 8; ++k) {
                    const float sgn = ((s_byte >> k) & 1U) ? 1.0f : -1.0f;
                    qjl_sum += q_jl[i + k] * sgn;
                }
            }
            result += norm_x * norm_r * (kSqrtPiOver2 / (float) d) * qjl_sum;
        }
    }

    return result;
}

bool llama_tq_qjl_score_batch(
        const float   * q,
        const uint8_t * packed_keys,
        int32_t         n_kv,
        int32_t         d,
        int32_t         bits,
        bool            with_qjl,
        uint64_t        rot_seed,
        uint64_t        jl_seed,
        float           scale,
        float         * scores_out) {
    if (q == nullptr || scores_out == nullptr || n_kv < 0) {
        return false;
    }
    const size_t stride = llama_tq_qjl_vec_bytes(d, bits, with_qjl);
    if (stride == 0) {
        return false;
    }
    if (n_kv == 0) {
        return true;
    }
    if (packed_keys == nullptr) {
        return false;
    }

    float_scratch q_rot(d);
    float_scratch q_jl(with_qjl ? d : 1);
    if (!llama_tq_qjl_prepare_query(q, q_rot.ptr, with_qjl ? q_jl.ptr : nullptr, d, rot_seed, jl_seed)) {
        return false;
    }

    const float * q_jl_ptr = with_qjl ? q_jl.ptr : nullptr;
    for (int32_t j = 0; j < n_kv; ++j) {
        const uint8_t * k_ptr = packed_keys + (size_t) j * stride;
        scores_out[j] = scale * llama_tq_qjl_dot(q_rot.ptr, q_jl_ptr, k_ptr, d, bits, with_qjl);
    }
    return true;
}

bool llama_tq_qjl_dequant_v(
        const uint8_t * packed_v,
        int32_t         d,
        int32_t         bits,
        bool            with_qjl,
        uint64_t        rot_seed,
        uint64_t        jl_seed,
        float         * v_out) {
    if (packed_v == nullptr || v_out == nullptr || !is_valid_tq_dim(d) || (bits != 2 && bits != 3)) {
        return false;
    }

    const float norm_x = fp16_to_fp32(read_u16_le(packed_v));
    if (norm_x == 0.0f) {
        std::memset(v_out, 0, (size_t) d * sizeof(float));
        return true;
    }

    const float inv_sqrt_d = 1.0f / std::sqrt((float) d);
    const float u_scale    = norm_x * inv_sqrt_d;
    const size_t idx_offset = with_qjl ? 4U : 2U;
    const uint8_t * idx_src = packed_v + idx_offset;

    if (bits == 2) {
        for (int32_t i = 0; i < d; i += 4) {
            const uint8_t p = idx_src[i / 4];
            v_out[i + 0] = u_scale * kCentroids2[(p >> 0) & 3U];
            v_out[i + 1] = u_scale * kCentroids2[(p >> 2) & 3U];
            v_out[i + 2] = u_scale * kCentroids2[(p >> 4) & 3U];
            v_out[i + 3] = u_scale * kCentroids2[(p >> 6) & 3U];
        }
    } else {
        const uint8_t * in_p = idx_src;
        for (int32_t i = 0; i < d; i += 8) {
            const uint32_t w = (uint32_t) in_p[0]
                             | ((uint32_t) in_p[1] << 8)
                             | ((uint32_t) in_p[2] << 16);
            in_p += 3;
            v_out[i + 0] = u_scale * kCentroids3[(w >>  0) & 7U];
            v_out[i + 1] = u_scale * kCentroids3[(w >>  3) & 7U];
            v_out[i + 2] = u_scale * kCentroids3[(w >>  6) & 7U];
            v_out[i + 3] = u_scale * kCentroids3[(w >>  9) & 7U];
            v_out[i + 4] = u_scale * kCentroids3[(w >> 12) & 7U];
            v_out[i + 5] = u_scale * kCentroids3[(w >> 15) & 7U];
            v_out[i + 6] = u_scale * kCentroids3[(w >> 18) & 7U];
            v_out[i + 7] = u_scale * kCentroids3[(w >> 21) & 7U];
        }
    }

    if (with_qjl) {
        const float norm_r = fp16_to_fp32(read_u16_le(packed_v + 2U));
        if (norm_r > 0.0f) {
            const size_t idx_bytes = (bits == 2) ? ((size_t) d / 4U) : (((size_t) d * 3U) / 8U);
            const uint8_t * qjl_src = packed_v + 4U + idx_bytes;

            float_scratch s_buf(d);
            for (int32_t i = 0; i < d; i += 8) {
                const uint8_t s_byte = qjl_src[i / 8];
                for (int32_t k = 0; k < 8; ++k) {
                    s_buf.ptr[i + k] = ((s_byte >> k) & 1U) ? 1.0f : -1.0f;
                }
            }
            if (!llama_tq_jl_adjoint(s_buf.ptr, d, jl_seed)) {
                return false;
            }
            // MMSE-optimal linear shrinkage for 1-bit QJL value reconstruction:
            // c* = E[<r, u>] / E[||u||^2] = sqrt(2/pi) / d (whereas K dot products use unbiased sqrt(pi/2) / d).
            const float r_scale = norm_x * norm_r * (kSqrt2OverPi / (float) d);
            for (int32_t i = 0; i < d; ++i) {
                v_out[i] += r_scale * s_buf.ptr[i];
            }
        }
    }

    return llama_tq_fwht_unrotate(v_out, d, rot_seed);
}

bool llama_tq_qjl_weighted_sum_v(
        const float   * weights,
        const uint8_t * packed_vals,
        int32_t         n_kv,
        int32_t         d,
        int32_t         bits,
        bool            with_qjl,
        uint64_t        rot_seed,
        uint64_t        jl_seed,
        float         * out_v) {
    if (out_v == nullptr || n_kv < 0) {
        return false;
    }
    const size_t stride = llama_tq_qjl_vec_bytes(d, bits, with_qjl);
    if (stride == 0) {
        return false;
    }
    std::memset(out_v, 0, (size_t) d * sizeof(float));
    if (n_kv == 0) {
        return true;
    }
    if (weights == nullptr || packed_vals == nullptr) {
        return false;
    }

    const float inv_sqrt_d  = 1.0f / std::sqrt((float) d);
    const size_t idx_offset = with_qjl ? 4U : 2U;
    const size_t idx_bytes  = (bits == 2) ? ((size_t) d / 4U) : (((size_t) d * 3U) / 8U);

    float_scratch acc_s(with_qjl ? d : 1);
    bool any_qjl = false;
    if (with_qjl) {
        std::memset(acc_s.ptr, 0, (size_t) d * sizeof(float));
    }

    for (int32_t j = 0; j < n_kv; ++j) {
        const float wj = weights[j];
        if (wj == 0.0f) {
            continue;
        }
        const uint8_t * pv = packed_vals + (size_t) j * stride;
        const float norm_x = fp16_to_fp32(read_u16_le(pv));
        if (norm_x == 0.0f) {
            continue;
        }

        const float u_coeff = wj * norm_x * inv_sqrt_d;
        const uint8_t * idx_src = pv + idx_offset;

        if (bits == 2) {
            for (int32_t i = 0; i < d; i += 4) {
                const uint8_t p = idx_src[i / 4];
                out_v[i + 0] += u_coeff * kCentroids2[(p >> 0) & 3U];
                out_v[i + 1] += u_coeff * kCentroids2[(p >> 2) & 3U];
                out_v[i + 2] += u_coeff * kCentroids2[(p >> 4) & 3U];
                out_v[i + 3] += u_coeff * kCentroids2[(p >> 6) & 3U];
            }
        } else {
            const uint8_t * in_p = idx_src;
            for (int32_t i = 0; i < d; i += 8) {
                const uint32_t w = (uint32_t) in_p[0]
                                 | ((uint32_t) in_p[1] << 8)
                                 | ((uint32_t) in_p[2] << 16);
                in_p += 3;
                out_v[i + 0] += u_coeff * kCentroids3[(w >>  0) & 7U];
                out_v[i + 1] += u_coeff * kCentroids3[(w >>  3) & 7U];
                out_v[i + 2] += u_coeff * kCentroids3[(w >>  6) & 7U];
                out_v[i + 3] += u_coeff * kCentroids3[(w >>  9) & 7U];
                out_v[i + 4] += u_coeff * kCentroids3[(w >> 12) & 7U];
                out_v[i + 5] += u_coeff * kCentroids3[(w >> 15) & 7U];
                out_v[i + 6] += u_coeff * kCentroids3[(w >> 18) & 7U];
                out_v[i + 7] += u_coeff * kCentroids3[(w >> 21) & 7U];
            }
        }

        if (with_qjl) {
            const float norm_r = fp16_to_fp32(read_u16_le(pv + 2U));
            if (norm_r > 0.0f) {
                any_qjl = true;
                const float r_coeff = wj * norm_x * norm_r;
                const uint8_t * qjl_src = pv + 4U + idx_bytes;
                for (int32_t i = 0; i < d; i += 8) {
                    const uint8_t s_byte = qjl_src[i / 8];
                    for (int32_t k = 0; k < 8; ++k) {
                        acc_s.ptr[i + k] += ((s_byte >> k) & 1U) ? r_coeff : -r_coeff;
                    }
                }
            }
        }
    }

    if (with_qjl && any_qjl) {
        if (!llama_tq_jl_adjoint(acc_s.ptr, d, jl_seed)) {
            return false;
        }
        // MMSE-optimal linear shrinkage sqrt(2/pi)/d for value vector reconstruction.
        const float qjl_scale = kSqrt2OverPi / (float) d;
        for (int32_t i = 0; i < d; ++i) {
            out_v[i] += qjl_scale * acc_s.ptr[i];
        }
    }

    return llama_tq_fwht_unrotate(out_v, d, rot_seed);
}

// -------------------------------------------------------------------------------------------------
// C++ Wrapper: `llama_turboquant_kv_cache`
// -------------------------------------------------------------------------------------------------

llama_turboquant_kv_cache::llama_turboquant_kv_cache(const llama_tq_kv_config & cfg)
    : cfg_(cfg) {
    k_stride_ = llama_tq_qjl_vec_bytes(cfg_.head_dim, cfg_.k_bits, cfg_.k_use_qjl);
    v_stride_ = llama_tq_qjl_vec_bytes(cfg_.head_dim, cfg_.v_bits, cfg_.v_use_qjl);
    if (cfg_.n_layers > 0 && cfg_.n_heads_kv > 0 && k_stride_ > 0 && v_stride_ > 0) {
        heads_.resize((size_t) cfg_.n_layers * (size_t) cfg_.n_heads_kv);
        valid_ = true;
    }
}

const llama_turboquant_kv_cache::head_storage *
llama_turboquant_kv_cache::get_head(int32_t layer, int32_t kv_head) const {
    if (!valid_ || layer < 0 || layer >= cfg_.n_layers || kv_head < 0 || kv_head >= cfg_.n_heads_kv) {
        return nullptr;
    }
    return &heads_[(size_t) layer * (size_t) cfg_.n_heads_kv + (size_t) kv_head];
}

llama_turboquant_kv_cache::head_storage *
llama_turboquant_kv_cache::get_head_mut(int32_t layer, int32_t kv_head) {
    if (!valid_ || layer < 0 || layer >= cfg_.n_layers || kv_head < 0 || kv_head >= cfg_.n_heads_kv) {
        return nullptr;
    }
    return &heads_[(size_t) layer * (size_t) cfg_.n_heads_kv + (size_t) kv_head];
}

void llama_turboquant_kv_cache::clear() {
    for (auto & h : heads_) {
        h.k_data.clear();
        h.v_data.clear();
        h.n_tokens = 0;
    }
}

void llama_turboquant_kv_cache::clear_layer(int32_t layer) {
    if (!valid_ || layer < 0 || layer >= cfg_.n_layers) {
        return;
    }
    for (int32_t hh = 0; hh < cfg_.n_heads_kv; ++hh) {
        auto & h = heads_[(size_t) layer * (size_t) cfg_.n_heads_kv + (size_t) hh];
        h.k_data.clear();
        h.v_data.clear();
        h.n_tokens = 0;
    }
}

void llama_turboquant_kv_cache::reserve(int32_t n_tokens) {
    if (!valid_ || n_tokens <= 0) {
        return;
    }
    for (auto & h : heads_) {
        h.k_data.reserve((size_t) n_tokens * k_stride_);
        h.v_data.reserve((size_t) n_tokens * v_stride_);
    }
}

bool llama_turboquant_kv_cache::append(
        int32_t       layer,
        int32_t       kv_head,
        const float * k_vec,
        const float * v_vec) {
    head_storage * h = get_head_mut(layer, kv_head);
    if (h == nullptr || k_vec == nullptr || v_vec == nullptr) {
        return false;
    }

    const size_t old_k_size = h->k_data.size();
    const size_t old_v_size = h->v_data.size();
    h->k_data.resize(old_k_size + k_stride_);
    h->v_data.resize(old_v_size + v_stride_);

    const uint64_t k_rot = llama_tq_head_seed(cfg_.base_seed, layer, kv_head, false, false);
    const uint64_t k_jl  = llama_tq_head_seed(cfg_.base_seed, layer, kv_head, true,  false);
    const uint64_t v_rot = llama_tq_head_seed(cfg_.base_seed, layer, kv_head, false, true);
    const uint64_t v_jl  = llama_tq_head_seed(cfg_.base_seed, layer, kv_head, true,  true);

    const bool ok_k = llama_tq_qjl_quantize(
        k_vec, cfg_.head_dim, cfg_.k_bits, cfg_.k_use_qjl,
        k_rot, k_jl, h->k_data.data() + old_k_size, k_stride_);
    const bool ok_v = llama_tq_qjl_quantize(
        v_vec, cfg_.head_dim, cfg_.v_bits, cfg_.v_use_qjl,
        v_rot, v_jl, h->v_data.data() + old_v_size, v_stride_);

    if (!ok_k || !ok_v) {
        h->k_data.resize(old_k_size);
        h->v_data.resize(old_v_size);
        return false;
    }

    ++h->n_tokens;
    return true;
}

int32_t llama_turboquant_kv_cache::seq_len(int32_t layer, int32_t kv_head) const {
    const head_storage * h = get_head(layer, kv_head);
    return (h != nullptr) ? h->n_tokens : 0;
}

bool llama_turboquant_kv_cache::score(
        int32_t       layer,
        int32_t       kv_head,
        const float * q_vec,
        float         scale,
        float       * scores_out,
        int32_t       max_tokens) const {
    const head_storage * h = get_head(layer, kv_head);
    if (h == nullptr || q_vec == nullptr || scores_out == nullptr) {
        return false;
    }
    const int32_t n = (max_tokens < 0 || max_tokens > h->n_tokens) ? h->n_tokens : max_tokens;
    const uint64_t k_rot = llama_tq_head_seed(cfg_.base_seed, layer, kv_head, false, false);
    const uint64_t k_jl  = llama_tq_head_seed(cfg_.base_seed, layer, kv_head, true,  false);

    return llama_tq_qjl_score_batch(
        q_vec, h->k_data.data(), n, cfg_.head_dim, cfg_.k_bits, cfg_.k_use_qjl,
        k_rot, k_jl, scale, scores_out);
}

bool llama_turboquant_kv_cache::aggregate_v(
        int32_t       layer,
        int32_t       kv_head,
        const float * attn_weights,
        int32_t       n_tokens,
        float       * out_v) const {
    const head_storage * h = get_head(layer, kv_head);
    if (h == nullptr || out_v == nullptr || n_tokens < 0 || n_tokens > h->n_tokens) {
        return false;
    }
    const uint64_t v_rot = llama_tq_head_seed(cfg_.base_seed, layer, kv_head, false, true);
    const uint64_t v_jl  = llama_tq_head_seed(cfg_.base_seed, layer, kv_head, true,  true);

    return llama_tq_qjl_weighted_sum_v(
        attn_weights, h->v_data.data(), n_tokens, cfg_.head_dim, cfg_.v_bits, cfg_.v_use_qjl,
        v_rot, v_jl, out_v);
}

bool llama_turboquant_kv_cache::attend(
        int32_t       layer,
        int32_t       kv_head,
        const float * q_vec,
        float         scale,
        float       * out_v,
        const float * optional_mask) const {
    const head_storage * h = get_head(layer, kv_head);
    if (h == nullptr || q_vec == nullptr || out_v == nullptr) {
        return false;
    }
    const int32_t n = h->n_tokens;
    if (n == 0) {
        std::memset(out_v, 0, (size_t) cfg_.head_dim * sizeof(float));
        return true;
    }

    std::vector<float> scores((size_t) n);
    if (!score(layer, kv_head, q_vec, scale, scores.data(), n)) {
        return false;
    }

    float max_score = -std::numeric_limits<float>::infinity();
    for (int32_t j = 0; j < n; ++j) {
        if (optional_mask != nullptr) {
            scores[(size_t) j] += optional_mask[j];
        }
        if (scores[(size_t) j] > max_score) {
            max_score = scores[(size_t) j];
        }
    }

    if (!std::isfinite(max_score)) {
        std::memset(out_v, 0, (size_t) cfg_.head_dim * sizeof(float));
        return true;
    }

    double sum_exp = 0.0;
    for (int32_t j = 0; j < n; ++j) {
        const float s = scores[(size_t) j];
        if (!std::isfinite(s)) {
            scores[(size_t) j] = 0.0f;
        } else {
            const float e = std::exp(s - max_score);
            scores[(size_t) j] = e;
            sum_exp += (double) e;
        }
    }

    if (sum_exp <= 0.0) {
        std::memset(out_v, 0, (size_t) cfg_.head_dim * sizeof(float));
        return true;
    }

    const float inv_sum = (float) (1.0 / sum_exp);
    for (int32_t j = 0; j < n; ++j) {
        scores[(size_t) j] *= inv_sum;
    }

    return aggregate_v(layer, kv_head, scores.data(), n, out_v);
}

bool llama_turboquant_kv_cache::dequant_v(
        int32_t layer,
        int32_t kv_head,
        int32_t token_pos,
        float * out_v) const {
    const head_storage * h = get_head(layer, kv_head);
    if (h == nullptr || out_v == nullptr || token_pos < 0 || token_pos >= h->n_tokens) {
        return false;
    }
    const uint64_t v_rot = llama_tq_head_seed(cfg_.base_seed, layer, kv_head, false, true);
    const uint64_t v_jl  = llama_tq_head_seed(cfg_.base_seed, layer, kv_head, true,  true);
    return llama_tq_qjl_dequant_v(
        h->v_data.data() + (size_t) token_pos * v_stride_,
        cfg_.head_dim, cfg_.v_bits, cfg_.v_use_qjl, v_rot, v_jl, out_v);
}

size_t llama_turboquant_kv_cache::memory_bytes() const {
    size_t total = 0;
    for (const auto & h : heads_) {
        total += (size_t) h.n_tokens * (k_stride_ + v_stride_);
    }
    return total;
}

size_t llama_turboquant_kv_cache::fp16_equivalent_bytes() const {
    if (!valid_) {
        return 0;
    }
    size_t total_tokens = 0;
    for (const auto & h : heads_) {
        total_tokens += (size_t) h.n_tokens;
    }
    // FP16 K + FP16 V = 2 vectors * head_dim * 2 bytes
    return total_tokens * (size_t) cfg_.head_dim * 4U;
}

double llama_turboquant_kv_cache::compression_ratio_vs_fp16() const {
    const size_t compressed = memory_bytes();
    if (compressed == 0) {
        return 0.0;
    }
    return (double) fp16_equivalent_bytes() / (double) compressed;
}
