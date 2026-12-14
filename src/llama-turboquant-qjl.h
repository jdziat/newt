#pragma once

// Complete TurboQuant (ICLR 2026: PolarQuant + 1-Bit QJL Residual Unbiased Inner-Product Correction).
//
// Two-stage vector quantization for ultra-low-bit KV caches (~2.7–3.5 bpw, 5x–6x compression vs FP16):
//   Stage 1 (PolarQuant):
//     Applies a fast O(d log d) randomized orthogonal Walsh-Hadamard rotation S_1 = H_norm D_1
//     to eliminate channel outliers and Gaussianize coordinates on the unit sphere, then applies
//     optimal Lloyd-Max scalar quantization for N(0, 1) at b in {2, 3} bits with a single FP16 L2 norm R.
//
//   Stage 2 (1-Bit QJL Residual Correction):
//     Computes the Stage-1 residual r = x - x_hat_PQ, stores its FP16 norm gamma = ||r||_2, and
//     encodes a 1-bit Johnson-Lindenstrauss sign sketch z = sign(S_2 r) in {-1, +1}^d (d/8 bytes,
//     1.0 bit/channel, zero per-block scales), where S_2 = H_unnorm D_2b H_norm D_2a satisfies
//     S_2^T S_2 = d I_d and Gaussianizes arbitrary (including sparse) residuals in O(d log d).
//
//   Exact Unbiased Inner-Product Estimator:
//     <q, k>_hat = <q, k_hat_PQ> + c_d * (gamma / d) * <S_2 q, z>
//   where c_d = sqrt(pi / d) * Gamma((d + 1) / 2) / Gamma(d / 2) -> sqrt(pi / 2) as d -> inf.
//   Using orthogonality of S_1, queries are pre-transformed once per token:
//     q_1 = (1 / sqrt(d)) S_1 q,    q_2 = (c_d / d) S_2 q
//   yielding O(d) inner-product evaluation per cached key with zero per-key inverse FWHTs:
//     <q, k>_hat = R * <q_1, y_hat> + gamma * <q_2, z>
//   and E[<q, k>_hat] = <q, k> identically.

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

static constexpr double LLAMA_TQ_PI = 3.14159265358979323846;

// Optimal Lloyd-Max centroids and decision thresholds for standard Gaussian N(0, 1).
// b = 2 (4 levels): distortion D_2 = 0.1175 (SNR = 9.30 dB)
static constexpr float LLAMA_TQ_LM2_CENTROIDS[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};
static constexpr float LLAMA_TQ_LM2_THRESHOLDS[3] = {
    -0.9815988f, 0.0f, 0.9815988f
};

// b = 3 (8 levels): distortion D_3 = 0.03454 (SNR = 14.62 dB)
static constexpr float LLAMA_TQ_LM3_CENTROIDS[8] = {
    -2.1519457f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519457f
};
static constexpr float LLAMA_TQ_LM3_THRESHOLDS[7] = {
    -1.7479275f, -1.0499573f, -0.5005497f, 0.0f,
     0.5005497f,  1.0499573f,  1.7479275f
};

static inline uint64_t llama_tq_splitmix64(uint64_t & state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline int32_t llama_tq_next_pow2(int32_t n) {
    int32_t p = 8; // minimum 8 guarantees exact byte alignment for 1/2/3-bit packing
    while (p < n) {
        p <<= 1;
    }
    return p;
}

// Exact finite-dimensional orthogonal JL unbiasedness constant:
//   c_d = sqrt(pi / d) * Gamma((d + 1) / 2) / Gamma(d / 2)
// Satisfies E[(c_d / d) * <S_2 q, sign(S_2 r)> * ||r||_2] = <q, r> exactly for all finite d,
// and converges asymptotically to sqrt(pi / 2) = 1.253314137... as d -> infinity.
static inline float llama_tq_qjl_unbiased_factor(int32_t d_pad) {
    const double d = (double) d_pad;
    const double ratio = std::exp(std::lgamma(0.5 * (d + 1.0)) - std::lgamma(0.5 * d));
    return (float) (std::sqrt(LLAMA_TQ_PI / d) * ratio);
}

// In-place unnormalized Fast Walsh-Hadamard Transform (H_unnorm, power-of-2 length n).
// Self-inverse up to scaling by 1/n: (H_unnorm)^2 = n * I_n.
static inline void llama_tq_fwht_inplace(float * x, int32_t n) {
    for (int32_t s = 1; s < n; s <<= 1) {
        const int32_t step = s << 1;
        for (int32_t i = 0; i < n; i += step) {
            for (int32_t j = 0; j < s; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + s];
                x[i + j]     = a + b;
                x[i + j + s] = a - b;
            }
        }
    }
}

static inline uint8_t llama_tq_lloyd_max_quantize(float y, int32_t pq_bits) {
    if (pq_bits == 2) {
        if (y < LLAMA_TQ_LM2_THRESHOLDS[1]) {
            return (y < LLAMA_TQ_LM2_THRESHOLDS[0]) ? 0 : 1;
        }
        return (y < LLAMA_TQ_LM2_THRESHOLDS[2]) ? 2 : 3;
    }
    // pq_bits == 3 (binary search on 7 sorted thresholds)
    if (y < LLAMA_TQ_LM3_THRESHOLDS[3]) {
        if (y < LLAMA_TQ_LM3_THRESHOLDS[1]) {
            return (y < LLAMA_TQ_LM3_THRESHOLDS[0]) ? 0 : 1;
        }
        return (y < LLAMA_TQ_LM3_THRESHOLDS[2]) ? 2 : 3;
    }
    if (y < LLAMA_TQ_LM3_THRESHOLDS[5]) {
        return (y < LLAMA_TQ_LM3_THRESHOLDS[4]) ? 4 : 5;
    }
    return (y < LLAMA_TQ_LM3_THRESHOLDS[6]) ? 6 : 7;
}

static inline const float * llama_tq_lloyd_max_centroids(int32_t pq_bits) {
    return (pq_bits == 2) ? LLAMA_TQ_LM2_CENTROIDS : LLAMA_TQ_LM3_CENTROIDS;
}

static inline int32_t llama_tq_pq_bytes(int32_t d_pad, int32_t pq_bits) {
    return (pq_bits == 2) ? (d_pad / 4) : ((3 * d_pad) / 8);
}

static inline int32_t llama_tq_qjl_bytes(int32_t d_pad) {
    return d_pad / 8;
}

static inline void llama_tq_pack_pq_codes(
        const uint8_t * codes, int32_t d_pad, int32_t pq_bits, uint8_t * dst) {
    const int32_t n_lo_bytes = d_pad / 4;
    std::memset(dst, 0, (size_t) llama_tq_pq_bytes(d_pad, pq_bits));
    if (pq_bits == 2) {
        for (int32_t j = 0; j < d_pad; ++j) {
            dst[j >> 2] |= (uint8_t) ((codes[j] & 0x3u) << (2 * (j & 3)));
        }
    } else {
        uint8_t * qh = dst + n_lo_bytes;
        for (int32_t j = 0; j < d_pad; ++j) {
            const uint8_t c = codes[j] & 0x7u;
            dst[j >> 2] |= (uint8_t) ((c & 0x3u) << (2 * (j & 3)));
            qh[j >> 3]  |= (uint8_t) (((c >> 2) & 0x1u) << (j & 7));
        }
    }
}

static inline uint8_t llama_tq_unpack_pq_code(
        const uint8_t * src, int32_t d_pad, int32_t pq_bits, int32_t j) {
    const uint8_t lo = (uint8_t) ((src[j >> 2] >> (2 * (j & 3))) & 0x3u);
    if (pq_bits == 2) {
        return lo;
    }
    const uint8_t * qh = src + (d_pad / 4);
    const uint8_t hi = (uint8_t) ((qh[j >> 3] >> (j & 7)) & 0x1u);
    return (uint8_t) (lo | (hi << 2));
}

static inline void llama_tq_pack_signs(const float * proj, int32_t d_pad, uint8_t * dst) {
    const int32_t n_bytes = d_pad / 8;
    for (int32_t b = 0; b < n_bytes; ++b) {
        uint8_t mask = 0;
        const int32_t base = b << 3;
        for (int32_t k = 0; k < 8; ++k) {
            if (proj[base + k] >= 0.0f) {
                mask |= (uint8_t) (1u << k);
            }
        }
        dst[b] = mask;
    }
}

// Fast O(d log d) randomized Hadamard transforms for TurboQuant Stage 1 (S_1) and Stage 2 (S_2).
struct llama_tq_qjl_rotator {
    int32_t  d          = 0;
    int32_t  d_pad      = 0;
    uint64_t seed       = 0;
    float    inv_sqrt_d = 1.0f;
    float    sqrt_d     = 1.0f;
    float    qjl_factor = 1.253314137f;

    std::vector<float> d1;   // Stage-1 Rademacher diagonal (+1 / -1)
    std::vector<float> d2a;  // Stage-2 first Rademacher diagonal (+1 / -1)
    std::vector<float> d2b;  // Stage-2 second Rademacher diagonal (+1 / -1)

    void init(int32_t head_dim, uint64_t seed_val = 0x54514A4C00000001ULL) {
        if (head_dim <= 0) {
            throw std::invalid_argument("llama_tq_qjl_rotator::init: head_dim must be positive");
        }
        d          = head_dim;
        d_pad      = llama_tq_next_pow2(head_dim);
        seed       = seed_val;
        sqrt_d     = std::sqrt((float) d_pad);
        inv_sqrt_d = 1.0f / sqrt_d;
        qjl_factor = llama_tq_qjl_unbiased_factor(d_pad);

        d1.resize((size_t) d_pad);
        d2a.resize((size_t) d_pad);
        d2b.resize((size_t) d_pad);

        uint64_t s1 = seed_val ^ 0xA0761D6478BD642FULL;
        uint64_t s2 = seed_val ^ 0xE7037ED1A0B428DBULL;
        uint64_t s3 = seed_val ^ 0x8EBC6AF09C88C6E3ULL;
        for (int32_t j = 0; j < d_pad; ++j) {
            d1[(size_t) j]  = (llama_tq_splitmix64(s1) & 1ULL) ? 1.0f : -1.0f;
            d2a[(size_t) j] = (llama_tq_splitmix64(s2) & 1ULL) ? 1.0f : -1.0f;
            d2b[(size_t) j] = (llama_tq_splitmix64(s3) & 1ULL) ? 1.0f : -1.0f;
        }
    }

    // Orthonormal Stage-1 forward rotation: out = S_1 x = H_norm D_1 x (length d_pad).
    void apply_s1(const float * in, int32_t in_len, float * out) const {
        for (int32_t j = 0; j < d_pad; ++j) {
            out[j] = (j < in_len ? in[j] : 0.0f) * d1[(size_t) j];
        }
        llama_tq_fwht_inplace(out, d_pad);
        for (int32_t j = 0; j < d_pad; ++j) {
            out[j] *= inv_sqrt_d;
        }
    }

    // Orthonormal Stage-1 inverse rotation: out = S_1^T y = D_1 H_norm y (length d_pad).
    void apply_s1_inv(const float * in, float * out) const {
        if (in != out) {
            std::memcpy(out, in, (size_t) d_pad * sizeof(float));
        }
        llama_tq_fwht_inplace(out, d_pad);
        for (int32_t j = 0; j < d_pad; ++j) {
            out[j] *= inv_sqrt_d * d1[(size_t) j];
        }
    }

    // Stage-2 QJL projection: out = S_2 x = H_unnorm D_2b H_norm D_2a x.
    // Satisfies S_2^T S_2 = d_pad * I and Gaussianizes arbitrary (including 1-sparse) inputs.
    void apply_s2(const float * in, int32_t in_len, float * out) const {
        for (int32_t j = 0; j < d_pad; ++j) {
            out[j] = (j < in_len ? in[j] : 0.0f) * d2a[(size_t) j];
        }
        llama_tq_fwht_inplace(out, d_pad);
        for (int32_t j = 0; j < d_pad; ++j) {
            out[j] *= inv_sqrt_d * d2b[(size_t) j];
        }
        llama_tq_fwht_inplace(out, d_pad);
    }

    // Stage-2 transpose projection: out = S_2^T y = D_2a H_norm D_2b H_unnorm y.
    void apply_s2_T(const float * in, float * out) const {
        if (in != out) {
            std::memcpy(out, in, (size_t) d_pad * sizeof(float));
        }
        llama_tq_fwht_inplace(out, d_pad);
        for (int32_t j = 0; j < d_pad; ++j) {
            out[j] *= inv_sqrt_d * d2b[(size_t) j];
        }
        llama_tq_fwht_inplace(out, d_pad);
        for (int32_t j = 0; j < d_pad; ++j) {
            out[j] *= d2a[(size_t) j];
        }
    }
};

// Scratch workspace to avoid heap allocations inside hot encode loops.
struct llama_tq_qjl_scratch {
    std::vector<float>   buf0;
    std::vector<float>   buf1;
    std::vector<float>   buf2;
    std::vector<uint8_t> codes;

    void ensure(int32_t d_pad) {
        if ((int32_t) buf0.size() < d_pad) {
            buf0.resize((size_t) d_pad);
            buf1.resize((size_t) d_pad);
            buf2.resize((size_t) d_pad);
            codes.resize((size_t) d_pad);
        }
    }
};

// Raw low-level encoder writing directly into flat storage slots.
static inline void llama_tq_qjl_encode_raw(
        const llama_tq_qjl_rotator & rot,
        const float * x,
        int32_t pq_bits,
        bool use_qjl,
        ggml_fp16_t & norm_r_out,
        ggml_fp16_t * norm_gamma_out,
        uint8_t * pq_codes_out,
        uint8_t * qjl_signs_out,
        llama_tq_qjl_scratch & scratch) {
    const int32_t d     = rot.d;
    const int32_t d_pad = rot.d_pad;
    scratch.ensure(d_pad);

    double r2 = 0.0;
    for (int32_t j = 0; j < d; ++j) {
        r2 += (double) x[j] * (double) x[j];
    }
    const float r = (float) std::sqrt(r2);
    norm_r_out = ggml_fp32_to_fp16(r);
    const float r_q = ggml_fp16_to_fp32(norm_r_out);

    const int32_t pq_nb = llama_tq_pq_bytes(d_pad, pq_bits);
    if (r_q <= 0.0f) {
        std::memset(pq_codes_out, 0, (size_t) pq_nb);
        if (use_qjl) {
            *norm_gamma_out = ggml_fp32_to_fp16(0.0f);
            std::memset(qjl_signs_out, 0, (size_t) llama_tq_qjl_bytes(d_pad));
        }
        return;
    }

    // Stage 1: PolarQuant (S_1 rotation + unit-variance Lloyd-Max scalar quantization)
    float * u     = scratch.buf0.data();
    float * y_hat = scratch.buf1.data();
    uint8_t * idx = scratch.codes.data();

    rot.apply_s1(x, d, u);
    const float scale_to_unit = rot.sqrt_d / r_q;
    const float * centroids   = llama_tq_lloyd_max_centroids(pq_bits);

    for (int32_t j = 0; j < d_pad; ++j) {
        const uint8_t c = llama_tq_lloyd_max_quantize(u[j] * scale_to_unit, pq_bits);
        idx[j]   = c;
        y_hat[j] = centroids[c];
    }
    llama_tq_pack_pq_codes(idx, d_pad, pq_bits, pq_codes_out);

    if (!use_qjl) {
        return;
    }

    // Stage 2: 1-bit QJL sketch on exact residual r = x - x_hat_PQ
    // Note: reconstruct using FP16-rounded r_q so any FP16 norm rounding error is also unbiasedly corrected.
    float * x_hat = scratch.buf0.data();
    float * resid = scratch.buf2.data();
    rot.apply_s1_inv(y_hat, x_hat);
    const float recon_scale = r_q * rot.inv_sqrt_d;

    double g2 = 0.0;
    for (int32_t j = 0; j < d; ++j) {
        const float rj = x[j] - x_hat[j] * recon_scale;
        resid[j] = rj;
        g2 += (double) rj * (double) rj;
    }
    const float gamma = (float) std::sqrt(g2);
    *norm_gamma_out = ggml_fp32_to_fp16(gamma);

    if (gamma <= 0.0f) {
        std::memset(qjl_signs_out, 0, (size_t) llama_tq_qjl_bytes(d_pad));
        return;
    }

    // Project residual with S_2 and pack 1-bit signs z = sign(S_2 r)
    float * proj = scratch.buf1.data();
    rot.apply_s2(resid, d, proj);
    llama_tq_pack_signs(proj, d_pad, qjl_signs_out);
}

// Reconstruct Stage-1 PolarQuant vector x_hat_PQ [d] (does not add stochastic QJL noise).
static inline void llama_tq_qjl_decode_pq_raw(
        const llama_tq_qjl_rotator & rot,
        int32_t pq_bits,
        ggml_fp16_t norm_r,
        const uint8_t * pq_codes,
        float * out,
        llama_tq_qjl_scratch & scratch) {
    const int32_t d     = rot.d;
    const int32_t d_pad = rot.d_pad;
    scratch.ensure(d_pad);

    const float r_q = ggml_fp16_to_fp32(norm_r);
    if (r_q <= 0.0f) {
        std::memset(out, 0, (size_t) d * sizeof(float));
        return;
    }

    float * y_hat = scratch.buf0.data();
    const float * centroids = llama_tq_lloyd_max_centroids(pq_bits);
    for (int32_t j = 0; j < d_pad; ++j) {
        y_hat[j] = centroids[llama_tq_unpack_pq_code(pq_codes, d_pad, pq_bits, j)];
    }

    float * x_hat = scratch.buf1.data();
    rot.apply_s1_inv(y_hat, x_hat);
    const float recon_scale = r_q * rot.inv_sqrt_d;
    for (int32_t j = 0; j < d; ++j) {
        out[j] = x_hat[j] * recon_scale;
    }
}

// Pre-transform a query vector q [d] once per query for O(d) inner-product evaluation across all keys:
//   q1_out [d_pad] = (1 / sqrt(d_pad)) * S_1 q
//   q2_out [d_pad] = (c_d / d_pad)     * S_2 q  (computed if q2_out != nullptr)
static inline void llama_tq_qjl_prepare_query(
        const llama_tq_qjl_rotator & rot,
        const float * q,
        float * q1_out,
        float * q2_out) {
    const int32_t d_pad = rot.d_pad;
    rot.apply_s1(q, rot.d, q1_out);
    for (int32_t j = 0; j < d_pad; ++j) {
        q1_out[j] *= rot.inv_sqrt_d;
    }
    if (q2_out != nullptr) {
        rot.apply_s2(q, rot.d, q2_out);
        const float q2_scale = rot.qjl_factor / (float) d_pad;
        for (int32_t j = 0; j < d_pad; ++j) {
            q2_out[j] *= q2_scale;
        }
    }
}

// Fast O(d) unbiased inner product <q, k>_hat using pre-transformed (q1, q2):
//   <q, k>_hat = R * <q1, y_hat> + gamma * <q2, z>
static inline float llama_tq_qjl_dot_prepared_raw(
        int32_t d_pad,
        int32_t pq_bits,
        bool use_qjl,
        const float * q1,
        const float * q2,
        ggml_fp16_t norm_r,
        ggml_fp16_t norm_gamma,
        const uint8_t * pq_codes,
        const uint8_t * qjl_signs) {
    const float r_q = ggml_fp16_to_fp32(norm_r);
    if (r_q <= 0.0f) {
        return 0.0f;
    }

    const float * centroids = llama_tq_lloyd_max_centroids(pq_bits);
    float dot_pq = 0.0f;
    if (pq_bits == 2) {
        const int32_t n_bytes = d_pad / 4;
        for (int32_t b = 0; b < n_bytes; ++b) {
            const uint8_t byte = pq_codes[b];
            const int32_t base = b << 2;
            dot_pq += q1[base + 0] * centroids[(byte >> 0) & 0x3u];
            dot_pq += q1[base + 1] * centroids[(byte >> 2) & 0x3u];
            dot_pq += q1[base + 2] * centroids[(byte >> 4) & 0x3u];
            dot_pq += q1[base + 3] * centroids[(byte >> 6) & 0x3u];
        }
    } else {
        const uint8_t * qh = pq_codes + (d_pad / 4);
        for (int32_t j = 0; j < d_pad; ++j) {
            const uint8_t lo = (uint8_t) ((pq_codes[j >> 2] >> (2 * (j & 3))) & 0x3u);
            const uint8_t hi = (uint8_t) ((qh[j >> 3] >> (j & 7)) & 0x1u);
            dot_pq += q1[j] * centroids[lo | (hi << 2)];
        }
    }

    float total = r_q * dot_pq;

    if (use_qjl && q2 != nullptr) {
        const float gamma_q = ggml_fp16_to_fp32(norm_gamma);
        if (gamma_q > 0.0f) {
            float dot_qjl = 0.0f;
            const int32_t n_sign_bytes = d_pad / 8;
            for (int32_t b = 0; b < n_sign_bytes; ++b) {
                const uint8_t mask = qjl_signs[b];
                const int32_t base = b << 3;
                dot_qjl += (mask & 0x01u) ? q2[base + 0] : -q2[base + 0];
                dot_qjl += (mask & 0x02u) ? q2[base + 1] : -q2[base + 1];
                dot_qjl += (mask & 0x04u) ? q2[base + 2] : -q2[base + 2];
                dot_qjl += (mask & 0x08u) ? q2[base + 3] : -q2[base + 3];
                dot_qjl += (mask & 0x10u) ? q2[base + 4] : -q2[base + 4];
                dot_qjl += (mask & 0x20u) ? q2[base + 5] : -q2[base + 5];
                dot_qjl += (mask & 0x40u) ? q2[base + 6] : -q2[base + 6];
                dot_qjl += (mask & 0x80u) ? q2[base + 7] : -q2[base + 7];
            }
            total += gamma_q * dot_qjl;
        }
    }

    return total;
}

// Single-vector compressed representation for direct unit tests / experimentation.
struct llama_tq_qjl_vec {
    int32_t     d          = 0;
    int32_t     d_pad      = 0;
    int32_t     pq_bits    = 2;
    bool        use_qjl    = true;
    ggml_fp16_t norm_r     = 0;
    ggml_fp16_t norm_gamma = 0;
    std::vector<uint8_t> pq_codes;
    std::vector<uint8_t> qjl_signs;

    size_t bytes_stored() const {
        size_t nb = sizeof(ggml_fp16_t) + pq_codes.size();
        if (use_qjl) {
            nb += sizeof(ggml_fp16_t) + qjl_signs.size();
        }
        return nb;
    }

    float bits_per_weight() const {
        return d > 0 ? (8.0f * (float) bytes_stored()) / (float) d : 0.0f;
    }
};

static inline llama_tq_qjl_vec llama_tq_qjl_encode_vec(
        const llama_tq_qjl_rotator & rot,
        const float * x,
        int32_t pq_bits = 2,
        bool use_qjl    = true) {
    if (pq_bits != 2 && pq_bits != 3) {
        throw std::invalid_argument("llama_tq_qjl_encode_vec: pq_bits must be 2 or 3");
    }
    llama_tq_qjl_vec out;
    out.d       = rot.d;
    out.d_pad   = rot.d_pad;
    out.pq_bits = pq_bits;
    out.use_qjl = use_qjl;
    out.pq_codes.resize((size_t) llama_tq_pq_bytes(rot.d_pad, pq_bits));
    if (use_qjl) {
        out.qjl_signs.resize((size_t) llama_tq_qjl_bytes(rot.d_pad));
    }

    llama_tq_qjl_scratch scratch;
    llama_tq_qjl_encode_raw(
        rot, x, pq_bits, use_qjl,
        out.norm_r,
        use_qjl ? &out.norm_gamma : nullptr,
        out.pq_codes.data(),
        use_qjl ? out.qjl_signs.data() : nullptr,
        scratch);
    return out;
}

static inline void llama_tq_qjl_decode_pq_vec(
        const llama_tq_qjl_rotator & rot,
        const llama_tq_qjl_vec & enc,
        float * out) {
    llama_tq_qjl_scratch scratch;
    llama_tq_qjl_decode_pq_raw(rot, enc.pq_bits, enc.norm_r, enc.pq_codes.data(), out, scratch);
}

static inline float llama_tq_qjl_dot_vec(
        const llama_tq_qjl_rotator & rot,
        const float * q,
        const llama_tq_qjl_vec & enc_k) {
    std::vector<float> q1((size_t) rot.d_pad);
    std::vector<float> q2(enc_k.use_qjl ? (size_t) rot.d_pad : 0);
    llama_tq_qjl_prepare_query(rot, q, q1.data(), enc_k.use_qjl ? q2.data() : nullptr);
    return llama_tq_qjl_dot_prepared_raw(
        rot.d_pad, enc_k.pq_bits, enc_k.use_qjl,
        q1.data(), enc_k.use_qjl ? q2.data() : nullptr,
        enc_k.norm_r, enc_k.norm_gamma,
        enc_k.pq_codes.data(), enc_k.use_qjl ? enc_k.qjl_signs.data() : nullptr);
}

// =================================================================================================
// Contiguous KV Cache Block Codec: [n_tokens, n_head_kv, head_dim]
// =================================================================================================
// Default TurboQuant ICLR 2026 configuration for d=128:
//   - Keys:   k_pq_bits = 2 + 1-bit QJL = 52 B/vec = 3.25 bpw (exact zero-bias attention logits)
//   - Values: v_pq_bits = 2 (MSE-optimal PolarQuant, no QJL) = 34 B/vec = 2.125 bpw
//     -> Combined KV: 2.69 bpw = 5.95x compression vs FP16 (or with v_pq_bits=3: 3.19 bpw = 5.02x).
struct llama_tq_qjl_kv_cache {
    int32_t n_tokens  = 0;
    int32_t n_head_kv = 0;
    int32_t head_dim  = 0;
    int32_t d_pad     = 0;

    int32_t k_pq_bits = 2;
    int32_t v_pq_bits = 2;
    bool    k_use_qjl = true;
    bool    v_use_qjl = false;

    int32_t k_pq_stride  = 0;
    int32_t v_pq_stride  = 0;
    int32_t qjl_stride   = 0;

    llama_tq_qjl_rotator rot_k;
    llama_tq_qjl_rotator rot_v;

    // Flat storage indexed by slot = t * n_head_kv + h_kv
    std::vector<ggml_fp16_t> k_norm_r;
    std::vector<ggml_fp16_t> k_norm_gamma;
    std::vector<uint8_t>     k_pq_codes;
    std::vector<uint8_t>     k_qjl_signs;

    std::vector<ggml_fp16_t> v_norm_r;
    std::vector<ggml_fp16_t> v_norm_gamma;
    std::vector<uint8_t>     v_pq_codes;
    std::vector<uint8_t>     v_qjl_signs;

    void init(
            int32_t n_tok,
            int32_t n_h_kv,
            int32_t d,
            int32_t k_bits      = 2,
            int32_t v_bits      = 2,
            bool    use_qjl_k   = true,
            bool    use_qjl_v   = false,
            uint64_t seed       = 0x54514A4C00000001ULL) {
        if (n_tok <= 0 || n_h_kv <= 0 || d <= 0) {
            throw std::invalid_argument("llama_tq_qjl_kv_cache::init: dimensions must be positive");
        }
        if ((k_bits != 2 && k_bits != 3) || (v_bits != 2 && v_bits != 3)) {
            throw std::invalid_argument("llama_tq_qjl_kv_cache::init: pq_bits must be 2 or 3");
        }

        n_tokens  = n_tok;
        n_head_kv = n_h_kv;
        head_dim  = d;
        k_pq_bits = k_bits;
        v_pq_bits = v_bits;
        k_use_qjl = use_qjl_k;
        v_use_qjl = use_qjl_v;

        rot_k.init(d, seed);
        rot_v.init(d, seed ^ 0x517CC1B727220A95ULL);
        d_pad = rot_k.d_pad;

        k_pq_stride = llama_tq_pq_bytes(d_pad, k_pq_bits);
        v_pq_stride = llama_tq_pq_bytes(d_pad, v_pq_bits);
        qjl_stride  = llama_tq_qjl_bytes(d_pad);

        const size_t n_slots = (size_t) n_tokens * (size_t) n_head_kv;
        k_norm_r.assign(n_slots, 0);
        k_pq_codes.assign(n_slots * (size_t) k_pq_stride, 0);
        k_norm_gamma.assign(k_use_qjl ? n_slots : 0, 0);
        k_qjl_signs.assign(k_use_qjl ? n_slots * (size_t) qjl_stride : 0, 0);

        v_norm_r.assign(n_slots, 0);
        v_pq_codes.assign(n_slots * (size_t) v_pq_stride, 0);
        v_norm_gamma.assign(v_use_qjl ? n_slots : 0, 0);
        v_qjl_signs.assign(v_use_qjl ? n_slots * (size_t) qjl_stride : 0, 0);
    }

    size_t slot_index(int32_t t, int32_t h_kv) const {
        return (size_t) t * (size_t) n_head_kv + (size_t) h_kv;
    }

    // Pack a single token [n_head_kv, head_dim] at token position t.
    void pack_token(int32_t t, const float * k_tok, const float * v_tok) {
        if (t < 0 || t >= n_tokens) {
            throw std::out_of_range("llama_tq_qjl_kv_cache::pack_token: token index out of range");
        }
        llama_tq_qjl_scratch scratch;
        for (int32_t h = 0; h < n_head_kv; ++h) {
            const size_t slot = slot_index(t, h);
            if (k_tok != nullptr) {
                llama_tq_qjl_encode_raw(
                    rot_k, k_tok + (size_t) h * (size_t) head_dim, k_pq_bits, k_use_qjl,
                    k_norm_r[slot],
                    k_use_qjl ? &k_norm_gamma[slot] : nullptr,
                    k_pq_codes.data() + slot * (size_t) k_pq_stride,
                    k_use_qjl ? (k_qjl_signs.data() + slot * (size_t) qjl_stride) : nullptr,
                    scratch);
            }
            if (v_tok != nullptr) {
                llama_tq_qjl_encode_raw(
                    rot_v, v_tok + (size_t) h * (size_t) head_dim, v_pq_bits, v_use_qjl,
                    v_norm_r[slot],
                    v_use_qjl ? &v_norm_gamma[slot] : nullptr,
                    v_pq_codes.data() + slot * (size_t) v_pq_stride,
                    v_use_qjl ? (v_qjl_signs.data() + slot * (size_t) qjl_stride) : nullptr,
                    scratch);
            }
        }
    }

    // Pack full [n_tokens, n_head_kv, head_dim] K and V tensors.
    void pack_kv(const float * K, const float * V) {
        llama_tq_qjl_scratch scratch;
        for (int32_t t = 0; t < n_tokens; ++t) {
            for (int32_t h = 0; h < n_head_kv; ++h) {
                const size_t slot = slot_index(t, h);
                const size_t off  = slot * (size_t) head_dim;
                if (K != nullptr) {
                    llama_tq_qjl_encode_raw(
                        rot_k, K + off, k_pq_bits, k_use_qjl,
                        k_norm_r[slot],
                        k_use_qjl ? &k_norm_gamma[slot] : nullptr,
                        k_pq_codes.data() + slot * (size_t) k_pq_stride,
                        k_use_qjl ? (k_qjl_signs.data() + slot * (size_t) qjl_stride) : nullptr,
                        scratch);
                }
                if (V != nullptr) {
                    llama_tq_qjl_encode_raw(
                        rot_v, V + off, v_pq_bits, v_use_qjl,
                        v_norm_r[slot],
                        v_use_qjl ? &v_norm_gamma[slot] : nullptr,
                        v_pq_codes.data() + slot * (size_t) v_pq_stride,
                        v_use_qjl ? (v_qjl_signs.data() + slot * (size_t) qjl_stride) : nullptr,
                        scratch);
                }
            }
        }
    }

    // Unpack Stage-1 PolarQuant reconstructions [n_tokens, n_head_kv, head_dim].
    void unpack_k_pq(float * K_out) const {
        llama_tq_qjl_scratch scratch;
        for (int32_t t = 0; t < n_tokens; ++t) {
            for (int32_t h = 0; h < n_head_kv; ++h) {
                const size_t slot = slot_index(t, h);
                llama_tq_qjl_decode_pq_raw(
                    rot_k, k_pq_bits, k_norm_r[slot],
                    k_pq_codes.data() + slot * (size_t) k_pq_stride,
                    K_out + slot * (size_t) head_dim, scratch);
            }
        }
    }

    void unpack_v_pq(float * V_out) const {
        llama_tq_qjl_scratch scratch;
        for (int32_t t = 0; t < n_tokens; ++t) {
            for (int32_t h = 0; h < n_head_kv; ++h) {
                const size_t slot = slot_index(t, h);
                llama_tq_qjl_decode_pq_raw(
                    rot_v, v_pq_bits, v_norm_r[slot],
                    v_pq_codes.data() + slot * (size_t) v_pq_stride,
                    V_out + slot * (size_t) head_dim, scratch);
            }
        }
    }

    // Compute unbiased attention logits: scores_out[t] = scale * <q, k_t>_hat for t in [0, n_valid).
    void score_query_head(
            const float * q,
            int32_t h_kv,
            float scale,
            float * scores_out,
            int32_t n_valid_tokens = -1) const {
        const int32_t T = (n_valid_tokens < 0 || n_valid_tokens > n_tokens) ? n_tokens : n_valid_tokens;
        std::vector<float> q1((size_t) d_pad);
        std::vector<float> q2(k_use_qjl ? (size_t) d_pad : 0);
        llama_tq_qjl_prepare_query(rot_k, q, q1.data(), k_use_qjl ? q2.data() : nullptr);

        for (int32_t t = 0; t < T; ++t) {
            const size_t slot = slot_index(t, h_kv);
            const float dot = llama_tq_qjl_dot_prepared_raw(
                d_pad, k_pq_bits, k_use_qjl,
                q1.data(), k_use_qjl ? q2.data() : nullptr,
                k_norm_r[slot],
                k_use_qjl ? k_norm_gamma[slot] : (ggml_fp16_t) 0,
                k_pq_codes.data() + slot * (size_t) k_pq_stride,
                k_use_qjl ? (k_qjl_signs.data() + slot * (size_t) qjl_stride) : nullptr);
            scores_out[t] = scale * dot;
        }
    }

    // Exact compressed memory footprint accounting (payload + FP16 norms).
    size_t bytes_k() const {
        return k_norm_r.size() * sizeof(ggml_fp16_t) +
               k_norm_gamma.size() * sizeof(ggml_fp16_t) +
               k_pq_codes.size() +
               k_qjl_signs.size();
    }

    size_t bytes_v() const {
        return v_norm_r.size() * sizeof(ggml_fp16_t) +
               v_norm_gamma.size() * sizeof(ggml_fp16_t) +
               v_pq_codes.size() +
               v_qjl_signs.size();
    }

    size_t bytes_total() const {
        return bytes_k() + bytes_v();
    }

    size_t fp16_bytes_total() const {
        return 2ULL * (size_t) n_tokens * (size_t) n_head_kv * (size_t) head_dim * sizeof(ggml_fp16_t);
    }

    float bits_per_weight_k() const {
        const size_t ne = (size_t) n_tokens * (size_t) n_head_kv * (size_t) head_dim;
        return ne > 0 ? (8.0f * (float) bytes_k()) / (float) ne : 0.0f;
    }

    float bits_per_weight_v() const {
        const size_t ne = (size_t) n_tokens * (size_t) n_head_kv * (size_t) head_dim;
        return ne > 0 ? (8.0f * (float) bytes_v()) / (float) ne : 0.0f;
    }

    float bits_per_weight_kv() const {
        const size_t ne = 2ULL * (size_t) n_tokens * (size_t) n_head_kv * (size_t) head_dim;
        return ne > 0 ? (8.0f * (float) bytes_total()) / (float) ne : 0.0f;
    }

    float compression_ratio_vs_fp16() const {
        const size_t bt = bytes_total();
        return bt > 0 ? (float) fp16_bytes_total() / (float) bt : 0.0f;
    }
};

// =================================================================================================
// Fused Multi-Head / GQA CPU Attention over TurboQuant-QJL KV Cache
// =================================================================================================
// Q:           [n_q, n_head_q, head_dim]
// out:         [n_q, n_head_q, head_dim]
// weights_out: optional [n_q, n_head_q, n_valid_tokens] softmax weights
// Uses rotated-domain Value accumulation so only ONE inverse FWHT is needed per (query, head)!
static inline void llama_tq_qjl_attention_cpu(
        const llama_tq_qjl_kv_cache & cache,
        const float * Q,
        int32_t n_q,
        int32_t n_head_q,
        float * out,
        float scale              = -1.0f,
        bool  causal             = false,
        int32_t q_pos_offset     = 0,
        int32_t n_valid_tokens   = -1,
        float * weights_out      = nullptr) {
    if (!Q || !out || n_q <= 0 || n_head_q <= 0 || n_head_q % cache.n_head_kv != 0) {
        throw std::invalid_argument("llama_tq_qjl_attention_cpu: invalid shapes or null pointer");
    }

    const int32_t d     = cache.head_dim;
    const int32_t d_pad = cache.d_pad;
    const int32_t T     = (n_valid_tokens < 0 || n_valid_tokens > cache.n_tokens) ? cache.n_tokens : n_valid_tokens;
    const int32_t gqa   = n_head_q / cache.n_head_kv;
    const float   sc    = (scale > 0.0f) ? scale : (1.0f / std::sqrt((float) d));

    const float * v_centroids = llama_tq_lloyd_max_centroids(cache.v_pq_bits);

    std::vector<float> q1((size_t) d_pad);
    std::vector<float> q2(cache.k_use_qjl ? (size_t) d_pad : 0);
    std::vector<float> scores((size_t) T);
    std::vector<float> acc_v_pq((size_t) d_pad);
    std::vector<float> acc_v_qjl(cache.v_use_qjl ? (size_t) d_pad : 0);
    std::vector<float> tmp_v((size_t) d_pad);

    for (int32_t iq = 0; iq < n_q; ++iq) {
        const int32_t t_limit = causal ? std::min<int32_t>(T, q_pos_offset + iq + 1) : T;

        for (int32_t hq = 0; hq < n_head_q; ++hq) {
            const int32_t h_kv = hq / gqa;
            const float * q_vec = Q + ((size_t) iq * (size_t) n_head_q + (size_t) hq) * (size_t) d;
            float * o_vec = out + ((size_t) iq * (size_t) n_head_q + (size_t) hq) * (size_t) d;

            if (t_limit <= 0) {
                std::memset(o_vec, 0, (size_t) d * sizeof(float));
                continue;
            }

            llama_tq_qjl_prepare_query(
                cache.rot_k, q_vec, q1.data(), cache.k_use_qjl ? q2.data() : nullptr);

            // 1. Unbiased TQ-QJL QK^T logits
            float max_s = -std::numeric_limits<float>::infinity();
            for (int32_t t = 0; t < t_limit; ++t) {
                const size_t slot = cache.slot_index(t, h_kv);
                const float dot = llama_tq_qjl_dot_prepared_raw(
                    d_pad, cache.k_pq_bits, cache.k_use_qjl,
                    q1.data(), cache.k_use_qjl ? q2.data() : nullptr,
                    cache.k_norm_r[slot],
                    cache.k_use_qjl ? cache.k_norm_gamma[slot] : (ggml_fp16_t) 0,
                    cache.k_pq_codes.data() + slot * (size_t) cache.k_pq_stride,
                    cache.k_use_qjl ? (cache.k_qjl_signs.data() + slot * (size_t) cache.qjl_stride) : nullptr);
                const float s = sc * dot;
                scores[(size_t) t] = s;
                if (s > max_s) {
                    max_s = s;
                }
            }

            // 2. Numerically stable softmax
            double sum_exp = 0.0;
            for (int32_t t = 0; t < t_limit; ++t) {
                const float e = std::exp(scores[(size_t) t] - max_s);
                scores[(size_t) t] = e;
                sum_exp += (double) e;
            }
            const float inv_sum = (sum_exp > 0.0) ? (float) (1.0 / sum_exp) : 0.0f;
            for (int32_t t = 0; t < t_limit; ++t) {
                scores[(size_t) t] *= inv_sum;
            }
            if (weights_out != nullptr) {
                float * w_dst = weights_out + ((size_t) iq * (size_t) n_head_q + (size_t) hq) * (size_t) T;
                std::memcpy(w_dst, scores.data(), (size_t) t_limit * sizeof(float));
                if (t_limit < T) {
                    std::memset(w_dst + t_limit, 0, (size_t) (T - t_limit) * sizeof(float));
                }
            }

            // 3. Accumulate softmax-weighted Values directly in rotated PolarQuant domain
            std::fill(acc_v_pq.begin(), acc_v_pq.end(), 0.0f);
            if (cache.v_use_qjl) {
                std::fill(acc_v_qjl.begin(), acc_v_qjl.end(), 0.0f);
            }

            for (int32_t t = 0; t < t_limit; ++t) {
                const float w = scores[(size_t) t];
                if (w == 0.0f) {
                    continue;
                }
                const size_t slot = cache.slot_index(t, h_kv);
                const float rv = ggml_fp16_to_fp32(cache.v_norm_r[slot]);
                if (rv <= 0.0f) {
                    continue;
                }
                const float wr = w * rv;
                const uint8_t * v_pq = cache.v_pq_codes.data() + slot * (size_t) cache.v_pq_stride;

                if (cache.v_pq_bits == 2) {
                    const int32_t n_bytes = d_pad / 4;
                    for (int32_t b = 0; b < n_bytes; ++b) {
                        const uint8_t byte = v_pq[b];
                        const int32_t base = b << 2;
                        acc_v_pq[(size_t) (base + 0)] += wr * v_centroids[(byte >> 0) & 0x3u];
                        acc_v_pq[(size_t) (base + 1)] += wr * v_centroids[(byte >> 2) & 0x3u];
                        acc_v_pq[(size_t) (base + 2)] += wr * v_centroids[(byte >> 4) & 0x3u];
                        acc_v_pq[(size_t) (base + 3)] += wr * v_centroids[(byte >> 6) & 0x3u];
                    }
                } else {
                    const uint8_t * qh = v_pq + (d_pad / 4);
                    for (int32_t j = 0; j < d_pad; ++j) {
                        const uint8_t lo = (uint8_t) ((v_pq[j >> 2] >> (2 * (j & 3))) & 0x3u);
                        const uint8_t hi = (uint8_t) ((qh[j >> 3] >> (j & 7)) & 0x1u);
                        acc_v_pq[(size_t) j] += wr * v_centroids[lo | (hi << 2)];
                    }
                }

                if (cache.v_use_qjl) {
                    const float gv = ggml_fp16_to_fp32(cache.v_norm_gamma[slot]);
                    if (gv > 0.0f) {
                        const float wg = w * gv;
                        const uint8_t * v_z = cache.v_qjl_signs.data() + slot * (size_t) cache.qjl_stride;
                        const int32_t n_sb = d_pad / 8;
                        for (int32_t b = 0; b < n_sb; ++b) {
                            const uint8_t mask = v_z[b];
                            const int32_t base = b << 3;
                            for (int32_t k = 0; k < 8; ++k) {
                                acc_v_qjl[(size_t) (base + k)] += (mask & (1u << k)) ? wg : -wg;
                            }
                        }
                    }
                }
            }

            // 4. Single inverse FWHT per query head to recover final attention output
            cache.rot_v.apply_s1_inv(acc_v_pq.data(), tmp_v.data());
            const float out_scale = cache.rot_v.inv_sqrt_d;
            for (int32_t j = 0; j < d; ++j) {
                o_vec[j] = tmp_v[(size_t) j] * out_scale;
            }

            if (cache.v_use_qjl) {
                cache.rot_v.apply_s2_T(acc_v_qjl.data(), tmp_v.data());
                const float qjl_v_scale = cache.rot_v.qjl_factor / (float) d_pad;
                for (int32_t j = 0; j < d; ++j) {
                    o_vec[j] += tmp_v[(size_t) j] * qjl_v_scale;
                }
            }
        }
    }
}

// =================================================================================================
// Needle-in-a-Haystack Attention Retrieval Benchmark Helper
// =================================================================================================
struct llama_tq_qjl_needle_result {
    int32_t n_trials                = 0;
    int32_t n_hits                  = 0;
    float   accuracy                = 0.0f; // n_hits / n_trials
    float   mean_needle_attn_weight = 0.0f;
    float   mean_value_cosine       = 0.0f;
    float   mean_logit_bias         = 0.0f;
    float   mean_logit_mse          = 0.0f;
    float   k_bpw                   = 0.0f;
    float   v_bpw                   = 0.0f;
    float   kv_bpw                  = 0.0f;
    float   compression_vs_fp16     = 0.0f;
};

static inline float llama_tq_gaussian_sample(uint64_t & rng) {
    const double u1 = ((double) (llama_tq_splitmix64(rng) >> 11) + 0.5) / 9007199254740992.0;
    const double u2 = ((double) (llama_tq_splitmix64(rng) >> 11) + 0.5) / 9007199254740992.0;
    return (float) (std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * LLAMA_TQ_PI * u2));
}

// Runs a synthetic Needle-in-a-Haystack retrieval benchmark at context length `seq_len` (e.g. 2048)
// and head dimension `head_dim` (e.g. 128), embedding realistic channel-outlier haystack keys/values
// and probing needles placed uniformly across the entire sequence depth.
static inline llama_tq_qjl_needle_result llama_tq_qjl_run_needle_benchmark(
        int32_t seq_len   = 2048,
        int32_t head_dim  = 128,
        int32_t n_trials  = 32,
        int32_t k_pq_bits = 2,
        int32_t v_pq_bits = 2,
        bool    k_use_qjl = true,
        bool    v_use_qjl = false,
        uint64_t seed     = 0x4E49414854514A4CULL) {
    if (seq_len <= 1 || head_dim <= 0 || n_trials <= 0) {
        throw std::invalid_argument("llama_tq_qjl_run_needle_benchmark: invalid arguments");
    }

    uint64_t rng = seed;

    // Realistic Transformer KV distribution: shared per-channel mean + outlier channel scales
    std::vector<float> chan_mean((size_t) head_dim);
    std::vector<float> chan_scale((size_t) head_dim, 1.0f);
    for (int32_t j = 0; j < head_dim; ++j) {
        chan_mean[(size_t) j] = 0.6f * llama_tq_gaussian_sample(rng);
        if (j % 32 == 0) {
            chan_scale[(size_t) j] = 6.0f; // massive activation outlier channels
        }
    }

    std::vector<float> K((size_t) seq_len * (size_t) head_dim);
    std::vector<float> V((size_t) seq_len * (size_t) head_dim);
    for (int32_t t = 0; t < seq_len; ++t) {
        float * kt = K.data() + (size_t) t * (size_t) head_dim;
        float * vt = V.data() + (size_t) t * (size_t) head_dim;
        for (int32_t j = 0; j < head_dim; ++j) {
            kt[j] = chan_mean[(size_t) j] + chan_scale[(size_t) j] * llama_tq_gaussian_sample(rng);
            vt[j] = llama_tq_gaussian_sample(rng);
        }
    }

    llama_tq_qjl_kv_cache cache;
    cache.init(seq_len, 1, head_dim, k_pq_bits, v_pq_bits, k_use_qjl, v_use_qjl, seed ^ 0x123456789ABCDEF0ULL);
    cache.pack_kv(K.data(), V.data());

    const float scale = 1.0f / std::sqrt((float) head_dim);
    std::vector<float> k_needle((size_t) head_dim);
    std::vector<float> v_needle((size_t) head_dim);
    std::vector<float> q_probe((size_t) head_dim);
    std::vector<float> out_vec((size_t) head_dim);
    std::vector<float> attn_w((size_t) seq_len);
    std::vector<float> est_logits((size_t) seq_len);

    llama_tq_qjl_needle_result res;
    res.n_trials            = n_trials;
    res.k_bpw               = cache.bits_per_weight_k();
    res.v_bpw               = cache.bits_per_weight_v();
    res.kv_bpw              = cache.bits_per_weight_kv();
    res.compression_vs_fp16 = cache.compression_ratio_vs_fp16();

    double sum_needle_w  = 0.0;
    double sum_val_cos   = 0.0;
    double sum_bias      = 0.0;
    double sum_mse       = 0.0;
    int64_t logit_count  = 0;

    for (int32_t trial = 0; trial < n_trials; ++trial) {
        // Place needle uniformly across sequence depth [0, seq_len - 1]
        const int32_t needle_pos = (n_trials == 1)
            ? (seq_len / 2)
            : (int32_t) (((int64_t) trial * (seq_len - 1)) / (n_trials - 1));

        // Save original haystack slot so trials remain independent
        std::vector<float> saved_k(K.begin() + (size_t) needle_pos * (size_t) head_dim,
                                   K.begin() + (size_t) (needle_pos + 1) * (size_t) head_dim);
        std::vector<float> saved_v(V.begin() + (size_t) needle_pos * (size_t) head_dim,
                                   V.begin() + (size_t) (needle_pos + 1) * (size_t) head_dim);

        // Generate distinct needle key/value and noisy aligned query
        double vn2 = 0.0;
        for (int32_t j = 0; j < head_dim; ++j) {
            const float base = 1.6f * llama_tq_gaussian_sample(rng);
            k_needle[(size_t) j] = chan_mean[(size_t) j] + base;
            q_probe[(size_t) j]  = base + 0.15f * llama_tq_gaussian_sample(rng);
            v_needle[(size_t) j] = llama_tq_gaussian_sample(rng);
            vn2 += (double) v_needle[(size_t) j] * (double) v_needle[(size_t) j];
        }

        // Normalize q_probe to have strong but realistic attention temperature
        double qn2 = 0.0;
        for (int32_t j = 0; j < head_dim; ++j) {
            qn2 += (double) q_probe[(size_t) j] * (double) q_probe[(size_t) j];
        }
        const float q_gain = (float) (std::sqrt((double) head_dim) * 1.4 / std::sqrt(qn2 + 1e-12));
        for (int32_t j = 0; j < head_dim; ++j) {
            q_probe[(size_t) j] *= q_gain;
        }

        std::memcpy(K.data() + (size_t) needle_pos * (size_t) head_dim, k_needle.data(), (size_t) head_dim * sizeof(float));
        std::memcpy(V.data() + (size_t) needle_pos * (size_t) head_dim, v_needle.data(), (size_t) head_dim * sizeof(float));
        cache.pack_token(needle_pos, k_needle.data(), v_needle.data());

        // Evaluate logits against exact FP32 dot products
        cache.score_query_head(q_probe.data(), 0, scale, est_logits.data(), seq_len);
        for (int32_t t = 0; t < seq_len; ++t) {
            const float * kt = K.data() + (size_t) t * (size_t) head_dim;
            double exact_dot = 0.0;
            for (int32_t j = 0; j < head_dim; ++j) {
                exact_dot += (double) q_probe[(size_t) j] * (double) kt[j];
            }
            const double diff = (double) est_logits[(size_t) t] - (double) scale * exact_dot;
            sum_bias += diff;
            sum_mse  += diff * diff;
            ++logit_count;
        }

        // Run fused attention and check needle retrieval
        llama_tq_qjl_attention_cpu(
            cache, q_probe.data(), 1, 1, out_vec.data(), scale, false, 0, seq_len, attn_w.data());

        int32_t best_pos = 0;
        float best_w = attn_w[0];
        for (int32_t t = 1; t < seq_len; ++t) {
            if (attn_w[(size_t) t] > best_w) {
                best_w   = attn_w[(size_t) t];
                best_pos = t;
            }
        }
        if (best_pos == needle_pos) {
            ++res.n_hits;
        }
        sum_needle_w += (double) attn_w[(size_t) needle_pos];

        double ov = 0.0, on2 = 0.0;
        for (int32_t j = 0; j < head_dim; ++j) {
            ov  += (double) out_vec[(size_t) j] * (double) v_needle[(size_t) j];
            on2 += (double) out_vec[(size_t) j] * (double) out_vec[(size_t) j];
        }
        sum_val_cos += ov / std::sqrt((on2 * vn2) + 1e-12);

        // Restore haystack slot
        std::memcpy(K.data() + (size_t) needle_pos * (size_t) head_dim, saved_k.data(), (size_t) head_dim * sizeof(float));
        std::memcpy(V.data() + (size_t) needle_pos * (size_t) head_dim, saved_v.data(), (size_t) head_dim * sizeof(float));
        cache.pack_token(needle_pos, saved_k.data(), saved_v.data());
    }

    res.accuracy                = (float) res.n_hits / (float) n_trials;
    res.mean_needle_attn_weight = (float) (sum_needle_w / (double) n_trials);
    res.mean_value_cosine       = (float) (sum_val_cos / (double) n_trials);
    res.mean_logit_bias         = (float) (sum_bias / (double) logit_count);
    res.mean_logit_mse          = (float) (sum_mse / (double) logit_count);
    return res;
}
