#pragma once

// Quartet II / MS-EDEN unbiased MXFP4 (B=32, E8M0) and NVFP4 (B=16, E4M3) block quantizer.
// Shared between ggml-cpu, ggml-cuda, and host C++ utilities so CPU and CUDA match bit-for-bit.

#include <math.h>
#include <stdint.h>

#if defined(__HIPCC__)
#    define GGML_MXFP4_HD static __host__ __device__ __attribute__((always_inline)) inline
#elif defined(__CUDACC__)
#    define GGML_MXFP4_HD __host__ __device__ __forceinline__
#else
#    define GGML_MXFP4_HD static inline
#endif

GGML_MXFP4_HD uint64_t ggml_mxfp4_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

GGML_MXFP4_HD uint32_t ggml_mxfp4_rand32(uint32_t seed, uint64_t block_idx, uint32_t stream) {
    const uint64_t k = ((uint64_t) seed << 32) ^ (block_idx * 0x9E3779B97F4A7C15ULL + (uint64_t) stream * 0xD1B54A32D192ED03ULL);
    return (uint32_t) (ggml_mxfp4_mix64(k) >> 32);
}

GGML_MXFP4_HD float ggml_mxfp4_u01(uint32_t seed, uint64_t block_idx, uint32_t stream) {
    return (float) (ggml_mxfp4_rand32(seed, block_idx, stream) >> 8) * (1.0f / 16777216.0f);
}

// Round-to-nearest E2M1 FP4 grid: +/- {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
GGML_MXFP4_HD float ggml_e2m1_rtn(float v) {
    const float s = v < 0.0f ? -1.0f : 1.0f;
    const float a = fabsf(v);
    float q;
    if      (a < 0.25f) q = 0.0f;
    else if (a < 0.75f) q = 0.5f;
    else if (a < 1.25f) q = 1.0f;
    else if (a < 1.75f) q = 1.5f;
    else if (a < 2.50f) q = 2.0f;
    else if (a < 3.50f) q = 3.0f;
    else if (a < 5.00f) q = 4.0f;
    else                q = 6.0f;
    return s * q;
}

// Unbiased stochastic rounding onto E2M1 FP4 grid (baseline for MSE comparison against MS-EDEN).
GGML_MXFP4_HD float ggml_e2m1_sr(float v, float u01) {
    const float s = v < 0.0f ? -1.0f : 1.0f;
    const float a = fabsf(v);
    if (a >= 6.0f) return s * 6.0f;
    static const float lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    int idx = 0;
    while (idx < 6 && a >= lut[idx + 1]) ++idx;
    const float lo = lut[idx], hi = lut[idx + 1];
    const float p_hi = (a - lo) / (hi - lo);
    return s * (u01 < p_hi ? hi : lo);
}

// Unbiased stochastic rounding of a positive scale onto E8M0 power-of-two grid (MXFP4).
GGML_MXFP4_HD float ggml_sr_e8m0(float scale, float u01) {
    if (scale <= 0.0f || !isfinite(scale)) return 0.0f;
    int e = 0;
    const float m = frexpf(scale, &e); // scale = m * 2^e, m in [0.5, 1.0)
    const float p_hi = 2.0f * m - 1.0f;
    return u01 < p_hi ? ldexpf(1.0f, e) : ldexpf(0.5f, e);
}

// Unbiased stochastic rounding of a positive scale onto FP8 E4M3 normal grid (NVFP4, 3 mantissa bits).
GGML_MXFP4_HD float ggml_sr_e4m3(float scale, float u01) {
    if (scale <= 0.0f || !isfinite(scale)) return 0.0f;
    int e = 0;
    const float m = frexpf(scale, &e); // m in [0.5, 1.0)
    const float scaled = (2.0f * m - 1.0f) * 8.0f; // in [0, 8)
    const int idx = (int) floorf(scaled);
    const float frac = scaled - (float) idx;
    const int q_idx = idx + (u01 < frac ? 1 : 0);
    return ldexpf(0.5f + 0.0625f * (float) q_idx, e);
}

GGML_MXFP4_HD void ggml_mxfp4_fwht_inplace(float * v, int n) {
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
    const float inv = 1.0f / sqrtf((float) n);
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

// Quantize and dequantize one block of length `n` (<= 32, padded to `B` in {16, 32} if needed)
// using Quartet II MS-EDEN:
//   - Randomized block FWHT suppresses outliers while ensuring exact rotational unbiasedness.
//   - B <= 16 (NVFP4): E2M1 RTN + EDEN radial projection + unbiased FP8 E4M3 microscale SR.
//   - B == 32 (MXFP4): exact E8M0 power-of-2 block scale + E2M1 RTN + unbiased E4M3 epilogue EDEN scale SR.
GGML_MXFP4_HD void ggml_mxfp4_eden_quant_block(
        const float * in,
        float * out,
        int n,
        int B,
        uint32_t seed,
        uint64_t block_idx,
        int use_hadamard) {
    const int bsz = (B <= 16) ? 16 : 32;
    float buf[32];
    float q[32];
    const uint32_t signs = ggml_mxfp4_rand32(seed, block_idx, 0u);
    for (int i = 0; i < bsz; ++i) {
        const float x = (i < n && isfinite(in[i])) ? in[i] : 0.0f;
        buf[i] = use_hadamard ? (((signs >> i) & 1u) ? x : -x) : x;
    }
    if (use_hadamard) {
        ggml_mxfp4_fwht_inplace(buf, bsz);
    }
    float amax = 0.0f;
    for (int i = 0; i < bsz; ++i) {
        const float a = fabsf(buf[i]);
        if (a > amax) amax = a;
    }
    if (amax <= 1e-30f) {
        for (int i = 0; i < n; ++i) out[i] = 0.0f;
        return;
    }
    float s0 = amax * (1.0f / 6.0f);
    if (bsz > 16) {
        // OCP MXFP4 E8M0 block scale: smallest power of two >= amax / 6.0 so E2M1 never clips
        int e = 0;
        const float m = frexpf(s0, &e);
        s0 = (m > 0.5f) ? ldexpf(1.0f, e) : ldexpf(0.5f, e);
    }
    const float inv_s0 = 1.0f / s0;
    float u2 = 0.0f;
    float uq = 0.0f;
    for (int i = 0; i < bsz; ++i) {
        const float qi = ggml_e2m1_rtn(buf[i] * inv_s0);
        q[i] = qi;
        u2 += buf[i] * buf[i];
        uq += buf[i] * (s0 * qi);
    }
    const float u01 = ggml_mxfp4_u01(seed, block_idx, 1u);
    float s_hat;
    if (bsz <= 16) {
        const float s_eden = (uq > 1e-30f) ? (s0 * (u2 / uq)) : s0;
        s_hat = ggml_sr_e4m3(s_eden, u01);
    } else {
        const float c_eden = (uq > 1e-30f) ? (u2 / uq) : 1.0f;
        s_hat = s0 * ggml_sr_e4m3(c_eden, u01);
    }
    for (int i = 0; i < bsz; ++i) {
        buf[i] = s_hat * q[i];
    }
    if (use_hadamard) {
        ggml_mxfp4_fwht_inplace(buf, bsz);
        for (int i = 0; i < n; ++i) {
            out[i] = ((signs >> i) & 1u) ? buf[i] : -buf[i];
        }
    } else {
        for (int i = 0; i < n; ++i) {
            out[i] = buf[i];
        }
    }
}
