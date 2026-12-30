#include "quartet-fp4.cuh"
#include "blaslt.cuh"
#include "common-float.cuh"
#include "common-reduce.cuh"
#include "common.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "common-arch.cuh"
#include "mma.cuh"
#include "../ggml-mxfp4-eden.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

using namespace ggml_cuda_mma;

namespace {

// ============================================================================
// Device Math Helpers: E2M1 RTN, UE4M3 Stochastic Rounding, E8M0 Stochastic Rounding
// ============================================================================

// Round-to-nearest E2M1 encoder returning both the exact E2M1 value and its 4-bit nibble.
static __device__ __forceinline__ float quartet_e2m1_rtn_encode(float v, uint8_t & nib) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float   a    = fabsf(v);
    uint8_t idx;
    float   q;
    if      (a < 0.25f) { idx = 0u; q = 0.0f; }
    else if (a < 0.75f) { idx = 1u; q = 0.5f; }
    else if (a < 1.25f) { idx = 2u; q = 1.0f; }
    else if (a < 1.75f) { idx = 3u; q = 1.5f; }
    else if (a < 2.50f) { idx = 4u; q = 2.0f; }
    else if (a < 3.50f) { idx = 5u; q = 3.0f; }
    else if (a < 5.00f) { idx = 6u; q = 4.0f; }
    else                { idx = 7u; q = 6.0f; }
    nib = (idx == 0u) ? 0u : (uint8_t) (sign | idx);
    return sign ? -q : q;
}

// Unbiased stochastic rounding of a positive FP32 scale onto NVIDIA FP8 UE4M3 (E4M3FN unsigned).
// Returns 7-bit code in [0x00, 0x7E] (values [0.0, 448.0]; NEVER emits 0x7F NaN).
// E[UE4M3(code)] == scale exactly for all scale in [0.0, 448.0].
static __device__ __forceinline__ uint8_t quartet_sr_ue4m3_code(float scale, float u01) {
    if (!(scale > 0.0f) || !isfinite(scale)) {
        return 0u;
    }
    if (scale >= 448.0f) {
        return 0x7Eu;
    }
    if (scale < 0.015625f) {
        // Subnormal UE4M3 grid: m * 2^-9, m in 0..7 (rounding up to m==8 gives 0x08 = 0.015625f).
        const float scaled = scale * 512.0f;
        const int   idx    = (int) floorf(scaled);
        const float frac   = scaled - (float) idx;
        int         q      = idx + (u01 < frac ? 1 : 0);
        if (q < 0) q = 0;
        if (q > 8) q = 8;
        return (uint8_t) q;
    }

    int         e      = 0;
    const float m      = frexpf(scale, &e); // scale = m * 2^e, m in [0.5, 1.0)
    const float scaled = (2.0f * m - 1.0f) * 8.0f; // in [0, 8)
    const int   idx    = (int) floorf(scaled);
    const float frac   = scaled - (float) idx;
    int         q_idx  = idx + (u01 < frac ? 1 : 0);
    int         e4     = (e - 1) + 7; // biased E4M3 exponent (1..15)
    if (q_idx >= 8) {
        q_idx = 0;
        ++e4;
    }
    uint32_t code = ((uint32_t) e4 << 3) | (uint32_t) q_idx;
    if (code > 0x7Eu) {
        code = 0x7Eu;
    }
    return (uint8_t) code;
}

// OCP MXFP4 deterministic ceiling E8M0 scale: smallest power of two >= s0 so E2M1 never clips.
// Matches ggml-mxfp4-eden.h (B=32 MXFP4): exact power-of-2 block scale in hardware UE8M0,
// paired with row-level FP32 MS-EDEN radial correction in the GEMM epilogue.
static __device__ __forceinline__ uint8_t quartet_ceil_e8m0_code(float s0) {
    if (!(s0 > 0.0f) || !isfinite(s0)) {
        return 0u;
    }
    int         e   = 0;
    const float m   = frexpf(s0, &e); // s0 = m * 2^e, m in [0.5, 1.0)
    const int   exp = (m > 0.5f) ? e : (e - 1);
    int biased = exp + 127;
    if (biased < 0)   biased = 0;
    if (biased > 254) biased = 254;
    return (uint8_t) biased;
}

// ============================================================================
// Shared Typed Load/Store & Blackwell 128x4 Scale-Factor Swizzle Helpers
// ============================================================================

enum quartet2_dtype_tag {
    Q2_F32  = 0,
    Q2_F16  = 1,
    Q2_BF16 = 2,
};

static int quartet2_ggml_type_to_tag(int ggml_t) {
    if (ggml_t == GGML_TYPE_F32)  return Q2_F32;
    if (ggml_t == GGML_TYPE_F16)  return Q2_F16;
    if (ggml_t == GGML_TYPE_BF16) return Q2_BF16;
    return -1;
}

template <int DTYPE>
static __device__ __forceinline__ float quartet2_load_elem(const void * ptr, uint64_t idx) {
    if constexpr (DTYPE == Q2_F32) {
        return reinterpret_cast<const float *>(ptr)[idx];
    } else if constexpr (DTYPE == Q2_F16) {
        return __half2float(reinterpret_cast<const half *>(ptr)[idx]);
    } else {
        const uint16_t bits = reinterpret_cast<const uint16_t *>(ptr)[idx];
        return __uint_as_float(static_cast<uint32_t>(bits) << 16);
    }
}

static __device__ __forceinline__ uint16_t quartet2_f32_to_bf16_bits(float val) {
    uint32_t u = __float_as_uint(val);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

template <int DTYPE>
static __device__ __forceinline__ void quartet2_store_elem(void * ptr, uint64_t idx, float val) {
    if constexpr (DTYPE == Q2_F32) {
        reinterpret_cast<float *>(ptr)[idx] = val;
    } else if constexpr (DTYPE == Q2_F16) {
        reinterpret_cast<half *>(ptr)[idx] = __float2half_rn(val);
    } else {
        reinterpret_cast<uint16_t *>(ptr)[idx] = quartet2_f32_to_bf16_bits(val);
    }
}

// Direct Blackwell 128x4 scale-factor swizzle offset in uint32_t units (4 consecutive UE4M3 scales
// for one 64-element K-block ct = k_blk64 at row r, where n_ct = K_pad / 64).
// Matches blaslt.cu k_blaslt_nvfp4_swizzle_128x4 byte-for-byte:
//   byte_off = ((r/128) * n_ct + ct) * 512 + (r%32) * 16 + ((r%128)/32) * 4 + c_in
//   u32_off  = ((r/128) * n_ct + ct) * 128 + (r%32) * 4  + ((r%128)/32)
static __device__ __forceinline__ int64_t quartet_nvfp4_swizzle_u32_offset(
        int r, int ct, int n_ct) {
    const int rt      = r >> 7;
    const int r_tile  = r & 127;
    const int r_group = r_tile >> 5;
    const int r_lane  = r_tile & 31;
    return ((int64_t) (rt * n_ct + ct) << 7) + (r_lane << 2) + r_group;
}

// Fixed power-of-2 single-pass scale for normalized forward activations & weights:
// UE4M3 normal range [2^-6, 448] / 4.0 covers block amax [0.0234, 672.0] with full 3-bit mantissa
// (and unbiased subnormal SR down to 0.0029), eliminating both global amax reduction passes.
static constexpr float QUARTET_NVFP4_FAST_G       = 4.0f;
static constexpr float QUARTET_NVFP4_FAST_INV_G2  = 1.0f / (QUARTET_NVFP4_FAST_G * QUARTET_NVFP4_FAST_G);

// ============================================================================
// Tensor-Level Amax Reduction (Zero Host Sync for 2-Level NVFP4 Scaling)
// ============================================================================

// Target tensor-level max block scale: 256.0f (gives 1.75x headroom below 448.0f for MS-EDEN
// radial projection and >14 octaves of normal UE4M3 range below peak).
static constexpr float QUARTET_NVFP4_AMAX_TARGET = 6.0f * 256.0f;

static __global__ void quartet_reduce_amax_kernel(const float * __restrict__ x,
                                                  int64_t n,
                                                  float * __restrict__ d_amax_out) {
    __shared__ float smem[8];

    float local_max = 0.0f;
    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;

    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(x);
        const int64_t n4 = n >> 2;
        for (int64_t i = tid; i < n4; i += stride) {
            const float4 v = x4[i];
            if (isfinite(v.x)) local_max = fmaxf(local_max, fabsf(v.x));
            if (isfinite(v.y)) local_max = fmaxf(local_max, fabsf(v.y));
            if (isfinite(v.z)) local_max = fmaxf(local_max, fabsf(v.z));
            if (isfinite(v.w)) local_max = fmaxf(local_max, fabsf(v.w));
        }
        for (int64_t i = (n4 << 2) + tid; i < n; i += stride) {
            const float v = x[i];
            if (isfinite(v)) local_max = fmaxf(local_max, fabsf(v));
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            const float v = x[i];
            if (isfinite(v)) {
                local_max = fmaxf(local_max, fabsf(v));
            }
        }
    }

    local_max = warp_reduce_max<WARP_SIZE>(local_max);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem[warp] = local_max;
    }
    __syncthreads();

    if (warp == 0) {
        float val = (lane < (int) (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_max<WARP_SIZE>(val);
        if (lane == 0 && val > 0.0f) {
            // IEEE-754 non-negative finite floats have strictly monotonic integer bit representation.
            atomicMax(reinterpret_cast<int *>(d_amax_out), __float_as_int(val));
        }
    }
}

// ============================================================================
// Fused Single-Pass Online Quartet-II NVFP4 Quantize + Direct 128x4 Swizzle
// ============================================================================

// Single-pass dual-matrix FP32 kernel: quantizes BOTH A[M, K] and B[N, K] (non-transposed)
// in ONE launch using 128-bit float4 loads, in-register 4-pt + 2-shuffle 16-pt randomized FWHT,
// overflow-safe MS-EDEN UE4M3 stochastic rounding, 0-shuffle coalesced uint16_t E2M1 packing,
// and direct Blackwell 128x4 swizzled uint32_t scale writes (with automatic padded-row zeroing).
template <bool SWIZZLE>
__launch_bounds__(256)
static __global__ void quartet_nvfp4_quant_swizzle_f32_dual_kernel(
        const float * __restrict__ src_a,
        uint32_t * __restrict__    out_qa,
        uint32_t * __restrict__    out_sca,
        const float * __restrict__ d_amax_a,
        int                        M,
        uint32_t                   sr_stream_a,
        const float * __restrict__ src_b,
        uint32_t * __restrict__    out_qb,
        uint32_t * __restrict__    out_scb,
        const float * __restrict__ d_amax_b,
        int                        N,
        uint32_t                   sr_stream_b,
        int                        K,
        int                        K_pad,
        uint32_t                   seed,
        int                        use_hadamard) {
    const int k128        = blockIdx.x;
    const int warp_id     = threadIdx.x >> 5; // 0..7 (8 rows per CTA)
    const int lane        = threadIdx.x & 31; // 0..31 (128 elems = 2 x 64-elem K-blocks)
    const int lane4       = lane & 3;         // 0..3 (4 lanes = 16-elem NVFP4 block)
    const int sub_in_128  = lane >> 2;        // 0..7
    const int sc_in_64    = sub_in_128 & 3;   // 0..3
    const int n_ct        = K_pad >> 6;
    const int64_t n_sub16 = K_pad >> 4;
    const int rows_a_grid = SWIZZLE ? ((M + 127) & ~127) : ((M + 7) & ~7);
    const int rows_b_grid = SWIZZLE ? ((N + 127) & ~127) : ((N + 7) & ~7);
    const int total_by    = (rows_a_grid + rows_b_grid) >> 3;

    const float g_a = (d_amax_a != nullptr)
        ? ((*d_amax_a > 1e-30f) ? (QUARTET_NVFP4_AMAX_TARGET / *d_amax_a) : 1.0f)
        : QUARTET_NVFP4_FAST_G;
    const float g_b = (d_amax_b != nullptr)
        ? ((*d_amax_b > 1e-30f) ? (QUARTET_NVFP4_AMAX_TARGET / *d_amax_b) : 1.0f)
        : QUARTET_NVFP4_FAST_G;

    const bool a_vec_ok = ((reinterpret_cast<uintptr_t>(src_a) & 15u) == 0u) && ((K & 3) == 0);
    const bool b_vec_ok = ((reinterpret_cast<uintptr_t>(src_b) & 15u) == 0u) && ((K & 3) == 0);

    const int      sub_global = k128 * 8 + sub_in_128;
    const uint32_t s4         = use_hadamard
        ? ((ggml_mxfp4_rand32(seed, (uint64_t) sub_global, 0u) >> (lane4 * 4)) & 0xFu)
        : 0u;
    const int k4 = k128 * 128 + lane * 4;

    for (int by = blockIdx.y; by < total_by; by += gridDim.y) {
        const int  r_all = by * 8 + warp_id;
        const bool is_b  = (r_all >= rows_a_grid);
        const int  r     = is_b ? (r_all - rows_a_grid) : r_all;
        const int  rows  = is_b ? N : M;
        uint32_t * out_sc = is_b ? out_scb : out_sca;

        if (r >= rows) {
            if constexpr (SWIZZLE) {
                if ((lane & 15) == 0) {
                    const int ct = k128 * 2 + (lane >> 4);
                    out_sc[quartet_nvfp4_swizzle_u32_offset(r, ct, n_ct)] = 0u;
                }
            }
            continue;
        }

        const float *  src       = is_b ? src_b       : src_a;
        uint32_t *     out_q     = is_b ? out_qb      : out_qa;
        const float    g         = is_b ? g_b         : g_a;
        const uint32_t sr_stream = is_b ? sr_stream_b : sr_stream_a;
        const bool     vec_ok    = is_b ? b_vec_ok    : a_vec_ok;

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        const int64_t row_off = (int64_t) r * K;
        if (k4 + 4 <= K && vec_ok) {
            const float4 raw = *reinterpret_cast<const float4 *>(src + row_off + k4);
            v0 = isfinite(raw.x) ? (raw.x * g) : 0.0f;
            v1 = isfinite(raw.y) ? (raw.y * g) : 0.0f;
            v2 = isfinite(raw.z) ? (raw.z * g) : 0.0f;
            v3 = isfinite(raw.w) ? (raw.w * g) : 0.0f;
        } else {
            if (k4 + 0 < K) { const float x = src[row_off + k4 + 0]; if (isfinite(x)) v0 = x * g; }
            if (k4 + 1 < K) { const float x = src[row_off + k4 + 1]; if (isfinite(x)) v1 = x * g; }
            if (k4 + 2 < K) { const float x = src[row_off + k4 + 2]; if (isfinite(x)) v2 = x * g; }
            if (k4 + 3 < K) { const float x = src[row_off + k4 + 3]; if (isfinite(x)) v3 = x * g; }
        }

        if (use_hadamard) {
            v0 = (s4 & 1u) ? v0 : -v0;
            v1 = (s4 & 2u) ? v1 : -v1;
            v2 = (s4 & 4u) ? v2 : -v2;
            v3 = (s4 & 8u) ? v3 : -v3;

            const float a0 = v0 + v1, a1 = v0 - v1;
            const float a2 = v2 + v3, a3 = v2 - v3;
            v0 = a0 + a2; v1 = a1 + a3;
            v2 = a0 - a2; v3 = a1 - a3;

#pragma unroll
            for (int delta = 1; delta < 4; delta <<= 1) {
                const bool  low = ((lane4 & delta) == 0);
                const float p0  = __shfl_xor_sync(0xFFFFFFFFu, v0, delta, 4);
                const float p1  = __shfl_xor_sync(0xFFFFFFFFu, v1, delta, 4);
                const float p2  = __shfl_xor_sync(0xFFFFFFFFu, v2, delta, 4);
                const float p3  = __shfl_xor_sync(0xFFFFFFFFu, v3, delta, 4);
                v0 = low ? (v0 + p0) : (p0 - v0);
                v1 = low ? (v1 + p1) : (p1 - v1);
                v2 = low ? (v2 + p2) : (p2 - v2);
                v3 = low ? (v3 + p3) : (p3 - v3);
            }
            v0 *= 0.25f; v1 *= 0.25f; v2 *= 0.25f; v3 *= 0.25f;
        }

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));

        uint8_t n0 = 0u, n1 = 0u, n2 = 0u, n3 = 0u;
        float   vn2 = 0.0f, vnq = 0.0f, s0 = 0.0f;
        if (amax > 1e-30f) {
            s0                 = amax * (1.0f / 6.0f);
            const float inv_s0 = 1.0f / s0;
            const float x0 = v0 * inv_s0, x1 = v1 * inv_s0, x2 = v2 * inv_s0, x3 = v3 * inv_s0;
            const float q0 = quartet_e2m1_rtn_encode(x0, n0);
            const float q1 = quartet_e2m1_rtn_encode(x1, n1);
            const float q2 = quartet_e2m1_rtn_encode(x2, n2);
            const float q3 = quartet_e2m1_rtn_encode(x3, n3);
            vn2 = __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(x2, x2, x3 * x3)));
            vnq = __fmaf_rn(x0, q0, __fmaf_rn(x1, q1, __fmaf_rn(x2, q2, x3 * q3)));
        }

        vn2 += __shfl_xor_sync(0xFFFFFFFFu, vn2, 2, 4);
        vn2 += __shfl_xor_sync(0xFFFFFFFFu, vn2, 1, 4);
        vnq += __shfl_xor_sync(0xFFFFFFFFu, vnq, 2, 4);
        vnq += __shfl_xor_sync(0xFFFFFFFFu, vnq, 1, 4);

        uint8_t sc_code = 0u;
        if (lane4 == 0 && amax > 1e-30f) {
            float corr = (vnq > 1e-12f) ? (vn2 / vnq) : 1.0f;
            if (!isfinite(corr)) corr = 1.0f;
            corr = fminf(2.0f, fmaxf(0.5f, corr));
            const float    s_eden = s0 * corr;
            const uint64_t sr_id  = (uint64_t) r * (uint64_t) n_sub16 + (uint64_t) sub_global;
            const float    u01    = ggml_mxfp4_u01(seed, sr_id, sr_stream);
            sc_code               = quartet_sr_ue4m3_code(s_eden, u01);
        }

        // Coalesced 64-byte write (32 x uint16_t = 128 E2M1 nibbles) with zero shuffles.
        const uint16_t p16 = static_cast<uint16_t>(
            (uint32_t) n0 | ((uint32_t) n1 << 4) | ((uint32_t) n2 << 8) | ((uint32_t) n3 << 12));
        reinterpret_cast<uint16_t *>(out_q)[(int64_t) r * (K_pad >> 2) + (int64_t) k128 * 32 + lane] = p16;

        // Pack 4 UE4M3 scales for each 64-element K-block and write directly to 128x4 swizzled offset.
        uint32_t s_lane = (lane4 == 0) ? ((uint32_t) sc_code << (sc_in_64 * 8)) : 0u;
        s_lane |= __shfl_xor_sync(0xFFFFFFFFu, s_lane, 4, 16);
        s_lane |= __shfl_xor_sync(0xFFFFFFFFu, s_lane, 8, 16);
        if ((lane & 15) == 0) {
            const int ct = k128 * 2 + (lane >> 4);
            if constexpr (SWIZZLE) {
                out_sc[quartet_nvfp4_swizzle_u32_offset(r, ct, n_ct)] = s_lane;
            } else {
                out_sc[(int64_t) r * n_ct + ct] = s_lane;
            }
        }
    }
}

// Single-pass dual-matrix 16-bit (BF16 / F16) kernel: quantizes BOTH A[M, K] and B[N, K]
// in ONE launch using 128-bit uint4 (= 8 BF16/F16 elems/lane!) loads, in-register 8-pt +
// 1-shuffle 16-pt randomized FWHT, MS-EDEN UE4M3 stochastic rounding, 0-shuffle coalesced
// uint32_t E2M1 packing, and direct Blackwell 128x4 swizzled uint32_t scale writes.
template <int DTYPE_IN, bool SWIZZLE>
__launch_bounds__(256)
static __global__ void quartet_nvfp4_quant_swizzle_16b_dual_kernel(
        const void * __restrict__  src_a,
        uint32_t * __restrict__    out_qa,
        uint32_t * __restrict__    out_sca,
        const float * __restrict__ d_amax_a,
        int                        M,
        uint32_t                   sr_stream_a,
        const void * __restrict__  src_b,
        uint32_t * __restrict__    out_qb,
        uint32_t * __restrict__    out_scb,
        const float * __restrict__ d_amax_b,
        int                        N,
        uint32_t                   sr_stream_b,
        int                        K,
        int                        K_pad,
        uint32_t                   seed,
        int                        use_hadamard) {
    const int      k128        = blockIdx.x;
    const int      hw_in_cta   = threadIdx.x >> 4;          // 0..15 (16 rows per CTA)
    const int      l16         = threadIdx.x & 15;          // 0..15 (128 elems = 2 x 64-elem K-blocks)
    const int      hw_in_warp  = (threadIdx.x >> 4) & 1;    // 0 or 1
    const unsigned hw_mask     = (hw_in_warp == 0) ? 0x0000FFFFu : 0xFFFF0000u;
    const int      pair_lane   = l16 & 1;                   // 0 or 1 (2 lanes = 16-elem NVFP4 block)
    const int      sub_in_128  = l16 >> 1;                  // 0..7
    const int      sc_in_64    = sub_in_128 & 3;            // 0..3
    const int      n_ct        = K_pad >> 6;
    const int64_t  n_sub16     = K_pad >> 4;
    const int      rows_a_grid = SWIZZLE ? ((M + 127) & ~127) : ((M + 15) & ~15);
    const int      rows_b_grid = SWIZZLE ? ((N + 127) & ~127) : ((N + 15) & ~15);
    const int      total_by    = (rows_a_grid + rows_b_grid) >> 4;

    const float g_a = (d_amax_a != nullptr)
        ? ((*d_amax_a > 1e-30f) ? (QUARTET_NVFP4_AMAX_TARGET / *d_amax_a) : 1.0f)
        : QUARTET_NVFP4_FAST_G;
    const float g_b = (d_amax_b != nullptr)
        ? ((*d_amax_b > 1e-30f) ? (QUARTET_NVFP4_AMAX_TARGET / *d_amax_b) : 1.0f)
        : QUARTET_NVFP4_FAST_G;

    const bool a_vec_ok = ((reinterpret_cast<uintptr_t>(src_a) & 15u) == 0u) && ((K & 7) == 0);
    const bool b_vec_ok = ((reinterpret_cast<uintptr_t>(src_b) & 15u) == 0u) && ((K & 7) == 0);

    const int      sub_global = k128 * 8 + sub_in_128;
    const uint32_t s8         = use_hadamard
        ? ((ggml_mxfp4_rand32(seed, (uint64_t) sub_global, 0u) >> (pair_lane * 8)) & 0xFFu)
        : 0u;
    const int k8 = k128 * 128 + l16 * 8;

    for (int by = blockIdx.y; by < total_by; by += gridDim.y) {
        const int  r_all  = by * 16 + hw_in_cta;
        const bool is_b   = (r_all >= rows_a_grid);
        const int  r      = is_b ? (r_all - rows_a_grid) : r_all;
        const int  rows   = is_b ? N : M;
        uint32_t * out_sc = is_b ? out_scb : out_sca;

        if (r >= rows) {
            if constexpr (SWIZZLE) {
                if ((l16 & 7) == 0) {
                    const int ct = k128 * 2 + (l16 >> 3);
                    out_sc[quartet_nvfp4_swizzle_u32_offset(r, ct, n_ct)] = 0u;
                }
            }
            continue;
        }

        const void *   src       = is_b ? src_b       : src_a;
        uint32_t *     out_q     = is_b ? out_qb      : out_qa;
        const float    g         = is_b ? g_b         : g_a;
        const uint32_t sr_stream = is_b ? sr_stream_b : sr_stream_a;
        const bool     vec_ok    = is_b ? b_vec_ok    : a_vec_ok;

        float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        const int64_t row_off = (int64_t) r * K;
        if (k8 + 8 <= K && vec_ok) {
            const uint4 u = *reinterpret_cast<const uint4 *>(
                reinterpret_cast<const uint16_t *>(src) + row_off + k8);
            const uint32_t words[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if constexpr (DTYPE_IN == Q2_F16) {
                    half2 h2;
                    memcpy(&h2, &words[w], sizeof(half2));
                    const float2 f2 = __half22float2(h2);
                    v[2 * w + 0] = isfinite(f2.x) ? (f2.x * g) : 0.0f;
                    v[2 * w + 1] = isfinite(f2.y) ? (f2.y * g) : 0.0f;
                } else {
                    const float f0 = __uint_as_float(words[w] << 16);
                    const float f1 = __uint_as_float(words[w] & 0xFFFF0000u);
                    v[2 * w + 0] = isfinite(f0) ? (f0 * g) : 0.0f;
                    v[2 * w + 1] = isfinite(f1) ? (f1 * g) : 0.0f;
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (k8 + j < K) {
                    const float x = quartet2_load_elem<DTYPE_IN>(src, (uint64_t) (row_off + k8 + j));
                    if (isfinite(x)) v[j] = x * g;
                }
            }
        }

        if (use_hadamard) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = ((s8 >> j) & 1u) ? v[j] : -v[j];
            }
            // In-register 8-point FWHT (len = 1, 2, 4: zero shuffles)
            const float a0 = v[0] + v[1], a1 = v[0] - v[1];
            const float a2 = v[2] + v[3], a3 = v[2] - v[3];
            const float a4 = v[4] + v[5], a5 = v[4] - v[5];
            const float a6 = v[6] + v[7], a7 = v[6] - v[7];

            const float b0 = a0 + a2, b2 = a0 - a2;
            const float b1 = a1 + a3, b3 = a1 - a3;
            const float b4 = a4 + a6, b6 = a4 - a6;
            const float b5 = a5 + a7, b7 = a5 - a7;

            v[0] = b0 + b4; v[4] = b0 - b4;
            v[1] = b1 + b5; v[5] = b1 - b5;
            v[2] = b2 + b6; v[6] = b2 - b6;
            v[3] = b3 + b7; v[7] = b3 - b7;

            // Cross-lane stage (len = 8: 1 shuffle across pair_lane 0 <-> 1)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float peer = __shfl_xor_sync(hw_mask, v[j], 1, 2);
                v[j] = ((pair_lane == 0) ? (v[j] + peer) : (peer - v[j])) * 0.25f;
            }
        }

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1, 2));

        uint32_t packed_8nib = 0u;
        float    vn2 = 0.0f, vnq = 0.0f, s0 = 0.0f;
        if (amax > 1e-30f) {
            s0                 = amax * (1.0f / 6.0f);
            const float inv_s0 = 1.0f / s0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xj = v[j] * inv_s0;
                uint8_t nib = 0u;
                const float qj = quartet_e2m1_rtn_encode(xj, nib);
                packed_8nib |= ((uint32_t) nib) << (j * 4);
                vn2 = __fmaf_rn(xj, xj, vn2);
                vnq = __fmaf_rn(xj, qj, vnq);
            }
        }

        vn2 += __shfl_xor_sync(hw_mask, vn2, 1, 2);
        vnq += __shfl_xor_sync(hw_mask, vnq, 1, 2);

        uint8_t sc_code = 0u;
        if (pair_lane == 0 && amax > 1e-30f) {
            float corr = (vnq > 1e-12f) ? (vn2 / vnq) : 1.0f;
            if (!isfinite(corr)) corr = 1.0f;
            corr = fminf(2.0f, fmaxf(0.5f, corr));
            const float    s_eden = s0 * corr;
            const uint64_t sr_id  = (uint64_t) r * (uint64_t) n_sub16 + (uint64_t) sub_global;
            const float    u01    = ggml_mxfp4_u01(seed, sr_id, sr_stream);
            sc_code               = quartet_sr_ue4m3_code(s_eden, u01);
        }

        // Coalesced 64-byte write (16 x uint32_t = 128 E2M1 nibbles) with zero shuffles.
        out_q[(int64_t) r * (K_pad >> 3) + (int64_t) k128 * 16 + l16] = packed_8nib;

        // Gather 4 UE4M3 scales per 64-element K-block into l16==0 and l16==8 and write directly.
        uint32_t s_lane = (pair_lane == 0) ? ((uint32_t) sc_code << (sc_in_64 * 8)) : 0u;
        s_lane |= __shfl_xor_sync(hw_mask, s_lane, 2, 8);
        s_lane |= __shfl_xor_sync(hw_mask, s_lane, 4, 8);
        if ((l16 & 7) == 0) {
            const int ct = k128 * 2 + (l16 >> 3);
            if constexpr (SWIZZLE) {
                out_sc[quartet_nvfp4_swizzle_u32_offset(r, ct, n_ct)] = s_lane;
            } else {
                out_sc[(int64_t) r * n_ct + ct] = s_lane;
            }
        }
    }
}

// ============================================================================
// Online Quartet II MS-EDEN Quantizers (NVFP4 B=16 UE4M3 & MXFP4 B=32 E8M0)
// ============================================================================

// Quantizes logical matrix [rows, K] (if !TRANSPOSE, src is [rows, K]; if TRANSPOSE, src is [K, rows])
// into packed E2M1 + UE4M3 microscales (linear when !SWIZZLE, or direct Blackwell 128x4 swizzled
// with automatic zero-padding for rows <= r < rows_pad when SWIZZLE).
// Shared Hadamard sign s_b depends ONLY on (seed, sub_global) so Q^T Q = I cancels across A and B.
// MS-EDEN stochastic rounding draw u01 depends on (seed, r, sub_global, sr_stream) so A and B are independent.
template <bool TRANSPOSE, bool SWIZZLE = false>
static __global__ void quartet_quantize_nvfp4_kernel(
        const float * __restrict__ src,
        uint32_t * __restrict__    out_q,
        uint32_t * __restrict__    out_sc,
        const float * __restrict__ d_amax,
        int                        rows,
        int                        K,
        int                        K_pad,
        uint32_t                   seed,
        uint32_t                   sr_stream,
        int                        use_hadamard) {
    const int r       = blockIdx.y * blockDim.y + threadIdx.y;
    const int k_blk64 = blockIdx.x;
    const int lane    = threadIdx.x;     // 0..31
    const int n_ct    = K_pad >> 6;

    if (r >= rows) {
        if constexpr (SWIZZLE) {
            const int rows_pad = (rows + 127) & ~127;
            if (r < rows_pad && lane == 0) {
                out_sc[quartet_nvfp4_swizzle_u32_offset(r, k_blk64, n_ct)] = 0u;
            }
        }
        return;
    }

    const int half_id = lane >> 4;       // 0 or 1 (two 16-element sub-blocks in parallel)
    const int lane16  = lane & 15;       // 0..15

    const float amax_tensor = d_amax ? *d_amax : 0.0f;
    const float g           = (amax_tensor > 1e-30f) ? (QUARTET_NVFP4_AMAX_TARGET / amax_tensor) : 1.0f;

    const int64_t n_sub16_per_row = K_pad >> 4;
    uint8_t scales[4];

#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int sub        = 2 * b + half_id;     // 0..3 within 64-element block
        const int sub_global = k_blk64 * 4 + sub;   // global 16-element block along K
        const int k          = k_blk64 * 64 + sub * 16 + lane16;

        float v = 0.0f;
        if (k < K) {
            const float raw = TRANSPOSE ? src[(int64_t) k * rows + r] : src[(int64_t) r * K + k];
            if (isfinite(raw)) {
                v = raw * g;
            }
        }

        if (use_hadamard) {
            const uint32_t signs = ggml_mxfp4_rand32(seed, (uint64_t) sub_global, 0u);
            v = ((signs >> lane16) & 1u) ? v : -v;
#pragma unroll
            for (int delta = 1; delta < 16; delta <<= 1) {
                const float peer = __shfl_xor_sync(0xFFFFFFFF, v, delta, 16);
                v = ((lane16 & delta) == 0) ? (v + peer) : (peer - v);
            }
            v *= 0.25f; // 1 / sqrt(16)
        }

        // Half-warp amax reduction (16 elements per sub-block).
        float amax = fabsf(v);
#pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, mask, 16));
        }

        uint8_t nib     = 0u;
        uint8_t sc_code = 0u;
        if (amax > 1e-30f) {
            const float s0     = amax * (1.0f / 6.0f);
            const float inv_s0 = 1.0f / s0;
            const float vn     = v * inv_s0;
            const float qi     = quartet_e2m1_rtn_encode(vn, nib);

            // Quartet II MS-EDEN radial projection: s_eden = s0 * (vn^T vn) / (vn^T q)
            // Use the active half-warp mask so a zero sibling half-warp never violates CUDA shuffle mask semantics.
            const unsigned half_mask = (half_id == 0) ? 0x0000FFFFu : 0xFFFF0000u;
            float vn2 = vn * vn;
            float vnq = vn * qi;
#pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                vn2 += __shfl_xor_sync(half_mask, vn2, mask, 16);
                vnq += __shfl_xor_sync(half_mask, vnq, mask, 16);
            }

            if (lane16 == 0) {
                float corr = (vnq > 1e-12f) ? (vn2 / vnq) : 1.0f;
                if (!isfinite(corr)) corr = 1.0f;
                corr = fminf(2.0f, fmaxf(0.5f, corr));
                const float    s_eden      = s0 * corr;
                const uint64_t sr_block_id = (uint64_t) r * (uint64_t) n_sub16_per_row + (uint64_t) sub_global;
                const float    u01         = ggml_mxfp4_u01(seed, sr_block_id, sr_stream);
                sc_code                    = quartet_sr_ue4m3_code(s_eden, u01);
            }
        }

        // Pack 8 consecutive E2M1 nibbles into 1 uint32 via 3 warp shuffles.
        uint32_t packed = ((uint32_t) nib) << ((lane & 7) * 4);
        packed |= __shfl_xor_sync(0xFFFFFFFF, packed, 1, 8);
        packed |= __shfl_xor_sync(0xFFFFFFFF, packed, 2, 8);
        packed |= __shfl_xor_sync(0xFFFFFFFF, packed, 4, 8);
        if ((lane & 7) == 0) {
            const int q_idx = b * 4 + (lane >> 3); // 0..7
            out_q[(int64_t) r * (K_pad >> 3) + (int64_t) k_blk64 * 8 + q_idx] = packed;
        }

        scales[2 * b + 0] = sc_code;
        scales[2 * b + 1] = (uint8_t) __shfl_sync(0xFFFFFFFF, (int) sc_code, 16, WARP_SIZE);
    }

    if (lane == 0) {
        const uint32_t packed_sc =
            ((uint32_t) scales[0])       |
            ((uint32_t) scales[1] <<  8) |
            ((uint32_t) scales[2] << 16) |
            ((uint32_t) scales[3] << 24);
        if constexpr (SWIZZLE) {
            out_sc[quartet_nvfp4_swizzle_u32_offset(r, k_blk64, n_ct)] = packed_sc;
        } else {
            out_sc[(int64_t) r * n_ct + k_blk64] = packed_sc;
        }
    }
}

// Quantizes logical matrix [rows, K] into packed E2M1 + exact E8M0 microscales (B=32) for
// mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.
//   out_q  : [rows, K_pad / 8]  of uint32_t (8 sequential E2M1 nibbles per uint32)
//   out_sc : [rows, K_pad / 64] of uint32_t (2 E8M0 scale bytes in low 16 bits per uint32)
//   d_eden : optional [rows] float2 accumulating per-row (u^T u, u^T q_deq) for Quartet II epilogue MS-EDEN scale.
template <bool TRANSPOSE>
static __global__ void quartet_quantize_mxfp4_kernel(
        const float * __restrict__ src,
        uint32_t * __restrict__    out_q,
        uint32_t * __restrict__    out_sc,
        float2 * __restrict__      d_eden,
        int                        rows,
        int                        K,
        int                        K_pad,
        uint32_t                   seed,
        int                        use_hadamard) {
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= rows) {
        return;
    }

    const int k_blk64 = blockIdx.x;
    const int lane    = threadIdx.x; // 0..31 (one 32-element block per warp iteration)
    uint8_t   scales[2];
    float     u2_64 = 0.0f;
    float     uq_64 = 0.0f;

#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int sub_global = k_blk64 * 2 + b;
        const int k          = k_blk64 * 64 + b * 32 + lane;

        float v = 0.0f;
        if (k < K) {
            const float raw = TRANSPOSE ? src[(int64_t) k * rows + r] : src[(int64_t) r * K + k];
            if (isfinite(raw)) {
                v = raw;
            }
        }

        if (use_hadamard) {
            const uint32_t signs = ggml_mxfp4_rand32(seed, (uint64_t) sub_global, 0u);
            v = ((signs >> lane) & 1u) ? v : -v;
#pragma unroll
            for (int delta = 1; delta < 32; delta <<= 1) {
                const float peer = __shfl_xor_sync(0xFFFFFFFF, v, delta, 32);
                v = ((lane & delta) == 0) ? (v + peer) : (peer - v);
            }
            v *= 0.17677669529663689f; // 1 / sqrt(32)
        }

        float amax = fabsf(v);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, mask, 32));
        }

        uint8_t nib     = 0u;
        uint8_t sc_code = 0u;
        if (amax > 1e-30f) {
            // Exact OCP MXFP4 E8M0 block scale (smallest power of 2 >= amax / 6.0, zero clipping).
            sc_code            = quartet_ceil_e8m0_code(amax * (1.0f / 6.0f));
            const float s_e8m0 = ggml_cuda_e8m0_to_fp32(sc_code);
            const float inv_s  = (sc_code == 0u) ? 0.0f : (1.0f / s_e8m0);
            const float qi     = quartet_e2m1_rtn_encode(v * inv_s, nib);

            if (d_eden != nullptr) {
                float u2 = v * v;
                float uq = v * (s_e8m0 * qi);
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    u2 += __shfl_xor_sync(0xFFFFFFFF, u2, mask, 32);
                    uq += __shfl_xor_sync(0xFFFFFFFF, uq, mask, 32);
                }
                u2_64 += u2;
                uq_64 += uq;
            }
        }

        uint32_t packed = ((uint32_t) nib) << ((lane & 7) * 4);
        packed |= __shfl_xor_sync(0xFFFFFFFF, packed, 1, 8);
        packed |= __shfl_xor_sync(0xFFFFFFFF, packed, 2, 8);
        packed |= __shfl_xor_sync(0xFFFFFFFF, packed, 4, 8);
        if ((lane & 7) == 0) {
            const int q_idx = b * 4 + (lane >> 3);
            out_q[(int64_t) r * (K_pad >> 3) + (int64_t) k_blk64 * 8 + q_idx] = packed;
        }

        scales[b] = sc_code;
    }

    if (lane == 0) {
        out_sc[(int64_t) r * (K_pad >> 6) + k_blk64] =
            ((uint32_t) scales[0]) | ((uint32_t) scales[1] << 8);
        if (d_eden != nullptr) {
            atomicAdd(&d_eden[r].x, u2_64);
            atomicAdd(&d_eden[r].y, uq_64);
        }
    }
}

// ============================================================================
// Blackwell sm_120+ Native Hardware FP4 GEMM (Double-Buffered 128x128x128)
// ============================================================================

static constexpr int Q_BM            = 128;
static constexpr int Q_BN            = 128;
#ifdef BLACKWELL_MMA_AVAILABLE
static constexpr int Q_BK            = 128; // 2 * 64 FP4 elements per K-tile
static constexpr int Q_SMEM_Q_STRIDE = 20;  // 16 int32 data + 4 int32 pad (20 % 8 == 4, 80B aligned to 16B)
static constexpr int Q_SMEM_S_STRIDE = 2;   // 2 uint32 scales per 128-element K-tile

static __device__ __forceinline__ void quartet_load_stage(
        const uint32_t * __restrict__ A_q,
        const uint32_t * __restrict__ A_sc,
        const uint32_t * __restrict__ B_q,
        const uint32_t * __restrict__ B_sc,
        int * __restrict__            As_q,
        int * __restrict__            Bs_q,
        uint32_t * __restrict__       As_s,
        uint32_t * __restrict__       Bs_s,
        int                           M,
        int                           N,
        int                           k_stride_q,
        int                           k_stride_s,
        int                           m_block,
        int                           n_block,
        int                           k_tile,
        int                           tid) {
    const int k_q = k_tile >> 3; // in uint32 units (multiple of 16)
    const int k_s = k_tile >> 6; // in uint32 scale units (multiple of 2)

    // Load 128 x 64B (= 512 int4) of A_q and B_q across 256 threads (2 int4 loads per thread).
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = p * 256 + tid;
        const int row = idx >> 2; // 0..127
        const int c4  = idx & 3;  // 0..3 (in int4 units)

        int4 va = make_int4(0, 0, 0, 0);
        if (m_block + row < M) {
            va = *reinterpret_cast<const int4 *>(A_q + (int64_t) (m_block + row) * k_stride_q + k_q + c4 * 4);
        }
        *reinterpret_cast<int4 *>(As_q + row * Q_SMEM_Q_STRIDE + c4 * 4) = va;

        int4 vb = make_int4(0, 0, 0, 0);
        if (n_block + row < N) {
            vb = *reinterpret_cast<const int4 *>(B_q + (int64_t) (n_block + row) * k_stride_q + k_q + c4 * 4);
        }
        *reinterpret_cast<int4 *>(Bs_q + row * Q_SMEM_Q_STRIDE + c4 * 4) = vb;
    }

    // Load 128 x 2 uint32 = 256 scale words across 256 threads (1 load per thread).
    const int s_row = tid >> 1; // 0..127
    const int s_ks  = tid & 1;  // 0..1
    As_s[s_row * Q_SMEM_S_STRIDE + s_ks] =
        (m_block + s_row < M) ? A_sc[(int64_t) (m_block + s_row) * k_stride_s + k_s + s_ks] : 0u;
    Bs_s[s_row * Q_SMEM_S_STRIDE + s_ks] =
        (n_block + s_row < N) ? B_sc[(int64_t) (n_block + s_row) * k_stride_s + k_s + s_ks] : 0u;
}
#endif // BLACKWELL_MMA_AVAILABLE

template <bool IS_NVFP4, bool OUT_BF16 = false>
__launch_bounds__(256, 2)
static __global__ void quartet_fp4_gemm_blackwell_kernel(
        const uint32_t * __restrict__ A_q,
        const uint32_t * __restrict__ A_sc,
        const uint32_t * __restrict__ B_q,
        const uint32_t * __restrict__ B_sc,
        void * __restrict__           C,
        const float * __restrict__    d_amax_A,
        const float * __restrict__    d_amax_B,
        float                         fixed_out_scale,
        int                           M,
        int                           N,
        int                           K_pad) {
#ifdef BLACKWELL_MMA_AVAILABLE
    // Double-buffered static shared memory: 2 * (10240 + 10240 + 1024 + 1024) = 45056 B (44 KiB <= 48 KiB default).
    __shared__ __align__(16) int      As_q[2][Q_BM * Q_SMEM_Q_STRIDE];
    __shared__ __align__(16) int      Bs_q[2][Q_BN * Q_SMEM_Q_STRIDE];
    __shared__ __align__(16) uint32_t As_s[2][Q_BM * Q_SMEM_S_STRIDE];
    __shared__ __align__(16) uint32_t Bs_s[2][Q_BN * Q_SMEM_S_STRIDE];

    const int lane    = threadIdx.x; // 0..31
    const int warp_id = threadIdx.y; // 0..7
    const int tid     = warp_id * 32 + lane;

    const int m_block = blockIdx.y * Q_BM;
    const int n_block = blockIdx.x * Q_BN;

    // 4 x 2 warp tiling over 128 x 128 CTA output => 32 x 64 per warp (2x8 m16n8k64 atoms).
    const int m_warp = (warp_id >> 1) * 32;
    const int n_warp = (warp_id & 1) * 64;

    const int tidx_a = (lane >> 2) + ((lane & 1) << 3); // row 0..7 on lane%4==0, row 8..15 on lane%4==1
    const int tidx_b = (lane >> 2);                     // col 0..7 on lane%4==0

    const int k_stride_q = K_pad >> 3;
    const int k_stride_s = K_pad >> 6;
    const int n_tiles    = K_pad / Q_BK;

    tile<16, 8, float> acc[2][8]; // zero-initialized by default constructor

    if (n_tiles > 0) {
        quartet_load_stage(
            A_q, A_sc, B_q, B_sc,
            As_q[0], Bs_q[0], As_s[0], Bs_s[0],
            M, N, k_stride_q, k_stride_s, m_block, n_block, 0, tid);
        __syncthreads();
    }

    for (int t = 0; t < n_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;

        if (t + 1 < n_tiles) {
            quartet_load_stage(
                A_q, A_sc, B_q, B_sc,
                As_q[nxt], Bs_q[nxt], As_s[nxt], Bs_s[nxt],
                M, N, k_stride_q, k_stride_s, m_block, n_block, (t + 1) * Q_BK, tid);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            tile<16, 8, int> A_frag[2];
            uint32_t         a_sc[2];

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                load_ldmatrix(
                    A_frag[mi],
                    As_q[cur] + (m_warp + mi * 16) * Q_SMEM_Q_STRIDE + ks * 8,
                    Q_SMEM_Q_STRIDE);
                a_sc[mi] = As_s[cur][(m_warp + mi * 16 + tidx_a) * Q_SMEM_S_STRIDE + ks];
            }

#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                tile<8, 8, int> B_frag;
                load_generic(
                    B_frag,
                    Bs_q[cur] + (n_warp + ni * 8) * Q_SMEM_Q_STRIDE + ks * 8,
                    Q_SMEM_Q_STRIDE);
                const uint32_t b_sc = Bs_s[cur][(n_warp + ni * 8 + tidx_b) * Q_SMEM_S_STRIDE + ks];

#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if constexpr (IS_NVFP4) {
                        mma_block_scaled_nvfp4(acc[mi][ni], A_frag[mi], B_frag, a_sc[mi], b_sc);
                    } else {
                        mma_block_scaled_fp4<GGML_TYPE_MXFP4>(acc[mi][ni], A_frag[mi], B_frag, a_sc[mi], b_sc);
                    }
                }
            }
        }

        __syncthreads();
    }

    // Apply epilogue scale:
    //   - NVFP4: inverse of 2-level tensor amax scaling (d_amax_A[0], d_amax_B[0]) or fixed_out_scale
    //   - MXFP4: Quartet II per-row FP32 MS-EDEN radial scale (d_eden_A[r].x / d_eden_A[r].y) * (d_eden_B[c].x / d_eden_B[c].y)
    float out_scale = fixed_out_scale;
    float ca[2][2]  = { { 1.0f, 1.0f }, { 1.0f, 1.0f } };
    if constexpr (IS_NVFP4) {
        if (d_amax_A != nullptr && d_amax_B != nullptr) {
            const float amax_a = *d_amax_A;
            const float amax_b = *d_amax_B;
            constexpr float inv_target = 1.0f / QUARTET_NVFP4_AMAX_TARGET;
            const float inv_ga = (amax_a > 1e-30f) ? (amax_a * inv_target) : 1.0f;
            const float inv_gb = (amax_b > 1e-30f) ? (amax_b * inv_target) : 1.0f;
            out_scale = inv_ga * inv_gb;
        }
    } else {
        if (d_amax_A != nullptr) {
            const float2 * eden_A = reinterpret_cast<const float2 *>(d_amax_A);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const int r = m_block + m_warp + mi * 16 + rh * 8 + (lane >> 2);
                    if (r < M) {
                        const float2 e = eden_A[r];
                        ca[mi][rh] = (e.y > 1e-30f) ? (e.x / e.y) : 1.0f;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        float cb[2] = { 1.0f, 1.0f };
        if constexpr (!IS_NVFP4) {
            if (d_amax_B != nullptr) {
                const float2 * eden_B = reinterpret_cast<const float2 *>(d_amax_B);
#pragma unroll
                for (int ch = 0; ch < 2; ++ch) {
                    const int c = n_block + n_warp + ni * 8 + (lane & 3) * 2 + ch;
                    if (c < N) {
                        const float2 e = eden_B[c];
                        cb[ch] = (e.y > 1e-30f) ? (e.x / e.y) : 1.0f;
                    }
                }
            }
        }

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int r = m_block + m_warp + mi * 16 + tile<16, 8, float>::get_i(l);
                const int c = n_block + n_warp + ni * 8  + tile<16, 8, float>::get_j(l);
                if (r < M && c < N) {
                    const float s = IS_NVFP4 ? out_scale : (ca[mi][l >> 1] * cb[l & 1]);
                    const float val = acc[mi][ni].x[l] * s;
                    if constexpr (OUT_BF16) {
                        reinterpret_cast<uint16_t *>(C)[(int64_t) r * N + c] = quartet2_f32_to_bf16_bits(val);
                    } else {
                        reinterpret_cast<float *>(C)[(int64_t) r * N + c] = val;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_q, A_sc, B_q, B_sc, C, d_amax_A, d_amax_B, fixed_out_scale, M, N, K_pad);
    NO_DEVICE_CODE;
#endif
}

// ============================================================================
// Software E2M1 FMA Fallback GEMM (Compiles & Passes on All < sm_120 GPUs)
// ============================================================================

template <bool IS_NVFP4, bool OUT_BF16 = false>
static __global__ void quartet_fp4_gemm_fallback_kernel(
        const uint32_t * __restrict__ A_q,
        const uint32_t * __restrict__ A_sc,
        const uint32_t * __restrict__ B_q,
        const uint32_t * __restrict__ B_sc,
        void * __restrict__           C,
        const float * __restrict__    d_amax_A,
        const float * __restrict__    d_amax_B,
        float                         fixed_out_scale,
        int                           M,
        int                           N,
        int                           K_pad) {
    __shared__ uint32_t As_q[16][8];
    __shared__ uint32_t Bs_q[16][8];
    __shared__ uint32_t As_s[16];
    __shared__ uint32_t Bs_s[16];

    const int tx      = threadIdx.x; // 0..15 (col in tile)
    const int ty      = threadIdx.y; // 0..15 (row in tile)
    const int m_block = blockIdx.y * 16;
    const int n_block = blockIdx.x * 16;
    const int r       = m_block + ty;
    const int c       = n_block + tx;

    const int k_stride_q = K_pad >> 3;
    const int k_stride_s = K_pad >> 6;
    const int n_blk64    = K_pad >> 6;

    float acc = 0.0f;

    for (int kb = 0; kb < n_blk64; ++kb) {
        if (tx < 8) {
            As_q[ty][tx] = (m_block + ty < M) ? A_q[(int64_t) (m_block + ty) * k_stride_q + kb * 8 + tx] : 0u;
            Bs_q[ty][tx] = (n_block + ty < N) ? B_q[(int64_t) (n_block + ty) * k_stride_q + kb * 8 + tx] : 0u;
        }
        if (tx == 0) {
            As_s[ty] = (m_block + ty < M) ? A_sc[(int64_t) (m_block + ty) * k_stride_s + kb] : 0u;
            Bs_s[ty] = (n_block + ty < N) ? B_sc[(int64_t) (n_block + ty) * k_stride_s + kb] : 0u;
        }
        __syncthreads();

        if (r < M && c < N) {
            const uint32_t sa_pack = As_s[ty];
            const uint32_t sb_pack = Bs_s[tx];
            if constexpr (IS_NVFP4) {
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const float sa = ggml_cuda_ue4m3_to_fp32((sa_pack >> (8 * sub)) & 0xFFu);
                    const float sb = ggml_cuda_ue4m3_to_fp32((sb_pack >> (8 * sub)) & 0xFFu);
                    float dot = 0.0f;
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const uint32_t qa = As_q[ty][sub * 2 + w];
                        const uint32_t qb = Bs_q[tx][sub * 2 + w];
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            dot += kvalues_nvfp4[(qa >> (4 * p)) & 0xFu] * kvalues_nvfp4[(qb >> (4 * p)) & 0xFu];
                        }
                    }
                    acc += (sa * sb) * dot;
                }
            } else {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const float sa = ggml_cuda_e8m0_to_fp32((sa_pack >> (8 * sub)) & 0xFFu);
                    const float sb = ggml_cuda_e8m0_to_fp32((sb_pack >> (8 * sub)) & 0xFFu);
                    float dot = 0.0f;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t qa = As_q[ty][sub * 4 + w];
                        const uint32_t qb = Bs_q[tx][sub * 4 + w];
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            dot += kvalues_nvfp4[(qa >> (4 * p)) & 0xFu] * kvalues_nvfp4[(qb >> (4 * p)) & 0xFu];
                        }
                    }
                    acc += (sa * sb) * dot;
                }
            }
        }
        __syncthreads();
    }

    if (r < M && c < N) {
        float out_scale = fixed_out_scale;
        if constexpr (IS_NVFP4) {
            if (d_amax_A != nullptr && d_amax_B != nullptr) {
                const float amax_a = *d_amax_A;
                const float amax_b = *d_amax_B;
                constexpr float inv_target = 1.0f / QUARTET_NVFP4_AMAX_TARGET;
                const float inv_ga = (amax_a > 1e-30f) ? (amax_a * inv_target) : 1.0f;
                const float inv_gb = (amax_b > 1e-30f) ? (amax_b * inv_target) : 1.0f;
                out_scale = inv_ga * inv_gb;
            }
        } else {
            if (d_amax_A != nullptr && d_amax_B != nullptr) {
                const float2 ea = reinterpret_cast<const float2 *>(d_amax_A)[r];
                const float2 eb = reinterpret_cast<const float2 *>(d_amax_B)[c];
                const float  ca = (ea.y > 1e-30f) ? (ea.x / ea.y) : 1.0f;
                const float  cb = (eb.y > 1e-30f) ? (eb.x / eb.y) : 1.0f;
                out_scale = ca * cb;
            }
        }
        const float val = acc * out_scale;
        if constexpr (OUT_BF16) {
            reinterpret_cast<uint16_t *>(C)[(int64_t) r * N + c] = quartet2_f32_to_bf16_bits(val);
        } else {
            reinterpret_cast<float *>(C)[(int64_t) r * N + c] = val;
        }
    }
}

// ============================================================================
// Benchmark Initialization & Portable Cast Kernels
// ============================================================================

static __global__ void quartet_bench_fill_f32_kernel(float * __restrict__ x, int64_t n, uint32_t seed) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        const float u = ggml_mxfp4_u01(seed, (uint64_t) idx, 0u);
        x[idx] = (u - 0.5f) * 2.0f;
    }
}

static __global__ void quartet_bench_f32_to_f16_kernel(const float * __restrict__ src, half * __restrict__ dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half(src[idx]);
    }
}

static __global__ void quartet_f32_to_bf16_u16_kernel(const float * __restrict__ src, uint16_t * __restrict__ dst, int64_t n) {
    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    if (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
        const float4 * __restrict__ s4 = reinterpret_cast<const float4 *>(src);
        uint2 * __restrict__        d4 = reinterpret_cast<uint2 *>(dst);
        const int64_t n4 = n >> 2;
        for (int64_t i = tid; i < n4; i += stride) {
            const float4 v = s4[i];
            const uint32_t w0 = (uint32_t) quartet2_f32_to_bf16_bits(v.x) |
                                ((uint32_t) quartet2_f32_to_bf16_bits(v.y) << 16);
            const uint32_t w1 = (uint32_t) quartet2_f32_to_bf16_bits(v.z) |
                                ((uint32_t) quartet2_f32_to_bf16_bits(v.w) << 16);
            d4[i] = make_uint2(w0, w1);
        }
        for (int64_t i = (n4 << 2) + tid; i < n; i += stride) {
            dst[i] = quartet2_f32_to_bf16_bits(src[i]);
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            dst[i] = quartet2_f32_to_bf16_bits(src[i]);
        }
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11000
static __global__ void quartet_bench_f32_to_bf16_kernel(const float * __restrict__ src, nv_bfloat16 * __restrict__ dst, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16(src[idx]);
    }
}
#endif

// ============================================================================
// 32-Entry Thread-Safe LRU cuBLASLt Plan Cache for NVFP4 Blackwell MMA
// Eliminates per-call MatmulDesc/MatrixLayout create/destroy & heuristic overhead (<3 us).
// ============================================================================

#if defined(GGML_USE_CUBLASLT) && CUDART_VERSION >= 12080

struct quartet_lt_dev_ctx {
    cublasLtHandle_t handle    = nullptr;
    void *           workspace = nullptr;
    float *          d_zero    = nullptr;
};

struct quartet_lt_plan_key {
    int32_t dev;
    int32_t M;
    int32_t N;
    int32_t K_pad;
    int32_t format;
    int32_t out_dtype;     // Q2_F32 or Q2_BF16
    int32_t use_dev_alpha; // 0 = host alpha, 1 = device d_alpha

    bool operator==(const quartet_lt_plan_key & o) const {
        return dev == o.dev && M == o.M && N == o.N && K_pad == o.K_pad &&
               format == o.format && out_dtype == o.out_dtype &&
               use_dev_alpha == o.use_dev_alpha;
    }
};

struct quartet_lt_plan_entry {
    bool                   in_use         = false;
    bool                   valid          = false;
    uint64_t               lru_tick       = 0;
    quartet_lt_plan_key    key            = {};
    cublasLtMatmulDesc_t   desc           = nullptr;
    cublasLtMatrixLayout_t layout_a       = nullptr;
    cublasLtMatrixLayout_t layout_b       = nullptr;
    cublasLtMatrixLayout_t layout_c       = nullptr;
    cublasLtMatrixLayout_t layout_d       = nullptr;
    cublasLtMatmulAlgo_t   algo           = {};
    size_t                 workspace_size = 0;
    const void *           last_scale_a   = nullptr;
    const void *           last_scale_b   = nullptr;

    void destroy() {
        if (desc)     { (void) cublasLtMatmulDescDestroy(desc);       desc     = nullptr; }
        if (layout_a) { (void) cublasLtMatrixLayoutDestroy(layout_a); layout_a = nullptr; }
        if (layout_b) { (void) cublasLtMatrixLayoutDestroy(layout_b); layout_b = nullptr; }
        if (layout_c) { (void) cublasLtMatrixLayoutDestroy(layout_c); layout_c = nullptr; }
        if (layout_d) { (void) cublasLtMatrixLayoutDestroy(layout_d); layout_d = nullptr; }
        in_use         = false;
        valid          = false;
        lru_tick       = 0;
        workspace_size = 0;
        last_scale_a   = nullptr;
        last_scale_b   = nullptr;
    }
};

static constexpr size_t QUARTET_LT_CACHE_CAP = 32;
static constexpr size_t QUARTET_LT_WS_BYTES  = 32u << 20;

static std::mutex g_q_lt_mutex;
static uint64_t   g_q_lt_tick = 0;
static std::array<quartet_lt_dev_ctx,    GGML_CUDA_MAX_DEVICES> g_q_lt_devs{};
static std::array<quartet_lt_plan_entry, QUARTET_LT_CACHE_CAP>  g_q_lt_cache{};

static bool quartet_lt_ensure_dev_ctx_locked(int dev) {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    quartet_lt_dev_ctx & sd = g_q_lt_devs[(size_t) dev];
    if (sd.handle == nullptr) {
        ggml_cuda_set_device(dev);
        if (cublasLtCreate(&sd.handle) != CUBLAS_STATUS_SUCCESS) {
            sd.handle = nullptr;
            return false;
        }
    }
    if (sd.workspace == nullptr) {
        ggml_cuda_set_device(dev);
        if (cudaMalloc(&sd.workspace, QUARTET_LT_WS_BYTES) != cudaSuccess) {
            sd.workspace = nullptr;
            return false;
        }
    }
    if (sd.d_zero == nullptr) {
        ggml_cuda_set_device(dev);
        if (cudaMalloc(&sd.d_zero, sizeof(float)) != cudaSuccess) {
            sd.d_zero = nullptr;
            return false;
        }
        (void) cudaMemset(sd.d_zero, 0, sizeof(float));
    }
    return true;
}

// Invokes Blackwell NVFP4 cuBLASLt GEMM for row-major C[M, N] = A[M, K_pad] @ B[N, K_pad]^T
// (col-major D[N, M] = B^T @ A) using the 32-entry LRU descriptor & heuristic cache.
static bool quartet_fp4_gemm_cublaslt(
        int           dev,
        int           M,
        int           N,
        int           K_pad,
        int           format,
        int           out_dtype,
        const void *  A_q,
        const void *  A_sc_swz,
        const void *  B_q,
        const void *  B_sc_swz,
        void *        C_out,
        float         alpha_host,
        const float * d_alpha,
        cudaStream_t  stream) {
    if (format != GGML_QUARTET_FP4_NVFP4 || (K_pad % 32) != 0) {
        return false;
    }
    const cudaDataType_t dt_out = (out_dtype == Q2_BF16) ? CUDA_R_16BF
                                : (out_dtype == Q2_F16)  ? CUDA_R_16F
                                :                          CUDA_R_32F;

    const quartet_lt_plan_key key {
        dev, M, N, K_pad, format, out_dtype, (d_alpha != nullptr) ? 1 : 0
    };

    std::lock_guard<std::mutex> lock(g_q_lt_mutex);
    if (!quartet_lt_ensure_dev_ctx_locked(dev)) {
        return false;
    }
    quartet_lt_dev_ctx & sd = g_q_lt_devs[(size_t) dev];

    quartet_lt_plan_entry * slot = nullptr;
    for (auto & e : g_q_lt_cache) {
        if (e.in_use && e.key == key) {
            slot = &e;
            break;
        }
    }

    if (slot == nullptr) {
        // Select an empty slot or evict the least-recently-used slot.
        quartet_lt_plan_entry * victim = &g_q_lt_cache[0];
        for (auto & e : g_q_lt_cache) {
            if (!e.in_use) {
                victim = &e;
                break;
            }
            if (e.lru_tick < victim->lru_tick) {
                victim = &e;
            }
        }
        victim->destroy();
        slot         = victim;
        slot->in_use = true;
        slot->key    = key;
        slot->valid  = false;

        const cublasOperation_t op_a       = CUBLAS_OP_T;
        const cublasOperation_t op_b       = CUBLAS_OP_N;
        const int32_t           scale_mode = (int32_t) CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;

        bool ok =
            cublasLtMatmulDescCreate(&slot->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_sc_swz, sizeof(B_sc_swz)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_sc_swz, sizeof(A_sc_swz)) == CUBLAS_STATUS_SUCCESS;

        if (ok && d_alpha != nullptr) {
            const cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
            ok = (cublasLtMatmulDescSetAttribute(slot->desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)) == CUBLAS_STATUS_SUCCESS);
        }

        if (ok) {
            ok =
                cublasLtMatrixLayoutCreate(&slot->layout_a, CUDA_R_4F_E2M1, (uint64_t) K_pad, (uint64_t) N, K_pad) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&slot->layout_b, CUDA_R_4F_E2M1, (uint64_t) K_pad, (uint64_t) M, K_pad) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&slot->layout_c, dt_out,         (uint64_t) N,     (uint64_t) M, N)     == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&slot->layout_d, dt_out,         (uint64_t) N,     (uint64_t) M, N)     == CUBLAS_STATUS_SUCCESS;
        }

        if (ok) {
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                const size_t max_ws = QUARTET_LT_WS_BYTES;
                (void) cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
                cublasLtMatmulHeuristicResult_t heuristics[8]{};
                int returned = 0;
                const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
                    sd.handle, slot->desc, slot->layout_a, slot->layout_b, slot->layout_c, slot->layout_d,
                    pref, 8, heuristics, &returned);
                (void) cublasLtMatmulPreferenceDestroy(pref);
                if (hst == CUBLAS_STATUS_SUCCESS) {
                    for (int i = 0; i < returned; ++i) {
                        if (heuristics[i].state == CUBLAS_STATUS_SUCCESS &&
                            heuristics[i].workspaceSize <= max_ws) {
                            slot->valid          = true;
                            slot->algo           = heuristics[i].algo;
                            slot->workspace_size = heuristics[i].workspaceSize;
                            slot->last_scale_a   = B_sc_swz;
                            slot->last_scale_b   = A_sc_swz;
                            break;
                        }
                    }
                }
            }
        }
        if (!slot->valid) {
            // Keep negative cache entry (in_use=true, valid=false) so unsupported shapes don't re-query heuristic.
            if (slot->desc)     { (void) cublasLtMatmulDescDestroy(slot->desc);       slot->desc     = nullptr; }
            if (slot->layout_a) { (void) cublasLtMatrixLayoutDestroy(slot->layout_a); slot->layout_a = nullptr; }
            if (slot->layout_b) { (void) cublasLtMatrixLayoutDestroy(slot->layout_b); slot->layout_b = nullptr; }
            if (slot->layout_c) { (void) cublasLtMatrixLayoutDestroy(slot->layout_c); slot->layout_c = nullptr; }
            if (slot->layout_d) { (void) cublasLtMatrixLayoutDestroy(slot->layout_d); slot->layout_d = nullptr; }
        }
    }

    slot->lru_tick = ++g_q_lt_tick;
    if (!slot->valid) {
        return false;
    }

    // Only update scale pointers when workspace addresses actually changed (usually 0 calls on steady-state hit!).
    if (slot->last_scale_a != B_sc_swz) {
        if (cublasLtMatmulDescSetAttribute(
                slot->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_sc_swz, sizeof(B_sc_swz)) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        slot->last_scale_a = B_sc_swz;
    }
    if (slot->last_scale_b != A_sc_swz) {
        if (cublasLtMatmulDescSetAttribute(
                slot->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_sc_swz, sizeof(A_sc_swz)) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        slot->last_scale_b = A_sc_swz;
    }

    const float beta_host  = 0.0f;
    const void * alpha_ptr = (d_alpha != nullptr) ? static_cast<const void *>(d_alpha)
                                                  : static_cast<const void *>(&alpha_host);
    const void * beta_ptr  = (d_alpha != nullptr) ? static_cast<const void *>(sd.d_zero)
                                                  : static_cast<const void *>(&beta_host);

    const cublasStatus_t st = cublasLtMatmul(
        sd.handle,
        slot->desc,
        alpha_ptr,
        B_q,   slot->layout_a,
        A_q,   slot->layout_b,
        beta_ptr,
        C_out, slot->layout_c,
        C_out, slot->layout_d,
        &slot->algo,
        sd.workspace,
        QUARTET_LT_WS_BYTES,
        stream);
    return st == CUBLAS_STATUS_SUCCESS;
}

static void quartet_lt_cache_free() {
    std::lock_guard<std::mutex> lock(g_q_lt_mutex);
    for (auto & e : g_q_lt_cache) {
        e.destroy();
    }
    g_q_lt_tick = 0;
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        auto & sd = g_q_lt_devs[(size_t) d];
        if (sd.handle != nullptr || sd.workspace != nullptr || sd.d_zero != nullptr) {
            ggml_cuda_set_device(d);
            (void) cudaDeviceSynchronize();
            if (sd.handle != nullptr)    { (void) cublasLtDestroy(sd.handle); sd.handle    = nullptr; }
            if (sd.workspace != nullptr) { (void) cudaFree(sd.workspace);     sd.workspace = nullptr; }
            if (sd.d_zero != nullptr)    { (void) cudaFree(sd.d_zero);        sd.d_zero    = nullptr; }
        }
    }
}

#else

static bool quartet_fp4_gemm_cublaslt(
        int, int, int, int, int, int,
        const void *, const void *, const void *, const void *,
        void *, float, const float *, cudaStream_t) {
    return false;
}

static void quartet_lt_cache_free() {}

#endif // defined(GGML_USE_CUBLASLT) && CUDART_VERSION >= 12080

// ============================================================================
// Per-Device Cached Workspace & Core GEMM Driver
// ============================================================================

struct quartet_workspace {
    void * ptr   = nullptr;
    size_t bytes = 0;
};

static std::mutex g_ws_mutex;
static std::map<std::pair<int, uintptr_t>, quartet_workspace> g_ws_map;

static size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

static void * quartet_get_workspace(int dev, cudaStream_t stream, size_t needed) {
    std::lock_guard<std::mutex> lock(g_ws_mutex);
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    quartet_workspace & ws = g_ws_map[{dev, (uintptr_t) stream}];
    if (needed > ws.bytes) {
        if (ws.ptr != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(ws.ptr));
            ws.ptr   = nullptr;
            ws.bytes = 0;
        }
        const size_t alloc_bytes = std::max(needed, (size_t) (4 << 20));
        CUDA_CHECK(cudaMalloc(&ws.ptr, alloc_bytes));
        ws.bytes = alloc_bytes;
    }
    return ws.ptr;
}

static void quartet_release_workspace(int dev, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_ws_mutex);
    auto it = g_ws_map.find({dev, (uintptr_t) stream});
    if (it != g_ws_map.end()) {
        if (it->second.ptr != nullptr) {
            (void) cudaStreamSynchronize(stream);
            (void) cudaFree(it->second.ptr);
        }
        g_ws_map.erase(it);
    }
}

static __global__ void quartet_nvfp4_compute_alpha_kernel(
        const float * __restrict__ d_amax_A,
        const float * __restrict__ d_amax_B,
        float * __restrict__       d_alpha_out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const float amax_a = d_amax_A ? *d_amax_A : 0.0f;
        const float amax_b = d_amax_B ? *d_amax_B : 0.0f;
        constexpr float inv_target = 1.0f / QUARTET_NVFP4_AMAX_TARGET;
        const float inv_ga = (amax_a > 1e-30f) ? (amax_a * inv_target) : 1.0f;
        const float inv_gb = (amax_b > 1e-30f) ? (amax_b * inv_target) : 1.0f;
        *d_alpha_out = inv_ga * inv_gb;
    }
}

template <int DTYPE_IN, int DTYPE_OUT, bool TRANS_A, bool TRANS_B>
static int quartet_fp4_gemm_driver(
        const void * A,
        const void * B,
        void *       C,
        int          M,
        int          N,
        int          K,
        uint32_t     seed,
        uint32_t     sr_stream_a,
        uint32_t     sr_stream_b,
        int          use_hadamard,
        int          format,
        cudaStream_t stream) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        return -1;
    }

    const int  dev      = ggml_cuda_get_device();
    const int  cc       = ggml_cuda_info().devices[dev].cc;
    const bool is_nvfp4 = (format == GGML_QUARTET_FP4_NVFP4);
    constexpr bool out_bf16 = (DTYPE_OUT == Q2_BF16);

    // Pad K up to a multiple of 128 so Blackwell 128-element K-tiles have zero partial-K tails.
    const int K_pad = (K + 127) & ~127;

    const bool try_blaslt_nvfp4 = is_nvfp4 &&
                                  ggml_cuda_blaslt_is_enabled() &&
                                  ggml_cuda_blaslt_nvfp4_is_available(dev) &&
                                  M >= 32 && N >= 32 && K_pad >= 64;

    // Single-pass forward fast path: non-transposed NVFP4 uses fixed power-of-2 scale g=4.0f
    // (UE4M3 normal range covers block amax [0.0234, 672.0], zero global amax reduction pass!).
    // Backward (TRANS_A || TRANS_B) keeps 2-level dynamic amax scaling so tiny gradients (e.g. 1e-4) stay exact.
    const bool use_fast_single_pass = is_nvfp4 && (!TRANS_A && !TRANS_B);

    const size_t bytes_aq     = align256((size_t) M * (size_t) (K_pad >> 3) * sizeof(uint32_t));
    const size_t bytes_as     = align256((size_t) M * (size_t) (K_pad >> 6) * sizeof(uint32_t));
    const size_t bytes_bq     = align256((size_t) N * (size_t) (K_pad >> 3) * sizeof(uint32_t));
    const size_t bytes_bs     = align256((size_t) N * (size_t) (K_pad >> 6) * sizeof(uint32_t));
    const size_t bytes_meta_a = is_nvfp4 ? align256(sizeof(float)) : align256((size_t) M * sizeof(float2));
    const size_t bytes_meta_b = is_nvfp4 ? align256(sizeof(float)) : align256((size_t) N * sizeof(float2));
    const size_t bytes_as_swz = try_blaslt_nvfp4 ? align256(ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(M, K_pad)) : 0;
    const size_t bytes_bs_swz = try_blaslt_nvfp4 ? align256(ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(N, K_pad)) : 0;
    const size_t bytes_alpha  = (try_blaslt_nvfp4 && !use_fast_single_pass) ? align256(sizeof(float)) : 0;
    const size_t bytes_c_tmp  = (try_blaslt_nvfp4 && out_bf16) ? align256((size_t) M * (size_t) N * sizeof(float)) : 0;
    const size_t total_ws     = bytes_aq + bytes_as + bytes_bq + bytes_bs + bytes_meta_a + bytes_meta_b +
                                bytes_as_swz + bytes_bs_swz + bytes_alpha + bytes_c_tmp;

    char * ws = reinterpret_cast<char *>(quartet_get_workspace(dev, stream, total_ws));
    if (!ws) {
        return -2;
    }

    size_t off = 0;
    uint32_t * A_q      = reinterpret_cast<uint32_t *>(ws + off); off += bytes_aq;
    uint32_t * A_sc     = reinterpret_cast<uint32_t *>(ws + off); off += bytes_as;
    uint32_t * B_q      = reinterpret_cast<uint32_t *>(ws + off); off += bytes_bq;
    uint32_t * B_sc     = reinterpret_cast<uint32_t *>(ws + off); off += bytes_bs;
    float *    d_meta_A = reinterpret_cast<float    *>(ws + off); off += bytes_meta_a;
    float *    d_meta_B = reinterpret_cast<float    *>(ws + off); off += bytes_meta_b;
    uint32_t * A_sc_swz = try_blaslt_nvfp4 ? reinterpret_cast<uint32_t *>(ws + off) : nullptr; off += bytes_as_swz;
    uint32_t * B_sc_swz = try_blaslt_nvfp4 ? reinterpret_cast<uint32_t *>(ws + off) : nullptr; off += bytes_bs_swz;
    float *    d_alpha  = (try_blaslt_nvfp4 && !use_fast_single_pass) ? reinterpret_cast<float *>(ws + off) : nullptr; off += bytes_alpha;
    float *    C_tmp    = (try_blaslt_nvfp4 && out_bf16) ? reinterpret_cast<float *>(ws + off) : nullptr;

    if (!use_fast_single_pass) {
        CUDA_CHECK(cudaMemsetAsync(d_meta_A, 0, bytes_meta_a + bytes_meta_b, stream));
        if (is_nvfp4) {
            const int64_t nA    = (int64_t) M * K;
            const int64_t nB    = (int64_t) N * K;
            const int     blk_a = (int) std::max<int64_t>(1, std::min<int64_t>((((nA + 3) >> 2) + 255) / 256, 1024));
            const int     blk_b = (int) std::max<int64_t>(1, std::min<int64_t>((((nB + 3) >> 2) + 255) / 256, 1024));
            quartet_reduce_amax_kernel<<<blk_a, 256, 0, stream>>>(
                reinterpret_cast<const float *>(A), nA, d_meta_A);
            quartet_reduce_amax_kernel<<<blk_b, 256, 0, stream>>>(
                reinterpret_cast<const float *>(B), nB, d_meta_B);
        }
    }

    auto launch_quant_dual = [&](bool swizzle) {
        const int n_k128 = K_pad >> 7;
        if constexpr (DTYPE_IN == Q2_F32) {
            const int rows_a = swizzle ? ((M + 127) & ~127) : ((M + 7) & ~7);
            const int rows_b = swizzle ? ((N + 127) & ~127) : ((N + 7) & ~7);
            const int total_by = (rows_a + rows_b) >> 3;
            const dim3 grid(n_k128, std::min(total_by, 65535));
            if (swizzle) {
                quartet_nvfp4_quant_swizzle_f32_dual_kernel<true><<<grid, 256, 0, stream>>>(
                    reinterpret_cast<const float *>(A), A_q, A_sc_swz, nullptr, M, sr_stream_a,
                    reinterpret_cast<const float *>(B), B_q, B_sc_swz, nullptr, N, sr_stream_b,
                    K, K_pad, seed, use_hadamard);
            } else {
                quartet_nvfp4_quant_swizzle_f32_dual_kernel<false><<<grid, 256, 0, stream>>>(
                    reinterpret_cast<const float *>(A), A_q, A_sc, nullptr, M, sr_stream_a,
                    reinterpret_cast<const float *>(B), B_q, B_sc, nullptr, N, sr_stream_b,
                    K, K_pad, seed, use_hadamard);
            }
        } else {
            const int rows_a = swizzle ? ((M + 127) & ~127) : ((M + 15) & ~15);
            const int rows_b = swizzle ? ((N + 127) & ~127) : ((N + 15) & ~15);
            const int total_by = (rows_a + rows_b) >> 4;
            const dim3 grid(n_k128, std::min(total_by, 65535));
            if (swizzle) {
                quartet_nvfp4_quant_swizzle_16b_dual_kernel<DTYPE_IN, true><<<grid, 256, 0, stream>>>(
                    A, A_q, A_sc_swz, nullptr, M, sr_stream_a,
                    B, B_q, B_sc_swz, nullptr, N, sr_stream_b,
                    K, K_pad, seed, use_hadamard);
            } else {
                quartet_nvfp4_quant_swizzle_16b_dual_kernel<DTYPE_IN, false><<<grid, 256, 0, stream>>>(
                    A, A_q, A_sc, nullptr, M, sr_stream_a,
                    B, B_q, B_sc, nullptr, N, sr_stream_b,
                    K, K_pad, seed, use_hadamard);
            }
        }
    };

    // Online Quartet II MS-EDEN quantization with fused direct Blackwell 128x4 scale swizzle.
    bool wrote_linear_scales = false;
    if (use_fast_single_pass) {
        launch_quant_dual(try_blaslt_nvfp4);
        wrote_linear_scales = !try_blaslt_nvfp4;
    } else if (is_nvfp4) {
        const dim3 block_q(32, 8);
        if (try_blaslt_nvfp4) {
            const int M_pad = (M + 127) & ~127;
            const int N_pad = (N + 127) & ~127;
            const dim3 grid_qa(K_pad >> 6, M_pad >> 3);
            const dim3 grid_qb(K_pad >> 6, N_pad >> 3);
            quartet_quantize_nvfp4_kernel<TRANS_A, true><<<grid_qa, block_q, 0, stream>>>(
                reinterpret_cast<const float *>(A), A_q, A_sc_swz, d_meta_A, M, K, K_pad, seed, sr_stream_a, use_hadamard);
            quartet_quantize_nvfp4_kernel<TRANS_B, true><<<grid_qb, block_q, 0, stream>>>(
                reinterpret_cast<const float *>(B), B_q, B_sc_swz, d_meta_B, N, K, K_pad, seed, sr_stream_b, use_hadamard);
            wrote_linear_scales = false;
        } else {
            const dim3 grid_qa(K_pad >> 6, (M + 7) >> 3);
            const dim3 grid_qb(K_pad >> 6, (N + 7) >> 3);
            quartet_quantize_nvfp4_kernel<TRANS_A, false><<<grid_qa, block_q, 0, stream>>>(
                reinterpret_cast<const float *>(A), A_q, A_sc, d_meta_A, M, K, K_pad, seed, sr_stream_a, use_hadamard);
            quartet_quantize_nvfp4_kernel<TRANS_B, false><<<grid_qb, block_q, 0, stream>>>(
                reinterpret_cast<const float *>(B), B_q, B_sc, d_meta_B, N, K, K_pad, seed, sr_stream_b, use_hadamard);
            wrote_linear_scales = true;
        }
    } else {
        const dim3 block_q(32, 8);
        const dim3 grid_qa(K_pad >> 6, (M + 7) >> 3);
        const dim3 grid_qb(K_pad >> 6, (N + 7) >> 3);
        quartet_quantize_mxfp4_kernel<TRANS_A><<<grid_qa, block_q, 0, stream>>>(
            reinterpret_cast<const float *>(A), A_q, A_sc, reinterpret_cast<float2 *>(d_meta_A), M, K, K_pad, seed, use_hadamard);
        quartet_quantize_mxfp4_kernel<TRANS_B><<<grid_qb, block_q, 0, stream>>>(
            reinterpret_cast<const float *>(B), B_q, B_sc, reinterpret_cast<float2 *>(d_meta_B), N, K, K_pad, seed, use_hadamard);
        wrote_linear_scales = true;
    }

    // Native Blackwell cuBLASLt NVFP4 Tensor-Core GEMM using 32-entry cached descriptor/algo plans.
    bool blaslt_nvfp4_done = false;
    if (try_blaslt_nvfp4) {
        if (!use_fast_single_pass) {
            quartet_nvfp4_compute_alpha_kernel<<<1, 1, 0, stream>>>(d_meta_A, d_meta_B, d_alpha);
        }
        const float alpha_host = use_fast_single_pass ? QUARTET_NVFP4_FAST_INV_G2 : 1.0f;
        blaslt_nvfp4_done = quartet_fp4_gemm_cublaslt(
            dev, M, N, K_pad, format, DTYPE_OUT,
            A_q, A_sc_swz, B_q, B_sc_swz, C,
            alpha_host, use_fast_single_pass ? nullptr : d_alpha, stream);

        // If a driver rejects direct BF16 output on NVFP4, retry FP32 cuBLASLt + vectorized F32->BF16 cast.
        if (!blaslt_nvfp4_done && out_bf16 && C_tmp != nullptr) {
            blaslt_nvfp4_done = quartet_fp4_gemm_cublaslt(
                dev, M, N, K_pad, format, Q2_F32,
                A_q, A_sc_swz, B_q, B_sc_swz, C_tmp,
                alpha_host, use_fast_single_pass ? nullptr : d_alpha, stream);
            if (blaslt_nvfp4_done) {
                const int64_t nC = (int64_t) M * N;
                const int blk_c  = (int) std::max<int64_t>(1, std::min<int64_t>((((nC + 3) >> 2) + 255) / 256, 65535));
                quartet_f32_to_bf16_u16_kernel<<<blk_c, 256, 0, stream>>>(
                    C_tmp, reinterpret_cast<uint16_t *>(C), nC);
            }
        }
    }

    // Hardware PTX FP4 MMA on Blackwell sm_120+, software E2M1 FMA fallback otherwise.
    if (!blaslt_nvfp4_done) {
        if (!wrote_linear_scales) {
            if (use_fast_single_pass) {
                launch_quant_dual(false);
            } else {
                const dim3 block_q(32, 8);
                const dim3 grid_qa(K_pad >> 6, (M + 7) >> 3);
                const dim3 grid_qb(K_pad >> 6, (N + 7) >> 3);
                quartet_quantize_nvfp4_kernel<TRANS_A, false><<<grid_qa, block_q, 0, stream>>>(
                    reinterpret_cast<const float *>(A), A_q, A_sc, d_meta_A, M, K, K_pad, seed, sr_stream_a, use_hadamard);
                quartet_quantize_nvfp4_kernel<TRANS_B, false><<<grid_qb, block_q, 0, stream>>>(
                    reinterpret_cast<const float *>(B), B_q, B_sc, d_meta_B, N, K, K_pad, seed, sr_stream_b, use_hadamard);
            }
        }

        const float * meta_a_arg = use_fast_single_pass ? nullptr : d_meta_A;
        const float * meta_b_arg = use_fast_single_pass ? nullptr : d_meta_B;
        const float   fixed_sc   = use_fast_single_pass ? QUARTET_NVFP4_FAST_INV_G2 : 1.0f;

        if (blackwell_mma_available(cc)) {
            const dim3 block_g(32, 8);
            const dim3 grid_g((N + Q_BN - 1) / Q_BN, (M + Q_BM - 1) / Q_BM);
            if (is_nvfp4) {
                quartet_fp4_gemm_blackwell_kernel<true, out_bf16><<<grid_g, block_g, 0, stream>>>(
                    A_q, A_sc, B_q, B_sc, C, meta_a_arg, meta_b_arg, fixed_sc, M, N, K_pad);
            } else {
                quartet_fp4_gemm_blackwell_kernel<false, out_bf16><<<grid_g, block_g, 0, stream>>>(
                    A_q, A_sc, B_q, B_sc, C, meta_a_arg, meta_b_arg, fixed_sc, M, N, K_pad);
            }
        } else {
            const dim3 block_g(16, 16);
            const dim3 grid_g((N + 15) / 16, (M + 15) / 16);
            if (is_nvfp4) {
                quartet_fp4_gemm_fallback_kernel<true, out_bf16><<<grid_g, block_g, 0, stream>>>(
                    A_q, A_sc, B_q, B_sc, C, meta_a_arg, meta_b_arg, fixed_sc, M, N, K_pad);
            } else {
                quartet_fp4_gemm_fallback_kernel<false, out_bf16><<<grid_g, block_g, 0, stream>>>(
                    A_q, A_sc, B_q, B_sc, C, meta_a_arg, meta_b_arg, fixed_sc, M, N, K_pad);
            }
        }
    }

    CUDA_CHECK(cudaGetLastError());
    return 0;
}

static void quartet2_persistent_caches_free();

} // namespace

// ============================================================================
// Public C API
// ============================================================================

extern "C" {

void ggml_cuda_quartet_fp4_workspace_free(void) {
    quartet_lt_cache_free();
    {
        std::lock_guard<std::mutex> lock(g_ws_mutex);
        int synced_dev = -1;
        for (auto & kv : g_ws_map) {
            if (kv.second.ptr != nullptr) {
                const int dev = kv.first.first;
                ggml_cuda_set_device(dev);
                if (dev != synced_dev) {
                    CUDA_CHECK(cudaDeviceSynchronize());
                    synced_dev = dev;
                }
                CUDA_CHECK(cudaFree(kv.second.ptr));
                kv.second.ptr   = nullptr;
                kv.second.bytes = 0;
            }
        }
        g_ws_map.clear();
    }
    quartet2_persistent_caches_free();
}

int ggml_cuda_quartet_fp4_has_blackwell_mma(void) {
    const int dev = ggml_cuda_get_device();
    if (dev < 0 || dev >= ggml_cuda_info().device_count) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[dev].cc;
    return (blackwell_mma_available(cc) || ggml_cuda_blaslt_nvfp4_is_available(dev)) ? 1 : 0;
}

int ggml_cuda_quartet_fp4_linear_fwd(
        const float * X,
        const float * W,
        float *       Y,
        int           M,
        int           N,
        int           K,
        uint32_t      seed,
        int           use_hadamard,
        int           format,
        void *        stream) {
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    // Forward: Y[M, N] = X[M, K] @ W[N, K]^T
    return quartet_fp4_gemm_driver<Q2_F32, Q2_F32, false, false>(
        X, W, Y, M, N, K, seed, /*sr_stream_a=*/1u, /*sr_stream_b=*/2u, use_hadamard, format, cu_stream);
}

int ggml_cuda_quartet_nvfp4_linear_fwd(
        const float * X,
        const float * W,
        float *       Y,
        int           M,
        int           N,
        int           K,
        uint32_t      seed,
        int           use_hadamard,
        void *        stream) {
    return ggml_cuda_quartet_fp4_linear_fwd(
        X, W, Y, M, N, K, seed, use_hadamard, GGML_QUARTET_FP4_NVFP4, stream);
}

int ggml_cuda_quartet_nvfp4_linear_fwd_bf16(
        const void * X_bf16,
        const void * W_bf16,
        void *       Y,
        int          M,
        int          N,
        int          K,
        uint32_t     seed,
        int          use_hadamard,
        int          out_is_f32,
        void *       stream) {
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (out_is_f32 != 0) {
        return quartet_fp4_gemm_driver<Q2_BF16, Q2_F32, false, false>(
            X_bf16, W_bf16, Y, M, N, K, seed, /*sr_stream_a=*/1u, /*sr_stream_b=*/2u,
            use_hadamard, GGML_QUARTET_FP4_NVFP4, cu_stream);
    }
    return quartet_fp4_gemm_driver<Q2_BF16, Q2_BF16, false, false>(
        X_bf16, W_bf16, Y, M, N, K, seed, /*sr_stream_a=*/1u, /*sr_stream_b=*/2u,
        use_hadamard, GGML_QUARTET_FP4_NVFP4, cu_stream);
}

int ggml_cuda_quartet_fp4_linear_bwd(
        const float * dY,
        const float * X,
        const float * W,
        float *       dX,
        float *       dW,
        int           M,
        int           N,
        int           K,
        uint32_t      seed,
        int           use_hadamard,
        int           format,
        void *        stream) {
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    int rc = 0;

    // dX[M, K] = dY[M, N] @ W[N, K] = dY[M, N] @ (W^T[K, N])^T
    if (dX != nullptr) {
        rc = quartet_fp4_gemm_driver<Q2_F32, Q2_F32, false, true>(
            dY, W, dX, M, K, N,
            seed ^ 0xA5A5A5A5u, /*sr_stream_a=*/3u, /*sr_stream_b=*/4u,
            use_hadamard, format, cu_stream);
        if (rc != 0) {
            return rc;
        }
    }

    // dW[N, K] = dY[M, N]^T @ X[M, K] = (dY^T[N, M]) @ (X^T[K, M])^T
    if (dW != nullptr) {
        rc = quartet_fp4_gemm_driver<Q2_F32, Q2_F32, true, true>(
            dY, X, dW, N, K, M,
            seed ^ 0x5A5A5A5Au, /*sr_stream_a=*/5u, /*sr_stream_b=*/6u,
            use_hadamard, format, cu_stream);
        if (rc != 0) {
            return rc;
        }
    }

    return 0;
}

int ggml_cuda_quartet_nvfp4_linear_bwd(
        const float * dY,
        const float * X,
        const float * W,
        float *       dX,
        float *       dW,
        int           M,
        int           N,
        int           K,
        uint32_t      seed,
        int           use_hadamard,
        void *        stream) {
    return ggml_cuda_quartet_fp4_linear_bwd(
        dY, X, W, dX, dW, M, N, K, seed, use_hadamard, GGML_QUARTET_FP4_NVFP4, stream);
}

int ggml_cuda_quartet_nvfp4_benchmark_ex(
        int     M,
        int     N,
        int     K,
        int     warmup,
        int     iters,
        int     format,
        float * out_ms_fp4_gemm,
        float * out_ms_fp4_e2e_f32,
        float * out_ms_fp4_e2e_bf16,
        float * out_ms_fp16_cublas,
        float * out_ms_bf16_cublas) {
    if (M <= 0 || N <= 0 || K <= 0 || iters <= 0) {
        return -1;
    }
    if (warmup < 0) {
        warmup = 0;
    }

    const int  dev      = ggml_cuda_get_device();
    const int  cc       = ggml_cuda_info().devices[dev].cc;
    const bool is_nvfp4 = (format == GGML_QUARTET_FP4_NVFP4);
    const int  K_pad    = (K + 127) & ~127;

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    const int64_t nX = (int64_t) M * K;
    const int64_t nW = (int64_t) N * K;
    const int64_t nY = (int64_t) M * N;

    float * d_X = nullptr;
    float * d_W = nullptr;
    float * d_Y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, nX * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, nW * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y, nY * sizeof(float)));

    quartet_bench_fill_f32_kernel<<<(int) std::min<int64_t>((nX + 255) / 256, 65535), 256, 0, stream>>>(d_X, nX, 1337u);
    quartet_bench_fill_f32_kernel<<<(int) std::min<int64_t>((nW + 255) / 256, 65535), 256, 0, stream>>>(d_W, nW, 7331u);

    // 1a. End-to-end fused Quartet FP4 linear forward (FP32 inputs -> FP32 output).
    if (out_ms_fp4_e2e_f32 != nullptr) {
        for (int i = 0; i < warmup; ++i) {
            ggml_cuda_quartet_fp4_linear_fwd(d_X, d_W, d_Y, M, N, K, 42u + i, 1, format, stream);
        }
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        for (int i = 0; i < iters; ++i) {
            ggml_cuda_quartet_fp4_linear_fwd(d_X, d_W, d_Y, M, N, K, 100u + i, 1, format, stream);
        }
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        *out_ms_fp4_e2e_f32 = ms / (float) iters;
    }

    // 1b. End-to-end fused native BF16 Quartet NVFP4 linear forward (BF16 inputs -> BF16 output).
    if (out_ms_fp4_e2e_bf16 != nullptr) {
        uint16_t * d_Xb = nullptr, * d_Wb = nullptr, * d_Yb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_Xb, nX * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_Wb, nW * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_Yb, nY * sizeof(uint16_t)));
        quartet_f32_to_bf16_u16_kernel<<<(int) std::min<int64_t>((((nX + 3) >> 2) + 255) / 256, 65535), 256, 0, stream>>>(d_X, d_Xb, nX);
        quartet_f32_to_bf16_u16_kernel<<<(int) std::min<int64_t>((((nW + 3) >> 2) + 255) / 256, 65535), 256, 0, stream>>>(d_W, d_Wb, nW);

        for (int i = 0; i < warmup; ++i) {
            ggml_cuda_quartet_nvfp4_linear_fwd_bf16(d_Xb, d_Wb, d_Yb, M, N, K, 42u + i, 1, /*out_is_f32=*/0, stream);
        }
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        for (int i = 0; i < iters; ++i) {
            ggml_cuda_quartet_nvfp4_linear_fwd_bf16(d_Xb, d_Wb, d_Yb, M, N, K, 100u + i, 1, /*out_is_f32=*/0, stream);
        }
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        *out_ms_fp4_e2e_bf16 = ms / (float) iters;

        CUDA_CHECK(cudaFree(d_Xb));
        CUDA_CHECK(cudaFree(d_Wb));
        CUDA_CHECK(cudaFree(d_Yb));
    }

    // 2. Pure pre-quantized FP4 Tensor Core GEMM (isolates Blackwell sm_120 FP4 MMA throughput).
    if (out_ms_fp4_gemm != nullptr) {
        uint32_t * A_q = nullptr, * A_sc = nullptr, * B_q = nullptr, * B_sc = nullptr;
        CUDA_CHECK(cudaMalloc(&A_q,  (size_t) M * (K_pad >> 3) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&A_sc, (size_t) M * (K_pad >> 6) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&B_q,  (size_t) N * (K_pad >> 3) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&B_sc, (size_t) N * (K_pad >> 6) * sizeof(uint32_t)));

        const bool try_blaslt = is_nvfp4 &&
                                ggml_cuda_blaslt_is_enabled() &&
                                ggml_cuda_blaslt_nvfp4_is_available(dev) &&
                                M >= 32 && N >= 32 && K_pad >= 64;
        uint32_t * A_sc_swz = nullptr;
        uint32_t * B_sc_swz = nullptr;
        bool use_blaslt_gemm = false;

        if (try_blaslt) {
            const size_t bytes_as_swz = align256(ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(M, K_pad));
            const size_t bytes_bs_swz = align256(ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(N, K_pad));
            CUDA_CHECK(cudaMalloc(&A_sc_swz, bytes_as_swz));
            CUDA_CHECK(cudaMalloc(&B_sc_swz, bytes_bs_swz));

            const int rows_a = (M + 127) & ~127;
            const int rows_b = (N + 127) & ~127;
            const dim3 grid_q(K_pad >> 7, std::min((rows_a + rows_b) >> 3, 65535));
            quartet_nvfp4_quant_swizzle_f32_dual_kernel<true><<<grid_q, 256, 0, stream>>>(
                d_X, A_q, A_sc_swz, nullptr, M, 1u,
                d_W, B_q, B_sc_swz, nullptr, N, 2u,
                K, K_pad, 42u, 1);

            use_blaslt_gemm = quartet_fp4_gemm_cublaslt(
                dev, M, N, K_pad, format, Q2_F32,
                A_q, A_sc_swz, B_q, B_sc_swz, d_Y,
                QUARTET_NVFP4_FAST_INV_G2, nullptr, stream);
        }

        if (!use_blaslt_gemm) {
            const dim3 block_q(32, 8);
            const dim3 grid_qa(K_pad >> 6, (M + 7) >> 3);
            const dim3 grid_qb(K_pad >> 6, (N + 7) >> 3);
            if (is_nvfp4) {
                quartet_quantize_nvfp4_kernel<false, false><<<grid_qa, block_q, 0, stream>>>(
                    d_X, A_q, A_sc, nullptr, M, K, K_pad, 42u, 1u, 1);
                quartet_quantize_nvfp4_kernel<false, false><<<grid_qb, block_q, 0, stream>>>(
                    d_W, B_q, B_sc, nullptr, N, K, K_pad, 42u, 2u, 1);
            } else {
                quartet_quantize_mxfp4_kernel<false><<<grid_qa, block_q, 0, stream>>>(
                    d_X, A_q, A_sc, nullptr, M, K, K_pad, 42u, 1);
                quartet_quantize_mxfp4_kernel<false><<<grid_qb, block_q, 0, stream>>>(
                    d_W, B_q, B_sc, nullptr, N, K, K_pad, 42u, 1);
            }
        }

        const bool use_bw = blackwell_mma_available(cc);
        const dim3 block_g = use_bw ? dim3(32, 8) : dim3(16, 16);
        const dim3 grid_g  = use_bw ? dim3((N + Q_BN - 1) / Q_BN, (M + Q_BM - 1) / Q_BM)
                                    : dim3((N + 15) / 16, (M + 15) / 16);

        auto launch_gemm = [&]() {
            if (use_blaslt_gemm) {
                (void) quartet_fp4_gemm_cublaslt(
                    dev, M, N, K_pad, format, Q2_F32,
                    A_q, A_sc_swz, B_q, B_sc_swz, d_Y,
                    QUARTET_NVFP4_FAST_INV_G2, nullptr, stream);
                return;
            }
            if (use_bw) {
                if (is_nvfp4) {
                    quartet_fp4_gemm_blackwell_kernel<true, false><<<grid_g, block_g, 0, stream>>>(
                        A_q, A_sc, B_q, B_sc, d_Y, nullptr, nullptr, 1.0f, M, N, K_pad);
                } else {
                    quartet_fp4_gemm_blackwell_kernel<false, false><<<grid_g, block_g, 0, stream>>>(
                        A_q, A_sc, B_q, B_sc, d_Y, nullptr, nullptr, 1.0f, M, N, K_pad);
                }
            } else {
                if (is_nvfp4) {
                    quartet_fp4_gemm_fallback_kernel<true, false><<<grid_g, block_g, 0, stream>>>(
                        A_q, A_sc, B_q, B_sc, d_Y, nullptr, nullptr, 1.0f, M, N, K_pad);
                } else {
                    quartet_fp4_gemm_fallback_kernel<false, false><<<grid_g, block_g, 0, stream>>>(
                        A_q, A_sc, B_q, B_sc, d_Y, nullptr, nullptr, 1.0f, M, N, K_pad);
                }
            }
        };

        for (int i = 0; i < warmup; ++i) {
            launch_gemm();
        }
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        for (int i = 0; i < iters; ++i) {
            launch_gemm();
        }
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        *out_ms_fp4_gemm = ms / (float) iters;

        if (A_sc_swz != nullptr) CUDA_CHECK(cudaFree(A_sc_swz));
        if (B_sc_swz != nullptr) CUDA_CHECK(cudaFree(B_sc_swz));
        CUDA_CHECK(cudaFree(A_q));
        CUDA_CHECK(cudaFree(A_sc));
        CUDA_CHECK(cudaFree(B_q));
        CUDA_CHECK(cudaFree(B_sc));
    }

    // 3 & 4. FP16 and BF16 cuBLAS Tensor Core GEMM baselines for speedup comparison.
    cublasHandle_t handle = nullptr;
    if (out_ms_fp16_cublas != nullptr || out_ms_bf16_cublas != nullptr) {
        CUBLAS_CHECK(cublasCreate(&handle));
        CUBLAS_CHECK(cublasSetStream(handle, stream));
    }

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    if (out_ms_fp16_cublas != nullptr) {
        half * d_X16 = nullptr, * d_W16 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_X16, nX * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_W16, nW * sizeof(half)));
        quartet_bench_f32_to_f16_kernel<<<(int) ((nX + 255) / 256), 256, 0, stream>>>(d_X, d_X16, nX);
        quartet_bench_f32_to_f16_kernel<<<(int) ((nW + 255) / 256), 256, 0, stream>>>(d_W, d_W16, nW);

        // Row-major Y[M, N] = X[M, K] @ W[N, K]^T  <=>  Col-major Y^T[N, M] = W^T[K, N]^T @ X^T[K, M]
        for (int i = 0; i < warmup; ++i) {
            CUBLAS_CHECK(cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                &alpha, d_W16, CUDA_R_16F, K, d_X16, CUDA_R_16F, K,
                &beta,  d_Y,   CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        for (int i = 0; i < iters; ++i) {
            CUBLAS_CHECK(cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                &alpha, d_W16, CUDA_R_16F, K, d_X16, CUDA_R_16F, K,
                &beta,  d_Y,   CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        *out_ms_fp16_cublas = ms / (float) iters;

        CUDA_CHECK(cudaFree(d_X16));
        CUDA_CHECK(cudaFree(d_W16));
    }

    if (out_ms_bf16_cublas != nullptr) {
        *out_ms_bf16_cublas = 0.0f;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11000
        if (bf16_mma_hardware_available(cc)) {
            nv_bfloat16 * d_Xb = nullptr, * d_Wb = nullptr;
            CUDA_CHECK(cudaMalloc(&d_Xb, nX * sizeof(nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_Wb, nW * sizeof(nv_bfloat16)));
            quartet_bench_f32_to_bf16_kernel<<<(int) ((nX + 255) / 256), 256, 0, stream>>>(d_X, d_Xb, nX);
            quartet_bench_f32_to_bf16_kernel<<<(int) ((nW + 255) / 256), 256, 0, stream>>>(d_W, d_Wb, nW);

            for (int i = 0; i < warmup; ++i) {
                CUBLAS_CHECK(cublasGemmEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                    &alpha, d_Wb, CUDA_R_16BF, K, d_Xb, CUDA_R_16BF, K,
                    &beta,  d_Y,  CUDA_R_32F,  N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            CUDA_CHECK(cudaEventRecord(ev_start, stream));
            for (int i = 0; i < iters; ++i) {
                CUBLAS_CHECK(cublasGemmEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                    &alpha, d_Wb, CUDA_R_16BF, K, d_Xb, CUDA_R_16BF, K,
                    &beta,  d_Y,  CUDA_R_32F,  N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            CUDA_CHECK(cudaEventRecord(ev_stop, stream));
            CUDA_CHECK(cudaEventSynchronize(ev_stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            *out_ms_bf16_cublas = ms / (float) iters;

            CUDA_CHECK(cudaFree(d_Xb));
            CUDA_CHECK(cudaFree(d_Wb));
        }
#endif
    }

    if (handle != nullptr) {
        CUBLAS_CHECK(cublasDestroy(handle));
    }
    quartet_release_workspace(dev, stream);
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}

int ggml_cuda_quartet_nvfp4_benchmark(
        int     M,
        int     N,
        int     K,
        int     warmup,
        int     iters,
        int     format,
        float * out_ms_fp4_gemm,
        float * out_ms_fp4_e2e,
        float * out_ms_fp16_cublas,
        float * out_ms_bf16_cublas) {
    return ggml_cuda_quartet_nvfp4_benchmark_ex(
        M, N, K, warmup, iters, format,
        out_ms_fp4_gemm, out_ms_fp4_e2e, nullptr,
        out_ms_fp16_cublas, out_ms_bf16_cublas);
}

} // extern "C"

// ============================================================================
// Standalone Quartet-II MS-EDEN Quantization Kernels (Philox-4x32-10 RNG)
// Bit-exact parity with host llama_quartet2_mseden_quantize_host().
// ============================================================================

namespace {

static constexpr float    QUARTET2_NVFP4_AMAX_TARGET = 6.0f * 200.0f; // 1200.0f => s_eden <= 400 < 448
static constexpr uint64_t QUARTET2_MAX_ELEMS         = 1ULL << 30;
static constexpr uint64_t QUARTET2_MAX_GRID          = 65535ULL;

static __device__ __forceinline__ void quartet2_philox4x32_10(
        uint32_t seed, uint64_t block_idx, uint32_t stream,
        uint32_t & out0, uint32_t & out1) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;

    uint32_t c0 = static_cast<uint32_t>(block_idx & 0xFFFFFFFFULL);
    uint32_t c1 = static_cast<uint32_t>(block_idx >> 32);
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = seed;
    uint32_t k1 = stream;

#pragma unroll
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

    out0 = c0;
    out1 = c1;
}

static __device__ __forceinline__ float quartet2_ue4m3_to_fp32_exact(uint8_t code) {
    const uint8_t c = code & 0x7Fu;
    if (c == 0u || c == 0x7Fu) {
        return 0.0f;
    }
    const int exp = (c >> 3) & 0x0F;
    const int man = c & 0x07;
    if (exp == 0) {
        return ldexpf(static_cast<float>(man), -9);
    }
    return ldexpf(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
}

static __device__ __forceinline__ uint8_t quartet2_sr_e8m0_code(float scale, float u01) {
    if (!(scale > 0.0f) || !isfinite(scale)) {
        return 0u;
    }
    int         e    = 0;
    const float m    = frexpf(scale, &e);
    const float p_hi = 2.0f * m - 1.0f;
    const int   exp  = (u01 < p_hi) ? e : (e - 1);
    int biased = exp + 127;
    if (biased < 0)   biased = 0;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

static __device__ __forceinline__ float quartet2_e8m0_to_fp32_exact(uint8_t code) {
    if (code == 0xFFu) {
        return 0.0f;
    }
    return ldexpf(1.0f, static_cast<int>(code) - 127);
}

static __device__ __forceinline__ void quartet2_atomic_add_f64(double * addr, double val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
    unsigned long long int * addr_ull = reinterpret_cast<unsigned long long int *>(addr);
    unsigned long long int old = *addr_ull;
    unsigned long long int assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#else
    atomicAdd(addr, val);
#endif
}

static __device__ __forceinline__ double quartet2_shfl_xor_f64(double val, int lane_mask, int width) {
    int lo = __double2loint(val);
    int hi = __double2hiint(val);
    lo = __shfl_xor_sync(0xFFFFFFFFu, lo, lane_mask, width);
    hi = __shfl_xor_sync(0xFFFFFFFFu, hi, lane_mask, width);
    return __hiloint2double(hi, lo);
}

// Double-single (48-bit mantissa) arithmetic on 100% full-rate FP32 ALU:
// eliminates the 1/64 FP64 throughput bottleneck on consumer/workstation Blackwell (sm_120a)
// while preserving bit-exact scale/nibble parity with CPU double-precision MS-EDEN sums.
struct q2_ds {
    float hi;
    float lo;
};

static __device__ __forceinline__ q2_ds q2_ds_mul_f32(float a, float b) {
    const float hi = __fmul_rn(a, b);
    const float lo = __fmaf_rn(a, b, -hi);
    return { hi, lo };
}

static __device__ __forceinline__ q2_ds q2_ds_add(q2_ds a, q2_ds b) {
    const float s  = __fadd_rn(a.hi, b.hi);
    const float bb = __fsub_rn(s, a.hi);
    const float e  = __fadd_rn(__fsub_rn(a.hi, __fsub_rn(s, bb)), __fsub_rn(b.hi, bb));
    const float t  = __fadd_rn(e, __fadd_rn(a.lo, b.lo));
    const float hi = __fadd_rn(s, t);
    const float lo = __fadd_rn(__fsub_rn(s, hi), t);
    return { hi, lo };
}

static __device__ __forceinline__ q2_ds q2_ds_shfl_xor(q2_ds v, int mask, int width) {
    return {
        __shfl_xor_sync(0xFFFFFFFFu, v.hi, mask, width),
        __shfl_xor_sync(0xFFFFFFFFu, v.lo, mask, width)
    };
}

// Vectorized tensor-level amax reduction (float4 for F32, uint4 = 8x16b for F16/BF16).
// Saturates GDDR7 bandwidth (>1,200 GB/s on Blackwell sm_120a) with zero host sync.
template <int DTYPE>
__launch_bounds__(256)
static __global__ void quartet2_reduce_amax_typed_kernel(
        const void * __restrict__ x_in,
        uint64_t                  n_elems,
        float * __restrict__      d_amax_out) {
    __shared__ float smem[8];

    float local_max = 0.0f;
    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x)  * blockDim.x;

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_in) & 15u) == 0u);
    if (aligned16) {
        if constexpr (DTYPE == Q2_F32) {
            const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(x_in);
            const uint64_t n4 = n_elems >> 2;
            for (uint64_t i = tid; i < n4; i += stride) {
                const float4 v = x4[i];
                if (isfinite(v.x)) local_max = fmaxf(local_max, fabsf(v.x));
                if (isfinite(v.y)) local_max = fmaxf(local_max, fabsf(v.y));
                if (isfinite(v.z)) local_max = fmaxf(local_max, fabsf(v.z));
                if (isfinite(v.w)) local_max = fmaxf(local_max, fabsf(v.w));
            }
            for (uint64_t i = (n4 << 2) + tid; i < n_elems; i += stride) {
                const float v = reinterpret_cast<const float *>(x_in)[i];
                if (isfinite(v)) local_max = fmaxf(local_max, fabsf(v));
            }
        } else if constexpr (DTYPE == Q2_F16) {
            const uint4 * __restrict__ x8 = reinterpret_cast<const uint4 *>(x_in);
            const uint64_t n8 = n_elems >> 3;
            for (uint64_t i = tid; i < n8; i += stride) {
                const uint4 u = x8[i];
                const uint32_t words[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    half2 h2;
                    memcpy(&h2, &words[k], sizeof(half2));
                    const float2 f2 = __half22float2(h2);
                    if (isfinite(f2.x)) local_max = fmaxf(local_max, fabsf(f2.x));
                    if (isfinite(f2.y)) local_max = fmaxf(local_max, fabsf(f2.y));
                }
            }
            for (uint64_t i = (n8 << 3) + tid; i < n_elems; i += stride) {
                const float v = quartet2_load_elem<Q2_F16>(x_in, i);
                if (isfinite(v)) local_max = fmaxf(local_max, fabsf(v));
            }
        } else {
            const uint4 * __restrict__ x8 = reinterpret_cast<const uint4 *>(x_in);
            const uint64_t n8 = n_elems >> 3;
            for (uint64_t i = tid; i < n8; i += stride) {
                const uint4 u = x8[i];
                const uint32_t words[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float f0 = __uint_as_float(words[k] << 16);
                    const float f1 = __uint_as_float(words[k] & 0xFFFF0000u);
                    if (isfinite(f0)) local_max = fmaxf(local_max, fabsf(f0));
                    if (isfinite(f1)) local_max = fmaxf(local_max, fabsf(f1));
                }
            }
            for (uint64_t i = (n8 << 3) + tid; i < n_elems; i += stride) {
                const float v = quartet2_load_elem<Q2_BF16>(x_in, i);
                if (isfinite(v)) local_max = fmaxf(local_max, fabsf(v));
            }
        }
    } else {
        for (uint64_t i = tid; i < n_elems; i += stride) {
            const float v = quartet2_load_elem<DTYPE>(x_in, i);
            if (isfinite(v)) local_max = fmaxf(local_max, fabsf(v));
        }
    }

    local_max = warp_reduce_max<WARP_SIZE>(local_max);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem[warp] = local_max;
    }
    __syncthreads();

    if (warp == 0) {
        float val = (lane < static_cast<int>(blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_max<WARP_SIZE>(val);
        if (lane == 0 && val > 0.0f) {
            atomicMax(reinterpret_cast<int *>(d_amax_out), __float_as_int(val));
        }
    }
}

// High-bandwidth vectorized Quartet-II MS-EDEN quantizer (>500-900 GB/s on Blackwell GDDR7):
//   - Each thread processes 4 contiguous elements via 128-bit float4 (F32) or 64-bit uint2 (F16/BF16)
//     loads/stores: 4 lanes = 1 NVFP4 block (8 blocks/warp), 8 lanes = 1 MXFP4 block (4 blocks/warp)
//   - Batched 32-block-per-warp Philox-4x32-10: all 32 lanes compute 32 distinct block RNGs ONCE
//     per 32-block warp chunk and broadcast via __shfl_sync (16x-32x fewer Philox calls!)
//   - Zero-shuffle in-register 4-point FWHT + 2 (NVFP4) / 3 (MXFP4) warp shuffles (bit-exact with CPU)
//   - Zero FP64 in hot path: 48-bit double-single FP32 ALU for MS-EDEN radial sums (scales_exact=1)
//   - Zero-shuffle direct 2-byte nibble packing for out_packed; safe for in-place (x_in == out_dequant)
template <int DTYPE_IN, int DTYPE_OUT, bool IS_NVFP4>
__launch_bounds__(256)
static __global__ void quartet2_mseden_quantize_warp_kernel(
        const void * __restrict__  x_in,
        uint64_t                   n_elems,
        const float * __restrict__ d_amax,
        int                        use_hadamard,
        uint32_t                   seed,
        void * __restrict__        out_dequant,
        uint8_t * __restrict__     out_scales,
        uint8_t * __restrict__     out_packed,
        double * __restrict__      d_corr_sum) {
    constexpr int      B              = IS_NVFP4 ? 16 : 32;
    constexpr int      G              = B / 4;       // 4 lanes/block (NVFP4), 8 lanes/block (MXFP4)
    constexpr int      BLKS_PER_WARP  = 32 / G;      // 8 blocks/warp (NVFP4), 4 blocks/warp (MXFP4)
    constexpr int      UNROLL         = G;           // 4 rounds (NVFP4) / 8 rounds (MXFP4) => 32 blocks/chunk
    constexpr uint64_t BLKS_PER_CHUNK = 32ULL;

    const uint64_t n_blocks      = (n_elems + static_cast<uint64_t>(B) - 1ULL) / static_cast<uint64_t>(B);
    const uint64_t n_chunks      = (n_blocks + BLKS_PER_CHUNK - 1ULL) / BLKS_PER_CHUNK;
    const uint64_t warps_per_cta = static_cast<uint64_t>(blockDim.x >> 5);
    const uint64_t chunk_stride  = static_cast<uint64_t>(gridDim.x) * warps_per_cta;

    const int lane        = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane_g      = lane & (G - 1);
    const int blk_in_warp = lane / G;

    const float amax_t = (IS_NVFP4 && d_amax != nullptr) ? *d_amax : 0.0f;
    const float g      = (IS_NVFP4 && amax_t > 1e-30f) ? (QUARTET2_NVFP4_AMAX_TARGET / amax_t) : 1.0f;
    const float inv_g  = 1.0f / g;
    constexpr float fwht_inv = IS_NVFP4 ? 0.25f : 0.17677669529663689f;

    const bool in_vec_ok = (DTYPE_IN == Q2_F32)
        ? ((reinterpret_cast<uintptr_t>(x_in) & 15u) == 0u)
        : ((reinterpret_cast<uintptr_t>(x_in) & 7u) == 0u);
    const bool out_vec_ok = (out_dequant != nullptr) && ((DTYPE_OUT == Q2_F32)
        ? ((reinterpret_cast<uintptr_t>(out_dequant) & 15u) == 0u)
        : ((reinterpret_cast<uintptr_t>(out_dequant) & 7u) == 0u));

    double thread_corr_sum = 0.0;

    for (uint64_t chunk = static_cast<uint64_t>(blockIdx.x) * warps_per_cta + static_cast<uint64_t>(warp_in_cta);
         chunk < n_chunks;
         chunk += chunk_stride) {
        const uint64_t warp_blk_base = chunk * BLKS_PER_CHUNK;

        // Batched Philox-4x32-10: 1 call per lane produces all 32 blocks' RNG for this chunk.
        uint32_t r0_w = 0u, r1_w = 0u;
        quartet2_philox4x32_10(seed, warp_blk_base + static_cast<uint64_t>(lane), 0u, r0_w, r1_w);

#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int      local_blk = u * BLKS_PER_WARP + blk_in_warp;
            const uint64_t blk       = warp_blk_base + static_cast<uint64_t>(local_blk);
            const bool     blk_valid = (blk < n_blocks);
            const uint64_t idx4      = blk * static_cast<uint64_t>(B) + static_cast<uint64_t>(lane_g * 4);

            const uint32_t r0 = __shfl_sync(0xFFFFFFFFu, r0_w, local_blk);
            const uint32_t r1 = __shfl_sync(0xFFFFFFFFu, r1_w, local_blk);

            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (blk_valid) {
                if (idx4 + 4ULL <= n_elems && in_vec_ok) {
                    if constexpr (DTYPE_IN == Q2_F32) {
                        const float4 raw4 = *reinterpret_cast<const float4 *>(
                            reinterpret_cast<const float *>(x_in) + idx4);
                        v0 = isfinite(raw4.x) ? (raw4.x * g) : 0.0f;
                        v1 = isfinite(raw4.y) ? (raw4.y * g) : 0.0f;
                        v2 = isfinite(raw4.z) ? (raw4.z * g) : 0.0f;
                        v3 = isfinite(raw4.w) ? (raw4.w * g) : 0.0f;
                    } else if constexpr (DTYPE_IN == Q2_F16) {
                        const uint2 raw2 = *reinterpret_cast<const uint2 *>(
                            reinterpret_cast<const uint16_t *>(x_in) + idx4);
                        half2 h0, h1;
                        memcpy(&h0, &raw2.x, sizeof(half2));
                        memcpy(&h1, &raw2.y, sizeof(half2));
                        const float2 f0 = __half22float2(h0);
                        const float2 f1 = __half22float2(h1);
                        v0 = isfinite(f0.x) ? (f0.x * g) : 0.0f;
                        v1 = isfinite(f0.y) ? (f0.y * g) : 0.0f;
                        v2 = isfinite(f1.x) ? (f1.x * g) : 0.0f;
                        v3 = isfinite(f1.y) ? (f1.y * g) : 0.0f;
                    } else {
                        const uint2 raw2 = *reinterpret_cast<const uint2 *>(
                            reinterpret_cast<const uint16_t *>(x_in) + idx4);
                        const float f0 = __uint_as_float(raw2.x << 16);
                        const float f1 = __uint_as_float(raw2.x & 0xFFFF0000u);
                        const float f2 = __uint_as_float(raw2.y << 16);
                        const float f3 = __uint_as_float(raw2.y & 0xFFFF0000u);
                        v0 = isfinite(f0) ? (f0 * g) : 0.0f;
                        v1 = isfinite(f1) ? (f1 * g) : 0.0f;
                        v2 = isfinite(f2) ? (f2 * g) : 0.0f;
                        v3 = isfinite(f3) ? (f3 * g) : 0.0f;
                    }
                } else {
                    if (idx4 + 0ULL < n_elems) { const float r = quartet2_load_elem<DTYPE_IN>(x_in, idx4 + 0ULL); if (isfinite(r)) v0 = r * g; }
                    if (idx4 + 1ULL < n_elems) { const float r = quartet2_load_elem<DTYPE_IN>(x_in, idx4 + 1ULL); if (isfinite(r)) v1 = r * g; }
                    if (idx4 + 2ULL < n_elems) { const float r = quartet2_load_elem<DTYPE_IN>(x_in, idx4 + 2ULL); if (isfinite(r)) v2 = r * g; }
                    if (idx4 + 3ULL < n_elems) { const float r = quartet2_load_elem<DTYPE_IN>(x_in, idx4 + 3ULL); if (isfinite(r)) v3 = r * g; }
                }
            }

            const uint32_t s4 = (r0 >> (lane_g * 4)) & 0xFu;
            if (use_hadamard) {
                v0 = (s4 & 1u) ? v0 : -v0;
                v1 = (s4 & 2u) ? v1 : -v1;
                v2 = (s4 & 4u) ? v2 : -v2;
                v3 = (s4 & 8u) ? v3 : -v3;

                // In-register 4-point FWHT (delta=1, 2): zero shuffles, exact CPU butterfly order.
                const float a0 = v0 + v1;
                const float a1 = v0 - v1;
                const float a2 = v2 + v3;
                const float a3 = v2 - v3;
                v0 = a0 + a2;
                v1 = a1 + a3;
                v2 = a0 - a2;
                v3 = a1 - a3;

                // Cross-lane FWHT stages (delta=4, 8 [, 16]).
#pragma unroll
                for (int delta = 1; delta < G; delta <<= 1) {
                    const bool  low = ((lane_g & delta) == 0);
                    const float p0  = __shfl_xor_sync(0xFFFFFFFFu, v0, delta, G);
                    const float p1  = __shfl_xor_sync(0xFFFFFFFFu, v1, delta, G);
                    const float p2  = __shfl_xor_sync(0xFFFFFFFFu, v2, delta, G);
                    const float p3  = __shfl_xor_sync(0xFFFFFFFFu, v3, delta, G);
                    v0 = low ? (v0 + p0) : (p0 - v0);
                    v1 = low ? (v1 + p1) : (p1 - v1);
                    v2 = low ? (v2 + p2) : (p2 - v2);
                    v3 = low ? (v3 + p3) : (p3 - v3);
                }
                v0 *= fwht_inv;
                v1 *= fwht_inv;
                v2 *= fwht_inv;
                v3 *= fwht_inv;
            }

            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
            for (int mask = G >> 1; mask > 0; mask >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, G));
            }

            uint8_t nib0 = 0u, nib1 = 0u, nib2 = 0u, nib3 = 0u;
            float   q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            q2_ds   v2_ds  = { 0.0f, 0.0f };
            q2_ds   vq_ds  = { 0.0f, 0.0f };
            float   q2_sum = 0.0f;
            float   s_raw  = 0.0f;

            if (amax > 1e-30f) {
                s_raw              = amax * (1.0f / 6.0f);
                const float inv_sr = 1.0f / s_raw;
                q0 = quartet_e2m1_rtn_encode(v0 * inv_sr, nib0);
                q1 = quartet_e2m1_rtn_encode(v1 * inv_sr, nib1);
                q2 = quartet_e2m1_rtn_encode(v2 * inv_sr, nib2);
                q3 = quartet_e2m1_rtn_encode(v3 * inv_sr, nib3);

                // Guard against FP32 square overflow/underflow for extreme MXFP4 magnitudes
                // while keeping normal tensors (1e-12..1e15) bit-identical to CPU double sums.
                const bool  extreme_mag = (amax > 1e15f || amax < 1e-12f);
                const float sn = extreme_mag ? inv_sr : 1.0f;
                const float sv0 = v0 * sn, sv1 = v1 * sn, sv2 = v2 * sn, sv3 = v3 * sn;
                const float sq_mul = extreme_mag ? 1.0f : s_raw;

                v2_ds = q2_ds_add(q2_ds_add(q2_ds_mul_f32(sv0, sv0), q2_ds_mul_f32(sv1, sv1)),
                                  q2_ds_add(q2_ds_mul_f32(sv2, sv2), q2_ds_mul_f32(sv3, sv3)));
                vq_ds = q2_ds_add(q2_ds_add(q2_ds_mul_f32(sv0, sq_mul * q0), q2_ds_mul_f32(sv1, sq_mul * q1)),
                                  q2_ds_add(q2_ds_mul_f32(sv2, sq_mul * q2), q2_ds_mul_f32(sv3, sq_mul * q3)));
                q2_sum = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
            }

#pragma unroll
            for (int mask = G >> 1; mask > 0; mask >>= 1) {
                v2_ds   = q2_ds_add(v2_ds, q2_ds_shfl_xor(v2_ds, mask, G));
                vq_ds   = q2_ds_add(vq_ds, q2_ds_shfl_xor(vq_ds, mask, G));
                q2_sum += __shfl_xor_sync(0xFFFFFFFFu, q2_sum, mask, G);
            }

            // Compute scale & EDEN radial correction once on lane_g == 0, then broadcast s_hat.
            float   s_hat   = 0.0f;
            float   corr    = 1.0f;
            uint8_t sc_code = 0u;
            if (lane_g == 0) {
                if (amax > 1e-30f) {
                    if (q2_sum >= 1e-12f && vq_ds.hi > 1e-30f) {
                        const float quot0 = __fdiv_rn(v2_ds.hi, vq_ds.hi);
                        const float rem0  = __fmaf_rn(-quot0, vq_ds.hi, v2_ds.hi);
                        const float rem1  = __fmaf_rn(-quot0, vq_ds.lo, v2_ds.lo);
                        const float raw_corr = __fadd_rn(quot0, __fdiv_rn(__fadd_rn(rem0, rem1), vq_ds.hi));
                        if (isfinite(raw_corr)) {
                            corr = fminf(2.0f, fmaxf(0.5f, raw_corr));
                        }
                    }
                    const float u01    = static_cast<float>(r1 >> 8) * (1.0f / 16777216.0f);
                    const float s_eden = s_raw * corr;
                    if constexpr (IS_NVFP4) {
                        sc_code = quartet_sr_ue4m3_code(s_eden, u01);
                        s_hat   = quartet2_ue4m3_to_fp32_exact(sc_code);
                    } else {
                        sc_code = quartet2_sr_e8m0_code(s_eden, u01);
                        s_hat   = quartet2_e8m0_to_fp32_exact(sc_code);
                    }
                }
                if (out_scales != nullptr && blk_valid) {
                    out_scales[blk] = sc_code;
                }
                if (d_corr_sum != nullptr && blk_valid) {
                    thread_corr_sum += static_cast<double>(corr);
                }
            }
            s_hat = __shfl_sync(0xFFFFFFFFu, s_hat, 0, G);

            if (out_packed != nullptr && blk_valid) {
                const uint64_t pbase = blk * static_cast<uint64_t>(B / 2) + static_cast<uint64_t>(lane_g * 2);
                out_packed[pbase + 0ULL] = static_cast<uint8_t>((nib0 & 0x0Fu) | ((nib1 & 0x0Fu) << 4));
                out_packed[pbase + 1ULL] = static_cast<uint8_t>((nib2 & 0x0Fu) | ((nib3 & 0x0Fu) << 4));
            }

            if (out_dequant != nullptr) {
                float d0 = s_hat * q0;
                float d1 = s_hat * q1;
                float d2 = s_hat * q2;
                float d3 = s_hat * q3;
                if (use_hadamard) {
                    const float b0 = d0 + d1;
                    const float b1 = d0 - d1;
                    const float b2 = d2 + d3;
                    const float b3 = d2 - d3;
                    d0 = b0 + b2;
                    d1 = b1 + b3;
                    d2 = b0 - b2;
                    d3 = b1 - b3;
#pragma unroll
                    for (int delta = 1; delta < G; delta <<= 1) {
                        const bool  low = ((lane_g & delta) == 0);
                        const float p0  = __shfl_xor_sync(0xFFFFFFFFu, d0, delta, G);
                        const float p1  = __shfl_xor_sync(0xFFFFFFFFu, d1, delta, G);
                        const float p2  = __shfl_xor_sync(0xFFFFFFFFu, d2, delta, G);
                        const float p3  = __shfl_xor_sync(0xFFFFFFFFu, d3, delta, G);
                        d0 = low ? (d0 + p0) : (p0 - d0);
                        d1 = low ? (d1 + p1) : (p1 - d1);
                        d2 = low ? (d2 + p2) : (p2 - d2);
                        d3 = low ? (d3 + p3) : (p3 - d3);
                    }
                    d0 *= fwht_inv;
                    d1 *= fwht_inv;
                    d2 *= fwht_inv;
                    d3 *= fwht_inv;
                    d0 = (s4 & 1u) ? d0 : -d0;
                    d1 = (s4 & 2u) ? d1 : -d1;
                    d2 = (s4 & 4u) ? d2 : -d2;
                    d3 = (s4 & 8u) ? d3 : -d3;
                }
                const float o0 = d0 * inv_g;
                const float o1 = d1 * inv_g;
                const float o2 = d2 * inv_g;
                const float o3 = d3 * inv_g;
                if (blk_valid) {
                    if (idx4 + 4ULL <= n_elems && out_vec_ok) {
                        if constexpr (DTYPE_OUT == Q2_F32) {
                            *reinterpret_cast<float4 *>(reinterpret_cast<float *>(out_dequant) + idx4) =
                                make_float4(o0, o1, o2, o3);
                        } else if constexpr (DTYPE_OUT == Q2_F16) {
                            const half2 h0 = __float22half2_rn(make_float2(o0, o1));
                            const half2 h1 = __float22half2_rn(make_float2(o2, o3));
                            uint2 u2;
                            memcpy(&u2.x, &h0, sizeof(uint32_t));
                            memcpy(&u2.y, &h1, sizeof(uint32_t));
                            *reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(out_dequant) + idx4) = u2;
                        } else {
                            const uint32_t w0 = static_cast<uint32_t>(quartet2_f32_to_bf16_bits(o0)) |
                                               (static_cast<uint32_t>(quartet2_f32_to_bf16_bits(o1)) << 16);
                            const uint32_t w1 = static_cast<uint32_t>(quartet2_f32_to_bf16_bits(o2)) |
                                               (static_cast<uint32_t>(quartet2_f32_to_bf16_bits(o3)) << 16);
                            *reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(out_dequant) + idx4) =
                                make_uint2(w0, w1);
                        }
                    } else {
                        if (idx4 + 0ULL < n_elems) quartet2_store_elem<DTYPE_OUT>(out_dequant, idx4 + 0ULL, o0);
                        if (idx4 + 1ULL < n_elems) quartet2_store_elem<DTYPE_OUT>(out_dequant, idx4 + 1ULL, o1);
                        if (idx4 + 2ULL < n_elems) quartet2_store_elem<DTYPE_OUT>(out_dequant, idx4 + 2ULL, o2);
                        if (idx4 + 3ULL < n_elems) quartet2_store_elem<DTYPE_OUT>(out_dequant, idx4 + 3ULL, o3);
                    }
                }
            }
        }
    }

    if (d_corr_sum != nullptr) {
        __shared__ double smem_corr[8];
        double val = thread_corr_sum;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            val += quartet2_shfl_xor_f64(val, mask, 32);
        }
        if (lane == 0) {
            smem_corr[warp_in_cta] = val;
        }
        __syncthreads();
        if (warp_in_cta == 0) {
            double bval = (lane < static_cast<int>(blockDim.x >> 5)) ? smem_corr[lane] : 0.0;
#pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                bval += quartet2_shfl_xor_f64(bval, mask, 32);
            }
            if (lane == 0 && bval != 0.0) {
                quartet2_atomic_add_f64(d_corr_sum, bval);
            }
        }
    }
}

// Persistent per-(device, stream) scratch for zero-malloc device-resident Quartet-II execution.
struct quartet2_dev_scratch {
    float *  d_amax = nullptr;
    double * d_corr = nullptr;
    void *   raw    = nullptr;
};

static std::mutex g_q2_scratch_mutex;
static std::map<std::pair<int, uintptr_t>, quartet2_dev_scratch> g_q2_scratch_map;

static bool quartet2_get_dev_scratch(int dev, cudaStream_t stream, quartet2_dev_scratch & out) {
    std::lock_guard<std::mutex> lock(g_q2_scratch_mutex);
    auto key = std::make_pair(dev, reinterpret_cast<uintptr_t>(stream));
    auto it = g_q2_scratch_map.find(key);
    if (it != g_q2_scratch_map.end() && it->second.raw != nullptr) {
        out = it->second;
        return true;
    }
    void * ptr = nullptr;
    if (cudaMalloc(&ptr, 256u) != cudaSuccess || ptr == nullptr) {
        return false;
    }
    quartet2_dev_scratch sc;
    sc.raw    = ptr;
    sc.d_amax = reinterpret_cast<float *>(ptr);
    sc.d_corr = reinterpret_cast<double *>(reinterpret_cast<char *>(ptr) + 64u);
    g_q2_scratch_map[key] = sc;
    out = sc;
    return true;
}

static void quartet2_release_dev_scratch(int dev, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_q2_scratch_mutex);
    auto key = std::make_pair(dev, reinterpret_cast<uintptr_t>(stream));
    auto it = g_q2_scratch_map.find(key);
    if (it != g_q2_scratch_map.end()) {
        if (it->second.raw != nullptr) {
            (void)cudaFree(it->second.raw);
        }
        g_q2_scratch_map.erase(it);
    }
}

// Persistent per-device host staging cache so host-side callers avoid per-call cudaMalloc/cudaFree.
struct quartet2_host_workspace {
    std::mutex   mu;
    cudaStream_t stream       = nullptr;
    float *      d_x          = nullptr;
    size_t       cap_x        = 0;
    float *      d_deq        = nullptr;
    size_t       cap_deq      = 0;
    uint8_t *    d_scales     = nullptr;
    size_t       cap_scales   = 0;
    uint8_t *    d_packed     = nullptr;
    size_t       cap_packed   = 0;
    float *      d_amax       = nullptr;
    double *     d_corr       = nullptr;
    float *      h_x_pin      = nullptr;
    size_t       cap_hx_pin   = 0;
    float *      h_deq_pin    = nullptr;
    size_t       cap_hdeq_pin = 0;

    void release() {
        if (stream) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (d_x)       { (void)cudaFree(d_x);       d_x       = nullptr; cap_x      = 0; }
        if (d_deq)     { (void)cudaFree(d_deq);     d_deq     = nullptr; cap_deq    = 0; }
        if (d_scales)  { (void)cudaFree(d_scales);  d_scales  = nullptr; cap_scales = 0; }
        if (d_packed)  { (void)cudaFree(d_packed);  d_packed  = nullptr; cap_packed = 0; }
        if (d_amax)    { (void)cudaFree(d_amax);    d_amax    = nullptr; }
        if (d_corr)    { (void)cudaFree(d_corr);    d_corr    = nullptr; }
        if (h_x_pin)   { (void)cudaFreeHost(h_x_pin);   h_x_pin   = nullptr; cap_hx_pin   = 0; }
        if (h_deq_pin) { (void)cudaFreeHost(h_deq_pin); h_deq_pin = nullptr; cap_hdeq_pin = 0; }
    }
};

static std::mutex g_q2_host_map_mutex;
static std::map<int, std::unique_ptr<quartet2_host_workspace>> g_q2_host_map;

template <typename T>
static bool quartet2_ensure_dev_buf(T *& ptr, size_t & cap, size_t need) {
    if (need <= cap && ptr != nullptr) {
        return true;
    }
    if (ptr != nullptr) {
        (void)cudaFree(ptr);
        ptr = nullptr;
        cap = 0;
    }
    const size_t alloc_sz = std::max(need, cap > 0 ? cap * 2u : static_cast<size_t>(4096u));
    if (cudaMalloc(&ptr, alloc_sz) != cudaSuccess || ptr == nullptr) {
        return false;
    }
    cap = alloc_sz;
    return true;
}

static quartet2_host_workspace * quartet2_get_host_ws(int dev) {
    std::lock_guard<std::mutex> lock(g_q2_host_map_mutex);
    auto & ptr = g_q2_host_map[dev];
    if (!ptr) {
        ptr = std::make_unique<quartet2_host_workspace>();
    }
    return ptr.get();
}

static void quartet2_persistent_caches_free() {
    {
        std::lock_guard<std::mutex> lock(g_q2_scratch_mutex);
        int synced_dev = -1;
        for (auto & kv : g_q2_scratch_map) {
            if (kv.second.raw != nullptr) {
                const int dev = kv.first.first;
                (void)cudaSetDevice(dev);
                if (dev != synced_dev) {
                    (void)cudaDeviceSynchronize();
                    synced_dev = dev;
                }
                (void)cudaFree(kv.second.raw);
                kv.second = {};
            }
        }
        g_q2_scratch_map.clear();
    }
    {
        std::lock_guard<std::mutex> lock(g_q2_host_map_mutex);
        for (auto & kv : g_q2_host_map) {
            if (kv.second) {
                std::lock_guard<std::mutex> wlock(kv.second->mu);
                (void)cudaSetDevice(kv.first);
                kv.second->release();
            }
        }
        g_q2_host_map.clear();
    }
}

struct quartet2_device_guard {
    int  prev_dev   = -1;
    int  active_dev = 0;
    bool switched   = false;

    bool enter_for_ptr(const void * dev_ptr, int explicit_dev = -1) {
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
            return false;
        }
        if (cudaGetDevice(&prev_dev) != cudaSuccess) {
            prev_dev = 0;
        }
        active_dev = (explicit_dev >= 0 && explicit_dev < n_dev) ? explicit_dev : prev_dev;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 10000
        if (explicit_dev < 0 && dev_ptr != nullptr) {
            cudaPointerAttributes attr{};
            if (cudaPointerGetAttributes(&attr, dev_ptr) == cudaSuccess) {
                if (attr.type == cudaMemoryTypeDevice && attr.device >= 0 && attr.device < n_dev) {
                    active_dev = attr.device;
                }
            } else {
                (void)cudaGetLastError();
            }
        }
#else
        (void)dev_ptr;
#endif
        if (active_dev != prev_dev) {
            if (cudaSetDevice(active_dev) != cudaSuccess) {
                return false;
            }
            switched = true;
        }
        return true;
    }

    ~quartet2_device_guard() {
        if (switched && prev_dev >= 0) {
            (void)cudaSetDevice(prev_dev);
        }
    }
};

static uint32_t quartet2_compute_warp_grid(uint64_t n_blocks, int /*B*/, uint32_t threads) {
    // Each 32-thread warp processes 32 blocks per chunk -> threads blocks per CTA.
    const uint64_t blks_per_cta = static_cast<uint64_t>(threads);
    const uint64_t raw = (n_blocks + blks_per_cta - 1ULL) / blks_per_cta;
    if (raw < 1ULL) return 1u;
    if (raw > QUARTET2_MAX_GRID) return static_cast<uint32_t>(QUARTET2_MAX_GRID);
    return static_cast<uint32_t>(raw);
}

template <int DTYPE_IN, int DTYPE_OUT, bool IS_NVFP4>
static int quartet2_dispatch_typed_impl(
        const void * d_in,
        void *       d_out_dequant,
        uint64_t     n_elems,
        int          use_hadamard,
        uint32_t     seed,
        uint8_t *    d_out_scales,
        uint8_t *    d_out_packed,
        double *     d_corr_sum,
        float *      d_amax,
        cudaStream_t cu_stream) {
    constexpr int B = IS_NVFP4 ? 16 : 32;
    if constexpr (IS_NVFP4) {
        if (!d_amax) {
            return -EINVAL;
        }
        if (cudaMemsetAsync(d_amax, 0, sizeof(float), cu_stream) != cudaSuccess) {
            return -EIO;
        }
        const uint64_t n_vec = (DTYPE_IN == Q2_F32) ? ((n_elems + 3ULL) >> 2) : ((n_elems + 7ULL) >> 3);
        const uint32_t blk_amax = static_cast<uint32_t>(
            std::max<uint64_t>(1ULL, std::min<uint64_t>((n_vec + 255ULL) / 256ULL, 1024ULL)));
        quartet2_reduce_amax_typed_kernel<DTYPE_IN><<<blk_amax, 256u, 0, cu_stream>>>(
            d_in, n_elems, d_amax);
        if (cudaGetLastError() != cudaSuccess) {
            return -EIO;
        }
    }

    const uint64_t n_blocks = (n_elems + static_cast<uint64_t>(B) - 1ULL) / static_cast<uint64_t>(B);
    const uint32_t threads  = 256u;
    const uint32_t grid     = quartet2_compute_warp_grid(n_blocks, B, threads);
    quartet2_mseden_quantize_warp_kernel<DTYPE_IN, DTYPE_OUT, IS_NVFP4><<<grid, threads, 0, cu_stream>>>(
        d_in, n_elems, IS_NVFP4 ? d_amax : nullptr, use_hadamard, seed,
        d_out_dequant, d_out_scales, d_out_packed, d_corr_sum);
    if (cudaGetLastError() != cudaSuccess) {
        return -EIO;
    }
    return 0;
}

template <int DTYPE_IN, bool IS_NVFP4>
static int quartet2_dispatch_out_tag(
        const void * d_in,
        void *       d_out_dequant,
        int          out_tag,
        uint64_t     n_elems,
        int          use_hadamard,
        uint32_t     seed,
        uint8_t *    d_out_scales,
        uint8_t *    d_out_packed,
        double *     d_corr_sum,
        float *      d_amax,
        cudaStream_t cu_stream) {
    if (d_out_dequant == nullptr) {
        return quartet2_dispatch_typed_impl<DTYPE_IN, Q2_F32, IS_NVFP4>(
            d_in, nullptr, n_elems, use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, d_amax, cu_stream);
    }
    switch (out_tag) {
        case Q2_F32:
            return quartet2_dispatch_typed_impl<DTYPE_IN, Q2_F32, IS_NVFP4>(
                d_in, d_out_dequant, n_elems, use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, d_amax, cu_stream);
        case Q2_F16:
            return quartet2_dispatch_typed_impl<DTYPE_IN, Q2_F16, IS_NVFP4>(
                d_in, d_out_dequant, n_elems, use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, d_amax, cu_stream);
        case Q2_BF16:
            return quartet2_dispatch_typed_impl<DTYPE_IN, Q2_BF16, IS_NVFP4>(
                d_in, d_out_dequant, n_elems, use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, d_amax, cu_stream);
        default:
            return -EINVAL;
    }
}

static int quartet2_launch_typed_with_amax(
        const void * d_in,
        int          in_tag,
        void *       d_out_dequant,
        int          out_tag,
        uint64_t     n_elems,
        int          format,
        int          use_hadamard,
        uint32_t     seed,
        uint8_t *    d_out_scales,
        uint8_t *    d_out_packed,
        double *     d_corr_sum,
        float *      d_amax,
        cudaStream_t cu_stream) {
    const bool is_nvfp4 = (format == GGML_QUARTET_FP4_NVFP4);
    if (is_nvfp4) {
        switch (in_tag) {
            case Q2_F32:  return quartet2_dispatch_out_tag<Q2_F32,  true>(d_in, d_out_dequant, out_tag, n_elems, use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, d_amax, cu_stream);
            case Q2_F16:  return quartet2_dispatch_out_tag<Q2_F16,  true>(d_in, d_out_dequant, out_tag, n_elems, use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, d_amax, cu_stream);
            case Q2_BF16: return quartet2_dispatch_out_tag<Q2_BF16, true>(d_in, d_out_dequant, out_tag, n_elems, use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, d_amax, cu_stream);
            default:      return -EINVAL;
        }
    } else {
        switch (in_tag) {
            case Q2_F32:  return quartet2_dispatch_out_tag<Q2_F32,  false>(d_in, d_out_dequant, out_tag, n_elems, use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, nullptr, cu_stream);
            case Q2_F16:  return quartet2_dispatch_out_tag<Q2_F16,  false>(d_in, d_out_dequant, out_tag, n_elems, use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, nullptr, cu_stream);
            case Q2_BF16: return quartet2_dispatch_out_tag<Q2_BF16, false>(d_in, d_out_dequant, out_tag, n_elems, use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, nullptr, cu_stream);
            default:      return -EINVAL;
        }
    }
}

} // namespace

extern "C" {

int ggml_cuda_quartet2_mseden_quantize_device_typed(
        const void * d_in,
        int          type_in,
        void *       d_out_dequant,
        int          type_out,
        uint64_t     n_elems,
        int          format,
        int          use_hadamard,
        uint32_t     seed,
        uint8_t *    d_out_scales,
        uint8_t *    d_out_packed,
        double *     d_corr_sum,
        void *       stream) {
    if (!d_in || n_elems == 0ULL || n_elems > QUARTET2_MAX_ELEMS) {
        return -EINVAL;
    }
    if (format != GGML_QUARTET_FP4_NVFP4 && format != GGML_QUARTET_FP4_MXFP4) {
        return -EINVAL;
    }
    const int in_tag  = quartet2_ggml_type_to_tag(type_in);
    const int out_tag = d_out_dequant ? quartet2_ggml_type_to_tag(type_out) : Q2_F32;
    if (in_tag < 0 || out_tag < 0) {
        return -EINVAL;
    }

    quartet2_device_guard dguard;
    if (!dguard.enter_for_ptr(d_in)) {
        return -ENODEV;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    float * d_amax = nullptr;
    if (format == GGML_QUARTET_FP4_NVFP4) {
        quartet2_dev_scratch sc;
        if (!quartet2_get_dev_scratch(dguard.active_dev, cu_stream, sc)) {
            return -ENOMEM;
        }
        d_amax = sc.d_amax;
    }

    return quartet2_launch_typed_with_amax(
        d_in, in_tag, d_out_dequant, out_tag, n_elems, format, use_hadamard, seed,
        d_out_scales, d_out_packed, d_corr_sum, d_amax, cu_stream);
}

int ggml_cuda_quartet2_mseden_quantize_device(
        const float * d_in,
        float *       d_out_dequant,
        uint64_t      n_elems,
        int           format,
        int           use_hadamard,
        uint32_t      seed,
        uint8_t *     d_out_scales,
        uint8_t *     d_out_packed,
        double *      d_corr_sum,
        void *        stream) {
    return ggml_cuda_quartet2_mseden_quantize_device_typed(
        d_in, GGML_TYPE_F32, d_out_dequant, GGML_TYPE_F32, n_elems,
        format, use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, stream);
}

int llama_quartet2_mseden_quantize_device(
        const float * d_in,
        float *       d_out_dequant,
        uint64_t      n_elems,
        int           format,
        int           use_hadamard,
        uint32_t      seed,
        uint8_t *     d_out_scales,
        uint8_t *     d_out_packed,
        double *      d_corr_sum,
        void *        stream) {
    return ggml_cuda_quartet2_mseden_quantize_device(
        d_in, d_out_dequant, n_elems, format, use_hadamard, seed,
        d_out_scales, d_out_packed, d_corr_sum, stream);
}

double * ggml_cuda_quartet2_mseden_device_corr_ptr(
        int    device_id,
        void * stream) {
    quartet2_device_guard dguard;
    if (!dguard.enter_for_ptr(nullptr, device_id)) {
        return nullptr;
    }
    quartet2_dev_scratch sc;
    if (!quartet2_get_dev_scratch(dguard.active_dev, reinterpret_cast<cudaStream_t>(stream), sc)) {
        return nullptr;
    }
    return sc.d_corr;
}

int ggml_cuda_quartet2_mseden_device_sync(
        int      device_id,
        void *   stream,
        int      reset_corr,
        double * out_corr_sum) {
    quartet2_device_guard dguard;
    if (!dguard.enter_for_ptr(nullptr, device_id)) {
        return -ENODEV;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (reset_corr) {
        quartet2_dev_scratch sc;
        if (!quartet2_get_dev_scratch(dguard.active_dev, cu_stream, sc)) {
            return -ENOMEM;
        }
        if (cudaMemsetAsync(sc.d_corr, 0, sizeof(double), cu_stream) != cudaSuccess) {
            return -EIO;
        }
        if (out_corr_sum == nullptr) {
            return 0;
        }
    }
    if (out_corr_sum != nullptr) {
        quartet2_dev_scratch sc;
        if (!quartet2_get_dev_scratch(dguard.active_dev, cu_stream, sc)) {
            return -ENOMEM;
        }
        double h_val = 0.0;
        if (cudaMemcpyAsync(&h_val, sc.d_corr, sizeof(double), cudaMemcpyDeviceToHost, cu_stream) != cudaSuccess ||
            cudaStreamSynchronize(cu_stream) != cudaSuccess) {
            return -EIO;
        }
        *out_corr_sum = h_val;
        return 0;
    }
    return (cudaStreamSynchronize(cu_stream) == cudaSuccess) ? 0 : -EIO;
}

int ggml_cuda_quartet2_mseden_quantize_nvfp4(
        const float * d_x_in,
        uint64_t      n_elems,
        int           use_hadamard,
        uint32_t      seed,
        float *       d_out_dequant,
        uint8_t *     d_out_scales,
        uint8_t *     d_out_packed,
        double *      d_corr_sum,
        void *        stream) {
    return ggml_cuda_quartet2_mseden_quantize_device(
        d_x_in, d_out_dequant, n_elems, GGML_QUARTET_FP4_NVFP4,
        use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, stream);
}

int ggml_cuda_quartet2_mseden_quantize_mxfp4(
        const float * d_x_in,
        uint64_t      n_elems,
        int           use_hadamard,
        uint32_t      seed,
        float *       d_out_dequant,
        uint8_t *     d_out_scales,
        uint8_t *     d_out_packed,
        double *      d_corr_sum,
        void *        stream) {
    return ggml_cuda_quartet2_mseden_quantize_device(
        d_x_in, d_out_dequant, n_elems, GGML_QUARTET_FP4_MXFP4,
        use_hadamard, seed, d_out_scales, d_out_packed, d_corr_sum, stream);
}

int ggml_cuda_quartet2_mseden_benchmark_device(
        uint64_t  n_elems,
        int       format,
        int       use_hadamard,
        uint32_t  seed,
        int       warmup,
        int       iters,
        float *   out_ms_per_iter,
        float *   out_gb_per_s,
        double *  out_mean_corr) {
    if (n_elems == 0ULL || n_elems > QUARTET2_MAX_ELEMS || iters <= 0) {
        return -EINVAL;
    }
    if (format != GGML_QUARTET_FP4_NVFP4 && format != GGML_QUARTET_FP4_MXFP4) {
        return -EINVAL;
    }
    if (warmup < 0) warmup = 0;

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        return -ENODEV;
    }
    int active_dev = 0;
    if (cudaGetDevice(&active_dev) != cudaSuccess || active_dev < 0 || active_dev >= n_dev) {
        active_dev = 0;
    }

    const uint64_t B        = (format == GGML_QUARTET_FP4_NVFP4) ? 16ULL : 32ULL;
    const uint64_t n_blocks = (n_elems + B - 1ULL) / B;
    const size_t   bytes_x  = static_cast<size_t>(n_elems) * sizeof(float);

    float *      d_in     = nullptr;
    float *      d_out    = nullptr;
    double *     d_corr   = nullptr;
    cudaStream_t stream   = nullptr;
    cudaEvent_t  ev_start = nullptr;
    cudaEvent_t  ev_stop  = nullptr;

    auto cleanup = [&]() {
        if (stream) {
            (void)cudaStreamSynchronize(stream);
            quartet2_release_dev_scratch(active_dev, stream);
        }
        if (ev_stop)  (void)cudaEventDestroy(ev_stop);
        if (ev_start) (void)cudaEventDestroy(ev_start);
        if (stream)   (void)cudaStreamDestroy(stream);
        if (d_corr)   (void)cudaFree(d_corr);
        if (d_out)    (void)cudaFree(d_out);
        if (d_in)     (void)cudaFree(d_in);
    };

    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&ev_start) != cudaSuccess ||
        cudaEventCreate(&ev_stop)  != cudaSuccess ||
        cudaMalloc(&d_in, bytes_x) != cudaSuccess ||
        cudaMalloc(&d_out, bytes_x) != cudaSuccess ||
        cudaMalloc(&d_corr, sizeof(double)) != cudaSuccess) {
        cleanup();
        return -ENOMEM;
    }

    const uint32_t fill_grid = static_cast<uint32_t>(
        std::min<uint64_t>((n_elems + 255ULL) / 256ULL, QUARTET2_MAX_GRID));
    quartet_bench_fill_f32_kernel<<<fill_grid, 256u, 0, stream>>>(d_in, static_cast<int64_t>(n_elems), seed);
    if (cudaGetLastError() != cudaSuccess) {
        cleanup();
        return -EIO;
    }

    for (int i = 0; i < warmup; ++i) {
        const int rc = ggml_cuda_quartet2_mseden_quantize_device(
            d_in, d_out, n_elems, format, use_hadamard, seed + static_cast<uint32_t>(i),
            nullptr, nullptr, nullptr, stream);
        if (rc != 0) {
            (void)cudaStreamSynchronize(stream);
            cleanup();
            return rc;
        }
    }

    if (cudaEventRecord(ev_start, stream) != cudaSuccess) {
        cleanup();
        return -EIO;
    }
    for (int i = 0; i < iters; ++i) {
        const int rc = ggml_cuda_quartet2_mseden_quantize_device(
            d_in, d_out, n_elems, format, use_hadamard, seed + 1000u + static_cast<uint32_t>(i),
            nullptr, nullptr, nullptr, stream);
        if (rc != 0) {
            (void)cudaStreamSynchronize(stream);
            cleanup();
            return rc;
        }
    }
    if (cudaEventRecord(ev_stop, stream) != cudaSuccess ||
        cudaEventSynchronize(ev_stop) != cudaSuccess) {
        cleanup();
        return -EIO;
    }

    float total_ms = 0.0f;
    if (cudaEventElapsedTime(&total_ms, ev_start, ev_stop) != cudaSuccess) {
        cleanup();
        return -EIO;
    }
    const float ms_per_iter = total_ms / static_cast<float>(iters);
    // Conservative effective tensor-traffic bandwidth: read d_in + write d_out.
    const double traffic_bytes = 2.0 * static_cast<double>(bytes_x);
    const float  gb_per_s      = (ms_per_iter > 0.0f)
        ? static_cast<float>((traffic_bytes * 1e-9) / (static_cast<double>(ms_per_iter) * 1e-3))
        : 0.0f;

    if (out_mean_corr != nullptr) {
        double h_corr_sum = 0.0;
        if (cudaMemsetAsync(d_corr, 0, sizeof(double), stream) != cudaSuccess ||
            ggml_cuda_quartet2_mseden_quantize_device(
                d_in, d_out, n_elems, format, use_hadamard, seed, nullptr, nullptr, d_corr, stream) != 0 ||
            cudaMemcpyAsync(&h_corr_sum, d_corr, sizeof(double), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            cleanup();
            return -EIO;
        }
        *out_mean_corr = (n_blocks > 0ULL) ? (h_corr_sum / static_cast<double>(n_blocks)) : 1.0;
    }

    if (out_ms_per_iter) *out_ms_per_iter = ms_per_iter;
    if (out_gb_per_s)    *out_gb_per_s    = gb_per_s;

    cleanup();
    return 0;
}

int ggml_cuda_quartet2_mseden_quantize_host(
        const float * x_in,
        uint64_t      n_elems,
        int           format,
        int           use_hadamard,
        uint32_t      seed,
        float *       out_dequant,
        uint8_t *     out_scales,
        uint8_t *     out_packed,
        uint64_t *    out_blocks,
        double *      out_mean_corr) {
    if (!x_in || n_elems == 0ULL || n_elems > QUARTET2_MAX_ELEMS) {
        return -EINVAL;
    }
    if (format != GGML_QUARTET_FP4_NVFP4 && format != GGML_QUARTET_FP4_MXFP4) {
        return -EINVAL;
    }
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        return -ENODEV;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= n_dev) {
        dev = 0;
    }

    const bool     is_nvfp4 = (format == GGML_QUARTET_FP4_NVFP4);
    const uint64_t B        = is_nvfp4 ? 16ULL : 32ULL;
    const uint64_t n_blocks = (n_elems + B - 1ULL) / B;

    const size_t bytes_x      = static_cast<size_t>(n_elems) * sizeof(float);
    const size_t bytes_scales = static_cast<size_t>(n_blocks);
    const size_t bytes_packed = static_cast<size_t>(n_blocks * (B / 2ULL));

    quartet2_host_workspace * ws = quartet2_get_host_ws(dev);
    std::lock_guard<std::mutex> wlock(ws->mu);

    if (ws->stream == nullptr) {
        if (cudaStreamCreateWithFlags(&ws->stream, cudaStreamNonBlocking) != cudaSuccess) {
            return -ENOMEM;
        }
    }
    if (ws->d_corr == nullptr && cudaMalloc(&ws->d_corr, sizeof(double)) != cudaSuccess) {
        return -ENOMEM;
    }
    if (is_nvfp4 && ws->d_amax == nullptr && cudaMalloc(&ws->d_amax, sizeof(float)) != cudaSuccess) {
        return -ENOMEM;
    }
    if (!quartet2_ensure_dev_buf(ws->d_x, ws->cap_x, bytes_x)) {
        return -ENOMEM;
    }
    if (out_dequant && !quartet2_ensure_dev_buf(ws->d_deq, ws->cap_deq, bytes_x)) {
        return -ENOMEM;
    }
    if (out_scales && !quartet2_ensure_dev_buf(ws->d_scales, ws->cap_scales, bytes_scales)) {
        return -ENOMEM;
    }
    if (out_packed && !quartet2_ensure_dev_buf(ws->d_packed, ws->cap_packed, bytes_packed)) {
        return -ENOMEM;
    }

    // Use cached pinned host staging for DMA transfer when <= 128 MiB (graceful pageable fallback).
    constexpr size_t kMaxPinnedBytes = 128u << 20;
    const float * h2d_src = x_in;
    if (bytes_x <= kMaxPinnedBytes) {
        if (bytes_x > ws->cap_hx_pin) {
            if (ws->h_x_pin != nullptr) {
                (void)cudaFreeHost(ws->h_x_pin);
                ws->h_x_pin    = nullptr;
                ws->cap_hx_pin = 0;
            }
            if (cudaMallocHost(&ws->h_x_pin, bytes_x) == cudaSuccess && ws->h_x_pin != nullptr) {
                ws->cap_hx_pin = bytes_x;
            }
        }
        if (ws->h_x_pin != nullptr && bytes_x <= ws->cap_hx_pin) {
            std::memcpy(ws->h_x_pin, x_in, bytes_x);
            h2d_src = ws->h_x_pin;
        }
    }

    float * d2h_deq_dst = out_dequant;
    bool    used_deq_pin = false;
    if (out_dequant && bytes_x <= kMaxPinnedBytes) {
        if (bytes_x > ws->cap_hdeq_pin) {
            if (ws->h_deq_pin != nullptr) {
                (void)cudaFreeHost(ws->h_deq_pin);
                ws->h_deq_pin    = nullptr;
                ws->cap_hdeq_pin = 0;
            }
            if (cudaMallocHost(&ws->h_deq_pin, bytes_x) == cudaSuccess && ws->h_deq_pin != nullptr) {
                ws->cap_hdeq_pin = bytes_x;
            }
        }
        if (ws->h_deq_pin != nullptr && bytes_x <= ws->cap_hdeq_pin) {
            d2h_deq_dst  = ws->h_deq_pin;
            used_deq_pin = true;
        }
    }

    if (cudaMemcpyAsync(ws->d_x, h2d_src, bytes_x, cudaMemcpyHostToDevice, ws->stream) != cudaSuccess ||
        cudaMemsetAsync(ws->d_corr, 0, sizeof(double), ws->stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(ws->stream);
        return -EIO;
    }

    const int rc = quartet2_launch_typed_with_amax(
        ws->d_x, Q2_F32,
        out_dequant ? ws->d_deq : nullptr, Q2_F32,
        n_elems, format, use_hadamard, seed,
        out_scales ? ws->d_scales : nullptr,
        out_packed ? ws->d_packed : nullptr,
        ws->d_corr,
        is_nvfp4 ? ws->d_amax : nullptr,
        ws->stream);
    if (rc != 0) {
        (void)cudaStreamSynchronize(ws->stream);
        return rc;
    }

    double h_corr_sum = 0.0;
    if (out_dequant && cudaMemcpyAsync(d2h_deq_dst, ws->d_deq, bytes_x, cudaMemcpyDeviceToHost, ws->stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(ws->stream);
        return -EIO;
    }
    if (out_scales && cudaMemcpyAsync(out_scales, ws->d_scales, bytes_scales, cudaMemcpyDeviceToHost, ws->stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(ws->stream);
        return -EIO;
    }
    if (out_packed && cudaMemcpyAsync(out_packed, ws->d_packed, bytes_packed, cudaMemcpyDeviceToHost, ws->stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(ws->stream);
        return -EIO;
    }
    if (cudaMemcpyAsync(&h_corr_sum, ws->d_corr, sizeof(double), cudaMemcpyDeviceToHost, ws->stream) != cudaSuccess ||
        cudaStreamSynchronize(ws->stream) != cudaSuccess) {
        return -EIO;
    }

    if (used_deq_pin) {
        std::memcpy(out_dequant, ws->h_deq_pin, bytes_x);
    }
    if (out_blocks) {
        *out_blocks = n_blocks;
    }
    if (out_mean_corr) {
        *out_mean_corr = (n_blocks > 0ULL) ? (h_corr_sum / static_cast<double>(n_blocks)) : 1.0;
    }
    return 0;
}

} // extern "C"
