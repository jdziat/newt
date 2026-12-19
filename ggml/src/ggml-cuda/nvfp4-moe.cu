#include "nvfp4-moe.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common.cuh"
#include "common-context.cuh"
#include "common-float.cuh"
#include "common-arch.cuh"
#include "unary.cuh"

#if defined(BLACKWELL_MMA_AVAILABLE) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>

// ============================================================================
// Device-Side NVFP4 Decoders (E4M3FN Micro-Scale + E2M1 4-bit Weights)
// ============================================================================

// Decode unsigned FP8 E4M3FN code (0x00..0x7E, clamped to 0x7E = 448.0f) to exact FP32.
// Bit-identical to `llama_e4m3_to_fp32_unsigned`.
static __device__ __forceinline__ float nvfp4_decode_e4m3_unsigned(uint8_t code) {
    const uint32_t c = (code < 127u) ? (uint32_t) code : 126u;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    // Ada / Hopper / Blackwell native FP8 E4M3FN -> FP16x2 conversion (exact for all finite E4M3FN).
    const uint16_t pair = (uint16_t) c;
    uint32_t h2_bits = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
    half2 h2;
    memcpy(&h2, &h2_bits, sizeof(h2));
    return __low2float(h2);
#else
    const uint32_t exp       = c >> 3;
    const uint32_t mant      = c & 7u;
    const uint32_t norm_bits = ((exp + 120u) << 23) | (mant << 20);
    return (exp == 0u) ? ((float) mant * 0.001953125f) : __uint_as_float(norm_bits);
#endif
}

#if defined(BLACKWELL_MMA_AVAILABLE) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
// Blackwell sm_120+ native PTX E2M1x2 -> FP16x2 -> FP32x2 decode (1 hardware instruction per pair).
static __device__ __forceinline__ float2 nvfp4_decode_e2m1x2_sm120(uint32_t byte_val) {
    const __half2_raw h2_raw = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t) (byte_val & 0xFFu), __NV_E2M1);
    const half2 h2(h2_raw);
    return __half22float2(h2);
}
#else
// Branchless in-register E2M1 nibble decode -> 2.0f * e2m1(nibble).
// Packs all 8 doubled magnitudes {0, 1, 2, 3, 4, 6, 8, 12} into one 32-bit register constant
// `0xC8643210u` (zero LUT memory traffic, zero bank conflicts, exact IEEE-754 sign bit).
// Folding the 0.5f factor into the per-block scale avoids 16 muls per block.
static __device__ __forceinline__ float nvfp4_decode_e2m1_x2_reg(uint32_t nib) {
    constexpr uint32_t kMag2Lut = 0xC8643210u;
    const uint32_t mag2  = (kMag2Lut >> ((nib & 7u) << 2)) & 0xFu;
    const uint32_t fbits = __float_as_uint((float) mag2) ^ ((nib & 8u) << 28);
    return __uint_as_float(fbits);
}
#endif

// Dot product of one 16-element NVFP4 block (9 bytes) against 16 FP32 activations (x0..x3),
// scaled by `decode_e4m3(blk.scale_e4m3) * scale_global`.
static __device__ __forceinline__ float nvfp4_dot_block16(
        const ggml_nvfp4_block * __restrict__ row_blocks,
        int                                   blk_idx,
        float4                                x0,
        float4                                x1,
        float4                                x2,
        float4                                x3,
        float                                 scale_global) {
    ggml_nvfp4_block blk;
    memcpy(&blk, row_blocks + blk_idx, sizeof(blk));

    const float s_block = nvfp4_decode_e4m3_unsigned(blk.scale_e4m3) * scale_global;

    uint32_t q0 = 0u;
    uint32_t q1 = 0u;
    memcpy(&q0, blk.qs + 0, sizeof(q0));
    memcpy(&q1, blk.qs + 4, sizeof(q1));

#if defined(BLACKWELL_MMA_AVAILABLE) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const float2 w01 = nvfp4_decode_e2m1x2_sm120( q0        & 0xFFu);
    const float2 w23 = nvfp4_decode_e2m1x2_sm120((q0 >>  8) & 0xFFu);
    const float2 w45 = nvfp4_decode_e2m1x2_sm120((q0 >> 16) & 0xFFu);
    const float2 w67 = nvfp4_decode_e2m1x2_sm120((q0 >> 24) & 0xFFu);

    const float2 w89 = nvfp4_decode_e2m1x2_sm120( q1        & 0xFFu);
    const float2 wab = nvfp4_decode_e2m1x2_sm120((q1 >>  8) & 0xFFu);
    const float2 wcd = nvfp4_decode_e2m1x2_sm120((q1 >> 16) & 0xFFu);
    const float2 wef = nvfp4_decode_e2m1x2_sm120((q1 >> 24) & 0xFFu);

    float acc = 0.0f;
    acc = fmaf(w01.x, x0.x, acc);
    acc = fmaf(w01.y, x0.y, acc);
    acc = fmaf(w23.x, x0.z, acc);
    acc = fmaf(w23.y, x0.w, acc);
    acc = fmaf(w45.x, x1.x, acc);
    acc = fmaf(w45.y, x1.y, acc);
    acc = fmaf(w67.x, x1.z, acc);
    acc = fmaf(w67.y, x1.w, acc);

    acc = fmaf(w89.x, x2.x, acc);
    acc = fmaf(w89.y, x2.y, acc);
    acc = fmaf(wab.x, x2.z, acc);
    acc = fmaf(wab.y, x2.w, acc);
    acc = fmaf(wcd.x, x3.x, acc);
    acc = fmaf(wcd.y, x3.y, acc);
    acc = fmaf(wef.x, x3.z, acc);
    acc = fmaf(wef.y, x3.w, acc);

    return acc * s_block;
#else
    float acc = 0.0f;
    acc = fmaf(nvfp4_decode_e2m1_x2_reg( q0        & 0xFu), x0.x, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q0 >>  4) & 0xFu), x0.y, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q0 >>  8) & 0xFu), x0.z, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q0 >> 12) & 0xFu), x0.w, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q0 >> 16) & 0xFu), x1.x, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q0 >> 20) & 0xFu), x1.y, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q0 >> 24) & 0xFu), x1.z, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q0 >> 28) & 0xFu), x1.w, acc);

    acc = fmaf(nvfp4_decode_e2m1_x2_reg( q1        & 0xFu), x2.x, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q1 >>  4) & 0xFu), x2.y, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q1 >>  8) & 0xFu), x2.z, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q1 >> 12) & 0xFu), x2.w, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q1 >> 16) & 0xFu), x3.x, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q1 >> 20) & 0xFu), x3.y, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q1 >> 24) & 0xFu), x3.z, acc);
    acc = fmaf(nvfp4_decode_e2m1_x2_reg((q1 >> 28) & 0xFu), x3.w, acc);

    return acc * (0.5f * s_block);
#endif
}

// ============================================================================
// W4A16 Activation Loaders (FP16 / FP32, zero activation quantization)
// ============================================================================

template <bool X_IS_F16, int BLOCK_THREADS>
static __device__ __forceinline__ void nvfp4_coop_load_x_smem(
        const void * __restrict__ x_row,
        float      * __restrict__ s_x,
        int                       d_in,
        int                       tid) {
    if constexpr (X_IS_F16) {
        const half * __restrict__ xh = (const half *) x_row;
        if ((((uintptr_t) xh) & 15u) == 0u) {
            const uint4 * __restrict__ xh4 = (const uint4 *) xh; // 8 halfs per uint4
            const int n_vec8 = d_in >> 3;
            for (int i = tid; i < n_vec8; i += BLOCK_THREADS) {
                const uint4 raw = xh4[i];
                half2 h0, h1, h2, h3;
                memcpy(&h0, &raw.x, sizeof(h0));
                memcpy(&h1, &raw.y, sizeof(h1));
                memcpy(&h2, &raw.z, sizeof(h2));
                memcpy(&h3, &raw.w, sizeof(h3));
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const float2 f2 = __half22float2(h2);
                const float2 f3 = __half22float2(h3);
                float4 * sx4 = (float4 *) (s_x + (i << 3));
                sx4[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                sx4[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
        } else {
            for (int i = tid; i < d_in; i += BLOCK_THREADS) {
                s_x[i] = __half2float(xh[i]);
            }
        }
    } else {
        const float * __restrict__ xf = (const float *) x_row;
        if ((((uintptr_t) xf) & 15u) == 0u) {
            const float4 * __restrict__ xf4 = (const float4 *) xf;
            float4       * __restrict__ sx4 = (float4 *) s_x;
            const int n_vec4 = d_in >> 2;
            for (int i = tid; i < n_vec4; i += BLOCK_THREADS) {
                sx4[i] = xf4[i];
            }
        } else {
            for (int i = tid; i < d_in; i += BLOCK_THREADS) {
                s_x[i] = xf[i];
            }
        }
    }
}

template <bool X_IS_F16, bool USE_SX>
static __device__ __forceinline__ void nvfp4_load_x_block16(
        const void  * __restrict__ x_row,
        const float * __restrict__ s_x,
        int                        blk_idx,
        float4 &                   x0,
        float4 &                   x1,
        float4 &                   x2,
        float4 &                   x3) {
    const int k0 = blk_idx << 4;
    if constexpr (USE_SX) {
        const float4 * __restrict__ sx4 = (const float4 *) (s_x + k0);
        x0 = sx4[0];
        x1 = sx4[1];
        x2 = sx4[2];
        x3 = sx4[3];
    } else if constexpr (X_IS_F16) {
        const half * __restrict__ xh = ((const half *) x_row) + k0;
        if ((((uintptr_t) xh) & 15u) == 0u) {
            const uint4 raw0 = ((const uint4 *) xh)[0];
            const uint4 raw1 = ((const uint4 *) xh)[1];
            half2 h[8];
            memcpy(&h[0], &raw0.x, sizeof(half2));
            memcpy(&h[1], &raw0.y, sizeof(half2));
            memcpy(&h[2], &raw0.z, sizeof(half2));
            memcpy(&h[3], &raw0.w, sizeof(half2));
            memcpy(&h[4], &raw1.x, sizeof(half2));
            memcpy(&h[5], &raw1.y, sizeof(half2));
            memcpy(&h[6], &raw1.z, sizeof(half2));
            memcpy(&h[7], &raw1.w, sizeof(half2));
            const float2 f0 = __half22float2(h[0]);
            const float2 f1 = __half22float2(h[1]);
            const float2 f2 = __half22float2(h[2]);
            const float2 f3 = __half22float2(h[3]);
            const float2 f4 = __half22float2(h[4]);
            const float2 f5 = __half22float2(h[5]);
            const float2 f6 = __half22float2(h[6]);
            const float2 f7 = __half22float2(h[7]);
            x0 = make_float4(f0.x, f0.y, f1.x, f1.y);
            x1 = make_float4(f2.x, f2.y, f3.x, f3.y);
            x2 = make_float4(f4.x, f4.y, f5.x, f5.y);
            x3 = make_float4(f6.x, f6.y, f7.x, f7.y);
        } else {
            x0 = make_float4(__half2float(xh[ 0]), __half2float(xh[ 1]), __half2float(xh[ 2]), __half2float(xh[ 3]));
            x1 = make_float4(__half2float(xh[ 4]), __half2float(xh[ 5]), __half2float(xh[ 6]), __half2float(xh[ 7]));
            x2 = make_float4(__half2float(xh[ 8]), __half2float(xh[ 9]), __half2float(xh[10]), __half2float(xh[11]));
            x3 = make_float4(__half2float(xh[12]), __half2float(xh[13]), __half2float(xh[14]), __half2float(xh[15]));
        }
    } else {
        const float * __restrict__ xf = ((const float *) x_row) + k0;
        if ((((uintptr_t) xf) & 15u) == 0u) {
            const float4 * __restrict__ xf4 = (const float4 *) xf;
            x0 = xf4[0];
            x1 = xf4[1];
            x2 = xf4[2];
            x3 = xf4[3];
        } else {
            x0 = make_float4(xf[ 0], xf[ 1], xf[ 2], xf[ 3]);
            x1 = make_float4(xf[ 4], xf[ 5], xf[ 6], xf[ 7]);
            x2 = make_float4(xf[ 8], xf[ 9], xf[10], xf[11]);
            x3 = make_float4(xf[12], xf[13], xf[14], xf[15]);
        }
    }
}

// ============================================================================
// Kernel 1: W4A16 NVFP4 Grouped MoE MUL_MAT_ID (with MoE-Skip & PDL)
// ============================================================================

template <bool X_IS_F16, bool USE_SX>
__launch_bounds__(128, 4)
static __global__ void nvfp4_moe_mul_mat_id_kernel(
        const ggml_nvfp4_block * __restrict__ w_nvfp4,
        const float                           scale_global,
        const float            * __restrict__ expert_scales,
        const void             * __restrict__ x,
        const int32_t          * __restrict__ ids,
        float                  * __restrict__ dst,
        const int                             d_in,
        const int                             d_out,
        const int                             n_expert,
        const int                             n_used,
        const int                             n_x) {
    constexpr int BLOCK_THREADS  = 128;
    constexpr int NWARPS         = BLOCK_THREADS / WARP_SIZE;
    constexpr int ROWS_PER_WARP  = 2;
    constexpr int ROWS_PER_BLOCK = NWARPS * ROWS_PER_WARP;

    const int tid     = (int) threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane    = tid & (WARP_SIZE - 1);
    const int u       = (int) blockIdx.y;
    const int tok     = (int) blockIdx.z;

    const int r0 = (int) blockIdx.x * ROWS_PER_BLOCK + warp_id * ROWS_PER_WARP;

    // Overlap dependent launch preamble with preceding kernel epilogue on Hopper/Blackwell.
    GGML_CUDA_PDL_WAIT();

    const int32_t exp_id = ids[(size_t) tok * (size_t) n_used + (size_t) u];
    float * dst_row = dst + ((size_t) tok * (size_t) n_used + (size_t) u) * (size_t) d_out;

    // Built-in MoE-Skip fast exit: skips 100% of weight & activation DRAM reads and emits 0.0f.
    if (exp_id < 0 || exp_id >= n_expert) {
        if (lane == 0 && r0 < d_out) {
            dst_row[r0] = 0.0f;
            if (r0 + 1 < d_out) {
                dst_row[r0 + 1] = 0.0f;
            }
        }
        GGML_CUDA_PDL_TRIGGER();
        return;
    }

    const int x_u = (n_x == 1) ? 0 : (u % n_x);
    const size_t x_elem_off = ((size_t) tok * (size_t) n_x + (size_t) x_u) * (size_t) d_in;
    const void * x_row = X_IS_F16
        ? (const void *) (((const half  *) x) + x_elem_off)
        : (const void *) (((const float *) x) + x_elem_off);

    extern __shared__ float s_x[];
    if constexpr (USE_SX) {
        nvfp4_coop_load_x_smem<X_IS_F16, BLOCK_THREADS>(x_row, s_x, d_in, tid);
        __syncthreads();
    }

    if (r0 >= d_out) {
        GGML_CUDA_PDL_TRIGGER();
        return;
    }
    const bool has_r1 = (r0 + 1 < d_out);

    const int   n_blocks = d_in >> 4;
    const float sg       = (expert_scales != nullptr) ? expert_scales[exp_id] : scale_global;

    const size_t exp_row_base = (size_t) exp_id * (size_t) d_out;
    const ggml_nvfp4_block * wr0 = w_nvfp4 + (exp_row_base + (size_t) r0) * (size_t) n_blocks;
    const ggml_nvfp4_block * wr1 = has_r1 ? (wr0 + n_blocks) : wr0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int b = lane; b < n_blocks; b += WARP_SIZE) {
        float4 x0, x1, x2, x3;
        nvfp4_load_x_block16<X_IS_F16, USE_SX>(x_row, s_x, b, x0, x1, x2, x3);
        acc0 += nvfp4_dot_block16(wr0, b, x0, x1, x2, x3, sg);
        if (has_r1) {
            acc1 += nvfp4_dot_block16(wr1, b, x0, x1, x2, x3, sg);
        }
    }

    acc0 = warp_reduce_sum<WARP_SIZE>(acc0);
    if (has_r1) {
        acc1 = warp_reduce_sum<WARP_SIZE>(acc1);
    }

    if (lane == 0) {
        dst_row[r0] = acc0;
        if (has_r1) {
            dst_row[r0 + 1] = acc1;
        }
    }

    GGML_CUDA_PDL_TRIGGER();
}

// ============================================================================
// Kernel 2: W4A16 NVFP4 Fused MoE Gate + Up + SwiGLU (with MoE-Skip & PDL)
// ============================================================================

template <bool X_IS_F16, bool USE_SX>
__launch_bounds__(128, 4)
static __global__ void nvfp4_moe_gate_up_swiglu_kernel(
        const ggml_nvfp4_block * __restrict__ w_gate,
        const float                           scale_gate_global,
        const float            * __restrict__ expert_scales_gate,
        const ggml_nvfp4_block * __restrict__ w_up,
        const float                           scale_up_global,
        const float            * __restrict__ expert_scales_up,
        const void             * __restrict__ x,
        const int32_t          * __restrict__ ids,
        float                  * __restrict__ dst,
        const int                             d_in,
        const int                             n_ff,
        const int                             n_expert,
        const int                             n_used,
        const int                             n_x) {
    constexpr int BLOCK_THREADS  = 128;
    constexpr int NWARPS         = BLOCK_THREADS / WARP_SIZE;
    constexpr int ROWS_PER_WARP  = 2;
    constexpr int ROWS_PER_BLOCK = NWARPS * ROWS_PER_WARP;

    const int tid     = (int) threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane    = tid & (WARP_SIZE - 1);
    const int u       = (int) blockIdx.y;
    const int tok     = (int) blockIdx.z;

    const int r0 = (int) blockIdx.x * ROWS_PER_BLOCK + warp_id * ROWS_PER_WARP;

    GGML_CUDA_PDL_WAIT();

    const int32_t exp_id = ids[(size_t) tok * (size_t) n_used + (size_t) u];
    float * dst_row = dst + ((size_t) tok * (size_t) n_used + (size_t) u) * (size_t) n_ff;

    // Built-in MoE-Skip fast exit: skips 100% of Gate & Up weight DRAM reads and emits 0.0f.
    if (exp_id < 0 || exp_id >= n_expert) {
        if (lane == 0 && r0 < n_ff) {
            dst_row[r0] = 0.0f;
            if (r0 + 1 < n_ff) {
                dst_row[r0 + 1] = 0.0f;
            }
        }
        GGML_CUDA_PDL_TRIGGER();
        return;
    }

    const int x_u = (n_x == 1) ? 0 : (u % n_x);
    const size_t x_elem_off = ((size_t) tok * (size_t) n_x + (size_t) x_u) * (size_t) d_in;
    const void * x_row = X_IS_F16
        ? (const void *) (((const half  *) x) + x_elem_off)
        : (const void *) (((const float *) x) + x_elem_off);

    extern __shared__ float s_x[];
    if constexpr (USE_SX) {
        nvfp4_coop_load_x_smem<X_IS_F16, BLOCK_THREADS>(x_row, s_x, d_in, tid);
        __syncthreads();
    }

    if (r0 >= n_ff) {
        GGML_CUDA_PDL_TRIGGER();
        return;
    }
    const bool has_r1 = (r0 + 1 < n_ff);

    const int   n_blocks = d_in >> 4;
    const float sg_gate  = (expert_scales_gate != nullptr) ? expert_scales_gate[exp_id] : scale_gate_global;
    const float sg_up    = (expert_scales_up   != nullptr) ? expert_scales_up[exp_id]   : scale_up_global;

    const size_t exp_row_base = (size_t) exp_id * (size_t) n_ff;
    const ggml_nvfp4_block * wg0 = w_gate + (exp_row_base + (size_t) r0) * (size_t) n_blocks;
    const ggml_nvfp4_block * wu0 = w_up   + (exp_row_base + (size_t) r0) * (size_t) n_blocks;
    const ggml_nvfp4_block * wg1 = has_r1 ? (wg0 + n_blocks) : wg0;
    const ggml_nvfp4_block * wu1 = has_r1 ? (wu0 + n_blocks) : wu0;

    float g0 = 0.0f;
    float u0 = 0.0f;
    float g1 = 0.0f;
    float u1 = 0.0f;

    for (int b = lane; b < n_blocks; b += WARP_SIZE) {
        float4 x0, x1, x2, x3;
        nvfp4_load_x_block16<X_IS_F16, USE_SX>(x_row, s_x, b, x0, x1, x2, x3);
        g0 += nvfp4_dot_block16(wg0, b, x0, x1, x2, x3, sg_gate);
        u0 += nvfp4_dot_block16(wu0, b, x0, x1, x2, x3, sg_up);
        if (has_r1) {
            g1 += nvfp4_dot_block16(wg1, b, x0, x1, x2, x3, sg_gate);
            u1 += nvfp4_dot_block16(wu1, b, x0, x1, x2, x3, sg_up);
        }
    }

    g0 = warp_reduce_sum<WARP_SIZE>(g0);
    u0 = warp_reduce_sum<WARP_SIZE>(u0);
    if (has_r1) {
        g1 = warp_reduce_sum<WARP_SIZE>(g1);
        u1 = warp_reduce_sum<WARP_SIZE>(u1);
    }

    if (lane == 0) {
        dst_row[r0] = ggml_cuda_op_silu_single(g0) * u0;
        if (has_r1) {
            dst_row[r0 + 1] = ggml_cuda_op_silu_single(g1) * u1;
        }
    }

    GGML_CUDA_PDL_TRIGGER();
}

// ============================================================================
// Public GGML_BACKEND_API Entry Points
// ============================================================================

extern "C" {

GGML_BACKEND_API int ggml_cuda_nvfp4_moe_has_blackwell_ptx(void) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    // Match the device-pass BLACKWELL_MMA_AVAILABLE guard using the host-side
    // __CUDA_ARCH_LIST__-aware helper so non-Blackwell binaries JIT-run on RTX 5090 return 0.
    const int dev = ggml_cuda_get_device();
    if (dev >= 0 && dev < ggml_cuda_info().device_count) {
        const int cc = ggml_cuda_info().devices[dev].cc;
        return blackwell_mma_available(cc) ? 1 : 0;
    }
#endif
    return 0;
}

GGML_BACKEND_API int ggml_cuda_op_nvfp4_moe_mul_mat_id(
        const void    * w_nvfp4,
        float           scale_global,
        const float   * expert_scales,
        const void    * x,
        const int32_t * ids,
        float         * dst,
        int64_t         d_in,
        int64_t         d_out,
        int64_t         n_expert,
        int64_t         n_used,
        int64_t         n_tok,
        int64_t         n_x,
        bool            x_is_f16,
        void          * stream) {
    if (!w_nvfp4 || !x || !ids || !dst) {
        return -1;
    }
    if (d_in <= 0 || (d_in % 16) != 0 || d_out <= 0 || n_expert <= 0 ||
        n_used <= 0 || n_tok <= 0 || n_x <= 0 || (n_used % n_x) != 0 ||
        n_used > 65535 || n_tok > 65535) {
        return -2;
    }

    const int dev = ggml_cuda_get_device();
    const size_t smpb = (dev >= 0 && dev < ggml_cuda_info().device_count)
        ? ggml_cuda_info().devices[dev].smpb
        : 32768u;

    constexpr int BLOCK_THREADS  = 128;
    constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / WARP_SIZE) * 2;
    const size_t sx_bytes        = (size_t) d_in * sizeof(float);
    const bool use_sx            = sx_bytes <= std::min<size_t>(32768u, smpb);
    const size_t smem_bytes      = use_sx ? sx_bytes : 0u;

    const dim3 grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK),
                    (unsigned) n_used,
                    (unsigned) n_tok);
    const dim3 block(BLOCK_THREADS, 1, 1);
    cudaStream_t cuda_stream = (cudaStream_t) stream;

    const auto * w_blk = (const ggml_nvfp4_block *) w_nvfp4;

    if (x_is_f16) {
        if (use_sx) {
            ggml_cuda_launch_kernel_pdl(
                grid, block, smem_bytes, cuda_stream,
                nvfp4_moe_mul_mat_id_kernel<true, true>,
                w_blk, scale_global, expert_scales, x, ids, dst,
                (int) d_in, (int) d_out, (int) n_expert, (int) n_used, (int) n_x);
        } else {
            ggml_cuda_launch_kernel_pdl(
                grid, block, 0u, cuda_stream,
                nvfp4_moe_mul_mat_id_kernel<true, false>,
                w_blk, scale_global, expert_scales, x, ids, dst,
                (int) d_in, (int) d_out, (int) n_expert, (int) n_used, (int) n_x);
        }
    } else {
        if (use_sx) {
            ggml_cuda_launch_kernel_pdl(
                grid, block, smem_bytes, cuda_stream,
                nvfp4_moe_mul_mat_id_kernel<false, true>,
                w_blk, scale_global, expert_scales, x, ids, dst,
                (int) d_in, (int) d_out, (int) n_expert, (int) n_used, (int) n_x);
        } else {
            ggml_cuda_launch_kernel_pdl(
                grid, block, 0u, cuda_stream,
                nvfp4_moe_mul_mat_id_kernel<false, false>,
                w_blk, scale_global, expert_scales, x, ids, dst,
                (int) d_in, (int) d_out, (int) n_expert, (int) n_used, (int) n_x);
        }
    }

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int) err;
}

GGML_BACKEND_API int ggml_cuda_op_nvfp4_moe_gate_up_swiglu(
        const void    * w_gate_nvfp4,
        float           scale_gate_global,
        const float   * expert_scales_gate,
        const void    * w_up_nvfp4,
        float           scale_up_global,
        const float   * expert_scales_up,
        const void    * x,
        const int32_t * ids,
        float         * dst,
        int64_t         d_in,
        int64_t         n_ff,
        int64_t         n_expert,
        int64_t         n_used,
        int64_t         n_tok,
        int64_t         n_x,
        bool            x_is_f16,
        void          * stream) {
    if (!w_gate_nvfp4 || !w_up_nvfp4 || !x || !ids || !dst) {
        return -1;
    }
    if (d_in <= 0 || (d_in % 16) != 0 || n_ff <= 0 || n_expert <= 0 ||
        n_used <= 0 || n_tok <= 0 || n_x <= 0 || (n_used % n_x) != 0 ||
        n_used > 65535 || n_tok > 65535) {
        return -2;
    }

    const int dev = ggml_cuda_get_device();
    const size_t smpb = (dev >= 0 && dev < ggml_cuda_info().device_count)
        ? ggml_cuda_info().devices[dev].smpb
        : 32768u;

    constexpr int BLOCK_THREADS  = 128;
    constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / WARP_SIZE) * 2;
    const size_t sx_bytes        = (size_t) d_in * sizeof(float);
    const bool use_sx            = sx_bytes <= std::min<size_t>(32768u, smpb);
    const size_t smem_bytes      = use_sx ? sx_bytes : 0u;

    const dim3 grid((unsigned) ((n_ff + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK),
                    (unsigned) n_used,
                    (unsigned) n_tok);
    const dim3 block(BLOCK_THREADS, 1, 1);
    cudaStream_t cuda_stream = (cudaStream_t) stream;

    const auto * wg_blk = (const ggml_nvfp4_block *) w_gate_nvfp4;
    const auto * wu_blk = (const ggml_nvfp4_block *) w_up_nvfp4;

    if (x_is_f16) {
        if (use_sx) {
            ggml_cuda_launch_kernel_pdl(
                grid, block, smem_bytes, cuda_stream,
                nvfp4_moe_gate_up_swiglu_kernel<true, true>,
                wg_blk, scale_gate_global, expert_scales_gate,
                wu_blk, scale_up_global, expert_scales_up,
                x, ids, dst,
                (int) d_in, (int) n_ff, (int) n_expert, (int) n_used, (int) n_x);
        } else {
            ggml_cuda_launch_kernel_pdl(
                grid, block, 0u, cuda_stream,
                nvfp4_moe_gate_up_swiglu_kernel<true, false>,
                wg_blk, scale_gate_global, expert_scales_gate,
                wu_blk, scale_up_global, expert_scales_up,
                x, ids, dst,
                (int) d_in, (int) n_ff, (int) n_expert, (int) n_used, (int) n_x);
        }
    } else {
        if (use_sx) {
            ggml_cuda_launch_kernel_pdl(
                grid, block, smem_bytes, cuda_stream,
                nvfp4_moe_gate_up_swiglu_kernel<false, true>,
                wg_blk, scale_gate_global, expert_scales_gate,
                wu_blk, scale_up_global, expert_scales_up,
                x, ids, dst,
                (int) d_in, (int) n_ff, (int) n_expert, (int) n_used, (int) n_x);
        } else {
            ggml_cuda_launch_kernel_pdl(
                grid, block, 0u, cuda_stream,
                nvfp4_moe_gate_up_swiglu_kernel<false, false>,
                wg_blk, scale_gate_global, expert_scales_gate,
                wu_blk, scale_up_global, expert_scales_up,
                x, ids, dst,
                (int) d_in, (int) n_ff, (int) n_expert, (int) n_used, (int) n_x);
        }
    }

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int) err;
}

} // extern "C"
