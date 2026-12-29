// SPDX-License-Identifier: MIT
// Llama StateQuant: Fused DAMP INT8 & LeapQuant INT4 Gated DeltaNet CUDA Kernels
// Targets: NVIDIA Blackwell sm_120 (RTX 5090 / B200), DGX Spark sm_121 (GB10), and sm_80+.

#include "common.cuh"
#include "common-context.cuh"

#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

namespace {

static constexpr int kStateQuantWarpSize     = 32;
static constexpr int kStateQuantMaxCompSlots = 32;

struct statequant_gpu_comp_slot {
    uint16_t row;       // key index k in [0, K)
    uint16_t col;       // val index v in [0, V)
    uint16_t delta_f16; // IEEE-754 binary16 residual
    uint16_t flags;     // bit0 = active
};

static __device__ __forceinline__ float sq_warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = kStateQuantWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

static __device__ __forceinline__ float sq_warp_reduce_max(float val) {
#pragma unroll
    for (int offset = kStateQuantWarpSize / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

// =============================================================================
// 1. Fused DAMP INT8 + Decay-Aware Promoted FP16 Gated DeltaNet Step
//    Grid:  (V_blocks, H, 1), where V_blocks = (V + warps_per_block - 1) / warps_per_block
//    Block: (32, warps_per_block, 1) - 1 warp owns 1 state column col in [0, V)
//
//    State layout (column-contiguous per head for coalesced warp loads):
//      - Promoted FP16 heads (head_is_fp16[h] != 0):
//          s_fp16[h * V * S_v + col * S_v + i]
//      - DAMP INT8 heads (head_is_fp16[h] == 0):
//          s_q8[h * V * S_v + col * S_v + i]  (int8_t symmetric per-column)
//          s_scale[h * V + col]               (__half per-column scale)
//          Optional top-k FP16 outlier key channels:
//            outlier_idx[h * outlier_k + j]   (uint16_t key index)
//            outlier_fp16[(h * outlier_k + j) * V + col] (__half exact value)
// =============================================================================
template <int S_v, int WarpsPerBlock>
__global__ void __launch_bounds__(kStateQuantWarpSize * WarpsPerBlock, 2)
statequant_damp_int8_gdn_step_cuda(
        const float * __restrict__    q,            // [H, S_v]
        const float * __restrict__    k,            // [H, S_v]
        const float * __restrict__    v,            // [H, V]
        const float * __restrict__    g_log,        // [H]
        const float * __restrict__    beta,         // [H]
        const uint8_t * __restrict__  head_is_fp16, // [H] (optional, nullptr = all INT8)
        int8_t * __restrict__         s_q8,         // [H, V, S_v]
        __half * __restrict__         s_scale,      // [H, V]
        __half * __restrict__         s_fp16,       // [H, V, S_v] (optional when any head promoted)
        const uint16_t * __restrict__ outlier_idx,  // [H, outlier_k] (optional)
        __half * __restrict__         outlier_fp16, // [H, outlier_k, V] (optional)
        float * __restrict__          dst_y,        // [H, V]
        int                           H,
        int                           V,
        int                           outlier_k,
        float                         scale) {
    static_assert(S_v % kStateQuantWarpSize == 0, "S_v must be a multiple of 32");
    constexpr int R = S_v / kStateQuantWarpSize;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int col  = blockIdx.x * WarpsPerBlock + warp;
    const int h    = blockIdx.y;
    if (h >= H || col >= V) {
        return;
    }

    const float * q_h = q + (int64_t) h * S_v;
    const float * k_h = k + (int64_t) h * S_v;
    const float   v_c = v[(int64_t) h * V + col];
    const float   alpha = expf(g_log[h]);
    const float   bval  = beta[h];

    const bool is_fp16_head = (head_is_fp16 != nullptr) && (head_is_fp16[h] != 0) && (s_fp16 != nullptr);

    float q_reg[R];
    float k_reg[R];
    float s_reg[R];

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = r * kStateQuantWarpSize + lane;
        q_reg[r] = q_h[i];
        k_reg[r] = k_h[i];
    }

    const int64_t col_base = ((int64_t) h * V + col) * S_v;

    if (is_fp16_head) {
        __half * s_ptr = s_fp16 + col_base;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int i = r * kStateQuantWarpSize + lane;
            s_reg[r] = alpha * __half2float(s_ptr[i]);
        }

        float kv_part = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            kv_part += s_reg[r] * k_reg[r];
        }
        const float kv_col    = sq_warp_reduce_sum(kv_part);
        const float delta_col = (v_c - kv_col) * bval;

        float y_part = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int i = r * kStateQuantWarpSize + lane;
            s_reg[r] = fmaf(k_reg[r], delta_col, s_reg[r]);
            y_part   = fmaf(s_reg[r], q_reg[r], y_part);
            s_ptr[i] = __float2half_rn(fminf(fmaxf(s_reg[r], -65504.0f), 65504.0f));
        }
        const float y_col = sq_warp_reduce_sum(y_part);
        if (lane == 0) {
            dst_y[(int64_t) h * V + col] = y_col * scale;
        }
        return;
    }

    // DAMP INT8 + optional top-k FP16 outlier key channels
    int8_t * s_ptr = s_q8 + col_base;
    const float sc_in = __half2float(s_scale[(int64_t) h * V + col]);
    const float a_sc  = alpha * sc_in;

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = r * kStateQuantWarpSize + lane;
        s_reg[r] = a_sc * static_cast<float>(s_ptr[i]);
    }

    // Override top-k outlier key channels with exact FP16 values if provided
    const int eff_k = (outlier_idx != nullptr && outlier_fp16 != nullptr && outlier_k > 0)
            ? (outlier_k < 16 ? outlier_k : 16)
            : 0;
    if (eff_k > 0) {
        for (int j = 0; j < eff_k; ++j) {
            const int oi = static_cast<int>(outlier_idx[(int64_t) h * outlier_k + j]);
            if (oi >= 0 && oi < S_v && (oi % kStateQuantWarpSize) == lane) {
                const int r = oi / kStateQuantWarpSize;
                const __half ov = outlier_fp16[((int64_t) h * outlier_k + j) * V + col];
                s_reg[r] = alpha * __half2float(ov);
            }
        }
    }

    float kv_part = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        kv_part += s_reg[r] * k_reg[r];
    }
    const float kv_col    = sq_warp_reduce_sum(kv_part);
    const float delta_col = (v_c - kv_col) * bval;

    float y_part    = 0.0f;
    float amax_part = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        s_reg[r]  = fmaf(k_reg[r], delta_col, s_reg[r]);
        y_part    = fmaf(s_reg[r], q_reg[r], y_part);
        amax_part = fmaxf(amax_part, fabsf(s_reg[r]));
    }

    const float y_col    = sq_warp_reduce_sum(y_part);
    const float amax_col = sq_warp_reduce_max(amax_part);

    const __half new_sc_h = __float2half_rn(amax_col * (1.0f / 127.0f));
    const float  new_sc   = __half2float(new_sc_h);
    const float  inv_sc   = (new_sc > 0.0f) ? (1.0f / new_sc) : 0.0f;

    if (lane == 0) {
        dst_y[(int64_t) h * V + col]   = y_col * scale;
        s_scale[(int64_t) h * V + col] = new_sc_h;
    }

    if (eff_k > 0) {
        for (int j = 0; j < eff_k; ++j) {
            const int oi = static_cast<int>(outlier_idx[(int64_t) h * outlier_k + j]);
            if (oi >= 0 && oi < S_v && (oi % kStateQuantWarpSize) == lane) {
                const int r = oi / kStateQuantWarpSize;
                outlier_fp16[((int64_t) h * outlier_k + j) * V + col] =
                        __float2half_rn(fminf(fmaxf(s_reg[r], -65504.0f), 65504.0f));
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = r * kStateQuantWarpSize + lane;
        const int qv = __float2int_rn(fminf(fmaxf(s_reg[r] * inv_sc, -127.0f), 127.0f));
        s_ptr[i] = static_cast<int8_t>(qv);
    }
}

// =============================================================================
// 2. Fused LeapQuant INT4 + FP16 Compensator Slots Gated DeltaNet Step
//    Grid:  (V_blocks, H, 1)
//    Block: (32, WarpsPerBlock, 1) - 1 warp owns 1 column col in [0, V)
//
//    Packed layout:
//      - s_q4[h * V * (S_v/2) + col * (S_v/2) + (i >> 1)]  (offset-8 nibbles)
//      - s_gscale[h * V * (S_v/32) + col * (S_v/32) + g]   (__half group-32 scales)
//      - comp_slots[h * n_comp + j]                        (FP16 outlier residuals)
//      - window_f32_out != nullptr -> write exact FP32 updated state into window buffer
//      - window_f32_out == nullptr -> boundary repack directly into s_q4 + s_gscale
// =============================================================================
template <int S_v, int WarpsPerBlock>
__global__ void __launch_bounds__(kStateQuantWarpSize * WarpsPerBlock, 2)
statequant_leap_int4_gdn_step_cuda(
        const float * __restrict__                    q,
        const float * __restrict__                    k,
        const float * __restrict__                    v,
        const float * __restrict__                    g_log,
        const float * __restrict__                    beta,
        uint8_t * __restrict__                        s_q4,
        __half * __restrict__                         s_gscale,
        const statequant_gpu_comp_slot * __restrict__ comp_slots,
        float * __restrict__                          window_f32_out,
        float * __restrict__                          dst_y,
        int                                           H,
        int                                           V,
        int                                           n_comp,
        float                                         scale) {
    static_assert(S_v % kStateQuantWarpSize == 0, "S_v must be a multiple of 32");
    constexpr int G = S_v / kStateQuantWarpSize;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int col  = blockIdx.x * WarpsPerBlock + warp;
    const int h    = blockIdx.y;

    // Cache per-head compensator slots in bounded shared memory (0 dynamic overflow)
    __shared__ statequant_gpu_comp_slot sh_comp[kStateQuantMaxCompSlots];
    const int eff_comp = (comp_slots != nullptr && n_comp > 0)
            ? (n_comp < kStateQuantMaxCompSlots ? n_comp : kStateQuantMaxCompSlots)
            : 0;
    const int flat_tid = warp * kStateQuantWarpSize + lane;
    if (h < H && flat_tid < eff_comp) {
        sh_comp[flat_tid] = comp_slots[(int64_t) h * n_comp + flat_tid];
    }
    __syncthreads();

    if (h >= H || col >= V) {
        return;
    }

    const float * q_h   = q + (int64_t) h * S_v;
    const float * k_h   = k + (int64_t) h * S_v;
    const float   v_c   = v[(int64_t) h * V + col];
    const float   alpha = expf(g_log[h]);
    const float   bval  = beta[h];

    const int64_t hv_idx   = (int64_t) h * V + col;
    uint8_t *     q4_ptr   = s_q4     + hv_idx * (S_v / 2);
    __half *      gsc_ptr  = s_gscale + hv_idx * G;

    float q_reg[G];
    float k_reg[G];
    float s_reg[G];

#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int i = g * kStateQuantWarpSize + lane;
        q_reg[g] = q_h[i];
        k_reg[g] = k_h[i];

        const float sc_g = __half2float(gsc_ptr[g]);
        const uint8_t b  = q4_ptr[g * 16 + (lane >> 1)];
        const int nib    = (lane & 1) ? ((b >> 4) & 0x0F) : (b & 0x0F);
        float val        = static_cast<float>(nib - 8) * sc_g;

        // Add any matching FP16 compensator residual for (row=i, col=col)
        for (int c = 0; c < eff_comp; ++c) {
            const auto & sl = sh_comp[c];
            if ((sl.flags & 1u) && static_cast<int>(sl.col) == col && static_cast<int>(sl.row) == i) {
                val += __half2float(__ushort_as_half(sl.delta_f16));
            }
        }
        s_reg[g] = alpha * val;
    }

    float kv_part = 0.0f;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        kv_part += s_reg[g] * k_reg[g];
    }
    const float kv_col    = sq_warp_reduce_sum(kv_part);
    const float delta_col = (v_c - kv_col) * bval;

    float y_part = 0.0f;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        s_reg[g] = fmaf(k_reg[g], delta_col, s_reg[g]);
        y_part   = fmaf(s_reg[g], q_reg[g], y_part);
    }
    const float y_col = sq_warp_reduce_sum(y_part);
    if (lane == 0) {
        dst_y[hv_idx] = y_col * scale;
    }

    if (window_f32_out != nullptr) {
        float * win_ptr = window_f32_out + hv_idx * S_v;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            win_ptr[g * kStateQuantWarpSize + lane] = s_reg[g];
        }
        return;
    }

    // Boundary repack: warp-level group-32 amax + shuffle nibble pack (0 extra smem)
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float  amax_g  = sq_warp_reduce_max(fabsf(s_reg[g]));
        const __half sc_h    = __float2half_rn(amax_g * (1.0f / 7.0f));
        const float  sc_f    = __half2float(sc_h);
        const float  inv_sc  = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        const int    q_i     = __float2int_rn(fminf(fmaxf(s_reg[g] * inv_sc, -7.0f), 7.0f));
        const uint32_t u_lo  = static_cast<uint32_t>(q_i + 8) & 0x0Fu;
        const uint32_t u_hi  = __shfl_down_sync(0xffffffffu, u_lo, 1);
        if ((lane & 1) == 0) {
            q4_ptr[g * 16 + (lane >> 1)] = static_cast<uint8_t>(u_lo | (u_hi << 4));
        }
        if (lane == 0) {
            gsc_ptr[g] = sc_h;
        }
    }
}

} // namespace

// -----------------------------------------------------------------------------
// Host Launchers (callable from ggml-cuda.cu / Blackwell sm_120 & sm_121)
// -----------------------------------------------------------------------------

void ggml_cuda_statequant_damp_int8_gdn_step(
        const float * q, const float * k, const float * v,
        const float * g_log, const float * beta, const uint8_t * head_is_fp16,
        int8_t * s_q8, uint16_t * s_scale_u16, uint16_t * s_fp16_u16,
        const uint16_t * outlier_idx, uint16_t * outlier_fp16_u16,
        float * dst_y, int H, int K, int V, int outlier_k, float scale, cudaStream_t stream);

void ggml_cuda_statequant_leap_int4_gdn_step(
        const float * q, const float * k, const float * v,
        const float * g_log, const float * beta, uint8_t * s_q4,
        uint16_t * s_gscale_u16, const void * comp_slots, float * window_f32_out,
        float * dst_y, int H, int K, int V, int n_comp, float scale, cudaStream_t stream);

bool ggml_cuda_op_gated_delta_net_statequant(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, int sq_mode);

void ggml_cuda_statequant_damp_int8_gdn_step(
        const float *    q,
        const float *    k,
        const float *    v,
        const float *    g_log,
        const float *    beta,
        const uint8_t *  head_is_fp16,
        int8_t *         s_q8,
        uint16_t *       s_scale_u16,
        uint16_t *       s_fp16_u16,
        const uint16_t * outlier_idx,
        uint16_t *       outlier_fp16_u16,
        float *          dst_y,
        int              H,
        int              K,
        int              V,
        int              outlier_k,
        float            scale,
        cudaStream_t     stream) {
    constexpr int kWarps = 4;
    const dim3 grid((V + kWarps - 1) / kWarps, H, 1);
    const dim3 block(kStateQuantWarpSize, kWarps, 1);

    auto * s_scale      = reinterpret_cast<__half *>(s_scale_u16);
    auto * s_fp16       = reinterpret_cast<__half *>(s_fp16_u16);
    auto * outlier_fp16 = reinterpret_cast<__half *>(outlier_fp16_u16);

    if (K == 64) {
        statequant_damp_int8_gdn_step_cuda<64, kWarps><<<grid, block, 0, stream>>>(
            q, k, v, g_log, beta, head_is_fp16, s_q8, s_scale, s_fp16,
            outlier_idx, outlier_fp16, dst_y, H, V, outlier_k, scale);
    } else if (K == 128) {
        statequant_damp_int8_gdn_step_cuda<128, kWarps><<<grid, block, 0, stream>>>(
            q, k, v, g_log, beta, head_is_fp16, s_q8, s_scale, s_fp16,
            outlier_idx, outlier_fp16, dst_y, H, V, outlier_k, scale);
    } else {
        GGML_ABORT("statequant_damp_int8_gdn_step: unsupported K=%d (expected 64 or 128)", K);
    }
}

void ggml_cuda_statequant_leap_int4_gdn_step(
        const float * q,
        const float * k,
        const float * v,
        const float * g_log,
        const float * beta,
        uint8_t *     s_q4,
        uint16_t *    s_gscale_u16,
        const void *  comp_slots,
        float *       window_f32_out,
        float *       dst_y,
        int           H,
        int           K,
        int           V,
        int           n_comp,
        float         scale,
        cudaStream_t  stream) {
    if (n_comp < 0 || n_comp > kStateQuantMaxCompSlots) {
        GGML_ABORT("statequant_leap_int4_gdn_step: unsupported n_comp=%d (max %d)", n_comp, kStateQuantMaxCompSlots);
    }

    constexpr int kWarps = 4;
    const dim3 grid((V + kWarps - 1) / kWarps, H, 1);
    const dim3 block(kStateQuantWarpSize, kWarps, 1);

    auto * s_gscale = reinterpret_cast<__half *>(s_gscale_u16);
    auto * comp_ptr = reinterpret_cast<const statequant_gpu_comp_slot *>(comp_slots);

    if (K == 64) {
        statequant_leap_int4_gdn_step_cuda<64, kWarps><<<grid, block, 0, stream>>>(
            q, k, v, g_log, beta, s_q4, s_gscale, comp_ptr, window_f32_out,
            dst_y, H, V, n_comp, scale);
    } else if (K == 128) {
        statequant_leap_int4_gdn_step_cuda<128, kWarps><<<grid, block, 0, stream>>>(
            q, k, v, g_log, beta, s_q4, s_gscale, comp_ptr, window_f32_out,
            dst_y, H, V, n_comp, scale);
    } else {
        GGML_ABORT("statequant_leap_int4_gdn_step: unsupported K=%d (expected 64 or 128)", K);
    }
}

namespace {

template <int S_v, int WarpsPerBlock>
__global__ void statequant_pack_f32_to_damp_int8_cuda(
        const float * __restrict__ src_f32,
        int8_t * __restrict__      dst_q8,
        __half * __restrict__      dst_scale,
        int                        H,
        int                        V) {
    constexpr int R = S_v / kStateQuantWarpSize;
    const int lane = threadIdx.x;
    const int col  = blockIdx.x * WarpsPerBlock + threadIdx.y;
    const int h    = blockIdx.y;
    if (h >= H || col >= V) return;

    const int64_t base = ((int64_t) h * V + col) * S_v;
    float s_reg[R];
    float amax = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = src_f32[base + r * kStateQuantWarpSize + lane];
        s_reg[r] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    amax = sq_warp_reduce_max(amax);
    const __half sc_h   = __float2half_rn(amax * (1.0f / 127.0f));
    const float  sc_f   = __half2float(sc_h);
    const float  inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (lane == 0) {
        dst_scale[(int64_t) h * V + col] = sc_h;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int qv = __float2int_rn(fminf(fmaxf(s_reg[r] * inv_sc, -127.0f), 127.0f));
        dst_q8[base + r * kStateQuantWarpSize + lane] = static_cast<int8_t>(qv);
    }
}

template <int S_v, int WarpsPerBlock>
__global__ void statequant_unpack_damp_int8_to_f32_cuda(
        const int8_t * __restrict__ src_q8,
        const __half * __restrict__ src_scale,
        float * __restrict__        dst_f32,
        int                         H,
        int                         V) {
    constexpr int R = S_v / kStateQuantWarpSize;
    const int lane = threadIdx.x;
    const int col  = blockIdx.x * WarpsPerBlock + threadIdx.y;
    const int h    = blockIdx.y;
    if (h >= H || col >= V) return;

    const int64_t base = ((int64_t) h * V + col) * S_v;
    const float sc = __half2float(src_scale[(int64_t) h * V + col]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = r * kStateQuantWarpSize + lane;
        dst_f32[base + i] = static_cast<float>(src_q8[base + i]) * sc;
    }
}

template <int S_v, int WarpsPerBlock>
__global__ void statequant_pack_f32_to_leap_int4_cuda(
        const float * __restrict__ src_f32,
        uint8_t * __restrict__     dst_q4,
        __half * __restrict__      dst_gscale,
        int                        H,
        int                        V) {
    constexpr int G = S_v / kStateQuantWarpSize;
    const int lane = threadIdx.x;
    const int col  = blockIdx.x * WarpsPerBlock + threadIdx.y;
    const int h    = blockIdx.y;
    if (h >= H || col >= V) return;

    const int64_t hv_idx = (int64_t) h * V + col;
    const float * src    = src_f32    + hv_idx * S_v;
    uint8_t *     q4_ptr = dst_q4     + hv_idx * (S_v / 2);
    __half *      sc_ptr = dst_gscale + hv_idx * G;

#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float  val    = src[g * kStateQuantWarpSize + lane];
        const float  amax_g = sq_warp_reduce_max(fabsf(val));
        const __half sc_h   = __float2half_rn(amax_g * (1.0f / 7.0f));
        const float  sc_f   = __half2float(sc_h);
        const float  inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        const int    qi     = __float2int_rn(fminf(fmaxf(val * inv_sc, -7.0f), 7.0f));
        const uint32_t u_lo = static_cast<uint32_t>(qi + 8) & 0x0Fu;
        const uint32_t u_hi = __shfl_down_sync(0xffffffffu, u_lo, 1);
        if ((lane & 1) == 0) {
            q4_ptr[g * 16 + (lane >> 1)] = static_cast<uint8_t>(u_lo | (u_hi << 4));
        }
        if (lane == 0) {
            sc_ptr[g] = sc_h;
        }
    }
}

} // namespace

// Live GGML_OP_GATED_DELTA_NET StateQuant dispatch (T==1 decode, S_v in {64, 128}).
// Returns true if executed via StateQuant kernels, false to fall back to FP32 GDN.
bool ggml_cuda_op_gated_delta_net_statequant(
        ggml_backend_cuda_context & ctx,
        ggml_tensor *               dst,
        int                         sq_mode) {
    if (sq_mode != 1 && sq_mode != 2) {
        return false;
    }
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * g    = dst->src[3];
    const ggml_tensor * beta = dst->src[4];
    const ggml_tensor * st   = dst->src[5];

    if (!q || !k || !v || !g || !beta || !st || dst->src[6] != nullptr) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 ||
        v->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 ||
        beta->type != GGML_TYPE_F32 || st->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    const int64_t T   = v->ne[2];
    const int64_t B   = v->ne[3];
    const int     K_snap = ggml_get_op_params_i32(dst, 0);
    if (T != 1 || B != 1 || (S_v != 64 && S_v != 128) || g->ne[0] != 1 || K_snap > 1) {
        return false;
    }
    if (q->ne[1] != H || k->ne[1] != H || q->ne[0] != S_v || k->ne[0] != S_v ||
        ggml_nelements(st) != H * S_v * S_v ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        ggml_nelements(dst) < H * S_v + H * S_v * S_v ||
        !ggml_is_contiguous(q) || !ggml_is_contiguous(k) || !ggml_is_contiguous(v) ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(st)) {
        return false;
    }

    const float * q_d    = static_cast<const float *>(q->data);
    const float * k_d    = static_cast<const float *>(k->data);
    const float * v_d    = static_cast<const float *>(v->data);
    const float * g_d    = static_cast<const float *>(g->data);
    const float * b_d    = static_cast<const float *>(beta->data);
    const float * s_d    = static_cast<const float *>(st->data);
    float *       dst_d  = static_cast<float *>(dst->data);
    float *       sout_d = dst_d + H * S_v;
    const float   scale  = 1.0f / sqrtf(static_cast<float>(S_v));
    cudaStream_t  stream = ctx.stream();

    constexpr int kWarps = 4;
    const dim3 grid((static_cast<int>(S_v) + kWarps - 1) / kWarps, static_cast<int>(H), 1);
    const dim3 block(kStateQuantWarpSize, kWarps, 1);

    if (sq_mode == 1) {
        ggml_cuda_pool_alloc<int8_t>   q8_buf(ctx.pool(), static_cast<size_t>(H * S_v * S_v));
        ggml_cuda_pool_alloc<uint16_t> sc_buf(ctx.pool(), static_cast<size_t>(H * S_v));
        auto * sc_h = reinterpret_cast<__half *>(sc_buf.get());
        if (S_v == 64) {
            statequant_pack_f32_to_damp_int8_cuda<64, kWarps><<<grid, block, 0, stream>>>(
                s_d, q8_buf.get(), sc_h, static_cast<int>(H), static_cast<int>(S_v));
        } else {
            statequant_pack_f32_to_damp_int8_cuda<128, kWarps><<<grid, block, 0, stream>>>(
                s_d, q8_buf.get(), sc_h, static_cast<int>(H), static_cast<int>(S_v));
        }
        ggml_cuda_statequant_damp_int8_gdn_step(
            q_d, k_d, v_d, g_d, b_d, nullptr,
            q8_buf.get(), sc_buf.get(), nullptr, nullptr, nullptr,
            dst_d, static_cast<int>(H), static_cast<int>(S_v), static_cast<int>(S_v), 0, scale, stream);
        if (S_v == 64) {
            statequant_unpack_damp_int8_to_f32_cuda<64, kWarps><<<grid, block, 0, stream>>>(
                q8_buf.get(), sc_h, sout_d, static_cast<int>(H), static_cast<int>(S_v));
        } else {
            statequant_unpack_damp_int8_to_f32_cuda<128, kWarps><<<grid, block, 0, stream>>>(
                q8_buf.get(), sc_h, sout_d, static_cast<int>(H), static_cast<int>(S_v));
        }
        return true;
    }

    ggml_cuda_pool_alloc<uint8_t>  q4_buf(ctx.pool(), static_cast<size_t>(H * S_v * (S_v / 2)));
    ggml_cuda_pool_alloc<uint16_t> sc_buf(ctx.pool(), static_cast<size_t>(H * S_v * (S_v / 32)));
    auto * sc_h = reinterpret_cast<__half *>(sc_buf.get());
    if (S_v == 64) {
        statequant_pack_f32_to_leap_int4_cuda<64, kWarps><<<grid, block, 0, stream>>>(
            s_d, q4_buf.get(), sc_h, static_cast<int>(H), static_cast<int>(S_v));
    } else {
        statequant_pack_f32_to_leap_int4_cuda<128, kWarps><<<grid, block, 0, stream>>>(
            s_d, q4_buf.get(), sc_h, static_cast<int>(H), static_cast<int>(S_v));
    }
    ggml_cuda_statequant_leap_int4_gdn_step(
        q_d, k_d, v_d, g_d, b_d,
        q4_buf.get(), sc_buf.get(), nullptr, sout_d,
        dst_d, static_cast<int>(H), static_cast<int>(S_v), static_cast<int>(S_v), 0, scale, stream);
    return true;
}
