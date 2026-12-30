// SPDX-License-Identifier: MIT
// Llama StateQuant: Fused DAMP INT8 & LeapQuant INT4 Gated DeltaNet CUDA Kernels
// Targets: NVIDIA Blackwell sm_120 (RTX 5090 / RTX PRO 6000 / B200), DGX Spark sm_121 (GB10), and sm_80+.

#include "common.cuh"
#include "common-context.cuh"

#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

namespace {

static constexpr int kStateQuantWarpSize     = 32;
static constexpr int kStateQuantMaxCompSlots = 32;
static constexpr int kStateQuantMaxOutliers  = 16;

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

// Vectorized 128-bit (S_v=128, R=4) / 64-bit (S_v=64, R=2) contiguous per-lane loads & stores.
// Thread `lane` owns elements [lane * R .. lane * R + R - 1], producing 100% coalesced cache-line transactions.
template <int R>
static __device__ __forceinline__ void sq_load_f32_vec(const float * __restrict__ ptr, int lane, float (&reg)[R]) {
    if constexpr (R == 4) {
        const float4 v = reinterpret_cast<const float4 *>(ptr)[lane];
        reg[0] = v.x;
        reg[1] = v.y;
        reg[2] = v.z;
        reg[3] = v.w;
    } else if constexpr (R == 2) {
        const float2 v = reinterpret_cast<const float2 *>(ptr)[lane];
        reg[0] = v.x;
        reg[1] = v.y;
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            reg[r] = ptr[lane * R + r];
        }
    }
}

template <int R>
static __device__ __forceinline__ void sq_store_f32_vec(float * __restrict__ ptr, int lane, const float (&reg)[R]) {
    if constexpr (R == 4) {
        reinterpret_cast<float4 *>(ptr)[lane] = make_float4(reg[0], reg[1], reg[2], reg[3]);
    } else if constexpr (R == 2) {
        reinterpret_cast<float2 *>(ptr)[lane] = make_float2(reg[0], reg[1]);
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            ptr[lane * R + r] = reg[r];
        }
    }
}

template <int R>
static __device__ __forceinline__ void sq_load_i8_vec(const int8_t * __restrict__ ptr, int lane, float scale, float (&reg)[R]) {
    if constexpr (R == 4) {
        const char4 v = reinterpret_cast<const char4 *>(ptr)[lane];
        reg[0] = scale * static_cast<float>(v.x);
        reg[1] = scale * static_cast<float>(v.y);
        reg[2] = scale * static_cast<float>(v.z);
        reg[3] = scale * static_cast<float>(v.w);
    } else if constexpr (R == 2) {
        const char2 v = reinterpret_cast<const char2 *>(ptr)[lane];
        reg[0] = scale * static_cast<float>(v.x);
        reg[1] = scale * static_cast<float>(v.y);
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            reg[r] = scale * static_cast<float>(ptr[lane * R + r]);
        }
    }
}

template <int R>
static __device__ __forceinline__ void sq_store_i8_vec(int8_t * __restrict__ ptr, int lane, float inv_sc, const float (&reg)[R]) {
    if constexpr (R == 4) {
        const int q0 = __float2int_rn(fminf(fmaxf(reg[0] * inv_sc, -127.0f), 127.0f));
        const int q1 = __float2int_rn(fminf(fmaxf(reg[1] * inv_sc, -127.0f), 127.0f));
        const int q2 = __float2int_rn(fminf(fmaxf(reg[2] * inv_sc, -127.0f), 127.0f));
        const int q3 = __float2int_rn(fminf(fmaxf(reg[3] * inv_sc, -127.0f), 127.0f));
        reinterpret_cast<char4 *>(ptr)[lane] = make_char4(
            static_cast<signed char>(q0),
            static_cast<signed char>(q1),
            static_cast<signed char>(q2),
            static_cast<signed char>(q3));
    } else if constexpr (R == 2) {
        const int q0 = __float2int_rn(fminf(fmaxf(reg[0] * inv_sc, -127.0f), 127.0f));
        const int q1 = __float2int_rn(fminf(fmaxf(reg[1] * inv_sc, -127.0f), 127.0f));
        reinterpret_cast<char2 *>(ptr)[lane] = make_char2(
            static_cast<signed char>(q0),
            static_cast<signed char>(q1));
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int qv = __float2int_rn(fminf(fmaxf(reg[r] * inv_sc, -127.0f), 127.0f));
            ptr[lane * R + r] = static_cast<int8_t>(qv);
        }
    }
}

template <int R>
static __device__ __forceinline__ void sq_load_f16_vec(const __half * __restrict__ ptr, int lane, float alpha, float (&reg)[R]) {
    if constexpr (R == 4) {
        const __half2 * h2 = reinterpret_cast<const __half2 *>(ptr);
        const float2 f01 = __half22float2(h2[lane * 2 + 0]);
        const float2 f23 = __half22float2(h2[lane * 2 + 1]);
        reg[0] = alpha * f01.x;
        reg[1] = alpha * f01.y;
        reg[2] = alpha * f23.x;
        reg[3] = alpha * f23.y;
    } else if constexpr (R == 2) {
        const float2 f01 = __half22float2(reinterpret_cast<const __half2 *>(ptr)[lane]);
        reg[0] = alpha * f01.x;
        reg[1] = alpha * f01.y;
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            reg[r] = alpha * __half2float(ptr[lane * R + r]);
        }
    }
}

template <int R>
static __device__ __forceinline__ void sq_store_f16_vec(__half * __restrict__ ptr, int lane, const float (&reg)[R]) {
    if constexpr (R == 4) {
        __half2 * h2 = reinterpret_cast<__half2 *>(ptr);
        h2[lane * 2 + 0] = __float22half2_rn(make_float2(
            fminf(fmaxf(reg[0], -65504.0f), 65504.0f),
            fminf(fmaxf(reg[1], -65504.0f), 65504.0f)));
        h2[lane * 2 + 1] = __float22half2_rn(make_float2(
            fminf(fmaxf(reg[2], -65504.0f), 65504.0f),
            fminf(fmaxf(reg[3], -65504.0f), 65504.0f)));
    } else if constexpr (R == 2) {
        reinterpret_cast<__half2 *>(ptr)[lane] = __float22half2_rn(make_float2(
            fminf(fmaxf(reg[0], -65504.0f), 65504.0f),
            fminf(fmaxf(reg[1], -65504.0f), 65504.0f)));
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            ptr[lane * R + r] = __float2half_rn(fminf(fmaxf(reg[r], -65504.0f), 65504.0f));
        }
    }
}

// =============================================================================
// 1. Fused DAMP INT8 + Decay-Aware Promoted FP16 Gated DeltaNet Step
//    Grid:  (V_blocks, H, 1), where V_blocks = (V + WarpsPerBlock - 1) / WarpsPerBlock
//    Block: (32, WarpsPerBlock, 1) -- 1 warp owns 1 state column col in [0, V)
//
//    Vectorized Blackwell fast path:
//      - char4 (S_v=128) / char2 (S_v=64) coalesced 128B/64B transactions for s_q8
//      - float4 / float2 coalesced loads for q and k
//      - Compile-time specialization on <HasFP16Heads, HasOutliers> eliminates
//        extra branch divergence and shared-memory barriers on the hot INT8 path
//      - When HasOutliers=true, outlier_idx[h, 0..eff_k) is cached ONCE per CTA in smem
// =============================================================================
template <int S_v, int WarpsPerBlock, bool HasFP16Heads, bool HasOutliers>
__global__ void __launch_bounds__(kStateQuantWarpSize * WarpsPerBlock, 4)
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

    __shared__ uint16_t sh_oidx[kStateQuantMaxOutliers];
    int eff_k = 0;
    if constexpr (HasOutliers) {
        eff_k = (outlier_k < kStateQuantMaxOutliers) ? outlier_k : kStateQuantMaxOutliers;
        const int flat_tid = warp * kStateQuantWarpSize + lane;
        if (h < H && flat_tid < eff_k) {
            sh_oidx[flat_tid] = outlier_idx[(int64_t) h * outlier_k + flat_tid];
        }
        __syncthreads();
    }

    if (h >= H || col >= V) {
        return;
    }

    const float * q_h   = q + (int64_t) h * S_v;
    const float * k_h   = k + (int64_t) h * S_v;
    const float   v_c   = v[(int64_t) h * V + col];
    const float   alpha = expf(g_log[h]);
    const float   bval  = beta[h];

    float q_reg[R];
    float k_reg[R];
    float s_reg[R];

    sq_load_f32_vec<R>(q_h, lane, q_reg);
    sq_load_f32_vec<R>(k_h, lane, k_reg);

    const int64_t col_base = ((int64_t) h * V + col) * S_v;

    if constexpr (HasFP16Heads) {
        if (head_is_fp16[h] != 0) {
            __half * s_ptr = s_fp16 + col_base;
            sq_load_f16_vec<R>(s_ptr, lane, alpha, s_reg);

            float kv_part = 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                kv_part = fmaf(s_reg[r], k_reg[r], kv_part);
            }
            const float kv_col    = sq_warp_reduce_sum(kv_part);
            const float delta_col = (v_c - kv_col) * bval;

            float y_part = 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                s_reg[r] = fmaf(k_reg[r], delta_col, s_reg[r]);
                y_part   = fmaf(s_reg[r], q_reg[r], y_part);
            }
            sq_store_f16_vec<R>(s_ptr, lane, s_reg);
            const float y_col = sq_warp_reduce_sum(y_part);
            if (lane == 0) {
                dst_y[(int64_t) h * V + col] = y_col * scale;
            }
            return;
        }
    }

    // DAMP INT8 vectorized warp-register loop
    int8_t * s_ptr = s_q8 + col_base;
    const float sc_in = __half2float(s_scale[(int64_t) h * V + col]);
    const float a_sc  = alpha * sc_in;

    sq_load_i8_vec<R>(s_ptr, lane, a_sc, s_reg);

    // Fused outlier channel override from shared-memory index table (no redundant global idx loads)
    if constexpr (HasOutliers) {
        const int lane_lo = lane * R;
        const int lane_hi = lane_lo + R;
        for (int j = 0; j < eff_k; ++j) {
            const int oi = static_cast<int>(sh_oidx[j]);
            if (oi >= lane_lo && oi < lane_hi) {
                const __half ov = outlier_fp16[((int64_t) h * outlier_k + j) * V + col];
                s_reg[oi - lane_lo] = alpha * __half2float(ov);
            }
        }
    }

    float kv_part = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        kv_part = fmaf(s_reg[r], k_reg[r], kv_part);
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

    if constexpr (HasOutliers) {
        const int lane_lo = lane * R;
        const int lane_hi = lane_lo + R;
        for (int j = 0; j < eff_k; ++j) {
            const int oi = static_cast<int>(sh_oidx[j]);
            if (oi >= lane_lo && oi < lane_hi) {
                outlier_fp16[((int64_t) h * outlier_k + j) * V + col] =
                        __float2half_rn(fminf(fmaxf(s_reg[oi - lane_lo], -65504.0f), 65504.0f));
            }
        }
    }

    sq_store_i8_vec<R>(s_ptr, lane, inv_sc, s_reg);
}

// =============================================================================
// 2. Fused LeapQuant INT4 + FP16 Compensator Slots Gated DeltaNet Step
//    Grid:  (V_blocks, H, 1)
//    Block: (32, WarpsPerBlock, 1) - 1 warp owns 1 column col in [0, V)
// =============================================================================
template <int S_v, int WarpsPerBlock>
__global__ void __launch_bounds__(kStateQuantWarpSize * WarpsPerBlock, 4)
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
        kv_part = fmaf(s_reg[g], k_reg[g], kv_part);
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

// =============================================================================
// 3. Single-Launch Zero-Allocation Fused Live-Op Kernels (Blackwell sm_120+)
//    Fuses pack + StateQuant GDN recurrence + requant/unpack into ONE warp-level
//    register loop with vectorized float4 (S_v=128) / float2 (S_v=64) loads/stores,
//    0 temporary pool allocations (100% CUDA Graph capture safe), and 0 extra DRAM passes!
// =============================================================================
template <int S_v, int WarpsPerBlock>
__global__ void __launch_bounds__(kStateQuantWarpSize * WarpsPerBlock, 4)
statequant_damp_int8_fused_f32_gdn_step_cuda(
        const float * __restrict__ q,      // [H_qk, S_v]
        const float * __restrict__ k,      // [H_qk, S_v]
        const float * __restrict__ v,      // [H, V]
        const float * __restrict__ g_log,  // [H]
        const float * __restrict__ beta,   // [H]
        const float * __restrict__ s_in,   // [H, V, S_v]
        float * __restrict__       dst_y,  // [H, V]
        float * __restrict__       s_out,  // [H, V, S_v]
        int                        H,
        int                        H_qk,
        int                        V,
        float                      scale) {
    static_assert(S_v % kStateQuantWarpSize == 0, "S_v must be a multiple of 32");
    constexpr int R = S_v / kStateQuantWarpSize;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int col  = blockIdx.x * WarpsPerBlock + warp;
    const int h    = blockIdx.y;
    if (h >= H || col >= V) {
        return;
    }

    const int     iq1      = (H_qk == H) ? h : (h % H_qk);
    const float * q_h      = q + (int64_t) iq1 * S_v;
    const float * k_h      = k + (int64_t) iq1 * S_v;
    const int64_t hv_idx   = (int64_t) h * V + col;
    const int64_t col_base = hv_idx * S_v;
    const float   v_c      = v[hv_idx];
    const float   alpha    = expf(g_log[h]);
    const float   bval     = beta[h];

    float q_reg[R];
    float k_reg[R];
    float s_reg[R];

    sq_load_f32_vec<R>(q_h, lane, q_reg);
    sq_load_f32_vec<R>(k_h, lane, k_reg);
    sq_load_f32_vec<R>(s_in + col_base, lane, s_reg);

    // In-register DAMP INT8 pack + dequant (exact parity with separate pack->step->unpack)
    float amax_in = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        amax_in = fmaxf(amax_in, fabsf(s_reg[r]));
    }
    amax_in = sq_warp_reduce_max(amax_in);
    const float sc_in   = __half2float(__float2half_rn(amax_in * (1.0f / 127.0f)));
    const float inv_in  = (sc_in > 0.0f) ? (1.0f / sc_in) : 0.0f;
    const float a_sc_in = alpha * sc_in;

    float kv_part = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int qi = __float2int_rn(fminf(fmaxf(s_reg[r] * inv_in, -127.0f), 127.0f));
        s_reg[r] = a_sc_in * static_cast<float>(qi);
        kv_part  = fmaf(s_reg[r], k_reg[r], kv_part);
    }
    const float kv_col    = sq_warp_reduce_sum(kv_part);
    const float delta_col = (v_c - kv_col) * bval;

    float y_part   = 0.0f;
    float amax_out = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        s_reg[r] = fmaf(k_reg[r], delta_col, s_reg[r]);
        y_part   = fmaf(s_reg[r], q_reg[r], y_part);
        amax_out = fmaxf(amax_out, fabsf(s_reg[r]));
    }
    const float y_col = sq_warp_reduce_sum(y_part);
    amax_out          = sq_warp_reduce_max(amax_out);

    if (lane == 0) {
        dst_y[hv_idx] = y_col * scale;
    }

    // In-register DAMP INT8 requantize + dequantize to output state
    const float sc_out  = __half2float(__float2half_rn(amax_out * (1.0f / 127.0f)));
    const float inv_out = (sc_out > 0.0f) ? (1.0f / sc_out) : 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int qo = __float2int_rn(fminf(fmaxf(s_reg[r] * inv_out, -127.0f), 127.0f));
        s_reg[r] = static_cast<float>(qo) * sc_out;
    }
    sq_store_f32_vec<R>(s_out + col_base, lane, s_reg);
}

template <int S_v, int WarpsPerBlock>
__global__ void __launch_bounds__(kStateQuantWarpSize * WarpsPerBlock, 4)
statequant_leap_int4_fused_f32_gdn_step_cuda(
        const float * __restrict__ q,      // [H_qk, S_v]
        const float * __restrict__ k,      // [H_qk, S_v]
        const float * __restrict__ v,      // [H, V]
        const float * __restrict__ g_log,  // [H]
        const float * __restrict__ beta,   // [H]
        const float * __restrict__ s_in,   // [H, V, S_v]
        float * __restrict__       dst_y,  // [H, V]
        float * __restrict__       s_out,  // [H, V, S_v]
        int                        H,
        int                        H_qk,
        int                        V,
        float                      scale) {
    static_assert(S_v % kStateQuantWarpSize == 0, "S_v must be a multiple of 32");
    constexpr int G = S_v / kStateQuantWarpSize;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int col  = blockIdx.x * WarpsPerBlock + warp;
    const int h    = blockIdx.y;
    if (h >= H || col >= V) {
        return;
    }

    const int     iq1      = (H_qk == H) ? h : (h % H_qk);
    const float * q_h      = q + (int64_t) iq1 * S_v;
    const float * k_h      = k + (int64_t) iq1 * S_v;
    const int64_t hv_idx   = (int64_t) h * V + col;
    const int64_t col_base = hv_idx * S_v;
    const float   v_c      = v[hv_idx];
    const float   alpha    = expf(g_log[h]);
    const float   bval     = beta[h];

    float q_reg[G];
    float k_reg[G];
    float s_reg[G];

    // Group-32 INT4 quantize + dequantize in registers (exact match with group-32 LeapQuant)
    float kv_part = 0.0f;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int i = g * kStateQuantWarpSize + lane;
        q_reg[g] = q_h[i];
        k_reg[g] = k_h[i];

        const float val    = s_in[col_base + i];
        const float amax_g = sq_warp_reduce_max(fabsf(val));
        const float sc_f   = __half2float(__float2half_rn(amax_g * (1.0f / 7.0f)));
        const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        const int   qi     = __float2int_rn(fminf(fmaxf(val * inv_sc, -7.0f), 7.0f));
        s_reg[g]           = (alpha * sc_f) * static_cast<float>(qi);
        kv_part            = fmaf(s_reg[g], k_reg[g], kv_part);
    }
    const float kv_col    = sq_warp_reduce_sum(kv_part);
    const float delta_col = (v_c - kv_col) * bval;

    float y_part = 0.0f;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        s_reg[g] = fmaf(k_reg[g], delta_col, s_reg[g]);
        y_part   = fmaf(s_reg[g], q_reg[g], y_part);
        s_out[col_base + g * kStateQuantWarpSize + lane] = s_reg[g];
    }
    const float y_col = sq_warp_reduce_sum(y_part);
    if (lane == 0) {
        dst_y[hv_idx] = y_col * scale;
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

template <int S_v, int WarpsPerBlock>
static void dispatch_damp_int8_gdn_step(
        const dim3 & grid, const dim3 & block, cudaStream_t stream,
        const float * q, const float * k, const float * v,
        const float * g_log, const float * beta, const uint8_t * head_is_fp16,
        int8_t * s_q8, __half * s_scale, __half * s_fp16,
        const uint16_t * outlier_idx, __half * outlier_fp16,
        float * dst_y, int H, int V, int outlier_k, float scale) {
    const bool has_fp16 = (head_is_fp16 != nullptr && s_fp16 != nullptr);
    const bool has_out  = (outlier_idx != nullptr && outlier_fp16 != nullptr && outlier_k > 0);
    if (!has_fp16 && !has_out) {
        statequant_damp_int8_gdn_step_cuda<S_v, WarpsPerBlock, false, false><<<grid, block, 0, stream>>>(
            q, k, v, g_log, beta, head_is_fp16, s_q8, s_scale, s_fp16,
            outlier_idx, outlier_fp16, dst_y, H, V, outlier_k, scale);
    } else if (has_fp16 && !has_out) {
        statequant_damp_int8_gdn_step_cuda<S_v, WarpsPerBlock, true, false><<<grid, block, 0, stream>>>(
            q, k, v, g_log, beta, head_is_fp16, s_q8, s_scale, s_fp16,
            outlier_idx, outlier_fp16, dst_y, H, V, outlier_k, scale);
    } else if (!has_fp16 && has_out) {
        statequant_damp_int8_gdn_step_cuda<S_v, WarpsPerBlock, false, true><<<grid, block, 0, stream>>>(
            q, k, v, g_log, beta, head_is_fp16, s_q8, s_scale, s_fp16,
            outlier_idx, outlier_fp16, dst_y, H, V, outlier_k, scale);
    } else {
        statequant_damp_int8_gdn_step_cuda<S_v, WarpsPerBlock, true, true><<<grid, block, 0, stream>>>(
            q, k, v, g_log, beta, head_is_fp16, s_q8, s_scale, s_fp16,
            outlier_idx, outlier_fp16, dst_y, H, V, outlier_k, scale);
    }
}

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
        dispatch_damp_int8_gdn_step<64, kWarps>(
            grid, block, stream, q, k, v, g_log, beta, head_is_fp16, s_q8, s_scale, s_fp16,
            outlier_idx, outlier_fp16, dst_y, H, V, outlier_k, scale);
    } else if (K == 128) {
        dispatch_damp_int8_gdn_step<128, kWarps>(
            grid, block, stream, q, k, v, g_log, beta, head_is_fp16, s_q8, s_scale, s_fp16,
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

// Live GGML_OP_GATED_DELTA_NET StateQuant dispatch (T==1 decode, S_v in {64, 128}).
// Executes in a SINGLE fused register-resident kernel launch with ZERO pool allocations
// and vectorized float4/float2 memory accesses (100% CUDA Graph safe, 0% overhead vs FP32).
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
    const int64_t S_v    = v->ne[0];
    const int64_t H      = v->ne[1];
    const int64_t T      = v->ne[2];
    const int64_t B      = v->ne[3];
    const int64_t H_qk   = q->ne[1];
    const int     K_snap = ggml_get_op_params_i32(dst, 0);
    if (T != 1 || B != 1 || (S_v != 64 && S_v != 128) || g->ne[0] != 1 || K_snap > 1) {
        return false;
    }
    if (q->ne[0] != S_v || k->ne[0] != S_v ||
        H_qk <= 0 || k->ne[1] != H_qk || (H % H_qk) != 0 ||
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
        if (S_v == 64) {
            statequant_damp_int8_fused_f32_gdn_step_cuda<64, kWarps><<<grid, block, 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, sout_d,
                static_cast<int>(H), static_cast<int>(H_qk), static_cast<int>(S_v), scale);
        } else {
            statequant_damp_int8_fused_f32_gdn_step_cuda<128, kWarps><<<grid, block, 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, sout_d,
                static_cast<int>(H), static_cast<int>(H_qk), static_cast<int>(S_v), scale);
        }
        return true;
    }

    if (S_v == 64) {
        statequant_leap_int4_fused_f32_gdn_step_cuda<64, kWarps><<<grid, block, 0, stream>>>(
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, sout_d,
            static_cast<int>(H), static_cast<int>(H_qk), static_cast<int>(S_v), scale);
    } else {
        statequant_leap_int4_fused_f32_gdn_step_cuda<128, kWarps><<<grid, block, 0, stream>>>(
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, sout_d,
            static_cast<int>(H), static_cast<int>(H_qk), static_cast<int>(S_v), scale);
    }
    return true;
}
