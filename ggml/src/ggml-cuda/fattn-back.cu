#include "fattn-back.cuh"
#include "fattn-back-mma.cuh"
#include "fattn-back-cublas.cuh"
#include "common.cuh"
#include "common-context.cuh"
#include "common-float.cuh"
#include "common-arch.cuh"

#include <cmath>

// Two-pass flash attention backward v4:
// Pass 1 (Q-parallel): Forward softmax + softmax backward + dQ. Stores gradS and SM
//                       per query position to temporary global buffers.
// Pass 2 (KV-parallel): Reads stored gradS/SM, computes dK and dV. No atomicAdd.
//                        Branchless inner loop for better warp utilization.
//
// Eliminates ~2 billion atomicAdd ops that dominated the single-pass approach.
// Temp buffer: 2 * M * N * n_heads * batch floats (e.g. 64 MB for Qwen3-8B, N=M=512).

static __device__ void warp_reduce_max_f32(float & val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, val, offset));
    }
}

static __device__ void warp_reduce_sum_f32(float & val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, val, offset);
    }
}

static __device__ float block_reduce_max(float val, float * shared_buf) {
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    const int nwarps  = blockDim.x / 32;
    warp_reduce_max_f32(val);
    if (lane_id == 0) shared_buf[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        val = (lane_id < nwarps) ? shared_buf[lane_id] : -INFINITY;
        warp_reduce_max_f32(val);
        if (lane_id == 0) shared_buf[0] = val;
    }
    __syncthreads();
    const float result = shared_buf[0];
    // The caller reuses shared_buf for the next reduction, whose first step writes shared_buf[warp_id]. Without this
    // barrier a warp that is late to read shared_buf[0] races with warp 0's write of the next partial result
    // (WAR hazard, found with compute-sanitizer racecheck; ~2 % of runs at D=256 with F16 K/V).
    __syncthreads();
    return result;
}

static __device__ float block_reduce_sum(float val, float * shared_buf) {
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    const int nwarps  = blockDim.x / 32;
    warp_reduce_sum_f32(val);
    if (lane_id == 0) shared_buf[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        val = (lane_id < nwarps) ? shared_buf[lane_id] : 0.0f;
        warp_reduce_sum_f32(val);
        if (lane_id == 0) shared_buf[0] = val;
    }
    __syncthreads();
    const float result = shared_buf[0];
    // The caller reuses shared_buf for the next reduction, whose first step writes shared_buf[warp_id]. Without this
    // barrier a warp that is late to read shared_buf[0] races with warp 0's write of the next partial result
    // (WAR hazard, found with compute-sanitizer racecheck; ~2 % of runs at D=256 with F16 K/V).
    __syncthreads();
    return result;
}

template<int D>
static __device__ __forceinline__ float dot_f4(const float * __restrict__ a, const float * __restrict__ b) {
    float sum = 0.0f;
    #pragma unroll
    for (int d = 0; d < D; d += 4) {
        const float4 a4 = *reinterpret_cast<const float4 *>(a + d);
        const float4 b4 = *reinterpret_cast<const float4 *>(b + d);
        sum += a4.x * b4.x + a4.y * b4.y + a4.z * b4.z + a4.w * b4.w;
    }
    return sum;
}

// =============================================================================
// Pass 1: Q-parallel — compute dQ, store gradS and SM to temp buffers
// Grid: (N * n_heads * batch)
// Buffer layout: buf[ic * buf_stride_m + (ib * n_heads + iq2) * N + iq1]
// =============================================================================
template<int D, int BLOCK_SIZE>
static __global__ void flash_attn_back_pass1_kernel(
        const float * __restrict__ Q,
        const float * __restrict__ K,
        const float * __restrict__ V,
        const float * __restrict__ dO,
        const float * __restrict__ mask,
        float * __restrict__ grad_q,
        float * __restrict__ gradS_buf,
        float * __restrict__ SM_buf,
        const int N, const int M,
        const int n_heads, const int n_heads_kv,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbq3,
        const int64_t nbk1, const int64_t nbk2, const int64_t nbk3,
        const int64_t nbv1, const int64_t nbv2, const int64_t nbv3,
        const int64_t nbd1, const int64_t nbd2, const int64_t nbd3,
        const int64_t mask_nb1, const int64_t mask_nb2, const int64_t mask_nb3,
        const int64_t mask_ne2, const int64_t mask_ne3,
        const int64_t nbgq1, const int64_t nbgq2, const int64_t nbgq3,
        const float scale, const float max_bias, const float logit_softcap,
        const int64_t buf_stride_m,
        const int * __restrict__ kv_bounds) {

    static_assert(D % 4 == 0, "D must be a multiple of 4");

    const int linear_idx = blockIdx.x;
    const int ib  = linear_idx / (N * n_heads);
    const int rem = linear_idx % (N * n_heads);
    const int iq2 = rem / N;
    const int iq1 = rem % N;
    const int ik2 = iq2 / (n_heads / n_heads_kv);
    const int ik3 = ib;
    const int ih  = iq2;
    const int tid = threadIdx.x;
    constexpr int nwarps = BLOCK_SIZE / 32;

    // Load KV bounds for this Q position's tile
    int kv_lo = 0, kv_hi = M;
    if (kv_bounds) {
        constexpr int Br_back = 64;
        const int q_tile = iq1 / Br_back;
        const int n_q_tiles = (N + Br_back - 1) / Br_back;
        kv_lo = kv_bounds[ib * n_q_tiles * 2 + q_tile * 2 + 0];
        kv_hi = kv_bounds[ib * n_q_tiles * 2 + q_tile * 2 + 1];
    }

    extern __shared__ float smem[];
    float * S       = smem;
    float * SM_s    = smem + M;
    float * red_buf = smem + 2 * M;
    // Q_smem is read as float4 in dot_f4 — round its base offset up to a
    // multiple of 4 floats (16 bytes) so the float4 reads stay aligned for
    // all values of M.  Without this, M=1, M=3, etc. produce misaligned
    // addresses for D values like 168 where pass1 is templated.
    const int q_smem_off = (2 * M + nwarps + 3) & ~3;
    float * Q_smem  = smem + q_smem_off;
    float * dO_smem = Q_smem + D;
    float * dQ_buf  = dO_smem + D;

    const float * q_row  = (const float *) ((const char *) Q  + iq1 * nbq1 + iq2 * nbq2 + ik3 * nbq3);
    const float * do_row = (const float *) ((const char *) dO + ih  * nbd1 + iq1 * nbd2 + ib  * nbd3);

    for (int d = tid; d < D; d += BLOCK_SIZE) {
        Q_smem[d]  = q_row[d];
        dO_smem[d] = do_row[d];
    }
    for (int d = tid; d < 2 * D; d += BLOCK_SIZE) dQ_buf[d] = 0.0f;
    __syncthreads();

    float slope = 1.0f;
    if (max_bias > 0.0f) {
        const uint32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_heads));
        const float m0 = powf(2.0f, -max_bias / (float) n_head_log2);
        const float m1 = powf(2.0f, -max_bias / 2.0f / (float) n_head_log2);
        const uint32_t h = (uint32_t) iq2;
        slope = (h < n_head_log2)
            ? powf(m0, (float)(h + 1))
            : powf(m1, (float)(2 * (h - n_head_log2) + 1));
    }

    // Step 1: S = Q · K^T * scale (skip positions outside KV bounds)
    for (int ic = tid; ic < M; ic += BLOCK_SIZE) {
        if (ic >= kv_lo && ic < kv_hi) {
            const float * k_row = (const float *) ((const char *) K + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3);
            S[ic] = dot_f4<D>(Q_smem, k_row) * scale;
        } else {
            S[ic] = -INFINITY;
        }
    }
    __syncthreads();

    // Step 2: logit softcap
    if (logit_softcap != 0.0f) {
        for (int ic = kv_lo + tid; ic < kv_hi; ic += BLOCK_SIZE) S[ic] = logit_softcap * tanhf(S[ic] / logit_softcap);
        __syncthreads();
    }

    // Step 3: mask + ALiBi
    if (mask) {
        const int im2 = iq2 % (int) mask_ne2;
        const int im3 = ik3 % (int) mask_ne3;
        const float * mask_row = (const float *) ((const char *) mask +
            iq1 * mask_nb1 + im2 * mask_nb2 + im3 * mask_nb3);
        for (int ic = kv_lo + tid; ic < kv_hi; ic += BLOCK_SIZE) {
            float mv = mask_row[ic];
            if (max_bias > 0.0f) mv *= slope;
            S[ic] += mv;
        }
        __syncthreads();
    }

    // Step 4: softmax (operates on full M — skipped positions are -INFINITY → SM=0)
    float local_max = -INFINITY;
    for (int ic = tid; ic < M; ic += BLOCK_SIZE) local_max = fmaxf(local_max, S[ic]);
    float max_val = block_reduce_max(local_max, red_buf);

    float local_sum = 0.0f;
    for (int ic = tid; ic < M; ic += BLOCK_SIZE) {
        float val = expf(S[ic] - max_val);
        SM_s[ic] = val;
        local_sum += val;
    }
    float sum_val = block_reduce_sum(local_sum, red_buf);

    float inv_sum = (sum_val > 0.0f) ? (1.0f / sum_val) : 0.0f;
    for (int ic = tid; ic < M; ic += BLOCK_SIZE) SM_s[ic] *= inv_sum;
    __syncthreads();

    // Step 5: gradSM = dO · V^T (skip positions outside KV bounds)
    for (int im = tid; im < M; im += BLOCK_SIZE) {
        if (im >= kv_lo && im < kv_hi) {
            const float * v_row = (const float *) ((const char *) V + im * nbv1 + ik2 * nbv2 + ib * nbv3);
            S[im] = dot_f4<D>(dO_smem, v_row);
        } else {
            S[im] = 0.0f;
        }
    }
    __syncthreads();

    // Step 6: Di = dot(SM, gradSM) — only [kv_lo, kv_hi) has non-zero SM
    float local_dot = 0.0f;
    for (int im = kv_lo + tid; im < kv_hi; im += BLOCK_SIZE) local_dot += SM_s[im] * S[im];
    float dot_sm_gsm = block_reduce_sum(local_dot, red_buf);

    // Step 7: gradS = SM * (gradSM - Di) * scale
    for (int im = tid; im < M; im += BLOCK_SIZE) S[im] = SM_s[im] * (S[im] - dot_sm_gsm) * scale;
    __syncthreads();

    // Store gradS and SM to global temp buffers
    const int64_t buf_row = (int64_t)ib * n_heads * N + (int64_t)iq2 * N + iq1;
    for (int ic = tid; ic < M; ic += BLOCK_SIZE) {
        gradS_buf[(int64_t)ic * buf_stride_m + buf_row] = S[ic];
        SM_buf[(int64_t)ic * buf_stride_m + buf_row]    = SM_s[ic];
    }

    // Step 8: dQ — only accumulate for [kv_lo, kv_hi) where gradS is non-zero
    {
        constexpr int n_groups = (BLOCK_SIZE > D) ? (BLOCK_SIZE / D) : 1;
        const int d_idx = (n_groups > 1) ? (tid % D) : tid;
        const int group = (n_groups > 1) ? (tid / D) : 0;

        if (d_idx < D) {
            float sum = 0.0f;
            for (int ic = kv_lo + group; ic < kv_hi; ic += n_groups) {
                const float * k_row = (const float *) ((const char *) K + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3);
                sum += S[ic] * k_row[d_idx];
            }
            if (n_groups > 1) {
                dQ_buf[group * D + d_idx] = sum;
            } else {
                float * gq = (float *) ((char *) grad_q + iq1 * nbgq1 + iq2 * nbgq2 + ik3 * nbgq3);
                gq[d_idx] += sum;
            }
        }
    }
    if constexpr (BLOCK_SIZE > D) {
        __syncthreads();
        constexpr int n_groups = BLOCK_SIZE / D;
        if (tid < D) {
            float total = 0.0f;
            #pragma unroll
            for (int g = 0; g < n_groups; g++) total += dQ_buf[g * D + tid];
            float * gq = (float *) ((char *) grad_q + iq1 * nbgq1 + iq2 * nbgq2 + ik3 * nbgq3);
            gq[tid] += total;
        }
    }
}

// =============================================================================
// F16 K/V variant of Pass 1 — separate kernel to avoid regressing F32 codegen.
// Identical algorithm, but reads K/V as half instead of float.
// =============================================================================
template<int D>
static __device__ __forceinline__ float dot_h4(const float * __restrict__ a, const half * __restrict__ b) {
    float sum = 0.0f;
    #pragma unroll
    for (int d = 0; d < D; d += 4) {
        const float4 a4 = *reinterpret_cast<const float4 *>(a + d);
        const uint2 b_raw = *reinterpret_cast<const uint2 *>(b + d);
        const half2 b_lo = *reinterpret_cast<const half2 *>(&b_raw.x);
        const half2 b_hi = *reinterpret_cast<const half2 *>(&b_raw.y);
        const float2 bf_lo = __half22float2(b_lo);
        const float2 bf_hi = __half22float2(b_hi);
        sum += a4.x * bf_lo.x + a4.y * bf_lo.y + a4.z * bf_hi.x + a4.w * bf_hi.y;
    }
    return sum;
}

template<int D, int BLOCK_SIZE>
static __global__ void flash_attn_back_pass1_f16kv_kernel(
        const float * __restrict__ Q,
        const half  * __restrict__ K,
        const half  * __restrict__ V,
        const float * __restrict__ dO,
        const float * __restrict__ mask,
        float * __restrict__ grad_q,
        float * __restrict__ gradS_buf,
        float * __restrict__ SM_buf,
        const int N, const int M,
        const int n_heads, const int n_heads_kv,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbq3,
        const int64_t nbk1, const int64_t nbk2, const int64_t nbk3,
        const int64_t nbv1, const int64_t nbv2, const int64_t nbv3,
        const int64_t nbd1, const int64_t nbd2, const int64_t nbd3,
        const int64_t mask_nb1, const int64_t mask_nb2, const int64_t mask_nb3,
        const int64_t mask_ne2, const int64_t mask_ne3,
        const int64_t nbgq1, const int64_t nbgq2, const int64_t nbgq3,
        const float scale, const float max_bias, const float logit_softcap,
        const int64_t buf_stride_m,
        const int * __restrict__ kv_bounds) {

    static_assert(D % 4 == 0, "D must be a multiple of 4");

    const int linear_idx = blockIdx.x;
    const int ib  = linear_idx / (N * n_heads);
    const int rem = linear_idx % (N * n_heads);
    const int iq2 = rem / N;
    const int iq1 = rem % N;
    const int ik2 = iq2 / (n_heads / n_heads_kv);
    const int ik3 = ib;
    const int ih  = iq2;
    const int tid = threadIdx.x;
    constexpr int nwarps = BLOCK_SIZE / 32;

    // Load KV bounds for this Q position's tile
    int kv_lo = 0, kv_hi = M;
    if (kv_bounds) {
        constexpr int Br_back = 64;
        const int q_tile = iq1 / Br_back;
        const int n_q_tiles = (N + Br_back - 1) / Br_back;
        kv_lo = kv_bounds[ib * n_q_tiles * 2 + q_tile * 2 + 0];
        kv_hi = kv_bounds[ib * n_q_tiles * 2 + q_tile * 2 + 1];
    }

    extern __shared__ float smem[];
    float * S       = smem;
    float * SM_s    = smem + M;
    float * red_buf = smem + 2 * M;
    // Q_smem read as float4 — pad base offset to 16-byte alignment.
    const int q_smem_off = (2 * M + nwarps + 3) & ~3;
    float * Q_smem  = smem + q_smem_off;
    float * dO_smem = Q_smem + D;
    float * dQ_buf  = dO_smem + D;

    const float * q_row  = (const float *) ((const char *) Q  + iq1 * nbq1 + iq2 * nbq2 + ik3 * nbq3);
    const float * do_row = (const float *) ((const char *) dO + ih  * nbd1 + iq1 * nbd2 + ib  * nbd3);

    for (int d = tid; d < D; d += BLOCK_SIZE) {
        Q_smem[d]  = q_row[d];
        dO_smem[d] = do_row[d];
    }
    for (int d = tid; d < 2 * D; d += BLOCK_SIZE) dQ_buf[d] = 0.0f;
    __syncthreads();

    float slope = 1.0f;
    if (max_bias > 0.0f) {
        const uint32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_heads));
        const float m0 = powf(2.0f, -max_bias / (float) n_head_log2);
        const float m1 = powf(2.0f, -max_bias / 2.0f / (float) n_head_log2);
        const uint32_t h = (uint32_t) iq2;
        slope = (h < n_head_log2)
            ? powf(m0, (float)(h + 1))
            : powf(m1, (float)(2 * (h - n_head_log2) + 1));
    }

    // Step 1: S = Q · K^T * scale (F16 K, skip positions outside KV bounds)
    for (int ic = tid; ic < M; ic += BLOCK_SIZE) {
        if (ic >= kv_lo && ic < kv_hi) {
            const half * k_row = (const half *) ((const char *) K + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3);
            S[ic] = dot_h4<D>(Q_smem, k_row) * scale;
        } else {
            S[ic] = -INFINITY;
        }
    }
    __syncthreads();

    // Step 2: logit softcap
    if (logit_softcap != 0.0f) {
        for (int ic = kv_lo + tid; ic < kv_hi; ic += BLOCK_SIZE) S[ic] = logit_softcap * tanhf(S[ic] / logit_softcap);
        __syncthreads();
    }

    // Step 3: mask + ALiBi
    if (mask) {
        const int im2 = iq2 % (int) mask_ne2;
        const int im3 = ik3 % (int) mask_ne3;
        const float * mask_row = (const float *) ((const char *) mask +
            iq1 * mask_nb1 + im2 * mask_nb2 + im3 * mask_nb3);
        for (int ic = kv_lo + tid; ic < kv_hi; ic += BLOCK_SIZE) {
            float mv = mask_row[ic];
            if (max_bias > 0.0f) mv *= slope;
            S[ic] += mv;
        }
        __syncthreads();
    }

    // Step 4: softmax (operates on full M — skipped positions are -INFINITY → SM=0)
    float local_max = -INFINITY;
    for (int ic = tid; ic < M; ic += BLOCK_SIZE) local_max = fmaxf(local_max, S[ic]);
    float max_val = block_reduce_max(local_max, red_buf);

    float local_sum = 0.0f;
    for (int ic = tid; ic < M; ic += BLOCK_SIZE) {
        float val = expf(S[ic] - max_val);
        SM_s[ic] = val;
        local_sum += val;
    }
    float sum_val = block_reduce_sum(local_sum, red_buf);

    float inv_sum = (sum_val > 0.0f) ? (1.0f / sum_val) : 0.0f;
    for (int ic = tid; ic < M; ic += BLOCK_SIZE) SM_s[ic] *= inv_sum;
    __syncthreads();

    // Step 5: gradSM = dO · V^T (F16 V, skip positions outside KV bounds)
    for (int im = tid; im < M; im += BLOCK_SIZE) {
        if (im >= kv_lo && im < kv_hi) {
            const half * v_row = (const half *) ((const char *) V + im * nbv1 + ik2 * nbv2 + ib * nbv3);
            S[im] = dot_h4<D>(dO_smem, v_row);
        } else {
            S[im] = 0.0f;
        }
    }
    __syncthreads();

    // Step 6: Di = dot(SM, gradSM) — only [kv_lo, kv_hi) has non-zero SM
    float local_dot = 0.0f;
    for (int im = kv_lo + tid; im < kv_hi; im += BLOCK_SIZE) local_dot += SM_s[im] * S[im];
    float dot_sm_gsm = block_reduce_sum(local_dot, red_buf);

    // Step 7: gradS = SM * (gradSM - Di) * scale
    for (int im = tid; im < M; im += BLOCK_SIZE) S[im] = SM_s[im] * (S[im] - dot_sm_gsm) * scale;
    __syncthreads();

    // Store gradS and SM to global temp buffers
    const int64_t buf_row = (int64_t)ib * n_heads * N + (int64_t)iq2 * N + iq1;
    for (int ic = tid; ic < M; ic += BLOCK_SIZE) {
        gradS_buf[(int64_t)ic * buf_stride_m + buf_row] = S[ic];
        SM_buf[(int64_t)ic * buf_stride_m + buf_row]    = SM_s[ic];
    }

    // Step 8: dQ (F16 K) — only accumulate for [kv_lo, kv_hi)
    {
        constexpr int n_groups = (BLOCK_SIZE > D) ? (BLOCK_SIZE / D) : 1;
        const int d_idx = (n_groups > 1) ? (tid % D) : tid;
        const int group = (n_groups > 1) ? (tid / D) : 0;

        if (d_idx < D) {
            float sum = 0.0f;
            for (int ic = kv_lo + group; ic < kv_hi; ic += n_groups) {
                const half * k_row = (const half *) ((const char *) K + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3);
                sum += S[ic] * __half2float(k_row[d_idx]);
            }
            if (n_groups > 1) {
                dQ_buf[group * D + d_idx] = sum;
            } else {
                float * gq = (float *) ((char *) grad_q + iq1 * nbgq1 + iq2 * nbgq2 + ik3 * nbgq3);
                gq[d_idx] += sum;
            }
        }
    }
    if constexpr (BLOCK_SIZE > D) {
        __syncthreads();
        constexpr int n_groups = BLOCK_SIZE / D;
        if (tid < D) {
            float total = 0.0f;
            #pragma unroll
            for (int g = 0; g < n_groups; g++) total += dQ_buf[g * D + tid];
            float * gq = (float *) ((char *) grad_q + iq1 * nbgq1 + iq2 * nbgq2 + ik3 * nbgq3);
            gq[tid] += total;
        }
    }
}

// =============================================================================
// Pass 2: KV-parallel — compute dK and dV from stored gradS/SM. No atomicAdd.
// Grid: (M * n_heads_kv * batch)
// Each block owns one (kv_pos, kv_head, batch) exclusively.
// Iterates over all Q-heads in GQA group × all Q-positions.
//
// v4: Branchless inner loop — always accumulate (zero gs/sm → zero contribution).
// Removes warp divergence, enables prefetch of Q/dO loads.
// Tiled Q-position loop with shared memory for gs/sm scalars to improve access.
// =============================================================================
template<int D, int BLOCK_SIZE>
static __global__ void flash_attn_back_pass2_kernel(
        const float * __restrict__ Q,
        const float * __restrict__ dO,
        const float * __restrict__ gradS_buf,
        const float * __restrict__ SM_buf,
        float * __restrict__ grad_k,
        float * __restrict__ grad_v,
        const int N, const int M, const int batch,
        const int n_heads, const int n_heads_kv,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbq3,
        const int64_t nbd1, const int64_t nbd2, const int64_t nbd3,
        const int64_t nbgk1, const int64_t nbgk2, const int64_t nbgk3,
        const int64_t nbgv2, const int64_t nbgv3,
        const int64_t buf_stride_m,
        const int * __restrict__ q_bounds) {

    static_assert(D % 4 == 0, "D must be a multiple of 4");

    const int linear_idx = blockIdx.x;
    const int ib  = linear_idx / (M * n_heads_kv);
    const int rem = linear_idx % (M * n_heads_kv);
    const int ik2 = rem / M;
    const int ic  = rem % M;
    const int tid = threadIdx.x;
    const int gqa_ratio = n_heads / n_heads_kv;
    const int first_qh = ik2 * gqa_ratio;

    // Load Q bounds for this KV position's tile
    int q_lo = 0, q_hi = N;
    if (q_bounds) {
        constexpr int Bc_back = 64;
        const int kv_tile = ic / Bc_back;
        const int n_kv_tiles = (M + Bc_back - 1) / Bc_back;
        q_lo = q_bounds[ib * n_kv_tiles * 2 + kv_tile * 2 + 0];
        q_hi = q_bounds[ib * n_kv_tiles * 2 + kv_tile * 2 + 1];
    }

    float * gk = (float *) ((char *) grad_k + ic * nbgk1 + ik2 * nbgk2 + ib * nbgk3);
    float * gv = (float *) ((char *) grad_v + ic * D * sizeof(float) + ik2 * nbgv2 + ib * nbgv3);

    // Base pointers into temp buffers for this KV position and batch
    const float * gradS_base = gradS_buf + (int64_t)ic * buf_stride_m + (int64_t)ib * n_heads * N;
    const float * SM_base    = SM_buf    + (int64_t)ic * buf_stride_m + (int64_t)ib * n_heads * N;

    // Each thread handles one d-value. For D=128, BLOCK_SIZE=256: threads 0..127 active.
    // Branchless: always accumulate. Zero gs/sm → zero contribution (free FMA).
    for (int d = tid; d < D; d += BLOCK_SIZE) {
        float dk_acc = 0.0f;
        float dv_acc = 0.0f;

        for (int gh = 0; gh < gqa_ratio; gh++) {
            const int ih = first_qh + gh;
            const float * gs_row = gradS_base + (int64_t)ih * N;
            const float * sm_row = SM_base    + (int64_t)ih * N;

            for (int iq1 = q_lo; iq1 < q_hi; iq1++) {
                const float gs = gs_row[iq1];
                const float sm = sm_row[iq1];
                const float * q_row  = (const float *) ((const char *) Q  + iq1 * nbq1 + ih * nbq2 + ib * nbq3);
                const float * do_row = (const float *) ((const char *) dO + ih  * nbd1 + iq1 * nbd2 + ib * nbd3);
                dk_acc += gs * q_row[d];
                dv_acc += sm * do_row[d];
            }
        }

        gk[d] = dk_acc;
        gv[d] = dv_acc;
    }
}

// =============================================================================
// Fallback: original single-pass kernel with atomicAdd (for non-templated D)
// =============================================================================
static __global__ void flash_attn_back_f32_kernel(
        const float * __restrict__ Q,
        const float * __restrict__ K,
        const float * __restrict__ V,
        const float * __restrict__ dO,
        const float * __restrict__ mask,
        float * __restrict__ grad_q,
        float * __restrict__ grad_k,
        float * __restrict__ grad_v,
        const int D, const int N, const int M,
        const int n_heads, const int n_heads_kv,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbq3,
        const int64_t nbk1, const int64_t nbk2, const int64_t nbk3,
        const int64_t nbv1, const int64_t nbv2, const int64_t nbv3,
        const int64_t nbd1, const int64_t nbd2, const int64_t nbd3,
        const int64_t mask_nb1, const int64_t mask_nb2, const int64_t mask_nb3,
        const int64_t mask_ne2, const int64_t mask_ne3,
        const int64_t nbgq1, const int64_t nbgq2, const int64_t nbgq3,
        const int64_t nbgk1, const int64_t nbgk2, const int64_t nbgk3,
        const int64_t nbgv2, const int64_t nbgv3,
        const float scale, const float max_bias, const float logit_softcap) {

    const int linear_idx = blockIdx.x;
    const int ib  = linear_idx / (N * n_heads);
    const int rem = linear_idx % (N * n_heads);
    const int iq2 = rem / N;
    const int iq1 = rem % N;
    const int ik2 = iq2 / (n_heads / n_heads_kv);
    const int ik3 = ib;
    const int iv2 = ik2;
    const int iv3 = ib;
    const int ih  = iq2;
    const int tid    = threadIdx.x;
    const int nwarps = blockDim.x / 32;

    extern __shared__ float smem[];
    float * S       = smem;
    float * SM      = smem + M;
    float * red_buf = smem + 2 * M;

    float slope = 1.0f;
    if (max_bias > 0.0f) {
        const uint32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_heads));
        const float m0 = powf(2.0f, -max_bias / (float) n_head_log2);
        const float m1 = powf(2.0f, -max_bias / 2.0f / (float) n_head_log2);
        const uint32_t h = (uint32_t) iq2;
        slope = (h < n_head_log2)
            ? powf(m0, (float)(h + 1))
            : powf(m1, (float)(2 * (h - n_head_log2) + 1));
    }

    const float * q_row  = (const float *) ((const char *) Q  + iq1 * nbq1 + iq2 * nbq2 + ik3 * nbq3);
    const float * do_row = (const float *) ((const char *) dO + ih  * nbd1 + iq1 * nbd2 + ib  * nbd3);

    for (int ic = tid; ic < M; ic += blockDim.x) {
        const float * k_row = (const float *) ((const char *) K + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3);
        float dot = 0.0f;
        for (int d = 0; d < D; d++) dot += q_row[d] * k_row[d];
        S[ic] = dot * scale;
    }
    __syncthreads();

    if (logit_softcap != 0.0f) {
        for (int ic = tid; ic < M; ic += blockDim.x)
            S[ic] = logit_softcap * tanhf(S[ic] / logit_softcap);
        __syncthreads();
    }

    if (mask) {
        const int im2 = iq2 % (int) mask_ne2;
        const int im3 = ik3 % (int) mask_ne3;
        const float * mask_row = (const float *) ((const char *) mask +
            iq1 * mask_nb1 + im2 * mask_nb2 + im3 * mask_nb3);
        for (int ic = tid; ic < M; ic += blockDim.x) {
            float mv = mask_row[ic];
            if (max_bias > 0.0f) mv *= slope;
            S[ic] += mv;
        }
        __syncthreads();
    }

    float local_max = -INFINITY;
    for (int ic = tid; ic < M; ic += blockDim.x) local_max = fmaxf(local_max, S[ic]);
    float max_val = block_reduce_max(local_max, red_buf);

    float local_sum = 0.0f;
    for (int ic = tid; ic < M; ic += blockDim.x) {
        float val = expf(S[ic] - max_val);
        SM[ic] = val; local_sum += val;
    }
    float sum_val = block_reduce_sum(local_sum, red_buf);

    float inv_sum = (sum_val > 0.0f) ? (1.0f / sum_val) : 0.0f;
    for (int ic = tid; ic < M; ic += blockDim.x) SM[ic] *= inv_sum;
    __syncthreads();

    for (int im = tid; im < M; im += blockDim.x) {
        const float * v_row = (const float *) ((const char *) V + im * nbv1 + iv2 * nbv2 + iv3 * nbv3);
        float dot = 0.0f;
        for (int d = 0; d < D; d++) dot += do_row[d] * v_row[d];
        S[im] = dot;
    }
    __syncthreads();

    float local_dot = 0.0f;
    for (int im = tid; im < M; im += blockDim.x) local_dot += SM[im] * S[im];
    float dot_sm_gsm = block_reduce_sum(local_dot, red_buf);

    for (int im = tid; im < M; im += blockDim.x) S[im] = SM[im] * (S[im] - dot_sm_gsm) * scale;
    __syncthreads();

    float * gq = (float *) ((char *) grad_q + iq1 * nbgq1 + iq2 * nbgq2 + ik3 * nbgq3);
    for (int d = tid; d < D; d += blockDim.x) {
        float sum = 0.0f;
        for (int ic = 0; ic < M; ic++) {
            if (S[ic] != 0.0f) {
                const float * k_row = (const float *) ((const char *) K + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3);
                sum += S[ic] * k_row[d];
            }
        }
        gq[d] += sum;
    }
    __syncthreads();

    for (int ic = tid; ic < M; ic += blockDim.x) {
        float gs = S[ic];
        if (gs != 0.0f) {
            float * gk = (float *) ((char *) grad_k + ic * nbgk1 + ik2 * nbgk2 + ik3 * nbgk3);
            for (int d = 0; d < D; d++) atomicAdd(&gk[d], gs * q_row[d]);
        }
    }
    __syncthreads();

    for (int im = tid; im < M; im += blockDim.x) {
        float sm_val = SM[im];
        if (sm_val != 0.0f) {
            float * gv = (float *) ((char *) grad_v + im * D * sizeof(float) + iv2 * nbgv2 + iv3 * nbgv3);
            for (int d = 0; d < D; d++) atomicAdd(&gv[d], do_row[d] * sm_val);
        }
    }
}

// =============================================================================
// Tile-skipping bound computation kernels for block-diagonal attention masks
// =============================================================================

// max |dO| over all elements, as the bit pattern of a non-negative float (so integer atomicMax orders correctly).
// Grid: any, block: 256; one grid-stride pass over the n_rows = n_heads * N * batch rows of D floats.
static __global__ void fattn_back_dO_amax(
        const float * __restrict__ dO, int * __restrict__ amax_bits,
        const int D, const int n_heads, const int N, const int batch,
        const int64_t nbd1, const int64_t nbd2, const int64_t nbd3) {
    float m = 0.0f;
    const int64_t n_rows = (int64_t) n_heads * N * batch;
    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const int h = (int)(row % n_heads);
        const int n = (int)((row / n_heads) % N);
        const int b = (int)(row / ((int64_t) n_heads * N));
        const float * p = (const float *)((const char *) dO + h * nbd1 + n * nbd2 + b * nbd3);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float v = fabsf(p[d]);
            m = isfinite(v) ? fmaxf(m, v) : m;
        }
    }
    if (m > 0.0f) {
        atomicMax(amax_bits, __float_as_int(m));
    }
}

// Compute KV bounds per Q-tile by scanning mask rows.
// For each Q-tile, finds the tile-aligned KV range [kv_min, kv_max) where mask is non-inf.
// Uses binary search (O(log M) per row) instead of linear scan (O(M)), exploiting the
// contiguous non-inf structure of block-diagonal and causal masks.
// Grid: (n_q_tiles, batch), Block: (Br)
static __global__ void fattn_back_compute_kv_bounds(
        const float * __restrict__ mask,
        int * __restrict__ kv_bounds,
        const int N, const int M,
        const int Br, const int Bc,
        const int64_t mask_nb1, const int64_t mask_nb2, const int64_t mask_nb3,
        const int64_t mask_ne2, const int64_t mask_ne3) {
    const int q_tile  = blockIdx.x;
    const int ib      = blockIdx.y;
    const int tid     = threadIdx.x;
    const int q_start = q_tile * Br;
    const int q_count = min(Br, N - q_start);
    const int n_q_tiles = (N + Br - 1) / Br;

    const int im3 = ib % (int)mask_ne3;

    __shared__ int kv_min_s, kv_max_s;
    if (tid == 0) {
        kv_min_s = M;
        kv_max_s = 0;
    }
    __syncthreads();

    // Each thread handles one Q row in the tile.
    // For block-diagonal/causal masks, the diagonal position (q, q) is always non-inf.
    // We use this as a pivot to binary search left/right for the non-inf boundaries.
    // This gives O(log M) per row instead of O(M) linear scan.
    for (int qi = tid; qi < q_count; qi += blockDim.x) {
        const float * mask_row = (const float *)((const char *)mask +
            (q_start + qi) * mask_nb1 + 0 * mask_nb2 + im3 * mask_nb3);

        const int diag = min(q_start + qi, M - 1);

        if (diag < M && !isinf(mask_row[diag])) {
            // Binary search [0, diag] for leftmost non-inf.
            // The subsequence is partitioned: [inf, inf, ..., non-inf, ..., non-inf(diag)]
            int lo = 0, hi = diag;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (isinf(mask_row[mid])) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            atomicMin(&kv_min_s, lo);

            // Binary search [diag, M-1] for rightmost non-inf.
            // The subsequence is partitioned: [non-inf(diag), ..., non-inf, inf, ..., inf]
            lo = diag; hi = M - 1;
            while (lo < hi) {
                const int mid = lo + (hi - lo + 1) / 2;
                if (isinf(mask_row[mid])) {
                    hi = mid - 1;
                } else {
                    lo = mid;
                }
            }
            atomicMax(&kv_max_s, lo + 1);
        }
        // If diagonal is inf, the row is fully masked — skip
    }
    __syncthreads();

    if (tid == 0) {
        int aligned_min, aligned_max;
        if (kv_min_s >= M) {
            aligned_min = 0;
            aligned_max = 0;
        } else {
            aligned_min = (kv_min_s / Bc) * Bc;
            aligned_max = min(((kv_max_s + Bc - 1) / Bc) * Bc, M);
        }
        kv_bounds[ib * n_q_tiles * 2 + q_tile * 2 + 0] = aligned_min;
        kv_bounds[ib * n_q_tiles * 2 + q_tile * 2 + 1] = aligned_max;
    }

    GGML_UNUSED(mask_ne2);
}

// Derive Q bounds per KV-tile from kv_bounds for backward tile-skipping.
// For each KV-tile, finds the Q range where KV bounds overlap this tile.
// Grid: (n_kv_tiles, batch), Block: (32)
static __global__ void fattn_back_compute_q_bounds(
        const int * __restrict__ kv_bounds,
        int * __restrict__ q_bounds,
        const int n_q_tiles, const int n_kv_tiles,
        const int Br, const int Bc,
        const int N, const int M) {
    const int kv_tile = blockIdx.x;
    const int ib      = blockIdx.y;
    const int tid     = threadIdx.x;

    const int kv_start = kv_tile * Bc;
    const int kv_end   = min(kv_start + Bc, M);

    __shared__ int q_min_s, q_max_s;
    if (tid == 0) {
        q_min_s = N;
        q_max_s = 0;
    }
    __syncthreads();

    // Each thread checks some Q-tiles for overlap
    for (int qt = tid; qt < n_q_tiles; qt += blockDim.x) {
        const int qt_kv_min = kv_bounds[ib * n_q_tiles * 2 + qt * 2 + 0];
        const int qt_kv_max = kv_bounds[ib * n_q_tiles * 2 + qt * 2 + 1];

        // Check overlap: Q-tile's KV range [qt_kv_min, qt_kv_max) overlaps [kv_start, kv_end)?
        if (qt_kv_min < kv_end && qt_kv_max > kv_start) {
            const int qt_q_start = qt * Br;
            const int qt_q_end   = min(qt * Br + Br, N);
            atomicMin(&q_min_s, qt_q_start);
            atomicMax(&q_max_s, qt_q_end);
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (q_min_s >= N) {
            q_bounds[ib * n_kv_tiles * 2 + kv_tile * 2 + 0] = 0;
            q_bounds[ib * n_kv_tiles * 2 + kv_tile * 2 + 1] = 0;
        } else {
            q_bounds[ib * n_kv_tiles * 2 + kv_tile * 2 + 0] = q_min_s;
            q_bounds[ib * n_kv_tiles * 2 + kv_tile * 2 + 1] = q_max_s;
        }
    }
}

// =============================================================================
// Host dispatch
// =============================================================================
void ggml_cuda_flash_attn_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * d    = dst->src[3];
    const ggml_tensor * mask = dst->src[4];
    const ggml_tensor * O    = dst->src[5]; // forward output for Di precompute (may be NULL)

    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);
    GGML_ASSERT(v->type == GGML_TYPE_F32 || v->type == GGML_TYPE_F16);
    GGML_ASSERT(d->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_ASSERT(k->type == v->type && "K and V must have the same type for flash_attn_back");
    const bool kv_f16 = (k->type == GGML_TYPE_F16);

    const int64_t D          = q->ne[0];
    const int64_t N          = q->ne[1];
    const int64_t M          = k->ne[1];
    const int64_t n_heads    = q->ne[2];
    const int64_t n_heads_kv = k->ne[2];
    const int64_t batch      = q->ne[3];

    float scale, max_bias, logit_softcap;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    const int64_t elem_q = ggml_nelements(q);
    const int64_t elem_k = ggml_nelements(k);
    const size_t tsize   = sizeof(float);
    const size_t offs_k  = GGML_PAD(elem_q * tsize, GGML_MEM_ALIGN);
    const size_t offs_v  = offs_k + GGML_PAD(elem_k * tsize, GGML_MEM_ALIGN);

    float * grad_q_ptr = (float *) ((char *) dst->data);
    float * grad_k_ptr = (float *) ((char *) dst->data + offs_k);
    float * grad_v_ptr = (float *) ((char *) dst->data + offs_v);

    const size_t total_bytes = ggml_nbytes(dst);
    cudaStream_t stream = ctx.stream();
    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, total_bytes, stream));

    const int64_t nbgq1 = tsize * D;
    const int64_t nbgq2 = tsize * D * N;
    const int64_t nbgq3 = tsize * D * N * n_heads;
    const int64_t nbgk1 = tsize * D;
    const int64_t nbgk2 = tsize * D * M;
    const int64_t nbgk3 = tsize * D * M * n_heads_kv;
    const int64_t nbgv2 = tsize * D * M;
    const int64_t nbgv3 = tsize * D * M * n_heads_kv;

    int64_t m_nb1 = 0, m_nb2 = 0, m_nb3 = 0, m_ne2 = 1, m_ne3 = 1;
    const float * mask_data = nullptr;
    if (mask) {
        GGML_ASSERT(mask->type == GGML_TYPE_F32);
        mask_data = (const float *) mask->data;
        m_nb1 = mask->nb[1]; m_nb2 = mask->nb[2]; m_nb3 = mask->nb[3];
        m_ne2 = mask->ne[2]; m_ne3 = mask->ne[3];
    }

    // Forward output O for Di = rowsum(dO * O) precomputation.
    // Shape: [D, n_heads, N, batch] (permute(0,2,1,3) from forward FA).
    const float * O_data = nullptr;
    int64_t O_nb1 = 0, O_nb2 = 0, O_nb3 = 0;
    if (O) {
        GGML_ASSERT(O->type == GGML_TYPE_F32);
        O_data = (const float *) O->data;
        O_nb1 = O->nb[1]; // stride between heads
        O_nb2 = O->nb[2]; // stride between positions
        O_nb3 = O->nb[3]; // stride between batches
    }

    // LSE from forward FA for direct P = exp(S - LSE) computation (Phase 2B).
    const ggml_tensor * lse_tensor = dst->src[6]; // may be NULL
    const float * lse_data = nullptr;
    if (lse_tensor) {
        GGML_ASSERT(lse_tensor->type == GGML_TYPE_F32);
        lse_data = (const float *) lse_tensor->data;
    }

    const int block_size = 256;
    const int nwarps     = block_size / 32;
    const bool use_opt = (D % 4 == 0) && (D == 64 || D == 80 || D == 96 || D == 128 || D == 168 || D == 256);

    // Compute tile bounds from the mask for block-diagonal tile-skipping.
    // KV bounds (per Q-tile): valid KV range [kv_min, kv_max) for each Q-tile.
    // Q bounds (per KV-tile): valid Q range [q_min, q_max) for each KV-tile.
    // Tile size Bc=Br=64 for MMA backward.
    constexpr int Bc_back = 64;
    constexpr int Br_back = 64;
    const int n_q_tiles  = (int)((N + Br_back - 1) / Br_back);
    const int n_kv_tiles = (int)((M + Bc_back - 1) / Bc_back);

    ggml_cuda_pool_alloc<int> kv_bounds_alloc(ctx.pool());
    ggml_cuda_pool_alloc<int> q_bounds_alloc(ctx.pool());
    int * kv_bounds_ptr = nullptr;
    int * q_bounds_ptr  = nullptr;

    if (mask && N >= 128) {
        const int kv_bounds_count = (int)(batch * n_q_tiles * 2);
        const int q_bounds_count  = (int)(batch * n_kv_tiles * 2);

        kv_bounds_alloc.alloc(kv_bounds_count);
        q_bounds_alloc.alloc(q_bounds_count);

        // Kernel 1: Compute KV bounds per Q-tile by scanning mask rows
        {
            const dim3 grid(n_q_tiles, (int)batch);
            const dim3 block(Br_back); // One thread per Q row in the tile
            fattn_back_compute_kv_bounds<<<grid, block, 0, stream>>>(
                mask_data, kv_bounds_alloc.get(), (int)N, (int)M, Br_back, Bc_back,
                m_nb1, m_nb2, m_nb3, m_ne2, m_ne3);
            CUDA_CHECK(cudaGetLastError());
        }

        // Kernel 2: Derive Q bounds per KV-tile from the kv_bounds
        {
            const dim3 grid(n_kv_tiles, (int)batch);
            const dim3 block(32); // n_q_tiles is small, 32 threads is enough
            fattn_back_compute_q_bounds<<<grid, block, 0, stream>>>(
                kv_bounds_alloc.get(), q_bounds_alloc.get(),
                n_q_tiles, n_kv_tiles, Br_back, Bc_back, (int)N, (int)M);
            CUDA_CHECK(cudaGetLastError());
        }

        kv_bounds_ptr = kv_bounds_alloc.get();
        q_bounds_ptr  = q_bounds_alloc.get();
    }

    // cuBLAS attention backward path (opt-in during development).
    // Uses explicit S/P matrices with cuBLAS GEMMs instead of fused FA kernels.
    // Enable with: GGML_FATTN_BACK_CUBLAS=1
    static const bool use_cublas = (getenv("GGML_FATTN_BACK_CUBLAS") != nullptr);

    if (use_cublas && use_opt) {
        // Benchmark timing (reuse existing bench infrastructure)
        static const bool do_bench_cublas = (getenv("GGML_FATTN_BACK_BENCH") != nullptr);
        cudaEvent_t bench_start_c, bench_stop_c;
        if (do_bench_cublas) {
            CUDA_CHECK(cudaEventCreate(&bench_start_c));
            CUDA_CHECK(cudaEventCreate(&bench_stop_c));
            CUDA_CHECK(cudaEventRecord(bench_start_c, stream));
        }

        if (kv_bounds_ptr) {
            fattn_back_cublas_packed(ctx,
                (const float *) q->data, k->data, v->data, (const float *) d->data,
                mask_data,
                grad_q_ptr, grad_k_ptr, grad_v_ptr,
                (int)D, (int)N, (int)M, (int)n_heads, (int)n_heads_kv, (int)batch,
                q->nb[1], q->nb[2], q->nb[3],
                k->nb[1], k->nb[2], k->nb[3],
                v->nb[1], v->nb[2], v->nb[3],
                d->nb[1], d->nb[2], d->nb[3],
                m_nb1, m_nb2, m_nb3, m_ne2, m_ne3,
                nbgq2, nbgq3,
                nbgk2, nbgk3,
                nbgv2, nbgv3,
                scale, max_bias, logit_softcap, kv_f16,
                kv_bounds_ptr, n_q_tiles, Br_back);
        } else {
            fattn_back_cublas(ctx,
                (const float *) q->data, k->data, v->data, (const float *) d->data,
                mask_data,
                grad_q_ptr, grad_k_ptr, grad_v_ptr,
                (int)D, (int)N, (int)M, (int)n_heads, (int)n_heads_kv, (int)batch,
                q->nb[1], q->nb[2], q->nb[3],
                k->nb[1], k->nb[2], k->nb[3],
                v->nb[1], v->nb[2], v->nb[3],
                d->nb[1], d->nb[2], d->nb[3],
                m_nb1, m_nb2, m_nb3, m_ne2, m_ne3,
                nbgq2, nbgq3,
                nbgk2, nbgk3,
                nbgv2, nbgv3,
                scale, max_bias, logit_softcap, kv_f16);
        }

        if (do_bench_cublas) {
            CUDA_CHECK(cudaEventRecord(bench_stop_c, stream));
            CUDA_CHECK(cudaEventSynchronize(bench_stop_c));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, bench_start_c, bench_stop_c));
            fprintf(stderr, "[FATTN_BACK_BENCH] cuBLAS path: D=%lld N=%lld M=%lld nh=%lld nhkv=%lld batch=%lld => %.3f ms\n",
                    (long long)D, (long long)N, (long long)M, (long long)n_heads, (long long)n_heads_kv, (long long)batch, ms);
            CUDA_CHECK(cudaEventDestroy(bench_start_c));
            CUDA_CHECK(cudaEventDestroy(bench_stop_c));
        }
        return;
    }

    // Benchmark timing support (controlled by env var GGML_FATTN_BACK_BENCH)
    static const bool do_bench  = (getenv("GGML_FATTN_BACK_BENCH") != nullptr);
    // Force scalar path even when MMA is available (for A/B comparison)
    static const bool no_mma    = (getenv("GGML_FATTN_BACK_NO_MMA") != nullptr);
    cudaEvent_t bench_start, bench_stop;
    if (do_bench) {
        CUDA_CHECK(cudaEventCreate(&bench_start));
        CUDA_CHECK(cudaEventCreate(&bench_stop));
    }

    if (use_opt) {
        // MMA tensor core path (Turing+, SM >= 75) for D <= 128.
        // Single-pass fused kernel: dQ + dK/dV via atomicAdd (no temp buffers).
        // ~84KB shmem at D=128, fits Ampere (100KB) and Blackwell (228KB).
        // D=256 falls through to scalar path (148KB exceeds Ampere limit).
        {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (turing_mma_available(cc) && D <= 128 && !no_mma) {
            if (do_bench) { CUDA_CHECK(cudaEventRecord(bench_start, stream)); }
            const dim3 block_dim_mma(WARP_SIZE, 8); // 256 threads = 8 warps x 32

            // FP8 (E4M3, no scaling) is OPT-IN for the backward pass: E4M3 has 3 mantissa bits and flushes
            // everything below 2^-9 to zero, which is not acceptable for gradients (dO is routinely 1e-4..1e-6),
            // and on sm120 it produced ~100 % gradient error against the reference (test-fattn-back-gpu).
            static const bool want_fp8 = (getenv("GGML_FATTN_BACK_FP8") != nullptr) && (getenv("GGML_FATTN_NO_FP8") == nullptr);
            const bool use_fp8 = fp8_mma_available(cc) && want_fp8;

            // Fused single-pass MMA (dQ + dK + dV)
            {
                const int grid1 = (int)((N + 63) / 64) * (int)n_heads * (int)batch;

                ggml_cuda_pool_alloc<int> amax_alloc(ctx.pool(), 1);
                CUDA_CHECK(cudaMemsetAsync(amax_alloc.get(), 0, sizeof(int), stream));
                fattn_back_dO_amax<<<(int) std::min<int64_t>(n_heads * N * batch, 1024), 256, 0, stream>>>(
                    (const float *) d->data, amax_alloc.get(), (int) D, (int) n_heads, (int) N, (int) batch,
                    d->nb[1], d->nb[2], d->nb[3]);
                CUDA_CHECK(cudaGetLastError());

                #define LAUNCH_MMA(D_VAL, FP8) do { \
                    constexpr size_t shmem1 = fattn_back_mma_layout<D_VAL>::pass1_shmem; \
                    if (shmem1 > 48*1024) { \
                        CUDA_CHECK(cudaFuncSetAttribute( \
                            (const void*)(flash_attn_back_mma_pass1_kernel<D_VAL, 256, FP8>), \
                            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem1)); \
                    } \
                    flash_attn_back_mma_pass1_kernel<D_VAL, 256, FP8><<<grid1, block_dim_mma, shmem1, stream>>>( \
                        (const float *) q->data, (const float *) d->data, \
                        (const void *) k->data, (const void *) v->data, mask_data, \
                        grad_q_ptr, grad_k_ptr, grad_v_ptr, \
                        (int)N, (int)M, (int)n_heads, (int)n_heads_kv, kv_f16, \
                        q->nb[1], q->nb[2], q->nb[3], k->nb[1], k->nb[2], k->nb[3], \
                        v->nb[1], v->nb[2], v->nb[3], d->nb[1], d->nb[2], d->nb[3], \
                        m_nb1, m_nb2, m_nb3, m_ne2, m_ne3, \
                        nbgq1, nbgq2, nbgq3, \
                        nbgk1, nbgk2, nbgk3, nbgv2, nbgv3, \
                        scale, max_bias, logit_softcap, \
                        kv_bounds_ptr, \
                        O_data, O_nb1, O_nb2, O_nb3, \
                        lse_data, amax_alloc.get()); \
                } while(0)

                #define LAUNCH_MMA_FP8(D_VAL) do { \
                    if (use_fp8) { LAUNCH_MMA(D_VAL, true); } \
                    else         { LAUNCH_MMA(D_VAL, false); } \
                } while(0)

                switch (D) {
                    case  64: LAUNCH_MMA_FP8(64);  break;
                    case  80: LAUNCH_MMA_FP8(80);  break;
                    case  96: LAUNCH_MMA_FP8(96);  break;
                    case 128: LAUNCH_MMA_FP8(128); break;
                    default: GGML_ABORT("unreachable");
                }
                #undef LAUNCH_MMA_FP8
                #undef LAUNCH_MMA
            }

            if (do_bench) {
                CUDA_CHECK(cudaEventRecord(bench_stop, stream));
                CUDA_CHECK(cudaEventSynchronize(bench_stop));
                float ms = 0;
                CUDA_CHECK(cudaEventElapsedTime(&ms, bench_start, bench_stop));
                fprintf(stderr, "[FATTN_BACK_BENCH] MMA path: D=%lld N=%lld M=%lld nh=%lld nhkv=%lld batch=%lld kv_f16=%d => %.3f ms\n",
                        (long long)D, (long long)N, (long long)M, (long long)n_heads, (long long)n_heads_kv, (long long)batch, (int)kv_f16, ms);
                CUDA_CHECK(cudaEventDestroy(bench_start));
                CUDA_CHECK(cudaEventDestroy(bench_stop));
            }

            return;
            }
        }

        // Scalar fallback path (D=256 or no MMA) — still uses two passes with temp buffers
        const int64_t buf_count    = M * N * n_heads * batch;
        const int64_t buf_stride_m = N * n_heads * batch;

        ggml_cuda_pool_alloc<float> gradS_alloc(ctx.pool(), buf_count);
        ggml_cuda_pool_alloc<float> SM_alloc(ctx.pool(), buf_count);

        if (do_bench) { CUDA_CHECK(cudaEventRecord(bench_start, stream)); }

        // Pass 1: Q-parallel (dQ + store intermediates)
        {
            const int grid1 = N * n_heads * batch;
            // Round Q_smem base up to 4 floats (16 bytes) for float4 alignment.
            const int    q_smem_off_host = ((int)(2 * M) + nwarps + 3) & ~3;
            // The kernel writes dQ_buf[tid % D + (tid / D) * D] == dQ_buf[tid]
            // for every thread, so the buffer must cover block_size entries;
            // the zeroing loop below also touches 2*D entries.
            const size_t dq_buf_elems = std::max((size_t) 2 * D, (size_t) block_size);
            const size_t shmem1       = (q_smem_off_host + 2 * D + dq_buf_elems) * sizeof(float);

            if (kv_f16) {
                // F16 K/V path — separate kernel to avoid regressing F32 codegen
                #define LAUNCH_P1_F16(D_VAL) \
                    if (shmem1 > 48*1024) { \
                        CUDA_CHECK(cudaFuncSetAttribute((const void *)(flash_attn_back_pass1_f16kv_kernel<D_VAL, 256>), \
                            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shmem1)); \
                    } \
                    flash_attn_back_pass1_f16kv_kernel<D_VAL, 256><<<grid1, block_size, shmem1, stream>>>( \
                        (const float *) q->data, (const half *) k->data, \
                        (const half *) v->data, (const float *) d->data, mask_data, \
                        grad_q_ptr, gradS_alloc.get(), SM_alloc.get(), \
                        (int)N, (int)M, (int)n_heads, (int)n_heads_kv, \
                        q->nb[1], q->nb[2], q->nb[3], k->nb[1], k->nb[2], k->nb[3], \
                        v->nb[1], v->nb[2], v->nb[3], d->nb[1], d->nb[2], d->nb[3], \
                        m_nb1, m_nb2, m_nb3, m_ne2, m_ne3, \
                        nbgq1, nbgq2, nbgq3, \
                        scale, max_bias, logit_softcap, buf_stride_m, \
                        kv_bounds_ptr)

                switch (D) {
                    case  64: LAUNCH_P1_F16(64);  break;
                    case  80: LAUNCH_P1_F16(80);  break;
                    case  96: LAUNCH_P1_F16(96);  break;
                    case 128: LAUNCH_P1_F16(128); break;
                    case 168: LAUNCH_P1_F16(168); break;
                    case 256: LAUNCH_P1_F16(256); break;
                    default: GGML_ABORT("unreachable");
                }
                #undef LAUNCH_P1_F16
            } else {
                // Original F32 K/V path — kept exactly as-is
                #define LAUNCH_P1(D_VAL) \
                    if (shmem1 > 48*1024) { \
                        CUDA_CHECK(cudaFuncSetAttribute((const void *)(flash_attn_back_pass1_kernel<D_VAL, 256>), \
                            cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shmem1)); \
                    } \
                    flash_attn_back_pass1_kernel<D_VAL, 256><<<grid1, block_size, shmem1, stream>>>( \
                        (const float *) q->data, (const float *) k->data, \
                        (const float *) v->data, (const float *) d->data, mask_data, \
                        grad_q_ptr, gradS_alloc.get(), SM_alloc.get(), \
                        (int)N, (int)M, (int)n_heads, (int)n_heads_kv, \
                        q->nb[1], q->nb[2], q->nb[3], k->nb[1], k->nb[2], k->nb[3], \
                        v->nb[1], v->nb[2], v->nb[3], d->nb[1], d->nb[2], d->nb[3], \
                        m_nb1, m_nb2, m_nb3, m_ne2, m_ne3, \
                        nbgq1, nbgq2, nbgq3, \
                        scale, max_bias, logit_softcap, buf_stride_m, \
                        kv_bounds_ptr)

                switch (D) {
                    case  64: LAUNCH_P1(64);  break;
                    case  80: LAUNCH_P1(80);  break;
                    case  96: LAUNCH_P1(96);  break;
                    case 128: LAUNCH_P1(128); break;
                    case 168: LAUNCH_P1(168); break;
                    case 256: LAUNCH_P1(256); break;
                    default: GGML_ABORT("unreachable");
                }
                #undef LAUNCH_P1
            }
        }

        // Pass 2: KV-parallel (dK + dV, branchless, no atomicAdd)
        {
            const int grid2 = M * n_heads_kv * batch;

            #define LAUNCH_P2(D_VAL) \
                flash_attn_back_pass2_kernel<D_VAL, 256><<<grid2, block_size, 0, stream>>>( \
                    (const float *) q->data, (const float *) d->data, \
                    gradS_alloc.get(), SM_alloc.get(), \
                    grad_k_ptr, grad_v_ptr, \
                    (int)N, (int)M, (int)batch, (int)n_heads, (int)n_heads_kv, \
                    q->nb[1], q->nb[2], q->nb[3], d->nb[1], d->nb[2], d->nb[3], \
                    nbgk1, nbgk2, nbgk3, nbgv2, nbgv3, buf_stride_m, \
                    q_bounds_ptr)

            switch (D) {
                case  64: LAUNCH_P2(64);  break;
                case  80: LAUNCH_P2(80);  break;
                case  96: LAUNCH_P2(96);  break;
                case 128: LAUNCH_P2(128); break;
                case 168: LAUNCH_P2(168); break;
                case 256: LAUNCH_P2(256); break;
                default: GGML_ABORT("unreachable");
            }
            #undef LAUNCH_P2
        }
        if (do_bench) {
            CUDA_CHECK(cudaEventRecord(bench_stop, stream));
            CUDA_CHECK(cudaEventSynchronize(bench_stop));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, bench_start, bench_stop));
            fprintf(stderr, "[FATTN_BACK_BENCH] scalar opt path: D=%lld N=%lld M=%lld nh=%lld nhkv=%lld batch=%lld kv_f16=%d => %.3f ms\n",
                    (long long)D, (long long)N, (long long)M, (long long)n_heads, (long long)n_heads_kv, (long long)batch, (int)kv_f16, ms);
            CUDA_CHECK(cudaEventDestroy(bench_start));
            CUDA_CHECK(cudaEventDestroy(bench_stop));
        }
    } else {
        GGML_ASSERT(!kv_f16 && "F16 K/V requires optimized path (D must be 64/80/96/128/256)");
        if (do_bench) { CUDA_CHECK(cudaEventRecord(bench_start, stream)); }
        const int grid_size = N * n_heads * batch;
        const size_t shmem = (2 * M + nwarps) * sizeof(float);

        flash_attn_back_f32_kernel<<<grid_size, block_size, shmem, stream>>>(
            (const float *) q->data, (const float *) k->data,
            (const float *) v->data, (const float *) d->data, mask_data,
            grad_q_ptr, grad_k_ptr, grad_v_ptr,
            (int)D, (int)N, (int)M, (int)n_heads, (int)n_heads_kv,
            q->nb[1], q->nb[2], q->nb[3], k->nb[1], k->nb[2], k->nb[3],
            v->nb[1], v->nb[2], v->nb[3], d->nb[1], d->nb[2], d->nb[3],
            m_nb1, m_nb2, m_nb3, m_ne2, m_ne3,
            nbgq1, nbgq2, nbgq3, nbgk1, nbgk2, nbgk3, nbgv2, nbgv3,
            scale, max_bias, logit_softcap);
        if (do_bench) {
            CUDA_CHECK(cudaEventRecord(bench_stop, stream));
            CUDA_CHECK(cudaEventSynchronize(bench_stop));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, bench_start, bench_stop));
            fprintf(stderr, "[FATTN_BACK_BENCH] fallback f32 path: D=%lld N=%lld M=%lld nh=%lld nhkv=%lld batch=%lld => %.3f ms\n",
                    (long long)D, (long long)N, (long long)M, (long long)n_heads, (long long)n_heads_kv, (long long)batch, ms);
            CUDA_CHECK(cudaEventDestroy(bench_start));
            CUDA_CHECK(cudaEventDestroy(bench_stop));
        }
    }
}
