#include "mmvq-pq4_2.cuh"
#include "common.cuh"
#include "vecdotq.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "common-float.cuh"
#include "convert.cuh"
#include "common-arch.cuh"
#include "common-fastdiv.cuh"
#include "mma.cuh"
#include "cp-async.cuh"
#include "unary.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#define PQ4_2_WARP_ROWS     4
#define PQ4_2_ROWS_PER_WARP 2
#define PQ4_2_BLOCK_ROWS    (PQ4_2_WARP_ROWS * PQ4_2_ROWS_PER_WARP)

// 128-byte pre-scaled Octo-16 INT8 Gaussian Lloyd-Max magnitude table (all entries >= 1 for carry-free SWAR neg).
__constant__ uint32_t c_pq4_2_mag_lut_u32[16][2] = {
    { 0x03020101u, 0x08060504u }, // sc= 0 ( 2/32)
    { 0x08060301u, 0x17120E0Bu }, // sc= 1 ( 6/32)
    { 0x0C080502u, 0x231A1510u }, // sc= 2 ( 9/32)
    { 0x100B0702u, 0x2F231B15u }, // sc= 3 (12/32)
    { 0x130D0803u, 0x36292019u }, // sc= 4 (14/32)
    { 0x160F0903u, 0x3E2F251Du }, // sc= 5 (16/32)
    { 0x17100A03u, 0x4232271Eu }, // sc= 6 (17/32)
    { 0x18110A03u, 0x46352920u }, // sc= 7 (18/32)
    { 0x1A120B04u, 0x4A382B22u }, // sc= 8 (19/32)
    { 0x1B130B04u, 0x4E3B2E24u }, // sc= 9 (20/32)
    { 0x1E150C04u, 0x55413227u }, // sc=10 (22/32)
    { 0x20170E05u, 0x5D47372Bu }, // sc=11 (24/32)
    { 0x23180F05u, 0x654C3B2Eu }, // sc=12 (26/32)
    { 0x261A1005u, 0x6D524032u }, // sc=13 (28/32)
    { 0x281C1106u, 0x74584435u }, // sc=14 (30/32)
    { 0x2B1E1206u, 0x7C5E4939u }, // sc=15 (32/32)
};

// 16-byte aligned 128-element Rademacher-Hadamard INT8 activation block (zero neg8q overhead).
struct alignas(16) block_q8_pq128_r {
    int8_t qs[128];
    float  d;
    float  pad[3];
};
static_assert(sizeof(block_q8_pq128_r) == 144, "block_q8_pq128_r must be 144 bytes");

// Load the 128-byte LUT into shared memory as 16 uint2s (each entry spans 2 disjoint SMEM banks => 0 bank conflicts).
static __device__ __forceinline__ void pq4_2_load_lut_smem(uint2 * __restrict__ s_lut, const int tid) {
    if (tid < 16) {
        s_lut[tid] = make_uint2(c_pq4_2_mag_lut_u32[tid][0], c_pq4_2_mag_lut_u32[tid][1]);
    }
}

// Carry-free SWAR sign-magnitude unpack: 4 nibbles -> 4 signed int8 weights in [-124..124].
static __device__ __forceinline__ int pq4_2_unpack_lo(const uint32_t w, const uint2 lut) {
    const uint32_t idx = w & 0x07070707u;
#if !defined(GGML_USE_HIP)
    const uint32_t t   = idx | (idx >> 4);
    const uint32_t sel = __byte_perm(t, 0u, 0x4420u);
    const uint32_t mag = __byte_perm(lut.x, lut.y, sel);
#else
    const uint32_t b0  = ((idx & 0x04u) ? lut.y : lut.x) >> ((idx & 0x03u) << 3);
    const uint32_t i1  = (idx >> 8) & 0x07u;
    const uint32_t b1  = ((i1 & 0x04u) ? lut.y : lut.x) >> ((i1 & 0x03u) << 3);
    const uint32_t i2  = (idx >> 16) & 0x07u;
    const uint32_t b2  = ((i2 & 0x04u) ? lut.y : lut.x) >> ((i2 & 0x03u) << 3);
    const uint32_t i3  = (idx >> 24) & 0x07u;
    const uint32_t b3  = ((i3 & 0x04u) ? lut.y : lut.x) >> ((i3 & 0x03u) << 3);
    const uint32_t mag = (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
#endif
    const uint32_t sgn = (w >> 3) & 0x01010101u;
    const uint32_t msk = sgn * 0xFFu;
    return (int)((mag ^ msk) + sgn);
}

static __device__ __forceinline__ int pq4_2_unpack_hi(const uint32_t w, const uint2 lut) {
    const uint32_t idx = (w >> 4) & 0x07070707u;
#if !defined(GGML_USE_HIP)
    const uint32_t t   = idx | (idx >> 4);
    const uint32_t sel = __byte_perm(t, 0u, 0x4420u);
    const uint32_t mag = __byte_perm(lut.x, lut.y, sel);
#else
    const uint32_t b0  = ((idx & 0x04u) ? lut.y : lut.x) >> ((idx & 0x03u) << 3);
    const uint32_t i1  = (idx >> 8) & 0x07u;
    const uint32_t b1  = ((i1 & 0x04u) ? lut.y : lut.x) >> ((i1 & 0x03u) << 3);
    const uint32_t i2  = (idx >> 16) & 0x07u;
    const uint32_t b2  = ((i2 & 0x04u) ? lut.y : lut.x) >> ((i2 & 0x03u) << 3);
    const uint32_t i3  = (idx >> 24) & 0x07u;
    const uint32_t b3  = ((i3 & 0x04u) ? lut.y : lut.x) >> ((i3 & 0x03u) << 3);
    const uint32_t mag = (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
#endif
    const uint32_t sgn = (w >> 7) & 0x01010101u;
    const uint32_t msk = sgn * 0xFFu;
    return (int)((mag ^ msk) + sgn);
}

static __device__ __forceinline__ float pq4_2_xor_sign(const float v, const uint32_t mask, const int lane) {
    return __uint_as_float(__float_as_uint(v) ^ (((mask >> lane) & 1u) << 31));
}

static __device__ __forceinline__ void pq4_2_fwht128_warp(
        float & v0, float & v1, float & v2, float & v3, const int lane) {
    {
        const float a0 = v0, b0 = v1, a1 = v2, b1 = v3;
        v0 = a0 + b0; v1 = a0 - b0;
        v2 = a1 + b1; v3 = a1 - b1;
    }
    {
        const float a0 = v0, b0 = v2, a1 = v1, b1 = v3;
        v0 = a0 + b0; v2 = a0 - b0;
        v1 = a1 + b1; v3 = a1 - b1;
    }
    #pragma unroll
    for (int s = 4; s < 128; s <<= 1) {
        const int delta = s >> 2;
        const float p0 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v0, delta);
        const float p1 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v1, delta);
        const float p2 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v2, delta);
        const float p3 = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v3, delta);
        if ((lane & delta) == 0) {
            v0 += p0; v1 += p1; v2 += p2; v3 += p3;
        } else {
            v0 = p0 - v0; v1 = p1 - v1; v2 = p2 - v2; v3 = p3 - v3;
        }
    }
}

static __device__ __forceinline__ void pq4_2_rot_quant_warp_to_blk(
        float v0, float v1, float v2, float v3,
        block_q8_pq128_r * __restrict__ dst_blk,
        const int lane) {
    v0 = pq4_2_xor_sign(v0, PQ4_2_SGN_CONTIG_0, lane);
    v1 = pq4_2_xor_sign(v1, PQ4_2_SGN_CONTIG_1, lane);
    v2 = pq4_2_xor_sign(v2, PQ4_2_SGN_CONTIG_2, lane);
    v3 = pq4_2_xor_sign(v3, PQ4_2_SGN_CONTIG_3, lane);

    pq4_2_fwht128_warp(v0, v1, v2, v3, lane);

    constexpr float fwht_norm = 0.08838834764831845f;
    v0 *= fwht_norm; v1 *= fwht_norm; v2 *= fwht_norm; v3 *= fwht_norm;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, offset));
    }

    const float d  = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;

    auto qclamp = [](const float x) -> uint32_t {
        int q = __float2int_rn(x);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        return (uint32_t)(uint8_t)(int8_t)q;
    };
    const uint32_t q0 = qclamp(v0 * id);
    const uint32_t q1 = qclamp(v1 * id);
    const uint32_t q2 = qclamp(v2 * id);
    const uint32_t q3 = qclamp(v3 * id);
    ((uint32_t *)dst_blk->qs)[lane] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (lane == 0) {
        dst_blk->d = d;
    }
}

static __device__ __forceinline__ void pq4_2_fwht_to_smem_q8_r(
        const float * __restrict__ src_row,
        block_q8_pq128_r * __restrict__ smem_q8,
        const int n_halves,
        const int warp_id,
        const int nwarps,
        const int lane) {
    for (int ih = warp_id; ih < n_halves; ih += nwarps) {
        const float4 xi = ((const float4 *)(src_row + ih * QK_PQ4_2_ROT))[lane];
        pq4_2_rot_quant_warp_to_blk(xi.x, xi.y, xi.z, xi.w, smem_q8 + ih, lane);
    }
}

template <int NT>
static __device__ __forceinline__ void pq4_2_fwht_to_smem_q8_r_multi(
        const float * __restrict__ src,
        block_q8_pq128_r * __restrict__ smem_q8,
        const int n_halves,
        const int64_t src_stride,
        const int warp_id,
        const int nwarps,
        const int lane) {
    const int total = NT * n_halves;
    for (int idx = warp_id; idx < total; idx += nwarps) {
        const int t  = idx / n_halves;
        const int ih = idx % n_halves;
        const float * src_row = src + (int64_t)t * src_stride;
        const float4 xi = ((const float4 *)(src_row + ih * QK_PQ4_2_ROT))[lane];
        pq4_2_rot_quant_warp_to_blk(xi.x, xi.y, xi.z, xi.w, smem_q8 + idx, lane);
    }
}

// Standalone warp-shuffle H_128 * D -> block_q8_pq128_r quantizer (4 warps = 4 halves per block, zero barriers).
static __global__ void pq4_2_quantize_q8_r_kernel(
        const float * __restrict__ src,
        block_q8_pq128_r * __restrict__ dst,
        const int n_halves,
        const int n_cols_act,
        const int n_toks,
        const int64_t src_stride_col,
        const int64_t src_stride_tok,
        const int64_t dst_stride_col,
        const int64_t dst_stride_tok) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gblk    = (int)blockIdx.x * 4 + warp_id;
    const int total   = n_halves * n_cols_act * n_toks;
    if (gblk >= total) return;

    const int ih  = gblk % n_halves;
    const int rem = gblk / n_halves;
    const int col = rem % n_cols_act;
    const int tok = rem / n_cols_act;

    const float * src_p = src + (int64_t)tok * src_stride_tok + (int64_t)col * src_stride_col
                              + ih * QK_PQ4_2_ROT + (lane << 2);
    float v0, v1, v2, v3;
    if (((uintptr_t)src_p & 15u) == 0u) {
        const float4 xi = *(const float4 *)src_p;
        v0 = xi.x; v1 = xi.y; v2 = xi.z; v3 = xi.w;
    } else {
        v0 = src_p[0]; v1 = src_p[1]; v2 = src_p[2]; v3 = src_p[3];
    }

    block_q8_pq128_r * dst_blk = dst + (int64_t)tok * dst_stride_tok + (int64_t)col * dst_stride_col + ih;
    pq4_2_rot_quant_warp_to_blk(v0, v1, v2, v3, dst_blk, lane);
}

static inline void pq4_2_launch_quantize_q8_r(
        const float * src,
        block_q8_pq128_r * dst,
        const int64_t ncols,
        const int64_t n_cols_act,
        const int64_t n_toks,
        const int64_t src_stride_col,
        const int64_t src_stride_tok,
        const int64_t dst_stride_col,
        const int64_t dst_stride_tok,
        cudaStream_t stream) {
    const int n_halves = (int)(ncols / QK_PQ4_2_ROT);
    const int total    = n_halves * (int)n_cols_act * (int)n_toks;
    pq4_2_quantize_q8_r_kernel<<<(total + 3) / 4, 128, 0, stream>>>(
        src, dst, n_halves, (int)n_cols_act, (int)n_toks,
        src_stride_col, src_stride_tok, dst_stride_col, dst_stride_tok);
}

// Evaluate 32-element dot product for one lane (two adjacent 16-element micro-blocks) using LDG.E.128 + dp4a.
static __device__ __forceinline__ float pq4_2_dot32_lane(
        const block_pq4_2 * __restrict__ blk,
        const int sub_in_sb,
        const int half_b,
        const int pair,
        const uint2 * __restrict__ s_lut,
        const int4 x0,
        const int4 x1,
        const float d_x) {
    const float d_w        = blk->d[half_b];
    const uint32_t sc_word = blk->sc[half_b];
    const uint4 w_qs       = ((const uint4 *)blk->qs)[sub_in_sb];

    const uint2 lut0 = s_lut[(sc_word >> (8 * pair))     & 0xFu];
    const uint2 lut1 = s_lut[(sc_word >> (8 * pair + 4)) & 0xFu];

    int32_t isum = 0;
    isum = ggml_cuda_dp4a(pq4_2_unpack_lo(w_qs.x, lut0), x0.x, isum);
    isum = ggml_cuda_dp4a(pq4_2_unpack_lo(w_qs.y, lut0), x0.y, isum);
    isum = ggml_cuda_dp4a(pq4_2_unpack_hi(w_qs.x, lut0), x0.z, isum);
    isum = ggml_cuda_dp4a(pq4_2_unpack_hi(w_qs.y, lut0), x0.w, isum);
    isum = ggml_cuda_dp4a(pq4_2_unpack_lo(w_qs.z, lut1), x1.x, isum);
    isum = ggml_cuda_dp4a(pq4_2_unpack_lo(w_qs.w, lut1), x1.y, isum);
    isum = ggml_cuda_dp4a(pq4_2_unpack_hi(w_qs.z, lut1), x1.z, isum);
    isum = ggml_cuda_dp4a(pq4_2_unpack_hi(w_qs.w, lut1), x1.w, isum);
    return (d_w * d_x) * (float)isum;
}

// ============================================================================
// Decode / small-batch dp4a mat-vec (dense & MoE MUL_MAT_ID).
// 8 lanes per 256-weight block_pq4_2 (4 superblocks = 1024 weights/iter/warp).
// 2 rows/warp sharing activation loads in registers.
// ============================================================================
template <bool FUSED_FWHT>
static __global__ void mul_mat_vec_pq4_2_dp4a(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int32_t * __restrict__ ids,
        const int ncols, const int nrows,
        const int64_t stride_expert_bytes,
        const int64_t stride_col_dst,
        const int64_t stride_tok_dst,
        const int64_t ids_stride,
        const int64_t y_stride_col,
        const int64_t y_stride_tok) {
    const int tok        = blockIdx.z;
    const int expert_col = blockIdx.y;
    const int expert_id  = ids ? ids[(int64_t)tok * ids_stride + expert_col] : 0;

    const int lane   = threadIdx.x;
    const int tid    = threadIdx.y * 32 + lane;
    const int n_sb   = ncols / QK_PQ4_2;

    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, tid);

    extern __shared__ char smem_raw[];
    const block_q8_pq128_r * y_q8 = nullptr;

    if constexpr (FUSED_FWHT) {
        block_q8_pq128_r * smem_q8 = (block_q8_pq128_r *)smem_raw;
        const float * src_row = ((const float *)vy) + (int64_t)tok * y_stride_tok + (int64_t)expert_col * y_stride_col;
        pq4_2_fwht_to_smem_q8_r(src_row, smem_q8, n_sb * 2, threadIdx.y, PQ4_2_WARP_ROWS, lane);
        y_q8 = smem_q8;
    } else {
        y_q8 = ((const block_q8_pq128_r *)vy) + (int64_t)tok * y_stride_tok + (int64_t)expert_col * y_stride_col;
    }
    __syncthreads();

    const int row0 = (blockIdx.x * PQ4_2_WARP_ROWS + threadIdx.y) * PQ4_2_ROWS_PER_WARP;
    if (row0 >= nrows) return;
    const int row1 = row0 + 1;
    const bool has_row1 = row1 < nrows;

    const int64_t dst_base = (int64_t)tok * stride_tok_dst + (int64_t)expert_col * stride_col_dst;
    if (ids && expert_id < 0) {
        if (lane == 0) {
            dst[dst_base + row0] = 0.0f;
            if (has_row1) dst[dst_base + row1] = 0.0f;
        }
        return;
    }

    const block_pq4_2 * x_expert = (const block_pq4_2 *)((const char *)vx + (int64_t)expert_id * stride_expert_bytes);

    // Fast path for ncols == 256 (n_sb == 1): 8 lanes/row (lanes 0..7 -> row0, lanes 8..15 -> row1).
    if (n_sb == 1) {
        if (lane < 16) {
            const int row_my = row0 + (lane >> 3);
            if (row_my < nrows) {
                const int sub_in_sb = lane & 7;
                const int half_b    = sub_in_sb >> 2;
                const int pair      = sub_in_sb & 3;
                const block_q8_pq128_r * xb = y_q8 + half_b;
                const int4 x0 = ((const int4 *)xb->qs)[2 * pair + 0];
                const int4 x1 = ((const int4 *)xb->qs)[2 * pair + 1];
                float sum = pq4_2_dot32_lane(x_expert + row_my, sub_in_sb, half_b, pair, s_lut, x0, x1, xb->d);
                #pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    sum += __shfl_xor_sync(0x0000FFFFu, sum, offset);
                }
                if ((lane & 7) == 0) {
                    dst[dst_base + row_my] = sum;
                }
            }
        }
        return;
    }

    const block_pq4_2 * x_row0 = x_expert + (int64_t)row0 * n_sb;
    const block_pq4_2 * x_row1 = has_row1 ? (x_row0 + n_sb) : x_row0;

    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int ib = lane >> 3; ib < n_sb; ib += 4) {
        const block_q8_pq128_r * xb = y_q8 + ib * 2 + half_b;
        const float d_x = xb->d;
        const int4 x0   = ((const int4 *)xb->qs)[2 * pair + 0];
        const int4 x1   = ((const int4 *)xb->qs)[2 * pair + 1];

        sum0 += pq4_2_dot32_lane(x_row0 + ib, sub_in_sb, half_b, pair, s_lut, x0, x1, d_x);
        if (has_row1) {
            sum1 += pq4_2_dot32_lane(x_row1 + ib, sub_in_sb, half_b, pair, s_lut, x0, x1, d_x);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum0, offset);
        sum1 += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum1, offset);
    }

    if (lane == 0) {
        dst[dst_base + row0] = sum0;
        if (has_row1) dst[dst_base + row1] = sum1;
    }
}

// Multi-token weight-reuse dp4a mat-vec (NT in {2,3,4,5}): unpack weights once, dot across NT tokens.
template <int NT, bool FUSED_FWHT>
static __global__ void mul_mat_vec_pq4_2_dp4a_multi(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols, const int nrows,
        const int64_t dst_stride,
        const int64_t y_stride_tok) {
    const int lane = threadIdx.x;
    const int tid  = threadIdx.y * 32 + lane;
    const int n_sb = ncols / QK_PQ4_2;

    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, tid);

    extern __shared__ char smem_raw[];
    const block_q8_pq128_r * y_q8 = nullptr;
    int64_t y_stride_halves = y_stride_tok;

    if constexpr (FUSED_FWHT) {
        block_q8_pq128_r * smem_q8 = (block_q8_pq128_r *)smem_raw;
        pq4_2_fwht_to_smem_q8_r_multi<NT>((const float *)vy, smem_q8, n_sb * 2, y_stride_tok,
                                          threadIdx.y, PQ4_2_WARP_ROWS, lane);
        y_q8            = smem_q8;
        y_stride_halves = n_sb * 2;
    } else {
        y_q8 = (const block_q8_pq128_r *)vy;
    }
    __syncthreads();

    const int row0 = (blockIdx.x * PQ4_2_WARP_ROWS + threadIdx.y) * PQ4_2_ROWS_PER_WARP;
    if (row0 >= nrows) return;
    const int row1 = row0 + 1;
    const bool has_row1 = row1 < nrows;

    const block_pq4_2 * x_row0 = (const block_pq4_2 *)vx + (int64_t)row0 * n_sb;
    const block_pq4_2 * x_row1 = has_row1 ? (x_row0 + n_sb) : x_row0;

    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    float sum0[NT];
    float sum1[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

    for (int ib = lane >> 3; ib < n_sb; ib += 4) {
        const block_pq4_2 * blk0 = x_row0 + ib;
        const float d0           = blk0->d[half_b];
        const uint32_t sc0       = blk0->sc[half_b];
        const uint4 q0           = ((const uint4 *)blk0->qs)[sub_in_sb];
        const uint2 l0a          = s_lut[(sc0 >> (8 * pair))     & 0xFu];
        const uint2 l0b          = s_lut[(sc0 >> (8 * pair + 4)) & 0xFu];
        const int w0_0 = pq4_2_unpack_lo(q0.x, l0a);
        const int w0_1 = pq4_2_unpack_lo(q0.y, l0a);
        const int w0_2 = pq4_2_unpack_hi(q0.x, l0a);
        const int w0_3 = pq4_2_unpack_hi(q0.y, l0a);
        const int w0_4 = pq4_2_unpack_lo(q0.z, l0b);
        const int w0_5 = pq4_2_unpack_lo(q0.w, l0b);
        const int w0_6 = pq4_2_unpack_hi(q0.z, l0b);
        const int w0_7 = pq4_2_unpack_hi(q0.w, l0b);

        float d1 = 0.0f;
        int w1_0 = 0, w1_1 = 0, w1_2 = 0, w1_3 = 0, w1_4 = 0, w1_5 = 0, w1_6 = 0, w1_7 = 0;
        if (has_row1) {
            const block_pq4_2 * blk1 = x_row1 + ib;
            d1                 = blk1->d[half_b];
            const uint32_t sc1 = blk1->sc[half_b];
            const uint4 q1     = ((const uint4 *)blk1->qs)[sub_in_sb];
            const uint2 l1a    = s_lut[(sc1 >> (8 * pair))     & 0xFu];
            const uint2 l1b    = s_lut[(sc1 >> (8 * pair + 4)) & 0xFu];
            w1_0 = pq4_2_unpack_lo(q1.x, l1a);
            w1_1 = pq4_2_unpack_lo(q1.y, l1a);
            w1_2 = pq4_2_unpack_hi(q1.x, l1a);
            w1_3 = pq4_2_unpack_hi(q1.y, l1a);
            w1_4 = pq4_2_unpack_lo(q1.z, l1b);
            w1_5 = pq4_2_unpack_lo(q1.w, l1b);
            w1_6 = pq4_2_unpack_hi(q1.z, l1b);
            w1_7 = pq4_2_unpack_hi(q1.w, l1b);
        }

        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const block_q8_pq128_r * xb = y_q8 + (int64_t)t * y_stride_halves + ib * 2 + half_b;
            const float d_x = xb->d;
            const int4 x0   = ((const int4 *)xb->qs)[2 * pair + 0];
            const int4 x1   = ((const int4 *)xb->qs)[2 * pair + 1];

            int32_t i0 = ggml_cuda_dp4a(w0_0, x0.x, 0);
            i0 = ggml_cuda_dp4a(w0_1, x0.y, i0);
            i0 = ggml_cuda_dp4a(w0_2, x0.z, i0);
            i0 = ggml_cuda_dp4a(w0_3, x0.w, i0);
            i0 = ggml_cuda_dp4a(w0_4, x1.x, i0);
            i0 = ggml_cuda_dp4a(w0_5, x1.y, i0);
            i0 = ggml_cuda_dp4a(w0_6, x1.z, i0);
            i0 = ggml_cuda_dp4a(w0_7, x1.w, i0);
            sum0[t] += (d0 * d_x) * (float)i0;

            if (has_row1) {
                int32_t i1 = ggml_cuda_dp4a(w1_0, x0.x, 0);
                i1 = ggml_cuda_dp4a(w1_1, x0.y, i1);
                i1 = ggml_cuda_dp4a(w1_2, x0.z, i1);
                i1 = ggml_cuda_dp4a(w1_3, x0.w, i1);
                i1 = ggml_cuda_dp4a(w1_4, x1.x, i1);
                i1 = ggml_cuda_dp4a(w1_5, x1.y, i1);
                i1 = ggml_cuda_dp4a(w1_6, x1.z, i1);
                i1 = ggml_cuda_dp4a(w1_7, x1.w, i1);
                sum1[t] += (d1 * d_x) * (float)i1;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; t++) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum0[t] += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum0[t], offset);
            if (has_row1) sum1[t] += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum1[t], offset);
        }
        if (lane == 0) {
            dst[(int64_t)t * dst_stride + row0] = sum0[t];
            if (has_row1) dst[(int64_t)t * dst_stride + row1] = sum1[t];
        }
    }
}

// ============================================================================
// Fused QKV kernels (single-token, multi-token, and split-K variants).
// ============================================================================
template <bool FUSED_FWHT>
static __global__ void mul_mat_vec_pq4_2_dp4a_qkv(
        const void * __restrict__ vx_q,
        const void * __restrict__ vx_k,
        const void * __restrict__ vx_v,
        const void * __restrict__ vy,
        float * __restrict__ dst_q,
        float * __restrict__ dst_k,
        float * __restrict__ dst_v,
        const int ncols,
        const int nrows_q,
        const int nrows_k,
        const int nrows_v,
        const int blocks_q,
        const int blocks_k) {
    const void * vx;
    float * dst;
    int nrows;
    int local_bx;
    if ((int)blockIdx.x < blocks_q) {
        vx = vx_q; dst = dst_q; nrows = nrows_q; local_bx = (int)blockIdx.x;
    } else if ((int)blockIdx.x < blocks_q + blocks_k) {
        vx = vx_k; dst = dst_k; nrows = nrows_k; local_bx = (int)blockIdx.x - blocks_q;
    } else {
        vx = vx_v; dst = dst_v; nrows = nrows_v; local_bx = (int)blockIdx.x - blocks_q - blocks_k;
    }

    const int lane = threadIdx.x;
    const int tid  = threadIdx.y * 32 + lane;
    const int n_sb = ncols / QK_PQ4_2;

    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, tid);

    extern __shared__ char smem_raw[];
    const block_q8_pq128_r * y_q8 = nullptr;
    if constexpr (FUSED_FWHT) {
        block_q8_pq128_r * smem_q8 = (block_q8_pq128_r *)smem_raw;
        pq4_2_fwht_to_smem_q8_r((const float *)vy, smem_q8, n_sb * 2, threadIdx.y, PQ4_2_WARP_ROWS, lane);
        y_q8 = smem_q8;
    } else {
        y_q8 = (const block_q8_pq128_r *)vy;
    }
    __syncthreads();

    const int row0 = (local_bx * PQ4_2_WARP_ROWS + threadIdx.y) * PQ4_2_ROWS_PER_WARP;
    if (row0 >= nrows) return;
    const int row1 = row0 + 1;
    const bool has_row1 = row1 < nrows;

    const block_pq4_2 * x_row0 = (const block_pq4_2 *)vx + (int64_t)row0 * n_sb;
    const block_pq4_2 * x_row1 = has_row1 ? (x_row0 + n_sb) : x_row0;

    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int ib = lane >> 3; ib < n_sb; ib += 4) {
        const block_q8_pq128_r * xb = y_q8 + ib * 2 + half_b;
        const float d_x = xb->d;
        const int4 x0   = ((const int4 *)xb->qs)[2 * pair + 0];
        const int4 x1   = ((const int4 *)xb->qs)[2 * pair + 1];

        sum0 += pq4_2_dot32_lane(x_row0 + ib, sub_in_sb, half_b, pair, s_lut, x0, x1, d_x);
        if (has_row1) {
            sum1 += pq4_2_dot32_lane(x_row1 + ib, sub_in_sb, half_b, pair, s_lut, x0, x1, d_x);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum0 += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum0, offset);
        sum1 += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum1, offset);
    }
    if (lane == 0) {
        dst[row0] = sum0;
        if (has_row1) dst[row1] = sum1;
    }
}

static __global__ void mul_mat_vec_pq4_2_dp4a_qkv_splitk(
        const void * __restrict__ vx_q,
        const void * __restrict__ vx_k,
        const void * __restrict__ vx_v,
        const void * __restrict__ vy_q8,
        float * __restrict__ dst_q,
        float * __restrict__ dst_k,
        float * __restrict__ dst_v,
        const int ncols,
        const int nrows_q,
        const int nrows_k,
        const int nrows_v) {
    const int flat_row = (int)blockIdx.x;
    const void * vx;
    float * dst;
    int row;
    if (flat_row < nrows_q) {
        vx = vx_q; dst = dst_q; row = flat_row;
    } else if (flat_row < nrows_q + nrows_k) {
        vx = vx_k; dst = dst_k; row = flat_row - nrows_q;
    } else {
        vx = vx_v; dst = dst_v; row = flat_row - nrows_q - nrows_k;
        if (row >= nrows_v) return;
    }

    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int tid     = warp_id * 32 + lane;
    const int n_sb    = ncols / QK_PQ4_2;

    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, tid);
    __syncthreads();

    const block_pq4_2 * x_row     = (const block_pq4_2 *)vx + (int64_t)row * n_sb;
    const block_q8_pq128_r * y_q8 = (const block_q8_pq128_r *)vy_q8;

    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    float sum = 0.0f;
    for (int ib = warp_id * 4 + (lane >> 3); ib < n_sb; ib += 16) {
        const block_q8_pq128_r * xb = y_q8 + ib * 2 + half_b;
        const int4 x0 = ((const int4 *)xb->qs)[2 * pair + 0];
        const int4 x1 = ((const int4 *)xb->qs)[2 * pair + 1];
        sum += pq4_2_dot32_lane(x_row + ib, sub_in_sb, half_b, pair, s_lut, x0, x1, xb->d);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum, offset);
    }

    __shared__ float warp_sums[PQ4_2_WARP_ROWS];
    if (lane == 0) warp_sums[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < PQ4_2_WARP_ROWS; w++) total += warp_sums[w];
        dst[row] = total;
    }
}

template <int NT>
static __global__ void mul_mat_vec_pq4_2_dp4a_qkv_multi(
        const void * __restrict__ vx_q,
        const void * __restrict__ vx_k,
        const void * __restrict__ vx_v,
        const void * __restrict__ vy_q8,
        float * __restrict__ dst_q,
        float * __restrict__ dst_k,
        float * __restrict__ dst_v,
        const int ncols,
        const int nrows_q,
        const int nrows_k,
        const int nrows_v,
        const int blocks_q,
        const int blocks_k,
        const int64_t dst_stride_q,
        const int64_t dst_stride_k,
        const int64_t dst_stride_v,
        const int64_t y_stride_tok_halves) {
    const void * vx;
    float * dst;
    int nrows;
    int local_bx;
    int64_t dst_stride;
    if ((int)blockIdx.x < blocks_q) {
        vx = vx_q; dst = dst_q; nrows = nrows_q; local_bx = (int)blockIdx.x; dst_stride = dst_stride_q;
    } else if ((int)blockIdx.x < blocks_q + blocks_k) {
        vx = vx_k; dst = dst_k; nrows = nrows_k; local_bx = (int)blockIdx.x - blocks_q; dst_stride = dst_stride_k;
    } else {
        vx = vx_v; dst = dst_v; nrows = nrows_v; local_bx = (int)blockIdx.x - blocks_q - blocks_k; dst_stride = dst_stride_v;
    }

    const int lane = threadIdx.x;
    const int tid  = threadIdx.y * 32 + lane;
    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, tid);
    __syncthreads();

    const int row0 = (local_bx * PQ4_2_WARP_ROWS + threadIdx.y) * PQ4_2_ROWS_PER_WARP;
    if (row0 >= nrows) return;
    const int row1 = row0 + 1;
    const bool has_row1 = row1 < nrows;

    const int n_sb = ncols / QK_PQ4_2;
    const block_pq4_2 * x_row0    = (const block_pq4_2 *)vx + (int64_t)row0 * n_sb;
    const block_pq4_2 * x_row1    = has_row1 ? (x_row0 + n_sb) : x_row0;
    const block_q8_pq128_r * y_q8 = (const block_q8_pq128_r *)vy_q8;

    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    float sum0[NT];
    float sum1[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

    for (int ib = lane >> 3; ib < n_sb; ib += 4) {
        const block_pq4_2 * blk0 = x_row0 + ib;
        const float d0           = blk0->d[half_b];
        const uint32_t sc0       = blk0->sc[half_b];
        const uint4 q0           = ((const uint4 *)blk0->qs)[sub_in_sb];
        const uint2 l0a          = s_lut[(sc0 >> (8 * pair))     & 0xFu];
        const uint2 l0b          = s_lut[(sc0 >> (8 * pair + 4)) & 0xFu];
        const int w0_0 = pq4_2_unpack_lo(q0.x, l0a);
        const int w0_1 = pq4_2_unpack_lo(q0.y, l0a);
        const int w0_2 = pq4_2_unpack_hi(q0.x, l0a);
        const int w0_3 = pq4_2_unpack_hi(q0.y, l0a);
        const int w0_4 = pq4_2_unpack_lo(q0.z, l0b);
        const int w0_5 = pq4_2_unpack_lo(q0.w, l0b);
        const int w0_6 = pq4_2_unpack_hi(q0.z, l0b);
        const int w0_7 = pq4_2_unpack_hi(q0.w, l0b);

        float d1 = 0.0f;
        int w1_0 = 0, w1_1 = 0, w1_2 = 0, w1_3 = 0, w1_4 = 0, w1_5 = 0, w1_6 = 0, w1_7 = 0;
        if (has_row1) {
            const block_pq4_2 * blk1 = x_row1 + ib;
            d1                 = blk1->d[half_b];
            const uint32_t sc1 = blk1->sc[half_b];
            const uint4 q1     = ((const uint4 *)blk1->qs)[sub_in_sb];
            const uint2 l1a    = s_lut[(sc1 >> (8 * pair))     & 0xFu];
            const uint2 l1b    = s_lut[(sc1 >> (8 * pair + 4)) & 0xFu];
            w1_0 = pq4_2_unpack_lo(q1.x, l1a);
            w1_1 = pq4_2_unpack_lo(q1.y, l1a);
            w1_2 = pq4_2_unpack_hi(q1.x, l1a);
            w1_3 = pq4_2_unpack_hi(q1.y, l1a);
            w1_4 = pq4_2_unpack_lo(q1.z, l1b);
            w1_5 = pq4_2_unpack_lo(q1.w, l1b);
            w1_6 = pq4_2_unpack_hi(q1.z, l1b);
            w1_7 = pq4_2_unpack_hi(q1.w, l1b);
        }

        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const block_q8_pq128_r * xb = y_q8 + (int64_t)t * y_stride_tok_halves + ib * 2 + half_b;
            const float d_x = xb->d;
            const int4 x0   = ((const int4 *)xb->qs)[2 * pair + 0];
            const int4 x1   = ((const int4 *)xb->qs)[2 * pair + 1];

            int32_t i0 = ggml_cuda_dp4a(w0_0, x0.x, 0);
            i0 = ggml_cuda_dp4a(w0_1, x0.y, i0);
            i0 = ggml_cuda_dp4a(w0_2, x0.z, i0);
            i0 = ggml_cuda_dp4a(w0_3, x0.w, i0);
            i0 = ggml_cuda_dp4a(w0_4, x1.x, i0);
            i0 = ggml_cuda_dp4a(w0_5, x1.y, i0);
            i0 = ggml_cuda_dp4a(w0_6, x1.z, i0);
            i0 = ggml_cuda_dp4a(w0_7, x1.w, i0);
            sum0[t] += (d0 * d_x) * (float)i0;

            if (has_row1) {
                int32_t i1 = ggml_cuda_dp4a(w1_0, x0.x, 0);
                i1 = ggml_cuda_dp4a(w1_1, x0.y, i1);
                i1 = ggml_cuda_dp4a(w1_2, x0.z, i1);
                i1 = ggml_cuda_dp4a(w1_3, x0.w, i1);
                i1 = ggml_cuda_dp4a(w1_4, x1.x, i1);
                i1 = ggml_cuda_dp4a(w1_5, x1.y, i1);
                i1 = ggml_cuda_dp4a(w1_6, x1.z, i1);
                i1 = ggml_cuda_dp4a(w1_7, x1.w, i1);
                sum1[t] += (d1 * d_x) * (float)i1;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; t++) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum0[t] += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum0[t], offset);
            if (has_row1) sum1[t] += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum1[t], offset);
        }
        if (lane == 0) {
            dst[(int64_t)t * dst_stride + row0] = sum0[t];
            if (has_row1) dst[(int64_t)t * dst_stride + row1] = sum1[t];
        }
    }
}

template <int NT>
static __global__ void mul_mat_vec_pq4_2_dp4a_qkv_splitk_multi(
        const void * __restrict__ vx_q,
        const void * __restrict__ vx_k,
        const void * __restrict__ vx_v,
        const void * __restrict__ vy_q8,
        float * __restrict__ dst_q,
        float * __restrict__ dst_k,
        float * __restrict__ dst_v,
        const int ncols,
        const int nrows_q,
        const int nrows_k,
        const int nrows_v,
        const int64_t dst_stride_q,
        const int64_t dst_stride_k,
        const int64_t dst_stride_v,
        const int64_t y_stride_tok_halves) {
    const int flat_row = (int)blockIdx.x;
    const void * vx;
    float * dst;
    int row;
    int64_t dst_stride;
    if (flat_row < nrows_q) {
        vx = vx_q; dst = dst_q; row = flat_row; dst_stride = dst_stride_q;
    } else if (flat_row < nrows_q + nrows_k) {
        vx = vx_k; dst = dst_k; row = flat_row - nrows_q; dst_stride = dst_stride_k;
    } else {
        vx = vx_v; dst = dst_v; row = flat_row - nrows_q - nrows_k; dst_stride = dst_stride_v;
        if (row >= nrows_v) return;
    }

    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int tid     = warp_id * 32 + lane;
    const int n_sb    = ncols / QK_PQ4_2;

    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, tid);
    __syncthreads();

    const block_pq4_2 * x_row     = (const block_pq4_2 *)vx + (int64_t)row * n_sb;
    const block_q8_pq128_r * y_q8 = (const block_q8_pq128_r *)vy_q8;

    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) sum[t] = 0.0f;

    for (int ib = warp_id * 4 + (lane >> 3); ib < n_sb; ib += 16) {
        const block_pq4_2 * blk = x_row + ib;
        const float d_w         = blk->d[half_b];
        const uint32_t sc_word  = blk->sc[half_b];
        const uint4 w_qs        = ((const uint4 *)blk->qs)[sub_in_sb];
        const uint2 la          = s_lut[(sc_word >> (8 * pair))     & 0xFu];
        const uint2 lb          = s_lut[(sc_word >> (8 * pair + 4)) & 0xFu];
        const int w0 = pq4_2_unpack_lo(w_qs.x, la);
        const int w1 = pq4_2_unpack_lo(w_qs.y, la);
        const int w2 = pq4_2_unpack_hi(w_qs.x, la);
        const int w3 = pq4_2_unpack_hi(w_qs.y, la);
        const int w4 = pq4_2_unpack_lo(w_qs.z, lb);
        const int w5 = pq4_2_unpack_lo(w_qs.w, lb);
        const int w6 = pq4_2_unpack_hi(w_qs.z, lb);
        const int w7 = pq4_2_unpack_hi(w_qs.w, lb);

        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const block_q8_pq128_r * xb = y_q8 + (int64_t)t * y_stride_tok_halves + ib * 2 + half_b;
            const int4 x0 = ((const int4 *)xb->qs)[2 * pair + 0];
            const int4 x1 = ((const int4 *)xb->qs)[2 * pair + 1];
            int32_t isum = ggml_cuda_dp4a(w0, x0.x, 0);
            isum = ggml_cuda_dp4a(w1, x0.y, isum);
            isum = ggml_cuda_dp4a(w2, x0.z, isum);
            isum = ggml_cuda_dp4a(w3, x0.w, isum);
            isum = ggml_cuda_dp4a(w4, x1.x, isum);
            isum = ggml_cuda_dp4a(w5, x1.y, isum);
            isum = ggml_cuda_dp4a(w6, x1.z, isum);
            isum = ggml_cuda_dp4a(w7, x1.w, isum);
            sum[t] += (d_w * xb->d) * (float)isum;
        }
    }

    __shared__ float smem[PQ4_2_WARP_ROWS][NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum[t] += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum[t], offset);
        }
        if (lane == 0) smem[warp_id][t] = sum[t];
    }
    __syncthreads();
    if (warp_id == 0 && lane < NT) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < PQ4_2_WARP_ROWS; w++) total += smem[w][lane];
        dst[(int64_t)lane * dst_stride + row] = total;
    }
}

// ============================================================================
// Fused FFN+GLU (dense & MoE) and MoE down+WSUM kernels.
// ============================================================================
template <bool IS_SWIGLU, bool FUSED_FWHT>
static __global__ void mul_mat_vec_pq4_2_dp4a_ffn_glu(
        const void * __restrict__ vx_gate,
        const void * __restrict__ vx_up,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int32_t * __restrict__ ids,
        const int ncols,
        const int nrows,
        const int64_t stride_expert_bytes_gate,
        const int64_t stride_expert_bytes_up,
        const int64_t stride_col_dst,
        const int64_t stride_tok_dst,
        const int64_t ids_stride,
        const int64_t y_stride_tok) {
    const int tok        = blockIdx.z;
    const int expert_col = blockIdx.y;
    const int expert_id  = ids ? ids[(int64_t)tok * ids_stride + expert_col] : 0;

    const int lane = threadIdx.x;
    const int tid  = threadIdx.y * 32 + lane;
    const int n_sb = ncols / QK_PQ4_2;

    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, tid);

    extern __shared__ char smem_raw[];
    const block_q8_pq128_r * y_q8 = nullptr;
    if constexpr (FUSED_FWHT) {
        block_q8_pq128_r * smem_q8 = (block_q8_pq128_r *)smem_raw;
        const float * src_row = ((const float *)vy) + (int64_t)tok * y_stride_tok;
        pq4_2_fwht_to_smem_q8_r(src_row, smem_q8, n_sb * 2, threadIdx.y, PQ4_2_WARP_ROWS, lane);
        y_q8 = smem_q8;
    } else {
        y_q8 = ((const block_q8_pq128_r *)vy) + (int64_t)tok * y_stride_tok;
    }
    __syncthreads();

    const int row = (int)blockIdx.x * PQ4_2_WARP_ROWS + (int)threadIdx.y;
    if (row >= nrows) return;

    const int64_t dst_base = (int64_t)tok * stride_tok_dst + (int64_t)expert_col * stride_col_dst;
    if (ids && expert_id < 0) {
        if (lane == 0) dst[dst_base + row] = 0.0f;
        return;
    }

    const block_pq4_2 * x_row_gate = (const block_pq4_2 *)((const char *)vx_gate + (int64_t)expert_id * stride_expert_bytes_gate) + (int64_t)row * n_sb;
    const block_pq4_2 * x_row_up   = (const block_pq4_2 *)((const char *)vx_up   + (int64_t)expert_id * stride_expert_bytes_up)   + (int64_t)row * n_sb;

    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    float sum_gate = 0.0f;
    float sum_up   = 0.0f;

    for (int ib = lane >> 3; ib < n_sb; ib += 4) {
        const block_q8_pq128_r * xb = y_q8 + ib * 2 + half_b;
        const float d_x = xb->d;
        const int4 x0   = ((const int4 *)xb->qs)[2 * pair + 0];
        const int4 x1   = ((const int4 *)xb->qs)[2 * pair + 1];

        sum_gate += pq4_2_dot32_lane(x_row_gate + ib, sub_in_sb, half_b, pair, s_lut, x0, x1, d_x);
        sum_up   += pq4_2_dot32_lane(x_row_up   + ib, sub_in_sb, half_b, pair, s_lut, x0, x1, d_x);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_gate += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_gate, offset);
        sum_up   += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_up,   offset);
    }

    if (lane == 0) {
        if constexpr (IS_SWIGLU) {
            dst[dst_base + row] = (sum_gate / (1.0f + expf(-sum_gate))) * sum_up;
        } else {
            dst[dst_base + row] = ggml_cuda_op_gelu_single(sum_gate) * sum_up;
        }
    }
}

template <bool IS_SWIGLU, int NT, bool FUSED_FWHT>
static __global__ void mul_mat_vec_pq4_2_dp4a_ffn_glu_multi(
        const void * __restrict__ vx_gate,
        const void * __restrict__ vx_up,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int64_t dst_stride,
        const int64_t y_stride_tok) {
    const int lane = threadIdx.x;
    const int tid  = threadIdx.y * 32 + lane;
    const int n_sb = ncols / QK_PQ4_2;

    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, tid);

    extern __shared__ char smem_raw[];
    const block_q8_pq128_r * y_q8 = nullptr;
    int64_t y_stride_halves = y_stride_tok;

    if constexpr (FUSED_FWHT) {
        block_q8_pq128_r * smem_q8 = (block_q8_pq128_r *)smem_raw;
        pq4_2_fwht_to_smem_q8_r_multi<NT>((const float *)vy, smem_q8, n_sb * 2, y_stride_tok,
                                          threadIdx.y, PQ4_2_WARP_ROWS, lane);
        y_q8            = smem_q8;
        y_stride_halves = n_sb * 2;
    } else {
        y_q8 = (const block_q8_pq128_r *)vy;
    }
    __syncthreads();

    const int row = (int)blockIdx.x * PQ4_2_WARP_ROWS + (int)threadIdx.y;
    if (row >= nrows) return;

    const block_pq4_2 * x_row_gate = (const block_pq4_2 *)vx_gate + (int64_t)row * n_sb;
    const block_pq4_2 * x_row_up   = (const block_pq4_2 *)vx_up   + (int64_t)row * n_sb;

    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    float sum_gate[NT];
    float sum_up[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) { sum_gate[t] = 0.0f; sum_up[t] = 0.0f; }

    for (int ib = lane >> 3; ib < n_sb; ib += 4) {
        const block_pq4_2 * bg = x_row_gate + ib;
        const block_pq4_2 * bu = x_row_up   + ib;
        const float dg         = bg->d[half_b];
        const float du         = bu->d[half_b];
        const uint32_t scg     = bg->sc[half_b];
        const uint32_t scu     = bu->sc[half_b];
        const uint4 qg         = ((const uint4 *)bg->qs)[sub_in_sb];
        const uint4 qu         = ((const uint4 *)bu->qs)[sub_in_sb];
        const uint2 lga        = s_lut[(scg >> (8 * pair))     & 0xFu];
        const uint2 lgb        = s_lut[(scg >> (8 * pair + 4)) & 0xFu];
        const uint2 lua        = s_lut[(scu >> (8 * pair))     & 0xFu];
        const uint2 lub        = s_lut[(scu >> (8 * pair + 4)) & 0xFu];

        const int wg0 = pq4_2_unpack_lo(qg.x, lga), wg1 = pq4_2_unpack_lo(qg.y, lga);
        const int wg2 = pq4_2_unpack_hi(qg.x, lga), wg3 = pq4_2_unpack_hi(qg.y, lga);
        const int wg4 = pq4_2_unpack_lo(qg.z, lgb), wg5 = pq4_2_unpack_lo(qg.w, lgb);
        const int wg6 = pq4_2_unpack_hi(qg.z, lgb), wg7 = pq4_2_unpack_hi(qg.w, lgb);

        const int wu0 = pq4_2_unpack_lo(qu.x, lua), wu1 = pq4_2_unpack_lo(qu.y, lua);
        const int wu2 = pq4_2_unpack_hi(qu.x, lua), wu3 = pq4_2_unpack_hi(qu.y, lua);
        const int wu4 = pq4_2_unpack_lo(qu.z, lub), wu5 = pq4_2_unpack_lo(qu.w, lub);
        const int wu6 = pq4_2_unpack_hi(qu.z, lub), wu7 = pq4_2_unpack_hi(qu.w, lub);

        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const block_q8_pq128_r * xb = y_q8 + (int64_t)t * y_stride_halves + ib * 2 + half_b;
            const float d_x = xb->d;
            const int4 x0   = ((const int4 *)xb->qs)[2 * pair + 0];
            const int4 x1   = ((const int4 *)xb->qs)[2 * pair + 1];

            int32_t ig = ggml_cuda_dp4a(wg0, x0.x, 0);
            ig = ggml_cuda_dp4a(wg1, x0.y, ig);
            ig = ggml_cuda_dp4a(wg2, x0.z, ig);
            ig = ggml_cuda_dp4a(wg3, x0.w, ig);
            ig = ggml_cuda_dp4a(wg4, x1.x, ig);
            ig = ggml_cuda_dp4a(wg5, x1.y, ig);
            ig = ggml_cuda_dp4a(wg6, x1.z, ig);
            ig = ggml_cuda_dp4a(wg7, x1.w, ig);
            sum_gate[t] += (dg * d_x) * (float)ig;

            int32_t iu = ggml_cuda_dp4a(wu0, x0.x, 0);
            iu = ggml_cuda_dp4a(wu1, x0.y, iu);
            iu = ggml_cuda_dp4a(wu2, x0.z, iu);
            iu = ggml_cuda_dp4a(wu3, x0.w, iu);
            iu = ggml_cuda_dp4a(wu4, x1.x, iu);
            iu = ggml_cuda_dp4a(wu5, x1.y, iu);
            iu = ggml_cuda_dp4a(wu6, x1.z, iu);
            iu = ggml_cuda_dp4a(wu7, x1.w, iu);
            sum_up[t] += (du * d_x) * (float)iu;
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; t++) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_gate[t] += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_gate[t], offset);
            sum_up[t]   += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_up[t],   offset);
        }
        if (lane == 0) {
            if constexpr (IS_SWIGLU) {
                dst[(int64_t)t * dst_stride + row] = (sum_gate[t] / (1.0f + expf(-sum_gate[t]))) * sum_up[t];
            } else {
                dst[(int64_t)t * dst_stride + row] = ggml_cuda_op_gelu_single(sum_gate[t]) * sum_up[t];
            }
        }
    }
}

template <int EXPERTS_PER_BLK>
static __global__ void mul_mat_vec_pq4_2_dp4a_ffn_glu_moe(
        const void * __restrict__ vx_gate,
        const void * __restrict__ vx_up,
        const float * __restrict__ src_f32,
        float * __restrict__ dst,
        const int32_t * __restrict__ ids,
        const int ncols,
        const int nrows,
        const int n_used,
        const int64_t stride_expert_bytes_gate,
        const int64_t stride_expert_bytes_up,
        const int64_t stride_col_dst,
        const int64_t stride_tok_dst,
        const int64_t ids_stride,
        const int64_t src_stride_tok) {
    const int tok    = blockIdx.z;
    const int e_base = (int)blockIdx.y * EXPERTS_PER_BLK;
    const int lane   = threadIdx.x;
    const int tid    = threadIdx.y * 32 + lane;
    const int n_sb   = ncols / QK_PQ4_2;

    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, tid);

    extern __shared__ char smem_raw[];
    block_q8_pq128_r * smem_q8 = (block_q8_pq128_r *)smem_raw;
    const float * src_row = src_f32 + (int64_t)tok * src_stride_tok;
    pq4_2_fwht_to_smem_q8_r(src_row, smem_q8, n_sb * 2, threadIdx.y, PQ4_2_WARP_ROWS, lane);
    __syncthreads();

    const int row = (int)blockIdx.x * PQ4_2_WARP_ROWS + (int)threadIdx.y;
    if (row >= nrows) return;

    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    const int32_t * ids_tok    = ids + (int64_t)tok * ids_stride;
    const int64_t dst_tok_base = (int64_t)tok * stride_tok_dst;

    if (n_sb == 8) {
        // ncols == 2048: register-cache both activation chunks so expert loop has zero activation reads.
        float r_dx[2];
        int4  r_x0[2], r_x1[2];
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            const int ib = (lane >> 3) + k * 4;
            const block_q8_pq128_r * xb = smem_q8 + ib * 2 + half_b;
            r_dx[k] = xb->d;
            r_x0[k] = ((const int4 *)xb->qs)[2 * pair + 0];
            r_x1[k] = ((const int4 *)xb->qs)[2 * pair + 1];
        }

        #pragma unroll
        for (int ei = 0; ei < EXPERTS_PER_BLK; ei++) {
            const int expert_col = e_base + ei;
            if (expert_col >= n_used) break;
            const int expert_id   = ids_tok[expert_col];
            const int64_t dst_off = dst_tok_base + (int64_t)expert_col * stride_col_dst + row;
            if (expert_id < 0) {
                if (lane == 0) dst[dst_off] = 0.0f;
                continue;
            }
            const block_pq4_2 * xg = (const block_pq4_2 *)((const char *)vx_gate + (int64_t)expert_id * stride_expert_bytes_gate) + (int64_t)row * 8;
            const block_pq4_2 * xu = (const block_pq4_2 *)((const char *)vx_up   + (int64_t)expert_id * stride_expert_bytes_up)   + (int64_t)row * 8;

            float sum_gate = 0.0f;
            float sum_up   = 0.0f;
            #pragma unroll
            for (int k = 0; k < 2; k++) {
                const int ib = (lane >> 3) + k * 4;
                sum_gate += pq4_2_dot32_lane(xg + ib, sub_in_sb, half_b, pair, s_lut, r_x0[k], r_x1[k], r_dx[k]);
                sum_up   += pq4_2_dot32_lane(xu + ib, sub_in_sb, half_b, pair, s_lut, r_x0[k], r_x1[k], r_dx[k]);
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum_gate += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_gate, offset);
                sum_up   += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_up,   offset);
            }
            if (lane == 0) {
                dst[dst_off] = (sum_gate / (1.0f + expf(-sum_gate))) * sum_up;
            }
        }
        return;
    }

    for (int ei = 0; ei < EXPERTS_PER_BLK; ei++) {
        const int expert_col = e_base + ei;
        if (expert_col >= n_used) break;
        const int expert_id   = ids_tok[expert_col];
        const int64_t dst_off = dst_tok_base + (int64_t)expert_col * stride_col_dst + row;
        if (expert_id < 0) {
            if (lane == 0) dst[dst_off] = 0.0f;
            continue;
        }
        const block_pq4_2 * xg = (const block_pq4_2 *)((const char *)vx_gate + (int64_t)expert_id * stride_expert_bytes_gate) + (int64_t)row * n_sb;
        const block_pq4_2 * xu = (const block_pq4_2 *)((const char *)vx_up   + (int64_t)expert_id * stride_expert_bytes_up)   + (int64_t)row * n_sb;

        float sum_gate = 0.0f;
        float sum_up   = 0.0f;
        for (int ib = lane >> 3; ib < n_sb; ib += 4) {
            const block_q8_pq128_r * xb = smem_q8 + ib * 2 + half_b;
            const float d_x = xb->d;
            const int4 x0   = ((const int4 *)xb->qs)[2 * pair + 0];
            const int4 x1   = ((const int4 *)xb->qs)[2 * pair + 1];
            sum_gate += pq4_2_dot32_lane(xg + ib, sub_in_sb, half_b, pair, s_lut, x0, x1, d_x);
            sum_up   += pq4_2_dot32_lane(xu + ib, sub_in_sb, half_b, pair, s_lut, x0, x1, d_x);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_gate += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_gate, offset);
            sum_up   += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_up,   offset);
        }
        if (lane == 0) {
            dst[dst_off] = (sum_gate / (1.0f + expf(-sum_gate))) * sum_up;
        }
    }
}

static __global__ void mul_mat_id_pq4_2_dp4a_wsum(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const int ncols, const int nrows, const int n_used,
        const int64_t stride_expert_bytes,
        const int64_t ids_stride,
        const int64_t w_stride,
        const int64_t dst_stride_tok,
        const int64_t y_stride_col,
        const int64_t y_stride_tok) {
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x;
    const int tid  = threadIdx.y * 32 + lane;
    const int n_sb = ncols / QK_PQ4_2;

    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, tid);
    __syncthreads();

    const int row0 = (blockIdx.x * PQ4_2_WARP_ROWS + threadIdx.y) * PQ4_2_ROWS_PER_WARP;
    if (row0 >= nrows) return;
    const int row1 = row0 + 1;
    const bool has_row1 = row1 < nrows;

    const block_q8_pq128_r * y_tok = ((const block_q8_pq128_r *)vy) + (int64_t)tok * y_stride_tok;
    const int32_t * ids_tok = ids + (int64_t)tok * ids_stride;
    const float   * w_tok   = weights + (int64_t)tok * w_stride;

    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    float total0 = 0.0f;
    float total1 = 0.0f;

    for (int e = 0; e < n_used; e++) {
        const int expert_id = ids_tok[e];
        if (expert_id < 0) continue;
        const float we = w_tok[e];

        const block_pq4_2 * x_row0 = (const block_pq4_2 *)((const char *)vx + (int64_t)expert_id * stride_expert_bytes)
                                   + (int64_t)row0 * n_sb;
        const block_pq4_2 * x_row1 = has_row1 ? (x_row0 + n_sb) : x_row0;
        const block_q8_pq128_r * y_q8 = y_tok + (int64_t)e * y_stride_col;

        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (int ib = lane >> 3; ib < n_sb; ib += 4) {
            const block_q8_pq128_r * xb = y_q8 + ib * 2 + half_b;
            const float d_x = xb->d;
            const int4 x0   = ((const int4 *)xb->qs)[2 * pair + 0];
            const int4 x1   = ((const int4 *)xb->qs)[2 * pair + 1];

            sum0 += pq4_2_dot32_lane(x_row0 + ib, sub_in_sb, half_b, pair, s_lut, x0, x1, d_x);
            if (has_row1) {
                sum1 += pq4_2_dot32_lane(x_row1 + ib, sub_in_sb, half_b, pair, s_lut, x0, x1, d_x);
            }
        }
        total0 += we * sum0;
        total1 += we * sum1;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        total0 += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, total0, offset);
        total1 += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, total1, offset);
    }

    if (lane == 0) {
        dst[(int64_t)tok * dst_stride_tok + row0] = total0;
        if (has_row1) dst[(int64_t)tok * dst_stride_tok + row1] = total1;
    }
}

// ============================================================================
// Prefill & Multi-Token INT8 Tensor-Core MMA (sm_75..sm_120).
//   - Native 16-byte cp.async.cg.shared.global on sm_80+ (uint4 fallback on sm_75)
//   - Swizzled 128-byte int8 SMEM rows => 0 bank conflicts on ldmatrix.m8n8.x4 / x2
//   - 4 consecutive mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 per 128-half
//   - Single FP32 rescale (w_scale * a_scale) per 128 elements (zero neg8q)
// ============================================================================

static __device__ __forceinline__ void pq4_2_copy_16B(void * smem_dst, const void * gmem_src) {
#ifdef CP_ASYNC_AVAILABLE
    cp_async_cg_16<128>(ggml_cuda_cvta_generic_to_shared(smem_dst), gmem_src);
#else
    *(uint4 *)smem_dst = *(const uint4 *)gmem_src;
#endif
}

static __device__ __forceinline__ void pq4_2_cp_commit() {
#ifdef CP_ASYNC_AVAILABLE
    cp_async_commit_group();
#endif
}

template <int N>
static __device__ __forceinline__ void pq4_2_cp_wait() {
#ifdef CP_ASYNC_AVAILABLE
    cp_async_wait_group<N>();
#endif
}

#if defined(TURING_MMA_AVAILABLE)
static __device__ __forceinline__ void pq4_2_ldmatrix_A_swizzled(
        ggml_cuda_mma::tile<16, 8, int> & A,
        const int * __restrict__ smem_i32,
        const int row_base,
        const int k_chunk,
        const int lane) {
    const int r   = row_base + (lane & 15);
    const int c16 = (k_chunk * 2 + (lane >> 4)) ^ (r & 7);
    const int * p = smem_i32 + r * 32 + c16 * 4;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(A.x[0]), "=r"(A.x[1]), "=r"(A.x[2]), "=r"(A.x[3])
        : "l"(p));
}

static __device__ __forceinline__ void pq4_2_ldmatrix_B_swizzled(
        ggml_cuda_mma::tile<8, 8, int> & B,
        const int * __restrict__ smem_i32,
        const int tok_base,
        const int k_chunk,
        const int lane) {
    const int t   = tok_base + (lane & 7);
    const int c16 = (k_chunk * 2 + ((lane >> 3) & 1)) ^ (t & 7);
    const int * p = smem_i32 + t * 32 + c16 * 4;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
        : "=r"(B.x[0]), "=r"(B.x[1])
        : "l"(p));
}
#endif

// Unpack one 128-element half from raw_w[32] into swizzled w_i8[32][128B] + w_scale[32] (2 passes of 16 rows).
static __device__ __forceinline__ void pq4_2_unpack_half32_to_swizzled_smem(
        const block_pq4_2 * __restrict__ raw_w,
        int4 * __restrict__ w_i8_v4,
        float * __restrict__ w_scale,
        const uint2 * __restrict__ s_lut,
        const int half_b,
        const int row_offset,
        const int nrows,
        const int tid) {
    const int u_row0 = tid >> 3; // 0..15
    const int u_s    = tid & 7;  // 0..7
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        const int r = u_row0 + p * 16;
        const int swz_slot = r * 8 + (u_s ^ (r & 7));
        if (row_offset + r < nrows) {
            const block_pq4_2 & blk = raw_w[r];
            const uint32_t sc_idx   = (blk.sc[half_b] >> (4 * u_s)) & 0xFu;
            const uint2 lut         = s_lut[sc_idx];
            const uint2 q2          = ((const uint2 *)(blk.qs + 64 * half_b))[u_s];
            w_i8_v4[swz_slot] = make_int4(
                pq4_2_unpack_lo(q2.x, lut),
                pq4_2_unpack_lo(q2.y, lut),
                pq4_2_unpack_hi(q2.x, lut),
                pq4_2_unpack_hi(q2.y, lut));
            if (u_s == 0) {
                w_scale[r] = blk.d[half_b];
            }
        } else {
            w_i8_v4[swz_slot] = make_int4(0, 0, 0, 0);
            if (u_s == 0) {
                w_scale[r] = 0.0f;
            }
        }
    }
}

// Unpack one 128-element half from raw_w[64] into swizzled w_i8[64][128B] + w_scale[64].
// 128 threads: tid >> 3 = row0 (0..15), tid & 7 = micro-block s (0..7); 4 passes = 64 rows.
static __device__ __forceinline__ void pq4_2_unpack_half64_to_swizzled_smem(
        const block_pq4_2 * __restrict__ raw_w,
        int4 * __restrict__ w_i8_v4,
        float * __restrict__ w_scale,
        const uint2 * __restrict__ s_lut,
        const int half_b,
        const int row_offset,
        const int nrows,
        const int tid) {
    const int u_row0 = tid >> 3; // 0..15
    const int u_s    = tid & 7;  // 0..7
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        const int r = u_row0 + p * 16;
        const int swz_slot = r * 8 + (u_s ^ (r & 7));
        if (row_offset + r < nrows) {
            const block_pq4_2 & blk = raw_w[r];
            const uint32_t sc_idx   = (blk.sc[half_b] >> (4 * u_s)) & 0xFu;
            const uint2 lut         = s_lut[sc_idx];
            const uint2 q2          = ((const uint2 *)(blk.qs + 64 * half_b))[u_s];
            w_i8_v4[swz_slot] = make_int4(
                pq4_2_unpack_lo(q2.x, lut),
                pq4_2_unpack_lo(q2.y, lut),
                pq4_2_unpack_hi(q2.x, lut),
                pq4_2_unpack_hi(q2.y, lut));
            if (u_s == 0) {
                w_scale[r] = blk.d[half_b];
            }
        } else {
            w_i8_v4[swz_slot] = make_int4(0, 0, 0, 0);
            if (u_s == 0) {
                w_scale[r] = 0.0f;
            }
        }
    }
}

// Unpack one 128-element half from raw_w[128] into swizzled w_i8[128][128B] + w_scale[128] using 512 threads (2 passes).
static __device__ __forceinline__ void pq4_2_unpack_half128_t512_to_swizzled_smem(
        const block_pq4_2 * __restrict__ raw_w,
        int4 * __restrict__ w_i8_v4,
        float * __restrict__ w_scale,
        const uint2 * __restrict__ s_lut,
        const int half_b,
        const int row_offset,
        const int nrows,
        const int tid) {
    const int u_row0 = tid >> 3; // 0..63
    const int u_s    = tid & 7;  // 0..7
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        const int r = u_row0 + p * 64;
        const int swz_slot = r * 8 + (u_s ^ (r & 7));
        if (row_offset + r < nrows) {
            const block_pq4_2 & blk = raw_w[r];
            const uint32_t sc_idx   = (blk.sc[half_b] >> (4 * u_s)) & 0xFu;
            const uint2 lut         = s_lut[sc_idx];
            const uint2 q2          = ((const uint2 *)(blk.qs + 64 * half_b))[u_s];
            w_i8_v4[swz_slot] = make_int4(
                pq4_2_unpack_lo(q2.x, lut),
                pq4_2_unpack_lo(q2.y, lut),
                pq4_2_unpack_hi(q2.x, lut),
                pq4_2_unpack_hi(q2.y, lut));
            if (u_s == 0) {
                w_scale[r] = blk.d[half_b];
            }
        } else {
            w_i8_v4[swz_slot] = make_int4(0, 0, 0, 0);
            if (u_s == 0) {
                w_scale[r] = 0.0f;
            }
        }
    }
}

struct pq4_2_mma_tile_desc {
    int32_t expert_id;
    int32_t row_offset;
    int32_t tok_offset;
    int32_t tok_count;
};

// Wide INT8 MMA kernel: TILE_M=128, TILE_N=128, TILE_K=256, 16 warps (512 threads), 87.7 KB SMEM.
// 4 M-warps x 4 N-warps => each warp owns 32 rows x 32 tokens (2 x 4 m16n8 tiles), 151.7 ops/byte.
#define PQ42_MMA_W_TILE_M  128
#define PQ42_MMA_W_TILE_N  128
#define PQ42_MMA_W_NWARPS   16

static constexpr size_t pq4_2_mma_wide_smem_bytes() {
    return 2 * PQ42_MMA_W_TILE_M * sizeof(block_pq4_2)
         + PQ42_MMA_W_TILE_M * 128
         + 2 * PQ42_MMA_W_TILE_N * 128
         + PQ42_MMA_W_TILE_M * sizeof(float)
         + 2 * PQ42_MMA_W_TILE_N * sizeof(float)
         + 16 * sizeof(uint2);
}

static __global__ __launch_bounds__(32 * PQ42_MMA_W_NWARPS, 1)
void mul_mat_tgemm_pq4_2_s8_mma(
        const void * __restrict__ vx,
        const block_q8_pq128_r * __restrict__ vy_q8,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t y_stride_halves,
        const int64_t dst_stride) {
#if !defined(TURING_MMA_AVAILABLE)
    (void)vx; (void)vy_q8; (void)dst; (void)ncols; (void)nrows;
    (void)ntokens; (void)y_stride_halves; (void)dst_stride;
#else
    const int n_sb    = ncols / QK_PQ4_2;
    const int block_m = (int)blockIdx.x * PQ42_MMA_W_TILE_M;
    const int block_n = (int)blockIdx.y * PQ42_MMA_W_TILE_N;

    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int tid     = warp_id * 32 + lane;
    const int warp_m  = warp_id & 3;  // 0..3 -> 32 rows/warp
    const int warp_n  = warp_id >> 2; // 0..3 -> 32 tokens/warp

    extern __shared__ __align__(16) char smem_raw[];
    size_t off = 0;
    block_pq4_2 * raw_w_0  = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_W_TILE_M * sizeof(block_pq4_2);
    block_pq4_2 * raw_w_1  = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_W_TILE_M * sizeof(block_pq4_2);
    int         * w_i8_i32 = (int *)(smem_raw + off);         off += PQ42_MMA_W_TILE_M * 128;
    int         * a_i8_0   = (int *)(smem_raw + off);         off += PQ42_MMA_W_TILE_N * 128;
    int         * a_i8_1   = (int *)(smem_raw + off);         off += PQ42_MMA_W_TILE_N * 128;
    float       * w_scale  = (float *)(smem_raw + off);       off += PQ42_MMA_W_TILE_M * sizeof(float);
    float       * a_scale0 = (float *)(smem_raw + off);       off += PQ42_MMA_W_TILE_N * sizeof(float);
    float       * a_scale1 = (float *)(smem_raw + off);       off += PQ42_MMA_W_TILE_N * sizeof(float);
    uint2       * s_lut    = (uint2 *)(smem_raw + off);

    block_pq4_2 * raw_w[2] = { raw_w_0, raw_w_1 };
    int         * a_i8[2]  = { a_i8_0,  a_i8_1 };
    float       * a_sc[2]  = { a_scale0, a_scale1 };
    int4        * w_i8_v4  = (int4 *)w_i8_i32;

    pq4_2_load_lut_smem(s_lut, tid);

    // Precompute 16B copy coordinates for raw_w (128 * 9 = 1152 chunks / 512 threads => <= 3 chunks/thread).
    const block_pq4_2 * w_base = (const block_pq4_2 *)vx;
    const char * rw_gptr[3];
    int          rw_soff[3];
    bool         rw_valid[3];
    #pragma unroll
    for (int k = 0; k < 3; k++) {
        const int idx = tid + k * 512;
        if (idx < PQ42_MMA_W_TILE_M * 9) {
            const int r = idx / 9;
            const int c = idx - r * 9;
            const int abs_row = block_m + r;
            rw_valid[k] = abs_row < nrows;
            rw_gptr[k]  = rw_valid[k] ? ((const char *)(w_base + (int64_t)abs_row * n_sb) + c * 16) : nullptr;
            rw_soff[k]  = r * (int)sizeof(block_pq4_2) + c * 16;
        } else {
            rw_valid[k] = false;
            rw_gptr[k]  = nullptr;
            rw_soff[k]  = 0;
        }
    }

    // 128 tokens x 8 chunks = 1024 chunks / 512 threads => 2 chunks/thread.
    const int a_tok0 = tid >> 3; // 0..63
    const int a_c16  = tid & 7;  // 0..7
    const bool a_val0 = (block_n + a_tok0)      < ntokens;
    const bool a_val1 = (block_n + a_tok0 + 64) < ntokens;
    const block_q8_pq128_r * a_row0 = a_val0 ? (vy_q8 + (int64_t)(block_n + a_tok0)      * y_stride_halves) : nullptr;
    const block_q8_pq128_r * a_row1 = a_val1 ? (vy_q8 + (int64_t)(block_n + a_tok0 + 64) * y_stride_halves) : nullptr;
    const int a_swz0 = a_tok0 * 8 + (a_c16 ^ (a_tok0 & 7));
    const int a_swz1 = (a_tok0 + 64) * 8 + (a_c16 ^ (a_tok0 & 7));

    auto copy_raw_w = [&](const int stage, const int sb_idx) {
        char * dst_base = (char *)raw_w[stage];
        const int64_t sb_off = (int64_t)sb_idx * (int64_t)sizeof(block_pq4_2);
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            if (rw_valid[k]) {
                pq4_2_copy_16B(dst_base + rw_soff[k], rw_gptr[k] + sb_off);
            }
        }
    };

    auto copy_a_half = [&](const int hbuf, const int half_idx) {
        int4 * a_v4 = (int4 *)a_i8[hbuf];
        if (a_val0) {
            const block_q8_pq128_r * xb = a_row0 + half_idx;
            pq4_2_copy_16B(a_v4 + a_swz0, ((const int4 *)xb->qs) + a_c16);
            if (a_c16 == 0) a_sc[hbuf][a_tok0] = xb->d;
        } else {
            a_v4[a_swz0] = make_int4(0, 0, 0, 0);
            if (a_c16 == 0) a_sc[hbuf][a_tok0] = 0.0f;
        }
        if (a_val1) {
            const block_q8_pq128_r * xb = a_row1 + half_idx;
            pq4_2_copy_16B(a_v4 + a_swz1, ((const int4 *)xb->qs) + a_c16);
            if (a_c16 == 0) a_sc[hbuf][a_tok0 + 64] = xb->d;
        } else {
            a_v4[a_swz1] = make_int4(0, 0, 0, 0);
            if (a_c16 == 0) a_sc[hbuf][a_tok0 + 64] = 0.0f;
        }
    };

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D[2][4];

    const int row_in_tile0 = lane >> 2;
    const int col_in_tile0 = (lane & 3) << 1;

    auto compute_half = [&](const int hbuf) {
        tile<16, 8, int> C[2][4];
        #pragma unroll
        for (int k_chunk = 0; k_chunk < 4; k_chunk++) {
            tile<16, 8, int> A0, A1;
            pq4_2_ldmatrix_A_swizzled(A0, w_i8_i32, warp_m * 32 +  0, k_chunk, lane);
            pq4_2_ldmatrix_A_swizzled(A1, w_i8_i32, warp_m * 32 + 16, k_chunk, lane);
            #pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                tile<8, 8, int> B;
                pq4_2_ldmatrix_B_swizzled(B, a_i8[hbuf], warp_n * 32 + nt * 8, k_chunk, lane);
                mma(C[0][nt], A0, B);
                mma(C[1][nt], A1, B);
            }
        }
        const float wd00 = w_scale[warp_m * 32 +  0 + row_in_tile0];
        const float wd01 = w_scale[warp_m * 32 +  8 + row_in_tile0];
        const float wd10 = w_scale[warp_m * 32 + 16 + row_in_tile0];
        const float wd11 = w_scale[warp_m * 32 + 24 + row_in_tile0];
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            const float ad0 = a_sc[hbuf][warp_n * 32 + nt * 8 + col_in_tile0 + 0];
            const float ad1 = a_sc[hbuf][warp_n * 32 + nt * 8 + col_in_tile0 + 1];
            D[0][nt].x[0] += (wd00 * ad0) * (float)C[0][nt].x[0];
            D[0][nt].x[1] += (wd00 * ad1) * (float)C[0][nt].x[1];
            D[0][nt].x[2] += (wd01 * ad0) * (float)C[0][nt].x[2];
            D[0][nt].x[3] += (wd01 * ad1) * (float)C[0][nt].x[3];
            D[1][nt].x[0] += (wd10 * ad0) * (float)C[1][nt].x[0];
            D[1][nt].x[1] += (wd10 * ad1) * (float)C[1][nt].x[1];
            D[1][nt].x[2] += (wd11 * ad0) * (float)C[1][nt].x[2];
            D[1][nt].x[3] += (wd11 * ad1) * (float)C[1][nt].x[3];
        }
    };

    if (n_sb > 0) {
        copy_raw_w(0, 0);
        copy_a_half(0, 0);
        pq4_2_cp_commit();
    }

    for (int sb = 0; sb < n_sb; sb++) {
        const int cur = sb & 1;
        const int nxt = cur ^ 1;

        pq4_2_cp_wait<0>();
        __syncthreads();

        copy_a_half(1, sb * 2 + 1);
        pq4_2_cp_commit();
        if (sb + 1 < n_sb) {
            copy_raw_w(nxt, sb + 1);
        }
        pq4_2_cp_commit();

        pq4_2_unpack_half128_t512_to_swizzled_smem(raw_w[cur], w_i8_v4, w_scale, s_lut, 0, block_m, nrows, tid);
        __syncthreads();
        compute_half(0);

        pq4_2_cp_wait<1>();
        __syncthreads();

        if (sb + 1 < n_sb) {
            copy_a_half(0, (sb + 1) * 2);
        }
        pq4_2_cp_commit();

        pq4_2_unpack_half128_t512_to_swizzled_smem(raw_w[cur], w_i8_v4, w_scale, s_lut, 1, block_m, nrows, tid);
        __syncthreads();
        compute_half(1);
    }

    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            #pragma unroll
            for (int l = 0; l < 4; l++) {
                const int out_row = block_m + warp_m * 32 + mt * 16 + D[mt][nt].get_i(l);
                const int out_tok = block_n + warp_n * 32 + nt * 8  + D[mt][nt].get_j(l);
                if (out_row < nrows && out_tok < ntokens) {
                    dst[(int64_t)out_tok * dst_stride + out_row] = D[mt][nt].x[l];
                }
            }
        }
    }
#endif
}

// Narrow INT8 MMA kernel: TILE_M=64, TILE_N=16, TILE_K=256, 4 warps (4 M x 1 N), 31.4 KB SMEM -> 2+ CTAs/SM.
#define PQ42_MMA_N_TILE_M   64
#define PQ42_MMA_N_TILE_N   16
#define PQ42_MMA_N_NWARPS    4

static constexpr size_t pq4_2_mma_narrow_smem_bytes() {
    return 2 * PQ42_MMA_N_TILE_M * sizeof(block_pq4_2)
         + PQ42_MMA_N_TILE_M * 128
         + 2 * PQ42_MMA_N_TILE_N * 128
         + PQ42_MMA_N_TILE_M * sizeof(float)
         + 2 * PQ42_MMA_N_TILE_N * sizeof(float)
         + 16 * sizeof(uint2);
}

static __global__ __launch_bounds__(32 * PQ42_MMA_N_NWARPS, 2)
void mul_mat_tgemm_pq4_2_s8_mma_narrow(
        const void * __restrict__ vx,
        const block_q8_pq128_r * __restrict__ vy_q8,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t y_stride_halves,
        const int64_t dst_stride) {
#if !defined(TURING_MMA_AVAILABLE)
    (void)vx; (void)vy_q8; (void)dst; (void)ncols; (void)nrows;
    (void)ntokens; (void)y_stride_halves; (void)dst_stride;
#else
    const int n_sb    = ncols / QK_PQ4_2;
    const int block_m = (int)blockIdx.x * PQ42_MMA_N_TILE_M;
    const int block_n = (int)blockIdx.y * PQ42_MMA_N_TILE_N;

    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y; // 0..3 -> 16 rows/warp x 16 tokens
    const int tid     = warp_id * 32 + lane;

    extern __shared__ __align__(16) char smem_raw[];
    size_t off = 0;
    block_pq4_2 * raw_w_0  = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_N_TILE_M * sizeof(block_pq4_2);
    block_pq4_2 * raw_w_1  = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_N_TILE_M * sizeof(block_pq4_2);
    int         * w_i8_i32 = (int *)(smem_raw + off);         off += PQ42_MMA_N_TILE_M * 128;
    int         * a_i8_0   = (int *)(smem_raw + off);         off += PQ42_MMA_N_TILE_N * 128;
    int         * a_i8_1   = (int *)(smem_raw + off);         off += PQ42_MMA_N_TILE_N * 128;
    float       * w_scale  = (float *)(smem_raw + off);       off += PQ42_MMA_N_TILE_M * sizeof(float);
    float       * a_scale0 = (float *)(smem_raw + off);       off += PQ42_MMA_N_TILE_N * sizeof(float);
    float       * a_scale1 = (float *)(smem_raw + off);       off += PQ42_MMA_N_TILE_N * sizeof(float);
    uint2       * s_lut    = (uint2 *)(smem_raw + off);

    block_pq4_2 * raw_w[2] = { raw_w_0, raw_w_1 };
    int         * a_i8[2]  = { a_i8_0,  a_i8_1 };
    float       * a_sc[2]  = { a_scale0, a_scale1 };
    int4        * w_i8_v4  = (int4 *)w_i8_i32;

    pq4_2_load_lut_smem(s_lut, tid);

    const block_pq4_2 * w_base = (const block_pq4_2 *)vx;
    const char * rw_gptr[5];
    int          rw_soff[5];
    bool         rw_valid[5];
    #pragma unroll
    for (int k = 0; k < 5; k++) {
        const int idx = tid + k * 128;
        if (idx < PQ42_MMA_N_TILE_M * 9) {
            const int r = idx / 9;
            const int c = idx - r * 9;
            const int abs_row = block_m + r;
            rw_valid[k] = abs_row < nrows;
            rw_gptr[k]  = rw_valid[k] ? ((const char *)(w_base + (int64_t)abs_row * n_sb) + c * 16) : nullptr;
            rw_soff[k]  = r * (int)sizeof(block_pq4_2) + c * 16;
        } else {
            rw_valid[k] = false;
            rw_gptr[k]  = nullptr;
            rw_soff[k]  = 0;
        }
    }

    // 16 tokens x 8 chunks = 128 chunks (1 chunk per thread).
    const int a_tok  = tid >> 3;
    const int a_c16  = tid & 7;
    const bool a_val = (block_n + a_tok) < ntokens;
    const block_q8_pq128_r * a_row = a_val ? (vy_q8 + (int64_t)(block_n + a_tok) * y_stride_halves) : nullptr;
    const int a_swz  = a_tok * 8 + (a_c16 ^ (a_tok & 7));

    auto copy_raw_w = [&](const int stage, const int sb_idx) {
        char * dst_base = (char *)raw_w[stage];
        const int64_t sb_off = (int64_t)sb_idx * (int64_t)sizeof(block_pq4_2);
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            if (rw_valid[k]) {
                pq4_2_copy_16B(dst_base + rw_soff[k], rw_gptr[k] + sb_off);
            }
        }
    };

    auto copy_a_half = [&](const int hbuf, const int half_idx) {
        int4 * a_v4 = (int4 *)a_i8[hbuf];
        if (a_val) {
            const block_q8_pq128_r * xb = a_row + half_idx;
            pq4_2_copy_16B(a_v4 + a_swz, ((const int4 *)xb->qs) + a_c16);
            if (a_c16 == 0) a_sc[hbuf][a_tok] = xb->d;
        } else {
            a_v4[a_swz] = make_int4(0, 0, 0, 0);
            if (a_c16 == 0) a_sc[hbuf][a_tok] = 0.0f;
        }
    };

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D[2];

    const int row_in_tile0 = lane >> 2;
    const int col_in_tile0 = (lane & 3) << 1;

    auto compute_half = [&](const int hbuf) {
        tile<16, 8, int> C[2];
        #pragma unroll
        for (int k_chunk = 0; k_chunk < 4; k_chunk++) {
            tile<16, 8, int> A;
            pq4_2_ldmatrix_A_swizzled(A, w_i8_i32, warp_id * 16, k_chunk, lane);
            #pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                tile<8, 8, int> B;
                pq4_2_ldmatrix_B_swizzled(B, a_i8[hbuf], nt * 8, k_chunk, lane);
                mma(C[nt], A, B);
            }
        }
        const float wd0 = w_scale[warp_id * 16 + 0 + row_in_tile0];
        const float wd1 = w_scale[warp_id * 16 + 8 + row_in_tile0];
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            const float ad0 = a_sc[hbuf][nt * 8 + col_in_tile0 + 0];
            const float ad1 = a_sc[hbuf][nt * 8 + col_in_tile0 + 1];
            D[nt].x[0] += (wd0 * ad0) * (float)C[nt].x[0];
            D[nt].x[1] += (wd0 * ad1) * (float)C[nt].x[1];
            D[nt].x[2] += (wd1 * ad0) * (float)C[nt].x[2];
            D[nt].x[3] += (wd1 * ad1) * (float)C[nt].x[3];
        }
    };

    if (n_sb > 0) {
        copy_raw_w(0, 0);
        copy_a_half(0, 0);
        pq4_2_cp_commit();
    }

    for (int sb = 0; sb < n_sb; sb++) {
        const int cur = sb & 1;
        const int nxt = cur ^ 1;

        pq4_2_cp_wait<0>();
        __syncthreads();

        copy_a_half(1, sb * 2 + 1);
        pq4_2_cp_commit();
        if (sb + 1 < n_sb) {
            copy_raw_w(nxt, sb + 1);
        }
        pq4_2_cp_commit();

        pq4_2_unpack_half64_to_swizzled_smem(raw_w[cur], w_i8_v4, w_scale, s_lut, 0, block_m, nrows, tid);
        __syncthreads();
        compute_half(0);

        pq4_2_cp_wait<1>();
        __syncthreads();

        if (sb + 1 < n_sb) {
            copy_a_half(0, (sb + 1) * 2);
        }
        pq4_2_cp_commit();

        pq4_2_unpack_half64_to_swizzled_smem(raw_w[cur], w_i8_v4, w_scale, s_lut, 1, block_m, nrows, tid);
        __syncthreads();
        compute_half(1);
    }

    #pragma unroll
    for (int nt = 0; nt < 2; nt++) {
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            const int out_row = block_m + warp_id * 16 + D[nt].get_i(l);
            const int out_tok = block_n + nt * 8       + D[nt].get_j(l);
            if (out_row < nrows && out_tok < ntokens) {
                dst[(int64_t)out_tok * dst_stride + out_row] = D[nt].x[l];
            }
        }
    }
#endif
}

// High-occupancy small-M narrow INT8 MMA kernel: TILE_M=32, TILE_N=16, TILE_K=256, 4 warps (2 M x 2 N), 17.8 KB SMEM -> 4+ CTAs/SM.
// Doubles CTA count for small-nrows dense GEMMs (e.g. ffn_gate_shexp / ffn_up_shexp / attn_k / attn_v with nrows <= 512, ntokens >= 32).
#define PQ42_MMA_M32_TILE_M  32
#define PQ42_MMA_M32_TILE_N  16
#define PQ42_MMA_M32_NWARPS   4

static constexpr size_t pq4_2_mma_m32n16_smem_bytes() {
    return 2 * PQ42_MMA_M32_TILE_M * sizeof(block_pq4_2)
         + PQ42_MMA_M32_TILE_M * 128
         + 2 * PQ42_MMA_M32_TILE_N * 128
         + PQ42_MMA_M32_TILE_M * sizeof(float)
         + 2 * PQ42_MMA_M32_TILE_N * sizeof(float)
         + 16 * sizeof(uint2);
}

static __global__ __launch_bounds__(32 * PQ42_MMA_M32_NWARPS, 4)
void mul_mat_tgemm_pq4_2_s8_mma_m32n16(
        const void * __restrict__ vx,
        const block_q8_pq128_r * __restrict__ vy_q8,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t y_stride_halves,
        const int64_t dst_stride) {
#if !defined(TURING_MMA_AVAILABLE)
    (void)vx; (void)vy_q8; (void)dst; (void)ncols; (void)nrows;
    (void)ntokens; (void)y_stride_halves; (void)dst_stride;
#else
    const int n_sb    = ncols / QK_PQ4_2;
    const int block_m = (int)blockIdx.x * PQ42_MMA_M32_TILE_M;
    const int block_n = (int)blockIdx.y * PQ42_MMA_M32_TILE_N;

    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y; // 0..3 -> 2 M x 2 N
    const int warp_m  = warp_id & 1; // 0..1 -> 16 rows/warp
    const int warp_n  = warp_id >> 1;// 0..1 -> 8 tokens/warp
    const int tid     = warp_id * 32 + lane;

    extern __shared__ __align__(16) char smem_raw[];
    size_t off = 0;
    block_pq4_2 * raw_w_0  = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_M32_TILE_M * sizeof(block_pq4_2);
    block_pq4_2 * raw_w_1  = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_M32_TILE_M * sizeof(block_pq4_2);
    int         * w_i8_i32 = (int *)(smem_raw + off);         off += PQ42_MMA_M32_TILE_M * 128;
    int         * a_i8_0   = (int *)(smem_raw + off);         off += PQ42_MMA_M32_TILE_N * 128;
    int         * a_i8_1   = (int *)(smem_raw + off);         off += PQ42_MMA_M32_TILE_N * 128;
    float       * w_scale  = (float *)(smem_raw + off);       off += PQ42_MMA_M32_TILE_M * sizeof(float);
    float       * a_scale0 = (float *)(smem_raw + off);       off += PQ42_MMA_M32_TILE_N * sizeof(float);
    float       * a_scale1 = (float *)(smem_raw + off);       off += PQ42_MMA_M32_TILE_N * sizeof(float);
    uint2       * s_lut    = (uint2 *)(smem_raw + off);

    block_pq4_2 * raw_w[2] = { raw_w_0, raw_w_1 };
    int         * a_i8[2]  = { a_i8_0,  a_i8_1 };
    float       * a_sc[2]  = { a_scale0, a_scale1 };
    int4        * w_i8_v4  = (int4 *)w_i8_i32;

    pq4_2_load_lut_smem(s_lut, tid);

    const block_pq4_2 * w_base = (const block_pq4_2 *)vx;
    // 32 rows x 9 chunks = 288 chunks across 128 threads -> 3 iterations.
    const char * rw_gptr[3];
    int          rw_soff[3];
    bool         rw_valid[3];
    #pragma unroll
    for (int k = 0; k < 3; k++) {
        const int idx = tid + k * 128;
        if (idx < PQ42_MMA_M32_TILE_M * 9) {
            const int r = idx / 9;
            const int c = idx - r * 9;
            const int abs_row = block_m + r;
            rw_valid[k] = abs_row < nrows;
            rw_gptr[k]  = rw_valid[k] ? ((const char *)(w_base + (int64_t)abs_row * n_sb) + c * 16) : nullptr;
            rw_soff[k]  = r * (int)sizeof(block_pq4_2) + c * 16;
        } else {
            rw_valid[k] = false;
            rw_gptr[k]  = nullptr;
            rw_soff[k]  = 0;
        }
    }

    const int a_tok  = tid >> 3;
    const int a_c16  = tid & 7;
    const bool a_val = (block_n + a_tok) < ntokens;
    const block_q8_pq128_r * a_row = a_val ? (vy_q8 + (int64_t)(block_n + a_tok) * y_stride_halves) : nullptr;
    const int a_swz  = a_tok * 8 + (a_c16 ^ (a_tok & 7));

    auto copy_raw_w = [&](const int stage, const int sb_idx) {
        char * dst_base = (char *)raw_w[stage];
        const int64_t sb_off = (int64_t)sb_idx * (int64_t)sizeof(block_pq4_2);
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            if (rw_valid[k]) {
                pq4_2_copy_16B(dst_base + rw_soff[k], rw_gptr[k] + sb_off);
            }
        }
    };

    auto copy_a_half = [&](const int hbuf, const int half_idx) {
        int4 * a_v4 = (int4 *)a_i8[hbuf];
        if (a_val) {
            const block_q8_pq128_r * xb = a_row + half_idx;
            pq4_2_copy_16B(a_v4 + a_swz, ((const int4 *)xb->qs) + a_c16);
            if (a_c16 == 0) a_sc[hbuf][a_tok] = xb->d;
        } else {
            a_v4[a_swz] = make_int4(0, 0, 0, 0);
            if (a_c16 == 0) a_sc[hbuf][a_tok] = 0.0f;
        }
    };

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D;

    const int row_in_tile0 = lane >> 2;
    const int col_in_tile0 = (lane & 3) << 1;

    auto compute_half = [&](const int hbuf) {
        tile<16, 8, int> C;
        #pragma unroll
        for (int k_chunk = 0; k_chunk < 4; k_chunk++) {
            tile<16, 8, int> A;
            tile<8, 8, int>  B;
            pq4_2_ldmatrix_A_swizzled(A, w_i8_i32,   warp_m * 16, k_chunk, lane);
            pq4_2_ldmatrix_B_swizzled(B, a_i8[hbuf], warp_n * 8,  k_chunk, lane);
            mma(C, A, B);
        }
        const float wd0 = w_scale[warp_m * 16 + 0 + row_in_tile0];
        const float wd1 = w_scale[warp_m * 16 + 8 + row_in_tile0];
        const float ad0 = a_sc[hbuf][warp_n * 8 + col_in_tile0 + 0];
        const float ad1 = a_sc[hbuf][warp_n * 8 + col_in_tile0 + 1];
        D.x[0] += (wd0 * ad0) * (float)C.x[0];
        D.x[1] += (wd0 * ad1) * (float)C.x[1];
        D.x[2] += (wd1 * ad0) * (float)C.x[2];
        D.x[3] += (wd1 * ad1) * (float)C.x[3];
    };

    if (n_sb > 0) {
        copy_raw_w(0, 0);
        copy_a_half(0, 0);
        pq4_2_cp_commit();
    }

    for (int sb = 0; sb < n_sb; sb++) {
        const int cur = sb & 1;
        const int nxt = cur ^ 1;

        pq4_2_cp_wait<0>();
        __syncthreads();

        copy_a_half(1, sb * 2 + 1);
        pq4_2_cp_commit();
        if (sb + 1 < n_sb) {
            copy_raw_w(nxt, sb + 1);
        }
        pq4_2_cp_commit();

        pq4_2_unpack_half32_to_swizzled_smem(raw_w[cur], w_i8_v4, w_scale, s_lut, 0, block_m, nrows, tid);
        __syncthreads();
        compute_half(0);

        pq4_2_cp_wait<1>();
        __syncthreads();

        if (sb + 1 < n_sb) {
            copy_a_half(0, (sb + 1) * 2);
        }
        pq4_2_cp_commit();

        pq4_2_unpack_half32_to_swizzled_smem(raw_w[cur], w_i8_v4, w_scale, s_lut, 1, block_m, nrows, tid);
        __syncthreads();
        compute_half(1);
    }

    #pragma unroll
    for (int l = 0; l < 4; l++) {
        const int out_row = block_m + warp_m * 16 + D.get_i(l);
        const int out_tok = block_n + warp_n * 8  + D.get_j(l);
        if (out_row < nrows && out_tok < ntokens) {
            dst[(int64_t)out_tok * dst_stride + out_row] = D.x[l];
        }
    }
#endif
}

// Fused dense gate+up+SwiGLU/GeGLU INT8 MMA kernel: TILE_M=32, TILE_N=16, 4 warps (2 M x 2 N), 17.8 KB SMEM -> 4+ CTAs/SM.
// Shares a single q8_buf quantization and activation SMEM load across both gate and up projections.
template <bool IS_SWIGLU>
static __global__ __launch_bounds__(32 * PQ42_MMA_M32_NWARPS, 4)
void mul_mat_tgemm_pq4_2_s8_mma_m32n16_glu(
        const void * __restrict__ vx_gate,
        const void * __restrict__ vx_up,
        const block_q8_pq128_r * __restrict__ vy_q8,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t y_stride_halves,
        const int64_t dst_stride) {
#if !defined(TURING_MMA_AVAILABLE)
    (void)vx_gate; (void)vx_up; (void)vy_q8; (void)dst; (void)ncols; (void)nrows;
    (void)ntokens; (void)y_stride_halves; (void)dst_stride;
#else
    const int n_sb    = ncols / QK_PQ4_2;
    const int block_m = (int)blockIdx.x * PQ42_MMA_M32_TILE_M;
    const int block_n = (int)blockIdx.y * PQ42_MMA_M32_TILE_N;

    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y; // 0..3 -> 2 M x 2 N
    const int warp_m  = warp_id & 1; // 0..1 -> 16 rows/warp
    const int warp_n  = warp_id >> 1;// 0..1 -> 8 tokens/warp
    const int tid     = warp_id * 32 + lane;

    extern __shared__ __align__(16) char smem_raw[];
    size_t off = 0;
    block_pq4_2 * raw_w_0  = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_M32_TILE_M * sizeof(block_pq4_2);
    block_pq4_2 * raw_w_1  = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_M32_TILE_M * sizeof(block_pq4_2);
    int         * w_i8_i32 = (int *)(smem_raw + off);         off += PQ42_MMA_M32_TILE_M * 128;
    int         * a_i8_0   = (int *)(smem_raw + off);         off += PQ42_MMA_M32_TILE_N * 128;
    int         * a_i8_1   = (int *)(smem_raw + off);         off += PQ42_MMA_M32_TILE_N * 128;
    float       * w_scale  = (float *)(smem_raw + off);       off += PQ42_MMA_M32_TILE_M * sizeof(float);
    float       * a_scale0 = (float *)(smem_raw + off);       off += PQ42_MMA_M32_TILE_N * sizeof(float);
    float       * a_scale1 = (float *)(smem_raw + off);       off += PQ42_MMA_M32_TILE_N * sizeof(float);
    uint2       * s_lut    = (uint2 *)(smem_raw + off);

    block_pq4_2 * raw_w[2] = { raw_w_0, raw_w_1 }; // [0]=gate, [1]=up
    int         * a_i8[2]  = { a_i8_0,  a_i8_1 };
    float       * a_sc[2]  = { a_scale0, a_scale1 };
    int4        * w_i8_v4  = (int4 *)w_i8_i32;

    pq4_2_load_lut_smem(s_lut, tid);

    const block_pq4_2 * wg_base = (const block_pq4_2 *)vx_gate;
    const block_pq4_2 * wu_base = (const block_pq4_2 *)vx_up;
    const char * rwg_gptr[3];
    const char * rwu_gptr[3];
    int          rw_soff[3];
    bool         rw_valid[3];
    #pragma unroll
    for (int k = 0; k < 3; k++) {
        const int idx = tid + k * 128;
        if (idx < PQ42_MMA_M32_TILE_M * 9) {
            const int r = idx / 9;
            const int c = idx - r * 9;
            const int abs_row = block_m + r;
            rw_valid[k] = abs_row < nrows;
            rwg_gptr[k] = rw_valid[k] ? ((const char *)(wg_base + (int64_t)abs_row * n_sb) + c * 16) : nullptr;
            rwu_gptr[k] = rw_valid[k] ? ((const char *)(wu_base + (int64_t)abs_row * n_sb) + c * 16) : nullptr;
            rw_soff[k]  = r * (int)sizeof(block_pq4_2) + c * 16;
        } else {
            rw_valid[k] = false;
            rwg_gptr[k] = nullptr;
            rwu_gptr[k] = nullptr;
            rw_soff[k]  = 0;
        }
    }

    const int a_tok  = tid >> 3;
    const int a_c16  = tid & 7;
    const bool a_val = (block_n + a_tok) < ntokens;
    const block_q8_pq128_r * a_row = a_val ? (vy_q8 + (int64_t)(block_n + a_tok) * y_stride_halves) : nullptr;
    const int a_swz  = a_tok * 8 + (a_c16 ^ (a_tok & 7));

    auto copy_raw_w_g = [&](const int sb_idx) {
        char * dst_base = (char *)raw_w[0];
        const int64_t sb_off = (int64_t)sb_idx * (int64_t)sizeof(block_pq4_2);
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            if (rw_valid[k]) {
                pq4_2_copy_16B(dst_base + rw_soff[k], rwg_gptr[k] + sb_off);
            }
        }
    };
    auto copy_raw_w_u = [&](const int sb_idx) {
        char * dst_base = (char *)raw_w[1];
        const int64_t sb_off = (int64_t)sb_idx * (int64_t)sizeof(block_pq4_2);
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            if (rw_valid[k]) {
                pq4_2_copy_16B(dst_base + rw_soff[k], rwu_gptr[k] + sb_off);
            }
        }
    };
    auto copy_a_half = [&](const int hbuf, const int half_idx) {
        int4 * a_v4 = (int4 *)a_i8[hbuf];
        if (a_val) {
            const block_q8_pq128_r * xb = a_row + half_idx;
            pq4_2_copy_16B(a_v4 + a_swz, ((const int4 *)xb->qs) + a_c16);
            if (a_c16 == 0) a_sc[hbuf][a_tok] = xb->d;
        } else {
            a_v4[a_swz] = make_int4(0, 0, 0, 0);
            if (a_c16 == 0) a_sc[hbuf][a_tok] = 0.0f;
        }
    };

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D_gate;
    tile<16, 8, float> D_up;

    const int row_in_tile0 = lane >> 2;
    const int col_in_tile0 = (lane & 3) << 1;

    auto compute_half = [&](tile<16, 8, float> & D_acc, const int hbuf) {
        tile<16, 8, int> C;
        #pragma unroll
        for (int k_chunk = 0; k_chunk < 4; k_chunk++) {
            tile<16, 8, int> A;
            tile<8, 8, int>  B;
            pq4_2_ldmatrix_A_swizzled(A, w_i8_i32,   warp_m * 16, k_chunk, lane);
            pq4_2_ldmatrix_B_swizzled(B, a_i8[hbuf], warp_n * 8,  k_chunk, lane);
            mma(C, A, B);
        }
        const float wd0 = w_scale[warp_m * 16 + 0 + row_in_tile0];
        const float wd1 = w_scale[warp_m * 16 + 8 + row_in_tile0];
        const float ad0 = a_sc[hbuf][warp_n * 8 + col_in_tile0 + 0];
        const float ad1 = a_sc[hbuf][warp_n * 8 + col_in_tile0 + 1];
        D_acc.x[0] += (wd0 * ad0) * (float)C.x[0];
        D_acc.x[1] += (wd0 * ad1) * (float)C.x[1];
        D_acc.x[2] += (wd1 * ad0) * (float)C.x[2];
        D_acc.x[3] += (wd1 * ad1) * (float)C.x[3];
    };

    if (n_sb > 0) {
        copy_raw_w_g(0);
        copy_a_half(0, 0);
        pq4_2_cp_commit();
        copy_raw_w_u(0);
        pq4_2_cp_commit();
    }

    for (int sb = 0; sb < n_sb; sb++) {
        pq4_2_cp_wait<1>();
        __syncthreads();

        copy_a_half(1, sb * 2 + 1);
        pq4_2_cp_commit();

        pq4_2_unpack_half32_to_swizzled_smem(raw_w[0], w_i8_v4, w_scale, s_lut, 0, block_m, nrows, tid);
        __syncthreads();
        compute_half(D_gate, 0);

        pq4_2_cp_wait<1>();
        __syncthreads();

        pq4_2_unpack_half32_to_swizzled_smem(raw_w[1], w_i8_v4, w_scale, s_lut, 0, block_m, nrows, tid);
        __syncthreads();
        compute_half(D_up, 0);

        pq4_2_cp_wait<0>();
        __syncthreads();

        pq4_2_unpack_half32_to_swizzled_smem(raw_w[0], w_i8_v4, w_scale, s_lut, 1, block_m, nrows, tid);
        __syncthreads();
        if (sb + 1 < n_sb) {
            copy_raw_w_g(sb + 1);
            copy_a_half(0, (sb + 1) * 2);
            pq4_2_cp_commit();
        }
        compute_half(D_gate, 1);
        __syncthreads();

        pq4_2_unpack_half32_to_swizzled_smem(raw_w[1], w_i8_v4, w_scale, s_lut, 1, block_m, nrows, tid);
        __syncthreads();
        if (sb + 1 < n_sb) {
            copy_raw_w_u(sb + 1);
            pq4_2_cp_commit();
        }
        compute_half(D_up, 1);
    }

    #pragma unroll
    for (int l = 0; l < 4; l++) {
        const int out_row = block_m + warp_m * 16 + D_gate.get_i(l);
        const int out_tok = block_n + warp_n * 8  + D_gate.get_j(l);
        if (out_row < nrows && out_tok < ntokens) {
            const float g_val = D_gate.x[l];
            const float u_val = D_up.x[l];
            float out_val;
            if constexpr (IS_SWIGLU) {
                out_val = (g_val / (1.0f + expf(-g_val))) * u_val;
            } else {
                out_val = ggml_cuda_op_gelu_single(g_val) * u_val;
            }
            dst[(int64_t)out_tok * dst_stride + out_row] = out_val;
        }
    }
#endif
}

// ============================================================================
// High-Occupancy Grouped Warp-Streaming DP4A TILE_N=8 MoE Kernels
//   - Target: low tokens/expert (avg <= 8, e.g. Qwen4-35B-A3B N=128, E=256, k=8)
//   - ~224B SMEM, zero __syncthreads() in K-loop, __ldcs weight streaming (preserves L2 for q8_buf)
//   - 2D grid (max_n_ntiles, n_m) shares identical 1D tile list between gate+up and down(+wsum)
// ============================================================================
#define PQ42_DP4A_GN8_TILE_N         8
#define PQ42_DP4A_GN8_NWARPS         4
#define PQ42_DP4A_GN8_SWIGLU_TILE_M  4
#define PQ42_DP4A_GN8_DOWN_TILE_M    8

static __device__ __forceinline__ uint4 pq4_2_ldcs_u4(const uint4 * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __ldcs(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ void pq4_2_unpack_block32_ldcs(
        const block_pq4_2 * __restrict__ blk,
        const int sub_in_sb,
        const int half_b,
        const int pair,
        const uint2 * __restrict__ s_lut,
        float & d_w,
        int & w0, int & w1, int & w2, int & w3,
        int & w4, int & w5, int & w6, int & w7) {
    const uint4 hdr        = pq4_2_ldcs_u4((const uint4 *)blk);
    d_w                    = __uint_as_float(half_b ? hdr.y : hdr.x);
    const uint32_t sc_word = half_b ? hdr.w : hdr.z;
    const uint4 w_qs       = pq4_2_ldcs_u4(((const uint4 *)blk->qs) + sub_in_sb);
    const uint2 la         = s_lut[(sc_word >> (8 * pair))     & 0xFu];
    const uint2 lb         = s_lut[(sc_word >> (8 * pair + 4)) & 0xFu];
    w0 = pq4_2_unpack_lo(w_qs.x, la);
    w1 = pq4_2_unpack_lo(w_qs.y, la);
    w2 = pq4_2_unpack_hi(w_qs.x, la);
    w3 = pq4_2_unpack_hi(w_qs.y, la);
    w4 = pq4_2_unpack_lo(w_qs.z, lb);
    w5 = pq4_2_unpack_lo(w_qs.w, lb);
    w6 = pq4_2_unpack_hi(w_qs.z, lb);
    w7 = pq4_2_unpack_hi(w_qs.w, lb);
}

static __global__ __launch_bounds__(32 * PQ42_DP4A_GN8_NWARPS, 8)
void mul_mat_id_pq4_2_dp4a_grouped_n8_swiglu(
        const void * __restrict__ vx_gate,
        const void * __restrict__ vx_up,
        const block_q8_pq128_r * __restrict__ vy_q8,
        float * __restrict__ dst,
        const pq4_2_mma_tile_desc * __restrict__ tiles,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const int ncols,
        const int nrows,
        const int64_t stride_expert_bytes_gate,
        const int64_t stride_expert_bytes_up,
        const int64_t y_stride_halves,
        const int64_t dst_stride_col,
        const int64_t dst_stride_tok,
        const int32_t * __restrict__ d_n_tiles) {
    const int nt_idx = (int)blockIdx.x;
    if (nt_idx >= *d_n_tiles) {
        return;
    }

    const pq4_2_mma_tile_desc desc = tiles[nt_idx];
    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int tid     = warp_id * 32 + lane;
    const int tc      = desc.tok_count; // 1..8

    __shared__ uint2   s_lut[16];
    __shared__ int32_t s_tok_idx[PQ42_DP4A_GN8_TILE_N];
    __shared__ int32_t s_slot_idx[PQ42_DP4A_GN8_TILE_N];

    pq4_2_load_lut_smem(s_lut, tid);
    if (tid < tc) {
        s_tok_idx[tid]  = sorted_t[desc.tok_offset + tid];
        s_slot_idx[tid] = sorted_s[desc.tok_offset + tid];
    }
    __syncthreads();

    const int row = (int)blockIdx.y * PQ42_DP4A_GN8_SWIGLU_TILE_M + warp_id;
    if (row >= nrows) {
        return;
    }

    const int n_sb      = ncols / QK_PQ4_2;
    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    const block_pq4_2 * x_gate = (const block_pq4_2 *)((const char *)vx_gate + (int64_t)desc.expert_id * stride_expert_bytes_gate)
                               + (int64_t)row * n_sb;
    const block_pq4_2 * x_up   = (const block_pq4_2 *)((const char *)vx_up   + (int64_t)desc.expert_id * stride_expert_bytes_up)
                               + (int64_t)row * n_sb;

    float sum_gate[PQ42_DP4A_GN8_TILE_N];
    float sum_up[PQ42_DP4A_GN8_TILE_N];
    #pragma unroll
    for (int t = 0; t < PQ42_DP4A_GN8_TILE_N; t++) {
        sum_gate[t] = 0.0f;
        sum_up[t]   = 0.0f;
    }

    for (int ib = lane >> 3; ib < n_sb; ib += 4) {
        float dg, du;
        int wg0, wg1, wg2, wg3, wg4, wg5, wg6, wg7;
        int wu0, wu1, wu2, wu3, wu4, wu5, wu6, wu7;
        pq4_2_unpack_block32_ldcs(x_gate + ib, sub_in_sb, half_b, pair, s_lut, dg,
                                  wg0, wg1, wg2, wg3, wg4, wg5, wg6, wg7);
        pq4_2_unpack_block32_ldcs(x_up   + ib, sub_in_sb, half_b, pair, s_lut, du,
                                  wu0, wu1, wu2, wu3, wu4, wu5, wu6, wu7);

        #pragma unroll
        for (int t = 0; t < PQ42_DP4A_GN8_TILE_N; t++) {
            if (t < tc) {
                const int tok = s_tok_idx[t];
                const block_q8_pq128_r * xb = vy_q8 + (int64_t)tok * y_stride_halves + ib * 2 + half_b;
                const float d_x = xb->d;
                const int4 x0   = ((const int4 *)xb->qs)[2 * pair + 0];
                const int4 x1   = ((const int4 *)xb->qs)[2 * pair + 1];

                int32_t ig = ggml_cuda_dp4a(wg0, x0.x, 0);
                ig = ggml_cuda_dp4a(wg1, x0.y, ig);
                ig = ggml_cuda_dp4a(wg2, x0.z, ig);
                ig = ggml_cuda_dp4a(wg3, x0.w, ig);
                ig = ggml_cuda_dp4a(wg4, x1.x, ig);
                ig = ggml_cuda_dp4a(wg5, x1.y, ig);
                ig = ggml_cuda_dp4a(wg6, x1.z, ig);
                ig = ggml_cuda_dp4a(wg7, x1.w, ig);
                sum_gate[t] += (dg * d_x) * (float)ig;

                int32_t iu = ggml_cuda_dp4a(wu0, x0.x, 0);
                iu = ggml_cuda_dp4a(wu1, x0.y, iu);
                iu = ggml_cuda_dp4a(wu2, x0.z, iu);
                iu = ggml_cuda_dp4a(wu3, x0.w, iu);
                iu = ggml_cuda_dp4a(wu4, x1.x, iu);
                iu = ggml_cuda_dp4a(wu5, x1.y, iu);
                iu = ggml_cuda_dp4a(wu6, x1.z, iu);
                iu = ggml_cuda_dp4a(wu7, x1.w, iu);
                sum_up[t] += (du * d_x) * (float)iu;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < PQ42_DP4A_GN8_TILE_N; t++) {
        if (t < tc) {
            float sg = sum_gate[t];
            float su = sum_up[t];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sg += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sg, offset);
                su += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, su, offset);
            }
            if (lane == 0) {
                const int tok  = s_tok_idx[t];
                const int slot = s_slot_idx[t];
                dst[(int64_t)tok * dst_stride_tok + (int64_t)slot * dst_stride_col + row] =
                    (sg / (1.0f + expf(-sg))) * su;
            }
        }
    }
}

template <bool FUSED_WSUM>
static __global__ __launch_bounds__(32 * PQ42_DP4A_GN8_NWARPS, 8)
void mul_mat_id_pq4_2_dp4a_grouped_n8(
        const void * __restrict__ vx,
        const block_q8_pq128_r * __restrict__ vy_q8,
        float * __restrict__ dst,
        const pq4_2_mma_tile_desc * __restrict__ tiles,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const bool direct_tok_src,
        const int ncols,
        const int nrows,
        const int64_t stride_expert_bytes,
        const int64_t y_stride_halves,
        const int64_t dst_stride_col,
        const int64_t dst_stride_tok,
        const int32_t * __restrict__ d_n_tiles,
        const char * __restrict__ router_w_bytes,
        const size_t w_nb_slot,
        const size_t w_nb_tok) {
    const int nt_idx = (int)blockIdx.x;
    if (nt_idx >= *d_n_tiles) {
        return;
    }

    const pq4_2_mma_tile_desc desc = tiles[nt_idx];
    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int tid     = warp_id * 32 + lane;
    const int tc      = desc.tok_count; // 1..8

    __shared__ uint2   s_lut[16];
    __shared__ int32_t s_tok_idx[PQ42_DP4A_GN8_TILE_N];
    __shared__ int32_t s_slot_idx[PQ42_DP4A_GN8_TILE_N];
    __shared__ float   s_router_w[PQ42_DP4A_GN8_TILE_N];

    pq4_2_load_lut_smem(s_lut, tid);
    if (tid < tc) {
        const int32_t t = sorted_t[desc.tok_offset + tid];
        const int32_t s = sorted_s[desc.tok_offset + tid];
        s_tok_idx[tid]  = t;
        s_slot_idx[tid] = s;
        if constexpr (FUSED_WSUM) {
            s_router_w[tid] = *(const float *)(router_w_bytes + (size_t)s * w_nb_slot + (size_t)t * w_nb_tok);
        }
    }
    __syncthreads();

    const int row0 = ((int)blockIdx.y * PQ42_DP4A_GN8_NWARPS + warp_id) * 2;
    if (row0 >= nrows) {
        return;
    }

    const int n_sb = ncols / QK_PQ4_2;
    const block_pq4_2 * x_expert = (const block_pq4_2 *)((const char *)vx + (int64_t)desc.expert_id * stride_expert_bytes);

    // Fast path for ncols == 512 (n_sb == 2, e.g. Qwen4-35B-A3B down_proj):
    // 16 lanes cover a full 512-element row in ONE pass (lanes 0..15 -> row0, lanes 16..31 -> row1).
    if (n_sb == 2) {
        const int half_w    = lane >> 4;     // 0 or 1
        const int hlane     = lane & 15;     // 0..15
        const int ib        = hlane >> 3;    // 0 or 1
        const int sub_in_sb = hlane & 7;     // 0..7
        const int half_b    = sub_in_sb >> 2;// 0 or 1
        const int pair      = sub_in_sb & 3; // 0..3
        const int row_my    = row0 + half_w;

        float sum[PQ42_DP4A_GN8_TILE_N];
        #pragma unroll
        for (int t = 0; t < PQ42_DP4A_GN8_TILE_N; t++) {
            sum[t] = 0.0f;
        }

        if (row_my < nrows) {
            float d_w;
            int w0, w1, w2, w3, w4, w5, w6, w7;
            pq4_2_unpack_block32_ldcs(x_expert + (int64_t)row_my * 2 + ib, sub_in_sb, half_b, pair, s_lut, d_w,
                                      w0, w1, w2, w3, w4, w5, w6, w7);

            #pragma unroll
            for (int t = 0; t < PQ42_DP4A_GN8_TILE_N; t++) {
                if (t < tc) {
                    const int q8_row = direct_tok_src ? s_tok_idx[t] : (desc.tok_offset + t);
                    const block_q8_pq128_r * xb = vy_q8 + (int64_t)q8_row * y_stride_halves + ib * 2 + half_b;
                    const float d_x = xb->d;
                    const int4 x0   = ((const int4 *)xb->qs)[2 * pair + 0];
                    const int4 x1   = ((const int4 *)xb->qs)[2 * pair + 1];

                    int32_t isum = ggml_cuda_dp4a(w0, x0.x, 0);
                    isum = ggml_cuda_dp4a(w1, x0.y, isum);
                    isum = ggml_cuda_dp4a(w2, x0.z, isum);
                    isum = ggml_cuda_dp4a(w3, x0.w, isum);
                    isum = ggml_cuda_dp4a(w4, x1.x, isum);
                    isum = ggml_cuda_dp4a(w5, x1.y, isum);
                    isum = ggml_cuda_dp4a(w6, x1.z, isum);
                    isum = ggml_cuda_dp4a(w7, x1.w, isum);
                    sum[t] = (d_w * d_x) * (float)isum;
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < PQ42_DP4A_GN8_TILE_N; t++) {
            if (t < tc) {
                float val = sum[t];
                #pragma unroll
                for (int offset = 8; offset > 0; offset >>= 1) {
                    val += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, val, offset);
                }
                if (hlane == 0 && row_my < nrows) {
                    const int tok = s_tok_idx[t];
                    if constexpr (FUSED_WSUM) {
                        atomicAdd(&dst[(int64_t)tok * dst_stride_tok + row_my], val * s_router_w[t]);
                    } else {
                        const int slot = s_slot_idx[t];
                        dst[(int64_t)tok * dst_stride_tok + (int64_t)slot * dst_stride_col + row_my] = val;
                    }
                }
            }
        }
        return;
    }

    const int row1      = row0 + 1;
    const bool has_row1 = row1 < nrows;
    const block_pq4_2 * x_row0 = x_expert + (int64_t)row0 * n_sb;
    const block_pq4_2 * x_row1 = has_row1 ? (x_row0 + n_sb) : x_row0;

    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    float sum0[PQ42_DP4A_GN8_TILE_N];
    float sum1[PQ42_DP4A_GN8_TILE_N];
    #pragma unroll
    for (int t = 0; t < PQ42_DP4A_GN8_TILE_N; t++) {
        sum0[t] = 0.0f;
        sum1[t] = 0.0f;
    }

    for (int ib = lane >> 3; ib < n_sb; ib += 4) {
        float d0;
        int w0_0, w0_1, w0_2, w0_3, w0_4, w0_5, w0_6, w0_7;
        pq4_2_unpack_block32_ldcs(x_row0 + ib, sub_in_sb, half_b, pair, s_lut, d0,
                                  w0_0, w0_1, w0_2, w0_3, w0_4, w0_5, w0_6, w0_7);

        float d1 = 0.0f;
        int w1_0 = 0, w1_1 = 0, w1_2 = 0, w1_3 = 0, w1_4 = 0, w1_5 = 0, w1_6 = 0, w1_7 = 0;
        if (has_row1) {
            pq4_2_unpack_block32_ldcs(x_row1 + ib, sub_in_sb, half_b, pair, s_lut, d1,
                                      w1_0, w1_1, w1_2, w1_3, w1_4, w1_5, w1_6, w1_7);
        }

        #pragma unroll
        for (int t = 0; t < PQ42_DP4A_GN8_TILE_N; t++) {
            if (t < tc) {
                const int q8_row = direct_tok_src ? s_tok_idx[t] : (desc.tok_offset + t);
                const block_q8_pq128_r * xb = vy_q8 + (int64_t)q8_row * y_stride_halves + ib * 2 + half_b;
                const float d_x = xb->d;
                const int4 x0   = ((const int4 *)xb->qs)[2 * pair + 0];
                const int4 x1   = ((const int4 *)xb->qs)[2 * pair + 1];

                int32_t i0 = ggml_cuda_dp4a(w0_0, x0.x, 0);
                i0 = ggml_cuda_dp4a(w0_1, x0.y, i0);
                i0 = ggml_cuda_dp4a(w0_2, x0.z, i0);
                i0 = ggml_cuda_dp4a(w0_3, x0.w, i0);
                i0 = ggml_cuda_dp4a(w0_4, x1.x, i0);
                i0 = ggml_cuda_dp4a(w0_5, x1.y, i0);
                i0 = ggml_cuda_dp4a(w0_6, x1.z, i0);
                i0 = ggml_cuda_dp4a(w0_7, x1.w, i0);
                sum0[t] += (d0 * d_x) * (float)i0;

                if (has_row1) {
                    int32_t i1 = ggml_cuda_dp4a(w1_0, x0.x, 0);
                    i1 = ggml_cuda_dp4a(w1_1, x0.y, i1);
                    i1 = ggml_cuda_dp4a(w1_2, x0.z, i1);
                    i1 = ggml_cuda_dp4a(w1_3, x0.w, i1);
                    i1 = ggml_cuda_dp4a(w1_4, x1.x, i1);
                    i1 = ggml_cuda_dp4a(w1_5, x1.y, i1);
                    i1 = ggml_cuda_dp4a(w1_6, x1.z, i1);
                    i1 = ggml_cuda_dp4a(w1_7, x1.w, i1);
                    sum1[t] += (d1 * d_x) * (float)i1;
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < PQ42_DP4A_GN8_TILE_N; t++) {
        if (t < tc) {
            float v0 = sum0[t];
            float v1 = sum1[t];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v0 += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v0, offset);
                if (has_row1) {
                    v1 += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, v1, offset);
                }
            }
            if (lane == 0) {
                const int tok = s_tok_idx[t];
                if constexpr (FUSED_WSUM) {
                    const float rw = s_router_w[t];
                    atomicAdd(&dst[(int64_t)tok * dst_stride_tok + row0], v0 * rw);
                    if (has_row1) {
                        atomicAdd(&dst[(int64_t)tok * dst_stride_tok + row1], v1 * rw);
                    }
                } else {
                    const int slot = s_slot_idx[t];
                    const int64_t base = (int64_t)tok * dst_stride_tok + (int64_t)slot * dst_stride_col;
                    dst[base + row0] = v0;
                    if (has_row1) {
                        dst[base + row1] = v1;
                    }
                }
            }
        }
    }
}

static inline bool pq4_2_moe_dp4a_enabled() {
    static const bool disabled = std::getenv("GGML_PQ42_NO_MOE_DP4A") != nullptr;
    return !disabled;
}

static inline bool pq4_2_mma_enabled() {
    static const bool disabled = std::getenv("GGML_PQ42_NO_MMA") != nullptr;
    return !disabled;
}

static inline bool pq4_2_ids_may_have_invalid(const ggml_tensor * ids, const int64_t n_experts) {
    if (!ids) return true;
    const ggml_tensor * root = ids->view_src ? ids->view_src : ids;
    if ((root->op == GGML_OP_ARGSORT || root->op == GGML_OP_TOP_K) &&
        root->src[0] && root->src[0]->ne[0] <= n_experts) {
        return false;
    }
    return true;
}

bool ggml_cuda_mul_mat_id_pq4_2_wsum_supported(
        const ggml_tensor * mm_down,
        const ggml_tensor * weights,
        const ggml_tensor * dst);

bool ggml_cuda_mul_mat_id_pq4_2_wsum_ext(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_down,
        const ggml_tensor * weights,
        const ggml_tensor * dst);

// Grouped MoE INT8 MMA kernel: TILE_M=64, TILE_N=32, TILE_K=256, 4 warps (2 M x 2 N), 35.6 KB SMEM -> 2 CTAs/SM.
// Skips warp_n == 1 when desc.tok_count <= 16.
#define PQ42_MMA_G_TILE_M   64
#define PQ42_MMA_G_TILE_N   32
#define PQ42_MMA_G_NWARPS    4

static constexpr size_t pq4_2_mma_grouped_smem_bytes() {
    return 2 * PQ42_MMA_G_TILE_M * sizeof(block_pq4_2)
         + PQ42_MMA_G_TILE_M * 128
         + 2 * PQ42_MMA_G_TILE_N * 128
         + PQ42_MMA_G_TILE_M * sizeof(float)
         + 2 * PQ42_MMA_G_TILE_N * sizeof(float)
         + 16 * sizeof(uint2)
         + PQ42_MMA_G_TILE_N * sizeof(int64_t);
}

static __global__ __launch_bounds__(32 * PQ42_MMA_G_NWARPS, 2)
void mul_mat_tgemm_pq4_2_s8_mma_grouped(
        const void * __restrict__ vx,
        const block_q8_pq128_r * __restrict__ vy_q8,
        float * __restrict__ dst,
        const pq4_2_mma_tile_desc * __restrict__ tiles,
        const int ncols,
        const int nrows,
        const int64_t stride_expert_bytes,
        const int64_t y_stride_halves,
        const int64_t dst_stride,
        const int32_t * __restrict__ d_n_tiles = nullptr,
        const int32_t * __restrict__ sorted_s = nullptr,
        const int32_t * __restrict__ sorted_t = nullptr,
        const bool direct_tok_src = false,
        const int64_t dst_stride_col = 0) {
#if !defined(TURING_MMA_AVAILABLE)
    (void)vx; (void)vy_q8; (void)dst; (void)tiles; (void)ncols; (void)nrows;
    (void)stride_expert_bytes; (void)y_stride_halves; (void)dst_stride; (void)d_n_tiles;
    (void)sorted_s; (void)sorted_t; (void)direct_tok_src; (void)dst_stride_col;
#else
    if (d_n_tiles != nullptr && (int)blockIdx.x >= *d_n_tiles) {
        return;
    }
    const pq4_2_mma_tile_desc desc = tiles[blockIdx.x];
    const int n_sb    = ncols / QK_PQ4_2;
    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int tid     = warp_id * 32 + lane;
    const int warp_m  = warp_id & 1;  // 0..1 -> 32 rows/warp
    const int warp_n  = warp_id >> 1; // 0..1 -> 16 tokens/warp
    const bool has_hi = desc.tok_count > 16;

    extern __shared__ __align__(16) char smem_raw[];
    size_t off = 0;
    block_pq4_2 * raw_w_0  = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_G_TILE_M * sizeof(block_pq4_2);
    block_pq4_2 * raw_w_1  = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_G_TILE_M * sizeof(block_pq4_2);
    int         * w_i8_i32 = (int *)(smem_raw + off);         off += PQ42_MMA_G_TILE_M * 128;
    int         * a_i8_0   = (int *)(smem_raw + off);         off += PQ42_MMA_G_TILE_N * 128;
    int         * a_i8_1   = (int *)(smem_raw + off);         off += PQ42_MMA_G_TILE_N * 128;
    float       * w_scale  = (float *)(smem_raw + off);       off += PQ42_MMA_G_TILE_M * sizeof(float);
    float       * a_scale0 = (float *)(smem_raw + off);       off += PQ42_MMA_G_TILE_N * sizeof(float);
    float       * a_scale1 = (float *)(smem_raw + off);       off += PQ42_MMA_G_TILE_N * sizeof(float);
    uint2       * s_lut    = (uint2 *)(smem_raw + off);       off += 16 * sizeof(uint2);
    int64_t     * s_dst_off = (int64_t *)(smem_raw + off);

    block_pq4_2 * raw_w[2] = { raw_w_0, raw_w_1 };
    int         * a_i8[2]  = { a_i8_0,  a_i8_1 };
    float       * a_sc[2]  = { a_scale0, a_scale1 };
    int4        * w_i8_v4  = (int4 *)w_i8_i32;

    pq4_2_load_lut_smem(s_lut, tid);
    if (sorted_s != nullptr && tid < desc.tok_count) {
        const int p = desc.tok_offset + tid;
        s_dst_off[tid] = (int64_t)sorted_s[p] * dst_stride_col + (int64_t)sorted_t[p] * dst_stride;
    }

    const block_pq4_2 * x_expert = (const block_pq4_2 *)((const char *)vx + (int64_t)desc.expert_id * stride_expert_bytes);
    const char * rw_gptr[5];
    int          rw_soff[5];
    bool         rw_valid[5];
    #pragma unroll
    for (int k = 0; k < 5; k++) {
        const int idx = tid + k * 128;
        if (idx < PQ42_MMA_G_TILE_M * 9) {
            const int r = idx / 9;
            const int c = idx - r * 9;
            const int abs_row = desc.row_offset + r;
            rw_valid[k] = abs_row < nrows;
            rw_gptr[k]  = rw_valid[k] ? ((const char *)(x_expert + (int64_t)abs_row * n_sb) + c * 16) : nullptr;
            rw_soff[k]  = r * (int)sizeof(block_pq4_2) + c * 16;
        } else {
            rw_valid[k] = false;
            rw_gptr[k]  = nullptr;
            rw_soff[k]  = 0;
        }
    }

    // 32 tokens x 8 chunks = 256 chunks / 128 threads => 2 chunks/thread.
    const int a_tok0 = tid >> 3; // 0..15
    const int a_c16  = tid & 7;  // 0..7
    const bool a_val0 = a_tok0 < desc.tok_count;
    const bool a_val1 = (a_tok0 + 16) < desc.tok_count;
    const int a_idx0 = a_val0 ? (direct_tok_src ? sorted_t[desc.tok_offset + a_tok0]      : (desc.tok_offset + a_tok0))      : 0;
    const int a_idx1 = a_val1 ? (direct_tok_src ? sorted_t[desc.tok_offset + a_tok0 + 16] : (desc.tok_offset + a_tok0 + 16)) : 0;
    const block_q8_pq128_r * a_row0 = a_val0 ? (vy_q8 + (int64_t)a_idx0 * y_stride_halves) : nullptr;
    const block_q8_pq128_r * a_row1 = a_val1 ? (vy_q8 + (int64_t)a_idx1 * y_stride_halves) : nullptr;
    const int a_swz0 = a_tok0 * 8 + (a_c16 ^ (a_tok0 & 7));
    const int a_swz1 = (a_tok0 + 16) * 8 + (a_c16 ^ (a_tok0 & 7));

    auto copy_raw_w = [&](const int stage, const int sb_idx) {
        char * dst_base = (char *)raw_w[stage];
        const int64_t sb_off = (int64_t)sb_idx * (int64_t)sizeof(block_pq4_2);
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            if (rw_valid[k]) {
                pq4_2_copy_16B(dst_base + rw_soff[k], rw_gptr[k] + sb_off);
            }
        }
    };

    auto copy_a_half = [&](const int hbuf, const int half_idx) {
        int4 * a_v4 = (int4 *)a_i8[hbuf];
        if (a_val0) {
            const block_q8_pq128_r * xb = a_row0 + half_idx;
            pq4_2_copy_16B(a_v4 + a_swz0, ((const int4 *)xb->qs) + a_c16);
            if (a_c16 == 0) a_sc[hbuf][a_tok0] = xb->d;
        } else {
            a_v4[a_swz0] = make_int4(0, 0, 0, 0);
            if (a_c16 == 0) a_sc[hbuf][a_tok0] = 0.0f;
        }
        if (has_hi) {
            if (a_val1) {
                const block_q8_pq128_r * xb = a_row1 + half_idx;
                pq4_2_copy_16B(a_v4 + a_swz1, ((const int4 *)xb->qs) + a_c16);
                if (a_c16 == 0) a_sc[hbuf][a_tok0 + 16] = xb->d;
            } else {
                a_v4[a_swz1] = make_int4(0, 0, 0, 0);
                if (a_c16 == 0) a_sc[hbuf][a_tok0 + 16] = 0.0f;
            }
        }
    };

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D[2][2];

    const int row_in_tile0 = lane >> 2;
    const int col_in_tile0 = (lane & 3) << 1;

    auto compute_half = [&](const int hbuf) {
        if (warp_n != 0 && !has_hi) return;
        tile<16, 8, int> C[2][2];
        #pragma unroll
        for (int k_chunk = 0; k_chunk < 4; k_chunk++) {
            tile<16, 8, int> A0, A1;
            pq4_2_ldmatrix_A_swizzled(A0, w_i8_i32, warp_m * 32 +  0, k_chunk, lane);
            pq4_2_ldmatrix_A_swizzled(A1, w_i8_i32, warp_m * 32 + 16, k_chunk, lane);
            #pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                tile<8, 8, int> B;
                pq4_2_ldmatrix_B_swizzled(B, a_i8[hbuf], warp_n * 16 + nt * 8, k_chunk, lane);
                mma(C[0][nt], A0, B);
                mma(C[1][nt], A1, B);
            }
        }
        const float wd00 = w_scale[warp_m * 32 +  0 + row_in_tile0];
        const float wd01 = w_scale[warp_m * 32 +  8 + row_in_tile0];
        const float wd10 = w_scale[warp_m * 32 + 16 + row_in_tile0];
        const float wd11 = w_scale[warp_m * 32 + 24 + row_in_tile0];
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            const float ad0 = a_sc[hbuf][warp_n * 16 + nt * 8 + col_in_tile0 + 0];
            const float ad1 = a_sc[hbuf][warp_n * 16 + nt * 8 + col_in_tile0 + 1];
            D[0][nt].x[0] += (wd00 * ad0) * (float)C[0][nt].x[0];
            D[0][nt].x[1] += (wd00 * ad1) * (float)C[0][nt].x[1];
            D[0][nt].x[2] += (wd01 * ad0) * (float)C[0][nt].x[2];
            D[0][nt].x[3] += (wd01 * ad1) * (float)C[0][nt].x[3];
            D[1][nt].x[0] += (wd10 * ad0) * (float)C[1][nt].x[0];
            D[1][nt].x[1] += (wd10 * ad1) * (float)C[1][nt].x[1];
            D[1][nt].x[2] += (wd11 * ad0) * (float)C[1][nt].x[2];
            D[1][nt].x[3] += (wd11 * ad1) * (float)C[1][nt].x[3];
        }
    };

    if (n_sb > 0) {
        copy_raw_w(0, 0);
        copy_a_half(0, 0);
        pq4_2_cp_commit();
    }

    for (int sb = 0; sb < n_sb; sb++) {
        const int cur = sb & 1;
        const int nxt = cur ^ 1;

        pq4_2_cp_wait<0>();
        __syncthreads();

        copy_a_half(1, sb * 2 + 1);
        pq4_2_cp_commit();
        if (sb + 1 < n_sb) {
            copy_raw_w(nxt, sb + 1);
        }
        pq4_2_cp_commit();

        pq4_2_unpack_half64_to_swizzled_smem(raw_w[cur], w_i8_v4, w_scale, s_lut, 0, desc.row_offset, nrows, tid);
        __syncthreads();
        compute_half(0);

        pq4_2_cp_wait<1>();
        __syncthreads();

        if (sb + 1 < n_sb) {
            copy_a_half(0, (sb + 1) * 2);
        }
        pq4_2_cp_commit();

        pq4_2_unpack_half64_to_swizzled_smem(raw_w[cur], w_i8_v4, w_scale, s_lut, 1, desc.row_offset, nrows, tid);
        __syncthreads();
        compute_half(1);
    }

    if (n_sb == 0) {
        __syncthreads();
    }

    if (warp_n == 0 || has_hi) {
        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            #pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                #pragma unroll
                for (int l = 0; l < 4; l++) {
                    const int out_row   = desc.row_offset + warp_m * 32 + mt * 16 + D[mt][nt].get_i(l);
                    const int local_tok = warp_n * 16 + nt * 8 + D[mt][nt].get_j(l);
                    if (out_row < nrows && local_tok < desc.tok_count) {
                        const int64_t row_off = (sorted_s != nullptr)
                            ? s_dst_off[local_tok]
                            : ((int64_t)(desc.tok_offset + local_tok) * dst_stride);
                        dst[row_off + out_row] = D[mt][nt].x[l];
                    }
                }
            }
        }
    }
#endif
}

// Narrow Grouped MoE INT8 MMA kernel: TILE_M=64, TILE_N=16, TILE_K=256, 4 warps (4 M x 1 N), 30.6 KB SMEM.
// Keeps 100% of warps active for small per-expert batches (1..16 tokens/expert, e.g. 256E/A8 at N=16..128),
// skips the second 8-token MMA half when desc.tok_count <= 8, supports direct token-index gather (n_x == 1)
// and direct scatter to dst (eliminating y_sorted buffer and scatter kernel).
#define PQ42_MMA_GN_TILE_M   64
#define PQ42_MMA_GN_TILE_N   16
#define PQ42_MMA_GN_NWARPS    4

static constexpr size_t pq4_2_mma_grouped_n16_smem_bytes() {
    return 2 * PQ42_MMA_GN_TILE_M * sizeof(block_pq4_2)
         + PQ42_MMA_GN_TILE_M * 128
         + 2 * PQ42_MMA_GN_TILE_N * 128
         + PQ42_MMA_GN_TILE_M * sizeof(float)
         + 2 * PQ42_MMA_GN_TILE_N * sizeof(float)
         + 16 * sizeof(uint2)
         + PQ42_MMA_GN_TILE_N * sizeof(int64_t);
}

static __global__ __launch_bounds__(32 * PQ42_MMA_GN_NWARPS, 2)
void mul_mat_tgemm_pq4_2_s8_mma_grouped_n16(
        const void * __restrict__ vx,
        const block_q8_pq128_r * __restrict__ vy_q8,
        float * __restrict__ dst,
        const pq4_2_mma_tile_desc * __restrict__ tiles,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const bool direct_tok_src,
        const int ncols,
        const int nrows,
        const int64_t stride_expert_bytes,
        const int64_t y_stride_halves,
        const int64_t dst_stride_col,
        const int64_t dst_stride_tok,
        const int32_t * __restrict__ d_n_tiles) {
#if !defined(TURING_MMA_AVAILABLE)
    (void)vx; (void)vy_q8; (void)dst; (void)tiles; (void)sorted_s; (void)sorted_t;
    (void)direct_tok_src; (void)ncols; (void)nrows; (void)stride_expert_bytes;
    (void)y_stride_halves; (void)dst_stride_col; (void)dst_stride_tok; (void)d_n_tiles;
#else
    if (d_n_tiles != nullptr && (int)blockIdx.x >= *d_n_tiles) {
        return;
    }
    const pq4_2_mma_tile_desc desc = tiles[blockIdx.x];
    const int n_sb    = ncols / QK_PQ4_2;
    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y; // 0..3 -> 16 rows/warp x 16 tokens
    const int tid     = warp_id * 32 + lane;
    const bool has_nt1 = desc.tok_count > 8;

    extern __shared__ __align__(16) char smem_raw[];
    size_t off = 0;
    block_pq4_2 * raw_w_0   = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_GN_TILE_M * sizeof(block_pq4_2);
    block_pq4_2 * raw_w_1   = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_GN_TILE_M * sizeof(block_pq4_2);
    int         * w_i8_i32  = (int *)(smem_raw + off);         off += PQ42_MMA_GN_TILE_M * 128;
    int         * a_i8_0    = (int *)(smem_raw + off);         off += PQ42_MMA_GN_TILE_N * 128;
    int         * a_i8_1    = (int *)(smem_raw + off);         off += PQ42_MMA_GN_TILE_N * 128;
    float       * w_scale   = (float *)(smem_raw + off);       off += PQ42_MMA_GN_TILE_M * sizeof(float);
    float       * a_scale0  = (float *)(smem_raw + off);       off += PQ42_MMA_GN_TILE_N * sizeof(float);
    float       * a_scale1  = (float *)(smem_raw + off);       off += PQ42_MMA_GN_TILE_N * sizeof(float);
    uint2       * s_lut     = (uint2 *)(smem_raw + off);       off += 16 * sizeof(uint2);
    int64_t     * s_dst_off = (int64_t *)(smem_raw + off);

    block_pq4_2 * raw_w[2] = { raw_w_0, raw_w_1 };
    int         * a_i8[2]  = { a_i8_0,  a_i8_1 };
    float       * a_sc[2]  = { a_scale0, a_scale1 };
    int4        * w_i8_v4  = (int4 *)w_i8_i32;

    pq4_2_load_lut_smem(s_lut, tid);
    if (tid < desc.tok_count) {
        const int p = desc.tok_offset + tid;
        s_dst_off[tid] = (int64_t)sorted_s[p] * dst_stride_col + (int64_t)sorted_t[p] * dst_stride_tok;
    }

    const block_pq4_2 * x_expert = (const block_pq4_2 *)((const char *)vx + (int64_t)desc.expert_id * stride_expert_bytes);
    const char * rw_gptr[5];
    int          rw_soff[5];
    bool         rw_valid[5];
    #pragma unroll
    for (int k = 0; k < 5; k++) {
        const int idx = tid + k * 128;
        if (idx < PQ42_MMA_GN_TILE_M * 9) {
            const int r = idx / 9;
            const int c = idx - r * 9;
            const int abs_row = desc.row_offset + r;
            rw_valid[k] = abs_row < nrows;
            rw_gptr[k]  = rw_valid[k] ? ((const char *)(x_expert + (int64_t)abs_row * n_sb) + c * 16) : nullptr;
            rw_soff[k]  = r * (int)sizeof(block_pq4_2) + c * 16;
        } else {
            rw_valid[k] = false;
            rw_gptr[k]  = nullptr;
            rw_soff[k]  = 0;
        }
    }

    // 16 tokens x 8 chunks = 128 chunks (1 chunk per thread).
    const int a_tok   = tid >> 3; // 0..15
    const int a_c16   = tid & 7;  // 0..7
    const bool a_val  = a_tok < desc.tok_count;
    const int a_src_i = a_val ? (direct_tok_src ? sorted_t[desc.tok_offset + a_tok] : (desc.tok_offset + a_tok)) : 0;
    const block_q8_pq128_r * a_row = a_val ? (vy_q8 + (int64_t)a_src_i * y_stride_halves) : nullptr;
    const int a_swz   = a_tok * 8 + (a_c16 ^ (a_tok & 7));

    auto copy_raw_w = [&](const int stage, const int sb_idx) {
        char * dst_base = (char *)raw_w[stage];
        const int64_t sb_off = (int64_t)sb_idx * (int64_t)sizeof(block_pq4_2);
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            if (rw_valid[k]) {
                pq4_2_copy_16B(dst_base + rw_soff[k], rw_gptr[k] + sb_off);
            }
        }
    };

    auto copy_a_half = [&](const int hbuf, const int half_idx) {
        int4 * a_v4 = (int4 *)a_i8[hbuf];
        if (a_val) {
            const block_q8_pq128_r * xb = a_row + half_idx;
            pq4_2_copy_16B(a_v4 + a_swz, ((const int4 *)xb->qs) + a_c16);
            if (a_c16 == 0) a_sc[hbuf][a_tok] = xb->d;
        } else {
            a_v4[a_swz] = make_int4(0, 0, 0, 0);
            if (a_c16 == 0) a_sc[hbuf][a_tok] = 0.0f;
        }
    };

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D[2];

    const int row_in_tile0 = lane >> 2;
    const int col_in_tile0 = (lane & 3) << 1;

    auto compute_half = [&](const int hbuf) {
        tile<16, 8, int> C[2];
        #pragma unroll
        for (int k_chunk = 0; k_chunk < 4; k_chunk++) {
            tile<16, 8, int> A;
            pq4_2_ldmatrix_A_swizzled(A, w_i8_i32, warp_id * 16, k_chunk, lane);
            {
                tile<8, 8, int> B0;
                pq4_2_ldmatrix_B_swizzled(B0, a_i8[hbuf], 0, k_chunk, lane);
                mma(C[0], A, B0);
            }
            if (has_nt1) {
                tile<8, 8, int> B1;
                pq4_2_ldmatrix_B_swizzled(B1, a_i8[hbuf], 8, k_chunk, lane);
                mma(C[1], A, B1);
            }
        }
        const float wd0 = w_scale[warp_id * 16 + 0 + row_in_tile0];
        const float wd1 = w_scale[warp_id * 16 + 8 + row_in_tile0];
        {
            const float ad0 = a_sc[hbuf][col_in_tile0 + 0];
            const float ad1 = a_sc[hbuf][col_in_tile0 + 1];
            D[0].x[0] += (wd0 * ad0) * (float)C[0].x[0];
            D[0].x[1] += (wd0 * ad1) * (float)C[0].x[1];
            D[0].x[2] += (wd1 * ad0) * (float)C[0].x[2];
            D[0].x[3] += (wd1 * ad1) * (float)C[0].x[3];
        }
        if (has_nt1) {
            const float ad0 = a_sc[hbuf][8 + col_in_tile0 + 0];
            const float ad1 = a_sc[hbuf][8 + col_in_tile0 + 1];
            D[1].x[0] += (wd0 * ad0) * (float)C[1].x[0];
            D[1].x[1] += (wd0 * ad1) * (float)C[1].x[1];
            D[1].x[2] += (wd1 * ad0) * (float)C[1].x[2];
            D[1].x[3] += (wd1 * ad1) * (float)C[1].x[3];
        }
    };

    if (n_sb > 0) {
        copy_raw_w(0, 0);
        copy_a_half(0, 0);
        pq4_2_cp_commit();
    }

    for (int sb = 0; sb < n_sb; sb++) {
        const int cur = sb & 1;
        const int nxt = cur ^ 1;

        pq4_2_cp_wait<0>();
        __syncthreads();

        copy_a_half(1, sb * 2 + 1);
        pq4_2_cp_commit();
        if (sb + 1 < n_sb) {
            copy_raw_w(nxt, sb + 1);
        }
        pq4_2_cp_commit();

        pq4_2_unpack_half64_to_swizzled_smem(raw_w[cur], w_i8_v4, w_scale, s_lut, 0, desc.row_offset, nrows, tid);
        __syncthreads();
        compute_half(0);

        pq4_2_cp_wait<1>();
        __syncthreads();

        if (sb + 1 < n_sb) {
            copy_a_half(0, (sb + 1) * 2);
        }
        pq4_2_cp_commit();

        pq4_2_unpack_half64_to_swizzled_smem(raw_w[cur], w_i8_v4, w_scale, s_lut, 1, desc.row_offset, nrows, tid);
        __syncthreads();
        compute_half(1);
    }

    if (n_sb == 0) {
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 2; nt++) {
        if (nt == 1 && !has_nt1) break;
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            const int out_row   = desc.row_offset + warp_id * 16 + D[nt].get_i(l);
            const int local_tok = nt * 8 + D[nt].get_j(l);
            if (out_row < nrows && local_tok < desc.tok_count) {
                dst[s_dst_off[local_tok] + out_row] = D[nt].x[l];
            }
        }
    }
#endif
}

// Fused Batched Grouped MoE gate + up + SwiGLU INT8 MMA kernel (TILE_M=64, TILE_N=16, 4 M-warps, 30.6 KB SMEM).
// Reads shared activation vy_q8[n_tok] once per tile, ping-pongs gate/up weights through raw_w[0..1],
// computes SiLU(gate) * up in registers, and writes directly to glu dst (eliminating 2nd group/sort,
// 15x redundant FWHT quantizations, both gate/up intermediate writes, scatter passes, and GLU kernel).
static __global__ __launch_bounds__(32 * PQ42_MMA_GN_NWARPS, 2)
void mul_mat_tgemm_pq4_2_s8_mma_grouped_n16_swiglu(
        const void * __restrict__ vx_gate,
        const void * __restrict__ vx_up,
        const block_q8_pq128_r * __restrict__ vy_q8,
        float * __restrict__ dst,
        const pq4_2_mma_tile_desc * __restrict__ tiles,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const int ncols,
        const int nrows,
        const int64_t stride_expert_bytes_gate,
        const int64_t stride_expert_bytes_up,
        const int64_t y_stride_halves,
        const int64_t dst_stride_col,
        const int64_t dst_stride_tok,
        const int32_t * __restrict__ d_n_tiles) {
#if !defined(TURING_MMA_AVAILABLE)
    (void)vx_gate; (void)vx_up; (void)vy_q8; (void)dst; (void)tiles;
    (void)sorted_s; (void)sorted_t; (void)ncols; (void)nrows;
    (void)stride_expert_bytes_gate; (void)stride_expert_bytes_up;
    (void)y_stride_halves; (void)dst_stride_col; (void)dst_stride_tok; (void)d_n_tiles;
#else
    if (d_n_tiles != nullptr && (int)blockIdx.x >= *d_n_tiles) {
        return;
    }
    const pq4_2_mma_tile_desc desc = tiles[blockIdx.x];
    const int n_sb    = ncols / QK_PQ4_2;
    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y; // 0..3 -> 16 rows/warp x 16 tokens
    const int tid     = warp_id * 32 + lane;
    const bool has_nt1 = desc.tok_count > 8;

    extern __shared__ __align__(16) char smem_raw[];
    size_t off = 0;
    block_pq4_2 * raw_w_0   = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_GN_TILE_M * sizeof(block_pq4_2);
    block_pq4_2 * raw_w_1   = (block_pq4_2 *)(smem_raw + off); off += PQ42_MMA_GN_TILE_M * sizeof(block_pq4_2);
    int         * w_i8_i32  = (int *)(smem_raw + off);         off += PQ42_MMA_GN_TILE_M * 128;
    int         * a_i8_0    = (int *)(smem_raw + off);         off += PQ42_MMA_GN_TILE_N * 128;
    int         * a_i8_1    = (int *)(smem_raw + off);         off += PQ42_MMA_GN_TILE_N * 128;
    float       * w_scale   = (float *)(smem_raw + off);       off += PQ42_MMA_GN_TILE_M * sizeof(float);
    float       * a_scale0  = (float *)(smem_raw + off);       off += PQ42_MMA_GN_TILE_N * sizeof(float);
    float       * a_scale1  = (float *)(smem_raw + off);       off += PQ42_MMA_GN_TILE_N * sizeof(float);
    uint2       * s_lut     = (uint2 *)(smem_raw + off);       off += 16 * sizeof(uint2);
    int64_t     * s_dst_off = (int64_t *)(smem_raw + off);

    block_pq4_2 * raw_w[2] = { raw_w_0, raw_w_1 };
    int         * a_i8[2]  = { a_i8_0,  a_i8_1 };
    float       * a_sc[2]  = { a_scale0, a_scale1 };
    int4        * w_i8_v4  = (int4 *)w_i8_i32;

    pq4_2_load_lut_smem(s_lut, tid);
    if (tid < desc.tok_count) {
        const int p = desc.tok_offset + tid;
        s_dst_off[tid] = (int64_t)sorted_s[p] * dst_stride_col + (int64_t)sorted_t[p] * dst_stride_tok;
    }

    const block_pq4_2 * xg_expert = (const block_pq4_2 *)((const char *)vx_gate + (int64_t)desc.expert_id * stride_expert_bytes_gate);
    const block_pq4_2 * xu_expert = (const block_pq4_2 *)((const char *)vx_up   + (int64_t)desc.expert_id * stride_expert_bytes_up);
    const char * rw_gptr_g[5];
    const char * rw_gptr_u[5];
    int          rw_soff[5];
    bool         rw_valid[5];
    #pragma unroll
    for (int k = 0; k < 5; k++) {
        const int idx = tid + k * 128;
        if (idx < PQ42_MMA_GN_TILE_M * 9) {
            const int r = idx / 9;
            const int c = idx - r * 9;
            const int abs_row = desc.row_offset + r;
            rw_valid[k]  = abs_row < nrows;
            rw_gptr_g[k] = rw_valid[k] ? ((const char *)(xg_expert + (int64_t)abs_row * n_sb) + c * 16) : nullptr;
            rw_gptr_u[k] = rw_valid[k] ? ((const char *)(xu_expert + (int64_t)abs_row * n_sb) + c * 16) : nullptr;
            rw_soff[k]   = r * (int)sizeof(block_pq4_2) + c * 16;
        } else {
            rw_valid[k]  = false;
            rw_gptr_g[k] = nullptr;
            rw_gptr_u[k] = nullptr;
            rw_soff[k]   = 0;
        }
    }

    const int a_tok  = tid >> 3; // 0..15
    const int a_c16  = tid & 7;  // 0..7
    const bool a_val = a_tok < desc.tok_count;
    const int a_src_i = a_val ? sorted_t[desc.tok_offset + a_tok] : 0;
    const block_q8_pq128_r * a_row = a_val ? (vy_q8 + (int64_t)a_src_i * y_stride_halves) : nullptr;
    const int a_swz  = a_tok * 8 + (a_c16 ^ (a_tok & 7));

    auto copy_raw_w_g = [&](const int sb_idx) {
        char * dst_base = (char *)raw_w[0];
        const int64_t sb_off = (int64_t)sb_idx * (int64_t)sizeof(block_pq4_2);
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            if (rw_valid[k]) {
                pq4_2_copy_16B(dst_base + rw_soff[k], rw_gptr_g[k] + sb_off);
            }
        }
    };

    auto copy_raw_w_u = [&](const int sb_idx) {
        char * dst_base = (char *)raw_w[1];
        const int64_t sb_off = (int64_t)sb_idx * (int64_t)sizeof(block_pq4_2);
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            if (rw_valid[k]) {
                pq4_2_copy_16B(dst_base + rw_soff[k], rw_gptr_u[k] + sb_off);
            }
        }
    };

    auto copy_a_half = [&](const int hbuf, const int half_idx) {
        int4 * a_v4 = (int4 *)a_i8[hbuf];
        if (a_val) {
            const block_q8_pq128_r * xb = a_row + half_idx;
            pq4_2_copy_16B(a_v4 + a_swz, ((const int4 *)xb->qs) + a_c16);
            if (a_c16 == 0) a_sc[hbuf][a_tok] = xb->d;
        } else {
            a_v4[a_swz] = make_int4(0, 0, 0, 0);
            if (a_c16 == 0) a_sc[hbuf][a_tok] = 0.0f;
        }
    };

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D_gate[2];
    tile<16, 8, float> D_up[2];

    const int row_in_tile0 = lane >> 2;
    const int col_in_tile0 = (lane & 3) << 1;

    auto compute_half = [&](tile<16, 8, float> D_acc[2], const int hbuf) {
        tile<16, 8, int> C[2];
        #pragma unroll
        for (int k_chunk = 0; k_chunk < 4; k_chunk++) {
            tile<16, 8, int> A;
            pq4_2_ldmatrix_A_swizzled(A, w_i8_i32, warp_id * 16, k_chunk, lane);
            {
                tile<8, 8, int> B0;
                pq4_2_ldmatrix_B_swizzled(B0, a_i8[hbuf], 0, k_chunk, lane);
                mma(C[0], A, B0);
            }
            if (has_nt1) {
                tile<8, 8, int> B1;
                pq4_2_ldmatrix_B_swizzled(B1, a_i8[hbuf], 8, k_chunk, lane);
                mma(C[1], A, B1);
            }
        }
        const float wd0 = w_scale[warp_id * 16 + 0 + row_in_tile0];
        const float wd1 = w_scale[warp_id * 16 + 8 + row_in_tile0];
        {
            const float ad0 = a_sc[hbuf][col_in_tile0 + 0];
            const float ad1 = a_sc[hbuf][col_in_tile0 + 1];
            D_acc[0].x[0] += (wd0 * ad0) * (float)C[0].x[0];
            D_acc[0].x[1] += (wd0 * ad1) * (float)C[0].x[1];
            D_acc[0].x[2] += (wd1 * ad0) * (float)C[0].x[2];
            D_acc[0].x[3] += (wd1 * ad1) * (float)C[0].x[3];
        }
        if (has_nt1) {
            const float ad0 = a_sc[hbuf][8 + col_in_tile0 + 0];
            const float ad1 = a_sc[hbuf][8 + col_in_tile0 + 1];
            D_acc[1].x[0] += (wd0 * ad0) * (float)C[1].x[0];
            D_acc[1].x[1] += (wd0 * ad1) * (float)C[1].x[1];
            D_acc[1].x[2] += (wd1 * ad0) * (float)C[1].x[2];
            D_acc[1].x[3] += (wd1 * ad1) * (float)C[1].x[3];
        }
    };

    if (n_sb > 0) {
        copy_raw_w_g(0);
        copy_a_half(0, 0);
        pq4_2_cp_commit();
        copy_raw_w_u(0);
        pq4_2_cp_commit();
    }

    for (int sb = 0; sb < n_sb; sb++) {
        // Wait for gate[sb] + a[2*sb] (up[sb] remains in flight).
        pq4_2_cp_wait<1>();
        __syncthreads();

        copy_a_half(1, sb * 2 + 1);
        pq4_2_cp_commit();

        pq4_2_unpack_half64_to_swizzled_smem(raw_w[0], w_i8_v4, w_scale, s_lut, 0, desc.row_offset, nrows, tid);
        __syncthreads();
        compute_half(D_gate, 0);

        // Wait for up[sb] (a[2*sb+1] remains in flight).
        pq4_2_cp_wait<1>();
        __syncthreads();

        pq4_2_unpack_half64_to_swizzled_smem(raw_w[1], w_i8_v4, w_scale, s_lut, 0, desc.row_offset, nrows, tid);
        __syncthreads();
        compute_half(D_up, 0);

        // Wait for a[2*sb+1] (0 groups in flight; a_i8[0] is free after compute_half(D_up, 0)).
        pq4_2_cp_wait<0>();
        __syncthreads();

        pq4_2_unpack_half64_to_swizzled_smem(raw_w[0], w_i8_v4, w_scale, s_lut, 1, desc.row_offset, nrows, tid);
        __syncthreads();
        if (sb + 1 < n_sb) {
            copy_raw_w_g(sb + 1);
            copy_a_half(0, (sb + 1) * 2);
            pq4_2_cp_commit();
        }
        compute_half(D_gate, 1);
        __syncthreads();

        pq4_2_unpack_half64_to_swizzled_smem(raw_w[1], w_i8_v4, w_scale, s_lut, 1, desc.row_offset, nrows, tid);
        __syncthreads();
        if (sb + 1 < n_sb) {
            copy_raw_w_u(sb + 1);
            pq4_2_cp_commit();
        }
        compute_half(D_up, 1);
    }

    if (n_sb == 0) {
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 2; nt++) {
        if (nt == 1 && !has_nt1) break;
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            const int out_row   = desc.row_offset + warp_id * 16 + D_gate[nt].get_i(l);
            const int local_tok = nt * 8 + D_gate[nt].get_j(l);
            if (out_row < nrows && local_tok < desc.tok_count) {
                const float g = D_gate[nt].x[l];
                const float u = D_up[nt].x[l];
                dst[s_dst_off[local_tok] + out_row] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
#endif
}

// ============================================================================
// Qwen4Exp HC down + SCALE + SILU (+ optional inject) and HC up + gate + mean.
// ============================================================================
template <int NT>
static __global__ void k_q4x_hc_down_silu_inject_pq4_2(
        const void * __restrict__ w_down,
        const void * __restrict__ w_inj,
        const void * __restrict__ vy_q8,
        float      * __restrict__ lo_dst,
        float      * __restrict__ inj_dst,
        const int ncols,
        const int n_down,
        const int n_inj,
        const float scale,
        const int64_t y_stride_tok_halves) {
    const int flat_row = (int)blockIdx.x;
    const bool is_inj  = flat_row >= n_down;
    const int row      = is_inj ? (flat_row - n_down) : flat_row;
    if (is_inj && row >= n_inj) return;

    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int tid     = warp_id * 32 + lane;
    const int n_sb    = ncols / QK_PQ4_2;

    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, tid);
    __syncthreads();

    const block_pq4_2 * x_row     = (const block_pq4_2 *)(is_inj ? w_inj : w_down) + (int64_t)row * n_sb;
    const block_q8_pq128_r * y_q8 = (const block_q8_pq128_r *)vy_q8;

    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) sum[t] = 0.0f;

    for (int ib = warp_id * 4 + (lane >> 3); ib < n_sb; ib += 16) {
        const block_pq4_2 * blk = x_row + ib;
        const float d_w         = blk->d[half_b];
        const uint32_t sc_word  = blk->sc[half_b];
        const uint4 w_qs        = ((const uint4 *)blk->qs)[sub_in_sb];
        const uint2 la          = s_lut[(sc_word >> (8 * pair))     & 0xFu];
        const uint2 lb          = s_lut[(sc_word >> (8 * pair + 4)) & 0xFu];
        const int w0 = pq4_2_unpack_lo(w_qs.x, la), w1 = pq4_2_unpack_lo(w_qs.y, la);
        const int w2 = pq4_2_unpack_hi(w_qs.x, la), w3 = pq4_2_unpack_hi(w_qs.y, la);
        const int w4 = pq4_2_unpack_lo(w_qs.z, lb), w5 = pq4_2_unpack_lo(w_qs.w, lb);
        const int w6 = pq4_2_unpack_hi(w_qs.z, lb), w7 = pq4_2_unpack_hi(w_qs.w, lb);

        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const block_q8_pq128_r * xb = y_q8 + (int64_t)t * y_stride_tok_halves + ib * 2 + half_b;
            const int4 x0 = ((const int4 *)xb->qs)[2 * pair + 0];
            const int4 x1 = ((const int4 *)xb->qs)[2 * pair + 1];
            int32_t isum = ggml_cuda_dp4a(w0, x0.x, 0);
            isum = ggml_cuda_dp4a(w1, x0.y, isum);
            isum = ggml_cuda_dp4a(w2, x0.z, isum);
            isum = ggml_cuda_dp4a(w3, x0.w, isum);
            isum = ggml_cuda_dp4a(w4, x1.x, isum);
            isum = ggml_cuda_dp4a(w5, x1.y, isum);
            isum = ggml_cuda_dp4a(w6, x1.z, isum);
            isum = ggml_cuda_dp4a(w7, x1.w, isum);
            sum[t] += (d_w * xb->d) * (float)isum;
        }
    }

    __shared__ float smem[PQ4_2_WARP_ROWS][NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum[t] += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum[t], offset);
        }
        if (lane == 0) smem[warp_id][t] = sum[t];
    }
    __syncthreads();

    if (warp_id == 0 && lane < NT) {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < PQ4_2_WARP_ROWS; w++) v += smem[w][lane];
        if (is_inj) {
            inj_dst[(int64_t)lane * n_inj + row] = v;
        } else {
            v *= scale;
            lo_dst[(int64_t)lane * n_down + row] = v / (1.0f + expf(-v));
        }
    }
}

template <int NT, bool FUSED_FWHT>
static __global__ void k_q4x_hc_up_gate_mean_pq4_2(
        const void  * __restrict__ w_up,
        const void  * __restrict__ vy,
        const float * __restrict__ xn,
        const float * __restrict__ w_mean,
        float       * __restrict__ dst,
        const int ncols,
        const int n_embd,
        const int hc,
        const int64_t y_stride_tok_halves) {
    const int lane = threadIdx.x;
    const int tid  = threadIdx.y * 32 + lane;
    const int n_sb = ncols / QK_PQ4_2;

    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, tid);

    extern __shared__ char smem_raw[];
    const block_q8_pq128_r * y_q8 = nullptr;
    int64_t y_stride = y_stride_tok_halves;

    if constexpr (FUSED_FWHT) {
        block_q8_pq128_r * smem_q8 = (block_q8_pq128_r *)smem_raw;
        pq4_2_fwht_to_smem_q8_r_multi<NT>((const float *)vy, smem_q8, n_sb * 2, ncols,
                                          threadIdx.y, PQ4_2_WARP_ROWS, lane);
        y_q8     = smem_q8;
        y_stride = n_sb * 2;
    } else {
        y_q8 = (const block_q8_pq128_r *)vy;
    }
    __syncthreads();

    const int e0 = ((int)blockIdx.x * PQ4_2_WARP_ROWS + (int)threadIdx.y) * 2;
    if (e0 >= n_embd) return;

    const block_pq4_2 * w_base = (const block_pq4_2 *)w_up;
    const int sub_in_sb = lane & 7;
    const int half_b    = sub_in_sb >> 2;
    const int pair      = sub_in_sb & 3;

    if (n_sb == 1) {
        // K == 256: lanes 0..7 -> e0, lanes 8..15 -> e0+1.
        if (lane >= 16) return;
        const int e_my = e0 + (lane >> 3);
        if (e_my >= n_embd) return;

        float acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; t++) acc[t] = 0.0f;

        for (int c = 0; c < hc; c++) {
            const block_pq4_2 * blk = w_base + (int64_t)(c * n_embd + e_my);
            const float d_w         = blk->d[half_b];
            const uint32_t sc_word  = blk->sc[half_b];
            const uint4 w_qs        = ((const uint4 *)blk->qs)[sub_in_sb];
            const uint2 la          = s_lut[(sc_word >> (8 * pair))     & 0xFu];
            const uint2 lb          = s_lut[(sc_word >> (8 * pair + 4)) & 0xFu];
            const int w0 = pq4_2_unpack_lo(w_qs.x, la), w1 = pq4_2_unpack_lo(w_qs.y, la);
            const int w2 = pq4_2_unpack_hi(w_qs.x, la), w3 = pq4_2_unpack_hi(w_qs.y, la);
            const int w4 = pq4_2_unpack_lo(w_qs.z, lb), w5 = pq4_2_unpack_lo(w_qs.w, lb);
            const int w6 = pq4_2_unpack_hi(w_qs.z, lb), w7 = pq4_2_unpack_hi(w_qs.w, lb);

            #pragma unroll
            for (int t = 0; t < NT; t++) {
                const block_q8_pq128_r * xb = y_q8 + (int64_t)t * y_stride + half_b;
                const int4 x0 = ((const int4 *)xb->qs)[2 * pair + 0];
                const int4 x1 = ((const int4 *)xb->qs)[2 * pair + 1];
                int32_t isum = ggml_cuda_dp4a(w0, x0.x, 0);
                isum = ggml_cuda_dp4a(w1, x0.y, isum);
                isum = ggml_cuda_dp4a(w2, x0.z, isum);
                isum = ggml_cuda_dp4a(w3, x0.w, isum);
                isum = ggml_cuda_dp4a(w4, x1.x, isum);
                isum = ggml_cuda_dp4a(w5, x1.y, isum);
                isum = ggml_cuda_dp4a(w6, x1.z, isum);
                isum = ggml_cuda_dp4a(w7, x1.w, isum);
                float dot = (d_w * xb->d) * (float)isum;

                #pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0x0000FFFFu, dot, offset);
                }
                if ((lane & 7) == 0) {
                    const float g  = 1.0f / (1.0f + expf(-dot));
                    const float wc = w_mean[(int64_t)t * hc + c];
                    const float xv = xn[((int64_t)t * hc + c) * n_embd + e_my];
                    acc[t] += wc * (xv * g);
                }
            }
        }
        if ((lane & 7) == 0) {
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                dst[(int64_t)t * n_embd + e_my] = acc[t];
            }
        }
        return;
    }

    for (int j = 0; j < 2; j++) {
        const int e = e0 + j;
        if (e >= n_embd) break;
        float acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; t++) acc[t] = 0.0f;

        for (int c = 0; c < hc; c++) {
            const block_pq4_2 * x_row = w_base + (int64_t)(c * n_embd + e) * n_sb;
            float dot[NT];
            #pragma unroll
            for (int t = 0; t < NT; t++) dot[t] = 0.0f;

            for (int ib = lane >> 3; ib < n_sb; ib += 4) {
                const block_pq4_2 * blk = x_row + ib;
                const float d_w         = blk->d[half_b];
                const uint32_t sc_word  = blk->sc[half_b];
                const uint4 w_qs        = ((const uint4 *)blk->qs)[sub_in_sb];
                const uint2 la          = s_lut[(sc_word >> (8 * pair))     & 0xFu];
                const uint2 lb          = s_lut[(sc_word >> (8 * pair + 4)) & 0xFu];
                const int w0 = pq4_2_unpack_lo(w_qs.x, la), w1 = pq4_2_unpack_lo(w_qs.y, la);
                const int w2 = pq4_2_unpack_hi(w_qs.x, la), w3 = pq4_2_unpack_hi(w_qs.y, la);
                const int w4 = pq4_2_unpack_lo(w_qs.z, lb), w5 = pq4_2_unpack_lo(w_qs.w, lb);
                const int w6 = pq4_2_unpack_hi(w_qs.z, lb), w7 = pq4_2_unpack_hi(w_qs.w, lb);

                #pragma unroll
                for (int t = 0; t < NT; t++) {
                    const block_q8_pq128_r * xb = y_q8 + (int64_t)t * y_stride + ib * 2 + half_b;
                    const int4 x0 = ((const int4 *)xb->qs)[2 * pair + 0];
                    const int4 x1 = ((const int4 *)xb->qs)[2 * pair + 1];
                    int32_t isum = ggml_cuda_dp4a(w0, x0.x, 0);
                    isum = ggml_cuda_dp4a(w1, x0.y, isum);
                    isum = ggml_cuda_dp4a(w2, x0.z, isum);
                    isum = ggml_cuda_dp4a(w3, x0.w, isum);
                    isum = ggml_cuda_dp4a(w4, x1.x, isum);
                    isum = ggml_cuda_dp4a(w5, x1.y, isum);
                    isum = ggml_cuda_dp4a(w6, x1.z, isum);
                    isum = ggml_cuda_dp4a(w7, x1.w, isum);
                    dot[t] += (d_w * xb->d) * (float)isum;
                }
            }
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot[t] += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, dot[t], offset);
                }
                if (lane == 0) {
                    const float g  = 1.0f / (1.0f + expf(-dot[t]));
                    const float wc = w_mean[(int64_t)t * hc + c];
                    const float xv = xn[((int64_t)t * hc + c) * n_embd + e];
                    acc[t] += wc * (xv * g);
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                dst[(int64_t)t * n_embd + e] = acc[t];
            }
        }
    }
}

// ============================================================================
// GET_ROWS kernel for PQ4_2 (exact inverse D * H_128 in warp registers).
// Each warp (32 lanes x 4 elems) dequantizes one 128-element half of a selected row.
// ============================================================================
template <typename dst_t>
static __global__ void k_get_rows_pq4_2(
        const void * __restrict__ src0,
        const int32_t * __restrict__ src1,
        dst_t * __restrict__ dst,
        const int64_t ne00,
        const int64_t ne11,
        const uint3 ne12_fdv,
        const size_t s1, const size_t s2, const size_t s3,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t s10, const size_t s11, const size_t s12) {
    const int lane    = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int n_halves = (int)(ne00 / QK_PQ4_2_ROT);
    const int ih       = (int)blockIdx.y * 4 + warp_id;

    __shared__ uint2 s_lut[16];
    pq4_2_load_lut_smem(s_lut, threadIdx.x);
    __syncthreads();

    if (ih >= n_halves) return;

    const int sb     = ih >> 1;
    const int half_b = ih & 1;
    const int s      = lane >> 2; // micro-block 0..7
    const int sub_q  = lane & 3;  // 0..3

    for (int64_t z = blockIdx.z; z < ne11 * (int64_t)ne12_fdv.z; z += gridDim.z) {
        const int64_t i10 = blockIdx.x;
        const int64_t i11 = fastdiv((uint32_t)z, ne12_fdv);
        const int64_t i12 = z - i11 * ne12_fdv.z;
        const int64_t i01 = src1[i10 * s10 + i11 * s11 + i12 * s12];

        const block_pq4_2 * row_blks = (const block_pq4_2 *)((const char *)src0 + i01 * nb01 + i11 * nb02 + i12 * nb03);
        const block_pq4_2 * blk      = row_blks + sb;

        const uint32_t sc_idx = (blk->sc[half_b] >> (4 * s)) & 0xFu;
        const uint2 lut       = s_lut[sc_idx];
        const uint32_t raw_w  = ((const uint32_t *)(blk->qs + 64 * half_b + 8 * s))[sub_q & 1];
        const int i8x4        = (sub_q & 2) ? pq4_2_unpack_hi(raw_w, lut) : pq4_2_unpack_lo(raw_w, lut);

        float v0 = (float)(int8_t)(i8x4 >>  0);
        float v1 = (float)(int8_t)(i8x4 >>  8);
        float v2 = (float)(int8_t)(i8x4 >> 16);
        float v3 = (float)(int8_t)(i8x4 >> 24);

        pq4_2_fwht128_warp(v0, v1, v2, v3, lane);

        const float scale = blk->d[half_b] * 0.08838834764831845f;
        v0 = pq4_2_xor_sign(v0 * scale, PQ4_2_SGN_CONTIG_0, lane);
        v1 = pq4_2_xor_sign(v1 * scale, PQ4_2_SGN_CONTIG_1, lane);
        v2 = pq4_2_xor_sign(v2 * scale, PQ4_2_SGN_CONTIG_2, lane);
        v3 = pq4_2_xor_sign(v3 * scale, PQ4_2_SGN_CONTIG_3, lane);

        dst_t * dst_p = dst + i10 * s1 + i11 * s2 + i12 * s3 + ih * QK_PQ4_2_ROT + (lane << 2);
        dst_p[0] = ggml_cuda_cast<dst_t>(v0);
        dst_p[1] = ggml_cuda_cast<dst_t>(v1);
        dst_p[2] = ggml_cuda_cast<dst_t>(v2);
        dst_p[3] = ggml_cuda_cast<dst_t>(v3);
    }
}

void ggml_cuda_op_get_rows_pq4_2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    cudaStream_t stream = ctx.stream();

    GGML_TENSOR_BINARY_OP_LOCALS
    GGML_ASSERT(src0->type == GGML_TYPE_PQ4_2);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(ne00 % QK_PQ4_2 == 0);
    GGML_ASSERT(ne13 == 1);

    const int64_t n_halves = ne00 / QK_PQ4_2_ROT;
    const dim3 block_dims(128, 1, 1);
    const dim3 block_nums((unsigned)ne10, (unsigned)((n_halves + 3) / 4), (unsigned)std::min<int64_t>(ne11 * ne12, UINT16_MAX));
    const uint3 ne12_fdv = init_fastdiv_values((uint32_t)ne12);

    const size_t s10 = nb10 / sizeof(int32_t);
    const size_t s11 = nb11 / sizeof(int32_t);
    const size_t s12 = nb12 / sizeof(int32_t);

    auto launch = [&](auto * dst_ptr) {
        using dst_t = std::remove_pointer_t<decltype(dst_ptr)>;
        const size_t s1 = nb1 / sizeof(dst_t);
        const size_t s2 = nb2 / sizeof(dst_t);
        const size_t s3 = nb3 / sizeof(dst_t);
        k_get_rows_pq4_2<dst_t><<<block_nums, block_dims, 0, stream>>>(
            src0->data, (const int32_t *)src1->data, dst_ptr,
            ne00, ne11, ne12_fdv,
            s1, s2, s3,
            nb01, nb02, nb03,
            s10, s11, s12);
    };

    switch (dst->type) {
        case GGML_TYPE_F32:  launch((float *)dst->data);       break;
        case GGML_TYPE_F16:  launch((half *)dst->data);        break;
        case GGML_TYPE_BF16: launch((nv_bfloat16 *)dst->data); break;
        default:
            GGML_ABORT("%s: unsupported dst type: %s\n", __func__, ggml_type_name(dst->type));
    }
}

// ============================================================================
// Host Dispatchers
// ============================================================================
void ggml_cuda_mul_mat_pq4_2(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_PQ4_2);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t ncols   = src0->ne[0];
    const int64_t nrows   = src0->ne[1];
    const int64_t ntokens = ids ? dst->ne[2] : src1->ne[1];
    GGML_ASSERT(ncols % QK_PQ4_2 == 0);
    GGML_ASSERT(!ids || (src1->ne[2] == ntokens && ids->ne[1] == ntokens &&
                         (src1->ne[1] == 1 || src1->ne[1] == ids->ne[0])));

    const int64_t n_expert_used       = ids ? ids->ne[0] : 1;
    const int64_t stride_expert_bytes = ids ? src0->nb[2] : 0;
    const int64_t stride_col_dst_moe  = dst->nb[1] / sizeof(float);
    const int64_t stride_tok_dst_moe  = ids ? (dst->nb[2] / sizeof(float)) : 0;
    const int64_t ids_stride          = ids ? (ids->nb[1] / sizeof(int32_t)) : 0;

    const void    * src0_d = src0->data;
    const float   * src1_d = (const float *)src1->data;
    float         * dst_d  = (float *)dst->data;
    const int32_t * ids_d  = ids ? (const int32_t *)ids->data : nullptr;
    cudaStream_t    stream = ctx.stream();
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    const int64_t src1_stride     = src1->nb[1] / sizeof(float);
    const int64_t src1_stride_tok = src1->nb[2] / sizeof(float);
    const int64_t dst_stride      = dst->nb[1] / sizeof(float);
    const int64_t n_halves        = ncols / QK_PQ4_2_ROT;

    if (ids) {
        const int64_t n_experts = src0->ne[2];
        const int64_t n_pairs   = n_expert_used * ntokens;
        const int64_t avg_tok_per_expert = (n_experts > 0) ? ((n_pairs + n_experts - 1) / n_experts) : n_pairs;
        if (ntokens >= 8 && avg_tok_per_expert <= 8 && pq4_2_moe_dp4a_enabled() &&
            ggml_cuda_mul_mat_id_pq4_2_grouped_gpu(ctx, src0, src1, ids, dst)) {
            return;
        }
        const int64_t n_act_cols = src1->ne[1];
        const dim3 grid((unsigned)((nrows + PQ4_2_BLOCK_ROWS - 1) / PQ4_2_BLOCK_ROWS), (unsigned)n_expert_used, (unsigned)ntokens);
        const dim3 block_dim(32, PQ4_2_WARP_ROWS);
        const bool can_fuse_fwht = ncols <= 2048 && nrows <= 4096 &&
                                   (((uintptr_t)src1_d & 15u) == 0u) &&
                                   (src1_stride % 4 == 0) && (src1_stride_tok % 4 == 0);
        if (can_fuse_fwht) {
            const size_t smem_bytes = (size_t)n_halves * sizeof(block_q8_pq128_r);
            const int64_t y_stride_col = (n_act_cols > 1) ? src1_stride : 0;
            mul_mat_vec_pq4_2_dp4a<true><<<grid, block_dim, smem_bytes, stream>>>(
                src0_d, src1_d, dst_d, ids_d,
                (int)ncols, (int)nrows, stride_expert_bytes,
                stride_col_dst_moe, stride_tok_dst_moe, ids_stride,
                y_stride_col, src1_stride_tok);
        } else {
            ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * n_act_cols * ntokens));
            pq4_2_launch_quantize_q8_r(
                src1_d, q8_buf.get(), ncols, n_act_cols, ntokens,
                src1_stride, src1_stride_tok, n_halves, n_act_cols * n_halves, stream);
            const int64_t y_stride_col_h = (n_act_cols > 1) ? n_halves : 0;
            const int64_t y_stride_tok_h = n_act_cols * n_halves;
            mul_mat_vec_pq4_2_dp4a<false><<<grid, block_dim, 0, stream>>>(
                src0_d, q8_buf.get(), dst_d, ids_d,
                (int)ncols, (int)nrows, stride_expert_bytes,
                stride_col_dst_moe, stride_tok_dst_moe, ids_stride,
                y_stride_col_h, y_stride_tok_h);
        }
        return;
    }

    const int     nsm            = ggml_cuda_info().devices[id].nsm;
    const int64_t wide_ctas      = ((nrows   + PQ42_MMA_W_TILE_M - 1) / PQ42_MMA_W_TILE_M) *
                                   ((ntokens + PQ42_MMA_W_TILE_N - 1) / PQ42_MMA_W_TILE_N);
    const bool    has_mma        = turing_mma_available(cc) && pq4_2_mma_enabled();
    const bool    use_mma_wide   = ntokens >= 64 && has_mma && wide_ctas >= nsm &&
                                   ggml_cuda_info().devices[id].smpbo >= pq4_2_mma_wide_smem_bytes();
    const bool    use_mma_narrow = ntokens >= 8 && !use_mma_wide && has_mma;

    if (use_mma_narrow) {
        ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * ntokens));
        pq4_2_launch_quantize_q8_r(
            src1_d, q8_buf.get(), ncols, 1, ntokens,
            0, src1_stride, 0, n_halves, stream);

        if (nrows <= 512 && ntokens >= 32) {
            const dim3 grid(
                (unsigned)((nrows   + PQ42_MMA_M32_TILE_M - 1) / PQ42_MMA_M32_TILE_M),
                (unsigned)((ntokens + PQ42_MMA_M32_TILE_N - 1) / PQ42_MMA_M32_TILE_N));
            const dim3 block(32, PQ42_MMA_M32_NWARPS);
            constexpr size_t smem_size = pq4_2_mma_m32n16_smem_bytes();
            CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_2_s8_mma_m32n16, smem_size);
            mul_mat_tgemm_pq4_2_s8_mma_m32n16<<<grid, block, smem_size, stream>>>(
                src0_d, q8_buf.get(), dst_d,
                (int)ncols, (int)nrows, (int)ntokens,
                n_halves, dst_stride);
            return;
        }

        const dim3 grid(
            (unsigned)((nrows   + PQ42_MMA_N_TILE_M - 1) / PQ42_MMA_N_TILE_M),
            (unsigned)((ntokens + PQ42_MMA_N_TILE_N - 1) / PQ42_MMA_N_TILE_N));
        const dim3 block(32, PQ42_MMA_N_NWARPS);
        constexpr size_t smem_size = pq4_2_mma_narrow_smem_bytes();
        CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_2_s8_mma_narrow, smem_size);
        mul_mat_tgemm_pq4_2_s8_mma_narrow<<<grid, block, smem_size, stream>>>(
            src0_d, q8_buf.get(), dst_d,
            (int)ncols, (int)nrows, (int)ntokens,
            n_halves, dst_stride);
        return;
    }

    if (use_mma_wide) {
        ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * ntokens));
        pq4_2_launch_quantize_q8_r(
            src1_d, q8_buf.get(), ncols, 1, ntokens,
            0, src1_stride, 0, n_halves, stream);

        const dim3 grid(
            (unsigned)((nrows   + PQ42_MMA_W_TILE_M - 1) / PQ42_MMA_W_TILE_M),
            (unsigned)((ntokens + PQ42_MMA_W_TILE_N - 1) / PQ42_MMA_W_TILE_N));
        const dim3 block(32, PQ42_MMA_W_NWARPS);
        constexpr size_t smem_size = pq4_2_mma_wide_smem_bytes();
        CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_2_s8_mma, smem_size);
        mul_mat_tgemm_pq4_2_s8_mma<<<grid, block, smem_size, stream>>>(
            src0_d, q8_buf.get(), dst_d,
            (int)ncols, (int)nrows, (int)ntokens,
            n_halves, dst_stride);
        return;
    }

    const dim3 block_dim(32, PQ4_2_WARP_ROWS);
    const int64_t n_blocks_x = (nrows + PQ4_2_BLOCK_ROWS - 1) / PQ4_2_BLOCK_ROWS;

    if (ntokens == 1) {
        const bool can_fuse_fwht = ncols <= 2048 && nrows <= 4096 && (((uintptr_t)src1_d & 15u) == 0u);
        if (can_fuse_fwht && !(nrows <= 256 && ncols >= 2048)) {
            const size_t smem_bytes = (size_t)n_halves * sizeof(block_q8_pq128_r);
            const dim3 grid((unsigned)n_blocks_x, 1);
            mul_mat_vec_pq4_2_dp4a<true><<<grid, block_dim, smem_bytes, stream>>>(
                src0_d, src1_d, dst_d, nullptr,
                (int)ncols, (int)nrows, 0, 0, 0, 0, 0, 0);
        } else {
            ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)n_halves);
            pq4_2_launch_quantize_q8_r(src1_d, q8_buf.get(), ncols, 1, 1, 0, 0, 0, n_halves, stream);
            if ((nrows <= 512 && ncols >= 4096) || (nrows <= 256 && ncols >= 2048)) {
                mul_mat_vec_pq4_2_dp4a_qkv_splitk<<<(unsigned)nrows, block_dim, 0, stream>>>(
                    src0_d, nullptr, nullptr, q8_buf.get(),
                    dst_d, nullptr, nullptr,
                    (int)ncols, (int)nrows, 0, 0);
            } else {
                const dim3 grid((unsigned)n_blocks_x, 1);
                mul_mat_vec_pq4_2_dp4a<false><<<grid, block_dim, 0, stream>>>(
                    src0_d, q8_buf.get(), dst_d, nullptr,
                    (int)ncols, (int)nrows, 0, 0, 0, 0, 0, 0);
            }
        }
        return;
    }

    if (ntokens >= 2 && ntokens <= 5) {
        const dim3 grid_m((unsigned)n_blocks_x);
        const size_t smem_bytes = (size_t)ntokens * (size_t)n_halves * sizeof(block_q8_pq128_r);
        const bool can_fuse_fwht = ncols <= 2048 && nrows <= 4096 && smem_bytes <= 12288 &&
                                   (((uintptr_t)src1_d & 15u) == 0u) && (src1_stride % 4 == 0);
        if (can_fuse_fwht) {
            auto launch_mf = [&](auto nt_tag) {
                constexpr int NT = decltype(nt_tag)::value;
                mul_mat_vec_pq4_2_dp4a_multi<NT, true><<<grid_m, block_dim, smem_bytes, stream>>>(
                    src0_d, src1_d, dst_d, (int)ncols, (int)nrows, dst_stride, src1_stride);
            };
            switch (ntokens) {
                case 2: launch_mf(std::integral_constant<int, 2>{}); break;
                case 3: launch_mf(std::integral_constant<int, 3>{}); break;
                case 4: launch_mf(std::integral_constant<int, 4>{}); break;
                default: launch_mf(std::integral_constant<int, 5>{}); break;
            }
            return;
        }
        ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * ntokens));
        pq4_2_launch_quantize_q8_r(src1_d, q8_buf.get(), ncols, 1, ntokens, 0, src1_stride, 0, n_halves, stream);
        auto launch_m = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            mul_mat_vec_pq4_2_dp4a_multi<NT, false><<<grid_m, block_dim, 0, stream>>>(
                src0_d, q8_buf.get(), dst_d, (int)ncols, (int)nrows, dst_stride, n_halves);
        };
        switch (ntokens) {
            case 2: launch_m(std::integral_constant<int, 2>{}); break;
            case 3: launch_m(std::integral_constant<int, 3>{}); break;
            case 4: launch_m(std::integral_constant<int, 4>{}); break;
            default: launch_m(std::integral_constant<int, 5>{}); break;
        }
        return;
    }

    // Fallback for ntokens >= 6 when MMA is unavailable (e.g. sm < 75 or GGML_PQ42_NO_MMA=1).
    ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * ntokens));
    pq4_2_launch_quantize_q8_r(src1_d, q8_buf.get(), ncols, 1, ntokens, 0, src1_stride, 0, n_halves, stream);
    const dim3 grid((unsigned)n_blocks_x, (unsigned)ntokens);
    mul_mat_vec_pq4_2_dp4a<false><<<grid, block_dim, 0, stream>>>(
        src0_d, q8_buf.get(), dst_d, nullptr,
        (int)ncols, (int)nrows, 0, dst_stride, 0, 0, n_halves, 0);
}

bool ggml_cuda_mul_mat_pq4_2_qkv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_q,
        const ggml_tensor * mm_k,
        const ggml_tensor * mm_v) {
    if (!mm_q || !mm_k) return false;
    if (mm_q->op != GGML_OP_MUL_MAT || mm_k->op != GGML_OP_MUL_MAT) return false;
    if (mm_v && mm_v->op != GGML_OP_MUL_MAT) return false;

    const ggml_tensor * w_q  = mm_q->src[0];
    const ggml_tensor * w_k  = mm_k->src[0];
    const ggml_tensor * w_v  = mm_v ? mm_v->src[0] : nullptr;
    const ggml_tensor * src1 = mm_q->src[1];
    if (src1 != mm_k->src[1])                                         return false;
    if (mm_v && src1 != mm_v->src[1])                                 return false;
    if (w_q->type != GGML_TYPE_PQ4_2 || w_k->type != GGML_TYPE_PQ4_2) return false;
    if (w_v && w_v->type != GGML_TYPE_PQ4_2)                          return false;
    const int64_t ntokens = src1->ne[1];
    if (src1->type != GGML_TYPE_F32 || ntokens < 1 || ntokens > 5)    return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1)                         return false;

    const int64_t ncols = w_q->ne[0];
    if (w_k->ne[0] != ncols || ncols % QK_PQ4_2 != 0)                 return false;
    if (w_v && w_v->ne[0] != ncols)                                   return false;

    const int64_t nrows_q = w_q->ne[1], nrows_k = w_k->ne[1];
    const int64_t nrows_v = w_v ? w_v->ne[1] : 0;
    const int64_t total_nrows = nrows_q + nrows_k + nrows_v;
    cudaStream_t stream = ctx.stream();

    const int id = ggml_cuda_get_device();
    const int64_t n_halves    = ncols / QK_PQ4_2_ROT;
    const int64_t src1_stride = src1->nb[1] / sizeof(float);
    const float * src1_d      = (const float *)src1->data;
    const dim3 block_dim(32, PQ4_2_WARP_ROWS);

    const int blocks_q     = (int)((nrows_q + PQ4_2_BLOCK_ROWS - 1) / PQ4_2_BLOCK_ROWS);
    const int blocks_k     = (int)((nrows_k + PQ4_2_BLOCK_ROWS - 1) / PQ4_2_BLOCK_ROWS);
    const int blocks_v     = mm_v ? (int)((nrows_v + PQ4_2_BLOCK_ROWS - 1) / PQ4_2_BLOCK_ROWS) : 0;
    const int total_blocks = blocks_q + blocks_k + blocks_v;

    if (ntokens >= 2) {
        ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * ntokens));
        pq4_2_launch_quantize_q8_r(src1_d, q8_buf.get(), ncols, 1, ntokens, 0, src1_stride, 0, n_halves, stream);

        const int64_t dst_stride_q = mm_q->nb[1] / sizeof(float);
        const int64_t dst_stride_k = mm_k->nb[1] / sizeof(float);
        const int64_t dst_stride_v = mm_v ? (mm_v->nb[1] / sizeof(float)) : dst_stride_k;
        const bool use_splitk = (total_nrows <= 1024 && ncols >= 4096) || (total_nrows <= 512 && ncols >= 2048);

        auto launch_qkv = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            if (use_splitk) {
                mul_mat_vec_pq4_2_dp4a_qkv_splitk_multi<NT><<<(unsigned)total_nrows, block_dim, 0, stream>>>(
                    w_q->data, w_k->data, mm_v ? w_v->data : w_k->data,
                    q8_buf.get(),
                    (float *)mm_q->data, (float *)mm_k->data, mm_v ? (float *)mm_v->data : (float *)mm_k->data,
                    (int)ncols, (int)nrows_q, (int)nrows_k, mm_v ? (int)nrows_v : 0,
                    dst_stride_q, dst_stride_k, dst_stride_v, n_halves);
            } else {
                mul_mat_vec_pq4_2_dp4a_qkv_multi<NT><<<(unsigned)total_blocks, block_dim, 0, stream>>>(
                    w_q->data, w_k->data, mm_v ? w_v->data : w_k->data,
                    q8_buf.get(),
                    (float *)mm_q->data, (float *)mm_k->data, mm_v ? (float *)mm_v->data : (float *)mm_k->data,
                    (int)ncols, (int)nrows_q, (int)nrows_k, mm_v ? (int)nrows_v : 0,
                    blocks_q, blocks_k, dst_stride_q, dst_stride_k, dst_stride_v, n_halves);
            }
        };
        switch (ntokens) {
            case 2: launch_qkv(std::integral_constant<int, 2>{}); break;
            case 3: launch_qkv(std::integral_constant<int, 3>{}); break;
            case 4: launch_qkv(std::integral_constant<int, 4>{}); break;
            default: launch_qkv(std::integral_constant<int, 5>{}); break;
        }
        return true;
    }

    const bool can_fuse_fwht = ncols <= 2048 && total_nrows <= 4096 && (((uintptr_t)src1_d & 15u) == 0u);
    if (can_fuse_fwht) {
        const size_t smem_bytes = (size_t)n_halves * sizeof(block_q8_pq128_r);
        mul_mat_vec_pq4_2_dp4a_qkv<true><<<(unsigned)total_blocks, block_dim, smem_bytes, stream>>>(
            w_q->data, w_k->data, mm_v ? w_v->data : w_k->data,
            src1_d,
            (float *)mm_q->data, (float *)mm_k->data, mm_v ? (float *)mm_v->data : (float *)mm_k->data,
            (int)ncols, (int)nrows_q, (int)nrows_k, mm_v ? (int)nrows_v : 0,
            blocks_q, blocks_k);
        return true;
    }

    ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)n_halves);
    pq4_2_launch_quantize_q8_r(src1_d, q8_buf.get(), ncols, 1, 1, 0, 0, 0, n_halves, stream);

    if ((total_nrows <= 1024 && ncols >= 4096) || (total_nrows <= 512 && ncols >= 2048)) {
        mul_mat_vec_pq4_2_dp4a_qkv_splitk<<<(unsigned)total_nrows, block_dim, 0, stream>>>(
            w_q->data, w_k->data, mm_v ? w_v->data : w_k->data,
            q8_buf.get(),
            (float *)mm_q->data, (float *)mm_k->data, mm_v ? (float *)mm_v->data : (float *)mm_k->data,
            (int)ncols, (int)nrows_q, (int)nrows_k, mm_v ? (int)nrows_v : 0);
        return true;
    }

    mul_mat_vec_pq4_2_dp4a_qkv<false><<<(unsigned)total_blocks, block_dim, 0, stream>>>(
        w_q->data, w_k->data, mm_v ? w_v->data : w_k->data,
        q8_buf.get(),
        (float *)mm_q->data, (float *)mm_k->data, mm_v ? (float *)mm_v->data : (float *)mm_k->data,
        (int)ncols, (int)nrows_q, (int)nrows_k, mm_v ? (int)nrows_v : 0,
        blocks_q, blocks_k);
    return true;
}

bool ggml_cuda_mul_mat_pq4_2_ffn_geglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_gate,
        const ggml_tensor * mm_up,
        const ggml_tensor * glu) {
    if (!mm_gate || !mm_up || !glu)                                     return false;
    if (mm_gate->op != GGML_OP_MUL_MAT || mm_up->op != GGML_OP_MUL_MAT) return false;
    if (glu->op != GGML_OP_GLU)                                         return false;
    const ggml_glu_op gop = ggml_get_glu_op(glu);
    if (gop != GGML_GLU_OP_GEGLU && gop != GGML_GLU_OP_SWIGLU)          return false;
    if (ggml_get_op_params_i32(glu, 1))                                 return false;

    const ggml_tensor * w_gate = mm_gate->src[0];
    const ggml_tensor * w_up   = mm_up->src[0];
    const ggml_tensor * src1   = mm_gate->src[1];
    if (!w_gate || !w_up || !src1 || src1 != mm_up->src[1])             return false;
    if (w_gate->type != GGML_TYPE_PQ4_2 || w_up->type != GGML_TYPE_PQ4_2) return false;
    const int64_t ntokens = src1->ne[1];
    if (src1->type != GGML_TYPE_F32 || ntokens < 1)                      return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1)                            return false;
    if (glu->type != GGML_TYPE_F32)                                      return false;
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0) return false;
    if (glu->nb[0]  != sizeof(float) || (glu->nb[1]  % sizeof(float)) != 0) return false;

    const int64_t ncols = w_gate->ne[0];
    if (w_up->ne[0] != ncols || ncols % QK_PQ4_2 != 0)                   return false;
    const int64_t nrows = w_gate->ne[1];
    if (w_up->ne[1] != nrows)                                            return false;
    if (glu->ne[0] != nrows || glu->ne[1] != ntokens ||
        glu->ne[2] != 1 || glu->ne[3] != 1)                              return false;

    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const int64_t n_halves    = ncols / QK_PQ4_2_ROT;
    const int64_t src1_stride = src1->nb[1] / sizeof(float);
    const int64_t dst_stride  = glu->nb[1] / sizeof(float);
    const float * src1_d      = (const float *)src1->data;
    const bool is_swiglu      = (gop == GGML_GLU_OP_SWIGLU);

    if (ntokens >= 8) {
        if (!turing_mma_available(cc) || !pq4_2_mma_enabled()) {
            return false;
        }
        ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * ntokens));
        pq4_2_launch_quantize_q8_r(src1_d, q8_buf.get(), ncols, 1, ntokens, 0, src1_stride, 0, n_halves, stream);

        const dim3 grid(
            (unsigned)((nrows   + PQ42_MMA_M32_TILE_M - 1) / PQ42_MMA_M32_TILE_M),
            (unsigned)((ntokens + PQ42_MMA_M32_TILE_N - 1) / PQ42_MMA_M32_TILE_N));
        const dim3 block(32, PQ42_MMA_M32_NWARPS);
        constexpr size_t smem_size = pq4_2_mma_m32n16_smem_bytes();
        if (is_swiglu) {
            CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_2_s8_mma_m32n16_glu<true>, smem_size);
            mul_mat_tgemm_pq4_2_s8_mma_m32n16_glu<true><<<grid, block, smem_size, stream>>>(
                w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data,
                (int)ncols, (int)nrows, (int)ntokens, n_halves, dst_stride);
        } else {
            CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_2_s8_mma_m32n16_glu<false>, smem_size);
            mul_mat_tgemm_pq4_2_s8_mma_m32n16_glu<false><<<grid, block, smem_size, stream>>>(
                w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data,
                (int)ncols, (int)nrows, (int)ntokens, n_halves, dst_stride);
        }
        return true;
    }

    if (ntokens > 5) {
        return false;
    }

    const dim3 grid((unsigned)((nrows + PQ4_2_WARP_ROWS - 1) / PQ4_2_WARP_ROWS));
    const dim3 block_dim(32, PQ4_2_WARP_ROWS);

    if (ntokens >= 2) {
        const size_t smem_bytes = (size_t)ntokens * (size_t)n_halves * sizeof(block_q8_pq128_r);
        const bool can_fuse_fwht = ncols <= 2048 && nrows <= 4096 && smem_bytes <= 12288 &&
                                   (((uintptr_t)src1_d & 15u) == 0u) && (src1_stride % 4 == 0);
        if (can_fuse_fwht) {
            auto launch_f = [&](auto nt_tag) {
                constexpr int NT = decltype(nt_tag)::value;
                if (is_swiglu) {
                    mul_mat_vec_pq4_2_dp4a_ffn_glu_multi<true, NT, true><<<grid, block_dim, smem_bytes, stream>>>(
                        w_gate->data, w_up->data, src1_d, (float *)glu->data,
                        (int)ncols, (int)nrows, dst_stride, src1_stride);
                } else {
                    mul_mat_vec_pq4_2_dp4a_ffn_glu_multi<false, NT, true><<<grid, block_dim, smem_bytes, stream>>>(
                        w_gate->data, w_up->data, src1_d, (float *)glu->data,
                        (int)ncols, (int)nrows, dst_stride, src1_stride);
                }
            };
            switch (ntokens) {
                case 2: launch_f(std::integral_constant<int, 2>{}); break;
                case 3: launch_f(std::integral_constant<int, 3>{}); break;
                case 4: launch_f(std::integral_constant<int, 4>{}); break;
                default: launch_f(std::integral_constant<int, 5>{}); break;
            }
            return true;
        }
        ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * ntokens));
        pq4_2_launch_quantize_q8_r(src1_d, q8_buf.get(), ncols, 1, ntokens, 0, src1_stride, 0, n_halves, stream);
        auto launch_q = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            if (is_swiglu) {
                mul_mat_vec_pq4_2_dp4a_ffn_glu_multi<true, NT, false><<<grid, block_dim, 0, stream>>>(
                    w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data,
                    (int)ncols, (int)nrows, dst_stride, n_halves);
            } else {
                mul_mat_vec_pq4_2_dp4a_ffn_glu_multi<false, NT, false><<<grid, block_dim, 0, stream>>>(
                    w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data,
                    (int)ncols, (int)nrows, dst_stride, n_halves);
            }
        };
        switch (ntokens) {
            case 2: launch_q(std::integral_constant<int, 2>{}); break;
            case 3: launch_q(std::integral_constant<int, 3>{}); break;
            case 4: launch_q(std::integral_constant<int, 4>{}); break;
            default: launch_q(std::integral_constant<int, 5>{}); break;
        }
        return true;
    }

    const bool can_fuse_fwht = ncols <= 2048 && nrows <= 4096 && (((uintptr_t)src1_d & 15u) == 0u);
    if (can_fuse_fwht) {
        const size_t smem_bytes = (size_t)n_halves * sizeof(block_q8_pq128_r);
        if (is_swiglu) {
            mul_mat_vec_pq4_2_dp4a_ffn_glu<true, true><<<grid, block_dim, smem_bytes, stream>>>(
                w_gate->data, w_up->data, src1_d, (float *)glu->data, nullptr,
                (int)ncols, (int)nrows, 0, 0, 0, 0, 0, 0);
        } else {
            mul_mat_vec_pq4_2_dp4a_ffn_glu<false, true><<<grid, block_dim, smem_bytes, stream>>>(
                w_gate->data, w_up->data, src1_d, (float *)glu->data, nullptr,
                (int)ncols, (int)nrows, 0, 0, 0, 0, 0, 0);
        }
        return true;
    }

    ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)n_halves);
    pq4_2_launch_quantize_q8_r(src1_d, q8_buf.get(), ncols, 1, 1, 0, 0, 0, n_halves, stream);
    if (is_swiglu) {
        mul_mat_vec_pq4_2_dp4a_ffn_glu<true, false><<<grid, block_dim, 0, stream>>>(
            w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data, nullptr,
            (int)ncols, (int)nrows, 0, 0, 0, 0, 0, 0);
    } else {
        mul_mat_vec_pq4_2_dp4a_ffn_glu<false, false><<<grid, block_dim, 0, stream>>>(
            w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data, nullptr,
            (int)ncols, (int)nrows, 0, 0, 0, 0, 0, 0);
    }
    return true;
}

static bool ggml_cuda_mul_mat_id_pq4_2_swiglu_grouped_gpu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_gate,
        const ggml_tensor * mm_up,
        const ggml_tensor * glu);

bool ggml_cuda_mul_mat_id_pq4_2_swiglu_supported(
        const ggml_tensor * mm_gate,
        const ggml_tensor * mm_up,
        const ggml_tensor * glu,
        const int cc) {
    if (!mm_gate || !mm_up || !glu)                                           return false;
    if (mm_gate->op != GGML_OP_MUL_MAT_ID || mm_up->op != GGML_OP_MUL_MAT_ID) return false;
    if (glu->op != GGML_OP_GLU)                                               return false;
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU)                           return false;
    if (ggml_get_op_params_i32(glu, 1))                                       return false;

    const ggml_tensor * w_gate = mm_gate->src[0];
    const ggml_tensor * w_up   = mm_up->src[0];
    const ggml_tensor * src1   = mm_gate->src[1];
    const ggml_tensor * ids    = mm_gate->src[2];
    if (!w_gate || !w_up || !src1 || !ids)                                    return false;
    if (src1 != mm_up->src[1] || ids != mm_up->src[2])                        return false;
    if (w_gate->type != GGML_TYPE_PQ4_2 || w_up->type != GGML_TYPE_PQ4_2)     return false;
    if (src1->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32)            return false;
    if (src1->nb[0] != sizeof(float) || (src1->nb[2] % sizeof(float)) != 0)   return false;
    if (glu->nb[0]  != sizeof(float) || (glu->nb[1]  % sizeof(float)) != 0 ||
        (glu->nb[2] % sizeof(float)) != 0)                                    return false;
    if (src1->ne[1] != 1)                                                     return false;

    const int64_t ntokens       = glu->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_experts     = w_gate->ne[2];
    if (ntokens < 1 || n_expert_used <= 0 || n_experts <= 0)                  return false;
    if (w_up->ne[2] != n_experts)                                             return false;
    if (src1->ne[2] != ntokens || ids->ne[1] != ntokens)                      return false;

    const int64_t ncols = w_gate->ne[0];
    const int64_t nrows = w_gate->ne[1];
    if (w_up->ne[0] != ncols || w_up->ne[1] != nrows || src1->ne[0] != ncols || ncols % QK_PQ4_2 != 0) return false;
    if (glu->ne[0] != nrows || glu->ne[1] != n_expert_used)                   return false;

    if (ntokens <= 8 || (ntokens <= 16 && n_expert_used == 1)) {
        return true;
    }
    const int64_t avg_tok_per_expert = (n_expert_used * ntokens + n_experts - 1) / n_experts;
    if (ntokens >= 8 && avg_tok_per_expert <= 8 && pq4_2_moe_dp4a_enabled()) {
        return true;
    }
    return turing_mma_available(cc) && pq4_2_mma_enabled();
}

bool ggml_cuda_mul_mat_id_pq4_2_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_gate,
        const ggml_tensor * mm_up,
        const ggml_tensor * glu) {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (!ggml_cuda_mul_mat_id_pq4_2_swiglu_supported(mm_gate, mm_up, glu, cc)) {
        return false;
    }

    const ggml_tensor * w_gate = mm_gate->src[0];
    const ggml_tensor * w_up   = mm_up->src[0];
    const ggml_tensor * src1   = mm_gate->src[1];
    const ggml_tensor * ids    = mm_gate->src[2];

    const int64_t ntokens       = glu->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_experts     = w_gate->ne[2];
    const int64_t avg_tok_per_expert = (n_expert_used * ntokens + n_experts - 1) / n_experts;
    const bool use_dp4a_n8      = ntokens >= 8 && avg_tok_per_expert <= 8 && pq4_2_moe_dp4a_enabled();
    if (use_dp4a_n8 || (ntokens > 8 && !(ntokens <= 16 && n_expert_used == 1))) {
        return ggml_cuda_mul_mat_id_pq4_2_swiglu_grouped_gpu(ctx, mm_gate, mm_up, glu);
    }

    const int64_t ncols = w_gate->ne[0];
    const int64_t nrows = w_gate->ne[1];

    cudaStream_t stream = ctx.stream();
    const int64_t n_halves        = ncols / QK_PQ4_2_ROT;
    const int64_t src1_stride_tok = src1->nb[2] / sizeof(float);
    const int64_t stride_col_dst  = glu->nb[1] / sizeof(float);
    const int64_t stride_tok_dst  = glu->nb[2] / sizeof(float);
    const int64_t ids_stride      = ids->nb[1] / sizeof(int32_t);
    const float   * src1_d        = (const float *)src1->data;
    const int32_t * ids_d         = (const int32_t *)ids->data;

    const dim3 block_dim(32, PQ4_2_WARP_ROWS);
    const bool can_fuse_fwht = ncols <= 2048 && nrows <= 4096 &&
                               (((uintptr_t)src1_d & 15u) == 0u) && (src1_stride_tok % 4 == 0);

    if (can_fuse_fwht) {
        const size_t smem_bytes = (size_t)n_halves * sizeof(block_q8_pq128_r);
        if (n_expert_used >= 8 && ntokens >= 2) {
            constexpr int EPB = 8;
            const dim3 grid_m((unsigned)((nrows + PQ4_2_WARP_ROWS - 1) / PQ4_2_WARP_ROWS),
                              (unsigned)((n_expert_used + EPB - 1) / EPB),
                              (unsigned)ntokens);
            mul_mat_vec_pq4_2_dp4a_ffn_glu_moe<EPB><<<grid_m, block_dim, smem_bytes, stream>>>(
                w_gate->data, w_up->data, src1_d, (float *)glu->data, ids_d,
                (int)ncols, (int)nrows, (int)n_expert_used,
                (int64_t)w_gate->nb[2], (int64_t)w_up->nb[2],
                stride_col_dst, stride_tok_dst, ids_stride, src1_stride_tok);
            return true;
        }
        if (n_expert_used >= 4) {
            constexpr int EPB = 4;
            const dim3 grid_m((unsigned)((nrows + PQ4_2_WARP_ROWS - 1) / PQ4_2_WARP_ROWS),
                              (unsigned)((n_expert_used + EPB - 1) / EPB),
                              (unsigned)ntokens);
            mul_mat_vec_pq4_2_dp4a_ffn_glu_moe<EPB><<<grid_m, block_dim, smem_bytes, stream>>>(
                w_gate->data, w_up->data, src1_d, (float *)glu->data, ids_d,
                (int)ncols, (int)nrows, (int)n_expert_used,
                (int64_t)w_gate->nb[2], (int64_t)w_up->nb[2],
                stride_col_dst, stride_tok_dst, ids_stride, src1_stride_tok);
            return true;
        }
        const dim3 grid((unsigned)((nrows + PQ4_2_WARP_ROWS - 1) / PQ4_2_WARP_ROWS), (unsigned)n_expert_used, (unsigned)ntokens);
        mul_mat_vec_pq4_2_dp4a_ffn_glu<true, true><<<grid, block_dim, smem_bytes, stream>>>(
            w_gate->data, w_up->data, src1_d, (float *)glu->data, ids_d,
            (int)ncols, (int)nrows, (int64_t)w_gate->nb[2], (int64_t)w_up->nb[2],
            stride_col_dst, stride_tok_dst, ids_stride, src1_stride_tok);
        return true;
    }

    const dim3 grid((unsigned)((nrows + PQ4_2_WARP_ROWS - 1) / PQ4_2_WARP_ROWS), (unsigned)n_expert_used, (unsigned)ntokens);
    ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * ntokens));
    pq4_2_launch_quantize_q8_r(src1_d, q8_buf.get(), ncols, 1, ntokens, 0, src1_stride_tok, 0, n_halves, stream);

    mul_mat_vec_pq4_2_dp4a_ffn_glu<true, false><<<grid, block_dim, 0, stream>>>(
        w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data, ids_d,
        (int)ncols, (int)nrows, (int64_t)w_gate->nb[2], (int64_t)w_up->nb[2],
        stride_col_dst, stride_tok_dst, ids_stride, n_halves);
    return true;
}

bool ggml_cuda_mul_mat_id_pq4_2_wsum(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_down,
        const ggml_tensor * wsum) {
    if (!mm_down || !wsum)                                                    return false;
    if (mm_down->op != GGML_OP_MUL_MAT_ID || wsum->op != GGML_OP_DSV4_MOE_WSUM) return false;
    if (wsum->src[0] != mm_down || !wsum->src[1])                             return false;
    return ggml_cuda_mul_mat_id_pq4_2_wsum_ext(ctx, mm_down, wsum->src[1], wsum);
}

struct pq4_2_pinned_tile_ring {
    static constexpr int N_SLOTS = 8;
    pq4_2_mma_tile_desc * ptr[N_SLOTS] = {};
    size_t cap[N_SLOTS] = {};
    cudaEvent_t ev[N_SLOTS] = {};
    int next_slot = 0;

    pq4_2_mma_tile_desc * acquire(const size_t n, int & out_slot) {
        out_slot  = next_slot;
        next_slot = (next_slot + 1) & (N_SLOTS - 1);
        if (ev[out_slot]) {
            CUDA_CHECK(cudaEventSynchronize(ev[out_slot]));
        } else {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev[out_slot], cudaEventDisableTiming));
        }
        if (cap[out_slot] < n) {
            if (ptr[out_slot]) CUDA_CHECK(cudaFreeHost(ptr[out_slot]));
            const size_t alloc_n = std::max<size_t>(n, 4096);
            CUDA_CHECK(cudaMallocHost(&ptr[out_slot], alloc_n * sizeof(pq4_2_mma_tile_desc)));
            cap[out_slot] = alloc_n;
        }
        return ptr[out_slot];
    }

    ~pq4_2_pinned_tile_ring() {
        for (int i = 0; i < N_SLOTS; i++) {
            if (ev[i])  (void)cudaEventDestroy(ev[i]);
            if (ptr[i]) (void)cudaFreeHost(ptr[i]);
        }
    }
};

bool ggml_cuda_mul_mat_pq4_2_grouped(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const float * src1_sorted,
        float * dst_sorted,
        const int32_t * tokens_per_expert,
        const int64_t n_experts,
        const int64_t ne_sorted) {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (!src0 || src0->type != GGML_TYPE_PQ4_2 || ne_sorted <= 0) {
        return false;
    }
    const int64_t ncols = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    if (ncols % QK_PQ4_2 != 0) {
        return false;
    }
    if (!turing_mma_available(cc) || getenv("GGML_PQ42_NO_MMA") != nullptr) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t n_halves = ncols / QK_PQ4_2_ROT;
    ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * ne_sorted));
    pq4_2_launch_quantize_q8_r(src1_sorted, q8_buf.get(), ncols, 1, ne_sorted, 0, ncols, 0, n_halves, stream);

    const int64_t tile_m = PQ42_MMA_G_TILE_M;
    const int64_t tile_n = PQ42_MMA_G_TILE_N;
    const int64_t n_m    = (nrows + tile_m - 1) / tile_m;
    size_t n_tiles = 0;
    for (int64_t e = 0; e < n_experts; ++e) {
        const int32_t cnt = tokens_per_expert[e];
        if (cnt > 0) {
            n_tiles += (size_t)((cnt + tile_n - 1) / tile_n) * (size_t)n_m;
        }
    }
    if (n_tiles == 0) {
        return true;
    }

    static thread_local pq4_2_pinned_tile_ring ring;
    int slot = 0;
    pq4_2_mma_tile_desc * tiles_pinned = ring.acquire(n_tiles, slot);
    size_t idx = 0;
    int32_t tok_cursor = 0;
    for (int64_t e = 0; e < n_experts; ++e) {
        const int32_t cnt = tokens_per_expert[e];
        if (cnt <= 0) continue;
        for (int32_t tn = 0; tn < cnt; tn += (int32_t)tile_n) {
            const int32_t tc = std::min<int32_t>((int32_t)tile_n, cnt - tn);
            for (int32_t tm = 0; tm < (int32_t)nrows; tm += (int32_t)tile_m) {
                tiles_pinned[idx++] = { (int32_t)e, tm, tok_cursor + tn, tc };
            }
        }
        tok_cursor += cnt;
    }

    ggml_cuda_pool_alloc<pq4_2_mma_tile_desc> tiles_dev(ctx.pool(id), n_tiles);
    CUDA_CHECK(cudaMemcpyAsync(tiles_dev.get(), tiles_pinned,
                               n_tiles * sizeof(pq4_2_mma_tile_desc),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(ring.ev[slot], stream));

    constexpr size_t smem_size = pq4_2_mma_grouped_smem_bytes();
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_2_s8_mma_grouped, smem_size);
    mul_mat_tgemm_pq4_2_s8_mma_grouped<<<(unsigned)n_tiles, dim3(32, PQ42_MMA_G_NWARPS), smem_size, stream>>>(
        src0->data, q8_buf.get(), dst_sorted, tiles_dev.get(),
        (int)ncols, (int)nrows, (int64_t)src0->nb[2], n_halves, nrows);
    return true;
}

static __global__ void pq4_2_moe_group_and_tiles_kernel(
        const char * __restrict__ ids,
        const int64_t n_used,
        const int64_t n_tok,
        const int64_t n_experts,
        const size_t  ids_nb0,
        const size_t  ids_nb1,
        const int32_t nrows,
        const int32_t tile_m,
        const int32_t tile_n,
        int32_t * __restrict__ offsets,
        int32_t * __restrict__ cursor,
        int32_t * __restrict__ tile_offsets,
        int32_t * __restrict__ d_n_tiles,
        int32_t * __restrict__ invalid_count,
        int32_t * __restrict__ sorted_s,
        int32_t * __restrict__ sorted_t,
        int32_t * __restrict__ invalid_s,
        int32_t * __restrict__ invalid_t,
        pq4_2_mma_tile_desc * __restrict__ tiles) {
    const int64_t n_pairs = n_used * n_tok;
    const int32_t n_m     = (nrows + tile_m - 1) / tile_m;

    if (n_experts <= 1024) {
        __shared__ int32_t s_cnt[1024];
#if !defined(GGML_USE_HIP)
        __shared__ int32_t s_w_tok[8];
        __shared__ int32_t s_w_tile[8];
#else
        __shared__ int32_t s_scan_tok[256];
        __shared__ int32_t s_scan_tile[256];
#endif

        for (int e = (int)threadIdx.x; e < (int)n_experts; e += (int)blockDim.x) {
            s_cnt[e] = 0;
        }
        if (threadIdx.x == 0) {
            *invalid_count  = 0;
            offsets[0]      = 0;
            tile_offsets[0] = 0;
        }
        __syncthreads();

        for (int64_t p = (int64_t)threadIdx.x; p < n_pairs; p += blockDim.x) {
            const int32_t t   = (int32_t)(p / n_used);
            const int32_t s   = (int32_t)(p - (int64_t)t * n_used);
            const int32_t eid = *(const int32_t *)(ids + (size_t)s * ids_nb0 + (size_t)t * ids_nb1);
            if (eid >= 0 && eid < (int32_t)n_experts) {
                atomicAdd(&s_cnt[eid], 1);
            } else {
                const int32_t idx = atomicAdd(invalid_count, 1);
                invalid_s[idx] = s;
                invalid_t[idx] = t;
            }
        }
        __syncthreads();

        int32_t base_tok  = 0;
        int32_t base_tile = 0;
        for (int e_base = 0; e_base < (int)n_experts; e_base += 256) {
            const int e       = e_base + (int)threadIdx.x;
            const int32_t cnt = (e < (int)n_experts) ? s_cnt[e] : 0;
            const int32_t nt  = (cnt > 0) ? (((cnt + tile_n - 1) / tile_n) * n_m) : 0;

            int32_t inc_tok  = 0;
            int32_t inc_tile = 0;
            int32_t chunk_tok_sum  = 0;
            int32_t chunk_tile_sum = 0;

#if !defined(GGML_USE_HIP)
            const int lane    = (int)(threadIdx.x & 31);
            const int warp_id = (int)(threadIdx.x >> 5);
            int32_t w_tok  = cnt;
            int32_t w_tile = nt;
            #pragma unroll
            for (int delta = 1; delta < 32; delta <<= 1) {
                const int32_t up_tok  = __shfl_up_sync(0xFFFFFFFFu, w_tok,  delta);
                const int32_t up_tile = __shfl_up_sync(0xFFFFFFFFu, w_tile, delta);
                if (lane >= delta) {
                    w_tok  += up_tok;
                    w_tile += up_tile;
                }
            }
            if (lane == 31) {
                s_w_tok[warp_id]  = w_tok;
                s_w_tile[warp_id] = w_tile;
            }
            __syncthreads();

            if (warp_id == 0) {
                int32_t wt  = (lane < 8) ? s_w_tok[lane]  : 0;
                int32_t wti = (lane < 8) ? s_w_tile[lane] : 0;
                #pragma unroll
                for (int delta = 1; delta < 8; delta <<= 1) {
                    const int32_t u_wt  = __shfl_up_sync(0xFFFFFFFFu, wt,  delta);
                    const int32_t u_wti = __shfl_up_sync(0xFFFFFFFFu, wti, delta);
                    if (lane >= delta) {
                        wt  += u_wt;
                        wti += u_wti;
                    }
                }
                if (lane < 8) {
                    s_w_tok[lane]  = wt;
                    s_w_tile[lane] = wti;
                }
            }
            __syncthreads();

            const int32_t prev_warps_tok  = (warp_id > 0) ? s_w_tok[warp_id - 1]  : 0;
            const int32_t prev_warps_tile = (warp_id > 0) ? s_w_tile[warp_id - 1] : 0;
            inc_tok        = base_tok  + prev_warps_tok  + w_tok;
            inc_tile       = base_tile + prev_warps_tile + w_tile;
            chunk_tok_sum  = s_w_tok[7];
            chunk_tile_sum = s_w_tile[7];
#else
            s_scan_tok[threadIdx.x]  = cnt;
            s_scan_tile[threadIdx.x] = nt;
            __syncthreads();
            for (int delta = 1; delta < 256; delta <<= 1) {
                const int32_t add_tok  = ((int)threadIdx.x >= delta) ? s_scan_tok[threadIdx.x - delta]  : 0;
                const int32_t add_tile = ((int)threadIdx.x >= delta) ? s_scan_tile[threadIdx.x - delta] : 0;
                __syncthreads();
                s_scan_tok[threadIdx.x]  += add_tok;
                s_scan_tile[threadIdx.x] += add_tile;
                __syncthreads();
            }
            inc_tok        = base_tok  + s_scan_tok[threadIdx.x];
            inc_tile       = base_tile + s_scan_tile[threadIdx.x];
            chunk_tok_sum  = s_scan_tok[255];
            chunk_tile_sum = s_scan_tile[255];
#endif

            if (e < (int)n_experts) {
                const int32_t p0    = inc_tok - cnt;
                offsets[e + 1]      = inc_tok;
                tile_offsets[e + 1] = inc_tile;
                s_cnt[e]            = p0;
                if (cnt > 0) {
                    int32_t t_idx = inc_tile - nt;
                    for (int32_t tn = 0; tn < cnt; tn += tile_n) {
                        const int32_t tc = (cnt - tn < tile_n) ? (cnt - tn) : tile_n;
                        for (int32_t tm = 0; tm < nrows; tm += tile_m) {
                            tiles[t_idx++] = { (int32_t)e, tm, p0 + tn, tc };
                        }
                    }
                }
            }
            base_tok  += chunk_tok_sum;
            base_tile += chunk_tile_sum;
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            *d_n_tiles = base_tile;
        }
        __syncthreads();

        for (int64_t p = (int64_t)threadIdx.x; p < n_pairs; p += blockDim.x) {
            const int32_t t   = (int32_t)(p / n_used);
            const int32_t s   = (int32_t)(p - (int64_t)t * n_used);
            const int32_t eid = *(const int32_t *)(ids + (size_t)s * ids_nb0 + (size_t)t * ids_nb1);
            if (eid >= 0 && eid < (int32_t)n_experts) {
                const int32_t pos = atomicAdd(&s_cnt[eid], 1);
                sorted_s[pos] = s;
                sorted_t[pos] = t;
            }
        }
        return;
    }

    for (int64_t e = (int64_t)threadIdx.x; e <= n_experts; e += blockDim.x) {
        offsets[e] = 0;
    }
    if (threadIdx.x == 0) {
        *invalid_count = 0;
    }
    __syncthreads();

    for (int64_t p = (int64_t)threadIdx.x; p < n_pairs; p += blockDim.x) {
        const int32_t t   = (int32_t)(p / n_used);
        const int32_t s   = (int32_t)(p - (int64_t)t * n_used);
        const int32_t eid = *(const int32_t *)(ids + (size_t)s * ids_nb0 + (size_t)t * ids_nb1);
        if (eid >= 0 && eid < (int32_t)n_experts) {
            atomicAdd(&offsets[eid + 1], 1);
        } else {
            const int32_t idx = atomicAdd(invalid_count, 1);
            invalid_s[idx] = s;
            invalid_t[idx] = t;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t tok_acc  = 0;
        int32_t tile_acc = 0;
        offsets[0]      = 0;
        tile_offsets[0] = 0;
        for (int64_t e = 0; e < n_experts; ++e) {
            const int32_t cnt = offsets[e + 1];
            tok_acc += cnt;
            offsets[e + 1] = tok_acc;
            if (cnt > 0) {
                tile_acc += ((cnt + tile_n - 1) / tile_n) * n_m;
            }
            tile_offsets[e + 1] = tile_acc;
        }
        *d_n_tiles = tile_acc;
    }
    __syncthreads();

    for (int64_t e = (int64_t)threadIdx.x; e < n_experts; e += blockDim.x) {
        const int32_t p0  = offsets[e];
        const int32_t p1  = offsets[e + 1];
        const int32_t cnt = p1 - p0;
        cursor[e] = p0;
        if (cnt > 0) {
            int32_t t_idx = tile_offsets[e];
            for (int32_t tn = 0; tn < cnt; tn += tile_n) {
                const int32_t tc = (cnt - tn < tile_n) ? (cnt - tn) : tile_n;
                for (int32_t tm = 0; tm < nrows; tm += tile_m) {
                    tiles[t_idx++] = { (int32_t)e, tm, p0 + tn, tc };
                }
            }
        }
    }
    __syncthreads();

    for (int64_t p = (int64_t)threadIdx.x; p < n_pairs; p += blockDim.x) {
        const int32_t t   = (int32_t)(p / n_used);
        const int32_t s   = (int32_t)(p - (int64_t)t * n_used);
        const int32_t eid = *(const int32_t *)(ids + (size_t)s * ids_nb0 + (size_t)t * ids_nb1);
        if (eid >= 0 && eid < (int32_t)n_experts) {
            const int32_t pos = atomicAdd(&cursor[eid], 1);
            sorted_s[pos] = s;
            sorted_t[pos] = t;
        }
    }
}

static __global__ void pq4_2_gather_quantize_q8_r_kernel(
        const char * __restrict__ src1,
        block_q8_pq128_r * __restrict__ dst_q8,
        const int n_halves,
        const int64_t n_x,
        const int64_t n_experts,
        const size_t src1_nb1,
        const size_t src1_nb2,
        const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gblk    = (int)blockIdx.x * 4 + warp_id;
    const int n_valid = offsets[n_experts];
    const int p       = gblk / n_halves;
    if (p >= n_valid) return;

    const int ih  = gblk - p * n_halves;
    const int32_t s   = sorted_s[p];
    const int32_t t   = sorted_t[p];
    const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t)s % n_x);
    const float * src_p = (const float *)(src1 + (size_t)ix1 * src1_nb1 + (size_t)t * src1_nb2)
                        + ih * QK_PQ4_2_ROT + (lane << 2);
    float v0, v1, v2, v3;
    if (((uintptr_t)src_p & 15u) == 0u) {
        const float4 xi = *(const float4 *)src_p;
        v0 = xi.x; v1 = xi.y; v2 = xi.z; v3 = xi.w;
    } else {
        v0 = src_p[0]; v1 = src_p[1]; v2 = src_p[2]; v3 = src_p[3];
    }
    block_q8_pq128_r * dst_blk = dst_q8 + (int64_t)p * n_halves + ih;
    pq4_2_rot_quant_warp_to_blk(v0, v1, v2, v3, dst_blk, lane);
}

static __global__ void pq4_2_moe_zero_invalid_kernel(
        float * __restrict__ dst,
        const int64_t nrows,
        const int64_t dst_stride_col,
        const int64_t dst_stride_tok,
        const int32_t * __restrict__ invalid_count,
        const int32_t * __restrict__ invalid_s,
        const int32_t * __restrict__ invalid_t) {
    const int32_t n_inv = *invalid_count;
    if (n_inv <= 0) {
        return;
    }
    const int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) {
        return;
    }
    for (int32_t i = 0; i < n_inv; ++i) {
        dst[(int64_t)invalid_s[i] * dst_stride_col + (int64_t)invalid_t[i] * dst_stride_tok + r] = 0.0f;
    }
}

// Graph-scoped shared ids grouping cache (strictly per ggml_cgraph pass on stream 0, backed by
// ggml_cuda_pool_alloc owned by ggml_backend_cuda_graph_compute so CUDA Graph capture & replay are 100% safe).
struct pq4_2_moe_group_cache_state {
    int32_t *             ws_buf        = nullptr;
    size_t                ws_cap_ints   = 0;
    pq4_2_mma_tile_desc * tiles_buf     = nullptr;
    size_t                tiles_cap     = 0;

    bool                  valid         = false;
    const ggml_tensor *   ids_tensor    = nullptr;
    const void *          ids_data      = nullptr;
    size_t                ids_nb0       = 0;
    size_t                ids_nb1       = 0;
    int64_t               n_used        = 0;
    int64_t               n_tok         = 0;
    int64_t               n_experts     = 0;
    int32_t               tile_n        = 0;
    cudaStream_t          stream        = nullptr;
};

static pq4_2_moe_group_cache_state g_pq4_2_moe_cache[GGML_CUDA_MAX_DEVICES];

void ggml_cuda_pq4_2_moe_cache_set(
        const int device,
        int32_t * ws_buf,
        const size_t ws_cap_ints,
        void * tiles_buf,
        const size_t tiles_cap_bytes) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return;
    auto & c = g_pq4_2_moe_cache[device];
    c.ws_buf      = ws_buf;
    c.ws_cap_ints = ws_cap_ints;
    c.tiles_buf   = (pq4_2_mma_tile_desc *)tiles_buf;
    c.tiles_cap   = tiles_cap_bytes / sizeof(pq4_2_mma_tile_desc);
    c.valid       = false;
}

void ggml_cuda_pq4_2_moe_cache_invalidate(const int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return;
    g_pq4_2_moe_cache[device].valid = false;
}

void ggml_cuda_pq4_2_moe_cache_clear(const int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return;
    g_pq4_2_moe_cache[device] = pq4_2_moe_group_cache_state{};
}

struct pq4_2_moe_n8_grouping {
    int32_t *             d_offsets       = nullptr;
    int32_t *             d_n_tiles       = nullptr;
    int32_t *             d_invalid_count = nullptr;
    int32_t *             d_sorted_s      = nullptr;
    int32_t *             d_sorted_t      = nullptr;
    int32_t *             d_invalid_s     = nullptr;
    int32_t *             d_invalid_t     = nullptr;
    pq4_2_mma_tile_desc * tiles_dev       = nullptr;
    int64_t               max_n_ntiles    = 0;
};

static pq4_2_moe_n8_grouping pq4_2_moe_prepare_n8_grouping(
        ggml_backend_cuda_context & ctx,
        const int id,
        const ggml_tensor * ids,
        const int64_t n_used,
        const int64_t n_tok,
        const int64_t n_experts,
        ggml_cuda_pool_alloc<int32_t> & local_ws_alloc,
        ggml_cuda_pool_alloc<pq4_2_mma_tile_desc> & local_tiles_alloc) {
    const int64_t n_pairs      = n_used * n_tok;
    const int64_t k_max        = std::min<int64_t>(n_experts, n_pairs);
    const int64_t max_n_ntiles = std::max<int64_t>(1, k_max + (n_pairs - k_max) / PQ42_DP4A_GN8_TILE_N);
    const size_t  n_ws_ints    = (size_t)(3 * n_experts + 4) + (size_t)(4 * n_pairs);
    cudaStream_t  stream       = ctx.stream();

    pq4_2_moe_group_cache_state & c = g_pq4_2_moe_cache[id];
    const bool use_cache = (ctx.curr_stream_no == 0) &&
                           (c.ws_buf != nullptr) && (c.tiles_buf != nullptr) &&
                           (n_ws_ints <= c.ws_cap_ints) && ((size_t)max_n_ntiles <= c.tiles_cap);

    int32_t * ws = nullptr;
    pq4_2_mma_tile_desc * tiles = nullptr;
    bool hit = false;

    if (use_cache) {
        ws    = c.ws_buf;
        tiles = c.tiles_buf;
        hit   = c.valid &&
                c.ids_tensor == ids &&
                c.ids_data   == ids->data &&
                c.ids_nb0    == ids->nb[0] &&
                c.ids_nb1    == ids->nb[1] &&
                c.n_used     == n_used &&
                c.n_tok      == n_tok &&
                c.n_experts  == n_experts &&
                c.tile_n     == PQ42_DP4A_GN8_TILE_N &&
                c.stream     == stream;
    } else {
        ws    = local_ws_alloc.alloc(n_ws_ints);
        tiles = local_tiles_alloc.alloc((size_t)max_n_ntiles);
    }

    int32_t * d_offsets       = ws;
    int32_t * d_cursor        = d_offsets + (n_experts + 1);
    int32_t * d_tile_offsets  = d_cursor + n_experts;
    int32_t * d_n_tiles       = d_tile_offsets + (n_experts + 1);
    int32_t * d_invalid_count = d_n_tiles + 1;
    int32_t * d_sorted_s      = d_invalid_count + 1;
    int32_t * d_sorted_t      = d_sorted_s + n_pairs;
    int32_t * d_invalid_s     = d_sorted_t + n_pairs;
    int32_t * d_invalid_t     = d_invalid_s + n_pairs;

    if (!hit) {
        // 1D N-tile list (nrows=1, tile_m=1): identical across gate+up and down(+wsum)!
        pq4_2_moe_group_and_tiles_kernel<<<1, 256, 0, stream>>>(
            (const char *)ids->data, n_used, n_tok, n_experts,
            ids->nb[0], ids->nb[1], /*nrows=*/1, /*tile_m=*/1, PQ42_DP4A_GN8_TILE_N,
            d_offsets, d_cursor, d_tile_offsets, d_n_tiles, d_invalid_count,
            d_sorted_s, d_sorted_t, d_invalid_s, d_invalid_t, tiles);
        if (use_cache) {
            c.valid      = true;
            c.ids_tensor = ids;
            c.ids_data   = ids->data;
            c.ids_nb0    = ids->nb[0];
            c.ids_nb1    = ids->nb[1];
            c.n_used     = n_used;
            c.n_tok      = n_tok;
            c.n_experts  = n_experts;
            c.tile_n     = PQ42_DP4A_GN8_TILE_N;
            c.stream     = stream;
        }
    }

    pq4_2_moe_n8_grouping g;
    g.d_offsets       = d_offsets;
    g.d_n_tiles       = d_n_tiles;
    g.d_invalid_count = d_invalid_count;
    g.d_sorted_s      = d_sorted_s;
    g.d_sorted_t      = d_sorted_t;
    g.d_invalid_s     = d_invalid_s;
    g.d_invalid_t     = d_invalid_t;
    g.tiles_dev       = tiles;
    g.max_n_ntiles    = max_n_ntiles;
    return g;
}

static bool pq4_2_wsum_parse_weights(
        const ggml_tensor * weights,
        const int64_t n_expert_used,
        const int64_t ntokens,
        size_t & w_nb_slot,
        size_t & w_nb_tok) {
    if (!weights || weights->type != GGML_TYPE_F32 || weights->ne[3] != 1) {
        return false;
    }
    if (weights->ne[0] == n_expert_used && weights->ne[1] == ntokens && weights->ne[2] == 1) {
        w_nb_slot = weights->nb[0];
        w_nb_tok  = weights->nb[1];
        return true;
    }
    if (weights->ne[0] == 1 && weights->ne[1] == n_expert_used && weights->ne[2] == ntokens) {
        w_nb_slot = weights->nb[1];
        w_nb_tok  = weights->nb[2];
        return true;
    }
    return false;
}

bool ggml_cuda_mul_mat_id_pq4_2_wsum_supported(
        const ggml_tensor * mm_down,
        const ggml_tensor * weights,
        const ggml_tensor * dst) {
    if (!mm_down || !weights || !dst)                                         return false;
    if (mm_down->op != GGML_OP_MUL_MAT_ID)                                    return false;
    const ggml_tensor * src0 = mm_down->src[0];
    const ggml_tensor * src1 = mm_down->src[1];
    const ggml_tensor * ids  = mm_down->src[2];
    if (!src0 || !src1 || !ids)                                               return false;
    if (src0->type != GGML_TYPE_PQ4_2 || src1->type != GGML_TYPE_F32)         return false;
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst))               return false;
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
        (src1->nb[2] % sizeof(float)) != 0)                                   return false;

    const int64_t ncols         = src0->ne[0];
    const int64_t nrows         = src0->ne[1];
    const int64_t n_experts     = src0->ne[2];
    const int64_t ntokens       = mm_down->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    if (ncols % QK_PQ4_2 != 0 || nrows <= 0 || n_experts <= 0)                return false;
    if (ntokens < 1 || n_expert_used <= 0)                                    return false;
    if (src1->ne[2] != ntokens || ids->ne[1] != ntokens)                      return false;
    if (src1->ne[1] != n_expert_used && src1->ne[1] != 1)                     return false;
    if (dst->ne[0] != nrows || dst->ne[1] != ntokens || dst->ne[2] != 1 || dst->ne[3] != 1) return false;

    size_t w_nb_slot = 0, w_nb_tok = 0;
    if (!pq4_2_wsum_parse_weights(weights, n_expert_used, ntokens, w_nb_slot, w_nb_tok)) {
        return false;
    }

    const int64_t avg_tok_per_expert = (n_expert_used * ntokens + n_experts - 1) / n_experts;
    const bool use_dp4a_n8 = ntokens >= 8 && avg_tok_per_expert <= 8 && pq4_2_moe_dp4a_enabled();
    if (use_dp4a_n8) {
        return true;
    }
    if (ntokens <= 8 && w_nb_slot == sizeof(float) && (w_nb_tok % sizeof(float)) == 0 &&
        ids->nb[0] == sizeof(int32_t) && (ids->nb[1] % sizeof(int32_t)) == 0) {
        return true;
    }
    return false;
}

bool ggml_cuda_mul_mat_id_pq4_2_wsum_ext(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_down,
        const ggml_tensor * weights,
        const ggml_tensor * dst) {
    if (!ggml_cuda_mul_mat_id_pq4_2_wsum_supported(mm_down, weights, dst)) {
        return false;
    }

    const ggml_tensor * src0 = mm_down->src[0];
    const ggml_tensor * src1 = mm_down->src[1];
    const ggml_tensor * ids  = mm_down->src[2];

    const int64_t ncols         = src0->ne[0];
    const int64_t nrows         = src0->ne[1];
    const int64_t n_experts     = src0->ne[2];
    const int64_t ntokens       = mm_down->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t n_act_cols    = src1->ne[1];
    const int64_t n_halves      = ncols / QK_PQ4_2_ROT;
    const int64_t dst_stride_tok = dst->nb[1] / sizeof(float);

    size_t w_nb_slot = 0, w_nb_tok = 0;
    pq4_2_wsum_parse_weights(weights, n_expert_used, ntokens, w_nb_slot, w_nb_tok);

    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();

    const int64_t avg_tok_per_expert = (n_expert_used * ntokens + n_experts - 1) / n_experts;
    const bool use_dp4a_n8 = ntokens >= 8 && avg_tok_per_expert <= 8 && pq4_2_moe_dp4a_enabled();
    if (use_dp4a_n8) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, (size_t)nrows * (size_t)ntokens * sizeof(float), stream));

        ggml_cuda_pool_alloc<int32_t>             local_ws(ctx.pool(id));
        ggml_cuda_pool_alloc<pq4_2_mma_tile_desc> local_tiles(ctx.pool(id));
        const pq4_2_moe_n8_grouping grp = pq4_2_moe_prepare_n8_grouping(
            ctx, id, ids, n_expert_used, ntokens, n_experts, local_ws, local_tiles);

        const int64_t n_pairs        = n_expert_used * ntokens;
        const bool    direct_tok_src = (n_act_cols == 1);
        const int64_t q8_rows        = direct_tok_src ? ntokens : n_pairs;
        ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * q8_rows));

        if (direct_tok_src) {
            const int64_t src1_stride_tok = (int64_t)(src1->nb[2] / sizeof(float));
            pq4_2_launch_quantize_q8_r(
                (const float *)src1->data, q8_buf.get(), ncols, 1, ntokens,
                0, src1_stride_tok, 0, n_halves, stream);
        } else {
            const int total_halves = (int)(n_halves * n_pairs);
            pq4_2_gather_quantize_q8_r_kernel<<<(total_halves + 3) / 4, 128, 0, stream>>>(
                (const char *)src1->data, q8_buf.get(), (int)n_halves, n_act_cols, n_experts,
                src1->nb[1], src1->nb[2], grp.d_offsets, grp.d_sorted_s, grp.d_sorted_t);
        }

        const int64_t n_m = (nrows + PQ42_DP4A_GN8_DOWN_TILE_M - 1) / PQ42_DP4A_GN8_DOWN_TILE_M;
        const dim3 grid((unsigned)grp.max_n_ntiles, (unsigned)n_m);
        const dim3 block(32, PQ42_DP4A_GN8_NWARPS);
        mul_mat_id_pq4_2_dp4a_grouped_n8<true><<<grid, block, 0, stream>>>(
            src0->data, q8_buf.get(), (float *)dst->data, grp.tiles_dev,
            grp.d_sorted_s, grp.d_sorted_t, direct_tok_src,
            (int)ncols, (int)nrows, (int64_t)src0->nb[2], n_halves,
            0, dst_stride_tok, grp.d_n_tiles,
            (const char *)weights->data, w_nb_slot, w_nb_tok);
        return true;
    }

    const int64_t src1_stride     = src1->nb[1] / sizeof(float);
    const int64_t src1_stride_tok = src1->nb[2] / sizeof(float);
    const int64_t ids_stride      = ids->nb[1] / sizeof(int32_t);
    const int64_t w_stride        = (int64_t)(w_nb_tok / sizeof(float));

    const dim3 grid((unsigned)((nrows + PQ4_2_BLOCK_ROWS - 1) / PQ4_2_BLOCK_ROWS), (unsigned)ntokens);
    const dim3 block_dim(32, PQ4_2_WARP_ROWS);

    ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * n_act_cols * ntokens));
    pq4_2_launch_quantize_q8_r(
        (const float *)src1->data, q8_buf.get(), ncols, n_act_cols, ntokens,
        src1_stride, src1_stride_tok, n_halves, n_act_cols * n_halves, stream);

    const int64_t y_stride_col_h = (n_act_cols > 1) ? n_halves : 0;
    const int64_t y_stride_tok_h = n_act_cols * n_halves;

    mul_mat_id_pq4_2_dp4a_wsum<<<grid, block_dim, 0, stream>>>(
        src0->data, q8_buf.get(), (const int32_t *)ids->data, (const float *)weights->data,
        (float *)dst->data, (int)ncols, (int)nrows, (int)n_expert_used,
        (int64_t)src0->nb[2], ids_stride, w_stride, dst_stride_tok,
        y_stride_col_h, y_stride_tok_h);
    return true;
}

bool ggml_cuda_mul_mat_id_pq4_2_grouped_gpu_supported(const ggml_tensor * dst, const int cc) {
    if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2]) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src0->type != GGML_TYPE_PQ4_2 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        (dst->nb[1] % sizeof(float)) != 0 || (dst->nb[2] % sizeof(float)) != 0) {
        return false;
    }
    const int64_t ncols     = src0->ne[0];
    const int64_t n_experts = src0->ne[2];
    const int64_t n_used    = ids->ne[0];
    const int64_t n_tok     = dst->ne[2];
    const int64_t n_pairs   = n_used * n_tok;
    if ((ncols % QK_PQ4_2) != 0 || n_experts <= 0 || n_pairs <= 0) {
        return false;
    }
    if (src1->ne[2] != n_tok || ids->ne[1] != n_tok || src1->ne[1] <= 0 || (n_used % src1->ne[1]) != 0) {
        return false;
    }
    const int64_t avg_tok_per_expert = (n_pairs + n_experts - 1) / n_experts;
    if (n_tok >= 8 && avg_tok_per_expert <= 8 && pq4_2_moe_dp4a_enabled()) {
        return true;
    }
    return turing_mma_available(cc) && pq4_2_mma_enabled();
}

bool ggml_cuda_mul_mat_id_pq4_2_grouped_gpu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (!ggml_cuda_mul_mat_id_pq4_2_grouped_gpu_supported(dst, cc)) {
        return false;
    }

    const int64_t ncols          = src0->ne[0];
    const int64_t nrows          = src0->ne[1];
    const int64_t n_experts      = src0->ne[2];
    const int64_t n_used         = ids->ne[0];
    const int64_t n_tok          = dst->ne[2];
    const int64_t n_x            = src1->ne[1];
    const int64_t n_pairs        = n_used * n_tok;
    const int64_t n_halves       = ncols / QK_PQ4_2_ROT;
    const int64_t dst_stride_col = (int64_t)(dst->nb[1] / sizeof(float));
    const int64_t dst_stride_tok = (int64_t)(dst->nb[2] / sizeof(float));

    const int64_t avg_tok_per_expert = (n_pairs + n_experts - 1) / n_experts;
    const bool    may_have_neg_ids   = pq4_2_ids_may_have_invalid(ids, n_experts);
    cudaStream_t  stream             = ctx.stream();

    if (n_tok >= 8 && avg_tok_per_expert <= 8 && pq4_2_moe_dp4a_enabled()) {
        ggml_cuda_pool_alloc<int32_t>             local_ws(ctx.pool(id));
        ggml_cuda_pool_alloc<pq4_2_mma_tile_desc> local_tiles(ctx.pool(id));
        const pq4_2_moe_n8_grouping grp = pq4_2_moe_prepare_n8_grouping(
            ctx, id, ids, n_used, n_tok, n_experts, local_ws, local_tiles);

        const bool    direct_tok_src = (n_x == 1) && ((src1->nb[2] % sizeof(float)) == 0);
        const int64_t q8_rows        = direct_tok_src ? n_tok : n_pairs;
        ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * q8_rows));

        if (direct_tok_src) {
            const int64_t src1_stride_tok = (int64_t)(src1->nb[2] / sizeof(float));
            pq4_2_launch_quantize_q8_r(
                (const float *)src1->data, q8_buf.get(), ncols, 1, n_tok,
                0, src1_stride_tok, 0, n_halves, stream);
        } else {
            const int total_halves = (int)(n_halves * n_pairs);
            pq4_2_gather_quantize_q8_r_kernel<<<(total_halves + 3) / 4, 128, 0, stream>>>(
                (const char *)src1->data, q8_buf.get(), (int)n_halves, n_x, n_experts,
                src1->nb[1], src1->nb[2], grp.d_offsets, grp.d_sorted_s, grp.d_sorted_t);
        }

        const int64_t n_m = (nrows + PQ42_DP4A_GN8_DOWN_TILE_M - 1) / PQ42_DP4A_GN8_DOWN_TILE_M;
        const dim3 grid((unsigned)grp.max_n_ntiles, (unsigned)n_m);
        const dim3 block(32, PQ42_DP4A_GN8_NWARPS);
        mul_mat_id_pq4_2_dp4a_grouped_n8<false><<<grid, block, 0, stream>>>(
            src0->data, q8_buf.get(), (float *)dst->data, grp.tiles_dev,
            grp.d_sorted_s, grp.d_sorted_t, direct_tok_src,
            (int)ncols, (int)nrows, (int64_t)src0->nb[2], n_halves,
            dst_stride_col, dst_stride_tok, grp.d_n_tiles,
            nullptr, 0, 0);

        if (may_have_neg_ids) {
            pq4_2_moe_zero_invalid_kernel<<<(unsigned)((nrows + 255) / 256), 256, 0, stream>>>(
                (float *)dst->data, nrows, dst_stride_col, dst_stride_tok,
                grp.d_invalid_count, grp.d_invalid_s, grp.d_invalid_t);
        }
        return true;
    }

    const bool    use_n16            = avg_tok_per_expert <= 12;
    const int64_t tile_m             = use_n16 ? PQ42_MMA_GN_TILE_M : PQ42_MMA_G_TILE_M;
    const int64_t tile_n             = use_n16 ? PQ42_MMA_GN_TILE_N : PQ42_MMA_G_TILE_N;
    const int64_t n_m                = (nrows + tile_m - 1) / tile_m;
    const int64_t k_max              = std::min<int64_t>(n_experts, n_pairs);
    const int64_t max_n_tiles        = (k_max + (n_pairs - k_max) / tile_n) * n_m;

    const size_t n_ws_ints = (size_t)(3 * n_experts + 4) + (size_t)(4 * n_pairs);
    ggml_cuda_pool_alloc<int32_t> ws_alloc(ctx.pool(id), n_ws_ints);
    int32_t * ws              = ws_alloc.get();
    int32_t * d_offsets       = ws;
    int32_t * d_cursor        = d_offsets + (n_experts + 1);
    int32_t * d_tile_offsets  = d_cursor + n_experts;
    int32_t * d_n_tiles       = d_tile_offsets + (n_experts + 1);
    int32_t * d_invalid_count = d_n_tiles + 1;
    int32_t * d_sorted_s      = d_invalid_count + 1;
    int32_t * d_sorted_t      = d_sorted_s + n_pairs;
    int32_t * d_invalid_s     = d_sorted_t + n_pairs;
    int32_t * d_invalid_t     = d_invalid_s + n_pairs;

    ggml_cuda_pool_alloc<pq4_2_mma_tile_desc> tiles_dev(ctx.pool(id), (size_t)std::max<int64_t>(1, max_n_tiles));

    pq4_2_moe_group_and_tiles_kernel<<<1, 256, 0, stream>>>(
        (const char *)ids->data, n_used, n_tok, n_experts,
        ids->nb[0], ids->nb[1], (int32_t)nrows, (int32_t)tile_m, (int32_t)tile_n,
        d_offsets, d_cursor, d_tile_offsets, d_n_tiles, d_invalid_count,
        d_sorted_s, d_sorted_t, d_invalid_s, d_invalid_t, tiles_dev.get());

    // When src1 is shared across experts (n_x == 1), quantize each unique token once (8x less FWHT
    // work and L2-resident q8_buf) and gather directly by sorted_t inside the MMA CTA.
    const bool direct_tok_src = (n_x == 1) && ((src1->nb[2] % sizeof(float)) == 0);
    const int64_t q8_rows     = direct_tok_src ? n_tok : n_pairs;
    ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * q8_rows));

    if (direct_tok_src) {
        const int64_t src1_stride_tok = (int64_t)(src1->nb[2] / sizeof(float));
        pq4_2_launch_quantize_q8_r(
            (const float *)src1->data, q8_buf.get(), ncols, 1, n_tok,
            0, src1_stride_tok, 0, n_halves, stream);
    } else {
        const int total_halves = (int)(n_halves * n_pairs);
        pq4_2_gather_quantize_q8_r_kernel<<<(total_halves + 3) / 4, 128, 0, stream>>>(
            (const char *)src1->data, q8_buf.get(), (int)n_halves, n_x, n_experts,
            src1->nb[1], src1->nb[2], d_offsets, d_sorted_s, d_sorted_t);
    }

    if (use_n16) {
        constexpr size_t smem_size = pq4_2_mma_grouped_n16_smem_bytes();
        CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_2_s8_mma_grouped_n16, smem_size);
        mul_mat_tgemm_pq4_2_s8_mma_grouped_n16<<<(unsigned)max_n_tiles, dim3(32, PQ42_MMA_GN_NWARPS), smem_size, stream>>>(
            src0->data, q8_buf.get(), (float *)dst->data, tiles_dev.get(),
            d_sorted_s, d_sorted_t, direct_tok_src,
            (int)ncols, (int)nrows, (int64_t)src0->nb[2], n_halves,
            dst_stride_col, dst_stride_tok, d_n_tiles);
    } else {
        constexpr size_t smem_size = pq4_2_mma_grouped_smem_bytes();
        CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_2_s8_mma_grouped, smem_size);
        mul_mat_tgemm_pq4_2_s8_mma_grouped<<<(unsigned)max_n_tiles, dim3(32, PQ42_MMA_G_NWARPS), smem_size, stream>>>(
            src0->data, q8_buf.get(), (float *)dst->data, tiles_dev.get(),
            (int)ncols, (int)nrows, (int64_t)src0->nb[2], n_halves,
            dst_stride_tok, d_n_tiles, d_sorted_s, d_sorted_t, direct_tok_src, dst_stride_col);
    }

    if (may_have_neg_ids) {
        pq4_2_moe_zero_invalid_kernel<<<(unsigned)((nrows + 255) / 256), 256, 0, stream>>>(
            (float *)dst->data, nrows, dst_stride_col, dst_stride_tok,
            d_invalid_count, d_invalid_s, d_invalid_t);
    }

    return true;
}

static bool ggml_cuda_mul_mat_id_pq4_2_swiglu_grouped_gpu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_gate,
        const ggml_tensor * mm_up,
        const ggml_tensor * glu) {
    const int id = ggml_cuda_get_device();
    const ggml_tensor * w_gate = mm_gate->src[0];
    const ggml_tensor * w_up   = mm_up->src[0];
    const ggml_tensor * src1   = mm_gate->src[1];
    const ggml_tensor * ids    = mm_gate->src[2];

    const int64_t ncols          = w_gate->ne[0];
    const int64_t nrows          = w_gate->ne[1];
    const int64_t n_experts      = w_gate->ne[2];
    const int64_t n_used         = ids->ne[0];
    const int64_t n_tok          = glu->ne[2];
    const int64_t n_pairs        = n_used * n_tok;
    const int64_t n_halves       = ncols / QK_PQ4_2_ROT;
    const int64_t src1_stride_tok = (int64_t)(src1->nb[2] / sizeof(float));
    const int64_t dst_stride_col  = (int64_t)(glu->nb[1] / sizeof(float));
    const int64_t dst_stride_tok  = (int64_t)(glu->nb[2] / sizeof(float));

    const int64_t avg_tok_per_expert = (n_pairs + n_experts - 1) / n_experts;
    const bool    may_have_neg_ids   = pq4_2_ids_may_have_invalid(ids, n_experts);
    cudaStream_t  stream             = ctx.stream();

    if (n_tok >= 8 && avg_tok_per_expert <= 8 && pq4_2_moe_dp4a_enabled()) {
        ggml_cuda_pool_alloc<int32_t>             local_ws(ctx.pool(id));
        ggml_cuda_pool_alloc<pq4_2_mma_tile_desc> local_tiles(ctx.pool(id));
        const pq4_2_moe_n8_grouping grp = pq4_2_moe_prepare_n8_grouping(
            ctx, id, ids, n_used, n_tok, n_experts, local_ws, local_tiles);

        ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * n_tok));
        pq4_2_launch_quantize_q8_r(
            (const float *)src1->data, q8_buf.get(), ncols, 1, n_tok,
            0, src1_stride_tok, 0, n_halves, stream);

        const int64_t n_m = (nrows + PQ42_DP4A_GN8_SWIGLU_TILE_M - 1) / PQ42_DP4A_GN8_SWIGLU_TILE_M;
        const dim3 grid((unsigned)grp.max_n_ntiles, (unsigned)n_m);
        const dim3 block(32, PQ42_DP4A_GN8_NWARPS);
        mul_mat_id_pq4_2_dp4a_grouped_n8_swiglu<<<grid, block, 0, stream>>>(
            w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data, grp.tiles_dev,
            grp.d_sorted_s, grp.d_sorted_t,
            (int)ncols, (int)nrows, (int64_t)w_gate->nb[2], (int64_t)w_up->nb[2],
            n_halves, dst_stride_col, dst_stride_tok, grp.d_n_tiles);

        if (may_have_neg_ids) {
            pq4_2_moe_zero_invalid_kernel<<<(unsigned)((nrows + 255) / 256), 256, 0, stream>>>(
                (float *)glu->data, nrows, dst_stride_col, dst_stride_tok,
                grp.d_invalid_count, grp.d_invalid_s, grp.d_invalid_t);
        }
        return true;
    }

    const int64_t tile_m      = PQ42_MMA_GN_TILE_M;
    const int64_t tile_n      = PQ42_MMA_GN_TILE_N;
    const int64_t n_m         = (nrows + tile_m - 1) / tile_m;
    const int64_t k_max       = std::min<int64_t>(n_experts, n_pairs);
    const int64_t max_n_tiles = (k_max + (n_pairs - k_max) / tile_n) * n_m;

    const size_t n_ws_ints = (size_t)(3 * n_experts + 4) + (size_t)(4 * n_pairs);
    ggml_cuda_pool_alloc<int32_t> ws_alloc(ctx.pool(id), n_ws_ints);
    int32_t * ws              = ws_alloc.get();
    int32_t * d_offsets       = ws;
    int32_t * d_cursor        = d_offsets + (n_experts + 1);
    int32_t * d_tile_offsets  = d_cursor + n_experts;
    int32_t * d_n_tiles       = d_tile_offsets + (n_experts + 1);
    int32_t * d_invalid_count = d_n_tiles + 1;
    int32_t * d_sorted_s      = d_invalid_count + 1;
    int32_t * d_sorted_t      = d_sorted_s + n_pairs;
    int32_t * d_invalid_s     = d_sorted_t + n_pairs;
    int32_t * d_invalid_t     = d_invalid_s + n_pairs;

    ggml_cuda_pool_alloc<pq4_2_mma_tile_desc> tiles_dev(ctx.pool(id), (size_t)std::max<int64_t>(1, max_n_tiles));
    ggml_cuda_pool_alloc<block_q8_pq128_r>    q8_buf(ctx.pool(id), (size_t)(n_halves * n_tok));

    pq4_2_moe_group_and_tiles_kernel<<<1, 256, 0, stream>>>(
        (const char *)ids->data, n_used, n_tok, n_experts,
        ids->nb[0], ids->nb[1], (int32_t)nrows, (int32_t)tile_m, (int32_t)tile_n,
        d_offsets, d_cursor, d_tile_offsets, d_n_tiles, d_invalid_count,
        d_sorted_s, d_sorted_t, d_invalid_s, d_invalid_t, tiles_dev.get());

    pq4_2_launch_quantize_q8_r(
        (const float *)src1->data, q8_buf.get(), ncols, 1, n_tok,
        0, src1_stride_tok, 0, n_halves, stream);

    constexpr size_t smem_size = pq4_2_mma_grouped_n16_smem_bytes();
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_2_s8_mma_grouped_n16_swiglu, smem_size);
    mul_mat_tgemm_pq4_2_s8_mma_grouped_n16_swiglu<<<(unsigned)max_n_tiles, dim3(32, PQ42_MMA_GN_NWARPS), smem_size, stream>>>(
        w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data, tiles_dev.get(),
        d_sorted_s, d_sorted_t,
        (int)ncols, (int)nrows, (int64_t)w_gate->nb[2], (int64_t)w_up->nb[2],
        n_halves, dst_stride_col, dst_stride_tok, d_n_tiles);

    if (may_have_neg_ids) {
        pq4_2_moe_zero_invalid_kernel<<<(unsigned)((nrows + 255) / 256), 256, 0, stream>>>(
            (float *)glu->data, nrows, dst_stride_col, dst_stride_tok,
            d_invalid_count, d_invalid_s, d_invalid_t);
    }

    return true;
}

bool ggml_cuda_op_q4x_hc_down_silu_inject_pq4_2(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w_down,
        const ggml_tensor         * xn,
        const float                 scale,
        ggml_tensor               * lo_dst,
        const ggml_tensor         * w_inject,
        ggml_tensor               * inj_dst) {
    if (!w_down || !xn || !lo_dst)                                       return false;
    if (w_down->type != GGML_TYPE_PQ4_2 || xn->type != GGML_TYPE_F32 ||
        lo_dst->type != GGML_TYPE_F32)                                   return false;
    if (!ggml_is_contiguous(w_down) || !ggml_is_contiguous(xn) ||
        !ggml_is_contiguous(lo_dst))                                     return false;

    const int64_t K      = w_down->ne[0];
    const int64_t n_down = w_down->ne[1];
    const int64_t nt     = xn->ne[1];
    if ((K % QK_PQ4_2) != 0 || nt < 1 || nt > 8 || n_down <= 0)          return false;
    if (w_down->ne[2] != 1 || w_down->ne[3] != 1 || xn->ne[0] != K ||
        xn->ne[2] != 1 || xn->ne[3] != 1 ||
        lo_dst->ne[0] != n_down || lo_dst->ne[1] != nt ||
        lo_dst->ne[2] != 1 || lo_dst->ne[3] != 1)                        return false;

    int64_t n_inj = 0;
    const void * w_inj_ptr = nullptr;
    float * inj_ptr = nullptr;
    if (w_inject || inj_dst) {
        if (!w_inject || !inj_dst)                                       return false;
        if (w_inject->type != GGML_TYPE_PQ4_2 || inj_dst->type != GGML_TYPE_F32) return false;
        if (!ggml_is_contiguous(w_inject) || !ggml_is_contiguous(inj_dst))       return false;
        if (w_inject->ne[0] != K || w_inject->ne[2] != 1 || w_inject->ne[3] != 1 ||
            inj_dst->ne[0] != w_inject->ne[1] || inj_dst->ne[1] != nt ||
            inj_dst->ne[2] != 1 || inj_dst->ne[3] != 1)                  return false;
        n_inj     = w_inject->ne[1];
        w_inj_ptr = w_inject->data;
        inj_ptr   = (float *)inj_dst->data;
    }

    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();
    const int64_t n_halves = K / QK_PQ4_2_ROT;
    ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * nt));
    pq4_2_launch_quantize_q8_r((const float *)xn->data, q8_buf.get(), K, 1, nt, 0, K, 0, n_halves, stream);

    const unsigned grid = (unsigned)(n_down + n_inj);
    const dim3 block_dim(32, PQ4_2_WARP_ROWS);
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        k_q4x_hc_down_silu_inject_pq4_2<NT><<<grid, block_dim, 0, stream>>>(
            w_down->data, w_inj_ptr, q8_buf.get(),
            (float *)lo_dst->data, inj_ptr,
            (int)K, (int)n_down, (int)n_inj, scale, n_halves);
    };
    switch (nt) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    return true;
}

bool ggml_cuda_op_q4x_hc_up_gate_mean_pq4_2(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w_up,
        const ggml_tensor         * lo,
        const ggml_tensor         * xn,
        const ggml_tensor         * w_mean,
        ggml_tensor               * dst) {
    if (!w_up || !lo || !xn || !w_mean || !dst)                          return false;
    if (w_up->type != GGML_TYPE_PQ4_2 || lo->type != GGML_TYPE_F32 ||
        xn->type != GGML_TYPE_F32 || w_mean->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32)                                      return false;
    if (!ggml_is_contiguous(w_up) || !ggml_is_contiguous(lo) ||
        !ggml_is_contiguous(xn) || !ggml_is_contiguous(w_mean) ||
        !ggml_is_contiguous(dst))                                        return false;

    const int64_t K      = w_up->ne[0];
    const int64_t n_embd = dst->ne[0];
    const int64_t nt     = dst->ne[1];
    const int64_t hc     = w_mean->ne[1];
    if ((K % QK_PQ4_2) != 0 || nt < 1 || nt > 8 || hc < 1 || hc > 8 || n_embd <= 0) return false;
    if (w_up->ne[1] != n_embd * hc || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
        lo->ne[0] != K || lo->ne[1] != nt || lo->ne[2] != 1 || lo->ne[3] != 1 ||
        xn->ne[0] != n_embd * hc || xn->ne[1] != nt || xn->ne[2] != 1 || xn->ne[3] != 1 ||
        w_mean->ne[0] != 1 || w_mean->ne[2] != nt || w_mean->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1)                              return false;

    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
        const uintptr_t a0 = (uintptr_t)a->data;
        const uintptr_t a1 = a0 + ggml_nbytes(a);
        const uintptr_t b0 = (uintptr_t)b->data;
        const uintptr_t b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    if (overlaps(dst, xn) || overlaps(dst, w_mean) || overlaps(dst, w_up)) return false;

    cudaStream_t stream = ctx.stream();
    const int64_t n_halves = K / QK_PQ4_2_ROT;
    const unsigned grid = (unsigned)((n_embd + PQ4_2_BLOCK_ROWS - 1) / PQ4_2_BLOCK_ROWS);
    const dim3 block_dim(32, PQ4_2_WARP_ROWS);

    const bool can_fuse_fwht = K <= 512 && !overlaps(dst, lo) &&
                               (((uintptr_t)lo->data & 15u) == 0u);
    if (can_fuse_fwht) {
        const size_t smem_bytes = (size_t)nt * (size_t)n_halves * sizeof(block_q8_pq128_r);
        auto launch_f = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            k_q4x_hc_up_gate_mean_pq4_2<NT, true><<<grid, block_dim, smem_bytes, stream>>>(
                w_up->data, lo->data, (const float *)xn->data, (const float *)w_mean->data,
                (float *)dst->data, (int)K, (int)n_embd, (int)hc, 0);
        };
        switch (nt) {
            case 1: launch_f(std::integral_constant<int, 1>{}); break;
            case 2: launch_f(std::integral_constant<int, 2>{}); break;
            case 3: launch_f(std::integral_constant<int, 3>{}); break;
            case 4: launch_f(std::integral_constant<int, 4>{}); break;
            case 5: launch_f(std::integral_constant<int, 5>{}); break;
            case 6: launch_f(std::integral_constant<int, 6>{}); break;
            case 7: launch_f(std::integral_constant<int, 7>{}); break;
            case 8: launch_f(std::integral_constant<int, 8>{}); break;
            default: return false;
        }
        return true;
    }

    const int id = ggml_cuda_get_device();
    ggml_cuda_pool_alloc<block_q8_pq128_r> q8_buf(ctx.pool(id), (size_t)(n_halves * nt));
    pq4_2_launch_quantize_q8_r((const float *)lo->data, q8_buf.get(), K, 1, nt, 0, K, 0, n_halves, stream);

    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        k_q4x_hc_up_gate_mean_pq4_2<NT, false><<<grid, block_dim, 0, stream>>>(
            w_up->data, q8_buf.get(), (const float *)xn->data, (const float *)w_mean->data,
            (float *)dst->data, (int)K, (int)n_embd, (int)hc, n_halves);
    };
    switch (nt) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    return true;
}
