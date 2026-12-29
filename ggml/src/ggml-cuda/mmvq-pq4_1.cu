#include "common.cuh"
#include "vecdotq.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "common-arch.cuh"
#include "quantize.cuh"
#include "fwht.cuh"
#include "mma.cuh"
#include "cp-async.cuh"
#include "unary.cuh"
#include <algorithm>
#include <cstring>
#include <vector>

// PQ4_1 custom CUDA kernels for matmul.
// QK=128: one PQ4_1 block = 128 elements = 66 bytes (2 FP16 dr + 64 nibble bytes).
// Nibble packing: first-half/second-half:
//   qs[j] = elem[j] | (elem[j+64] << 4) for j=0..63
//   Elements 0-63: low nibbles of qs[0..63]
//   Elements 64-127: high nibbles of qs[0..63]
// Dequant: val[i] = dr * (nibble(i) - 8)
//
// Debug / diagnostic environment variables handled by ggml_cuda_mul_mat_pq4_1:
//   GGML_PQ41_TRACE=1      Print one line per dispatch with shape and path
//                           (wmma / mma / dp4a-vec / dp4a-loop).  Handy when
//                           bisecting which kernel a problem is coming from.
//   GGML_PQ41_NO_WMMA=1    Force the HIP fallback path (dp4a-loop) even when
//                           hardware supports WMMA.  Lets you diff WMMA vs
//                           dp4a output directly for correctness regressions.
// Both checks are in the dispatcher (once per matmul) — negligible runtime cost.

#define PQ4_1_BLK  128
#define PQ4_1_WARP_ROWS 4
#define PQ4_1_ROWS_PER_WARP 2
#define PQ4_1_BLOCK_ROWS (PQ4_1_WARP_ROWS * PQ4_1_ROWS_PER_WARP)
#define PQ4_1_FUSED_WARPS 4

// Subtract 8 from each byte of a 4-byte packed nibble word (each byte in [0..15])
// into signed int8 [-8..7] with no cross-byte borrow. Avoids HIP software __vsubss4.
static __device__ __forceinline__ int pq4_1_sub8_i8x4(const uint32_t nibbles) {
    return (int)(((nibbles | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
}

static __device__ __forceinline__ void pq4_1_load_u32x2(const uint8_t * qs, const int byte_off, uint32_t & w0, uint32_t & w1) {
#if defined(GGML_USE_HIP)
    // GCN/RDNA global_load_b32/b64 handles 2-byte aligned addresses natively.
    uint64_t v64;
    memcpy(&v64, qs + byte_off, sizeof(v64));
    w0 = (uint32_t)v64;
    w1 = (uint32_t)(v64 >> 32);
#else
    w0 = (uint32_t)get_int_b2(qs, (byte_off >> 2) + 0);
    w1 = (uint32_t)get_int_b2(qs, (byte_off >> 2) + 1);
#endif
}

// In-block fused 128-element FWHT -> Q8_1 directly into shared memory.
// Eliminates the separate quantize_q8_1_fwht launch and global q8_buf round-trip
// for ncols <= 2048 (<= 2304 B of LDS).
static __device__ __forceinline__ void pq4_1_fwht_to_smem_q8_1(
        const float * __restrict__ src_row,
        block_q8_1 * __restrict__ smem_q8,
        const int n_blocks,
        const int warp_id,
        const int nwarps,
        const int lane) {
    for (int ib = warp_id; ib < n_blocks; ib += nwarps) {
        const float4 xi = ((const float4 *)(src_row + ib * PQ4_1_BLK))[lane];
        float v0 = xi.x, v1 = xi.y, v2 = xi.z, v3 = xi.w;

        // s=1
        {
            const float a0 = v0, b0 = v1, a1 = v2, b1 = v3;
            v0 = a0 + b0; v1 = a0 - b0;
            v2 = a1 + b1; v3 = a1 - b1;
        }
        // s=2
        {
            const float a0 = v0, b0 = v2, a1 = v1, b1 = v3;
            v0 = a0 + b0; v2 = a0 - b0;
            v1 = a1 + b1; v3 = a1 - b1;
        }
        // s=4..64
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

        constexpr float fwht_norm = 0.08838834764831845f;
        v0 *= fwht_norm; v1 *= fwht_norm; v2 *= fwht_norm; v3 *= fwht_norm;

        // 8 lanes per 32-element Q8_1 sub-block
        const int g   = lane >> 3;
        const int iqs = (lane & 7) << 2;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, offset));
        }

        const float d  = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        const uint32_t q0 = (uint8_t)(int8_t)rintf(v0 * id);
        const uint32_t q1 = (uint8_t)(int8_t)rintf(v1 * id);
        const uint32_t q2 = (uint8_t)(int8_t)rintf(v2 * id);
        const uint32_t q3 = (uint8_t)(int8_t)rintf(v3 * id);
        block_q8_1 * dst_blk = smem_q8 + ib * 4 + g;
        ((uint32_t *)dst_blk->qs)[lane & 7] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (iqs == 0) {
            dst_blk->ds = make_half2(d, 0.0f);
        }
    }
}

// Unified dp4a mat-vec for PQ4_1 with optional in-block fused FWHT->LDS Q8_1 (FUSED_FWHT=true):
//   - 8 lanes per 128-element PQ4_1 block (4 blocks/iter across 32 lanes)
//   - Each lane loads 8 contiguous bytes of blk->qs ONCE and processes both low and high nibbles
//   - 2 output rows per warp share the Q8_1 activation loads in registers
// Supports dense single/small-batch matmul (ids == nullptr, blockIdx.y = token)
// and MoE small-batch matmul (ids != nullptr, blockIdx.y = expert_col, blockIdx.z = tok).
template <bool FUSED_FWHT>
static __global__ void mul_mat_vec_pq4_1_dp4a(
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

    const int row0 = (blockIdx.x * PQ4_1_WARP_ROWS + threadIdx.y) * PQ4_1_ROWS_PER_WARP;
    const int row1 = row0 + 1;
    const bool has_row0 = row0 < nrows;
    const bool has_row1 = row1 < nrows;

    const int lane = threadIdx.x;
    const int n_blocks = ncols / PQ4_1_BLK;

    extern __shared__ char smem_raw[];
    const block_q8_1 * y_q8 = nullptr;

    if constexpr (FUSED_FWHT) {
        block_q8_1 * smem_q8 = (block_q8_1 *)smem_raw;
        const float * src_row = ((const float *)vy) + (int64_t)tok * y_stride_tok + (int64_t)expert_col * y_stride_col;
        pq4_1_fwht_to_smem_q8_1(src_row, smem_q8, n_blocks, threadIdx.y, PQ4_1_WARP_ROWS, lane);
        __syncthreads();
        y_q8 = smem_q8;
    } else {
        const int64_t y_base_blocks = (int64_t)tok * y_stride_tok + (int64_t)expert_col * y_stride_col;
        y_q8 = ((const block_q8_1 *)vy) + y_base_blocks;
    }

    if (!has_row0) return;

    const int64_t dst_base = (int64_t)tok * stride_tok_dst + (int64_t)expert_col * stride_col_dst;
    if (ids && expert_id < 0) {
        if (lane == 0) {
            dst[dst_base + row0] = 0.0f;
            if (has_row1) dst[dst_base + row1] = 0.0f;
        }
        return;
    }

    const block_pq4_1 * x_expert = (const block_pq4_1 *)((const char *)vx + (int64_t)expert_id * stride_expert_bytes);
    // Fast path for ncols == 256 (n_blocks == 2): split the warp into two 16-lane
    // halves (lanes 0..15 -> row0, lanes 16..31 -> row1) so all 32 lanes stay active.
    if (n_blocks == 2) {
        const int half_id = lane >> 4;
        const int row_my  = row0 + half_id;
        if (row_my < nrows) {
            const int s        = lane & 7;
            const int byte_off = s << 3;
            const int g_lo     = s >> 2;
            const int g_hi     = g_lo + 2;
            const int q8_w     = (s & 3) << 1;
            const int ib       = (lane >> 3) & 1;

            const block_q8_1 * bq8_lo = y_q8 + ib * 4 + g_lo;
            const block_q8_1 * bq8_hi = y_q8 + ib * 4 + g_hi;
            const float d_lo = __low2float(bq8_lo->ds);
            const float d_hi = __low2float(bq8_hi->ds);
            const int * q8_lo_p = (const int *)bq8_lo->qs;
            const int * q8_hi_p = (const int *)bq8_hi->qs;

            const block_pq4_1 * blk = x_expert + (int64_t)row_my * 2 + ib;
            const float dr = __half2float(blk->dr);
            uint32_t qs0, qs1;
            pq4_1_load_u32x2(blk->qs, byte_off, qs0, qs1);

            int32_t ilo = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs0 & 0x0F0F0F0Fu), q8_lo_p[q8_w + 0], 0);
            ilo         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs1 & 0x0F0F0F0Fu), q8_lo_p[q8_w + 1], ilo);
            int32_t ihi = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs0 >> 4) & 0x0F0F0F0Fu), q8_hi_p[q8_w + 0], 0);
            ihi         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs1 >> 4) & 0x0F0F0F0Fu), q8_hi_p[q8_w + 1], ihi);
            float sum = dr * (d_lo * (float)ilo + d_hi * (float)ihi);

            #pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum, offset);
            }
            if ((lane & 15) == 0) {
                dst[dst_base + row_my] = sum;
            }
        }
        return;
    }

    const block_pq4_1 * x_row0 = x_expert + (int64_t)row0 * n_blocks;
    const block_pq4_1 * x_row1 = has_row1 ? (x_row0 + n_blocks) : x_row0;

    // 8 lanes cooperatively process one 128-element PQ4_1 block:
    //   s = 0..7 -> byte_off = s*8 (64 bytes coalesced across 8 lanes)
    //   g_lo = s >> 2 (0 or 1), g_hi = g_lo + 2 (2 or 3)
    //   q8_word = (s & 3) * 2
    const int s        = lane & 7;
    const int byte_off = s << 3;
    const int g_lo     = s >> 2;
    const int g_hi     = g_lo + 2;
    const int q8_w     = (s & 3) << 1;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int ib = lane >> 3; ib < n_blocks; ib += 4) {
        const block_q8_1 * bq8_lo = y_q8 + ib * 4 + g_lo;
        const block_q8_1 * bq8_hi = y_q8 + ib * 4 + g_hi;
        const float d_lo = __low2float(bq8_lo->ds);
        const float d_hi = __low2float(bq8_hi->ds);
        const int * q8_lo_p = (const int *)bq8_lo->qs;
        const int * q8_hi_p = (const int *)bq8_hi->qs;
        const int q8_lo0 = q8_lo_p[q8_w + 0];
        const int q8_lo1 = q8_lo_p[q8_w + 1];
        const int q8_hi0 = q8_hi_p[q8_w + 0];
        const int q8_hi1 = q8_hi_p[q8_w + 1];

        const block_pq4_1 * blk0 = x_row0 + ib;
        const float dr0 = __half2float(blk0->dr);
        uint32_t qs00, qs01;
        pq4_1_load_u32x2(blk0->qs, byte_off, qs00, qs01);

        float dr1 = 0.0f;
        uint32_t qs10 = 0, qs11 = 0;
        if (has_row1) {
            const block_pq4_1 * blk1 = x_row1 + ib;
            dr1 = __half2float(blk1->dr);
            pq4_1_load_u32x2(blk1->qs, byte_off, qs10, qs11);
        }

        {
            int32_t ilo = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs00 & 0x0F0F0F0Fu), q8_lo0, 0);
            ilo         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs01 & 0x0F0F0F0Fu), q8_lo1, ilo);
            int32_t ihi = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs00 >> 4) & 0x0F0F0F0Fu), q8_hi0, 0);
            ihi         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs01 >> 4) & 0x0F0F0F0Fu), q8_hi1, ihi);
            sum0 += dr0 * (d_lo * (float)ilo + d_hi * (float)ihi);
        }

        if (has_row1) {
            int32_t ilo = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs10 & 0x0F0F0F0Fu), q8_lo0, 0);
            ilo         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs11 & 0x0F0F0F0Fu), q8_lo1, ilo);
            int32_t ihi = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs10 >> 4) & 0x0F0F0F0Fu), q8_hi0, 0);
            ihi         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs11 >> 4) & 0x0F0F0F0Fu), q8_hi1, ihi);
            sum1 += dr1 * (d_lo * (float)ilo + d_hi * (float)ihi);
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

// Multi-token in-block fused 128-element FWHT -> Q8_1 into shared memory for NT tokens.
template <int NT>
static __device__ __forceinline__ void pq4_1_fwht_to_smem_q8_1_multi(
        const float * __restrict__ src,
        block_q8_1 * __restrict__ smem_q8,
        const int n_blocks,
        const int64_t src_stride,
        const int warp_id,
        const int nwarps,
        const int lane) {
    const int total_fwht = NT * n_blocks;
    for (int idx = warp_id; idx < total_fwht; idx += nwarps) {
        const int t  = idx / n_blocks;
        const int ib = idx % n_blocks;
        const float * src_row = src + (int64_t)t * src_stride;
        const float4 xi = ((const float4 *)(src_row + ib * PQ4_1_BLK))[lane];
        float v0 = xi.x, v1 = xi.y, v2 = xi.z, v3 = xi.w;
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
        constexpr float fwht_norm = 0.08838834764831845f;
        v0 *= fwht_norm; v1 *= fwht_norm; v2 *= fwht_norm; v3 *= fwht_norm;
        const int g   = lane >> 3;
        const int iqs = (lane & 7) << 2;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, offset));
        }
        const float d  = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        const uint32_t q0 = (uint8_t)(int8_t)rintf(v0 * id);
        const uint32_t q1 = (uint8_t)(int8_t)rintf(v1 * id);
        const uint32_t q2 = (uint8_t)(int8_t)rintf(v2 * id);
        const uint32_t q3 = (uint8_t)(int8_t)rintf(v3 * id);
        block_q8_1 * dst_blk = smem_q8 + idx * 4 + g;
        ((uint32_t *)dst_blk->qs)[lane & 7] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (iqs == 0) {
            dst_blk->ds = make_half2(d, 0.0f);
        }
    }
}

// Multi-token weight-reuse dp4a mat-vec for small batches (NT in {2,3,4,5}, e.g. MTP verify):
// 2 rows/warp with interleaved dual-row weight loads and optional in-block FWHT->LDS.
template <int NT, bool FUSED_FWHT>
static __global__ void mul_mat_vec_pq4_1_dp4a_multi(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols, const int nrows,
        const int64_t dst_stride,
        const int64_t y_stride_tok) {

    const int lane     = threadIdx.x;
    const int n_blocks = ncols / PQ4_1_BLK;

    extern __shared__ char smem_raw[];
    const block_q8_1 * y_q8 = nullptr;
    int64_t y_stride_blocks = y_stride_tok;

    if constexpr (FUSED_FWHT) {
        block_q8_1 * smem_q8 = (block_q8_1 *)smem_raw;
        pq4_1_fwht_to_smem_q8_1_multi<NT>((const float *)vy, smem_q8, n_blocks, y_stride_tok,
                                          threadIdx.y, PQ4_1_WARP_ROWS, lane);
        __syncthreads();
        y_q8            = smem_q8;
        y_stride_blocks = n_blocks * 4;
    } else {
        y_q8 = (const block_q8_1 *)vy;
    }

    const int row0 = (blockIdx.x * PQ4_1_WARP_ROWS + threadIdx.y) * PQ4_1_ROWS_PER_WARP;
    if (row0 >= nrows) return;
    const int row1 = row0 + 1;
    const bool has_row1 = row1 < nrows;

    const block_pq4_1 * x_row0 = (const block_pq4_1 *)vx + (int64_t)row0 * n_blocks;
    const block_pq4_1 * x_row1 = has_row1 ? (x_row0 + n_blocks) : x_row0;

    const int s        = lane & 7;
    const int byte_off = s << 3;
    const int g_lo     = s >> 2;
    const int g_hi     = g_lo + 2;
    const int q8_w     = (s & 3) << 1;

    float sum0[NT];
    float sum1[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

    for (int ib = lane >> 3; ib < n_blocks; ib += 4) {
        const block_pq4_1 * blk0 = x_row0 + ib;
        const float dr0 = __half2float(blk0->dr);
        uint32_t qs00, qs01;
        pq4_1_load_u32x2(blk0->qs, byte_off, qs00, qs01);

        float dr1 = 0.0f;
        uint32_t qs10 = 0, qs11 = 0;
        if (has_row1) {
            const block_pq4_1 * blk1 = x_row1 + ib;
            dr1 = __half2float(blk1->dr);
            pq4_1_load_u32x2(blk1->qs, byte_off, qs10, qs11);
        }

        const int w0_lo0 = pq4_1_sub8_i8x4(qs00 & 0x0F0F0F0Fu);
        const int w0_lo1 = pq4_1_sub8_i8x4(qs01 & 0x0F0F0F0Fu);
        const int w0_hi0 = pq4_1_sub8_i8x4((qs00 >> 4) & 0x0F0F0F0Fu);
        const int w0_hi1 = pq4_1_sub8_i8x4((qs01 >> 4) & 0x0F0F0F0Fu);

        const int w1_lo0 = has_row1 ? pq4_1_sub8_i8x4(qs10 & 0x0F0F0F0Fu) : 0;
        const int w1_lo1 = has_row1 ? pq4_1_sub8_i8x4(qs11 & 0x0F0F0F0Fu) : 0;
        const int w1_hi0 = has_row1 ? pq4_1_sub8_i8x4((qs10 >> 4) & 0x0F0F0F0Fu) : 0;
        const int w1_hi1 = has_row1 ? pq4_1_sub8_i8x4((qs11 >> 4) & 0x0F0F0F0Fu) : 0;

        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const block_q8_1 * yt     = y_q8 + (int64_t)t * y_stride_blocks;
            const block_q8_1 * bq8_lo = yt + ib * 4 + g_lo;
            const block_q8_1 * bq8_hi = yt + ib * 4 + g_hi;
            const float d_lo = __low2float(bq8_lo->ds);
            const float d_hi = __low2float(bq8_hi->ds);
            const int * lp = (const int *)bq8_lo->qs;
            const int * hp = (const int *)bq8_hi->qs;
            const int q8_lo0 = lp[q8_w + 0];
            const int q8_lo1 = lp[q8_w + 1];
            const int q8_hi0 = hp[q8_w + 0];
            const int q8_hi1 = hp[q8_w + 1];

            int32_t ilo0 = ggml_cuda_dp4a(w0_lo0, q8_lo0, 0);
            ilo0         = ggml_cuda_dp4a(w0_lo1, q8_lo1, ilo0);
            int32_t ihi0 = ggml_cuda_dp4a(w0_hi0, q8_hi0, 0);
            ihi0         = ggml_cuda_dp4a(w0_hi1, q8_hi1, ihi0);
            sum0[t] += dr0 * (d_lo * (float)ilo0 + d_hi * (float)ihi0);

            if (has_row1) {
                int32_t ilo1 = ggml_cuda_dp4a(w1_lo0, q8_lo0, 0);
                ilo1         = ggml_cuda_dp4a(w1_lo1, q8_lo1, ilo1);
                int32_t ihi1 = ggml_cuda_dp4a(w1_hi0, q8_hi0, 0);
                ihi1         = ggml_cuda_dp4a(w1_hi1, q8_hi1, ihi1);
                sum1[t] += dr1 * (d_lo * (float)ilo1 + d_hi * (float)ihi1);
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

// Multi-token fused QKV (2-way or 3-way) with 2 rows/warp and weight reuse across NT tokens.
template <int NT>
static __global__ void mul_mat_vec_pq4_1_dp4a_qkv_multi(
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
        const int64_t y_stride_tok_blocks) {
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

    const int row0 = (local_bx * PQ4_1_WARP_ROWS + threadIdx.y) * PQ4_1_ROWS_PER_WARP;
    if (row0 >= nrows) return;
    const int row1 = row0 + 1;
    const bool has_row1 = row1 < nrows;

    const int lane     = threadIdx.x;
    const int n_blocks = ncols / PQ4_1_BLK;
    const block_pq4_1 * x_row0 = (const block_pq4_1 *)vx + (int64_t)row0 * n_blocks;
    const block_pq4_1 * x_row1 = has_row1 ? (x_row0 + n_blocks) : x_row0;
    const block_q8_1  * y_q8   = (const block_q8_1 *)vy_q8;

    const int s        = lane & 7;
    const int byte_off = s << 3;
    const int g_lo     = s >> 2;
    const int g_hi     = g_lo + 2;
    const int q8_w     = (s & 3) << 1;

    float sum0[NT];
    float sum1[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

    for (int ib = lane >> 3; ib < n_blocks; ib += 4) {
        const block_pq4_1 * blk0 = x_row0 + ib;
        const float dr0 = __half2float(blk0->dr);
        uint32_t qs00, qs01;
        pq4_1_load_u32x2(blk0->qs, byte_off, qs00, qs01);

        float dr1 = 0.0f;
        uint32_t qs10 = 0, qs11 = 0;
        if (has_row1) {
            const block_pq4_1 * blk1 = x_row1 + ib;
            dr1 = __half2float(blk1->dr);
            pq4_1_load_u32x2(blk1->qs, byte_off, qs10, qs11);
        }

        const int w0_lo0 = pq4_1_sub8_i8x4(qs00 & 0x0F0F0F0Fu);
        const int w0_lo1 = pq4_1_sub8_i8x4(qs01 & 0x0F0F0F0Fu);
        const int w0_hi0 = pq4_1_sub8_i8x4((qs00 >> 4) & 0x0F0F0F0Fu);
        const int w0_hi1 = pq4_1_sub8_i8x4((qs01 >> 4) & 0x0F0F0F0Fu);

        const int w1_lo0 = has_row1 ? pq4_1_sub8_i8x4(qs10 & 0x0F0F0F0Fu) : 0;
        const int w1_lo1 = has_row1 ? pq4_1_sub8_i8x4(qs11 & 0x0F0F0F0Fu) : 0;
        const int w1_hi0 = has_row1 ? pq4_1_sub8_i8x4((qs10 >> 4) & 0x0F0F0F0Fu) : 0;
        const int w1_hi1 = has_row1 ? pq4_1_sub8_i8x4((qs11 >> 4) & 0x0F0F0F0Fu) : 0;

        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const block_q8_1 * yt     = y_q8 + (int64_t)t * y_stride_tok_blocks;
            const block_q8_1 * bq8_lo = yt + ib * 4 + g_lo;
            const block_q8_1 * bq8_hi = yt + ib * 4 + g_hi;
            const float d_lo = __low2float(bq8_lo->ds);
            const float d_hi = __low2float(bq8_hi->ds);
            const int * lp = (const int *)bq8_lo->qs;
            const int * hp = (const int *)bq8_hi->qs;
            const int q8_lo0 = lp[q8_w + 0];
            const int q8_lo1 = lp[q8_w + 1];
            const int q8_hi0 = hp[q8_w + 0];
            const int q8_hi1 = hp[q8_w + 1];

            int32_t ilo0 = ggml_cuda_dp4a(w0_lo0, q8_lo0, 0);
            ilo0         = ggml_cuda_dp4a(w0_lo1, q8_lo1, ilo0);
            int32_t ihi0 = ggml_cuda_dp4a(w0_hi0, q8_hi0, 0);
            ihi0         = ggml_cuda_dp4a(w0_hi1, q8_hi1, ihi0);
            sum0[t] += dr0 * (d_lo * (float)ilo0 + d_hi * (float)ihi0);

            if (has_row1) {
                int32_t ilo1 = ggml_cuda_dp4a(w1_lo0, q8_lo0, 0);
                ilo1         = ggml_cuda_dp4a(w1_lo1, q8_lo1, ilo1);
                int32_t ihi1 = ggml_cuda_dp4a(w1_hi0, q8_hi0, 0);
                ihi1         = ggml_cuda_dp4a(w1_hi1, q8_hi1, ihi1);
                sum1[t] += dr1 * (d_lo * (float)ilo1 + d_hi * (float)ihi1);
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

// Multi-token split-K fused QKV for small total_nrows (e.g. ssm_alpha + ssm_beta).
template <int NT>
static __global__ void mul_mat_vec_pq4_1_dp4a_qkv_splitk_multi(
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
        const int64_t y_stride_tok_blocks) {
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

    const int lane     = threadIdx.x;
    const int warp_id  = threadIdx.y;
    const int n_blocks = ncols / PQ4_1_BLK;
    const block_pq4_1 * x_row = (const block_pq4_1 *)vx + (int64_t)row * n_blocks;
    const block_q8_1  * y_q8  = (const block_q8_1 *)vy_q8;

    const int s        = lane & 7;
    const int byte_off = s << 3;
    const int g_lo     = s >> 2;
    const int g_hi     = g_lo + 2;
    const int q8_w     = (s & 3) << 1;

    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) sum[t] = 0.0f;

    for (int ib = warp_id * 4 + (lane >> 3); ib < n_blocks; ib += 16) {
        const block_pq4_1 * blk = x_row + ib;
        const float dr = __half2float(blk->dr);
        uint32_t qs0, qs1;
        pq4_1_load_u32x2(blk->qs, byte_off, qs0, qs1);

        const int w_lo0 = pq4_1_sub8_i8x4(qs0 & 0x0F0F0F0Fu);
        const int w_lo1 = pq4_1_sub8_i8x4(qs1 & 0x0F0F0F0Fu);
        const int w_hi0 = pq4_1_sub8_i8x4((qs0 >> 4) & 0x0F0F0F0Fu);
        const int w_hi1 = pq4_1_sub8_i8x4((qs1 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const block_q8_1 * yt     = y_q8 + (int64_t)t * y_stride_tok_blocks;
            const block_q8_1 * bq8_lo = yt + ib * 4 + g_lo;
            const block_q8_1 * bq8_hi = yt + ib * 4 + g_hi;
            const float d_lo = __low2float(bq8_lo->ds);
            const float d_hi = __low2float(bq8_hi->ds);
            const int * lp = (const int *)bq8_lo->qs;
            const int * hp = (const int *)bq8_hi->qs;

            int32_t ilo = ggml_cuda_dp4a(w_lo0, lp[q8_w + 0], 0);
            ilo         = ggml_cuda_dp4a(w_lo1, lp[q8_w + 1], ilo);
            int32_t ihi = ggml_cuda_dp4a(w_hi0, hp[q8_w + 0], 0);
            ihi         = ggml_cuda_dp4a(w_hi1, hp[q8_w + 1], ihi);
            sum[t] += dr * (d_lo * (float)ilo + d_hi * (float)ihi);
        }
    }

    __shared__ float smem[PQ4_1_WARP_ROWS][NT];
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
        for (int w = 0; w < PQ4_1_WARP_ROWS; w++) total += smem[w][lane];
        dst[(int64_t)lane * dst_stride + row] = total;
    }
}

// Multi-token fused dense FFN+GLU (shared experts / dense FFNs, NT in {2,3,4,5}):
// loads gate and up weight blocks ONCE, dots across all NT tokens, and applies SwiGLU/GeGLU inline.
template <bool IS_SWIGLU, int NT, bool FUSED_FWHT>
static __global__ void mul_mat_vec_pq4_1_dp4a_ffn_glu_multi(
        const void * __restrict__ vx_gate,
        const void * __restrict__ vx_up,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int64_t dst_stride,
        const int64_t y_stride_tok) {
    const int lane     = threadIdx.x;
    const int n_blocks = ncols / PQ4_1_BLK;

    extern __shared__ char smem_raw[];
    const block_q8_1 * y_q8 = nullptr;
    int64_t y_stride_blocks = y_stride_tok;

    if constexpr (FUSED_FWHT) {
        block_q8_1 * smem_q8 = (block_q8_1 *)smem_raw;
        pq4_1_fwht_to_smem_q8_1_multi<NT>((const float *)vy, smem_q8, n_blocks, y_stride_tok,
                                          threadIdx.y, PQ4_1_WARP_ROWS, lane);
        __syncthreads();
        y_q8            = smem_q8;
        y_stride_blocks = n_blocks * 4;
    } else {
        y_q8 = (const block_q8_1 *)vy;
    }

    const int row = (int)blockIdx.x * PQ4_1_WARP_ROWS + (int)threadIdx.y;
    if (row >= nrows) return;

    const block_pq4_1 * x_row_gate = (const block_pq4_1 *)vx_gate + (int64_t)row * n_blocks;
    const block_pq4_1 * x_row_up   = (const block_pq4_1 *)vx_up   + (int64_t)row * n_blocks;

    const int s        = lane & 7;
    const int byte_off = s << 3;
    const int g_lo     = s >> 2;
    const int g_hi     = g_lo + 2;
    const int q8_w     = (s & 3) << 1;

    float sum_gate[NT];
    float sum_up[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) { sum_gate[t] = 0.0f; sum_up[t] = 0.0f; }

    for (int ib = lane >> 3; ib < n_blocks; ib += 4) {
        const block_pq4_1 * blk_g = x_row_gate + ib;
        const block_pq4_1 * blk_u = x_row_up   + ib;
        const float dr_g = __half2float(blk_g->dr);
        const float dr_u = __half2float(blk_u->dr);
        uint32_t qg0, qg1, qu0, qu1;
        pq4_1_load_u32x2(blk_g->qs, byte_off, qg0, qg1);
        pq4_1_load_u32x2(blk_u->qs, byte_off, qu0, qu1);

        const int wg_lo0 = pq4_1_sub8_i8x4(qg0 & 0x0F0F0F0Fu);
        const int wg_lo1 = pq4_1_sub8_i8x4(qg1 & 0x0F0F0F0Fu);
        const int wg_hi0 = pq4_1_sub8_i8x4((qg0 >> 4) & 0x0F0F0F0Fu);
        const int wg_hi1 = pq4_1_sub8_i8x4((qg1 >> 4) & 0x0F0F0F0Fu);

        const int wu_lo0 = pq4_1_sub8_i8x4(qu0 & 0x0F0F0F0Fu);
        const int wu_lo1 = pq4_1_sub8_i8x4(qu1 & 0x0F0F0F0Fu);
        const int wu_hi0 = pq4_1_sub8_i8x4((qu0 >> 4) & 0x0F0F0F0Fu);
        const int wu_hi1 = pq4_1_sub8_i8x4((qu1 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const block_q8_1 * yt     = y_q8 + (int64_t)t * y_stride_blocks;
            const block_q8_1 * bq8_lo = yt + ib * 4 + g_lo;
            const block_q8_1 * bq8_hi = yt + ib * 4 + g_hi;
            const float d_lo = __low2float(bq8_lo->ds);
            const float d_hi = __low2float(bq8_hi->ds);
            const int * lp = (const int *)bq8_lo->qs;
            const int * hp = (const int *)bq8_hi->qs;
            const int q8_lo0 = lp[q8_w + 0];
            const int q8_lo1 = lp[q8_w + 1];
            const int q8_hi0 = hp[q8_w + 0];
            const int q8_hi1 = hp[q8_w + 1];

            int32_t ilo_g = ggml_cuda_dp4a(wg_lo0, q8_lo0, 0);
            ilo_g         = ggml_cuda_dp4a(wg_lo1, q8_lo1, ilo_g);
            int32_t ihi_g = ggml_cuda_dp4a(wg_hi0, q8_hi0, 0);
            ihi_g         = ggml_cuda_dp4a(wg_hi1, q8_hi1, ihi_g);
            sum_gate[t] += dr_g * (d_lo * (float)ilo_g + d_hi * (float)ihi_g);

            int32_t ilo_u = ggml_cuda_dp4a(wu_lo0, q8_lo0, 0);
            ilo_u         = ggml_cuda_dp4a(wu_lo1, q8_lo1, ilo_u);
            int32_t ihi_u = ggml_cuda_dp4a(wu_hi0, q8_hi0, 0);
            ihi_u         = ggml_cuda_dp4a(wu_hi1, q8_hi1, ihi_u);
            sum_up[t] += dr_u * (d_lo * (float)ilo_u + d_hi * (float)ihi_u);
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

// Fused MoE down-projection (PQ4_1 MUL_MAT_ID) + DSV4_MOE_WSUM:
// 2 rows per warp, accumulating all active experts into registers before a single write.
static __global__ void mul_mat_id_pq4_1_dp4a_wsum(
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
    const int n_blocks = ncols / PQ4_1_BLK;

    const block_q8_1 * y_tok = ((const block_q8_1 *)vy) + (int64_t)tok * y_stride_tok;
    const int64_t y_col_blocks = y_stride_col;

    const int row0 = (blockIdx.x * PQ4_1_WARP_ROWS + threadIdx.y) * PQ4_1_ROWS_PER_WARP;
    if (row0 >= nrows) return;
    const int row1 = row0 + 1;
    const bool has_row1 = row1 < nrows;

    const int s        = lane & 7;
    const int byte_off = s << 3;
    const int g_lo     = s >> 2;
    const int g_hi     = g_lo + 2;
    const int q8_w     = (s & 3) << 1;

    const int32_t * ids_tok = ids + (int64_t)tok * ids_stride;
    const float   * w_tok   = weights + (int64_t)tok * w_stride;

    float total0 = 0.0f;
    float total1 = 0.0f;

    for (int e = 0; e < n_used; e++) {
        const int expert_id = ids_tok[e];
        if (expert_id < 0) continue;
        const float we = w_tok[e];

        const block_pq4_1 * x_row0 = (const block_pq4_1 *)((const char *)vx + (int64_t)expert_id * stride_expert_bytes)
                                   + (int64_t)row0 * n_blocks;
        const block_pq4_1 * x_row1 = has_row1 ? (x_row0 + n_blocks) : x_row0;
        const block_q8_1  * y_q8   = y_tok + (int64_t)e * y_col_blocks;

        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (int ib = lane >> 3; ib < n_blocks; ib += 4) {
            const block_q8_1 * bq8_lo = y_q8 + ib * 4 + g_lo;
            const block_q8_1 * bq8_hi = y_q8 + ib * 4 + g_hi;
            const float d_lo = __low2float(bq8_lo->ds);
            const float d_hi = __low2float(bq8_hi->ds);
            const int * q8_lo_p = (const int *)bq8_lo->qs;
            const int * q8_hi_p = (const int *)bq8_hi->qs;
            const int q8_lo0 = q8_lo_p[q8_w + 0];
            const int q8_lo1 = q8_lo_p[q8_w + 1];
            const int q8_hi0 = q8_hi_p[q8_w + 0];
            const int q8_hi1 = q8_hi_p[q8_w + 1];

            const block_pq4_1 * blk0 = x_row0 + ib;
            const float dr0 = __half2float(blk0->dr);
            uint32_t qs00, qs01;
            pq4_1_load_u32x2(blk0->qs, byte_off, qs00, qs01);

            float dr1 = 0.0f;
            uint32_t qs10 = 0, qs11 = 0;
            if (has_row1) {
                const block_pq4_1 * blk1 = x_row1 + ib;
                dr1 = __half2float(blk1->dr);
                pq4_1_load_u32x2(blk1->qs, byte_off, qs10, qs11);
            }

            {
                int32_t ilo = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs00 & 0x0F0F0F0Fu), q8_lo0, 0);
                ilo         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs01 & 0x0F0F0F0Fu), q8_lo1, ilo);
                int32_t ihi = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs00 >> 4) & 0x0F0F0F0Fu), q8_hi0, 0);
                ihi         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs01 >> 4) & 0x0F0F0F0Fu), q8_hi1, ihi);
                sum0 += dr0 * (d_lo * (float)ilo + d_hi * (float)ihi);
            }
            if (has_row1) {
                int32_t ilo = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs10 & 0x0F0F0F0Fu), q8_lo0, 0);
                ilo         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs11 & 0x0F0F0F0Fu), q8_lo1, ilo);
                int32_t ihi = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs10 >> 4) & 0x0F0F0F0Fu), q8_hi0, 0);
                ihi         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs11 >> 4) & 0x0F0F0F0Fu), q8_hi1, ihi);
                sum1 += dr1 * (d_lo * (float)ilo + d_hi * (float)ihi);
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

// High-occupancy split-K single-row-per-block mat-vec for small nrows and large ncols
// (e.g. nrows <= 512, ncols >= 4096): 4 warps cooperate on 1 output row, creating 8x more blocks.
static __global__ void mul_mat_vec_pq4_1_dp4a_qkv_splitk(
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
    const int flat_row = blockIdx.x;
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

    const int lane     = threadIdx.x;
    const int warp_id  = threadIdx.y;
    const int n_blocks = ncols / PQ4_1_BLK;
    const block_pq4_1 * x_row = (const block_pq4_1 *)vx + (int64_t)row * n_blocks;
    const block_q8_1  * y_q8  = (const block_q8_1 *)vy_q8;

    const int s        = lane & 7;
    const int byte_off = s << 3;
    const int g_lo     = s >> 2;
    const int g_hi     = g_lo + 2;
    const int q8_w     = (s & 3) << 1;

    float sum = 0.0f;
    // 4 warps * 4 blocks/warp = 16 blocks per iteration across the block
    for (int ib = warp_id * 4 + (lane >> 3); ib < n_blocks; ib += 16) {
        const block_q8_1 * bq8_lo = y_q8 + ib * 4 + g_lo;
        const block_q8_1 * bq8_hi = y_q8 + ib * 4 + g_hi;
        const float d_lo = __low2float(bq8_lo->ds);
        const float d_hi = __low2float(bq8_hi->ds);
        const int * q8_lo_p = (const int *)bq8_lo->qs;
        const int * q8_hi_p = (const int *)bq8_hi->qs;

        const block_pq4_1 * blk = x_row + ib;
        const float dr = __half2float(blk->dr);
        uint32_t qs0, qs1;
        pq4_1_load_u32x2(blk->qs, byte_off, qs0, qs1);

        int32_t ilo = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs0 & 0x0F0F0F0Fu), q8_lo_p[q8_w + 0], 0);
        ilo         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs1 & 0x0F0F0F0Fu), q8_lo_p[q8_w + 1], ilo);
        int32_t ihi = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs0 >> 4) & 0x0F0F0F0Fu), q8_hi_p[q8_w + 0], 0);
        ihi         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs1 >> 4) & 0x0F0F0F0Fu), q8_hi_p[q8_w + 1], ihi);
        sum += dr * (d_lo * (float)ilo + d_hi * (float)ihi);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum, offset);
    }

    __shared__ float warp_sums[PQ4_1_WARP_ROWS];
    if (lane == 0) warp_sums[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < PQ4_1_WARP_ROWS; w++) total += warp_sums[w];
        dst[row] = total;
    }
}

// Fused triple/double dp4a mat-vec for PQ4_1 with flat 1D block scheduling (no wasted blocks
// when nrows_q != nrows_k != nrows_v) and optional in-block FWHT->LDS Q8_1.
template <bool FUSED_FWHT>
static __global__ void mul_mat_vec_pq4_1_dp4a_qkv(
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

    const int lane     = threadIdx.x;
    const int n_blocks = ncols / PQ4_1_BLK;

    extern __shared__ char smem_raw[];
    const block_q8_1 * y_q8 = nullptr;
    if constexpr (FUSED_FWHT) {
        block_q8_1 * smem_q8 = (block_q8_1 *)smem_raw;
        pq4_1_fwht_to_smem_q8_1((const float *)vy, smem_q8, n_blocks, threadIdx.y, PQ4_1_WARP_ROWS, lane);
        __syncthreads();
        y_q8 = smem_q8;
    } else {
        y_q8 = (const block_q8_1 *)vy;
    }

    const int row0 = (local_bx * PQ4_1_WARP_ROWS + threadIdx.y) * PQ4_1_ROWS_PER_WARP;
    if (row0 >= nrows) return;
    const int row1 = row0 + 1;
    const bool has_row1 = row1 < nrows;

    const block_pq4_1 * x_row0 = (const block_pq4_1 *)vx + (int64_t)row0 * n_blocks;
    const block_pq4_1 * x_row1 = has_row1 ? (x_row0 + n_blocks) : x_row0;

    const int s        = lane & 7;
    const int byte_off = s << 3;
    const int g_lo     = s >> 2;
    const int g_hi     = g_lo + 2;
    const int q8_w     = (s & 3) << 1;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int ib = lane >> 3; ib < n_blocks; ib += 4) {
        const block_q8_1 * bq8_lo = y_q8 + ib * 4 + g_lo;
        const block_q8_1 * bq8_hi = y_q8 + ib * 4 + g_hi;
        const float d_lo = __low2float(bq8_lo->ds);
        const float d_hi = __low2float(bq8_hi->ds);
        const int * q8_lo_p = (const int *)bq8_lo->qs;
        const int * q8_hi_p = (const int *)bq8_hi->qs;
        const int q8_lo0 = q8_lo_p[q8_w + 0];
        const int q8_lo1 = q8_lo_p[q8_w + 1];
        const int q8_hi0 = q8_hi_p[q8_w + 0];
        const int q8_hi1 = q8_hi_p[q8_w + 1];

        const block_pq4_1 * blk0 = x_row0 + ib;
        const float dr0 = __half2float(blk0->dr);
        uint32_t qs00, qs01;
        pq4_1_load_u32x2(blk0->qs, byte_off, qs00, qs01);

        float dr1 = 0.0f;
        uint32_t qs10 = 0, qs11 = 0;
        if (has_row1) {
            const block_pq4_1 * blk1 = x_row1 + ib;
            dr1 = __half2float(blk1->dr);
            pq4_1_load_u32x2(blk1->qs, byte_off, qs10, qs11);
        }

        {
            int32_t ilo = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs00 & 0x0F0F0F0Fu), q8_lo0, 0);
            ilo         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs01 & 0x0F0F0F0Fu), q8_lo1, ilo);
            int32_t ihi = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs00 >> 4) & 0x0F0F0F0Fu), q8_hi0, 0);
            ihi         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs01 >> 4) & 0x0F0F0F0Fu), q8_hi1, ihi);
            sum0 += dr0 * (d_lo * (float)ilo + d_hi * (float)ihi);
        }

        if (has_row1) {
            int32_t ilo = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs10 & 0x0F0F0F0Fu), q8_lo0, 0);
            ilo         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qs11 & 0x0F0F0F0Fu), q8_lo1, ilo);
            int32_t ihi = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs10 >> 4) & 0x0F0F0F0Fu), q8_hi0, 0);
            ihi         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qs11 >> 4) & 0x0F0F0F0Fu), q8_hi1, ihi);
            sum1 += dr1 * (d_lo * (float)ilo + d_hi * (float)ihi);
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

// Fused FFN+GLU (SWIGLU or GEGLU) dp4a mat-vec for PQ4_1.
// Supports both dense (ids == nullptr) and small-batch MoE (ids != nullptr, 1..8 tokens).
// Computes gate and up in lockstep sharing y_q8 in registers/LDS and applies the GLU activation inline.
template <bool IS_SWIGLU, bool FUSED_FWHT>
static __global__ void mul_mat_vec_pq4_1_dp4a_ffn_glu(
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

    const int lane     = threadIdx.x;
    const int n_blocks = ncols / PQ4_1_BLK;

    extern __shared__ char smem_raw[];
    const block_q8_1 * y_q8 = nullptr;
    if constexpr (FUSED_FWHT) {
        block_q8_1 * smem_q8 = (block_q8_1 *)smem_raw;
        const float * src_row = ((const float *)vy) + (int64_t)tok * y_stride_tok;
        pq4_1_fwht_to_smem_q8_1(src_row, smem_q8, n_blocks, threadIdx.y, PQ4_1_WARP_ROWS, lane);
        __syncthreads();
        y_q8 = smem_q8;
    } else {
        y_q8 = ((const block_q8_1 *)vy) + (int64_t)tok * y_stride_tok;
    }

    const int row = blockIdx.x * PQ4_1_WARP_ROWS + threadIdx.y;
    if (row >= nrows) return;

    const int64_t dst_base = (int64_t)tok * stride_tok_dst + (int64_t)expert_col * stride_col_dst;
    if (ids && expert_id < 0) {
        if (lane == 0) dst[dst_base + row] = 0.0f;
        return;
    }

    const block_pq4_1 * x_row_gate = (const block_pq4_1 *)((const char *)vx_gate + (int64_t)expert_id * stride_expert_bytes_gate) + (int64_t)row * n_blocks;
    const block_pq4_1 * x_row_up   = (const block_pq4_1 *)((const char *)vx_up   + (int64_t)expert_id * stride_expert_bytes_up)   + (int64_t)row * n_blocks;

    const int s        = lane & 7;
    const int byte_off = s << 3;
    const int g_lo     = s >> 2;
    const int g_hi     = g_lo + 2;
    const int q8_w     = (s & 3) << 1;

    float sum_gate = 0.0f;
    float sum_up   = 0.0f;

    for (int ib = lane >> 3; ib < n_blocks; ib += 4) {
        const block_q8_1 * bq8_lo = y_q8 + ib * 4 + g_lo;
        const block_q8_1 * bq8_hi = y_q8 + ib * 4 + g_hi;
        const float d_lo = __low2float(bq8_lo->ds);
        const float d_hi = __low2float(bq8_hi->ds);
        const int * q8_lo_p = (const int *)bq8_lo->qs;
        const int * q8_hi_p = (const int *)bq8_hi->qs;
        const int q8_lo0 = q8_lo_p[q8_w + 0];
        const int q8_lo1 = q8_lo_p[q8_w + 1];
        const int q8_hi0 = q8_hi_p[q8_w + 0];
        const int q8_hi1 = q8_hi_p[q8_w + 1];

        const block_pq4_1 * blk_g = x_row_gate + ib;
        const block_pq4_1 * blk_u = x_row_up   + ib;
        const float dr_g = __half2float(blk_g->dr);
        const float dr_u = __half2float(blk_u->dr);
        uint32_t qg0, qg1, qu0, qu1;
        pq4_1_load_u32x2(blk_g->qs, byte_off, qg0, qg1);
        pq4_1_load_u32x2(blk_u->qs, byte_off, qu0, qu1);

        {
            int32_t ilo = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qg0 & 0x0F0F0F0Fu), q8_lo0, 0);
            ilo         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qg1 & 0x0F0F0F0Fu), q8_lo1, ilo);
            int32_t ihi = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qg0 >> 4) & 0x0F0F0F0Fu), q8_hi0, 0);
            ihi         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qg1 >> 4) & 0x0F0F0F0Fu), q8_hi1, ihi);
            sum_gate += dr_g * (d_lo * (float)ilo + d_hi * (float)ihi);
        }

        {
            int32_t ilo = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qu0 & 0x0F0F0F0Fu), q8_lo0, 0);
            ilo         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qu1 & 0x0F0F0F0Fu), q8_lo1, ilo);
            int32_t ihi = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qu0 >> 4) & 0x0F0F0F0Fu), q8_hi0, 0);
            ihi         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qu1 >> 4) & 0x0F0F0F0Fu), q8_hi1, ihi);
            sum_up += dr_u * (d_lo * (float)ilo + d_hi * (float)ihi);
        }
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

// Multi-expert fused MoE SwiGLU dp4a mat-vec with in-block FWHT->LDS and register-cached Q8_1:
// processes EXPERTS_PER_BLK experts per block (e.g. 4 -> 4x fewer blocks re-running FWHT),
// and when ncols == 2048 (n_blocks == 16) caches all 4 Q8_1 activation chunks in registers
// so the inner expert loop issues zero LDS/global activation reads.
template <int EXPERTS_PER_BLK>
static __global__ void mul_mat_vec_pq4_1_dp4a_ffn_glu_moe(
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
    const int tok      = blockIdx.z;
    const int e_base   = (int)blockIdx.y * EXPERTS_PER_BLK;
    const int lane     = threadIdx.x;
    const int n_blocks = ncols / PQ4_1_BLK;

    extern __shared__ char smem_raw[];
    block_q8_1 * smem_q8 = (block_q8_1 *)smem_raw;
    const float * src_row = src_f32 + (int64_t)tok * src_stride_tok;
    pq4_1_fwht_to_smem_q8_1(src_row, smem_q8, n_blocks, threadIdx.y, PQ4_1_WARP_ROWS, lane);
    __syncthreads();

    const int row = (int)blockIdx.x * PQ4_1_WARP_ROWS + (int)threadIdx.y;
    if (row >= nrows) return;

    const int s        = lane & 7;
    const int byte_off = s << 3;
    const int g_lo     = s >> 2;
    const int g_hi     = g_lo + 2;
    const int q8_w     = (s & 3) << 1;

    const int32_t * ids_tok = ids + (int64_t)tok * ids_stride;
    const int64_t dst_tok_base = (int64_t)tok * stride_tok_dst;

    if (n_blocks == 16) {
        float r_d_lo[4], r_d_hi[4];
        int   r_lo0[4], r_lo1[4], r_hi0[4], r_hi1[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int ib = (lane >> 3) + k * 4;
            const block_q8_1 * bq8_lo = smem_q8 + ib * 4 + g_lo;
            const block_q8_1 * bq8_hi = smem_q8 + ib * 4 + g_hi;
            r_d_lo[k] = __low2float(bq8_lo->ds);
            r_d_hi[k] = __low2float(bq8_hi->ds);
            const int * lp = (const int *)bq8_lo->qs;
            const int * hp = (const int *)bq8_hi->qs;
            r_lo0[k] = lp[q8_w + 0];
            r_lo1[k] = lp[q8_w + 1];
            r_hi0[k] = hp[q8_w + 0];
            r_hi1[k] = hp[q8_w + 1];
        }

        #pragma unroll
        for (int ei = 0; ei < EXPERTS_PER_BLK; ei++) {
            const int expert_col = e_base + ei;
            if (expert_col >= n_used) break;
            const int expert_id = ids_tok[expert_col];
            const int64_t dst_off = dst_tok_base + (int64_t)expert_col * stride_col_dst + row;
            if (expert_id < 0) {
                if (lane == 0) dst[dst_off] = 0.0f;
                continue;
            }
            const block_pq4_1 * x_row_gate = (const block_pq4_1 *)((const char *)vx_gate + (int64_t)expert_id * stride_expert_bytes_gate) + (int64_t)row * 16;
            const block_pq4_1 * x_row_up   = (const block_pq4_1 *)((const char *)vx_up   + (int64_t)expert_id * stride_expert_bytes_up)   + (int64_t)row * 16;

            float sum_gate = 0.0f;
            float sum_up   = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int ib = (lane >> 3) + k * 4;
                const block_pq4_1 * blk_g = x_row_gate + ib;
                const block_pq4_1 * blk_u = x_row_up   + ib;
                const float dr_g = __half2float(blk_g->dr);
                const float dr_u = __half2float(blk_u->dr);
                uint32_t qg0, qg1, qu0, qu1;
                pq4_1_load_u32x2(blk_g->qs, byte_off, qg0, qg1);
                pq4_1_load_u32x2(blk_u->qs, byte_off, qu0, qu1);

                int32_t ilo_g = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qg0 & 0x0F0F0F0Fu), r_lo0[k], 0);
                ilo_g         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qg1 & 0x0F0F0F0Fu), r_lo1[k], ilo_g);
                int32_t ihi_g = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qg0 >> 4) & 0x0F0F0F0Fu), r_hi0[k], 0);
                ihi_g         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qg1 >> 4) & 0x0F0F0F0Fu), r_hi1[k], ihi_g);
                sum_gate += dr_g * (r_d_lo[k] * (float)ilo_g + r_d_hi[k] * (float)ihi_g);

                int32_t ilo_u = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qu0 & 0x0F0F0F0Fu), r_lo0[k], 0);
                ilo_u         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qu1 & 0x0F0F0F0Fu), r_lo1[k], ilo_u);
                int32_t ihi_u = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qu0 >> 4) & 0x0F0F0F0Fu), r_hi0[k], 0);
                ihi_u         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qu1 >> 4) & 0x0F0F0F0Fu), r_hi1[k], ihi_u);
                sum_up += dr_u * (r_d_lo[k] * (float)ilo_u + r_d_hi[k] * (float)ihi_u);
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
        const int expert_id = ids_tok[expert_col];
        const int64_t dst_off = dst_tok_base + (int64_t)expert_col * stride_col_dst + row;
        if (expert_id < 0) {
            if (lane == 0) dst[dst_off] = 0.0f;
            continue;
        }
        const block_pq4_1 * x_row_gate = (const block_pq4_1 *)((const char *)vx_gate + (int64_t)expert_id * stride_expert_bytes_gate) + (int64_t)row * n_blocks;
        const block_pq4_1 * x_row_up   = (const block_pq4_1 *)((const char *)vx_up   + (int64_t)expert_id * stride_expert_bytes_up)   + (int64_t)row * n_blocks;

        float sum_gate = 0.0f;
        float sum_up   = 0.0f;
        for (int ib = lane >> 3; ib < n_blocks; ib += 4) {
            const block_q8_1 * bq8_lo = smem_q8 + ib * 4 + g_lo;
            const block_q8_1 * bq8_hi = smem_q8 + ib * 4 + g_hi;
            const float d_lo = __low2float(bq8_lo->ds);
            const float d_hi = __low2float(bq8_hi->ds);
            const int * lp = (const int *)bq8_lo->qs;
            const int * hp = (const int *)bq8_hi->qs;
            const int q8_lo0 = lp[q8_w + 0];
            const int q8_lo1 = lp[q8_w + 1];
            const int q8_hi0 = hp[q8_w + 0];
            const int q8_hi1 = hp[q8_w + 1];

            const block_pq4_1 * blk_g = x_row_gate + ib;
            const block_pq4_1 * blk_u = x_row_up   + ib;
            const float dr_g = __half2float(blk_g->dr);
            const float dr_u = __half2float(blk_u->dr);
            uint32_t qg0, qg1, qu0, qu1;
            pq4_1_load_u32x2(blk_g->qs, byte_off, qg0, qg1);
            pq4_1_load_u32x2(blk_u->qs, byte_off, qu0, qu1);

            int32_t ilo_g = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qg0 & 0x0F0F0F0Fu), q8_lo0, 0);
            ilo_g         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qg1 & 0x0F0F0F0Fu), q8_lo1, ilo_g);
            int32_t ihi_g = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qg0 >> 4) & 0x0F0F0F0Fu), q8_hi0, 0);
            ihi_g         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qg1 >> 4) & 0x0F0F0F0Fu), q8_hi1, ihi_g);
            sum_gate += dr_g * (d_lo * (float)ilo_g + d_hi * (float)ihi_g);

            int32_t ilo_u = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qu0 & 0x0F0F0F0Fu), q8_lo0, 0);
            ilo_u         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(qu1 & 0x0F0F0F0Fu), q8_lo1, ilo_u);
            int32_t ihi_u = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qu0 >> 4) & 0x0F0F0F0Fu), q8_hi0, 0);
            ihi_u         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((qu1 >> 4) & 0x0F0F0F0Fu), q8_hi1, ihi_u);
            sum_up += dr_u * (d_lo * (float)ilo_u + d_hi * (float)ihi_u);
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

// ============================================================================
// dp4a TGEMM batch kernel for PQ4_1 x Q8_1 -> FP32
//
// C[nrows, ntokens] = W_pq4_1[nrows, ncols] . A_q8[ncols, ntokens]
//
// Tile: TILE_M=64, TILE_N=32, TILE_K=128 (one PQ4_1 block per K tile)
// 256 threads: 16x16 grid, each thread computes 4 rows x 2 tokens
// Shared memory:
//   W_smem: [64][128] int8_t = 8 KB (decoded weights)
//   A_smem: [32][128] int8_t = 4 KB (Q8_1 quants)
//   W_scale: [64] float = 256 bytes (PQ4_1 dr scales)
//   A_scale: [32][4] float = 512 bytes (Q8_1 d per 32-element sub-block)
//   Total: ~13 KB
// ============================================================================

#define TGEMM1_TILE_M  64
#define TGEMM1_TILE_N  32
#define TGEMM1_TILE_K  128
#define TGEMM1_NTHREADS 256
#define TGEMM1_THREAD_M 4
#define TGEMM1_THREAD_N 2

static __global__ void mul_mat_tgemm_pq4_1_q8_1(
        const void * __restrict__ vx,
        const char * __restrict__ vy_q8_base,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t q8_stride,
        const int64_t dst_stride) {

    const int n_blocks_k = ncols / PQ4_1_BLK;

    const int block_m = blockIdx.x * TGEMM1_TILE_M;
    const int block_n = blockIdx.y * TGEMM1_TILE_N;

    const int tid = threadIdx.x;
    const int tid_m = tid % 16;
    const int tid_n = tid / 16;

    const int thread_row_base = block_m + tid_m * TGEMM1_THREAD_M;
    const int thread_tok_base = block_n + tid_n * TGEMM1_THREAD_N;

    float acc[TGEMM1_THREAD_M][TGEMM1_THREAD_N];
    #pragma unroll
    for (int m = 0; m < TGEMM1_THREAD_M; m++) {
        #pragma unroll
        for (int n = 0; n < TGEMM1_THREAD_N; n++) {
            acc[m][n] = 0.0f;
        }
    }

    // Shared memory for one K tile (128 elements = one PQ4_1 block)
    __shared__ int8_t  w_smem[TGEMM1_TILE_M][TGEMM1_TILE_K];
    __shared__ int8_t  a_smem[TGEMM1_TILE_N][TGEMM1_TILE_K];
    __shared__ float   w_scale[TGEMM1_TILE_M];
    __shared__ float   a_scale[TGEMM1_TILE_N][4]; // 4 Q8_1 sub-blocks per PQ4_1 block

    for (int kb = 0; kb < n_blocks_k; kb++) {
        // === Load weight tile: decode PQ4_1 nibbles to INT8 ===
        // 256 threads, 64 rows, each thread handles 2 bytes (4 elements via low+high nibble)
        // Strategy: 256 threads / 64 rows = 4 threads per row, each loads 32 elements
        // Thread's 32 elements: 16 low nibbles + 16 high nibbles from 16 qs bytes
        {
            const int load_row = tid / 4;       // 0..63: row within tile
            const int load_j   = tid % 4;       // 0..3: which 16-byte region
            const int abs_row  = block_m + load_row;

            if (abs_row < nrows) {
                const block_pq4_1 * blk = (const block_pq4_1 *)vx + (int64_t)abs_row * n_blocks_k + kb;

                if (load_j == 0) {
                    w_scale[load_row] = __half2float(blk->dr);
                }

                // Each thread decodes 16 bytes of qs → 32 INT8 values
                // load_j 0: qs[0..15]  → elements 0-15 (low) and 64-79 (high)
                // load_j 1: qs[16..31] → elements 16-31 (low) and 80-95 (high)
                // load_j 2: qs[32..47] → elements 32-47 (low) and 96-111 (high)
                // load_j 3: qs[48..63] → elements 48-63 (low) and 112-127 (high)
                const int qs_base = load_j * 16;
                #pragma unroll
                for (int i = 0; i < 16; i++) {
                    const uint8_t byte_val = blk->qs[qs_base + i];
                    // Low nibble → element qs_base + i (in range 0..63)
                    w_smem[load_row][qs_base + i]      = (int8_t)((byte_val & 0x0F) - 8);
                    // High nibble → element qs_base + i + 64 (in range 64..127)
                    w_smem[load_row][qs_base + i + 64]  = (int8_t)(((byte_val >> 4) & 0x0F) - 8);
                }
            } else {
                if (load_j == 0) {
                    w_scale[load_row] = 0.0f;
                }
                const int qs_base = load_j * 16;
                #pragma unroll
                for (int i = 0; i < 16; i++) {
                    w_smem[load_row][qs_base + i]      = 0;
                    w_smem[load_row][qs_base + i + 64]  = 0;
                }
            }
        }

        // === Load activation tile: copy Q8_1 quants to shared memory ===
        // Each token has 4 Q8_1 blocks for this K tile (128 elements / 32 per Q8_1)
        // 256 threads for 32 tokens × 128 bytes = 4096 bytes
        // 256 threads / 32 tokens = 8 threads per token, each loads 16 bytes (4 int32)
        {
            const int load_tok = tid / 8;   // 0..31: token within tile
            const int load_w   = tid % 8;   // 0..7: which 16-byte chunk
            const int abs_tok  = block_n + load_tok;

            if (abs_tok < ntokens) {
                // 4 Q8_1 blocks per PQ4_1 block
                const int sub_blk = load_w / 2;    // 0..3: which Q8_1 sub-block
                const int word_in = load_w % 2;    // 0..1: which half of Q8_1 qs (16 bytes each)
                const block_q8_1 * bq8 = (const block_q8_1 *)(vy_q8_base + (int64_t)abs_tok * q8_stride) + kb*4 + sub_blk;

                // Load scale (only first thread per token per sub-block)
                if (word_in == 0 && sub_blk < 4) {
                    a_scale[load_tok][sub_blk] = __low2float(bq8->ds);
                }

                // Copy 16 INT8 values (4 int32 words)
                const int elem_off = sub_blk * 32 + word_in * 16;
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    *((int *)&a_smem[load_tok][elem_off + w*4]) = ((const int *)bq8->qs)[word_in*4 + w];
                }
            } else {
                const int sub_blk = load_w / 2;
                const int word_in = load_w % 2;
                if (word_in == 0) {
                    a_scale[load_tok][sub_blk] = 0.0f;
                }
                const int elem_off = sub_blk * 32 + word_in * 16;
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    *((int *)&a_smem[load_tok][elem_off + w*4]) = 0;
                }
            }
        }

        __syncthreads();

        // === Compute dp4a partial products ===
        // Process 4 sub-groups of 32 elements each (matching Q8_1 sub-blocks)
        #pragma unroll
        for (int m = 0; m < TGEMM1_THREAD_M; m++) {
            const int row_idx = tid_m * TGEMM1_THREAD_M + m;
            const float w_dr = w_scale[row_idx];

            #pragma unroll
            for (int n = 0; n < TGEMM1_THREAD_N; n++) {
                const int tok_idx = tid_n * TGEMM1_THREAD_N + n;

                // Iterate over 4 Q8_1 sub-blocks
                #pragma unroll
                for (int g = 0; g < 4; g++) {
                    const float a_d = a_scale[tok_idx][g];
                    int32_t isum = 0;

                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        const int w_val = *((const int *)&w_smem[row_idx][g*32 + k*4]);
                        const int a_val = *((const int *)&a_smem[tok_idx][g*32 + k*4]);
                        isum = ggml_cuda_dp4a(w_val, a_val, isum);
                    }

                    acc[m][n] += w_dr * a_d * (float)isum;
                }
            }
        }

        __syncthreads();
    }

    // === Write results ===
    #pragma unroll
    for (int m = 0; m < TGEMM1_THREAD_M; m++) {
        const int out_row = thread_row_base + m;
        if (out_row >= nrows) continue;

        #pragma unroll
        for (int n = 0; n < TGEMM1_THREAD_N; n++) {
            const int out_tok = thread_tok_base + n;
            if (out_tok >= ntokens) continue;

            dst[out_tok * dst_stride + out_row] = acc[m][n];
        }
    }
}

// Zero-barrier warp-shuffle FWHT-128 + FP32->FP16 conversion for MMA/WMMA paths.
// Each warp (32 lanes x 4 floats) processes one 128-element block in registers;
// 4 warps per workgroup (128 threads) process 4 blocks per launch block with zero LDS/barriers.
static __global__ void pq4_1_fwht_128_strided_to_f16(
        const float * __restrict__ src,
        half * __restrict__ dst,
        const int ncols,
        const int ntokens,
        const int64_t src_stride,
        const int64_t dst_stride) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int blocks_per_token = ncols >> 7;
    const int total_blocks     = blocks_per_token * ntokens;
    const int gblk             = (int)blockIdx.x * 4 + warp_id;
    if (gblk >= total_blocks) return;

    const int tok  = gblk / blocks_per_token;
    const int blk  = gblk % blocks_per_token;
    const int elem = (blk << 7) + (lane << 2);

    const float * src_p = src + (int64_t)tok * src_stride + elem;
    float v0, v1, v2, v3;
    if ((src_stride & 3) == 0 && (((uintptr_t)src & 15u) == 0u)) {
        const float4 xi = *(const float4 *)src_p;
        v0 = xi.x; v1 = xi.y; v2 = xi.z; v3 = xi.w;
    } else {
        v0 = src_p[0]; v1 = src_p[1]; v2 = src_p[2]; v3 = src_p[3];
    }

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

    constexpr float fwht_norm = 0.08838834764831845f;
    half * dst_p = dst + (int64_t)tok * dst_stride + elem;
    ((half2 *)dst_p)[0] = __floats2half2_rn(v0 * fwht_norm, v1 * fwht_norm);
    ((half2 *)dst_p)[1] = __floats2half2_rn(v2 * fwht_norm, v3 * fwht_norm);
}

// ============================================================================
// Fully fused single-token PQ4_1 matmul: FWHT + dequant + dot product.
// Block: 128 threads = 4 warps, each warp processes 1 output row.
// Grid: (ceil(nrows / 4), n_expert_used).
// For each 128-element FWHT group (= 1 PQ4_1 block):
//   1. All 128 threads cooperatively load + FWHT in shared memory
//   2. Each warp does FP32 dot product with its row's dequantized PQ4_1 weights
// ============================================================================
static __global__ void __launch_bounds__(128, 2)
mul_mat_vec_pq4_1_fused(
        const void * __restrict__ vx,
        const float * __restrict__ src,
        float * __restrict__ dst,
        const int32_t * __restrict__ ids,
        const int ncols,
        const int nrows,
        const int64_t stride_expert_bytes,
        const int64_t stride_col_dst) {

    const int expert_col = blockIdx.y;
    const int expert_id  = ids ? ids[expert_col] : 0;

    const int warp_id = threadIdx.x / 32;
    const int lane    = threadIdx.x % 32;
    const int row     = blockIdx.x * PQ4_1_FUSED_WARPS + warp_id;

    __shared__ float fwht_smem[128];

    const int n_blocks = ncols / PQ4_1_BLK;
    const block_pq4_1 * x_expert = (const block_pq4_1 *)((const char *)vx + expert_id * stride_expert_bytes);
    const block_pq4_1 * x_row = (row < nrows) ? x_expert + (int64_t)row * n_blocks : nullptr;

    float sumf = 0.0f;

    for (int k_base = 0; k_base < ncols; k_base += 128) {
        // Step 1: Cooperative FWHT — all 128 threads load 1 element each
        fwht_smem[threadIdx.x] = src[k_base + threadIdx.x];
        __syncthreads();

        // FWHT butterfly (64 active threads for 128 elements)
        #pragma unroll
        for (int s = 1; s < 128; s <<= 1) {
            if (threadIdx.x < 64) {
                const int i = (threadIdx.x / s) * (2 * s) + (threadIdx.x % s);
                const float a = fwht_smem[i];
                const float b = fwht_smem[i + s];
                fwht_smem[i]     = a + b;
                fwht_smem[i + s] = a - b;
            }
            __syncthreads();
        }

        if (row >= nrows) {
            __syncthreads();
            continue;
        }

        // Step 2: Per-warp FP32 dot product — 1 PQ4_1 block per FWHT group
        const int blk_idx = k_base / PQ4_1_BLK;
        const block_pq4_1 * blk = x_row + blk_idx;
        const float dr = __half2float(blk->dr);

        // Each warp (32 lanes) iterates 4 times to cover 128 elements
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            const int elem_idx = q * 32 + lane; // 0..127 over 4 iterations

            // FWHT-rotated activation, normalized by 1/sqrt(128)
            const float act = fwht_smem[elem_idx] * 0.088388347648318f;

            // Dequant weight: first-half/second-half nibble packing
            const int byte_idx = elem_idx % 64;
            const int shift = (elem_idx / 64) * 4;
            const int nibble_val = (blk->qs[byte_idx] >> shift) & 0xF;
            const float w = dr * (float)(nibble_val - 8);

            sumf += w * act;
        }

        __syncthreads();
    }

    // Warp reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumf += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sumf, offset);
    }

    if (lane == 0 && row < nrows) {
        dst[expert_col * stride_col_dst + row] = sumf;
    }
}

// ============================================================================
// Fused FWHT + Q8_1 quantization for single-token dispatch.
// Reads FP32 activations, applies 128-element FWHT in shared memory,
// quantizes each 32-element block to standard block_q8_1.
// Identical to PQ4_0's version — operates on activations only.
// Grid: ncols/128 blocks, 128 threads each.
// ============================================================================
static __global__ void pq4_1_fwht_128_to_q8_1(
        const float * __restrict__ src,
        void * __restrict__ vy,
        const int ncols,
        const int64_t src_stride) {
    __shared__ float smem[128];

    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int elem = blk * 128 + tid;

    smem[tid] = (elem < ncols) ? src[elem] : 0.0f;
    __syncthreads();

    #pragma unroll
    for (int s = 1; s < 128; s <<= 1) {
        if (tid < 64) {
            const int i = (tid / s) * (2 * s) + (tid % s);
            const float a = smem[i], b = smem[i + s];
            smem[i] = a + b;
            smem[i + s] = a - b;
        }
        __syncthreads();
    }

    const float val = smem[tid] * 0.088388347648318f;

    const int q8_blk = tid / 32;
    const int q8_lane = tid % 32;

    float amax = fabsf(val);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, offset));
    }

    const float d = amax / 127.0f;
    const float d_inv = (d != 0.0f) ? 1.0f / d : 0.0f;
    const int8_t q = (int8_t)roundf(val * d_inv);

    float qsum = (float)q;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        qsum += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, qsum, offset);
    }

    const int q8_idx = blk * 4 + q8_blk;
    block_q8_1 * out = (block_q8_1 *)vy + q8_idx;
    out->qs[q8_lane] = q;
    if (q8_lane == 0) {
        out->ds = __halves2half2(__float2half(d), __float2half(d * qsum));
    }
}

// ============================================================================
// FP16 MMA tiled GEMM kernel for PQ4_1.
//
// C[nrows, ntokens] = W_pq4_1[nrows, ncols] . A_f16[ncols, ntokens]
//
// Tile: TILE_M=128, TILE_N=64, TILE_K=128 (one PQ4_1 block per K tile)
// Warps: 16, dim3(32, 16).
//   8 along M (16 rows each), 2 along N (32 tokens each).
//   Each warp: 4 MMA N-tiles × 8 K halves = 32 MMA calls.
//
// Shared memory:
//   w_smem[128][128+8] half ~ 34 KB
//   a_smem[64][128+8] half  ~ 17 KB
//   Total ~ 51 KB
//
// Requires sm_75+ (Turing).
// ============================================================================

// Exact packed-FP16 PQ4_1 nibble dequant: 0x6400 | n represents (1024 + n) exactly in FP16,
// so subtracting 1032.0h yields exact (n - 8) in FP16 with zero int->float conversions.
#if defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(GGML_USE_HIP)
static __device__ __forceinline__ void pq4_1_dequant_u32_to_h2(
        const uint32_t q4, const half2 h_dr,
        half2 & lo01, half2 & lo23, half2 & hi01, half2 & hi23) {
    const half2 h_1032 = __float2half2_rn(1032.0f);
    const uint32_t u_lo01 = 0x64006400u | (q4 & 0x0000000Fu) | ((q4 & 0x00000F00u) << 8);
    const uint32_t u_lo23 = 0x64006400u | ((q4 >> 16) & 0x0000000Fu) | ((q4 >> 8) & 0x000F0000u);
    const uint32_t u_hi01 = 0x64006400u | ((q4 >> 4) & 0x0000000Fu) | ((q4 & 0x0000F000u) << 4);
    const uint32_t u_hi23 = 0x64006400u | ((q4 >> 20) & 0x0000000Fu) | ((q4 >> 12) & 0x000F0000u);
    half2 t0, t1, t2, t3;
    memcpy(&t0, &u_lo01, sizeof(t0));
    memcpy(&t1, &u_lo23, sizeof(t1));
    memcpy(&t2, &u_hi01, sizeof(t2));
    memcpy(&t3, &u_hi23, sizeof(t3));
    lo01 = __hmul2(__hsub2(t0, h_1032), h_dr);
    lo23 = __hmul2(__hsub2(t1, h_1032), h_dr);
    hi01 = __hmul2(__hsub2(t2, h_1032), h_dr);
    hi23 = __hmul2(__hsub2(t3, h_1032), h_dr);
}
#endif

#define MMA1_TILE_M  128
#define MMA1_TILE_N  64
#define MMA1_TILE_K  128
#define MMA1_PAD     8
#define MMA1_NWARPS  16

// WMMA tile constants (used in dispatch even when AMD_WMMA_AVAILABLE is not set)
#define WMMA1_TILE_M  128
#define WMMA1_TILE_N  64
#define WMMA1_TILE_K  128
#define WMMA1_PAD     8
#define WMMA1_NWARPS  8

static __global__ __launch_bounds__(32 * MMA1_NWARPS, 1)
void mul_mat_tgemm_pq4_1_f16_mma(
        const void * __restrict__ vx,
        const half * __restrict__ vy_f16,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t act_stride,
        const int64_t dst_stride) {
#if !defined(TURING_MMA_AVAILABLE)
    (void) vx; (void) vy_f16; (void) dst; (void) ncols; (void) nrows;
    (void) ntokens; (void) act_stride; (void) dst_stride;
#else
    const int n_blocks_k = ncols / PQ4_1_BLK;

    const int block_m = blockIdx.x * MMA1_TILE_M;
    const int block_n = blockIdx.y * MMA1_TILE_N;

    const int tid     = threadIdx.y * 32 + threadIdx.x;
    const int warp_id = threadIdx.y;
    const int warp_m  = warp_id % 8;
    const int warp_n  = warp_id / 8;

    constexpr int w_stride = MMA1_TILE_K + MMA1_PAD;  // 136 halfs
    constexpr int a_stride = MMA1_TILE_K + MMA1_PAD;  // 136 halfs

    // Dynamic shared memory to avoid exceeding static limits
    extern __shared__ half shared_mem[];
    half * w_smem_flat = shared_mem;                               // [128][136]
    half * a_smem_flat = shared_mem + MMA1_TILE_M * w_stride;      // [64][136]

    #define W_SMEM(r, c) w_smem_flat[(r) * w_stride + (c)]
    #define A_SMEM(r, c) a_smem_flat[(r) * a_stride + (c)]

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D[4];

    // Weight load: 512 threads, 4 per row, 128 rows
    const int w_load_row = tid / 4;
    const int w_load_j   = tid % 4;  // 0..3: which 32-element chunk
    const int w_abs_row  = block_m + w_load_row;
    const bool w_valid   = w_abs_row < nrows;

    const block_pq4_1 * w_row_base = w_valid
        ? (const block_pq4_1 *)vx + (int64_t)w_abs_row * n_blocks_k
        : nullptr;

    // Activation load: 512 threads, 8 per token, 64 tokens
    const int a_load_tok  = tid / 8;        // 0..63
    const int a_load_k    = (tid % 8) * 16; // 0,16,32,...,112
    const int a_abs_tok   = block_n + a_load_tok;
    const bool a_valid    = a_abs_tok < ntokens;

    const half2 h2_zero = __float2half2_rn(0.0f);

    for (int kb = 0; kb < n_blocks_k; kb++) {
        // === Dequant weight tile: PQ4_1 → FP16 in shared memory (packed FP16 nibble dequant) ===
        if (w_valid) {
            const block_pq4_1 * blk = w_row_base + kb;
            const half2 h_dr = __half2half2(blk->dr);
            const int qs_base = w_load_j * 16;
            uint32_t q0, q1, q2, q3;
            pq4_1_load_u32x2(blk->qs, qs_base + 0, q0, q1);
            pq4_1_load_u32x2(blk->qs, qs_base + 8, q2, q3);

            half2 lo01, lo23, hi01, hi23;
            half2 * w_lo = (half2 *)&W_SMEM(w_load_row, qs_base);
            half2 * w_hi = (half2 *)&W_SMEM(w_load_row, qs_base + 64);

            pq4_1_dequant_u32_to_h2(q0, h_dr, lo01, lo23, hi01, hi23);
            w_lo[0] = lo01; w_lo[1] = lo23; w_hi[0] = hi01; w_hi[1] = hi23;
            pq4_1_dequant_u32_to_h2(q1, h_dr, lo01, lo23, hi01, hi23);
            w_lo[2] = lo01; w_lo[3] = lo23; w_hi[2] = hi01; w_hi[3] = hi23;
            pq4_1_dequant_u32_to_h2(q2, h_dr, lo01, lo23, hi01, hi23);
            w_lo[4] = lo01; w_lo[5] = lo23; w_hi[4] = hi01; w_hi[5] = hi23;
            pq4_1_dequant_u32_to_h2(q3, h_dr, lo01, lo23, hi01, hi23);
            w_lo[6] = lo01; w_lo[7] = lo23; w_hi[6] = hi01; w_hi[7] = hi23;
        } else {
            const int qs_base = w_load_j * 16;
            half2 * w_lo = (half2 *)&W_SMEM(w_load_row, qs_base);
            half2 * w_hi = (half2 *)&W_SMEM(w_load_row, qs_base + 64);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                w_lo[i] = h2_zero;
                w_hi[i] = h2_zero;
            }
        }

        // === Load activation tile: FP16 directly from pre-converted buffer ===
        if (a_valid) {
            const half * act_src = vy_f16 + (int64_t)a_abs_tok * act_stride + kb * PQ4_1_BLK + a_load_k;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                *((half2 *)&A_SMEM(a_load_tok, a_load_k + 2*i)) = *((const half2 *)(act_src + 2*i));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                *((half2 *)&A_SMEM(a_load_tok, a_load_k + 2*i)) = h2_zero;
            }
        }

        __syncthreads();

        // === MMA compute: 8 k-halves × 4 n-tiles ===
        #pragma unroll
        for (int k_half = 0; k_half < 8; k_half++) {
            tile<16, 8, half2> A_tile;
            load_ldmatrix(A_tile, (const half2 *)&W_SMEM(warp_m*16, k_half*16), w_stride/2);

            #pragma unroll
            for (int n_tile = 0; n_tile < 4; n_tile++) {
                tile<8, 8, half2> B_tile;
                load_ldmatrix(B_tile, (const half2 *)&A_SMEM((warp_n*4 + n_tile)*8, k_half*16), a_stride/2);
                mma(D[n_tile], A_tile, B_tile);
            }
        }

        __syncthreads();
    }

    #undef W_SMEM
    #undef A_SMEM

    // === Write-back ===
    #pragma unroll
    for (int n_tile = 0; n_tile < 4; n_tile++) {
        #pragma unroll
        for (int l = 0; l < D[n_tile].ne; l++) {
            const int out_row = block_m + warp_m*16 + D[n_tile].get_i(l);
            const int out_tok = block_n + warp_n*32 + n_tile*8 + D[n_tile].get_j(l);
            if (out_row < nrows && out_tok < ntokens) {
                dst[out_tok * dst_stride + out_row] = D[n_tile].x[l];
            }
        }
    }
#endif
}

// ============================================================================
// PQ4_1 TGEMM MMA kernel — narrow tile (TILE_N=16) for mid batches.
//
// Why: the wide kernel above uses TILE_N=64. For speculation batches of
// 8–31 tokens, 33 to 87% of the N axis is padded-slot work that never
// contributes to any real output. This variant shrinks the N tile to 16
// so that batches of 8–31 tokens are only 50-6% wasted.
//
// Geometry:
//   TILE_M=128, TILE_N=16, TILE_K=128
//   8 warps, arranged as 8 (M) × 1 (N) — each warp owns 16 rows × 16 tokens.
//   Per warp: 8 K-halves × 2 N-subtiles of 8 = 16 MMA m16n8k16 calls.
//
// Shared memory (dynamic):
//   w_smem[128][128+8] half ~ 34 KB   (same as wide kernel)
//   a_smem[16][128+8]  half ~  4.3 KB (vs 17 KB for TILE_N=64)
//   Total ~ 38 KB.
//
// Requires sm_75+ (Turing).
// ============================================================================

#define MMA2_TILE_M  128
#define MMA2_TILE_N  16
#define MMA2_TILE_K  128
#define MMA2_PAD     8
#define MMA2_NWARPS  16   // 8 M × 2 N, matching the wide kernel's occupancy

static __global__ __launch_bounds__(32 * MMA2_NWARPS, 1)
void mul_mat_tgemm_pq4_1_f16_mma_narrow(
        const void * __restrict__ vx,
        const half * __restrict__ vy_f16,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t act_stride,
        const int64_t dst_stride) {
#if !defined(TURING_MMA_AVAILABLE)
    (void) vx; (void) vy_f16; (void) dst; (void) ncols; (void) nrows;
    (void) ntokens; (void) act_stride; (void) dst_stride;
#else
    const int n_blocks_k = ncols / PQ4_1_BLK;

    const int block_m = blockIdx.x * MMA2_TILE_M;
    const int block_n = blockIdx.y * MMA2_TILE_N;

    const int tid     = threadIdx.y * 32 + threadIdx.x;
    const int warp_id = threadIdx.y;         // 0..15
    const int warp_m  = warp_id % 8;         // 8 M-warps
    const int warp_n  = warp_id / 8;         // 2 N-warps

    constexpr int w_stride = MMA2_TILE_K + MMA2_PAD;  // 136 halfs
    constexpr int a_stride = MMA2_TILE_K + MMA2_PAD;  // 136 halfs

    // Dynamic shared memory.
    extern __shared__ half shared_mem[];
    half * w_smem_flat = shared_mem;                                // [128][136]
    half * a_smem_flat = shared_mem + MMA2_TILE_M * w_stride;       // [16][136]

    #define W_SMEM(r, c) w_smem_flat[(r) * w_stride + (c)]
    #define A_SMEM(r, c) a_smem_flat[(r) * a_stride + (c)]

    using namespace ggml_cuda_mma;
    // 1 N-subtile per warp (2 warp_n × 8 tokens each = 16 total).
    tile<16, 8, float> D;

    // Weight load: 512 threads, 4 per row, 128 rows (same layout as wide
    // kernel — each thread decodes one 16-byte chunk of qs[64]).
    const int w_load_row = tid / 4;
    const int w_load_j   = tid % 4;
    const int w_abs_row  = block_m + w_load_row;
    const bool w_valid   = w_abs_row < nrows;

    const block_pq4_1 * w_row_base = w_valid
        ? (const block_pq4_1 *)vx + (int64_t)w_abs_row * n_blocks_k
        : nullptr;

    // Activation load: 512 threads for 16 tokens × 128 K halfs.
    // 32 threads per token, 4 halfs per thread = 2 half2.
    const int a_load_tok  = tid / 32;         // 0..15
    const int a_load_k    = (tid % 32) * 4;   // 0, 4, 8, ..., 124
    const int a_abs_tok   = block_n + a_load_tok;
    const bool a_valid    = a_abs_tok < ntokens;

    const half2 h2_zero = __float2half2_rn(0.0f);

    for (int kb = 0; kb < n_blocks_k; kb++) {
        // === Dequant weight tile: PQ4_1 → FP16 in shared memory (packed FP16 nibble dequant) ===
        if (w_valid) {
            const block_pq4_1 * blk = w_row_base + kb;
            const half2 h_dr = __half2half2(blk->dr);
            const int qs_base = w_load_j * 16;
            uint32_t q0, q1, q2, q3;
            pq4_1_load_u32x2(blk->qs, qs_base + 0, q0, q1);
            pq4_1_load_u32x2(blk->qs, qs_base + 8, q2, q3);

            half2 lo01, lo23, hi01, hi23;
            half2 * w_lo = (half2 *)&W_SMEM(w_load_row, qs_base);
            half2 * w_hi = (half2 *)&W_SMEM(w_load_row, qs_base + 64);

            pq4_1_dequant_u32_to_h2(q0, h_dr, lo01, lo23, hi01, hi23);
            w_lo[0] = lo01; w_lo[1] = lo23; w_hi[0] = hi01; w_hi[1] = hi23;
            pq4_1_dequant_u32_to_h2(q1, h_dr, lo01, lo23, hi01, hi23);
            w_lo[2] = lo01; w_lo[3] = lo23; w_hi[2] = hi01; w_hi[3] = hi23;
            pq4_1_dequant_u32_to_h2(q2, h_dr, lo01, lo23, hi01, hi23);
            w_lo[4] = lo01; w_lo[5] = lo23; w_hi[4] = hi01; w_hi[5] = hi23;
            pq4_1_dequant_u32_to_h2(q3, h_dr, lo01, lo23, hi01, hi23);
            w_lo[6] = lo01; w_lo[7] = lo23; w_hi[6] = hi01; w_hi[7] = hi23;
        } else {
            const int qs_base = w_load_j * 16;
            half2 * w_lo = (half2 *)&W_SMEM(w_load_row, qs_base);
            half2 * w_hi = (half2 *)&W_SMEM(w_load_row, qs_base + 64);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                w_lo[i] = h2_zero;
                w_hi[i] = h2_zero;
            }
        }

        // === Load activation tile: FP16 directly from pre-converted buffer ===
        if (a_valid) {
            const half * act_src = vy_f16 + (int64_t)a_abs_tok * act_stride
                                 + kb * PQ4_1_BLK + a_load_k;
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                *((half2 *)&A_SMEM(a_load_tok, a_load_k + 2*i)) = *((const half2 *)(act_src + 2*i));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                *((half2 *)&A_SMEM(a_load_tok, a_load_k + 2*i)) = h2_zero;
            }
        }

        __syncthreads();

        // === MMA compute: 8 k-halves × 1 n-tile per warp ===
        #pragma unroll
        for (int k_half = 0; k_half < 8; k_half++) {
            tile<16, 8, half2> A_tile;
            load_ldmatrix(A_tile, (const half2 *)&W_SMEM(warp_m*16, k_half*16), w_stride/2);

            tile<8, 8, half2> B_tile;
            load_ldmatrix(B_tile, (const half2 *)&A_SMEM(warp_n*8, k_half*16), a_stride/2);
            mma(D, A_tile, B_tile);
        }

        __syncthreads();
    }

    #undef W_SMEM
    #undef A_SMEM

    // === Write-back ===
    #pragma unroll
    for (int l = 0; l < D.ne; l++) {
        const int out_row = block_m + warp_m*16 + D.get_i(l);
        const int out_tok = block_n + warp_n*8 + D.get_j(l);
        if (out_row < nrows && out_tok < ntokens) {
            dst[out_tok * dst_stride + out_row] = D.x[l];
        }
    }
#endif
}

struct pq4_1_wmma_tile_desc {
    int32_t expert_id;
    int32_t row_offset;
    int32_t tok_offset;
    int32_t tok_count;
};

#if !defined(GGML_USE_HIP)
// Grouped MoE PQ4_1 MMA TGEMM for NVIDIA Turing/Ampere/Ada/Hopper/Blackwell:
//   Single launch across all active experts from pre-FWHT'd FP16 activations.
//   Tile: 128 rows x 32 tokens x 128 K (43.5 KB smem -> fits default 48 KB, 2 CTAs/SM on Blackwell).
//   Uses exact packed-FP16 nibble dequant (zero int->float conversions) and skips upper 16 tokens when tok_count <= 16.
#define MMA_G_TILE_M 128
#define MMA_G_TILE_N 32
#define MMA_G_TILE_K 128
#define MMA_G_PAD    8
#define MMA_G_NWARPS 16

static __global__ __launch_bounds__(32 * MMA_G_NWARPS, 1)
void mul_mat_tgemm_pq4_1_f16_mma_grouped(
        const void * __restrict__ vx,
        const half * __restrict__ vy_f16,
        float * __restrict__ dst,
        const pq4_1_wmma_tile_desc * __restrict__ tiles,
        const int ncols,
        const int nrows,
        const int64_t stride_expert_bytes,
        const int64_t act_stride,
        const int64_t dst_stride,
        const int32_t * __restrict__ d_n_tiles = nullptr) {
#if !defined(TURING_MMA_AVAILABLE)
    (void) vx; (void) vy_f16; (void) dst; (void) tiles; (void) ncols; (void) nrows;
    (void) stride_expert_bytes; (void) act_stride; (void) dst_stride; (void) d_n_tiles;
#else
    if (d_n_tiles != nullptr && (int)blockIdx.x >= *d_n_tiles) {
        return;
    }
    const pq4_1_wmma_tile_desc desc = tiles[blockIdx.x];
    const int n_blocks_k = ncols / PQ4_1_BLK;

    const int tid     = threadIdx.y * 32 + threadIdx.x;
    const int warp_id = threadIdx.y;         // 0..15
    const int warp_m  = warp_id % 8;         // 8 M-warps (128 rows)
    const int warp_n  = warp_id / 8;         // 2 N-warps (0: tok 0..15, 1: tok 16..31)
    const bool has_hi = desc.tok_count > 16;

    constexpr int w_stride = MMA_G_TILE_K + MMA_G_PAD;  // 136 halfs
    constexpr int a_stride = MMA_G_TILE_K + MMA_G_PAD;  // 136 halfs

    extern __shared__ half shared_mem[];
    half * w_smem_flat = shared_mem;                              // [128][136]
    half * a_smem_flat = shared_mem + MMA_G_TILE_M * w_stride;    // [32][136]

    #define W_SMEM_MG(r, c) w_smem_flat[(r) * w_stride + (c)]
    #define A_SMEM_MG(r, c) a_smem_flat[(r) * a_stride + (c)]

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D[2];

    const char * x_expert = (const char *)vx + (int64_t)desc.expert_id * stride_expert_bytes;

    // Weight load: 512 threads = 4 threads/row x 128 rows (16 bytes of qs per thread -> 32 FP16 weights).
    const int w_load_row = tid >> 2;
    const int w_load_j   = tid & 3;
    const int w_abs_row  = desc.row_offset + w_load_row;
    const bool w_valid   = w_abs_row < nrows;
    const int qs_base    = w_load_j * 16;

    const block_pq4_1 * w_row_base = w_valid
        ? (const block_pq4_1 *)x_expert + (int64_t)w_abs_row * n_blocks_k
        : nullptr;

    // Activation load: 512 threads = 16 threads/token x 32 tokens (8 halfs = 4 half2 per thread).
    const int a_load_tok = tid >> 4;          // 0..31
    const int a_load_k   = (tid & 15) * 8;    // 0, 8, ..., 120
    const bool a_valid   = a_load_tok < desc.tok_count;
    const half * a_row_base = a_valid
        ? (vy_f16 + (int64_t)(desc.tok_offset + a_load_tok) * act_stride + a_load_k)
        : nullptr;

    const half2 h2_zero = __float2half2_rn(0.0f);

    for (int kb = 0; kb < n_blocks_k; kb++) {
        if (w_valid) {
            const block_pq4_1 * blk = w_row_base + kb;
            const half2 h_dr = __half2half2(blk->dr);
            uint32_t q0, q1, q2, q3;
            pq4_1_load_u32x2(blk->qs, qs_base + 0, q0, q1);
            pq4_1_load_u32x2(blk->qs, qs_base + 8, q2, q3);

            half2 lo01, lo23, hi01, hi23;
            half2 * w_lo = (half2 *)&W_SMEM_MG(w_load_row, qs_base);
            half2 * w_hi = (half2 *)&W_SMEM_MG(w_load_row, qs_base + 64);

            pq4_1_dequant_u32_to_h2(q0, h_dr, lo01, lo23, hi01, hi23);
            w_lo[0] = lo01; w_lo[1] = lo23; w_hi[0] = hi01; w_hi[1] = hi23;
            pq4_1_dequant_u32_to_h2(q1, h_dr, lo01, lo23, hi01, hi23);
            w_lo[2] = lo01; w_lo[3] = lo23; w_hi[2] = hi01; w_hi[3] = hi23;
            pq4_1_dequant_u32_to_h2(q2, h_dr, lo01, lo23, hi01, hi23);
            w_lo[4] = lo01; w_lo[5] = lo23; w_hi[4] = hi01; w_hi[5] = hi23;
            pq4_1_dequant_u32_to_h2(q3, h_dr, lo01, lo23, hi01, hi23);
            w_lo[6] = lo01; w_lo[7] = lo23; w_hi[6] = hi01; w_hi[7] = hi23;
        } else {
            half2 * w_lo = (half2 *)&W_SMEM_MG(w_load_row, qs_base);
            half2 * w_hi = (half2 *)&W_SMEM_MG(w_load_row, qs_base + 64);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                w_lo[i] = h2_zero;
                w_hi[i] = h2_zero;
            }
        }

        if (a_valid) {
            const half2 * src_h2 = (const half2 *)(a_row_base + kb * PQ4_1_BLK);
            half2 * dst_h2       = (half2 *)&A_SMEM_MG(a_load_tok, a_load_k);
            dst_h2[0] = src_h2[0];
            dst_h2[1] = src_h2[1];
            dst_h2[2] = src_h2[2];
            dst_h2[3] = src_h2[3];
        } else if (a_load_tok < 16 || has_hi) {
            half2 * dst_h2 = (half2 *)&A_SMEM_MG(a_load_tok, a_load_k);
            dst_h2[0] = h2_zero;
            dst_h2[1] = h2_zero;
            dst_h2[2] = h2_zero;
            dst_h2[3] = h2_zero;
        }

        __syncthreads();

        if (warp_n == 0 || has_hi) {
            #pragma unroll
            for (int k_half = 0; k_half < 8; k_half++) {
                tile<16, 8, half2> A_tile;
                load_ldmatrix(A_tile, (const half2 *)&W_SMEM_MG(warp_m * 16, k_half * 16), w_stride / 2);

                #pragma unroll
                for (int ns = 0; ns < 2; ns++) {
                    tile<8, 8, half2> B_tile;
                    load_ldmatrix(B_tile, (const half2 *)&A_SMEM_MG(warp_n * 16 + ns * 8, k_half * 16), a_stride / 2);
                    mma(D[ns], A_tile, B_tile);
                }
            }
        }

        __syncthreads();
    }

    #undef W_SMEM_MG
    #undef A_SMEM_MG

    if (warp_n == 0 || has_hi) {
        #pragma unroll
        for (int ns = 0; ns < 2; ns++) {
            #pragma unroll
            for (int l = 0; l < D[ns].ne; l++) {
                const int out_row   = desc.row_offset + warp_m * 16 + D[ns].get_i(l);
                const int local_tok = warp_n * 16 + ns * 8 + D[ns].get_j(l);
                if (out_row < nrows && local_tok < desc.tok_count) {
                    dst[(int64_t)(desc.tok_offset + local_tok) * dst_stride + out_row] = D[ns].x[l];
                }
            }
        }
    }
#endif
}
#endif // !defined(GGML_USE_HIP)

// ============================================================================
// WMMA PQ4_1 TGEMM for RDNA3/RDNA4:
//   Dequant PQ4_1 → FP16 in shared memory, WMMA 16×16×16 FP16 accumulation.
//   Same tile geometry as the CUDA MMA kernel, but uses load_generic() instead
//   of load_ldmatrix(). The mma.cuh tile system handles RDNA3/RDNA4 differences.
//
// Shared memory layout (dynamic allocation):
//   w_smem[128][128+8] half ~ 34 KB
//   a_smem[64][128+8] half  ~ 17 KB
//   Total ~ 51 KB (fits RDNA3 64 KB LDS)
//
// NOTE: gated by GGML_USE_HIP (not AMD_WMMA_AVAILABLE) so the kernel symbol
// exists on the host side of the dispatcher. On non-RDNA3/4 device targets
// the body is a no-op (the runtime amd_wmma_available(cc) check never lets
// the dispatcher launch it there anyway).
// ============================================================================

#if defined(GGML_USE_HIP)
static __global__ __launch_bounds__(32 * WMMA1_NWARPS, 1)
void mul_mat_tgemm_pq4_1_f16_wmma(
        const void * __restrict__ vx,
        const half * __restrict__ vy_f16,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t act_stride,
        const int64_t dst_stride) {
#if !defined(AMD_WMMA_AVAILABLE)
    (void)vx; (void)vy_f16; (void)dst; (void)ncols; (void)nrows;
    (void)ntokens; (void)act_stride; (void)dst_stride;
#else
    const int n_blocks_k = ncols / PQ4_1_BLK;

    const int block_m = blockIdx.x * WMMA1_TILE_M;
    const int block_n = blockIdx.y * WMMA1_TILE_N;

    const int tid     = threadIdx.y * 32 + threadIdx.x;
    const int warp_id = threadIdx.y;
    const int warp_m  = warp_id & 3;   // 0..3 -> 32 rows/warp (2 x 16)
    const int warp_n  = warp_id >> 2;  // 0..1 -> 32 tokens/warp (2 x 16)

    constexpr int w_stride = WMMA1_TILE_K + WMMA1_PAD;  // 136 halfs
    constexpr int a_stride = WMMA1_TILE_K + WMMA1_PAD;  // 136 halfs

    extern __shared__ half shared_mem[];
    half * w_smem_flat = shared_mem;                               // [128][136]
    half * a_smem_flat = shared_mem + WMMA1_TILE_M * w_stride;     // [64][136]

    #define W_SMEM_WMMA(r, c) w_smem_flat[(r) * w_stride + (c)]
    #define A_SMEM_WMMA(t, k) a_smem_flat[(t) * a_stride + (k)]

    using namespace ggml_cuda_mma;
    tile<16, 16, float, DATA_LAYOUT_J_MAJOR> D[2][2];

    // 256 threads = 32 groups of 8 lanes -> 32 rows/pass x 4 passes = 128 rows (64B coalesced).
    const int w_row0 = tid >> 3;        // 0..31
    const int qs_off = (tid & 7) << 3;  // 0,8,...,56
    const block_pq4_1 * w_base[4];
    bool w_val[4];
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        const int abs_row = block_m + w_row0 + p * 32;
        w_val[p]  = abs_row < nrows;
        w_base[p] = w_val[p] ? (const block_pq4_1 *)vx + (int64_t)abs_row * n_blocks_k : nullptr;
    }

    // 256 threads = 32 tokens/pass x 2 passes = 64 tokens, 8 threads/token (16 halfs/thread).
    const int a_tok0   = tid >> 3;         // 0..31
    const int a_load_k = (tid & 7) * 16;   // 0,16,...,112
    const bool a_val0  = (block_n + a_tok0)      < ntokens;
    const bool a_val1  = (block_n + a_tok0 + 32) < ntokens;
    const half * a_base0 = a_val0 ? (vy_f16 + (int64_t)(block_n + a_tok0)      * act_stride + a_load_k) : nullptr;
    const half * a_base1 = a_val1 ? (vy_f16 + (int64_t)(block_n + a_tok0 + 32) * act_stride + a_load_k) : nullptr;

    half cur_dr[4];
    uint64_t cur_q[4];
    uint64_t cur_a0[4] = { 0, 0, 0, 0 };
    uint64_t cur_a1[4] = { 0, 0, 0, 0 };
    auto load_k_block = [&](const int kb) {
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            if (w_val[p]) {
                const block_pq4_1 * blk = w_base[p] + kb;
                cur_dr[p] = blk->dr;
                memcpy(&cur_q[p], blk->qs + qs_off, 8);
            }
        }
        if (a_val0) {
            const uint64_t * src64 = (const uint64_t *)(a_base0 + kb * PQ4_1_BLK);
            cur_a0[0] = src64[0]; cur_a0[1] = src64[1];
            cur_a0[2] = src64[2]; cur_a0[3] = src64[3];
        }
        if (a_val1) {
            const uint64_t * src64 = (const uint64_t *)(a_base1 + kb * PQ4_1_BLK);
            cur_a1[0] = src64[0]; cur_a1[1] = src64[1];
            cur_a1[2] = src64[2]; cur_a1[3] = src64[3];
        }
    };

    if (n_blocks_k > 0) {
        load_k_block(0);
    }

    for (int kb = 0; kb < n_blocks_k; kb++) {
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            const int r_local = w_row0 + p * 32;
            if (w_val[p]) {
                const half2 h_dr = __half2half2(cur_dr[p]);
                half2 lo01, lo23, hi01, hi23;
                pq4_1_dequant_u32_to_h2((uint32_t)cur_q[p], h_dr, lo01, lo23, hi01, hi23);
                *((half2 *)&W_SMEM_WMMA(r_local, qs_off + 0))  = lo01;
                *((half2 *)&W_SMEM_WMMA(r_local, qs_off + 2))  = lo23;
                *((half2 *)&W_SMEM_WMMA(r_local, qs_off + 64)) = hi01;
                *((half2 *)&W_SMEM_WMMA(r_local, qs_off + 66)) = hi23;

                pq4_1_dequant_u32_to_h2((uint32_t)(cur_q[p] >> 32), h_dr, lo01, lo23, hi01, hi23);
                *((half2 *)&W_SMEM_WMMA(r_local, qs_off + 4))  = lo01;
                *((half2 *)&W_SMEM_WMMA(r_local, qs_off + 6))  = lo23;
                *((half2 *)&W_SMEM_WMMA(r_local, qs_off + 68)) = hi01;
                *((half2 *)&W_SMEM_WMMA(r_local, qs_off + 70)) = hi23;
            } else {
                uint64_t * wp0 = (uint64_t *)&W_SMEM_WMMA(r_local, qs_off);
                uint64_t * wp1 = (uint64_t *)&W_SMEM_WMMA(r_local, qs_off + 64);
                wp0[0] = 0; wp0[1] = 0; wp1[0] = 0; wp1[1] = 0;
            }
        }

        {
            uint64_t * ap0 = (uint64_t *)&A_SMEM_WMMA(a_tok0, a_load_k);
            ap0[0] = cur_a0[0]; ap0[1] = cur_a0[1]; ap0[2] = cur_a0[2]; ap0[3] = cur_a0[3];
            uint64_t * ap1 = (uint64_t *)&A_SMEM_WMMA(a_tok0 + 32, a_load_k);
            ap1[0] = cur_a1[0]; ap1[1] = cur_a1[1]; ap1[2] = cur_a1[2]; ap1[3] = cur_a1[3];
        }

        __syncthreads();

        if (kb + 1 < n_blocks_k) {
            load_k_block(kb + 1);
        }

        // 2x2 outer-product per warp: 4 LDS tile loads -> 4 WMMAs (1.0 LDS load/WMMA).
        #pragma unroll
        for (int k_step = 0; k_step < 8; k_step++) {
            tile<16, 8, half2, get_input_data_layout()> A0, A1, B0, B1;
            load_generic(A0, (const half2 *)&W_SMEM_WMMA(warp_m*32 +  0, k_step*16), w_stride/2);
            load_generic(A1, (const half2 *)&W_SMEM_WMMA(warp_m*32 + 16, k_step*16), w_stride/2);
            load_generic(B0, (const half2 *)&A_SMEM_WMMA(warp_n*32 +  0, k_step*16), a_stride/2);
            load_generic(B1, (const half2 *)&A_SMEM_WMMA(warp_n*32 + 16, k_step*16), a_stride/2);
            mma(D[0][0], A0, B0);
            mma(D[0][1], A0, B1);
            mma(D[1][0], A1, B0);
            mma(D[1][1], A1, B1);
        }

        if (kb + 1 < n_blocks_k) {
            __syncthreads();
        }
    }

    #undef W_SMEM_WMMA
    #undef A_SMEM_WMMA

    #pragma unroll
    for (int m_tile = 0; m_tile < 2; m_tile++) {
        #pragma unroll
        for (int n_tile = 0; n_tile < 2; n_tile++) {
            #pragma unroll
            for (int l = 0; l < D[m_tile][n_tile].ne; l++) {
                const int out_row = block_m + warp_m*32 + m_tile*16 + D[m_tile][n_tile].get_i(l);
                const int out_tok = block_n + warp_n*32 + n_tile*16 + D[m_tile][n_tile].get_j(l);
                if (out_row < nrows && out_tok < ntokens) {
                    dst[out_tok * dst_stride + out_row] = D[m_tile][n_tile].x[l];
                }
            }
        }
    }
#endif  // AMD_WMMA_AVAILABLE
}

// Narrow-N (64x32) grouped/batched WMMA kernel for RDNA3/RDNA4:
//   4 warps (128 threads), ~26 KB LDS -> 2 blocks/CU, 8-lane coalesced 64B weight loads,
//   and dynamic single-tile skip when desc.tok_count <= 16 (zero waste for small experts,
//   half the weight bandwidth for 17..32-token experts and small-nrows dense matmuls).
#define WMMA_G_TILE_M 64
#define WMMA_G_TILE_N 32
#define WMMA_G_TILE_K 128
#define WMMA_G_PAD    8
#define WMMA_G_NWARPS 4

static __device__ __forceinline__ void mul_mat_tgemm_pq4_1_f16_wmma_64x32_body(
        const void * __restrict__ vx,
        const half * __restrict__ vy_f16,
        float * __restrict__ dst,
        const pq4_1_wmma_tile_desc desc,
        const int ncols,
        const int nrows,
        const int64_t stride_expert_bytes,
        const int64_t act_stride,
        const int64_t dst_stride) {
#if !defined(AMD_WMMA_AVAILABLE)
    (void)vx; (void)vy_f16; (void)dst; (void)desc; (void)ncols; (void)nrows;
    (void)stride_expert_bytes; (void)act_stride; (void)dst_stride;
#else
    const int n_blocks_k = ncols / PQ4_1_BLK;

    const int tid     = threadIdx.y * 32 + threadIdx.x;
    const int warp_id = threadIdx.y;
    const bool has_hi = desc.tok_count > 16;

    constexpr int w_stride = WMMA_G_TILE_K + WMMA_G_PAD; // 136 halfs
    constexpr int a_stride = WMMA_G_TILE_K + WMMA_G_PAD; // 136 halfs

    extern __shared__ half shared_mem[];
    half * w_smem_flat = shared_mem;
    half * a_smem_flat = shared_mem + WMMA_G_TILE_M * w_stride;

    #define W_SMEM_G(r, c) w_smem_flat[(r) * w_stride + (c)]
    #define A_SMEM_G(t, k) a_smem_flat[(t) * a_stride + (k)]

    using namespace ggml_cuda_mma;
    tile<16, 16, float, DATA_LAYOUT_J_MAJOR> D0;
    tile<16, 16, float, DATA_LAYOUT_J_MAJOR> D1;

    const char * x_expert = (const char *)vx + (int64_t)desc.expert_id * stride_expert_bytes;

    // 8 consecutive lanes read 64 contiguous bytes of 1 row; 16 rows/pass x 4 passes = 64 rows.
    const int w_row0 = tid >> 3;        // 0..15
    const int qs_off = (tid & 7) << 3;  // 0,8,...,56
    const block_pq4_1 * w_base[4];
    bool w_val[4];
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        const int abs_row = desc.row_offset + w_row0 + p * 16;
        w_val[p]  = abs_row < nrows;
        w_base[p] = w_val[p] ? (const block_pq4_1 *)x_expert + (int64_t)abs_row * n_blocks_k : nullptr;
    }

    const int a_tok0   = tid >> 3;         // 0..15
    const int a_load_k = (tid & 7) * 16;   // 0,16,...,112
    const bool a_val0  = a_tok0 < desc.tok_count;
    const bool a_val1  = (a_tok0 + 16) < desc.tok_count;
    const half * a_base0 = a_val0 ? (vy_f16 + (int64_t)(desc.tok_offset + a_tok0)      * act_stride + a_load_k) : nullptr;
    const half * a_base1 = a_val1 ? (vy_f16 + (int64_t)(desc.tok_offset + a_tok0 + 16) * act_stride + a_load_k) : nullptr;

    half cur_dr[4];
    uint64_t cur_q[4];
    uint64_t cur_a0[4] = { 0, 0, 0, 0 };
    uint64_t cur_a1[4] = { 0, 0, 0, 0 };
    auto load_k_block = [&](const int kb) {
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            if (w_val[p]) {
                const block_pq4_1 * blk = w_base[p] + kb;
                cur_dr[p] = blk->dr;
                memcpy(&cur_q[p], blk->qs + qs_off, 8);
            }
        }
        if (a_val0) {
            const uint64_t * src64 = (const uint64_t *)(a_base0 + kb * PQ4_1_BLK);
            cur_a0[0] = src64[0]; cur_a0[1] = src64[1];
            cur_a0[2] = src64[2]; cur_a0[3] = src64[3];
        }
        if (has_hi && a_val1) {
            const uint64_t * src64 = (const uint64_t *)(a_base1 + kb * PQ4_1_BLK);
            cur_a1[0] = src64[0]; cur_a1[1] = src64[1];
            cur_a1[2] = src64[2]; cur_a1[3] = src64[3];
        }
    };

    if (n_blocks_k > 0) {
        load_k_block(0);
    }

    for (int kb = 0; kb < n_blocks_k; kb++) {
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            const int r_local = w_row0 + p * 16;
            if (w_val[p]) {
                const half2 h_dr = __half2half2(cur_dr[p]);
                half2 lo01, lo23, hi01, hi23;
                pq4_1_dequant_u32_to_h2((uint32_t)cur_q[p], h_dr, lo01, lo23, hi01, hi23);
                *((half2 *)&W_SMEM_G(r_local, qs_off + 0))  = lo01;
                *((half2 *)&W_SMEM_G(r_local, qs_off + 2))  = lo23;
                *((half2 *)&W_SMEM_G(r_local, qs_off + 64)) = hi01;
                *((half2 *)&W_SMEM_G(r_local, qs_off + 66)) = hi23;

                pq4_1_dequant_u32_to_h2((uint32_t)(cur_q[p] >> 32), h_dr, lo01, lo23, hi01, hi23);
                *((half2 *)&W_SMEM_G(r_local, qs_off + 4))  = lo01;
                *((half2 *)&W_SMEM_G(r_local, qs_off + 6))  = lo23;
                *((half2 *)&W_SMEM_G(r_local, qs_off + 68)) = hi01;
                *((half2 *)&W_SMEM_G(r_local, qs_off + 70)) = hi23;
            } else {
                uint64_t * wp0 = (uint64_t *)&W_SMEM_G(r_local, qs_off);
                uint64_t * wp1 = (uint64_t *)&W_SMEM_G(r_local, qs_off + 64);
                wp0[0] = 0; wp0[1] = 0; wp1[0] = 0; wp1[1] = 0;
            }
        }

        {
            uint64_t * ap0 = (uint64_t *)&A_SMEM_G(a_tok0, a_load_k);
            ap0[0] = cur_a0[0]; ap0[1] = cur_a0[1]; ap0[2] = cur_a0[2]; ap0[3] = cur_a0[3];
        }
        if (has_hi) {
            uint64_t * ap1 = (uint64_t *)&A_SMEM_G(a_tok0 + 16, a_load_k);
            ap1[0] = cur_a1[0]; ap1[1] = cur_a1[1]; ap1[2] = cur_a1[2]; ap1[3] = cur_a1[3];
        }

        __syncthreads();

        if (kb + 1 < n_blocks_k) {
            load_k_block(kb + 1);
        }

        #pragma unroll
        for (int k_step = 0; k_step < 8; k_step++) {
            tile<16, 8, half2, get_input_data_layout()> A_tile;
            tile<16, 8, half2, get_input_data_layout()> B_tile0;
            load_generic(A_tile,  (const half2 *)&W_SMEM_G(warp_id * 16, k_step * 16), w_stride / 2);
            load_generic(B_tile0, (const half2 *)&A_SMEM_G(0,            k_step * 16), a_stride / 2);
            mma(D0, A_tile, B_tile0);
            if (has_hi) {
                tile<16, 8, half2, get_input_data_layout()> B_tile1;
                load_generic(B_tile1, (const half2 *)&A_SMEM_G(16, k_step * 16), a_stride / 2);
                mma(D1, A_tile, B_tile1);
            }
        }

        if (kb + 1 < n_blocks_k) {
            __syncthreads();
        }
    }

    #undef W_SMEM_G
    #undef A_SMEM_G

    #pragma unroll
    for (int l = 0; l < D0.ne; l++) {
        const int out_row = desc.row_offset + warp_id * 16 + D0.get_i(l);
        const int out_tok = D0.get_j(l);
        if (out_row < nrows && out_tok < desc.tok_count) {
            dst[(int64_t)(desc.tok_offset + out_tok) * dst_stride + out_row] = D0.x[l];
        }
    }
    if (has_hi) {
        #pragma unroll
        for (int l = 0; l < D1.ne; l++) {
            const int out_row = desc.row_offset + warp_id * 16 + D1.get_i(l);
            const int out_tok = 16 + D1.get_j(l);
            if (out_row < nrows && out_tok < desc.tok_count) {
                dst[(int64_t)(desc.tok_offset + out_tok) * dst_stride + out_row] = D1.x[l];
            }
        }
    }
#endif
}

static __global__ __launch_bounds__(32 * WMMA_G_NWARPS, 2)
void mul_mat_tgemm_pq4_1_f16_wmma_grouped(
        const void * __restrict__ vx,
        const half * __restrict__ vy_f16,
        float * __restrict__ dst,
        const pq4_1_wmma_tile_desc * __restrict__ tiles,
        const int ncols,
        const int nrows,
        const int64_t stride_expert_bytes,
        const int64_t act_stride,
        const int64_t dst_stride,
        const int32_t * __restrict__ d_n_tiles = nullptr) {
    if (d_n_tiles != nullptr && (int)blockIdx.x >= *d_n_tiles) {
        return;
    }
    mul_mat_tgemm_pq4_1_f16_wmma_64x32_body(
        vx, vy_f16, dst, tiles[blockIdx.x], ncols, nrows, stride_expert_bytes, act_stride, dst_stride);
}

static __global__ __launch_bounds__(32 * WMMA_G_NWARPS, 2)
void mul_mat_tgemm_pq4_1_f16_wmma_narrow(
        const void * __restrict__ vx,
        const half * __restrict__ vy_f16,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t act_stride,
        const int64_t dst_stride) {
    const int tok_off = (int)blockIdx.y * WMMA_G_TILE_N;
    const int tok_cnt = (ntokens - tok_off < WMMA_G_TILE_N) ? (ntokens - tok_off) : WMMA_G_TILE_N;
    const pq4_1_wmma_tile_desc desc = { 0, (int)blockIdx.x * WMMA_G_TILE_M, tok_off, tok_cnt };
    mul_mat_tgemm_pq4_1_f16_wmma_64x32_body(
        vx, vy_f16, dst, desc, ncols, nrows, 0, act_stride, dst_stride);
}
#endif  // GGML_USE_HIP

// ============================================================================
// Dispatch function: routes to appropriate kernel based on token count and CC.
// ============================================================================
void ggml_cuda_mul_mat_pq4_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {

    GGML_ASSERT(src0->type == GGML_TYPE_PQ4_1);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    const int64_t ntokens = ids ? dst->ne[2] : src1->ne[1];
    GGML_ASSERT(ncols % 128 == 0);

    // ids != nullptr: small-batch MoE (1..8 tokens, shared or per-expert src1).
    GGML_ASSERT(!ids || (src1->ne[2] == ntokens && ids->ne[1] == ntokens &&
                         (src1->ne[1] == 1 || src1->ne[1] == ids->ne[0])));
    const int64_t n_expert_used = ids ? ids->ne[0] : 1;
    const int64_t stride_expert_bytes = ids ? src0->nb[2] : 0;
    const int64_t stride_col_dst_moe = dst->nb[1] / sizeof(float);
    const int64_t stride_tok_dst_moe = ids ? (dst->nb[2] / sizeof(float)) : 0;
    const int64_t ids_stride = ids ? (ids->nb[1] / sizeof(int32_t)) : 0;

    const void    * src0_d = src0->data;
    const float   * src1_d = (const float *)src1->data;
    float         * dst_d  = (float *)dst->data;
    const int32_t * ids_d  = ids ? (const int32_t *)ids->data : nullptr;
    cudaStream_t    stream = ctx.stream();
    const int id = ggml_cuda_get_device();

    const int64_t ne0_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const int64_t src1_stride = src1->nb[1] / sizeof(float);
    const int64_t src1_stride_tok = src1->nb[2] / sizeof(float);
    const int64_t dst_stride  = dst->nb[1] / sizeof(float);

    const int cc = ggml_cuda_info().devices[id].cc;

    if (ids) {
        // Small-batch MoE path (1..8 tokens, both shared src1 [ncols, 1, ntokens]
        // and per-expert src1 [ncols, n_expert_used, ntokens]):
        const int64_t n_act_cols = src1->ne[1];
        const dim3 grid((nrows + PQ4_1_BLOCK_ROWS - 1) / PQ4_1_BLOCK_ROWS, (int)n_expert_used, (int)ntokens);
        const dim3 block_dim(32, PQ4_1_WARP_ROWS);
        const bool can_fuse_fwht = ncols <= 2048 && nrows <= 4096 &&
                                   (((uintptr_t)src1_d & 15u) == 0u) &&
                                   (src1_stride % 4 == 0) && (src1_stride_tok % 4 == 0);
        if (can_fuse_fwht) {
            const size_t smem_q8_bytes = (size_t)(ncols / QK8_1) * sizeof(block_q8_1);
            const int64_t y_stride_col = (n_act_cols > 1) ? src1_stride : 0;
            mul_mat_vec_pq4_1_dp4a<true><<<grid, block_dim, smem_q8_bytes, stream>>>(
                src0_d, src1_d, dst_d, ids_d,
                (int)ncols, (int)nrows, stride_expert_bytes,
                stride_col_dst_moe, stride_tok_dst_moe, ids_stride,
                y_stride_col, src1_stride_tok);
        } else {
            const size_t q8_size_per_row = ne0_padded * sizeof(block_q8_1) / QK8_1;
            ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_row * n_act_cols * ntokens);
            quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                                   ncols, src1_stride, src1_stride_tok, 0,
                                   ne0_padded, n_act_cols, ntokens, 1, stream);

            const int64_t row_blocks = ne0_padded / QK8_1;
            const int64_t y_stride_col_blocks = (n_act_cols > 1) ? row_blocks : 0;
            const int64_t y_stride_tok_blocks = n_act_cols * row_blocks;

            mul_mat_vec_pq4_1_dp4a<false><<<grid, block_dim, 0, stream>>>(
                src0_d, q8_buf.get(), dst_d, ids_d,
                (int)ncols, (int)nrows, stride_expert_bytes,
                stride_col_dst_moe, stride_tok_dst_moe, ids_stride,
                y_stride_col_blocks, y_stride_tok_blocks);
        }
        return;
    }

    const bool no_wmma = getenv("GGML_PQ41_NO_WMMA") != nullptr;
    const bool use_mma_narrow = ntokens >= 8 && ntokens < 32
                             && turing_mma_available(cc);
    const bool use_mma  = ntokens >= 32 && turing_mma_available(cc);
#if defined(GGML_USE_HIP)
    const bool use_wmma = ntokens >= 8 && nrows > 16 && amd_wmma_available(cc) && !no_wmma;
    const bool use_dp4a_loop = ntokens >= 2 && !use_wmma;
#else
    const bool use_wmma = false;
    const bool use_dp4a_loop = ntokens >= 2 && ntokens < 8 && turing_mma_available(cc);
#endif

    if (getenv("GGML_PQ41_TRACE")) {
        const char * path;
        if (use_wmma)                  path = "wmma";
        else if (use_mma_narrow)       path = "mma-narrow";
        else if (use_mma)              path = "mma";
        else if (ntokens == 1)         path = "dp4a-vec";
        else if (use_dp4a_loop)        path = "dp4a-loop-small";
        else                           path = "dp4a-loop";
        fprintf(stderr, "pq4_1: path=%s ncols=%lld nrows=%lld ntokens=%lld\n",
                path, (long long)ncols, (long long)nrows, (long long)ntokens);
    }

    if (use_dp4a_loop) {
        const dim3 block_dim(32, PQ4_1_WARP_ROWS);
        if (ntokens >= 2 && ntokens <= 5) {
            const dim3 grid_m((nrows + PQ4_1_BLOCK_ROWS - 1) / PQ4_1_BLOCK_ROWS);
            const size_t smem_q8_bytes = (size_t)ntokens * (size_t)(ncols / QK8_1) * sizeof(block_q8_1);
            const bool can_fuse_fwht = ncols <= 2048 && nrows <= 4096 && smem_q8_bytes <= 12288 &&
                                       (((uintptr_t)src1_d & 15u) == 0u) && (src1_stride % 4 == 0);
            if (can_fuse_fwht) {
                auto launch_mf = [&](auto nt_tag) {
                    constexpr int NT = decltype(nt_tag)::value;
                    mul_mat_vec_pq4_1_dp4a_multi<NT, true><<<grid_m, block_dim, smem_q8_bytes, stream>>>(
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
            const size_t q8_size_per_token = ne0_padded * sizeof(block_q8_1) / QK8_1;
            ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_token * ntokens);
            quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                                   ncols, src1_stride, 0, 0,
                                   ne0_padded, ntokens, 1, 1, stream);
            const int64_t y_stride_blocks = ne0_padded / QK8_1;
            auto launch_m = [&](auto nt_tag) {
                constexpr int NT = decltype(nt_tag)::value;
                mul_mat_vec_pq4_1_dp4a_multi<NT, false><<<grid_m, block_dim, 0, stream>>>(
                    src0_d, q8_buf.get(), dst_d, (int)ncols, (int)nrows, dst_stride, y_stride_blocks);
            };
            switch (ntokens) {
                case 2: launch_m(std::integral_constant<int, 2>{}); break;
                case 3: launch_m(std::integral_constant<int, 3>{}); break;
                case 4: launch_m(std::integral_constant<int, 4>{}); break;
                default: launch_m(std::integral_constant<int, 5>{}); break;
            }
        } else {
            const size_t q8_size_per_token = ne0_padded * sizeof(block_q8_1) / QK8_1;
            ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_token * ntokens);
            quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                                   ncols, src1_stride, 0, 0,
                                   ne0_padded, ntokens, 1, 1, stream);
            const int64_t y_stride_blocks = ne0_padded / QK8_1;
            const dim3 grid((nrows + PQ4_1_BLOCK_ROWS - 1) / PQ4_1_BLOCK_ROWS, (int) ntokens);
            mul_mat_vec_pq4_1_dp4a<false><<<grid, block_dim, 0, stream>>>(
                src0_d, q8_buf.get(), dst_d, nullptr,
                (int)ncols, (int)nrows, 0, dst_stride, 0, 0, y_stride_blocks, 0);
        }
        return;
    }

    if (use_mma_narrow) {
        // Narrow-tile MMA path (TILE_N=16). Wins at 8 <= ntokens < 32
        // because the wide (TILE_N=64) kernel wastes >50% of the tile
        // for these batch sizes. ncols is a multiple of 128 and MMA never
        // reads past ncols, so no row padding or per-token memsets are needed.
        const int64_t f16_n = ncols * ntokens;
        ggml_cuda_pool_alloc<half> f16_buf(ctx.pool(id), f16_n);

        const int n_fwht_blocks = (int)((ncols / 128) * ntokens);
        pq4_1_fwht_128_strided_to_f16<<<(n_fwht_blocks + 3) / 4, 128, 0, stream>>>(
            src1_d, f16_buf.get(), (int)ncols, (int)ntokens,
            src1_stride, ncols);

        const dim3 grid(
            (nrows   + MMA2_TILE_M - 1) / MMA2_TILE_M,
            (ntokens + MMA2_TILE_N - 1) / MMA2_TILE_N
        );
        const dim3 block(32, MMA2_NWARPS);
        const size_t smem_size = (MMA2_TILE_M * (MMA2_TILE_K + MMA2_PAD) +
                                  MMA2_TILE_N * (MMA2_TILE_K + MMA2_PAD)) * sizeof(half);
        CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_1_f16_mma_narrow, smem_size);
        mul_mat_tgemm_pq4_1_f16_mma_narrow<<<grid, block, smem_size, stream>>>(
            src0_d, f16_buf.get(), dst_d,
            (int)ncols, (int)nrows, (int)ntokens,
            ncols, dst_stride);
    } else if (use_mma) {
        // Wide-tile MMA path (TILE_N=64). Saturates at ntokens >= 32.
        // ncols is a multiple of 128 and MMA never reads past ncols.
        const int64_t f16_n = ncols * ntokens;
        ggml_cuda_pool_alloc<half> f16_buf(ctx.pool(id), f16_n);

        const int n_fwht_blocks = (int)((ncols / 128) * ntokens);
        pq4_1_fwht_128_strided_to_f16<<<(n_fwht_blocks + 3) / 4, 128, 0, stream>>>(
            src1_d, f16_buf.get(), (int)ncols, (int)ntokens,
            src1_stride, ncols);

        const dim3 grid(
            (nrows   + MMA1_TILE_M - 1) / MMA1_TILE_M,
            (ntokens + MMA1_TILE_N - 1) / MMA1_TILE_N
        );
        const dim3 block(32, MMA1_NWARPS);
        // Dynamic shared memory: w_smem + a_smem (~51 KB, exceeds 48 KB default)
        const size_t smem_size = (MMA1_TILE_M * (MMA1_TILE_K + MMA1_PAD) +
                                  MMA1_TILE_N * (MMA1_TILE_K + MMA1_PAD)) * sizeof(half);
        CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_1_f16_mma, smem_size);
        mul_mat_tgemm_pq4_1_f16_mma<<<grid, block, smem_size, stream>>>(
            src0_d, f16_buf.get(), dst_d,
            (int)ncols, (int)nrows, (int)ntokens,
            ncols, dst_stride);
#if defined(GGML_USE_HIP)
    } else if (use_wmma) {
        // Multi-token WMMA path: fused FWHT->FP16 + WMMA tensor cores (RDNA3/RDNA4).
        // ncols is a multiple of 128 and WMMA never reads past ncols, so no row padding or memsets needed.
        const int64_t f16_n = ncols * ntokens;
        ggml_cuda_pool_alloc<half> f16_buf(ctx.pool(id), f16_n);

        const int n_fwht_blocks = (int)((ncols / 128) * ntokens);
        pq4_1_fwht_128_strided_to_f16<<<(n_fwht_blocks + 3) / 4, 128, 0, stream>>>(
            src1_d, f16_buf.get(), (int)ncols, (int)ntokens,
            src1_stride, ncols);

        const int64_t wide_tiles = ((nrows + WMMA1_TILE_M - 1) / WMMA1_TILE_M) *
                                   ((ntokens + WMMA1_TILE_N - 1) / WMMA1_TILE_N);
        const bool use_narrow_wmma = (ntokens < 32) || (wide_tiles < 64);
        if (use_narrow_wmma) {
            const dim3 grid(
                (nrows   + WMMA_G_TILE_M - 1) / WMMA_G_TILE_M,
                (ntokens + WMMA_G_TILE_N - 1) / WMMA_G_TILE_N
            );
            const size_t smem_size = (WMMA_G_TILE_M * (WMMA_G_TILE_K + WMMA_G_PAD) +
                                      WMMA_G_TILE_N * (WMMA_G_TILE_K + WMMA_G_PAD)) * sizeof(half);
            mul_mat_tgemm_pq4_1_f16_wmma_narrow<<<grid, dim3(32, WMMA_G_NWARPS), smem_size, stream>>>(
                src0_d, f16_buf.get(), dst_d,
                (int)ncols, (int)nrows, (int)ntokens,
                ncols, dst_stride);
        } else {
            const dim3 grid(
                (nrows   + WMMA1_TILE_M - 1) / WMMA1_TILE_M,
                (ntokens + WMMA1_TILE_N - 1) / WMMA1_TILE_N
            );
            const dim3 block(32, WMMA1_NWARPS);
            const size_t smem_size = (WMMA1_TILE_M * (WMMA1_TILE_K + WMMA1_PAD) +
                                      WMMA1_TILE_N * (WMMA1_TILE_K + WMMA1_PAD)) * sizeof(half);
            mul_mat_tgemm_pq4_1_f16_wmma<<<grid, block, smem_size, stream>>>(
                src0_d, f16_buf.get(), dst_d,
                (int)ncols, (int)nrows, (int)ntokens,
                ncols, dst_stride);
        }
#endif // GGML_USE_HIP
    } else if (ntokens == 1) {
        const dim3 block_dim(32, PQ4_1_WARP_ROWS);
        const int64_t n_blocks_x = (nrows + PQ4_1_BLOCK_ROWS - 1) / PQ4_1_BLOCK_ROWS;
        const bool can_fuse_fwht = ncols <= 2048 && nrows <= 4096 && (((uintptr_t)src1_d & 15u) == 0u);
        if (can_fuse_fwht && !(nrows <= 256 && ncols >= 2048)) {
            const size_t smem_q8_bytes = (size_t)(ncols / QK8_1) * sizeof(block_q8_1);
            const dim3 grid((unsigned)n_blocks_x, (int)n_expert_used);
            mul_mat_vec_pq4_1_dp4a<true><<<grid, block_dim, smem_q8_bytes, stream>>>(
                src0_d, src1_d, dst_d, ids_d,
                (int)ncols, (int)nrows, stride_expert_bytes, stride_col_dst_moe,
                0, 0, 0, 0);
        } else {
            const size_t q8_size = ne0_padded * sizeof(block_q8_1) / QK8_1;
            ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size);
            quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                                   ncols, src1_stride, 0, 0, ne0_padded, 1, 1, 1, stream);

            if ((nrows <= 512 && ncols >= 4096) || (nrows <= 256 && ncols >= 2048)) {
                mul_mat_vec_pq4_1_dp4a_qkv_splitk<<<(unsigned)nrows, block_dim, 0, stream>>>(
                    src0_d, src0_d, src0_d, q8_buf.get(),
                    dst_d, dst_d, dst_d,
                    (int)ncols, (int)nrows, 0, 0);
            } else {
                const dim3 grid((unsigned)n_blocks_x, (int)n_expert_used);
                mul_mat_vec_pq4_1_dp4a<false><<<grid, block_dim, 0, stream>>>(
                    src0_d, q8_buf.get(), dst_d, ids_d,
                    (int)ncols, (int)nrows, stride_expert_bytes, stride_col_dst_moe,
                    0, 0, 0, 0);
            }
        }
    } else {
#if defined(GGML_USE_HIP)
        // HIP fallback: dp4a TGEMM hangs on RDNA -- process tokens one at a time.
        const size_t q8_size = ne0_padded * sizeof(block_q8_1) / QK8_1;
        ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size);

        for (int64_t t = 0; t < ntokens; t++) {
            const float * src1_tok = src1_d + t * src1_stride;
            float       * dst_tok  = dst_d  + t * dst_stride;

            quantize_row_q8_1_cuda(src1_tok, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                                   ncols, src1_stride, 0, 0, ne0_padded, 1, 1, 1, stream);

            const dim3 grid((nrows + PQ4_1_BLOCK_ROWS - 1) / PQ4_1_BLOCK_ROWS, 1);
            const dim3 block_dim(32, PQ4_1_WARP_ROWS);
            mul_mat_vec_pq4_1_dp4a<false><<<grid, block_dim, 0, stream>>>(
                src0_d, q8_buf.get(), dst_tok, nullptr,
                (int)ncols, (int)nrows, 0, 0, 0, 0, 0, 0);
        }
#else
        // Multi-token on pre-Turing: FP32 FWHT + Q8_1 + dp4a TGEMM
        ggml_cuda_pool_alloc<float> fwht_buf(ctx.pool(id), ne0_padded * ntokens);

        if (src1_stride == ncols) {
            cudaMemcpyAsync(fwht_buf.get(), src1_d, ncols * ntokens * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream);
        } else {
            // Strided source: gather each token to the contiguous layout.
            for (int64_t t = 0; t < ntokens; t++) {
                cudaMemcpyAsync(fwht_buf.get() + t * ncols, src1_d + t * src1_stride,
                                ncols * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            }
        }
        // The flat FWHT and the Q8_1 quantize (input stride ncols) both need the
        // activations packed at stride ncols; the quantize kernel zero-fills the
        // padded output columns itself.

        ggml_cuda_fwht_raw(fwht_buf.get(), ncols * ntokens, 128, stream);

        const size_t q8_size_per_token = ne0_padded * sizeof(block_q8_1) / QK8_1;
        ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_token * ntokens);
        quantize_row_q8_1_cuda(fwht_buf.get(), nullptr, q8_buf.get(), GGML_TYPE_F32,
                               ncols, ncols, 0, 0, ne0_padded, ntokens, 1, 1, stream);

        const dim3 grid(
            (nrows   + TGEMM1_TILE_M - 1) / TGEMM1_TILE_M,
            (ntokens + TGEMM1_TILE_N - 1) / TGEMM1_TILE_N
        );
        const dim3 block_dim(TGEMM1_NTHREADS);
        mul_mat_tgemm_pq4_1_q8_1<<<grid, block_dim, 0, stream>>>(
            src0_d, q8_buf.get(), dst_d,
            (int)ncols, (int)nrows, (int)ntokens,
            (int64_t)q8_size_per_token, dst_stride);
#endif
    }
}

// ============================================================================
// Fused QKV dispatcher.  The allocator pins Q/K/V matmul output buffers
// (ggml-alloc.c: ggml_gallocr_pin_fusion_candidates) so we can safely
// dispatch all three at the first node's graph position.
// ============================================================================
bool ggml_cuda_mul_mat_pq4_1_qkv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_q,
        const ggml_tensor * mm_k,
        const ggml_tensor * mm_v) {
    if (!mm_q || !mm_k) return false;
    if (mm_q->op != GGML_OP_MUL_MAT || mm_k->op != GGML_OP_MUL_MAT) return false;
    if (mm_v && mm_v->op != GGML_OP_MUL_MAT) return false;

    const ggml_tensor * w_q = mm_q->src[0], * w_k = mm_k->src[0];
    const ggml_tensor * w_v = mm_v ? mm_v->src[0] : nullptr;
    const ggml_tensor * src1 = mm_q->src[1];
    if (src1 != mm_k->src[1])                                     return false;
    if (mm_v && src1 != mm_v->src[1])                             return false;
    if (w_q->type != GGML_TYPE_PQ4_1 || w_k->type != GGML_TYPE_PQ4_1) return false;
    if (w_v && w_v->type != GGML_TYPE_PQ4_1)                      return false;
    const int64_t ntokens = src1->ne[1];
    if (src1->type != GGML_TYPE_F32 || ntokens < 1 || ntokens > 5) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1)                     return false;

    const int64_t ncols = w_q->ne[0];
    if (w_k->ne[0] != ncols || ncols % 128 != 0)                  return false;
    if (w_v && w_v->ne[0] != ncols)                               return false;

    const int64_t nrows_q = w_q->ne[1], nrows_k = w_k->ne[1];
    const int64_t nrows_v = w_v ? w_v->ne[1] : 0;
    const int64_t total_nrows = nrows_q + nrows_k + nrows_v;
    cudaStream_t stream = ctx.stream();

    const int id = ggml_cuda_get_device();
    const int64_t ne0_padded  = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const int64_t src1_stride = src1->nb[1] / sizeof(float);
    const float * src1_d      = (const float *)src1->data;
    const dim3 block_dim(32, PQ4_1_WARP_ROWS);

    const int blocks_q = (int)((nrows_q + PQ4_1_BLOCK_ROWS - 1) / PQ4_1_BLOCK_ROWS);
    const int blocks_k = (int)((nrows_k + PQ4_1_BLOCK_ROWS - 1) / PQ4_1_BLOCK_ROWS);
    const int blocks_v = mm_v ? (int)((nrows_v + PQ4_1_BLOCK_ROWS - 1) / PQ4_1_BLOCK_ROWS) : 0;
    const int total_blocks = blocks_q + blocks_k + blocks_v;

    if (ntokens >= 2) {
        const size_t q8_size_per_tok = ne0_padded * sizeof(block_q8_1) / QK8_1;
        ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_tok * ntokens);
        quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                               ncols, src1_stride, 0, 0, ne0_padded, ntokens, 1, 1, stream);

        const int64_t y_stride_blocks = ne0_padded / QK8_1;
        const int64_t dst_stride_q = mm_q->nb[1] / sizeof(float);
        const int64_t dst_stride_k = mm_k->nb[1] / sizeof(float);
        const int64_t dst_stride_v = mm_v ? (mm_v->nb[1] / sizeof(float)) : dst_stride_k;
        const bool use_splitk = (total_nrows <= 1024 && ncols >= 4096) || (total_nrows <= 512 && ncols >= 2048);

        auto launch_qkv = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            if (use_splitk) {
                mul_mat_vec_pq4_1_dp4a_qkv_splitk_multi<NT><<<(unsigned)total_nrows, block_dim, 0, stream>>>(
                    w_q->data, w_k->data, mm_v ? mm_v->src[0]->data : w_k->data,
                    q8_buf.get(),
                    (float *)mm_q->data, (float *)mm_k->data, mm_v ? (float *)mm_v->data : (float *)mm_k->data,
                    (int)ncols, (int)nrows_q, (int)nrows_k, mm_v ? (int)nrows_v : 0,
                    dst_stride_q, dst_stride_k, dst_stride_v, y_stride_blocks);
            } else {
                mul_mat_vec_pq4_1_dp4a_qkv_multi<NT><<<(unsigned)total_blocks, block_dim, 0, stream>>>(
                    w_q->data, w_k->data, mm_v ? mm_v->src[0]->data : w_k->data,
                    q8_buf.get(),
                    (float *)mm_q->data, (float *)mm_k->data, mm_v ? (float *)mm_v->data : (float *)mm_k->data,
                    (int)ncols, (int)nrows_q, (int)nrows_k, mm_v ? (int)nrows_v : 0,
                    blocks_q, blocks_k, dst_stride_q, dst_stride_k, dst_stride_v, y_stride_blocks);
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
        const size_t smem_q8_bytes = (size_t)(ncols / QK8_1) * sizeof(block_q8_1);
        mul_mat_vec_pq4_1_dp4a_qkv<true><<<(unsigned)total_blocks, block_dim, smem_q8_bytes, stream>>>(
            w_q->data,
            w_k->data,
            mm_v ? mm_v->src[0]->data : w_k->data,
            src1_d,
            (float *)mm_q->data,
            (float *)mm_k->data,
            mm_v ? (float *)mm_v->data : (float *)mm_k->data,
            (int)ncols, (int)nrows_q, (int)nrows_k, mm_v ? (int)nrows_v : 0,
            blocks_q, blocks_k);
        return true;
    }

    const size_t q8_size = ne0_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size);
    quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                           ncols, src1_stride, 0, 0, ne0_padded, 1, 1, 1, stream);

    if ((total_nrows <= 1024 && ncols >= 4096) || (total_nrows <= 512 && ncols >= 2048)) {
        mul_mat_vec_pq4_1_dp4a_qkv_splitk<<<(unsigned)total_nrows, block_dim, 0, stream>>>(
            w_q->data,
            w_k->data,
            mm_v ? mm_v->src[0]->data : w_k->data,
            q8_buf.get(),
            (float *)mm_q->data,
            (float *)mm_k->data,
            mm_v ? (float *)mm_v->data : (float *)mm_k->data,
            (int)ncols, (int)nrows_q, (int)nrows_k, mm_v ? (int)nrows_v : 0);
        return true;
    }

    mul_mat_vec_pq4_1_dp4a_qkv<false><<<(unsigned)total_blocks, block_dim, 0, stream>>>(
        w_q->data,
        w_k->data,
        mm_v ? mm_v->src[0]->data : w_k->data,
        q8_buf.get(),
        (float *)mm_q->data,
        (float *)mm_k->data,
        mm_v ? (float *)mm_v->data : (float *)mm_k->data,
        (int)ncols, (int)nrows_q, (int)nrows_k, mm_v ? (int)nrows_v : 0,
        blocks_q, blocks_k);
    return true;
}

// ============================================================================
// Fused FFN+GEGLU dispatcher.  Caller (the graph walker) must call this at
// a position where `glu->data` is valid — e.g. the GLU node's own graph
// position, after a pre-pass has marked the two upstream matmuls as
// consumed.  The kernel writes only to `glu->data`; the matmul output
// buffers are never touched, so no allocator pinning is required.
// ============================================================================
bool ggml_cuda_mul_mat_pq4_1_ffn_geglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_gate,
        const ggml_tensor * mm_up,
        const ggml_tensor * glu) {
    if (!mm_gate || !mm_up || !glu)                                     return false;
    if (mm_gate->op != GGML_OP_MUL_MAT || mm_up->op != GGML_OP_MUL_MAT) return false;
    if (glu->op != GGML_OP_GLU)                                         return false;
    const ggml_glu_op gop = ggml_get_glu_op(glu);
    if (gop != GGML_GLU_OP_GEGLU && gop != GGML_GLU_OP_SWIGLU)          return false;
    if (ggml_get_op_params_i32(glu, 1))                                 return false;  // swapped not supported

    const ggml_tensor * w_gate = mm_gate->src[0];
    const ggml_tensor * w_up   = mm_up->src[0];
    const ggml_tensor * src1   = mm_gate->src[1];
    if (!w_gate || !w_up || !src1)                                      return false;
    if (src1 != mm_up->src[1])                                          return false;
    if (w_gate->type != GGML_TYPE_PQ4_1)                                return false;
    if (w_up->type   != GGML_TYPE_PQ4_1)                                return false;
    const int64_t ntokens = src1->ne[1];
    if (src1->type != GGML_TYPE_F32 || ntokens < 1 || ntokens > 5)      return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1)                           return false;
    if (glu->type != GGML_TYPE_F32)                                     return false;

    const int64_t ncols = w_gate->ne[0];
    if (w_up->ne[0] != ncols || ncols % 128 != 0)                       return false;

    const int64_t nrows_gate = w_gate->ne[1];
    const int64_t nrows_up   = w_up->ne[1];
    if (nrows_gate != nrows_up)                                         return false;

    if (glu->ne[0] != nrows_gate || glu->ne[1] != ntokens ||
        glu->ne[2] != 1 || glu->ne[3] != 1)                             return false;

    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();
    const int64_t ne0_padded  = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const int64_t src1_stride = src1->nb[1] / sizeof(float);
    const int64_t dst_stride  = glu->nb[1] / sizeof(float);
    const float * src1_d      = (const float *)src1->data;

    const dim3 grid((nrows_gate + PQ4_1_WARP_ROWS - 1) / PQ4_1_WARP_ROWS);
    const dim3 block_dim(32, PQ4_1_WARP_ROWS);
    const bool is_swiglu = (gop == GGML_GLU_OP_SWIGLU);

    if (ntokens >= 2) {
        const size_t smem_q8_bytes = (size_t)ntokens * (size_t)(ncols / QK8_1) * sizeof(block_q8_1);
        const bool can_fuse_fwht = ncols <= 2048 && nrows_gate <= 4096 && smem_q8_bytes <= 12288 &&
                                   (((uintptr_t)src1_d & 15u) == 0u) && (src1_stride % 4 == 0);
        if (can_fuse_fwht) {
            auto launch_f = [&](auto nt_tag) {
                constexpr int NT = decltype(nt_tag)::value;
                if (is_swiglu) {
                    mul_mat_vec_pq4_1_dp4a_ffn_glu_multi<true, NT, true><<<grid, block_dim, smem_q8_bytes, stream>>>(
                        w_gate->data, w_up->data, src1_d, (float *)glu->data,
                        (int)ncols, (int)nrows_gate, dst_stride, src1_stride);
                } else {
                    mul_mat_vec_pq4_1_dp4a_ffn_glu_multi<false, NT, true><<<grid, block_dim, smem_q8_bytes, stream>>>(
                        w_gate->data, w_up->data, src1_d, (float *)glu->data,
                        (int)ncols, (int)nrows_gate, dst_stride, src1_stride);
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
        const size_t q8_size_per_tok = ne0_padded * sizeof(block_q8_1) / QK8_1;
        ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_tok * ntokens);
        quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                               ncols, src1_stride, 0, 0, ne0_padded, ntokens, 1, 1, stream);
        const int64_t y_stride_blocks = ne0_padded / QK8_1;
        auto launch_q = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            if (is_swiglu) {
                mul_mat_vec_pq4_1_dp4a_ffn_glu_multi<true, NT, false><<<grid, block_dim, 0, stream>>>(
                    w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data,
                    (int)ncols, (int)nrows_gate, dst_stride, y_stride_blocks);
            } else {
                mul_mat_vec_pq4_1_dp4a_ffn_glu_multi<false, NT, false><<<grid, block_dim, 0, stream>>>(
                    w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data,
                    (int)ncols, (int)nrows_gate, dst_stride, y_stride_blocks);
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

    const bool can_fuse_fwht = ncols <= 2048 && nrows_gate <= 4096 && (((uintptr_t)src1_d & 15u) == 0u);

    if (can_fuse_fwht) {
        const size_t smem_q8_bytes = (size_t)(ncols / QK8_1) * sizeof(block_q8_1);
        if (is_swiglu) {
            mul_mat_vec_pq4_1_dp4a_ffn_glu<true, true><<<grid, block_dim, smem_q8_bytes, stream>>>(
                w_gate->data, w_up->data, src1_d, (float *)glu->data, nullptr,
                (int)ncols, (int)nrows_gate, 0, 0, 0, 0, 0, 0);
        } else {
            mul_mat_vec_pq4_1_dp4a_ffn_glu<false, true><<<grid, block_dim, smem_q8_bytes, stream>>>(
                w_gate->data, w_up->data, src1_d, (float *)glu->data, nullptr,
                (int)ncols, (int)nrows_gate, 0, 0, 0, 0, 0, 0);
        }
        return true;
    }

    const size_t q8_size = ne0_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size);
    quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                           ncols, src1_stride, 0, 0, ne0_padded, 1, 1, 1, stream);

    if (is_swiglu) {
        mul_mat_vec_pq4_1_dp4a_ffn_glu<true, false><<<grid, block_dim, 0, stream>>>(
            w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data, nullptr,
            (int)ncols, (int)nrows_gate, 0, 0, 0, 0, 0, 0);
    } else {
        mul_mat_vec_pq4_1_dp4a_ffn_glu<false, false><<<grid, block_dim, 0, stream>>>(
            w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data, nullptr,
            (int)ncols, (int)nrows_gate, 0, 0, 0, 0, 0, 0);
    }
    return true;
}

bool ggml_cuda_mul_mat_id_pq4_1_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_gate,
        const ggml_tensor * mm_up,
        const ggml_tensor * glu) {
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
    if (w_gate->type != GGML_TYPE_PQ4_1 || w_up->type != GGML_TYPE_PQ4_1)     return false;
    if (src1->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32)            return false;
    if (src1->ne[1] != 1)                                                     return false;

    const int64_t ntokens       = glu->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    if (ntokens < 1 || (ntokens > 8 && !(ntokens <= 16 && n_expert_used == 1))) return false;
    if (src1->ne[2] != ntokens || ids->ne[1] != ntokens)                      return false;

    const int64_t ncols = w_gate->ne[0];
    const int64_t nrows = w_gate->ne[1];
    if (w_up->ne[0] != ncols || w_up->ne[1] != nrows || ncols % 128 != 0)     return false;
    if (glu->ne[0] != nrows || glu->ne[1] != n_expert_used)                   return false;

    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();
    const int64_t ne0_padded      = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const int64_t src1_stride     = src1->nb[1] / sizeof(float);
    const int64_t src1_stride_tok = src1->nb[2] / sizeof(float);
    const int64_t stride_col_dst  = glu->nb[1] / sizeof(float);
    const int64_t stride_tok_dst  = glu->nb[2] / sizeof(float);
    const int64_t ids_stride      = ids->nb[1] / sizeof(int32_t);
    const float   * src1_d        = (const float *)src1->data;
    const int32_t * ids_d         = (const int32_t *)ids->data;

    const dim3 block_dim(32, PQ4_1_WARP_ROWS);
    const bool can_fuse_fwht = ncols <= 2048 && nrows <= 4096 &&
                               (((uintptr_t)src1_d & 15u) == 0u) && (src1_stride_tok % 4 == 0);

    if (can_fuse_fwht) {
        const size_t smem_q8_bytes = (size_t)(ncols / QK8_1) * sizeof(block_q8_1);
        if (n_expert_used >= 8 && ntokens >= 2) {
            constexpr int EPB = 8;
            const dim3 grid_m((nrows + PQ4_1_WARP_ROWS - 1) / PQ4_1_WARP_ROWS,
                              (int)((n_expert_used + EPB - 1) / EPB),
                              (int)ntokens);
            mul_mat_vec_pq4_1_dp4a_ffn_glu_moe<EPB><<<grid_m, block_dim, smem_q8_bytes, stream>>>(
                w_gate->data, w_up->data, src1_d, (float *)glu->data, ids_d,
                (int)ncols, (int)nrows, (int)n_expert_used,
                (int64_t)w_gate->nb[2], (int64_t)w_up->nb[2],
                stride_col_dst, stride_tok_dst, ids_stride, src1_stride_tok);
            return true;
        }
        if (n_expert_used >= 4) {
            constexpr int EPB = 4;
            const dim3 grid_m((nrows + PQ4_1_WARP_ROWS - 1) / PQ4_1_WARP_ROWS,
                              (int)((n_expert_used + EPB - 1) / EPB),
                              (int)ntokens);
            mul_mat_vec_pq4_1_dp4a_ffn_glu_moe<EPB><<<grid_m, block_dim, smem_q8_bytes, stream>>>(
                w_gate->data, w_up->data, src1_d, (float *)glu->data, ids_d,
                (int)ncols, (int)nrows, (int)n_expert_used,
                (int64_t)w_gate->nb[2], (int64_t)w_up->nb[2],
                stride_col_dst, stride_tok_dst, ids_stride, src1_stride_tok);
            return true;
        }
        const dim3 grid((nrows + PQ4_1_WARP_ROWS - 1) / PQ4_1_WARP_ROWS, (int)n_expert_used, (int)ntokens);
        mul_mat_vec_pq4_1_dp4a_ffn_glu<true, true><<<grid, block_dim, smem_q8_bytes, stream>>>(
            w_gate->data, w_up->data, src1_d, (float *)glu->data, ids_d,
            (int)ncols, (int)nrows, (int64_t)w_gate->nb[2], (int64_t)w_up->nb[2],
            stride_col_dst, stride_tok_dst, ids_stride, src1_stride_tok);
        return true;
    }

    const dim3 grid((nrows + PQ4_1_WARP_ROWS - 1) / PQ4_1_WARP_ROWS, (int)n_expert_used, (int)ntokens);

    const size_t q8_size_per_tok = ne0_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_tok * ntokens);
    quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                           ncols, src1_stride, src1_stride_tok, 0,
                           ne0_padded, 1, ntokens, 1, stream);

    const int64_t y_stride_tok_blocks = ne0_padded / QK8_1;
    mul_mat_vec_pq4_1_dp4a_ffn_glu<true, false><<<grid, block_dim, 0, stream>>>(
        w_gate->data, w_up->data, q8_buf.get(), (float *)glu->data, ids_d,
        (int)ncols, (int)nrows, (int64_t)w_gate->nb[2], (int64_t)w_up->nb[2],
        stride_col_dst, stride_tok_dst, ids_stride, y_stride_tok_blocks);
    return true;
}

bool ggml_cuda_mul_mat_id_pq4_1_wsum(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_down,
        const ggml_tensor * wsum) {
    if (!mm_down || !wsum)                                                    return false;
    if (mm_down->op != GGML_OP_MUL_MAT_ID || wsum->op != GGML_OP_DSV4_MOE_WSUM) return false;
    if (wsum->src[0] != mm_down || !wsum->src[1])                             return false;

    const ggml_tensor * src0    = mm_down->src[0];
    const ggml_tensor * src1    = mm_down->src[1];
    const ggml_tensor * ids     = mm_down->src[2];
    const ggml_tensor * weights = wsum->src[1];
    if (!src0 || !src1 || !ids || !weights)                                   return false;
    if (src0->type != GGML_TYPE_PQ4_1 || src1->type != GGML_TYPE_F32)         return false;
    if (weights->type != GGML_TYPE_F32 || wsum->type != GGML_TYPE_F32)        return false;
    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(wsum))            return false;

    const int64_t ntokens       = mm_down->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    if (ntokens < 1 || ntokens > 8)                                           return false;
    if (src1->ne[2] != ntokens || ids->ne[1] != ntokens)                      return false;
    if (src1->ne[1] != n_expert_used && src1->ne[1] != 1)                     return false;

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    if (ncols % 128 != 0)                                                     return false;
    if (wsum->ne[0] != nrows || wsum->ne[1] != ntokens)                       return false;

    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();
    const int64_t ne0_padded      = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const int64_t src1_stride     = src1->nb[1] / sizeof(float);
    const int64_t src1_stride_tok = src1->nb[2] / sizeof(float);
    const int64_t n_act_cols      = src1->ne[1];
    const int64_t ids_stride      = ids->nb[1] / sizeof(int32_t);
    const int64_t w_stride        = n_expert_used;
    const int64_t dst_stride_tok  = wsum->nb[1] / sizeof(float);
    const float * src1_d          = (const float *)src1->data;

    const dim3 grid((nrows + PQ4_1_BLOCK_ROWS - 1) / PQ4_1_BLOCK_ROWS, (int)ntokens);
    const dim3 block_dim(32, PQ4_1_WARP_ROWS);

    const size_t q8_size_per_row = ne0_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_row * n_act_cols * ntokens);
    quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                           ncols, src1_stride, src1_stride_tok, 0,
                           ne0_padded, n_act_cols, ntokens, 1, stream);

    const int64_t row_blocks          = ne0_padded / QK8_1;
    const int64_t y_stride_col_blocks = (n_act_cols > 1) ? row_blocks : 0;
    const int64_t y_stride_tok_blocks = n_act_cols * row_blocks;

    mul_mat_id_pq4_1_dp4a_wsum<<<grid, block_dim, 0, stream>>>(
        src0->data, q8_buf.get(), (const int32_t *)ids->data, (const float *)weights->data,
        (float *)wsum->data, (int)ncols, (int)nrows, (int)n_expert_used,
        (int64_t)src0->nb[2], ids_stride, w_stride, dst_stride_tok,
        y_stride_col_blocks, y_stride_tok_blocks);
    return true;
}

// Small pinned-host ring buffer so grouped MMA/WMMA tile uploads never stall the stream.
struct pq4_1_pinned_tile_ring {
    static constexpr int N_SLOTS = 8;
    pq4_1_wmma_tile_desc * ptr[N_SLOTS] = {};
    size_t cap[N_SLOTS] = {};
    cudaEvent_t ev[N_SLOTS] = {};
    int next_slot = 0;

    pq4_1_wmma_tile_desc * acquire(const size_t n, int & out_slot) {
        out_slot = next_slot;
        next_slot = (next_slot + 1) & (N_SLOTS - 1);
        if (ev[out_slot]) {
            CUDA_CHECK(cudaEventSynchronize(ev[out_slot]));
        } else {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev[out_slot], cudaEventDisableTiming));
        }
        if (cap[out_slot] < n) {
            if (ptr[out_slot]) {
                CUDA_CHECK(cudaFreeHost(ptr[out_slot]));
            }
            const size_t alloc_n = std::max<size_t>(n, 4096);
            CUDA_CHECK(cudaMallocHost(&ptr[out_slot], alloc_n * sizeof(pq4_1_wmma_tile_desc)));
            cap[out_slot] = alloc_n;
        }
        return ptr[out_slot];
    }

    ~pq4_1_pinned_tile_ring() {
        for (int i = 0; i < N_SLOTS; i++) {
            if (ev[i]) (void)cudaEventDestroy(ev[i]);
            if (ptr[i]) (void)cudaFreeHost(ptr[i]);
        }
    }
};

bool ggml_cuda_mul_mat_pq4_1_grouped(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const float * src1_sorted,
        float * dst_sorted,
        const int32_t * tokens_per_expert,
        const int64_t n_experts,
        const int64_t ne_sorted) {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (!src0 || src0->type != GGML_TYPE_PQ4_1 || ne_sorted <= 0) {
        return false;
    }
    const int64_t ncols = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    if (ncols % 128 != 0) {
        return false;
    }
#if defined(GGML_USE_HIP)
    if (!amd_wmma_available(cc) || getenv("GGML_PQ41_NO_WMMA") != nullptr) {
        return false;
    }
    const int64_t tile_m = WMMA_G_TILE_M;
    const int64_t tile_n = WMMA_G_TILE_N;
#else
    if (!turing_mma_available(cc) || getenv("GGML_PQ41_NO_WMMA") != nullptr) {
        return false;
    }
    const int64_t tile_m = MMA_G_TILE_M;
    const int64_t tile_n = MMA_G_TILE_N;
#endif

    cudaStream_t stream = ctx.stream();
    const int64_t f16_n = ncols * ne_sorted;
    ggml_cuda_pool_alloc<half> f16_buf(ctx.pool(id), f16_n);

    const int n_fwht_blocks = (int)((ncols / 128) * ne_sorted);
    pq4_1_fwht_128_strided_to_f16<<<(n_fwht_blocks + 3) / 4, 128, 0, stream>>>(
        src1_sorted, f16_buf.get(), (int)ncols, (int)ne_sorted, ncols, ncols);

    const int64_t n_m = (nrows + tile_m - 1) / tile_m;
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

    static thread_local pq4_1_pinned_tile_ring ring;
    int slot = 0;
    pq4_1_wmma_tile_desc * tiles_pinned = ring.acquire(n_tiles, slot);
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

    ggml_cuda_pool_alloc<pq4_1_wmma_tile_desc> tiles_dev(ctx.pool(id), n_tiles);
    CUDA_CHECK(cudaMemcpyAsync(tiles_dev.get(), tiles_pinned,
                               n_tiles * sizeof(pq4_1_wmma_tile_desc),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(ring.ev[slot], stream));

#if defined(GGML_USE_HIP)
    const size_t smem_size = (WMMA_G_TILE_M * (WMMA_G_TILE_K + WMMA_G_PAD) +
                              WMMA_G_TILE_N * (WMMA_G_TILE_K + WMMA_G_PAD)) * sizeof(half);
    mul_mat_tgemm_pq4_1_f16_wmma_grouped<<<(unsigned)n_tiles, dim3(32, WMMA_G_NWARPS), smem_size, stream>>>(
        src0->data, f16_buf.get(), dst_sorted, tiles_dev.get(),
        (int)ncols, (int)nrows, (int64_t)src0->nb[2], ncols, nrows);
#else
    const size_t smem_size = (MMA_G_TILE_M * (MMA_G_TILE_K + MMA_G_PAD) +
                              MMA_G_TILE_N * (MMA_G_TILE_K + MMA_G_PAD)) * sizeof(half);
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_1_f16_mma_grouped, smem_size);
    mul_mat_tgemm_pq4_1_f16_mma_grouped<<<(unsigned)n_tiles, dim3(32, MMA_G_NWARPS), smem_size, stream>>>(
        src0->data, f16_buf.get(), dst_sorted, tiles_dev.get(),
        (int)ncols, (int)nrows, (int64_t)src0->nb[2], ncols, nrows);
#endif
    return true;
}

// ============================================================================
// Zero-sync GPU-resident grouped-MoE PQ4_1 prefill path:
//   1. pq4_1_moe_group_and_tiles_kernel: groups (slot, tok) by expert, records
//      skipped/invalid pairs, and emits grouped MMA/WMMA tile descriptors on GPU.
//   2. pq4_1_gather_fwht_128_to_f16_kernel: fused gather from 3D src1 + warp-shuffle
//      FWHT-128 -> contiguous FP16 activations.
//   3. mul_mat_tgemm_pq4_1_f16_{mma,wmma}_grouped: single grouped Tensor-Core launch
//      bounded by d_n_tiles on GPU.
//   4. pq4_1_moe_scatter_y_f32_kernel: scatters sorted F32 outputs to dst and zeroes
//      skipped/invalid slots.
// Zero host synchronization, zero CPU sorting, zero H2D tile copies.
// ============================================================================
static __global__ void pq4_1_moe_group_and_tiles_kernel(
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
        pq4_1_wmma_tile_desc * __restrict__ tiles) {
    const int64_t n_pairs = n_used * n_tok;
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

    const int32_t n_m = (nrows + tile_m - 1) / tile_m;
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

static __global__ void pq4_1_gather_fwht_128_to_f16_kernel(
        const char * __restrict__ src1,
        half * __restrict__ dst_f16,
        const int ncols,
        const int64_t n_x,
        const int64_t n_experts,
        const size_t src1_nb1,
        const size_t src1_nb2,
        const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int blocks_per_tok = ncols >> 7;
    const int n_valid        = offsets[n_experts];
    const int gblk           = (int)blockIdx.x * 4 + warp_id;
    const int p              = gblk / blocks_per_tok;
    if (p >= n_valid) return;

    const int blk  = gblk - p * blocks_per_tok;
    const int elem = (blk << 7) + (lane << 2);

    const int32_t s   = sorted_s[p];
    const int32_t t   = sorted_t[p];
    const int64_t ix1 = (n_x == 1) ? 0 : ((int64_t)s % n_x);
    const float * src_p = (const float *)(src1 + (size_t)ix1 * src1_nb1 + (size_t)t * src1_nb2) + elem;

    float v0, v1, v2, v3;
    if (((uintptr_t)src_p & 15u) == 0u) {
        const float4 xi = *(const float4 *)src_p;
        v0 = xi.x; v1 = xi.y; v2 = xi.z; v3 = xi.w;
    } else {
        v0 = src_p[0]; v1 = src_p[1]; v2 = src_p[2]; v3 = src_p[3];
    }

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
    for (int s_step = 4; s_step < 128; s_step <<= 1) {
        const int delta = s_step >> 2;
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

    constexpr float fwht_norm = 0.08838834764831845f;
    half * dst_p = dst_f16 + (int64_t)p * ncols + elem;
    ((half2 *)dst_p)[0] = __floats2half2_rn(v0 * fwht_norm, v1 * fwht_norm);
    ((half2 *)dst_p)[1] = __floats2half2_rn(v2 * fwht_norm, v3 * fwht_norm);
}

static __global__ void pq4_1_moe_scatter_y_f32_kernel(
        const float * __restrict__ y_sorted,
        char * __restrict__ dst,
        const int64_t nrows,
        const int64_t n_experts,
        const size_t dst_nb1,
        const size_t dst_nb2,
        const int32_t * __restrict__ offsets,
        const int32_t * __restrict__ sorted_s,
        const int32_t * __restrict__ sorted_t,
        const int32_t * __restrict__ invalid_count,
        const int32_t * __restrict__ invalid_s,
        const int32_t * __restrict__ invalid_t) {
    const int64_t p = (int64_t)blockIdx.y;
    const int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p == 0 && r < nrows) {
        const int32_t n_inv = *invalid_count;
        for (int32_t i = 0; i < n_inv; ++i) {
            float * dst_inv = (float *)(dst + (size_t)invalid_s[i] * dst_nb1 + (size_t)invalid_t[i] * dst_nb2);
            dst_inv[r] = 0.0f;
        }
    }
    const int64_t n_valid = (int64_t)offsets[n_experts];
    if (p >= n_valid || r >= nrows) {
        return;
    }
    const int32_t s = sorted_s[p];
    const int32_t t = sorted_t[p];
    float * dst_p = (float *)(dst + (size_t)s * dst_nb1 + (size_t)t * dst_nb2);
    dst_p[r] = y_sorted[p * nrows + r];
}

bool ggml_cuda_mul_mat_id_pq4_1_grouped_gpu_supported(const ggml_tensor * dst, const int cc) {
    if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2]) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src0->type != GGML_TYPE_PQ4_1 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t ncols     = src0->ne[0];
    const int64_t n_experts = src0->ne[2];
    const int64_t n_used    = ids->ne[0];
    const int64_t n_tok     = dst->ne[2];
    const int64_t n_pairs   = n_used * n_tok;
    if ((ncols % PQ4_1_BLK) != 0 || n_experts <= 0 || n_pairs <= 0 || n_pairs > 65535) {
        return false;
    }
    if (src1->ne[2] != n_tok || ids->ne[1] != n_tok || src1->ne[1] <= 0 || (n_used % src1->ne[1]) != 0) {
        return false;
    }
#if defined(GGML_USE_HIP)
    return amd_wmma_available(cc) && getenv("GGML_PQ41_NO_WMMA") == nullptr;
#else
    return turing_mma_available(cc) && getenv("GGML_PQ41_NO_WMMA") == nullptr;
#endif
}

bool ggml_cuda_mul_mat_id_pq4_1_grouped_gpu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (!ggml_cuda_mul_mat_id_pq4_1_grouped_gpu_supported(dst, cc)) {
        return false;
    }

    const int64_t ncols     = src0->ne[0];
    const int64_t nrows     = src0->ne[1];
    const int64_t n_experts = src0->ne[2];
    const int64_t n_used    = ids->ne[0];
    const int64_t n_tok     = dst->ne[2];
    const int64_t n_x       = src1->ne[1];
    const int64_t n_pairs   = n_used * n_tok;

#if defined(GGML_USE_HIP)
    const int64_t tile_m = WMMA_G_TILE_M;
    const int64_t tile_n = WMMA_G_TILE_N;
#else
    const int64_t tile_m = MMA_G_TILE_M;
    const int64_t tile_n = MMA_G_TILE_N;
#endif
    const int64_t n_m         = (nrows + tile_m - 1) / tile_m;
    const int64_t k_max       = std::min<int64_t>(n_experts, n_pairs);
    const int64_t max_n_tiles = (k_max + (n_pairs - k_max) / tile_n) * n_m;

    cudaStream_t stream = ctx.stream();

    // Workspace: offsets[E+1] + cursor[E] + tile_offsets[E+1] + d_n_tiles[1] + invalid_count[1]
    //          + sorted_s[P] + sorted_t[P] + invalid_s[P] + invalid_t[P]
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

    ggml_cuda_pool_alloc<pq4_1_wmma_tile_desc> tiles_dev(ctx.pool(id), (size_t)std::max<int64_t>(1, max_n_tiles));
    ggml_cuda_pool_alloc<half>  f16_buf(ctx.pool(id), (size_t)(ncols * n_pairs));
    ggml_cuda_pool_alloc<float> y_sorted(ctx.pool(id), (size_t)(nrows * n_pairs));

    pq4_1_moe_group_and_tiles_kernel<<<1, 256, 0, stream>>>(
        (const char *)ids->data, n_used, n_tok, n_experts,
        ids->nb[0], ids->nb[1], (int32_t)nrows, (int32_t)tile_m, (int32_t)tile_n,
        d_offsets, d_cursor, d_tile_offsets, d_n_tiles, d_invalid_count,
        d_sorted_s, d_sorted_t, d_invalid_s, d_invalid_t, tiles_dev.get());

    const int n_fwht_blocks = (int)((ncols / 128) * n_pairs);
    pq4_1_gather_fwht_128_to_f16_kernel<<<(n_fwht_blocks + 3) / 4, 128, 0, stream>>>(
        (const char *)src1->data, f16_buf.get(), (int)ncols, n_x, n_experts,
        src1->nb[1], src1->nb[2], d_offsets, d_sorted_s, d_sorted_t);

#if defined(GGML_USE_HIP)
    const size_t smem_size = (WMMA_G_TILE_M * (WMMA_G_TILE_K + WMMA_G_PAD) +
                              WMMA_G_TILE_N * (WMMA_G_TILE_K + WMMA_G_PAD)) * sizeof(half);
    mul_mat_tgemm_pq4_1_f16_wmma_grouped<<<(unsigned)max_n_tiles, dim3(32, WMMA_G_NWARPS), smem_size, stream>>>(
        src0->data, f16_buf.get(), y_sorted.get(), tiles_dev.get(),
        (int)ncols, (int)nrows, (int64_t)src0->nb[2], ncols, nrows, d_n_tiles);
#else
    const size_t smem_size = (MMA_G_TILE_M * (MMA_G_TILE_K + MMA_G_PAD) +
                              MMA_G_TILE_N * (MMA_G_TILE_K + MMA_G_PAD)) * sizeof(half);
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_1_f16_mma_grouped, smem_size);
    mul_mat_tgemm_pq4_1_f16_mma_grouped<<<(unsigned)max_n_tiles, dim3(32, MMA_G_NWARPS), smem_size, stream>>>(
        src0->data, f16_buf.get(), y_sorted.get(), tiles_dev.get(),
        (int)ncols, (int)nrows, (int64_t)src0->nb[2], ncols, nrows, d_n_tiles);
#endif

    const dim3 grid_sc((unsigned)((nrows + 255) / 256), (unsigned)n_pairs);
    pq4_1_moe_scatter_y_f32_kernel<<<grid_sc, 256, 0, stream>>>(
        y_sorted.get(), (char *)dst->data, nrows, n_experts,
        dst->nb[1], dst->nb[2],
        d_offsets, d_sorted_s, d_sorted_t,
        d_invalid_count, d_invalid_s, d_invalid_t);

    return true;
}

// ============================================================================
// Fused Qwen4Exp HC down (PQ4_1) + SCALE + SILU (+ optional HC inject PQ4_1)
// High-occupancy split-K (4 warps per output row), reusing each PQ4_1 weight
// across all NT tokens (1..8).
// ============================================================================
template <int NT>
static __global__ void k_q4x_hc_down_silu_inject_pq4_1(
        const void * __restrict__ w_down,
        const void * __restrict__ w_inj,
        const void * __restrict__ vy_q8,
        float      * __restrict__ lo_dst,
        float      * __restrict__ inj_dst,
        const int ncols,
        const int n_down,
        const int n_inj,
        const float scale,
        const int64_t y_stride_tok_blocks) {
    const int flat_row = (int)blockIdx.x;
    const bool is_inj  = flat_row >= n_down;
    const int row      = is_inj ? (flat_row - n_down) : flat_row;
    if (is_inj && row >= n_inj) return;

    const int lane     = threadIdx.x;
    const int warp_id  = threadIdx.y;
    const int n_blocks = ncols / PQ4_1_BLK;
    const block_pq4_1 * x_row = (const block_pq4_1 *)(is_inj ? w_inj : w_down) + (int64_t)row * n_blocks;
    const block_q8_1  * y_q8  = (const block_q8_1 *)vy_q8;

    const int s        = lane & 7;
    const int byte_off = s << 3;
    const int g_lo     = s >> 2;
    const int g_hi     = g_lo + 2;
    const int q8_w     = (s & 3) << 1;

    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) sum[t] = 0.0f;

    for (int ib = warp_id * 4 + (lane >> 3); ib < n_blocks; ib += 16) {
        const block_pq4_1 * blk = x_row + ib;
        const float dr = __half2float(blk->dr);
        uint32_t qs0, qs1;
        pq4_1_load_u32x2(blk->qs, byte_off, qs0, qs1);

        const int w_lo0 = pq4_1_sub8_i8x4(qs0 & 0x0F0F0F0Fu);
        const int w_lo1 = pq4_1_sub8_i8x4(qs1 & 0x0F0F0F0Fu);
        const int w_hi0 = pq4_1_sub8_i8x4((qs0 >> 4) & 0x0F0F0F0Fu);
        const int w_hi1 = pq4_1_sub8_i8x4((qs1 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const block_q8_1 * yt     = y_q8 + (int64_t)t * y_stride_tok_blocks;
            const block_q8_1 * bq8_lo = yt + ib * 4 + g_lo;
            const block_q8_1 * bq8_hi = yt + ib * 4 + g_hi;
            const float d_lo = __low2float(bq8_lo->ds);
            const float d_hi = __low2float(bq8_hi->ds);
            const int * q8_lo_p = (const int *)bq8_lo->qs;
            const int * q8_hi_p = (const int *)bq8_hi->qs;

            int32_t ilo = ggml_cuda_dp4a(w_lo0, q8_lo_p[q8_w + 0], 0);
            ilo         = ggml_cuda_dp4a(w_lo1, q8_lo_p[q8_w + 1], ilo);
            int32_t ihi = ggml_cuda_dp4a(w_hi0, q8_hi_p[q8_w + 0], 0);
            ihi         = ggml_cuda_dp4a(w_hi1, q8_hi_p[q8_w + 1], ihi);
            sum[t] += dr * (d_lo * (float)ilo + d_hi * (float)ihi);
        }
    }

    __shared__ float smem[PQ4_1_WARP_ROWS][NT];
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
        for (int w = 0; w < PQ4_1_WARP_ROWS; w++) v += smem[w][lane];
        if (is_inj) {
            inj_dst[(int64_t)lane * n_inj + row] = v;
        } else {
            v *= scale;
            lo_dst[(int64_t)lane * n_down + row] = v / (1.0f + expf(-v));
        }
    }
}

bool ggml_cuda_op_q4x_hc_down_silu_inject_pq4_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w_down,
        const ggml_tensor         * xn,
        const float                 scale,
        ggml_tensor               * lo_dst,
        const ggml_tensor         * w_inject,
        ggml_tensor               * inj_dst) {
    if (!w_down || !xn || !lo_dst)                                       return false;
    if (w_down->type != GGML_TYPE_PQ4_1 || xn->type != GGML_TYPE_F32 ||
        lo_dst->type != GGML_TYPE_F32)                                   return false;
    if (!ggml_is_contiguous(w_down) || !ggml_is_contiguous(xn) ||
        !ggml_is_contiguous(lo_dst))                                     return false;

    const int64_t K      = w_down->ne[0];
    const int64_t n_down = w_down->ne[1];
    const int64_t nt     = xn->ne[1];
    if ((K % PQ4_1_BLK) != 0 || nt < 1 || nt > 8 || n_down <= 0)         return false;
    if (w_down->ne[2] != 1 || w_down->ne[3] != 1 || xn->ne[0] != K ||
        xn->ne[2] != 1 || xn->ne[3] != 1 ||
        lo_dst->ne[0] != n_down || lo_dst->ne[1] != nt ||
        lo_dst->ne[2] != 1 || lo_dst->ne[3] != 1)                        return false;

    int64_t n_inj = 0;
    const void * w_inj_ptr = nullptr;
    float * inj_ptr = nullptr;
    if (w_inject || inj_dst) {
        if (!w_inject || !inj_dst)                                       return false;
        if (w_inject->type != GGML_TYPE_PQ4_1 || inj_dst->type != GGML_TYPE_F32) return false;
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
    const int64_t ne0_padded = GGML_PAD(K, MATRIX_ROW_PADDING);
    const size_t q8_size_per_tok = ne0_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_tok * nt);
    quantize_row_q8_1_cuda((const float *)xn->data, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                           K, K, 0, 0, ne0_padded, nt, 1, 1, stream);

    const int64_t y_stride_blocks = ne0_padded / QK8_1;
    const unsigned grid = (unsigned)(n_down + n_inj);
    const dim3 block_dim(32, PQ4_1_WARP_ROWS);
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        k_q4x_hc_down_silu_inject_pq4_1<NT><<<grid, block_dim, 0, stream>>>(
            w_down->data, w_inj_ptr, q8_buf.get(),
            (float *)lo_dst->data, inj_ptr,
            (int)K, (int)n_down, (int)n_inj, scale, y_stride_blocks);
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

// ============================================================================
// Fused Qwen4Exp HC up (PQ4_1) + SIGMOID + MUL(xn, gate) + RESHAPE + DSV4_MOE_WSUM
// Eliminates the 8192-float intermediate buffer and k_q4x_hc_gate_mean_vec4 kernel,
// and fuses in-block FWHT->LDS Q8_1 when K <= 512 and dst does not overlap lo.
// For the common Qwen4 shape (K=256 -> n_blocks=2), each warp handles 2 consecutive
// elements (e0, e0+1) across its two 16-lane halves so all 32 lanes stay active and
// every stream load is a single coalesced 264-byte burst.
// ============================================================================
template <int NT, bool FUSED_FWHT>
static __global__ void k_q4x_hc_up_gate_mean_pq4_1(
        const void  * __restrict__ w_up,
        const void  * __restrict__ vy,
        const float * __restrict__ xn,
        const float * __restrict__ w_mean,
        float       * __restrict__ dst,
        const int ncols,
        const int n_embd,
        const int hc,
        const int64_t y_stride_tok_blocks) {
    const int lane     = threadIdx.x;
    const int n_blocks = ncols / PQ4_1_BLK;

    extern __shared__ char smem_raw[];
    const block_q8_1 * y_q8 = nullptr;
    int64_t y_stride = y_stride_tok_blocks;

    if constexpr (FUSED_FWHT) {
        block_q8_1 * smem_q8 = (block_q8_1 *)smem_raw;
        const int total_fwht = NT * n_blocks;
        for (int idx = threadIdx.y; idx < total_fwht; idx += PQ4_1_WARP_ROWS) {
            const int t  = idx / n_blocks;
            const int ib = idx % n_blocks;
            const float * src_row = ((const float *)vy) + (int64_t)t * ncols;
            const float4 xi = ((const float4 *)(src_row + ib * PQ4_1_BLK))[lane];
            float v0 = xi.x, v1 = xi.y, v2 = xi.z, v3 = xi.w;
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
            constexpr float fwht_norm = 0.08838834764831845f;
            v0 *= fwht_norm; v1 *= fwht_norm; v2 *= fwht_norm; v3 *= fwht_norm;
            const int g   = lane >> 3;
            const int iqs = (lane & 7) << 2;
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, offset));
            }
            const float d  = amax / 127.0f;
            const float id = d ? 1.0f / d : 0.0f;
            const uint32_t q0 = (uint8_t)(int8_t)rintf(v0 * id);
            const uint32_t q1 = (uint8_t)(int8_t)rintf(v1 * id);
            const uint32_t q2 = (uint8_t)(int8_t)rintf(v2 * id);
            const uint32_t q3 = (uint8_t)(int8_t)rintf(v3 * id);
            block_q8_1 * dst_blk = smem_q8 + idx * 4 + g;
            ((uint32_t *)dst_blk->qs)[lane & 7] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (iqs == 0) {
                dst_blk->ds = make_half2(d, 0.0f);
            }
        }
        __syncthreads();
        y_q8     = smem_q8;
        y_stride = n_blocks * 4;
    } else {
        y_q8 = (const block_q8_1 *)vy;
    }

    const int e0 = ((int)blockIdx.x * PQ4_1_WARP_ROWS + (int)threadIdx.y) * 2;
    if (e0 >= n_embd) return;

    const block_pq4_1 * w_base = (const block_pq4_1 *)w_up;
    const int s        = lane & 7;
    const int byte_off = s << 3;
    const int g_lo     = s >> 2;
    const int g_hi     = g_lo + 2;
    const int q8_w     = (s & 3) << 1;

    if (n_blocks == 2) {
        const int half_id = lane >> 4;
        const int e_my    = e0 + half_id;
        if (e_my >= n_embd) return;
        const int ib = (lane >> 3) & 1;

        if constexpr (NT == 1) {
            if (hc == 4) {
                const block_q8_1 * bq8_lo = y_q8 + ib * 4 + g_lo;
                const block_q8_1 * bq8_hi = y_q8 + ib * 4 + g_hi;
                const float d_lo = __low2float(bq8_lo->ds);
                const float d_hi = __low2float(bq8_hi->ds);
                const int * q8_lo_p = (const int *)bq8_lo->qs;
                const int * q8_hi_p = (const int *)bq8_hi->qs;
                const int q8_lo0 = q8_lo_p[q8_w + 0];
                const int q8_lo1 = q8_lo_p[q8_w + 1];
                const int q8_hi0 = q8_hi_p[q8_w + 0];
                const int q8_hi1 = q8_hi_p[q8_w + 1];

                const block_pq4_1 * blk0 = w_base + (int64_t)(0 * n_embd + e_my) * 2 + ib;
                const block_pq4_1 * blk1 = w_base + (int64_t)(1 * n_embd + e_my) * 2 + ib;
                const block_pq4_1 * blk2 = w_base + (int64_t)(2 * n_embd + e_my) * 2 + ib;
                const block_pq4_1 * blk3 = w_base + (int64_t)(3 * n_embd + e_my) * 2 + ib;

                const float dr0 = __half2float(blk0->dr);
                const float dr1 = __half2float(blk1->dr);
                const float dr2 = __half2float(blk2->dr);
                const float dr3 = __half2float(blk3->dr);
                uint32_t a0, a1, b0, b1, c0, c1, d0, d1;
                pq4_1_load_u32x2(blk0->qs, byte_off, a0, a1);
                pq4_1_load_u32x2(blk1->qs, byte_off, b0, b1);
                pq4_1_load_u32x2(blk2->qs, byte_off, c0, c1);
                pq4_1_load_u32x2(blk3->qs, byte_off, d0, d1);

                auto dot_one = [&](uint32_t q0, uint32_t q1, float dr) -> float {
                    int32_t ilo = ggml_cuda_dp4a(pq4_1_sub8_i8x4(q0 & 0x0F0F0F0Fu), q8_lo0, 0);
                    ilo         = ggml_cuda_dp4a(pq4_1_sub8_i8x4(q1 & 0x0F0F0F0Fu), q8_lo1, ilo);
                    int32_t ihi = ggml_cuda_dp4a(pq4_1_sub8_i8x4((q0 >> 4) & 0x0F0F0F0Fu), q8_hi0, 0);
                    ihi         = ggml_cuda_dp4a(pq4_1_sub8_i8x4((q1 >> 4) & 0x0F0F0F0Fu), q8_hi1, ihi);
                    return dr * (d_lo * (float)ilo + d_hi * (float)ihi);
                };

                float dot0 = dot_one(a0, a1, dr0);
                float dot1 = dot_one(b0, b1, dr1);
                float dot2 = dot_one(c0, c1, dr2);
                float dot3 = dot_one(d0, d1, dr3);

                #pragma unroll
                for (int offset = 8; offset > 0; offset >>= 1) {
                    dot0 += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, dot0, offset);
                    dot1 += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, dot1, offset);
                    dot2 += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, dot2, offset);
                    dot3 += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, dot3, offset);
                }

                if ((lane & 15) == 0) {
                    const float g0 = 1.0f / (1.0f + expf(-dot0));
                    const float g1 = 1.0f / (1.0f + expf(-dot1));
                    const float g2 = 1.0f / (1.0f + expf(-dot2));
                    const float g3 = 1.0f / (1.0f + expf(-dot3));
                    const float * xt = xn + e_my;
                    dst[e_my] = w_mean[0] * (xt[0 * n_embd] * g0) + w_mean[1] * (xt[1 * n_embd] * g1)
                              + w_mean[2] * (xt[2 * n_embd] * g2) + w_mean[3] * (xt[3 * n_embd] * g3);
                }
                return;
            }
        }

        float acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; t++) acc[t] = 0.0f;

        for (int c = 0; c < hc; c++) {
            const block_pq4_1 * blk = w_base + (int64_t)(c * n_embd + e_my) * 2 + ib;
            const float dr = __half2float(blk->dr);
            uint32_t qs0, qs1;
            pq4_1_load_u32x2(blk->qs, byte_off, qs0, qs1);

            const int w_lo0 = pq4_1_sub8_i8x4(qs0 & 0x0F0F0F0Fu);
            const int w_lo1 = pq4_1_sub8_i8x4(qs1 & 0x0F0F0F0Fu);
            const int w_hi0 = pq4_1_sub8_i8x4((qs0 >> 4) & 0x0F0F0F0Fu);
            const int w_hi1 = pq4_1_sub8_i8x4((qs1 >> 4) & 0x0F0F0F0Fu);

            #pragma unroll
            for (int t = 0; t < NT; t++) {
                const block_q8_1 * yt     = y_q8 + (int64_t)t * y_stride;
                const block_q8_1 * bq8_lo = yt + ib * 4 + g_lo;
                const block_q8_1 * bq8_hi = yt + ib * 4 + g_hi;
                const float d_lo = __low2float(bq8_lo->ds);
                const float d_hi = __low2float(bq8_hi->ds);
                const int * q8_lo_p = (const int *)bq8_lo->qs;
                const int * q8_hi_p = (const int *)bq8_hi->qs;

                int32_t ilo = ggml_cuda_dp4a(w_lo0, q8_lo_p[q8_w + 0], 0);
                ilo         = ggml_cuda_dp4a(w_lo1, q8_lo_p[q8_w + 1], ilo);
                int32_t ihi = ggml_cuda_dp4a(w_hi0, q8_hi_p[q8_w + 0], 0);
                ihi         = ggml_cuda_dp4a(w_hi1, q8_hi_p[q8_w + 1], ihi);
                float dot = dr * (d_lo * (float)ilo + d_hi * (float)ihi);

                #pragma unroll
                for (int offset = 8; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, dot, offset);
                }
                if ((lane & 15) == 0) {
                    const float g  = 1.0f / (1.0f + expf(-dot));
                    const float wc = w_mean[(int64_t)t * hc + c];
                    const float xv = xn[((int64_t)t * hc + c) * n_embd + e_my];
                    acc[t] += wc * (xv * g);
                }
            }
        }
        if ((lane & 15) == 0) {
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
            const block_pq4_1 * x_row = w_base + (int64_t)(c * n_embd + e) * n_blocks;
            float dot[NT];
            #pragma unroll
            for (int t = 0; t < NT; t++) dot[t] = 0.0f;

            for (int ib = lane >> 3; ib < n_blocks; ib += 4) {
                const block_pq4_1 * blk = x_row + ib;
                const float dr = __half2float(blk->dr);
                uint32_t qs0, qs1;
                pq4_1_load_u32x2(blk->qs, byte_off, qs0, qs1);

                const int w_lo0 = pq4_1_sub8_i8x4(qs0 & 0x0F0F0F0Fu);
                const int w_lo1 = pq4_1_sub8_i8x4(qs1 & 0x0F0F0F0Fu);
                const int w_hi0 = pq4_1_sub8_i8x4((qs0 >> 4) & 0x0F0F0F0Fu);
                const int w_hi1 = pq4_1_sub8_i8x4((qs1 >> 4) & 0x0F0F0F0Fu);

                #pragma unroll
                for (int t = 0; t < NT; t++) {
                    const block_q8_1 * yt     = y_q8 + (int64_t)t * y_stride;
                    const block_q8_1 * bq8_lo = yt + ib * 4 + g_lo;
                    const block_q8_1 * bq8_hi = yt + ib * 4 + g_hi;
                    const float d_lo = __low2float(bq8_lo->ds);
                    const float d_hi = __low2float(bq8_hi->ds);
                    const int * q8_lo_p = (const int *)bq8_lo->qs;
                    const int * q8_hi_p = (const int *)bq8_hi->qs;

                    int32_t ilo = ggml_cuda_dp4a(w_lo0, q8_lo_p[q8_w + 0], 0);
                    ilo         = ggml_cuda_dp4a(w_lo1, q8_lo_p[q8_w + 1], ilo);
                    int32_t ihi = ggml_cuda_dp4a(w_hi0, q8_hi_p[q8_w + 0], 0);
                    ihi         = ggml_cuda_dp4a(w_hi1, q8_hi_p[q8_w + 1], ihi);
                    dot[t] += dr * (d_lo * (float)ilo + d_hi * (float)ihi);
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

bool ggml_cuda_op_q4x_hc_up_gate_mean_pq4_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w_up,
        const ggml_tensor         * lo,
        const ggml_tensor         * xn,
        const ggml_tensor         * w_mean,
        ggml_tensor               * dst) {
    if (!w_up || !lo || !xn || !w_mean || !dst)                          return false;
    if (w_up->type != GGML_TYPE_PQ4_1 || lo->type != GGML_TYPE_F32 ||
        xn->type != GGML_TYPE_F32 || w_mean->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32)                                      return false;
    if (!ggml_is_contiguous(w_up) || !ggml_is_contiguous(lo) ||
        !ggml_is_contiguous(xn) || !ggml_is_contiguous(w_mean) ||
        !ggml_is_contiguous(dst))                                        return false;

    const int64_t K      = w_up->ne[0];
    const int64_t n_embd = dst->ne[0];
    const int64_t nt     = dst->ne[1];
    const int64_t hc     = w_mean->ne[1];
    if ((K % PQ4_1_BLK) != 0 || nt < 1 || nt > 8 || hc < 1 || hc > 8 || n_embd <= 0) return false;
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
    const unsigned grid = (unsigned)((n_embd + PQ4_1_BLOCK_ROWS - 1) / PQ4_1_BLOCK_ROWS);
    const dim3 block_dim(32, PQ4_1_WARP_ROWS);

    const bool can_fuse_fwht = K <= 512 && !overlaps(dst, lo) &&
                               (((uintptr_t)lo->data & 15u) == 0u);
    if (can_fuse_fwht) {
        const size_t smem_bytes = (size_t)nt * (size_t)(K / QK8_1) * sizeof(block_q8_1);
        auto launch_f = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            k_q4x_hc_up_gate_mean_pq4_1<NT, true><<<grid, block_dim, smem_bytes, stream>>>(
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
    const int64_t ne0_padded = GGML_PAD(K, MATRIX_ROW_PADDING);
    const size_t q8_size_per_tok = ne0_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_tok * nt);
    quantize_row_q8_1_cuda((const float *)lo->data, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                           K, K, 0, 0, ne0_padded, nt, 1, 1, stream);

    const int64_t y_stride_blocks = ne0_padded / QK8_1;
    auto launch = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        k_q4x_hc_up_gate_mean_pq4_1<NT, false><<<grid, block_dim, 0, stream>>>(
            w_up->data, q8_buf.get(), (const float *)xn->data, (const float *)w_mean->data,
            (float *)dst->data, (int)K, (int)n_embd, (int)hc, y_stride_blocks);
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
