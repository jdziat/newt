#include "common.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "quantize.cuh"

// PQ5_0 dp4a matmul-vec kernel. INT8 weights stored directly — zero unpack cost.
// Activation: FWHT-rotated (graph) → Q8_1 quantized → dp4a with PQ5_0 weights.
// One warp per row, 16 rows per CUDA block.

#define PQ5_BLK       128
#define PQ5_WARP_ROWS 16

static __global__ void mul_mat_vec_pq5_0_dp4a(
        const void * __restrict__ vx,
        const void * __restrict__ vy_q8,
        float * __restrict__ dst,
        const int ncols, const int nrows) {

    const int row = blockIdx.x * PQ5_WARP_ROWS + threadIdx.y;
    if (row >= nrows) return;

    const int lane = threadIdx.x; // 0..31
    const int n_pq5_blocks = ncols / PQ5_BLK;
    const block_pq5_0 * x_row = (const block_pq5_0 *)vx + row * n_pq5_blocks;
    const block_q8_1 * y_q8 = (const block_q8_1 *)vy_q8;

    int sumi = 0;
    float sumf = 0.0f;

    for (int ipq = 0; ipq < n_pq5_blocks; ipq++) {
        const block_pq5_0 * blk = x_row + ipq;
        const float dr = __half2float(blk->d) * __half2float(blk->r);

        // 4 Q8_1 sub-blocks per PQ5_0 block, distributed across 32 lanes:
        // lanes 0-7: Q8_1 block 0 (elements 0-31)
        // lanes 8-15: Q8_1 block 1 (elements 32-63)
        // lanes 16-23: Q8_1 block 2 (elements 64-95)
        // lanes 24-31: Q8_1 block 3 (elements 96-127)
        const int iq8     = lane / 8;          // 0-3
        const int lane_q8 = lane % 8;          // 0-7 within sub-block
        const int q8_idx  = ipq * 4 + iq8;
        const block_q8_1 * bq8 = y_q8 + q8_idx;
        const float d_q8 = __low2float(bq8->ds);

        // Load 4 INT8 weight values as one int32 (zero unpack cost!)
        const int elem_base = iq8 * 32 + lane_q8 * 4;
        const int w4 = ((const int *)blk->qs)[elem_base / 4];

        // Load 4 Q8_1 activation values as one int32
        const int q4 = ((const int *)bq8->qs)[lane_q8];

        // dp4a: 4 INT8×INT8 products in one instruction
        const int dp = ggml_cuda_dp4a(w4, q4, 0);

        sumf += dr * d_q8 * (float)dp;
    }

    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumf += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sumf, offset);
    }

    if (lane == 0) {
        dst[row] = sumf;
    }
}

void ggml_cuda_mul_mat_vec_pq5_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {

    GGML_ASSERT(src0->type == GGML_TYPE_PQ5_0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    GGML_ASSERT(ncols % PQ5_BLK == 0);

    const void  * src0_d = src0->data;
    const float * src1_d = (const float *)src1->data;
    float       * dst_d  = (float *)dst->data;
    cudaStream_t  stream = ctx.stream();
    const int id = ggml_cuda_get_device();

    // Quantize FWHT-rotated activation to Q8_1
    const int64_t ne0_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const size_t q8_size = ne0_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size);

    quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ5_0,
                           ncols, ncols, 0, 0, ne0_padded, 1, 1, 1, stream);

    // Launch dp4a kernel: 32 threads (1 warp) × 16 warps per block
    const dim3 grid((nrows + PQ5_WARP_ROWS - 1) / PQ5_WARP_ROWS);
    const dim3 block(32, PQ5_WARP_ROWS);

    mul_mat_vec_pq5_0_dp4a<<<grid, block, 0, stream>>>(
        src0_d, q8_buf.get(), dst_d, (int)ncols, (int)nrows);
}
