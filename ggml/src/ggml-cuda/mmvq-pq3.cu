#include "common.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "quantize.cuh"
#include "fwht.cuh"

// PQ3_0 dp4a generation kernel. NO graph FWHT — rotation done inline via raw call.
// Pipeline: FWHT(activation) → Q8_1 quantize → dp4a with rotated PQ3_0 weights.

#define PQ3_BLK 128
#define PQ3_VEC_ROWS 16

__device__ static int pq3_qs_to_int8[256];
__device__ static int pq3_qh_spread[16];

static __global__ void pq3_init_tables() {
    const int tid = threadIdx.x;
    if (tid < 256) {
        const int a = (tid >> 0) & 3, b = (tid >> 2) & 3, c = (tid >> 4) & 3, d = (tid >> 6) & 3;
        pq3_qs_to_int8[tid] = ((2*a - 7) & 0xFF) | (((2*b - 7) & 0xFF) << 8) |
                               (((2*c - 7) & 0xFF) << 16) | (((2*d - 7) & 0xFF) << 24);
    }
    if (tid < 16) {
        pq3_qh_spread[tid] = ((tid & 1) ? 0x08 : 0) | ((tid & 2) ? 0x0800 : 0) |
                              ((tid & 4) ? 0x080000 : 0) | ((tid & 8) ? 0x08000000 : 0);
    }
}
static bool pq3_tables_initialized = false;

static __device__ __forceinline__ int pq3_unpack4(const block_pq3_0 * blk, int elem_base) {
    const uint8_t qs_byte = blk->qs[elem_base / 4];
    const int qh_nibble = (blk->qh[elem_base / 8] >> (elem_base % 8)) & 0xF;
    const unsigned int a = (unsigned int)pq3_qs_to_int8[qs_byte];
    const unsigned int b = (unsigned int)pq3_qh_spread[qh_nibble];
#if !defined(GGML_USE_HIP)
    return (int)__vadd4(a, b);
#else
    return (int)(((a & 0xFF) + (b & 0xFF)) | ((((a >> 8) & 0xFF) + ((b >> 8) & 0xFF)) << 8) |
                 ((((a >> 16) & 0xFF) + ((b >> 16) & 0xFF)) << 16) |
                 ((((a >> 24) & 0xFF) + ((b >> 24) & 0xFF)) << 24));
#endif
}

// dp4a kernel: PQ3_0 weights (rotated) × Q8_1 activation (FWHT-rotated)
static __global__ void mul_mat_vec_pq3_0_q8(
        const void * __restrict__ vx, const void * __restrict__ vy_q8,
        float * __restrict__ dst, const int ncols, const int nrows) {

    const int row = blockIdx.x * PQ3_VEC_ROWS + threadIdx.y;
    if (row >= nrows) return;

    const int lane = threadIdx.x;
    const int n_pq3 = ncols / PQ3_BLK;
    const block_pq3_0 * x_row = (const block_pq3_0 *)vx + row * n_pq3;
    const block_q8_1 * y_q8 = (const block_q8_1 *)vy_q8;
    const int iq8 = lane / 8, lane_q8 = lane % 8;
    float sumf = 0.0f;

    for (int ipq = 0; ipq < n_pq3; ipq++) {
        const block_pq3_0 * blk = x_row + ipq;
        const float dr = __half2float(blk->d) * __half2float(blk->r) * 0.5f;
        const block_q8_1 * bq8 = y_q8 + ipq * 4 + iq8;
        const int w4 = pq3_unpack4(blk, iq8 * 32 + lane_q8 * 4);
        const int q4 = ((const int *)bq8->qs)[lane_q8];
        sumf += dr * __low2float(bq8->ds) * (float)ggml_cuda_dp4a(w4, q4, 0);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sumf += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sumf, offset);
    if (lane == 0) dst[row] = sumf;
}

void ggml_cuda_mul_mat_vec_pq3_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {

    GGML_ASSERT(src0->type == GGML_TYPE_PQ3_0);

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    GGML_ASSERT(ncols % PQ3_BLK == 0);

    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();

    if (!pq3_tables_initialized) {
        pq3_init_tables<<<1, 256, 0, stream>>>();
        pq3_tables_initialized = true;
    }

    const int64_t ne0_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);

    // Step 1: copy activation and apply FWHT in-place (one kernel launch, not a graph node)
    ggml_cuda_pool_alloc<float> fwht_buf(ctx.pool(id), ne0_padded);
    cudaMemcpyAsync(fwht_buf.get(), src1->data, ncols * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    ggml_cuda_fwht_raw(fwht_buf.get(), ncols, PQ3_BLK, stream);

    // Step 2: quantize FWHT'd activation to Q8_1
    const size_t q8_size = ne0_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size);
    quantize_row_q8_1_cuda(fwht_buf.get(), nullptr, q8_buf.get(), GGML_TYPE_PQ3_0,
                           ncols, ncols, 0, 0, ne0_padded, 1, 1, 1, stream);

    // Step 3: dp4a matmul
    const dim3 grid((nrows + PQ3_VEC_ROWS - 1) / PQ3_VEC_ROWS);
    const dim3 block(32, PQ3_VEC_ROWS);
    mul_mat_vec_pq3_0_q8<<<grid, block, 0, stream>>>(
        src0->data, q8_buf.get(), (float *)dst->data, (int)ncols, (int)nrows);
}
