#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols) {
    const int64_t row = blockIdx.x;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    const float * rowx = x + row * ncols;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
                const int   col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

static __global__ void argmax_f32_stage1(
        const float * __restrict__ x,
        float       * __restrict__ part_val,
        int32_t     * __restrict__ part_idx,
        const int64_t              ncols) {
    constexpr int BLOCK = 256;
    constexpr int N_WARPS = BLOCK / WARP_SIZE;
    const int tid     = (int) threadIdx.x;
    const int lane_id = tid & (WARP_SIZE - 1);
    const int warp_id = tid / WARP_SIZE;

    float maxval = -FLT_MAX;
    int   argmax = -1;
    const int64_t stride = (int64_t) gridDim.x * BLOCK;
    for (int64_t col = (int64_t) blockIdx.x * BLOCK + tid; col < ncols; col += stride) {
        const float val = x[col];
        if (val > maxval || (val == maxval && (argmax < 0 || (int) col < argmax))) {
            maxval = val;
            argmax = (int) col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFFu, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFFu, argmax, offset, WARP_SIZE);
        if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }

    __shared__ float shared_maxval[N_WARPS];
    __shared__ int   shared_argmax[N_WARPS];
    if (lane_id == 0) {
        shared_maxval[warp_id] = maxval;
        shared_argmax[warp_id] = argmax;
    }
    __syncthreads();

    if (warp_id == 0) {
        maxval = (lane_id < N_WARPS) ? shared_maxval[lane_id] : -FLT_MAX;
        argmax = (lane_id < N_WARPS) ? shared_argmax[lane_id] : -1;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float val = __shfl_xor_sync(0xFFFFFFFFu, maxval, offset, WARP_SIZE);
            const int   col = __shfl_xor_sync(0xFFFFFFFFu, argmax, offset, WARP_SIZE);
            if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
                maxval = val;
                argmax = col;
            }
        }
        if (lane_id == 0) {
            part_val[blockIdx.x] = maxval;
            part_idx[blockIdx.x] = argmax;
        }
    }
}

static __global__ void argmax_f32_stage2(
        const float   * __restrict__ part_val,
        const int32_t * __restrict__ part_idx,
        int32_t       * __restrict__ dst,
        const int                    n_parts) {
    constexpr int BLOCK = 256;
    constexpr int N_WARPS = BLOCK / WARP_SIZE;
    const int tid     = (int) threadIdx.x;
    const int lane_id = tid & (WARP_SIZE - 1);
    const int warp_id = tid / WARP_SIZE;

    float maxval = (tid < n_parts) ? part_val[tid] : -FLT_MAX;
    int   argmax = (tid < n_parts) ? part_idx[tid] : -1;

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(0xFFFFFFFFu, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(0xFFFFFFFFu, argmax, offset, WARP_SIZE);
        if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }

    __shared__ float shared_maxval[N_WARPS];
    __shared__ int   shared_argmax[N_WARPS];
    if (lane_id == 0) {
        shared_maxval[warp_id] = maxval;
        shared_argmax[warp_id] = argmax;
    }
    __syncthreads();

    if (warp_id == 0) {
        maxval = (lane_id < N_WARPS) ? shared_maxval[lane_id] : -FLT_MAX;
        argmax = (lane_id < N_WARPS) ? shared_argmax[lane_id] : -1;
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float val = __shfl_xor_sync(0xFFFFFFFFu, maxval, offset, WARP_SIZE);
            const int   col = __shfl_xor_sync(0xFFFFFFFFu, argmax, offset, WARP_SIZE);
            if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
                maxval = val;
                argmax = col;
            }
        }
        if (lane_id == 0) {
            dst[0] = argmax;
        }
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    if (nrows == 1 && ne00 >= 32768) {
        constexpr int N_PARTS = 256;
        ggml_cuda_pool_alloc<float>   part_val(ctx.pool(), N_PARTS);
        ggml_cuda_pool_alloc<int32_t> part_idx(ctx.pool(), N_PARTS);
        argmax_f32_stage1<<<N_PARTS, 256, 0, stream>>>(src0_d, part_val.get(), part_idx.get(), ne00);
        argmax_f32_stage2<<<1, 256, 0, stream>>>(part_val.get(), part_idx.get(), dst_d, N_PARTS);
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
}
