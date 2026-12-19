#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(
        const float * __restrict__ x, int32_t * __restrict__ dst,
        const int32_t ncols, const int64_t s00, const int64_t s01) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * s01;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col * s00];
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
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
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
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
        float       * __restrict__ partial_val,
        int32_t     * __restrict__ partial_idx,
        const int64_t ncols,
        const int64_t s00,
        const int64_t s01,
        const int32_t n_chunks) {
    const int64_t row   = blockIdx.y;
    const int32_t chunk = blockIdx.x;
    const int64_t chunk_size = (ncols + n_chunks - 1) / n_chunks;
    const int64_t c0 = (int64_t) chunk * chunk_size;
    const int64_t c1 = (c0 + chunk_size < ncols) ? (c0 + chunk_size) : ncols;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * s01;

    for (int64_t col = c0 + threadIdx.x; col < c1; col += blockDim.x) {
        const float val = rowx[col * s00];
        if (val > maxval || (val == maxval && (argmax < 0 || (int) col < argmax))) {
            maxval = val;
            argmax = (int) col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, argmax, offset, WARP_SIZE);
        if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    constexpr int max_warps = 256 / WARP_SIZE;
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
        } else {
            maxval = -INFINITY;
            argmax = -1;
        }
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float val = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, maxval, offset, WARP_SIZE);
            const int   col = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, argmax, offset, WARP_SIZE);
            if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
                maxval = val;
                argmax = col;
            }
        }
        if (lane_id == 0) {
            partial_val[row * n_chunks + chunk] = maxval;
            partial_idx[row * n_chunks + chunk] = argmax;
        }
    }
}

static __global__ void argmax_f32_stage2(
        const float   * __restrict__ partial_val,
        const int32_t * __restrict__ partial_idx,
        int32_t       * __restrict__ dst,
        const int32_t n_chunks) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    if (tid < n_chunks) {
        maxval = partial_val[row * n_chunks + tid];
        argmax = partial_idx[row * n_chunks + tid];
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float val = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, maxval, offset, WARP_SIZE);
        const int   col = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, argmax, offset, WARP_SIZE);
        if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;
    constexpr int max_warps = 256 / WARP_SIZE;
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
        } else {
            maxval = -INFINITY;
            argmax = -1;
        }
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float val = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, maxval, offset, WARP_SIZE);
            const int   col = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, argmax, offset, WARP_SIZE);
            if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
                maxval = val;
                argmax = col;
            }
        }
        if (lane_id == 0) {
            dst[row] = argmax;
        }
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_matrix(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    // Two-stage parallel reduction across SMs for large vocabularies with small batch (e.g. 262k logits, nrows=1).
    if (nrows <= 8 && ne00 >= 4096) {
        const int32_t n_chunks = (nrows == 1 && ne00 >= 32768) ? 256 : 128;
        ggml_cuda_pool_alloc<float>   partial_val(ctx.pool(), (size_t) nrows * n_chunks);
        ggml_cuda_pool_alloc<int32_t> partial_idx(ctx.pool(), (size_t) nrows * n_chunks);
        argmax_f32_stage1<<<dim3((unsigned int) n_chunks, (unsigned int) nrows, 1), 256, 0, stream>>>(
                src0_d, partial_val.get(), partial_idx.get(), ne00, src0->nb[0] / sizeof(float), src0->nb[1] / sizeof(float), n_chunks);
        argmax_f32_stage2<<<dim3((unsigned int) nrows, 1, 1), (unsigned int) n_chunks, 0, stream>>>(
                partial_val.get(), partial_idx.get(), dst_d, n_chunks);
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    GGML_ASSERT(ne00 <= INT32_MAX - num_threads);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(
        src0_d, dst_d, ne00, src0->nb[0] / sizeof(float), src0->nb[1] / sizeof(float));
}
