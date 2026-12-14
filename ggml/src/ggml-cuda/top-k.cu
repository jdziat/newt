#include "argsort.cuh"
#include "top-k.cuh"

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
#    if (CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 2))
#        define CUB_TOP_K_AVAILABLE
using namespace cub;
#    endif  // CCCL_MAJOR_VERSION >= 3.2
#endif      // GGML_CUDA_USE_CUB

// Order-preserving float <-> uint32 mapping for radix selection (same as top-k-mask.cu).
static __device__ __forceinline__ unsigned int float_to_sortable(float f) {
    // Map NaN to lowest sortable value (-inf-1 -> 0) so NaNs never hijack top-K slots.
    if (isnan(f)) {
        return 0u;
    }
    unsigned int u = __float_as_uint(f);
    unsigned int mask = (u >> 31) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static __device__ __forceinline__ float sortable_to_float(unsigned int u) {
    unsigned int mask = (u >> 31) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(u ^ mask);
}

// Radix-selection-based top-k kernel.
// One block per row. Finds the K-th largest value via 32-pass radix selection
// (same algorithm as top-k-mask), then gathers indices of the top-K values.
// Works for any ncols — zero scratch allocation, CUDA-graph-safe, no CUB segmented-sort >4K bug.
static __global__ void k_top_k_radix_f32(
        const float * __restrict__ src,
        int         * __restrict__ dst,
        const int64_t ncols,
        const int k) {

    const int64_t row = blockIdx.x;
    const float * row_data = src + row * ncols;
    int * row_dst = dst + row * k;

    extern __shared__ char smem_raw[];
    int * smem_count = (int *) smem_raw;

    __shared__ unsigned int s_select_bits;
    __shared__ int          s_remaining_k;

    if (threadIdx.x == 0) {
        s_select_bits = 0;
        s_remaining_k = k;
    }
    __syncthreads();

    // Phase 1: Radix selection — find threshold (K-th largest value)
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned int bit_mask  = 1u << bit;
        const unsigned int prev_mask = (bit == 31) ? 0u : (0xFFFFFFFFu << (bit + 1));

        int count = 0;
        for (int64_t j = threadIdx.x; j < ncols; j += blockDim.x) {
            unsigned int su = float_to_sortable(row_data[j]);
            if ((su & prev_mask) == (s_select_bits & prev_mask) && (su & bit_mask)) {
                count++;
            }
        }

        smem_count[threadIdx.x] = count;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if ((int)threadIdx.x < s) {
                smem_count[threadIdx.x] += smem_count[threadIdx.x + s];
            }
            __syncthreads();
        }
        int total_with_bit = smem_count[0];

        if (threadIdx.x == 0) {
            if (total_with_bit >= s_remaining_k) {
                s_select_bits |= bit_mask;
            } else {
                s_remaining_k -= total_with_bit;
            }
        }
        __syncthreads();
    }

    const float threshold = sortable_to_float(s_select_bits);

    // Phase 2: Count values strictly greater than threshold (for tie handling)
    int n_gt = 0;
    for (int64_t j = threadIdx.x; j < ncols; j += blockDim.x) {
        if (row_data[j] > threshold) {
            n_gt++;
        }
    }
    smem_count[threadIdx.x] = n_gt;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            smem_count[threadIdx.x] += smem_count[threadIdx.x + s];
        }
        __syncthreads();
    }
    const int total_gt = smem_count[0];
    const int ties_to_keep = k - total_gt;

    // Phase 3: Gather indices of top-K values
    __shared__ int s_out_pos;
    __shared__ int s_ties_kept;
    if (threadIdx.x == 0) {
        s_out_pos   = 0;
        s_ties_kept = 0;
    }
    __syncthreads();

    // 3a: Collect indices of values strictly greater than threshold
    for (int64_t j = threadIdx.x; j < ncols; j += blockDim.x) {
        if (row_data[j] > threshold) {
            const int pos = atomicAdd(&s_out_pos, 1);
            if (pos < k) {
                row_dst[pos] = (int)j;
            }
        }
    }
    __syncthreads();

    // 3b: Collect ties at threshold (up to ties_to_keep)
    if (ties_to_keep > 0) {
        for (int64_t j = threadIdx.x; j < ncols; j += blockDim.x) {
            if (row_data[j] == threshold) {
                const int my_slot = atomicAdd(&s_ties_kept, 1);
                if (my_slot < ties_to_keep) {
                    const int pos = atomicAdd(&s_out_pos, 1);
                    if (pos < k) {
                        row_dst[pos] = (int)j;
                    }
                }
            }
        }
        __syncthreads();
    }

    // 3c: Fill remaining slots with -1 (safety; shouldn't happen normally)
    for (int j = s_out_pos + (int)threadIdx.x; j < k; j += blockDim.x) {
        row_dst[j] = -1;
    }
}

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols,
                                    k, env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                                    ncols, k, env));
}

#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

#endif                            // CUB_TOP_K_AVAILABLE

// Trivial kernel for k >= ncols: all indices are valid, pad remainder with -1.
// Used during warmup / graph reservation when KV cache is smaller than top-K.
static __global__ void k_top_k_trivial(int * __restrict__ dst, const int64_t ncols, const int64_t k) {
    const int64_t row = blockIdx.x;
    int * row_dst = dst + row * k;
    for (int64_t j = threadIdx.x; j < k; j += blockDim.x) {
        row_dst[j] = (j < ncols) ? (int)j : -1;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];

    if (nrows == 0 || k == 0) {
        return;
    }

    // When k >= ncols (e.g. during warmup with small KV cache), all elements
    // are in the top-K. Return indices [0..ncols-1] padded with -1 sentinels.
    if (k >= ncols) {
        k_top_k_trivial<<<nrows, 256, 0, stream>>>(dst_d, ncols, k);
        return;
    }

    ggml_cuda_pool & pool  = ctx.pool();
#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Switch to `DeviceSegmentedTopK` for multi-row TopK once implemented
    // https://github.com/NVIDIA/cccl/issues/6391
    // TODO: investigate if there exists a point where parallelized argsort is faster than sequential top-k
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    // Use bitonic sort for small ncols (<= 1024), and zero-scratch radix selection for ncols > 1024.
    // Avoids CUB DeviceSegmentedSort large-segment (>4096) OOB / 32-bit offset overflow & scratch blowup.
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;

    if (ncols <= 1024 && (size_t) next_power_of_2((int) ncols) * sizeof(int) <= max_shared_mem) {
        ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, (size_t) ncols * (size_t) nrows);
        int *                     tmp_dst = temp_dst_alloc.get();
        argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, nrows, GGML_SORT_ORDER_DESC, stream);
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d, (size_t) k * sizeof(int), tmp_dst, (size_t) ncols * sizeof(int),
                                     (size_t) k * sizeof(int), (size_t) nrows,
                                     cudaMemcpyDeviceToDevice, stream));
    } else {
        const int    block_size  = 256;
        const size_t shared_mem  = block_size * sizeof(int);
        k_top_k_radix_f32<<<nrows, block_size, shared_mem, stream>>>(src0_d, dst_d, ncols, k);
    }
#else                             // GGML_CUDA_USE_CUB
    if (ncols <= 1024) {
        ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, (size_t) ncols * (size_t) nrows);
        int *                     tmp_dst = temp_dst_alloc.get();
        argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, nrows, GGML_SORT_ORDER_DESC, stream);
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d, (size_t) k * sizeof(int), tmp_dst, (size_t) ncols * sizeof(int),
                                     (size_t) k * sizeof(int), (size_t) nrows,
                                     cudaMemcpyDeviceToDevice, stream));
    } else {
        const int    block_size  = 256;
        const size_t shared_mem  = block_size * sizeof(int);
        k_top_k_radix_f32<<<nrows, block_size, shared_mem, stream>>>(src0_d, dst_d, ncols, k);
    }
#endif
}
