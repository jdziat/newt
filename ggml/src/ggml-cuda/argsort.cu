#include "argsort.cuh"
#include <algorithm>

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
#    if (CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1))
#        define STRIDED_ITERATOR_AVAILABLE
#    endif
using namespace cub;
#endif  // GGML_CUDA_USE_CUB

static __global__ void init_indices(int * indices, const int ncols, const int nrows) {
    const int64_t row = blockIdx.x;
    if (row >= nrows) {
        return;
    }

    int * row_indices = indices + row * (int64_t) ncols;
    for (int col = blockIdx.y * blockDim.x + threadIdx.x; col < ncols; col += gridDim.y * blockDim.x) {
        row_indices[col] = col;
    }
}

#ifndef STRIDED_ITERATOR_AVAILABLE
static __global__ void init_offsets(int64_t * offsets, const int64_t ncols, const int64_t nrows) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nrows) {
        offsets[idx] = idx * ncols;
    }
}
#endif  // STRIDED_ITERATOR_AVAILABLE

#ifdef GGML_CUDA_USE_CUB
static void argsort_f32_i32_cuda_cub_chunk(ggml_cuda_pool & pool,
                                           const float *    x,
                                           int *            dst,
                                           const int        ncols,
                                           const int        nrows,
                                           ggml_sort_order  order,
                                           cudaStream_t     stream) {
    const size_t n_elements = (size_t) ncols * (size_t) nrows;

    ggml_cuda_pool_alloc<int>   temp_indices_alloc(pool, n_elements);
    ggml_cuda_pool_alloc<float> temp_keys_alloc(pool, n_elements);

    int *   temp_indices = temp_indices_alloc.get();
    float * temp_keys    = temp_keys_alloc.get();

    static const int block_size = 256;
    const int col_blocks_raw = (ncols + block_size - 1) / block_size;
    const int col_blocks     = col_blocks_raw < 65535 ? col_blocks_raw : 65535;
    const dim3 grid_size(nrows, col_blocks);
    init_indices<<<grid_size, block_size, 0, stream>>>(temp_indices, ncols, nrows);

#ifdef STRIDED_ITERATOR_AVAILABLE
    auto offset_iterator = cuda::make_strided_iterator(cuda::make_counting_iterator((int64_t) 0), (int64_t) ncols);
#else
    ggml_cuda_pool_alloc<int64_t> offsets_alloc(pool, (size_t) nrows + 1);
    int64_t *                     offset_iterator = offsets_alloc.get();
    // init_offsets writes nrows + 1 entries (indices 0..nrows inclusive).
    const dim3                    offset_grid(((nrows + 1) + block_size - 1) / block_size);
    init_offsets<<<offset_grid, block_size, 0, stream>>>(offset_iterator, (int64_t) ncols, (int64_t) nrows);
#endif

    size_t temp_storage_bytes = 0;

    // Pass x as d_keys_in and temp_keys as d_keys_out so input and output buffers never alias.
    if (order == GGML_SORT_ORDER_ASC) {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairs(nullptr, temp_storage_bytes, x, temp_keys,
                                                  temp_indices, dst,
                                                  ncols, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairs(nullptr, temp_storage_bytes, x, temp_keys,
                                                      temp_indices, dst,
                                                      (int64_t) ncols * nrows, nrows,  // num items, num segments
                                                      offset_iterator, offset_iterator + 1, stream));
        }
    } else {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairsDescending(nullptr, temp_storage_bytes, x, temp_keys,
                                                            temp_indices, dst,
                                                            ncols, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairsDescending(nullptr, temp_storage_bytes, x, temp_keys,
                                                                temp_indices, dst,
                                                                (int64_t) ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1, stream));
        }
    }

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    if (order == GGML_SORT_ORDER_ASC) {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, x, temp_keys,
                                                  temp_indices, dst,
                                                  ncols, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairs(d_temp_storage, temp_storage_bytes, x, temp_keys,
                                                      temp_indices, dst,
                                                      (int64_t) ncols * nrows, nrows,
                                                      offset_iterator, offset_iterator + 1, stream));
        }
    } else {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, x, temp_keys,
                                                            temp_indices, dst,
                                                            ncols, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, x, temp_keys,
                                                                temp_indices, dst,
                                                                (int64_t) ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1, stream));
        }
    }
}

void argsort_f32_i32_cuda_cub(ggml_cuda_pool & pool,
                              const float *    x,
                              int *            dst,
                              const int        ncols,
                              const int        nrows,
                              ggml_sort_order  order,
                              cudaStream_t     stream) {
    if (ncols <= 0 || nrows <= 0) {
        return;
    }
    // Chunk rows so (ncols * chunk_rows) never overflows 32-bit internal CUB indexing.
    const int max_rows = std::max(1, (int) (0x3fffffffLL / (int64_t) ncols));
    for (int64_t r0 = 0; r0 < nrows; r0 += max_rows) {
        const int chunk = (int) std::min((int64_t) max_rows, (int64_t) nrows - r0);
        const size_t elem_off = (size_t) r0 * (size_t) ncols;
        argsort_f32_i32_cuda_cub_chunk(pool, x + elem_off, dst + elem_off, ncols, chunk, order, stream);
    }
}
#endif  // GGML_CUDA_USE_CUB

// Bitonic sort implementation
template<typename T>
static inline __device__ void ggml_cuda_swap(T & a, T & b) {
    T tmp = a;
    a = b;
    b = tmp;
}

template<ggml_sort_order order>
static __global__ void k_argsort_f32_i32(const float * x, int * dst, const int ncols, int ncols_pad) {
    // bitonic sort
    int col = threadIdx.x;
    int row = blockIdx.x;

    if (col >= ncols_pad) {
        return;
    }

    const float * x_row = x + (int64_t) row * ncols;
    extern __shared__ int dst_row[];

    // initialize indices
    dst_row[col] = col;

    __syncthreads();

    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            int ixj = col ^ j;
            if (ixj > col) {
                const int a = dst_row[col];
                const int b = dst_row[ixj];
                bool do_swap;
                if ((col & k) == 0) {
                    if (a >= ncols) {
                        do_swap = (b < ncols);
                    } else if (b >= ncols) {
                        do_swap = false;
                    } else {
                        const float va = x_row[a];
                        const float vb = x_row[b];
                        do_swap = (order == GGML_SORT_ORDER_ASC)
                            ? (va > vb || (va == vb && a > b))
                            : (va < vb || (va == vb && a > b));
                    }
                } else {
                    if (b >= ncols) {
                        do_swap = (a < ncols);
                    } else if (a >= ncols) {
                        do_swap = false;
                    } else {
                        const float va = x_row[a];
                        const float vb = x_row[b];
                        do_swap = (order == GGML_SORT_ORDER_ASC)
                            ? (vb > va || (vb == va && b > a))
                            : (vb < va || (vb == va && b > a));
                    }
                }
                if (do_swap) {
                    ggml_cuda_swap(dst_row[col], dst_row[ixj]);
                }
            }
            __syncthreads();
        }
    }

    // copy the result to dst without the padding
    if (col < ncols) {
        dst[(int64_t) row * ncols + col] = dst_row[col];
    }
}

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

void argsort_f32_i32_cuda_bitonic(const float *   x,
                                  int *           dst,
                                  const int       ncols,
                                  const int       nrows,
                                  ggml_sort_order order,
                                  cudaStream_t    stream) {
    // bitonic sort requires ncols to be power of 2
    const int ncols_pad = next_power_of_2(ncols);

    const dim3 block_dims(ncols_pad, 1, 1);
    const dim3 block_nums(nrows, 1, 1);
    const size_t shared_mem = ncols_pad * sizeof(int);

    // FIXME: this limit could be raised by ~2-4x on Ampere or newer
    GGML_ASSERT(shared_mem <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);

    if (order == GGML_SORT_ORDER_ASC) {
        k_argsort_f32_i32<GGML_SORT_ORDER_ASC>
            <<<block_nums, block_dims, shared_mem, stream>>>(x, dst, ncols, ncols_pad);
    } else if (order == GGML_SORT_ORDER_DESC) {
        k_argsort_f32_i32<GGML_SORT_ORDER_DESC>
            <<<block_nums, block_dims, shared_mem, stream>>>(x, dst, ncols, ncols_pad);
    } else {
        GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_argsort(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    if (ncols == 0 || nrows == 0) {
        return;
    }

    enum ggml_sort_order order = (enum ggml_sort_order) dst->op_params[0];

#ifdef GGML_CUDA_USE_CUB
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;

    if (ncols > 1024 || (size_t) next_power_of_2((int) ncols) * sizeof(int) > max_shared_mem) {
        ggml_cuda_pool & pool = ctx.pool();
        argsort_f32_i32_cuda_cub(pool, src0_d, (int *) dst_d, ncols, nrows, order, stream);
    } else {
        argsort_f32_i32_cuda_bitonic(src0_d, (int *) dst_d, ncols, nrows, order, stream);
    }
#else
    argsort_f32_i32_cuda_bitonic(src0_d, (int *) dst_d, ncols, nrows, order, stream);
#endif
}
