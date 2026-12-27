#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"
#include "cpy.cuh"
#include "convert.cuh"
#include "dequantize.cuh"
#include "cpy-utils.cuh"
#include "fattn-tq-qjl.cuh"
#if defined(GGML_USE_MUSA) && defined(GGML_MUSA_MUDNN_COPY)
#include "ggml-musa/mudnn.cuh"
#endif // GGML_USE_MUSA && GGML_MUSA_MUDNN_COPY

typedef void (*cpy_kernel_t)(const char * cx, char * cdst);

const int CUDA_CPY_TILE_DIM_2D = 32; // 2D tile dimension for transposed blocks
const int CUDA_CPY_BLOCK_NM = 8;     // block size of 3rd dimension if available
const int CUDA_CPY_BLOCK_ROWS = 8;   // block dimension for marching through rows

static __global__ void cpy_scalar_fast_f32x4(
        const char * __restrict__ cx, char * __restrict__ cdst, const uint32_t ne_v,
        const uint3 fd_ne00, const uint3 fd_ne01, const uint3 fd_ne02,
        const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const uint3 fd_ne10, const uint3 fd_ne11, const uint3 fd_ne12,
        const int64_t nb11, const int64_t nb12, const int64_t nb13) {
    ggml_cuda_pdl_lc();
    const uint32_t i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= ne_v) {
        return;
    }

    const uint2 dm00 = fast_div_modulo(i,      fd_ne00);
    const uint2 dm01 = fast_div_modulo(dm00.x, fd_ne01);
    const uint2 dm02 = fast_div_modulo(dm01.x, fd_ne02);
    const int64_t x_offset = (int64_t)dm00.y * 16 + (int64_t)dm01.y * nb01 + (int64_t)dm02.y * nb02 + (int64_t)dm02.x * nb03;

    const uint2 dm10 = fast_div_modulo(i,      fd_ne10);
    const uint2 dm11 = fast_div_modulo(dm10.x, fd_ne11);
    const uint2 dm12 = fast_div_modulo(dm11.x, fd_ne12);
    const int64_t dst_offset = (int64_t)dm10.y * 16 + (int64_t)dm11.y * nb11 + (int64_t)dm12.y * nb12 + (int64_t)dm12.x * nb13;

    ggml_cuda_pdl_sync();
    *(float4 *)(cdst + dst_offset) = *(const float4 *)(cx + x_offset);
}

template <cpy_kernel_t cpy_1>
static __global__ void cpy_scalar_fast(
        const char * __restrict__ cx, char * __restrict__ cdst, const uint32_t ne,
        const uint3 fd_ne00, const uint3 fd_ne01, const uint3 fd_ne02,
        const int64_t nb00, const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const uint3 fd_ne10, const uint3 fd_ne11, const uint3 fd_ne12,
        const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13) {
    ggml_cuda_pdl_lc();
    const uint32_t i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= ne) {
        return;
    }

    const uint2 dm00 = fast_div_modulo(i,      fd_ne00);
    const uint2 dm01 = fast_div_modulo(dm00.x, fd_ne01);
    const uint2 dm02 = fast_div_modulo(dm01.x, fd_ne02);
    const int64_t x_offset = (int64_t)dm00.y * nb00 + (int64_t)dm01.y * nb01 + (int64_t)dm02.y * nb02 + (int64_t)dm02.x * nb03;

    const uint2 dm10 = fast_div_modulo(i,      fd_ne10);
    const uint2 dm11 = fast_div_modulo(dm10.x, fd_ne11);
    const uint2 dm12 = fast_div_modulo(dm11.x, fd_ne12);
    const int64_t dst_offset = (int64_t)dm10.y * nb10 + (int64_t)dm11.y * nb11 + (int64_t)dm12.y * nb12 + (int64_t)dm12.x * nb13;

    ggml_cuda_pdl_sync();
    cpy_1(cx + x_offset, cdst + dst_offset);
}

template <cpy_kernel_t cpy_1>
static __global__ void cpy_scalar(const char * cx, char * cdst, const int64_t ne,
                                  const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t nb00, const int64_t nb01, const int64_t nb02,
                                  const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t nb10, const int64_t nb11,
                                  const int64_t nb12, const int64_t nb13) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= ne) {
        return;
    }

    // determine indices i03/i13, i02/i12, i01/i11, i00/i10 as a function of index i of flattened tensor
    // then combine those indices with the corresponding byte offsets to get the total offsets
    const int64_t i03 = i/(ne00 * ne01 * ne02);
    const int64_t i02 = (i - i03*ne00*ne01*ne02 )/ (ne00*ne01);
    const int64_t i01 = (i - i03*ne00*ne01*ne02  -  i02*ne01*ne00) / ne00;
    const int64_t i00 = i - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
    const int64_t x_offset = i00*nb00 + i01*nb01 + i02*nb02 + i03 * nb03;

    const int64_t i13 = i/(ne10 * ne11 * ne12);
    const int64_t i12 = (i - i13*ne10*ne11*ne12) / (ne10*ne11);
    const int64_t i11 = (i - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
    const int64_t i10 = i - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
    const int64_t dst_offset = i10*nb10 + i11*nb11 + i12*nb12 + i13 * nb13;

    ggml_cuda_pdl_sync();
    cpy_1(cx + x_offset, cdst + dst_offset);
}

template <typename T>
static __global__ void cpy_scalar_transpose(const char * cx, char * cdst, const int64_t ne,
                               const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t nb00, const int64_t nb01, const int64_t nb02,
                               const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t nb10, const int64_t nb11,
                               const int64_t nb12, const int64_t nb13) {

    const T* src = reinterpret_cast<const T*>(cx);
    T* dst = reinterpret_cast<T*>(cdst);

    const int64_t nmat = ne / (ne00 * ne01);
    const int64_t n = ne00 * ne01;

    const int64_t x  = (int64_t) blockIdx.x * CUDA_CPY_TILE_DIM_2D + threadIdx.x;
    const int64_t y  = (int64_t) blockIdx.y * CUDA_CPY_TILE_DIM_2D + threadIdx.y;
    const int64_t tx = (int64_t) blockIdx.y * CUDA_CPY_TILE_DIM_2D + threadIdx.x;  // transpose block offset
    const int64_t ty = (int64_t) blockIdx.x * CUDA_CPY_TILE_DIM_2D + threadIdx.y;

    __shared__ float tile[2][CUDA_CPY_TILE_DIM_2D][CUDA_CPY_TILE_DIM_2D+1];
    int cur_tile_buf = 0;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < CUDA_CPY_BLOCK_NM; ++i) {

        const unsigned int imat = blockIdx.z * CUDA_CPY_BLOCK_NM + i;
        if (imat >= nmat)
            break;

#pragma unroll
        for (int j = 0; j < CUDA_CPY_TILE_DIM_2D; j += CUDA_CPY_BLOCK_ROWS) {
            if(x < ne01 && y + j < ne00){
                const int row = threadIdx.y+j;
                const int col = threadIdx.x * sizeof(float)/sizeof(T);
                T *tile2 = reinterpret_cast<T*>(tile[cur_tile_buf][row]);
                tile2[col] = src[imat*n + (y+j)*ne01 + x];
            }
        }

        __syncthreads();

#pragma unroll
        for (int j = 0; j < CUDA_CPY_TILE_DIM_2D; j += CUDA_CPY_BLOCK_ROWS) {
            if (ty + j < ne01 && tx < ne00) {
                const int col = (threadIdx.y+j)*sizeof(float)/sizeof(T);
                const T *tile2 = reinterpret_cast<const T*>(tile[cur_tile_buf][threadIdx.x]);
                dst[imat*n + (ty+j)*ne00 + tx] = tile2[col];
            }
        }

        cur_tile_buf = (cur_tile_buf + 1) % 2;
    }

    GGML_UNUSED_VARS(ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11,
        nb12, nb13);
}

static __device__ void cpy_blck_q8_0_f32(const char * cxi, char * cdsti) {
    float * cdstf = (float *)(cdsti);

#pragma unroll
    for (int j = 0; j < QK8_0; j += 2) {
        float2 dq;
        dequantize_q8_0(cxi, 0, j, dq);
        *(cdstf + j) = dq.x;
        *(cdstf + j + 1) = dq.y;
    }
}

template<dequantize_kernel_t dequant, int qk>
static __device__ void cpy_blck_q_f32(const char * cxi, char * cdsti) {
    float * cdstf = (float *)(cdsti);

#pragma unroll
    for (int j = 0; j < qk/2; j++) {
        float2 dq;
        dequant(cxi, 0, j, dq);
        *(cdstf + j) = dq.x;
        *(cdstf + j + qk/2) = dq.y;
    }
}

template <cpy_kernel_t cpy_blck, int qk>
static __global__ void cpy_f32_q(const char * cx, char * cdst, const int64_t ne,
                                 const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t nb00, const int64_t nb01, const int64_t nb02,
                                 const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t nb10, const int64_t nb11,
                                 const int64_t nb12, const int64_t nb13) {
    const int64_t i = ((int64_t)blockDim.x*blockIdx.x + threadIdx.x)*qk;

    if (i >= ne) {
        return;
    }

    const int64_t i03 = i/(ne00 * ne01 * ne02);
    const int64_t i02 = (i - i03*ne00*ne01*ne02 )/ (ne00*ne01);
    const int64_t i01 = (i - i03*ne00*ne01*ne02  -  i02*ne01*ne00) / ne00;
    const int64_t i00 = i - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
    const int64_t x_offset = i00*nb00 + i01*nb01 + i02*nb02 + i03 * nb03;

    const int64_t i13 = i/(ne10 * ne11 * ne12);
    const int64_t i12 = (i - i13*ne10*ne11*ne12) / (ne10*ne11);
    const int64_t i11 = (i - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
    const int64_t i10 = i - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
    const int64_t dst_offset = (i10/qk)*nb10 + i11*nb11 + i12*nb12 + i13*nb13;

    ggml_cuda_pdl_sync();
    cpy_blck(cx + x_offset, cdst + dst_offset);
}

template <cpy_kernel_t cpy_blck, int qk>
static __global__ void cpy_q_f32(const char * cx, char * cdst, const int64_t ne,
                                 const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t nb00, const int64_t nb01, const int64_t nb02,
                                 const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t nb10, const int64_t nb11,
                                 const int64_t nb12, const int64_t nb13) {
    const int64_t i = ((int64_t)blockDim.x*blockIdx.x + threadIdx.x)*qk;

    if (i >= ne) {
        return;
    }

    const int64_t i03 = i/(ne00 * ne01 * ne02);
    const int64_t i02 = (i - i03*ne00*ne01*ne02 )/ (ne00*ne01);
    const int64_t i01 = (i - i03*ne00*ne01*ne02  -  i02*ne01*ne00) / ne00;
    const int64_t i00 = i - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
    const int64_t x_offset = (i00/qk)*nb00 + i01*nb01 + i02*nb02 + i03 * nb03;

    const int64_t i13 = i/(ne10 * ne11 * ne12);
    const int64_t i12 = (i - i13*ne10*ne11*ne12) / (ne10*ne11);
    const int64_t i11 = (i - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
    const int64_t i10 = i - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
    const int64_t dst_offset = i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13;

    ggml_cuda_pdl_sync();
    cpy_blck(cx + x_offset, cdst + dst_offset);
}

template<typename src_t, typename dst_t>
static __global__ void cpy_scalar_contiguous(const char * cx, char * cdst, const int64_t ne) {
    const int64_t i = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= ne) {
        return;
    }

    const src_t * x = (const src_t *) cx;
    dst_t *     dst = (dst_t *) cdst;

    ggml_cuda_pdl_sync();
    dst[i] = ggml_cuda_cast<dst_t>(x[i]);
}

template<typename src_t, typename dst_t>
static void ggml_cpy_scalar_contiguous_cuda(
    const char * cx, char * cdst, const int64_t ne,
cudaStream_t stream) {

    const int64_t num_blocks = (ne + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(cpy_scalar_contiguous<src_t, dst_t>, launch_params, cx, cdst, ne);
}

template<typename src_t, typename dst_t, bool transposed = false>
static void ggml_cpy_scalar_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13, cudaStream_t stream) {

    const auto launch_scalar_generic = [&]() {
        constexpr int64_t fastdiv_max = (int64_t)INT_MAX;
        if (ne > 0 && ne <= fastdiv_max &&
            ne00 > 0 && ne01 > 0 && ne02 > 0 && ne10 > 0 && ne11 > 0 && ne12 > 0 &&
            ne00 <= fastdiv_max && ne01 <= fastdiv_max && ne02 <= fastdiv_max &&
            ne10 <= fastdiv_max && ne11 <= fastdiv_max && ne12 <= fastdiv_max) {
            if constexpr (std::is_same_v<src_t, float> && std::is_same_v<dst_t, float>) {
                if (nb00 == 4 && nb10 == 4 &&
                    (ne00 & 3) == 0 && (ne10 & 3) == 0 &&
                    (nb01 & 15) == 0 && (nb02 & 15) == 0 && (nb03 & 15) == 0 &&
                    (nb11 & 15) == 0 && (nb12 & 15) == 0 && (nb13 & 15) == 0 &&
                    (((uintptr_t)cx & 15u) == 0u) && (((uintptr_t)cdst & 15u) == 0u)) {
                    const uint32_t ne_v = (uint32_t)(ne >> 2);
                    const uint32_t nblk = (ne_v + 255u) / 256u;
                    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params((dim3)nblk, 256, 0, stream);
                    ggml_cuda_kernel_launch(cpy_scalar_fast_f32x4, lp,
                        cx, cdst, ne_v,
                        init_fastdiv_values(ne00 >> 2), init_fastdiv_values(ne01), init_fastdiv_values(ne02),
                        nb01, nb02, nb03,
                        init_fastdiv_values(ne10 >> 2), init_fastdiv_values(ne11), init_fastdiv_values(ne12),
                        nb11, nb12, nb13);
                    return;
                }
            }
            const uint32_t nblk = ((uint32_t)ne + 255u) / 256u;
            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params((dim3)nblk, 256, 0, stream);
            ggml_cuda_kernel_launch(cpy_scalar_fast<cpy_1_scalar<src_t, dst_t>>, lp,
                cx, cdst, (uint32_t)ne,
                init_fastdiv_values(ne00), init_fastdiv_values(ne01), init_fastdiv_values(ne02),
                nb00, nb01, nb02, nb03,
                init_fastdiv_values(ne10), init_fastdiv_values(ne11), init_fastdiv_values(ne12),
                nb10, nb11, nb12, nb13);
            return;
        }
        const int64_t num_blocks = (ne + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
        GGML_ASSERT(num_blocks <= INT_MAX);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(cpy_scalar<cpy_1_scalar<src_t, dst_t>>, launch_params,
            cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13);
    };

    if (transposed) {
        GGML_ASSERT(ne == ne00*ne01*ne02);  // ne[3] is 1 assumed
        int64_t ne00n, ne01n, ne02n;
        if (nb00 <= nb02) { // most likely safe to handle nb00 = nb02 case here
            ne00n = ne00;
            ne01n = ne01;
            ne02n = ne02;
        } else {
            ne00n = ne00;
            ne01n = ne01*ne02;
            ne02n = 1;
        }

        int64_t grid_x = (ne01n + CUDA_CPY_TILE_DIM_2D - 1) / CUDA_CPY_TILE_DIM_2D;
        int64_t grid_y = (ne00n + CUDA_CPY_TILE_DIM_2D - 1) / CUDA_CPY_TILE_DIM_2D;
        int64_t grid_z = (ne/(ne01n*ne00n) + CUDA_CPY_BLOCK_NM - 1) / CUDA_CPY_BLOCK_NM;
        GGML_ASSERT(grid_x <= INT_MAX);
        if (grid_y > USHRT_MAX || grid_z > USHRT_MAX) {
            launch_scalar_generic();
        } else {
            dim3 dimGrid(grid_x, grid_y, grid_z);
            dim3 dimBlock(CUDA_CPY_TILE_DIM_2D, CUDA_CPY_BLOCK_ROWS, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dimGrid, dimBlock, 0, stream);
            ggml_cuda_kernel_launch(cpy_scalar_transpose<dst_t>, launch_params,
                cx, cdst, ne, ne00n, ne01n, ne02n, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13);
        }
    } else {
        launch_scalar_generic();
    }
}

static void ggml_cpy_f32_q8_0_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13, cudaStream_t stream) {

    GGML_ASSERT(ne % QK8_0 == 0);
    const int64_t num_blocks = (ne/QK8_0 + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    cpy_f32_q<cpy_blck_f32_q8_0, QK8_0><<<num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream>>>
        (cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}


static void ggml_cpy_f32_q4_0_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13, cudaStream_t stream) {

    GGML_ASSERT(ne % QK4_0 == 0);
    const int64_t num_blocks = (ne/QK4_0 + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    cpy_f32_q<cpy_blck_f32_q4_0, QK4_0><<<num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream>>>
        (cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

static void ggml_cpy_q4_0_f32_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02,
    const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12,
    const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
    cudaStream_t stream) {
    const int64_t num_blocks = (ne/QK4_0 + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    cpy_q_f32<cpy_blck_q_f32<dequantize_q4_0, QK4_0>, QK4_0><<<num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream>>>(
        cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03,
         ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

static void ggml_cpy_f32_q4_1_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13, cudaStream_t stream) {

    GGML_ASSERT(ne % QK4_1 == 0);
    const int64_t num_blocks = (ne/QK4_1 + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    cpy_f32_q<cpy_blck_f32_q4_1, QK4_1><<<num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream>>>
        (cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

static void ggml_cpy_q4_1_f32_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02,
    const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12,
    const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
    cudaStream_t stream) {
    const int64_t num_blocks = (ne/QK4_1 + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    cpy_q_f32<cpy_blck_q_f32<dequantize_q4_1, QK4_1>, QK4_1><<<num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream>>>(
        cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03,
         ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

static void ggml_cpy_f32_q5_0_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13, cudaStream_t stream) {

    GGML_ASSERT(ne % QK5_0 == 0);
    const int64_t num_blocks = (ne/QK5_0 + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    cpy_f32_q<cpy_blck_f32_q5_0, QK5_0><<<num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream>>>
        (cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

static void ggml_cpy_q5_0_f32_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02,
    const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12,
    const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
    cudaStream_t stream) {
    const int64_t num_blocks = (ne/QK5_0 + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    cpy_q_f32<cpy_blck_q_f32<dequantize_q5_0, QK5_0>, QK5_0><<<num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream>>>(
        cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03,
        ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

static void ggml_cpy_f32_q5_1_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13, cudaStream_t stream) {

    GGML_ASSERT(ne % QK5_1 == 0);
    const int64_t num_blocks = (ne/QK5_1 + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    cpy_f32_q<cpy_blck_f32_q5_1, QK5_1><<<num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream>>>
        (cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

static void ggml_cpy_q5_1_f32_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02,
    const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12,
    const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
    cudaStream_t stream) {
    const int64_t num_blocks = (ne/QK5_1 + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    cpy_q_f32<cpy_blck_q_f32<dequantize_q5_1, QK5_1>, QK5_1><<<num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream>>>(
        cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03,
        ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

// K-quant to F32 CPY kernels for training backward pass (ggml_cast on quantized weights)
// Uses multi-threaded blocks (32 threads per quantized block) for better performance
// than the single-threaded cpy_q_f32 template used by Q4_0/Q5_1 etc.

static inline __device__ void cpy_get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

// Q4_K -> F32/BF16: 32 threads per block, each block processes one Q4_K super-block (256 elements)
template<typename dst_type>
static __global__ void cpy_q4_K(const char * cx, char * cdst, const int64_t ne,
                                     const int64_t ne00, const int64_t ne01, const int64_t ne02,
                                     const int64_t nb00, const int64_t nb01, const int64_t nb02,
                                     const int64_t nb03, const int64_t ne10, const int64_t ne11,
                                     const int64_t ne12, const int64_t nb10, const int64_t nb11,
                                     const int64_t nb12, const int64_t nb13) {
    // Each CUDA block processes one Q4_K super-block
    const int64_t i_blk = blockIdx.x;  // which Q4_K block
    const int64_t i_elem = i_blk * QK_K;  // starting element index

    if (i_elem >= ne) return;

    // Map flat element index to src multi-dim indices
    const int64_t i03 = i_elem / (ne00 * ne01 * ne02);
    const int64_t i02 = (i_elem - i03*ne00*ne01*ne02) / (ne00*ne01);
    const int64_t i01 = (i_elem - i03*ne00*ne01*ne02 - i02*ne01*ne00) / ne00;
    const int64_t i00 = i_elem - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
    const char * src_blk = cx + (i00/QK_K)*nb00 + i01*nb01 + i02*nb02 + i03*nb03;

    // Map to dst multi-dim indices
    const int64_t i13 = i_elem / (ne10 * ne11 * ne12);
    const int64_t i12 = (i_elem - i13*ne10*ne11*ne12) / (ne10*ne11);
    const int64_t i11 = (i_elem - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
    const int64_t i10 = i_elem - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
    dst_type * dst_blk = (dst_type *)(cdst + i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13);

    const block_q4_K * x = (const block_q4_K *)src_blk;

    // 32 threads: tid in [0,31], same decomposition as dequantize_block_q4_K
    const int tid = threadIdx.x;
    const int il  = tid / 8;
    const int ir  = tid % 8;
    const int is  = 2 * il;
    const int n   = 4;

    const float dall = __low2half(x->dm);
    const float dmin = __high2half(x->dm);

    const uint8_t * q = x->qs + 32*il + n*ir;
    uint8_t sc, m;
    cpy_get_scale_min_k4(is + 0, x->scales, sc, m);
    const float d1 = dall * sc; const float m1 = dmin * m;
    cpy_get_scale_min_k4(is + 1, x->scales, sc, m);
    const float d2 = dall * sc; const float m2 = dmin * m;

    for (int l = 0; l < n; ++l) {
        dst_blk[64*il + n*ir + l +  0] = (dst_type)(d1 * (q[l] & 0xF) - m1);
        dst_blk[64*il + n*ir + l + 32] = (dst_type)(d2 * (q[l] >>  4) - m2);
    }
}

template<typename dst_type>
static void ggml_cpy_q4_K_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02,
    const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12,
    const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
    cudaStream_t stream) {
    const int64_t num_blocks = ne / QK_K;
    GGML_ASSERT(num_blocks > 0 && num_blocks < UINT_MAX);
    cpy_q4_K<dst_type><<<num_blocks, 32, 0, stream>>>(
        cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03,
        ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

// Q5_K -> F32/BF16: 64 threads per block, each block processes one Q5_K super-block (256 elements)
template<typename dst_type>
static __global__ void cpy_q5_K(const char * cx, char * cdst, const int64_t ne,
                                     const int64_t ne00, const int64_t ne01, const int64_t ne02,
                                     const int64_t nb00, const int64_t nb01, const int64_t nb02,
                                     const int64_t nb03, const int64_t ne10, const int64_t ne11,
                                     const int64_t ne12, const int64_t nb10, const int64_t nb11,
                                     const int64_t nb12, const int64_t nb13) {
    const int64_t i_blk = blockIdx.x;
    const int64_t i_elem = i_blk * QK_K;

    if (i_elem >= ne) return;

    const int64_t i03 = i_elem / (ne00 * ne01 * ne02);
    const int64_t i02 = (i_elem - i03*ne00*ne01*ne02) / (ne00*ne01);
    const int64_t i01 = (i_elem - i03*ne00*ne01*ne02 - i02*ne01*ne00) / ne00;
    const int64_t i00 = i_elem - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
    const char * src_blk = cx + (i00/QK_K)*nb00 + i01*nb01 + i02*nb02 + i03*nb03;

    const int64_t i13 = i_elem / (ne10 * ne11 * ne12);
    const int64_t i12 = (i_elem - i13*ne10*ne11*ne12) / (ne10*ne11);
    const int64_t i11 = (i_elem - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
    const int64_t i10 = i_elem - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
    dst_type * dst_blk = (dst_type *)(cdst + i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13);

    const block_q5_K * x = (const block_q5_K *)src_blk;

    // 64 threads, same decomposition as dequantize_block_q5_K
    const int tid = threadIdx.x;
    const int il  = tid / 16;
    const int ir  = tid % 16;
    const int is  = 2 * il;

    dst_type * y = dst_blk + 64*il + 2*ir;

    const float dall = __low2half(x->dm);
    const float dmin = __high2half(x->dm);

    const uint8_t * ql = x->qs + 32*il + 2*ir;
    const uint8_t * qh = x->qh + 2*ir;

    uint8_t sc, m;
    cpy_get_scale_min_k4(is + 0, x->scales, sc, m);
    const float d1 = dall * sc; const float m1 = dmin * m;
    cpy_get_scale_min_k4(is + 1, x->scales, sc, m);
    const float d2 = dall * sc; const float m2 = dmin * m;

    uint8_t hm = 1 << (2*il);
    y[ 0] = (dst_type)(d1 * ((ql[ 0] & 0xF) + (qh[ 0] & hm ? 16 : 0)) - m1);
    y[ 1] = (dst_type)(d1 * ((ql[ 1] & 0xF) + (qh[ 1] & hm ? 16 : 0)) - m1);
    hm <<= 1;
    y[32] = (dst_type)(d2 * ((ql[ 0] >>  4) + (qh[ 0] & hm ? 16 : 0)) - m2);
    y[33] = (dst_type)(d2 * ((ql[ 1] >>  4) + (qh[ 1] & hm ? 16 : 0)) - m2);
}

template<typename dst_type>
static void ggml_cpy_q5_K_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02,
    const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12,
    const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
    cudaStream_t stream) {
    const int64_t num_blocks = ne / QK_K;
    GGML_ASSERT(num_blocks > 0 && num_blocks < UINT_MAX);
    cpy_q5_K<dst_type><<<num_blocks, 64, 0, stream>>>(
        cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03,
        ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

// Q6_K -> F32/BF16: 64 threads per block, each block processes one Q6_K super-block (256 elements)
template<typename dst_type>
static __global__ void cpy_q6_K(const char * cx, char * cdst, const int64_t ne,
                                     const int64_t ne00, const int64_t ne01, const int64_t ne02,
                                     const int64_t nb00, const int64_t nb01, const int64_t nb02,
                                     const int64_t nb03, const int64_t ne10, const int64_t ne11,
                                     const int64_t ne12, const int64_t nb10, const int64_t nb11,
                                     const int64_t nb12, const int64_t nb13) {
    const int64_t i_blk = blockIdx.x;
    const int64_t i_elem = i_blk * QK_K;

    if (i_elem >= ne) return;

    const int64_t i03 = i_elem / (ne00 * ne01 * ne02);
    const int64_t i02 = (i_elem - i03*ne00*ne01*ne02) / (ne00*ne01);
    const int64_t i01 = (i_elem - i03*ne00*ne01*ne02 - i02*ne01*ne00) / ne00;
    const int64_t i00 = i_elem - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
    const char * src_blk = cx + (i00/QK_K)*nb00 + i01*nb01 + i02*nb02 + i03*nb03;

    const int64_t i13 = i_elem / (ne10 * ne11 * ne12);
    const int64_t i12 = (i_elem - i13*ne10*ne11*ne12) / (ne10*ne11);
    const int64_t i11 = (i_elem - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
    const int64_t i10 = i_elem - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
    dst_type * dst_blk = (dst_type *)(cdst + i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13);

    const block_q6_K * x = (const block_q6_K *)src_blk;

    // Same decomposition as dequantize_block_q6_K with 64 threads
    const int tid = threadIdx.x;
    const int ip  = tid / 32;
    const int il  = tid - 32*ip;
    const int is  = 8*ip + il/16;

    dst_type * y = dst_blk + 128*ip + il;

    const float d = x->d;

    const uint8_t * ql = x->ql + 64*ip + il;
    const uint8_t   qh = x->qh[32*ip + il];
    const int8_t  * sc = x->scales + is;

    y[ 0] = (dst_type)(d * sc[0] * ((int8_t)((ql[ 0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
    y[32] = (dst_type)(d * sc[2] * ((int8_t)((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
    y[64] = (dst_type)(d * sc[4] * ((int8_t)((ql[ 0]  >> 4) | (((qh >> 4) & 3) << 4)) - 32));
    y[96] = (dst_type)(d * sc[6] * ((int8_t)((ql[32]  >> 4) | (((qh >> 6) & 3) << 4)) - 32));
}

template<typename dst_type>
static void ggml_cpy_q6_K_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02,
    const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12,
    const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
    cudaStream_t stream) {
    const int64_t num_blocks = ne / QK_K;
    GGML_ASSERT(num_blocks > 0 && num_blocks < UINT_MAX);
    cpy_q6_K<dst_type><<<num_blocks, 64, 0, stream>>>(
        cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03,
        ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

// IQ4_XS -> F32/BF16: 32 threads per block, each block processes one IQ4_XS super-block (256 elements)
template<typename dst_type>
static __global__ void cpy_iq4_xs(const char * cx, char * cdst, const int64_t ne,
                                       const int64_t ne00, const int64_t ne01, const int64_t ne02,
                                       const int64_t nb00, const int64_t nb01, const int64_t nb02,
                                       const int64_t nb03, const int64_t ne10, const int64_t ne11,
                                       const int64_t ne12, const int64_t nb10, const int64_t nb11,
                                       const int64_t nb12, const int64_t nb13) {
    const int64_t i_blk = blockIdx.x;
    const int64_t i_elem = i_blk * QK_K;

    if (i_elem >= ne) return;

    const int64_t i03 = i_elem / (ne00 * ne01 * ne02);
    const int64_t i02 = (i_elem - i03*ne00*ne01*ne02) / (ne00*ne01);
    const int64_t i01 = (i_elem - i03*ne00*ne01*ne02 - i02*ne01*ne00) / ne00;
    const int64_t i00 = i_elem - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
    const char * src_blk = cx + (i00/QK_K)*nb00 + i01*nb01 + i02*nb02 + i03*nb03;

    const int64_t i13 = i_elem / (ne10 * ne11 * ne12);
    const int64_t i12 = (i_elem - i13*ne10*ne11*ne12) / (ne10*ne11);
    const int64_t i11 = (i_elem - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
    const int64_t i10 = i_elem - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
    dst_type * dst_blk = (dst_type *)(cdst + i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13);

    const block_iq4_xs * x = (const block_iq4_xs *)src_blk;

    // Same decomposition as dequantize_block_iq4_xs: 32 threads
    const int tid = threadIdx.x;
    const int il  = tid / 8;  // 0...3
    const int ib  = tid % 8;  // 0...7

    const float d = (float)x->d * ((((x->scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((x->scales_h >> 2*ib) & 3) << 4)) - 32);
    const uint8_t * q4 = x->qs + 16*ib + 4*il;

    for (int j = 0; j < 4; ++j) {
        dst_blk[32*ib + 4*il + j +  0] = (dst_type)(d * kvalues_iq4nl[q4[j] & 0xf]);
        dst_blk[32*ib + 4*il + j + 16] = (dst_type)(d * kvalues_iq4nl[q4[j] >>  4]);
    }
}

template<typename dst_type>
static void ggml_cpy_iq4_xs_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02,
    const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12,
    const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
    cudaStream_t stream) {
    const int64_t num_blocks = ne / QK_K;
    GGML_ASSERT(num_blocks > 0 && num_blocks < UINT_MAX);
    cpy_iq4_xs<dst_type><<<num_blocks, 32, 0, stream>>>(
        cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03,
        ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

// Q8_0 -> F32/BF16/F16 (contiguous fast path): 256 threads, grid-stride loop, no index math.
// Each warp (32 threads) dequantizes one Q8_0 block. ~5-8x faster than the general path
// by eliminating per-block 4D index decomposition and using higher occupancy.
template<typename dst_type>
static __global__ void cpy_q8_0_contiguous(
        const block_q8_0 * __restrict__ src,
        dst_type *          __restrict__ dst,
        const int64_t                    n_blocks) {
    const int lane         = threadIdx.x % QK8_0;
    const int warps_per_tb = blockDim.x / QK8_0;
    const int warp_id      = threadIdx.x / QK8_0;

    for (int64_t blk = (int64_t)blockIdx.x * warps_per_tb + warp_id;
         blk < n_blocks;
         blk += (int64_t)gridDim.x * warps_per_tb) {
        const float d = __half2float(src[blk].d);
        dst[blk * QK8_0 + lane] = (dst_type)(d * (float)src[blk].qs[lane]);
    }
}

template<typename dst_type>
static void ggml_cpy_q8_0_contiguous_cuda(
        const char * cx, char * cdst, const int64_t ne, cudaStream_t stream) {
    const int64_t n_blocks = ne / QK8_0;
    GGML_ASSERT(n_blocks > 0);

    constexpr int threads = 256;
    constexpr int warps   = threads / QK8_0;  // 8 warps per thread block
    const int grid = (int)min((n_blocks + warps - 1) / warps, (int64_t)1024);

    cpy_q8_0_contiguous<dst_type><<<grid, threads, 0, stream>>>(
        (const block_q8_0 *)cx, (dst_type *)cdst, n_blocks);
}

// NF4 lookup table for dequantization
__device__ static const float nf4_cpy_table[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

template<typename dst_type>
static __global__ void cpy_nf4_contiguous(
        const block_nf4 * __restrict__ src,
        dst_type *        __restrict__ dst,
        const int64_t                  n_blocks) {
    // Each warp handles one block (64 elements, 32 threads × 2 elements each)
    const int lane         = threadIdx.x % (QK_NF4/2);  // 0..31
    const int warps_per_tb = blockDim.x / (QK_NF4/2);
    const int warp_id      = threadIdx.x / (QK_NF4/2);

    for (int64_t blk = (int64_t)blockIdx.x * warps_per_tb + warp_id;
         blk < n_blocks;
         blk += (int64_t)gridDim.x * warps_per_tb) {
        const float d = __half2float(src[blk].d);
        const uint8_t byte = src[blk].qs[lane];
        dst[blk * QK_NF4 + 2*lane + 0] = (dst_type)(nf4_cpy_table[byte & 0x0F] * d);
        dst[blk * QK_NF4 + 2*lane + 1] = (dst_type)(nf4_cpy_table[byte >> 4]    * d);
    }
}

template<typename dst_type>
static void ggml_cpy_nf4_contiguous_cuda(
        const char * cx, char * cdst, const int64_t ne, cudaStream_t stream) {
    const int64_t n_blocks = ne / QK_NF4;
    GGML_ASSERT(n_blocks > 0);

    constexpr int threads = 256;
    constexpr int warps   = threads / (QK_NF4/2);  // 8 warps per thread block
    const int grid = (int)min((n_blocks + warps - 1) / warps, (int64_t)1024);

    cpy_nf4_contiguous<dst_type><<<grid, threads, 0, stream>>>(
        (const block_nf4 *)cx, (dst_type *)cdst, n_blocks);
}

// TQ3_0: Uniform 3-bit quantization. val = (idx - 4) * d.
template<typename dst_type>
static __global__ void cpy_tq3_0_contiguous(
        const block_tq3_0 * __restrict__ src,
        dst_type *           __restrict__ dst,
        const int64_t                     n_blocks) {
    const int lane         = threadIdx.x % QK_TQ3_0;
    const int warps_per_tb = blockDim.x / QK_TQ3_0;
    const int warp_id      = threadIdx.x / QK_TQ3_0;

    for (int64_t blk = (int64_t)blockIdx.x * warps_per_tb + warp_id;
         blk < n_blocks;
         blk += (int64_t)gridDim.x * warps_per_tb) {
        const float d = __half2float(src[blk].d);
        const int j = lane;
        const uint8_t lo = (src[blk].qs[j/4] >> (2*(j%4))) & 0x3;
        const uint8_t hi = (src[blk].qh[j/8] >> (j%8)) & 0x1;
        const int idx = (int)(lo | (hi << 2));
        dst[blk * QK_TQ3_0 + j] = (dst_type)(((float)idx - 3.5f) * d);
    }
}

template<typename dst_type>
static void ggml_cpy_tq3_0_contiguous_cuda(
        const char * cx, char * cdst, const int64_t ne, cudaStream_t stream) {
    const int64_t n_blocks = ne / QK_TQ3_0;
    GGML_ASSERT(n_blocks > 0);

    constexpr int threads = 256;
    constexpr int warps   = threads / QK_TQ3_0;  // 8 warps per thread block
    const int grid = (int)min((n_blocks + warps - 1) / warps, (int64_t)1024);

    cpy_tq3_0_contiguous<dst_type><<<grid, threads, 0, stream>>>(
        (const block_tq3_0 *)cx, (dst_type *)cdst, n_blocks);
}

// Q8_0 -> F32/BF16 (general path): handles non-contiguous tensors with stride-based addressing.
// 32 threads per block, each block processes one Q8_0 block (32 elements).
template<typename dst_type>
static __global__ void cpy_q8_0(const char * cx, char * cdst, const int64_t ne,
                                     const int64_t ne00, const int64_t ne01, const int64_t ne02,
                                     const int64_t nb00, const int64_t nb01, const int64_t nb02,
                                     const int64_t nb03, const int64_t ne10, const int64_t ne11,
                                     const int64_t ne12, const int64_t nb10, const int64_t nb11,
                                     const int64_t nb12, const int64_t nb13) {
    const int64_t i_blk = blockIdx.x;
    const int64_t i_elem = i_blk * QK8_0;

    if (i_elem >= ne) return;

    const int64_t i03 = i_elem / (ne00 * ne01 * ne02);
    const int64_t i02 = (i_elem - i03*ne00*ne01*ne02) / (ne00*ne01);
    const int64_t i01 = (i_elem - i03*ne00*ne01*ne02 - i02*ne01*ne00) / ne00;
    const int64_t i00 = i_elem - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
    const char * src_blk = cx + (i00/QK8_0)*nb00 + i01*nb01 + i02*nb02 + i03*nb03;

    const int64_t i13 = i_elem / (ne10 * ne11 * ne12);
    const int64_t i12 = (i_elem - i13*ne10*ne11*ne12) / (ne10*ne11);
    const int64_t i11 = (i_elem - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
    const int64_t i10 = i_elem - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
    dst_type * dst_blk = (dst_type *)(cdst + i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13);

    const block_q8_0 * x = (const block_q8_0 *)src_blk;
    const float d = x->d;
    const int tid = threadIdx.x;

    dst_blk[tid] = (dst_type)(d * x->qs[tid]);
}

template<typename dst_type>
static void ggml_cpy_q8_0_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02,
    const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12,
    const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
    cudaStream_t stream) {
    const int64_t num_blocks = ne / QK8_0;
    GGML_ASSERT(num_blocks > 0 && num_blocks < UINT_MAX);
    cpy_q8_0<dst_type><<<num_blocks, 32, 0, stream>>>(
        cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03,
        ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

static void ggml_cpy_f32_iq4_nl_cuda(
    const char * cx, char * cdst, const int64_t ne,
    const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t nb00, const int64_t nb01, const int64_t nb02,
    const int64_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13, cudaStream_t stream) {

    GGML_ASSERT(ne % QK4_NL == 0);
    const int64_t num_blocks = (ne/QK4_NL + CUDA_CPY_BLOCK_SIZE - 1) / CUDA_CPY_BLOCK_SIZE;
    GGML_ASSERT(num_blocks <= INT_MAX);
    cpy_f32_q<cpy_blck_f32_iq4_nl, QK4_NL><<<num_blocks, CUDA_CPY_BLOCK_SIZE, 0, stream>>>
        (cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13);
}

// check if a same-type copy reduces to a 2D strided copy (height rows of width
// contiguous bytes), so it can use cudaMemcpy2DAsync instead of the scalar kernel
static bool ggml_cuda_cpy_as_memcpy_2d(const ggml_tensor * src0, const ggml_tensor * src1,
        size_t & width, size_t & height, size_t & spitch, size_t & dpitch) {
    // require matching shape: a reshaped copy maps elements by flat order, which the
    // prefix walk below does not handle
    if (src0->type != src1->type || !ggml_are_same_shape(src0, src1)) {
        return false;
    }

    // grow the contiguous prefix block shared by both tensors
    size_t block_nb = ggml_element_size(src0);
    int d = 0;
    for (; d < GGML_MAX_DIMS; ++d) {
        if (src0->nb[d] != block_nb || src1->nb[d] != block_nb) {
            break;
        }
        block_nb *= src0->ne[d];
    }

    // d == 0: nothing contiguous; d == GGML_MAX_DIMS: fully contiguous (handled by memcpy)
    if (d == 0 || d == GGML_MAX_DIMS) {
        return false;
    }

    // dim d carries the rows; everything above it must be a single element
    for (int i = d + 1; i < GGML_MAX_DIMS; ++i) {
        if (src0->ne[i] != 1) {
            return false;
        }
    }

    width  = block_nb;
    height = src0->ne[d];
    spitch = src0->nb[d];
    dpitch = src1->nb[d];

    return spitch >= width && dpitch >= width;
}

void ggml_cuda_cpy(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1) {
    const int64_t ne = ggml_nelements(src0);
    GGML_ASSERT(ne == ggml_nelements(src1));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];

    //GGML_ASSERT(src0->ne[3] == 1);

    const int64_t nb00 = src0->nb[0];
    const int64_t nb01 = src0->nb[1];
    const int64_t nb02 = src0->nb[2];
    const int64_t nb03 = src0->nb[3];

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];

    //GGML_ASSERT(src1->ne[3] == 1);

    const int64_t nb10 = src1->nb[0];
    const int64_t nb11 = src1->nb[1];
    const int64_t nb12 = src1->nb[2];
    const int64_t nb13 = src1->nb[3];

    cudaStream_t main_stream = ctx.stream();

    char * src0_ddc = (char *) src0->data;
    char * src1_ddc = (char *) src1->data;

    const bool contiguous_srcs = ggml_is_contiguous(src0) && ggml_is_contiguous(src1);
    const bool can_be_transposed = nb01 == (int64_t)ggml_element_size(src0) &&
        src0->ne[3] == 1 && nb02 == ne00 * ne01 * (int64_t)ggml_element_size(src0) &&
        ggml_is_contiguous(src1);

    size_t mc_width = 0, mc_height = 0, mc_spitch = 0, mc_dpitch = 0;

    if (src0->type == src1->type && contiguous_srcs) {
        GGML_ASSERT(ggml_nbytes(src0) == ggml_nbytes(src1));
#if defined(GGML_USE_MUSA) && defined(GGML_MUSA_MUDNN_COPY)
        if (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) {
            CUDA_CHECK(mudnnMemcpyAsync(ctx, src1, src0));
        } else
#endif // GGML_USE_MUSA && GGML_MUSA_MUDNN_COPY
        {
            CUDA_CHECK(cudaMemcpyAsync(src1_ddc, src0_ddc, ggml_nbytes(src0), cudaMemcpyDeviceToDevice, main_stream));
        }
    } else if (ggml_cuda_cpy_as_memcpy_2d(src0, src1, mc_width, mc_height, mc_spitch, mc_dpitch)) {
        CUDA_CHECK(cudaMemcpy2DAsync(src1_ddc, mc_dpitch, src0_ddc, mc_spitch,
                                     mc_width, mc_height, cudaMemcpyDeviceToDevice, main_stream));
    } else if (src0->type == GGML_TYPE_F8_E4M3 && src1->type == GGML_TYPE_F8_E4M3) {
        ggml_cpy_scalar_cuda<uint8_t, uint8_t>
            (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F8_E4M3) {
        if (contiguous_srcs) {
            ggml_cpy_scalar_contiguous_cuda<float, ggml_fp8_e4m3_t>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_scalar_cuda<float, ggml_fp8_e4m3_t>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F8_E4M3) {
        if (contiguous_srcs) {
            ggml_cpy_scalar_contiguous_cuda<half, ggml_fp8_e4m3_t>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_scalar_cuda<half, ggml_fp8_e4m3_t>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F8_E4M3) {
        if (contiguous_srcs) {
            ggml_cpy_scalar_contiguous_cuda<nv_bfloat16, ggml_fp8_e4m3_t>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_scalar_cuda<nv_bfloat16, ggml_fp8_e4m3_t>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F8_E4M3 && src1->type == GGML_TYPE_F32) {
        if (contiguous_srcs) {
            ggml_cpy_scalar_contiguous_cuda<ggml_fp8_e4m3_t, float>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_scalar_cuda<ggml_fp8_e4m3_t, float>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        if (can_be_transposed) {
            ggml_cpy_scalar_cuda<float, float, true>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        } else {
            ggml_cpy_scalar_cuda<float, float>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_BF16) {
        if (contiguous_srcs) {
            ggml_cpy_scalar_contiguous_cuda<float, nv_bfloat16>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_scalar_cuda<float, nv_bfloat16>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F16) {
        if (contiguous_srcs) {
            ggml_cpy_scalar_contiguous_cuda<float, half>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_scalar_cuda<float, half>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_Q8_0) {
        ggml_cpy_f32_q8_0_cuda
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32) {
        if (contiguous_srcs) {
            ggml_cpy_q8_0_contiguous_cuda<float>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_q8_0_cuda<float>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_BF16) {
        if (contiguous_srcs) {
            ggml_cpy_q8_0_contiguous_cuda<nv_bfloat16>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_q8_0_cuda<nv_bfloat16>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F16) {
        if (contiguous_srcs) {
            ggml_cpy_q8_0_contiguous_cuda<half>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_q8_0_cuda<half>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_MXFP4 && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 || src1->type == GGML_TYPE_F16)) {
        // MXFP4 uses QK_K=256 super-blocks. Use the convert.cu dequant path.
        if (contiguous_srcs) {
            if (src1->type == GGML_TYPE_F32) {
                auto fn = ggml_get_to_fp32_cuda(GGML_TYPE_MXFP4);
                GGML_ASSERT(fn);
                fn(src0_ddc, (float *)src1_ddc, ne, main_stream);
            } else if (src1->type == GGML_TYPE_BF16) {
                auto fn = ggml_get_to_bf16_cuda(GGML_TYPE_MXFP4);
                GGML_ASSERT(fn);
                fn(src0_ddc, (nv_bfloat16 *)src1_ddc, ne, main_stream);
            } else {
                auto fn = ggml_get_to_fp16_cuda(GGML_TYPE_MXFP4);
                GGML_ASSERT(fn);
                fn(src0_ddc, (half *)src1_ddc, ne, main_stream);
            }
        } else {
            GGML_ABORT("MXFP4 non-contiguous copy not implemented");
        }
    } else if (src0->type == GGML_TYPE_NF4 && src1->type == GGML_TYPE_F32) {
        if (contiguous_srcs) {
            ggml_cpy_nf4_contiguous_cuda<float>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            GGML_ABORT("NF4 non-contiguous copy not implemented");
        }
    } else if (src0->type == GGML_TYPE_NF4 && src1->type == GGML_TYPE_BF16) {
        if (contiguous_srcs) {
            ggml_cpy_nf4_contiguous_cuda<nv_bfloat16>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            GGML_ABORT("NF4 non-contiguous copy not implemented");
        }
    } else if (src0->type == GGML_TYPE_NF4 && src1->type == GGML_TYPE_F16) {
        if (contiguous_srcs) {
            ggml_cpy_nf4_contiguous_cuda<half>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            GGML_ABORT("NF4 non-contiguous copy not implemented");
        }
    } else if (src0->type == GGML_TYPE_TQ3_0 && src1->type == GGML_TYPE_F32) {
        if (contiguous_srcs) {
            ggml_cpy_tq3_0_contiguous_cuda<float>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            GGML_ABORT("TQ3_0 non-contiguous copy not implemented");
        }
    } else if (src0->type == GGML_TYPE_TQ3_0 && src1->type == GGML_TYPE_BF16) {
        if (contiguous_srcs) {
            ggml_cpy_tq3_0_contiguous_cuda<nv_bfloat16>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            GGML_ABORT("TQ3_0 non-contiguous copy not implemented");
        }
    } else if (src0->type == GGML_TYPE_TQ3_0 && src1->type == GGML_TYPE_F16) {
        if (contiguous_srcs) {
            ggml_cpy_tq3_0_contiguous_cuda<half>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            GGML_ABORT("TQ3_0 non-contiguous copy not implemented");
        }
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_Q4_0) {
        ggml_cpy_f32_q4_0_cuda
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q4_0 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q4_0_f32_cuda
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_Q4_1) {
        ggml_cpy_f32_q4_1_cuda
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q4_1 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q4_1_f32_cuda
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_Q5_0) {
        ggml_cpy_f32_q5_0_cuda
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_0 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q5_0_f32_cuda
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_IQ4_NL) {
        ggml_cpy_f32_iq4_nl_cuda
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_Q5_1) {
        ggml_cpy_f32_q5_1_cuda
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_1 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q5_1_f32_cuda
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q4_K && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q4_K_cuda<float>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q4_K && src1->type == GGML_TYPE_BF16) {
        ggml_cpy_q4_K_cuda<nv_bfloat16>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_K && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q5_K_cuda<float>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_K && src1->type == GGML_TYPE_BF16) {
        ggml_cpy_q5_K_cuda<nv_bfloat16>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q6_K && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q6_K_cuda<float>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q6_K && src1->type == GGML_TYPE_BF16) {
        ggml_cpy_q6_K_cuda<nv_bfloat16>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_IQ4_XS && src1->type == GGML_TYPE_F32) {
        ggml_cpy_iq4_xs_cuda<float>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_IQ4_XS && src1->type == GGML_TYPE_BF16) {
        ggml_cpy_iq4_xs_cuda<nv_bfloat16>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16) {
        if (can_be_transposed) {
            ggml_cpy_scalar_cuda<half, half, true>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        } else {
            ggml_cpy_scalar_cuda<half, half>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_BF16) {
        if (contiguous_srcs) {
            ggml_cpy_scalar_contiguous_cuda<half, nv_bfloat16>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_scalar_cuda<half, nv_bfloat16>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32) {
        if (contiguous_srcs) {
            ggml_cpy_scalar_contiguous_cuda<half, float>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_scalar_cuda<half, float>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16) {
        if (can_be_transposed) {
            ggml_cpy_scalar_cuda<nv_bfloat16, nv_bfloat16, true>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        } else {
            ggml_cpy_scalar_cuda<nv_bfloat16, nv_bfloat16>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F16) {
        if (contiguous_srcs) {
            ggml_cpy_scalar_contiguous_cuda<nv_bfloat16, half>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_scalar_cuda<nv_bfloat16, half>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32) {
        if (contiguous_srcs) {
            ggml_cpy_scalar_contiguous_cuda<nv_bfloat16, float>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_scalar_cuda<nv_bfloat16, float>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32) {
        if (can_be_transposed) {
            ggml_cpy_scalar_cuda<int32_t, int32_t, true>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        } else {
            ggml_cpy_scalar_cuda<int32_t, int32_t>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_I16 && src1->type == GGML_TYPE_I16) {
        if (can_be_transposed) {
            ggml_cpy_scalar_cuda<int16_t, int16_t, true>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        } else {
            ggml_cpy_scalar_cuda<int16_t, int16_t>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I32) {
        if (contiguous_srcs) {
            ggml_cpy_scalar_contiguous_cuda<float, int32_t>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_scalar_cuda<float, int32_t>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_F32) {
        if (contiguous_srcs) {
            ggml_cpy_scalar_contiguous_cuda<int32_t, float>
                (src0_ddc, src1_ddc, ne, main_stream);
        } else {
            ggml_cpy_scalar_cuda<int32_t, float>
                (src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
        }
    } else if ((src0->type == GGML_TYPE_OSCAR2 || src0->type == GGML_TYPE_TQ2_QJL || src0->type == GGML_TYPE_TQ3_QJL) &&
               (src1->type == src0->type || src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32)) {
        ggml_cuda_cpy_kv_compress(ctx, src0, src1);
    } else {
        GGML_ABORT("%s: unsupported type combination (%s to %s)\n", __func__,
                ggml_type_name(src0->type), ggml_type_name(src1->type));
    }
}

void ggml_cuda_dup(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    ggml_cuda_cpy(ctx, src0, dst);
}
