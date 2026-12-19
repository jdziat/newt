#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "binbcast.cuh"
#include "convert.cuh"
#include <cstdint>
#include <utility>

template<typename T, size_t>
using type_for_index = T;

static __device__ __forceinline__ float op_repeat(const float a, const float b) {
    return b;
    GGML_UNUSED(a);
}

static __device__ __forceinline__ float op_add(const float a, const float b) {
    return a + b;
}

static __device__ __forceinline__ float op_sub(const float a, const float b) {
    return a - b;
}

static __device__ __forceinline__ float op_mul(const float a, const float b) {
    return a * b;
}

static __device__ __forceinline__ float op_div(const float a, const float b) {
    return a / b;
}

template <float (*bin_op)(const float, const float),
          typename src0_t,
          typename src1_t,
          typename dst_t,
          typename... src1_ptrs>
static __global__ void k_bin_bcast(const src0_t *         src0,
                                   const src1_t *         src1,
                                   dst_t *                dst,
                                   const uint32_t         ne0,
                                   const uint32_t         ne1,
                                   const uint32_t         ne2,
                                   const uint3            ne3,
                                   const uint3            ne10,
                                   const uint3            ne11,
                                   const uint3            ne12,
                                   const uint3            ne13,
                                 /*const uint32_t         s0,*/
                                   const uint32_t         s1,
                                   const uint32_t         s2,
                                   const uint32_t         s3,
                                   const uint32_t         s00,
                                   const uint32_t         s01,
                                   const uint32_t         s02,
                                   const uint32_t         s03,
                                   const uint32_t         s10,
                                   const uint32_t         s11,
                                   const uint32_t         s12,
                                   const uint32_t         s13,
                                   src1_ptrs... src1s) {
    ggml_cuda_pdl_lc();
    const uint32_t i0s = blockDim.x * blockIdx.x + threadIdx.x;
    const uint32_t i1  = (blockDim.y * blockIdx.y + threadIdx.y);
    const uint32_t i2  = fastdiv((blockDim.z * blockIdx.z + threadIdx.z), ne3);
    const uint32_t i3  = (blockDim.z * blockIdx.z + threadIdx.z) - (i2 * ne3.z);

    if (i0s >= ne0 || i1 >= ne1 || i2 >= ne2 || i3 >= ne3.z) {
        return;
    }

    const uint32_t i11 = fastmodulo(i1, ne11);
    const uint32_t i12 = fastmodulo(i2, ne12);
    const uint32_t i13 = fastmodulo(i3, ne13);

    const size_t i_src0 = size_t( i3)*s03 + size_t( i2)*s02 + size_t( i1)*s01;
    const size_t i_src1 = size_t(i13)*s13 + size_t(i12)*s12 + size_t(i11)*s11;
    const size_t i_dst  = size_t( i3)*s3  + size_t( i2)*s2  + size_t( i1)*s1;

    const src0_t * src0_row = src0 ? (src0 + i_src0) : nullptr;
    dst_t * dst_row = dst + i_dst;

    const uint32_t s0 = blockDim.x * gridDim.x;

    ggml_cuda_pdl_sync();
    for (uint32_t i0 = i0s; i0 < ne0; i0 += s0) {
        const uint32_t i10 = fastmodulo(i0, ne10);

        float result = src0_row ? ggml_cuda_cast<float>(src0_row[size_t(i0)*s00]) : 0.0f;
        if constexpr (sizeof...(src1_ptrs) > 0) {
            result = (..., (result = bin_op(result, ggml_cuda_cast<float>(src1s[i_src1 + size_t(i10)*s10]))));
        } else {
            result = bin_op(result, ggml_cuda_cast<float>(src1[i_src1 + size_t(i10)*s10]));
        }

        dst_row[i0] = ggml_cuda_cast<dst_t>(result);

        // protect i0 from overflow
        if (ne0 - i0 <= s0) {
           break;
        }
    }
}

template <float (*bin_op)(const float, const float),
          typename src0_t,
          typename src1_t,
          typename dst_t,
          typename... src1_ptrs>
static __global__ void k_bin_bcast_unravel(const src0_t *         src0,
                                           const src1_t *         src1,
                                           dst_t *                dst,
                                           const uint3            ne0,
                                           const uint3            ne1,
                                           const uint3            ne2,
                                           const uint32_t         ne3,
                                           const uint3            prod_012,
                                           const uint3            prod_01,
                                           const uint3            ne10,
                                           const uint3            ne11,
                                           const uint3            ne12,
                                           const uint3            ne13,
                                         /*const int              s0,*/
                                           const uint32_t         s1,
                                           const uint32_t         s2,
                                           const uint32_t         s3,
                                           const uint32_t         s00,
                                           const uint32_t         s01,
                                           const uint32_t         s02,
                                           const uint32_t         s03,
                                           const uint32_t         s10,
                                           const uint32_t         s11,
                                           const uint32_t         s12,
                                           const uint32_t         s13,
                                           src1_ptrs... src1s) {
    const uint32_t i  = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = fastdiv(i, prod_012);
    const uint32_t i2 = fastdiv(i - i3 * prod_012.z, prod_01);
    const uint32_t i1 = fastdiv(i - i3 * prod_012.z - i2 * prod_01.z, ne0);
    const uint32_t i0 = i - i3 * prod_012.z - i2 * prod_01.z - i1 * ne0.z;

    if (i0 >= ne0.z || i1 >= ne1.z || i2 >= ne2.z || i3 >= ne3) {
        return;
    }

    const uint32_t i11 = fastmodulo(i1, ne11);
    const uint32_t i12 = fastmodulo(i2, ne12);
    const uint32_t i13 = fastmodulo(i3, ne13);

    const size_t i_src0 = size_t( i3)*s03 + size_t( i2)*s02 + size_t( i1)*s01;
    const size_t i_src1 = size_t(i13)*s13 + size_t(i12)*s12 + size_t(i11)*s11;
    const size_t i_dst  = size_t( i3)*s3  + size_t( i2)*s2  + size_t( i1)*s1;

    const src0_t * src0_row = src0 ? (src0 + i_src0) : nullptr;
    dst_t * dst_row = dst + i_dst;

    const uint32_t i10 = fastmodulo(i0, ne10);

    ggml_cuda_pdl_sync();
    float result = src0_row ? ggml_cuda_cast<float>(src0_row[size_t(i0)*s00]) : 0.0f;
    if constexpr (sizeof...(src1_ptrs) > 0) {
        result = (..., (result = bin_op(result, ggml_cuda_cast<float>(src1s[i_src1 + size_t(i10)*s10]))));
    } else {
        result = bin_op(result, ggml_cuda_cast<float>(src1[i_src1 + size_t(i10)*s10]));
    }

    dst_row[i0] = ggml_cuda_cast<dst_t>(result);
}

struct bin_bcast_config {
    static constexpr int block_size = 128;

    dim3 block_nums, block_dims;
    int64_t ne0, ne1, ne2, ne3;
    uint3 ne10, ne11, ne12, ne13;
    size_t s1, s2, s3, s00, s01, s02, s03, s10, s11, s12, s13;
};

static bin_bcast_config get_bin_bcast_config(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
                                              size_t size0, size_t size1, size_t size_dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    int nr0 = ne10 / ne0;
    int nr1 = ne11 / ne1;
    int nr2 = ne12 / ne2;
    int nr3 = ne13 / ne3;

    int nr[4] = { nr0, nr1, nr2, nr3 };

    int64_t cne[]  = { ne0, ne1, ne2, ne3 };
    int64_t cne0[] = { ne00, ne01, ne02, ne03 };
    int64_t cne1[] = { ne10, ne11, ne12, ne13 };

    size_t cnb[]  = { nb0, nb1, nb2, nb3 };
    size_t cnb0[] = { nb00, nb01, nb02, nb03 };
    size_t cnb1[] = { nb10, nb11, nb12, nb13 };

    auto collapse = [](int64_t cne[]) {
        cne[0] *= cne[1];
        cne[1] = cne[2];
        cne[2] = cne[3];
        cne[3] = 1;
    };

    auto collapse_nb = [](size_t cnb[], const int64_t cne[]) {
        cnb[1] *= cne[1];
        cnb[2] *= cne[2];
        cnb[3] *= cne[3];
    };

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && !ggml_is_permuted(src0) && !ggml_is_permuted(src1)) {
        for (int i = 0; i < 4; i++) {
            if (nr[i] != 1) {
                break;
            }
            if (i > 0) {
                collapse_nb(cnb, cne);
                collapse_nb(cnb0, cne0);
                collapse_nb(cnb1, cne1);
                collapse(cne);
                collapse(cne0);
                collapse(cne1);
            }
        }
    }

    {
        int64_t ne0 = cne[0];
        int64_t ne1 = cne[1];
        int64_t ne2 = cne[2];
        int64_t ne3 = cne[3];

        size_t nb0 = cnb[0];
        size_t nb1 = cnb[1];
        size_t nb2 = cnb[2];
        size_t nb3 = cnb[3];

        size_t nb00 = cnb0[0];
        size_t nb01 = cnb0[1];
        size_t nb02 = cnb0[2];
        size_t nb03 = cnb0[3];

        size_t nb10 = cnb1[0];
        size_t nb11 = cnb1[1];
        size_t nb12 = cnb1[2];
        size_t nb13 = cnb1[3];

        size_t s1 = nb1 / size_dst;
        size_t s2 = nb2 / size_dst;
        size_t s3 = nb3 / size_dst;

        size_t s10 = nb10 / size1;
        size_t s11 = nb11 / size1;
        size_t s12 = nb12 / size1;
        size_t s13 = nb13 / size1;

        size_t s00 = nb00 / size0;
        size_t s01 = nb01 / size0;
        size_t s02 = nb02 / size0;
        size_t s03 = nb03 / size0;

        // the index of a dim of size 1 is always 0, so its stride is never applied,
        // but after collapsing contiguous dims it can be the whole tensor size and exceed 32 bits
        if (cne0[1] == 1) { s01 = 0; }
        if (cne0[2] == 1) { s02 = 0; }
        if (cne0[3] == 1) { s03 = 0; }
        if (cne1[1] == 1) { s11 = 0; }
        if (cne1[2] == 1) { s12 = 0; }
        if (cne1[3] == 1) { s13 = 0; }
        if (ne1 == 1) { s1 = 0; }
        if (ne2 == 1) { s2 = 0; }
        if (ne3 == 1) { s3 = 0; }

        GGML_ASSERT(ne0 <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(ne1 <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(ne2 <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(ne3 <= std::numeric_limits<uint32_t>::max());

        GGML_ASSERT(s1  <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(s2  <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(s3  <= std::numeric_limits<uint32_t>::max());

        GGML_ASSERT(s00 <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(s01 <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(s02 <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(s03 <= std::numeric_limits<uint32_t>::max());

        GGML_ASSERT(s10 <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(s11 <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(s12 <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(s13 <= std::numeric_limits<uint32_t>::max());

        GGML_ASSERT(cne1[0] <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(cne1[1] <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(cne1[2] <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(cne1[3] <= std::numeric_limits<uint32_t>::max());

        GGML_ASSERT(nb0 % size_dst == 0);
        GGML_ASSERT(nb1 % size_dst == 0);
        GGML_ASSERT(nb2 % size_dst == 0);
        GGML_ASSERT(nb3 % size_dst == 0);

        GGML_ASSERT(nb00 % size0 == 0);
        GGML_ASSERT(nb01 % size0 == 0);
        GGML_ASSERT(nb02 % size0 == 0);
        GGML_ASSERT(nb03 % size0 == 0);

        GGML_ASSERT(nb10 % size1 == 0);
        GGML_ASSERT(nb11 % size1 == 0);
        GGML_ASSERT(nb12 % size1 == 0);
        GGML_ASSERT(nb13 % size1 == 0);

        GGML_ASSERT(ne2 * ne3 <= std::numeric_limits<unsigned int>::max());

        constexpr int block_size = bin_bcast_config::block_size;

        int64_t hne0 = std::max(ne0 / 2LL, 1LL);

        dim3 block_dims;
        block_dims.x = std::min<unsigned int>(hne0, block_size);
        block_dims.y = std::min<unsigned int>(ne1, block_size / block_dims.x);
        block_dims.z = std::min(std::min<unsigned int>(ne2 * ne3, block_size / block_dims.x / block_dims.y), 64U);

        dim3 block_nums((hne0 + block_dims.x - 1) / block_dims.x, (ne1 + block_dims.y - 1) / block_dims.y,
                        (ne2 * ne3 + block_dims.z - 1) / block_dims.z);

        const uint3 ne10 = init_fastdiv_values((uint32_t) cne1[0]);
        const uint3 ne11 = init_fastdiv_values((uint32_t) cne1[1]);
        const uint3 ne12 = init_fastdiv_values((uint32_t) cne1[2]);
        const uint3 ne13 = init_fastdiv_values((uint32_t) cne1[3]);

        return {block_nums, block_dims, ne0, ne1, ne2, ne3, ne10, ne11, ne12, ne13,
                s1, s2, s3, s00, s01, s02, s03, s10, s11, s12, s13};
    }
}

template <float (*bin_op)(const float, const float), typename src0_t, typename src1_t, typename dst_t, size_t... I>
static void launch_bin_bcast_pack(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                                  const src0_t * src0_dd, const src1_t * src1_dd, dst_t * dst_dd,
                                  cudaStream_t stream, std::index_sequence<I...>) {
    constexpr int block_size = bin_bcast_config::block_size;
    const bin_bcast_config cfg = get_bin_bcast_config(src0, src1, dst, sizeof(src0_t), sizeof(src1_t), sizeof(dst_t));

    if (cfg.block_nums.z > 65535 || cfg.block_nums.y > 65535) {
        const int64_t block_num = (cfg.ne0 * cfg.ne1 * cfg.ne2 * cfg.ne3 + block_size - 1) / block_size;

        GGML_ASSERT(block_num                   <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(block_num * block_size      <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(cfg.ne0 * cfg.ne1           <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(cfg.ne0 * cfg.ne1 * cfg.ne2 <= std::numeric_limits<uint32_t>::max());

        const uint3 prod_012    = init_fastdiv_values((uint32_t) (cfg.ne0 * cfg.ne1 * cfg.ne2));
        const uint3 prod_01     = init_fastdiv_values((uint32_t) (cfg.ne0 * cfg.ne1));
        const uint3 ne0_fastdiv = init_fastdiv_values((uint32_t) cfg.ne0);
        const uint3 ne1_fastdiv = init_fastdiv_values((uint32_t) cfg.ne1);
        const uint3 ne2_fastdiv = init_fastdiv_values((uint32_t) cfg.ne2);

        {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)block_num, block_size, 0, stream);
            ggml_cuda_kernel_launch(k_bin_bcast_unravel<bin_op, src0_t, src1_t, dst_t, type_for_index<const src1_t *, I>...>, launch_params,
                src0_dd, src1_dd, dst_dd, ne0_fastdiv, ne1_fastdiv, ne2_fastdiv, cfg.ne3, prod_012, prod_01,
                cfg.ne10, cfg.ne11, cfg.ne12, cfg.ne13,
                cfg.s1,  cfg.s2,  cfg.s3,
                cfg.s00, cfg.s01, cfg.s02, cfg.s03,
                cfg.s10, cfg.s11, cfg.s12, cfg.s13, (const src1_t *) dst->src[I + 1]->data...);
        }
    } else {
        GGML_ASSERT(int64_t(cfg.block_nums.x) * cfg.block_dims.x <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(int64_t(cfg.block_nums.y) * cfg.block_dims.y <= std::numeric_limits<uint32_t>::max());
        GGML_ASSERT(int64_t(cfg.block_nums.z) * cfg.block_dims.z <= std::numeric_limits<uint32_t>::max());

        const uint3 ne3_fastdiv = init_fastdiv_values((uint32_t) cfg.ne3);
        {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(cfg.block_nums, cfg.block_dims, 0, stream);
            ggml_cuda_kernel_launch(k_bin_bcast<bin_op, src0_t, src1_t, dst_t, type_for_index<const src1_t *, I>...>, launch_params,
                src0_dd, src1_dd, dst_dd, cfg.ne0, cfg.ne1, cfg.ne2, ne3_fastdiv, cfg.ne10, cfg.ne11, cfg.ne12, cfg.ne13,
                cfg.s1,  cfg.s2,  cfg.s3,
                cfg.s00, cfg.s01, cfg.s02, cfg.s03,
                cfg.s10, cfg.s11, cfg.s12, cfg.s13, (const src1_t *) dst->src[I + 1]->data...);
        }
    }
}

template <typename T>
static __global__ void k_repeat_back(
    const T * __restrict__ src, T * __restrict__ dst, const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
    const size_t s00, const size_t s01, const size_t s02, const size_t s03,
    const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3) {

    const int64_t tid0  = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const int64_t tid1  = int64_t(blockIdx.y)*blockDim.y + threadIdx.y;
    const int64_t tid23 = int64_t(blockIdx.z)*blockDim.z + threadIdx.z;
    const int64_t tid2  = tid23 % ne2;
    const int64_t tid3  = tid23 / ne2;

    if (tid0 >= ne0) {
        return;
    }

    T sum = 0;
    ggml_cuda_pdl_sync();
    for (int64_t i3 = tid3; i3 < ne03; i3 += ne3) {
        for (int64_t i2 = tid2; i2 < ne02; i2 += ne2) {
            for (int64_t i1 = tid1; i1 < ne01; i1 += ne1) {
                for (int64_t i0 = tid0; i0 < ne00; i0 += ne0) {
                    sum += src[i3*s03 + i2*s02 + i1*s01 + i0*s00];
                }
            }
        }
    }
    dst[tid3*ne2*ne1*ne0 + tid2*ne1*ne0 + tid1*ne0 + tid0] = sum;
}

// Optimized repeat_back with 2D block: BLOCK_X for coalesced dim0 reads,
// BLOCK_Y threads cooperate on the reduction via shared memory.
template <typename T, int BLOCK_X, int BLOCK_Y>
static __global__ void k_repeat_back_fast(
    const T * __restrict__ src, T * __restrict__ dst,
    const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
    const size_t s00, const size_t s01, const size_t s02, const size_t s03,
    const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3,
    const int64_t r0, const int64_t r1, const int64_t r2, const int64_t r3,
    const int64_t reduce_total) {

    const int64_t o0  = int64_t(blockIdx.x) * BLOCK_X + threadIdx.x;
    const int64_t o1  = blockIdx.y;
    const int64_t o23 = blockIdx.z;
    const int64_t o2  = o23 % ne2;
    const int64_t o3  = o23 / ne2;

    if (o0 >= ne0) {
        return;
    }

    T partial = T(0);

    if (r0 == 1) {
        // Fast path: no repeat in dim0 (most common — norm weight grads).
        // Consecutive threadIdx.x read consecutive dim0 elements = coalesced.
        for (int64_t ridx = threadIdx.y; ridx < reduce_total; ridx += BLOCK_Y) {
            const int64_t k1   = ridx % r1;
            const int64_t rem  = ridx / r1;
            const int64_t k2   = rem % r2;
            const int64_t k3   = rem / r2;

            partial += src[(o3 + k3*ne3)*s03 + (o2 + k2*ne2)*s02 + (o1 + k1*ne1)*s01 + o0*s00];
        }
    } else {
        // General path: repeat in all dims including dim0.
        for (int64_t ridx = threadIdx.y; ridx < reduce_total; ridx += BLOCK_Y) {
            const int64_t k0   = ridx % r0;
            const int64_t rem0 = ridx / r0;
            const int64_t k1   = rem0 % r1;
            const int64_t rem1 = rem0 / r1;
            const int64_t k2   = rem1 % r2;
            const int64_t k3   = rem1 / r2;

            partial += src[(o3 + k3*ne3)*s03 + (o2 + k2*ne2)*s02 + (o1 + k1*ne1)*s01 + (o0 + k0*ne0)*s00];
        }
    }

    // Reduce across BLOCK_Y threads via shared memory.
    // +1 padding avoids bank conflicts for column access.
    __shared__ T sdata[BLOCK_Y][BLOCK_X + 1];
    sdata[threadIdx.y][threadIdx.x] = partial;
    __syncthreads();

    if (threadIdx.y == 0) {
        T sum = sdata[0][threadIdx.x];
        #pragma unroll
        for (int y = 1; y < BLOCK_Y; y++) {
            sum += sdata[y][threadIdx.x];
        }
        dst[o3*ne2*ne1*ne0 + o2*ne1*ne0 + o1*ne0 + o0] = sum;
    }
}

// Tiled repeat_back: distributes reduction across blockIdx.z tiles for cases with
// very few spatial blocks but large reduce_total (e.g. QK norm weight gradients:
// ne0=128 → 4 blocks on 188 SMs = 2% utilization). Output MUST be zeroed before launch.
template <typename T, int BLOCK_X, int BLOCK_Y>
static __global__ void k_repeat_back_tiled(
    const T * __restrict__ src, T * __restrict__ dst,
    const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
    const size_t s00, const size_t s01, const size_t s02, const size_t s03,
    const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3,
    const int64_t r0, const int64_t r1, const int64_t r2, const int64_t r3,
    const int64_t reduce_total, const int64_t ne23, const int64_t reduce_per_tile) {

    const int64_t o0  = int64_t(blockIdx.x) * BLOCK_X + threadIdx.x;
    const int64_t o1  = blockIdx.y;
    const int64_t tile_idx = blockIdx.z / ne23;
    const int64_t o23      = blockIdx.z % ne23;
    const int64_t o2  = o23 % ne2;
    const int64_t o3  = o23 / ne2;

    if (o0 >= ne0) {
        return;
    }

    const int64_t reduce_start = tile_idx * reduce_per_tile;
    const int64_t reduce_end   = min(reduce_start + reduce_per_tile, reduce_total);

    T partial = T(0);

    if (r0 == 1) {
        for (int64_t ridx = reduce_start + threadIdx.y; ridx < reduce_end; ridx += BLOCK_Y) {
            const int64_t k1   = ridx % r1;
            const int64_t rem  = ridx / r1;
            const int64_t k2   = rem % r2;
            const int64_t k3   = rem / r2;

            partial += src[(o3 + k3*ne3)*s03 + (o2 + k2*ne2)*s02 + (o1 + k1*ne1)*s01 + o0*s00];
        }
    } else {
        for (int64_t ridx = reduce_start + threadIdx.y; ridx < reduce_end; ridx += BLOCK_Y) {
            const int64_t k0   = ridx % r0;
            const int64_t rem0 = ridx / r0;
            const int64_t k1   = rem0 % r1;
            const int64_t rem1 = rem0 / r1;
            const int64_t k2   = rem1 % r2;
            const int64_t k3   = rem1 / r2;

            partial += src[(o3 + k3*ne3)*s03 + (o2 + k2*ne2)*s02 + (o1 + k1*ne1)*s01 + (o0 + k0*ne0)*s00];
        }
    }

    __shared__ T sdata[BLOCK_Y][BLOCK_X + 1];
    sdata[threadIdx.y][threadIdx.x] = partial;
    __syncthreads();

    if (threadIdx.y == 0) {
        T sum = sdata[0][threadIdx.x];
        #pragma unroll
        for (int y = 1; y < BLOCK_Y; y++) {
            sum += sdata[y][threadIdx.x];
        }
        atomicAdd(&dst[o3*ne2*ne1*ne0 + o2*ne1*ne0 + o1*ne0 + o0], sum);
    }
}

template <float (*bin_op)(const float, const float), int n_fuse = 1>
struct bin_bcast_cuda {
    template<typename src0_t, typename src1_t, typename dst_t>
    void operator()(const struct ggml_tensor * src0, const struct ggml_tensor * src1, struct ggml_tensor * dst,
            const src0_t * src0_dd, const src1_t * src1_dd, dst_t * dst_dd,
            cudaStream_t stream) {
        launch_bin_bcast_pack<bin_op, src0_t, src1_t, dst_t>(
            src0, src1, dst, src0_dd, src1_dd, dst_dd, stream, std::make_index_sequence<n_fuse>{});
    }
};

template <typename T>
static void repeat_back_cuda(
    const T * src, T * dst, const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
    const size_t s00, const size_t s01, const size_t s02, const size_t s03,
    const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {

    const int64_t r0 = ne00 / ne0;
    const int64_t r1 = ne01 / ne1;
    const int64_t r2 = ne02 / ne2;
    const int64_t r3 = ne03 / ne3;
    const int64_t reduce_total = r0 * r1 * r2 * r3;

    static const bool use_slow = (getenv("GGML_REPEAT_BACK_SLOW") != nullptr);

    if (use_slow || reduce_total <= 1) {
        // Scalar fallback (or env var for A/B comparison).
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const dim3 block_nums((ne0 + WARP_SIZE - 1) / WARP_SIZE, ne1, ne2*ne3);
        k_repeat_back<T><<<block_nums, block_dims, 0, stream>>>
            (src, dst, ne00, ne01, ne02, ne03, s00, s01, s02, s03, ne0, ne1, ne2, ne3);
        return;
    }

    constexpr int BLOCK_X = WARP_SIZE;
    const int64_t n_blocks_x = (ne0 + BLOCK_X - 1) / BLOCK_X;
    const int64_t n_blocks = n_blocks_x * ne1 * ne2 * ne3;
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;

    if (n_blocks < nsm/4 && reduce_total > WARP_SIZE) {
        // Very few spatial blocks with large reduction: tile reduction across the grid.
        // QK norm weight grads: ne0=128 → 4 blocks on 188 SMs → 2% utilization.
        // Tiling: 4 × 47 tiles = 188 blocks → 100% SM utilization, atomicAdd to accumulate.
        constexpr int BLOCK_Y = 32;
        const int64_t ne23 = ne2 * ne3;
        int64_t n_tiles = max((int64_t)1, (int64_t)nsm / n_blocks);
        n_tiles = min(n_tiles, reduce_total / BLOCK_Y);  // at least BLOCK_Y iters per tile
        n_tiles = max(n_tiles, (int64_t)1);
        n_tiles = min(n_tiles, (int64_t)65535 / ne23);   // gridDim.z limit
        const int64_t reduce_per_tile = (reduce_total + n_tiles - 1) / n_tiles;

        cudaMemsetAsync(dst, 0, ne0 * ne1 * ne2 * ne3 * sizeof(T), stream);

        const dim3 block_dims(BLOCK_X, BLOCK_Y, 1);
        const dim3 block_nums(n_blocks_x, ne1, ne23 * n_tiles);
        k_repeat_back_tiled<T, BLOCK_X, BLOCK_Y><<<block_nums, block_dims, 0, stream>>>
            (src, dst, ne00, ne01, ne02, ne03, s00, s01, s02, s03,
             ne0, ne1, ne2, ne3, r0, r1, r2, r3, reduce_total, ne23, reduce_per_tile);
    } else if (n_blocks < 32 && reduce_total > 256) {
        // Few blocks + large reduction: 32 reduction threads (1024 threads/block).
        constexpr int BLOCK_Y = 32;
        const dim3 block_dims(BLOCK_X, BLOCK_Y, 1);
        const dim3 block_nums(n_blocks_x, ne1, ne2*ne3);
        k_repeat_back_fast<T, BLOCK_X, BLOCK_Y><<<block_nums, block_dims, 0, stream>>>
            (src, dst, ne00, ne01, ne02, ne03, s00, s01, s02, s03,
             ne0, ne1, ne2, ne3, r0, r1, r2, r3, reduce_total);
    } else {
        // Standard case: 8 reduction threads (256 threads/block).
        constexpr int BLOCK_Y = 8;
        const dim3 block_dims(BLOCK_X, BLOCK_Y, 1);
        const dim3 block_nums(n_blocks_x, ne1, ne2*ne3);
        k_repeat_back_fast<T, BLOCK_X, BLOCK_Y><<<block_nums, block_dims, 0, stream>>>
            (src, dst, ne00, ne01, ne02, ne03, s00, s01, s02, s03,
             ne0, ne1, ne2, ne3, r0, r1, r2, r3, reduce_total);
    }
}

template<class op>
static void ggml_cuda_op_bin_bcast(
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const void * src0_dd, const void * src1_dd, void * dst_dd, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_BF16);

    // Dispatch the second operand by its actual storage type. F16 weights
    // broadcast into F32 activations have two-byte strides, not float strides.
    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) {
        op()(src0, src1, dst, (const float *) src0_dd, (const half *) src1_dd, (float *) dst_dd, stream);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) {
        op()(src0, src1, dst, (const half *) src0_dd, (const half *) src1_dd, (float *) dst_dd, stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        op()(src0, src1, dst, (const float *)src0_dd, (const float *)src1_dd, (float *)dst_dd, stream);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
        op()(src0, src1, dst, (const nv_bfloat16 *) src0_dd, (const nv_bfloat16 *) src1_dd, (nv_bfloat16 *) dst_dd, stream);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_BF16) {
        op()(src0, src1, dst, (const nv_bfloat16 *) src0_dd, (const float *) src1_dd, (nv_bfloat16 *) dst_dd, stream);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16) {
        op()(src0, src1, dst, (const half *) src0_dd, (const half *)src1_dd, (half *) dst_dd, stream);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) {
        op()(src0, src1, dst, (const half *) src0_dd, (const float *)src1_dd, (half *) dst_dd, stream);
    } else if (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) {
        op()(src0, src1, dst, (const half *) src0_dd, (const float *)src1_dd, (float *)dst_dd, stream);
    } else {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s, src1: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type), ggml_type_name(src1->type));
        GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_repeat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_bin_bcast<bin_bcast_cuda<op_repeat, 0>>(dst, dst->src[0], dst, nullptr, dst->src[0]->data, dst->data, ctx.stream());
}

void ggml_cuda_op_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_bin_bcast<bin_bcast_cuda<op_add>>(dst->src[0], dst->src[1], dst, dst->src[0]->data, dst->src[1]->data, dst->data, ctx.stream());
}

void ggml_cuda_op_sub(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_bin_bcast<bin_bcast_cuda<op_sub>>(dst->src[0], dst->src[1], dst, dst->src[0]->data, dst->src[1]->data, dst->data, ctx.stream());
}

void ggml_cuda_op_mul(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_bin_bcast<bin_bcast_cuda<op_mul>>(dst->src[0], dst->src[1], dst, dst->src[0]->data, dst->src[1]->data, dst->data, ctx.stream());
}

void ggml_cuda_op_div(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_bin_bcast<bin_bcast_cuda<op_div>>(dst->src[0], dst->src[1], dst, dst->src[0]->data, dst->src[1]->data, dst->data, ctx.stream());
}

template <float (*op)(const float, const float), int n_fuse>
static void ggml_cuda_op_fused_binbcast_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) {
        launch_bin_bcast_pack<op, float, half, float>(src0, src1, dst,
            (const float *) src0->data, (const half *) src1->data, (float *) dst->data,
            stream, std::make_index_sequence<n_fuse>{});
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) {
        launch_bin_bcast_pack<op, half, half, float>(src0, src1, dst,
            (const half *) src0->data, (const half *) src1->data, (float *) dst->data,
            stream, std::make_index_sequence<n_fuse>{});
    } else if (src0->type == GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        launch_bin_bcast_pack<op, float, float, float>(src0, src1, dst,
            (const float *) src0->data, (const float *) src1->data, (float *) dst->data,
            stream, std::make_index_sequence<n_fuse>{});
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
        launch_bin_bcast_pack<op, nv_bfloat16, nv_bfloat16, nv_bfloat16>(src0, src1, dst,
            (const nv_bfloat16 *) src0->data, (const nv_bfloat16 *) src1->data, (nv_bfloat16 *) dst->data,
            stream, std::make_index_sequence<n_fuse>{});
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_BF16) {
        launch_bin_bcast_pack<op, nv_bfloat16, float, nv_bfloat16>(src0, src1, dst,
            (const nv_bfloat16 *) src0->data, (const float *) src1->data, (nv_bfloat16 *) dst->data,
            stream, std::make_index_sequence<n_fuse>{});
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16) {
        launch_bin_bcast_pack<op, half, half, half>(src0, src1, dst,
            (const half *) src0->data, (const half *) src1->data, (half *) dst->data,
            stream, std::make_index_sequence<n_fuse>{});
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) {
        launch_bin_bcast_pack<op, half, float, half>(src0, src1, dst,
            (const half *) src0->data, (const float *) src1->data, (half *) dst->data,
            stream, std::make_index_sequence<n_fuse>{});
    } else if (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) {
        launch_bin_bcast_pack<op, half, float, float>(src0, src1, dst,
            (const half *) src0->data, (const float *) src1->data, (float *) dst->data,
            stream, std::make_index_sequence<n_fuse>{});
    } else {
        fprintf(stderr,
                "%s: unsupported types for fusion: dst: %s, src0: %s, src1: %s\n",
                __func__, ggml_type_name(dst->type), ggml_type_name(src0->type), ggml_type_name(src1->type));
        GGML_ABORT("fatal error");
    }
}


void ggml_cuda_op_fused_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int n_fuse) {
    GGML_ASSERT(2 <= n_fuse && n_fuse <= 8);

    switch (n_fuse) {
        case 2:
            ggml_cuda_op_fused_binbcast_impl<op_add, 2>(ctx, dst);
            break;
        case 3:
            ggml_cuda_op_fused_binbcast_impl<op_add, 3>(ctx, dst);
            break;
        case 4:
            ggml_cuda_op_fused_binbcast_impl<op_add, 4>(ctx, dst);
            break;
        case 5:
            ggml_cuda_op_fused_binbcast_impl<op_add, 5>(ctx, dst);
            break;
        case 6:
            ggml_cuda_op_fused_binbcast_impl<op_add, 6>(ctx, dst);
            break;
        case 7:
            ggml_cuda_op_fused_binbcast_impl<op_add, 7>(ctx, dst);
            break;
        case 8:
            ggml_cuda_op_fused_binbcast_impl<op_add, 8>(ctx, dst);
            break;
        default:
            GGML_ASSERT(false && "Unsupported n_fuse value");
    }
}

template <int k_experts, bool has_residual, bool use_vec4>
static __global__ void k_moe_weighted_sum_f32(
        const float * __restrict__ experts,
        const float * __restrict__ probs,
        const float * __restrict__ residual,
        float * __restrict__       dst,
        const int64_t              ne0,
        const int                  n_experts_var,
        const int64_t              n_tok,
        const int64_t              se1,
        const int64_t              se2,
        const int64_t              sp1,
        const int64_t              sp2,
        const int64_t              sr1,
        const int64_t              sd1) {
    const int n_exp = k_experts > 0 ? k_experts : n_experts_var;
    const int64_t tok = blockIdx.y;
    if (tok >= n_tok) {
        return;
    }

    const float * p_tok = probs + tok * sp2;
    const float * e_tok = experts + tok * se2;
    float * d_tok       = dst + tok * sd1;

    if constexpr (use_vec4) {
        const int64_t c4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
        const int64_t n4 = ne0 >> 2;
        if (c4 >= n4) {
            return;
        }
        float4 acc = has_residual
            ? ((const float4 *) (residual + tok * sr1))[c4]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        if constexpr (k_experts > 0) {
#pragma unroll
            for (int e = 0; e < k_experts; ++e) {
                const float  w = p_tok[e * sp1];
                const float4 v = ((const float4 *) (e_tok + e * se1))[c4];
                acc.x = fmaf(v.x, w, acc.x);
                acc.y = fmaf(v.y, w, acc.y);
                acc.z = fmaf(v.z, w, acc.z);
                acc.w = fmaf(v.w, w, acc.w);
            }
        } else {
            for (int e = 0; e < n_exp; ++e) {
                const float  w = p_tok[e * sp1];
                const float4 v = ((const float4 *) (e_tok + e * se1))[c4];
                acc.x = fmaf(v.x, w, acc.x);
                acc.y = fmaf(v.y, w, acc.y);
                acc.z = fmaf(v.z, w, acc.z);
                acc.w = fmaf(v.w, w, acc.w);
            }
        }
        ((float4 *) d_tok)[c4] = acc;
    } else {
        const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= ne0) {
            return;
        }
        float acc = has_residual ? residual[tok * sr1 + c] : 0.0f;
        if constexpr (k_experts > 0) {
#pragma unroll
            for (int e = 0; e < k_experts; ++e) {
                acc = fmaf(e_tok[e * se1 + c], p_tok[e * sp1], acc);
            }
        } else {
            for (int e = 0; e < n_exp; ++e) {
                acc = fmaf(e_tok[e * se1 + c], p_tok[e * sp1], acc);
            }
        }
        d_tok[c] = acc;
    }
}

template <int k_experts, bool has_residual>
static void launch_moe_weighted_sum_f32(
        const float * experts, const float * probs, const float * residual, float * dst,
        const int64_t ne0, const int n_experts_var, const int64_t n_tok,
        const int64_t se1, const int64_t se2, const int64_t sp1, const int64_t sp2,
        const int64_t sr1, const int64_t sd1, const bool vec4, cudaStream_t stream) {
    constexpr int block_size = 256;
    if (vec4) {
        const int64_t n4 = ne0 >> 2;
        const dim3 grid((unsigned int) ((n4 + block_size - 1) / block_size), (unsigned int) n_tok, 1);
        k_moe_weighted_sum_f32<k_experts, has_residual, true><<<grid, block_size, 0, stream>>>(
            experts, probs, residual, dst, ne0, n_experts_var, n_tok, se1, se2, sp1, sp2, sr1, sd1);
    } else {
        const dim3 grid((unsigned int) ((ne0 + block_size - 1) / block_size), (unsigned int) n_tok, 1);
        k_moe_weighted_sum_f32<k_experts, has_residual, false><<<grid, block_size, 0, stream>>>(
            experts, probs, residual, dst, ne0, n_experts_var, n_tok, se1, se2, sp1, sp2, sr1, sd1);
    }
}

void ggml_cuda_op_moe_weighted_sum(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * experts,
        const ggml_tensor * probs,
        const ggml_tensor * residual,
        ggml_tensor * dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 && probs->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(!residual || residual->type == GGML_TYPE_F32);

    const int64_t ne0   = experts->ne[0];
    const int     n_exp = (int) experts->ne[1];
    const int64_t n_tok = experts->ne[2];

    const int64_t se1 = experts->nb[1] / sizeof(float);
    const int64_t se2 = experts->nb[2] / sizeof(float);
    const int64_t sp1 = probs->nb[1]   / sizeof(float);
    const int64_t sp2 = probs->nb[2]   / sizeof(float);
    const int64_t sr1 = residual ? (residual->nb[1] / sizeof(float)) : 0;
    const int64_t sd1 = dst->nb[1]     / sizeof(float);

    const float * exp_d = (const float *) experts->data;
    const float * prb_d = (const float *) probs->data;
    const float * res_d = residual ? (const float *) residual->data : nullptr;
    float *       dst_d = (float *) dst->data;

    const bool vec4 = (ne0 % 4 == 0) &&
        (((uintptr_t) exp_d & 15u) == 0u) && (se1 % 4 == 0) && (se2 % 4 == 0) &&
        (((uintptr_t) dst_d & 15u) == 0u) && (sd1 % 4 == 0) &&
        (!residual || ((((uintptr_t) res_d & 15u) == 0u) && (sr1 % 4 == 0)));

    cudaStream_t stream = ctx.stream();
    if (residual != nullptr) {
        switch (n_exp) {
            case 2:  launch_moe_weighted_sum_f32<2,  true>(exp_d, prb_d, res_d, dst_d, ne0, n_exp, n_tok, se1, se2, sp1, sp2, sr1, sd1, vec4, stream); break;
            case 4:  launch_moe_weighted_sum_f32<4,  true>(exp_d, prb_d, res_d, dst_d, ne0, n_exp, n_tok, se1, se2, sp1, sp2, sr1, sd1, vec4, stream); break;
            case 6:  launch_moe_weighted_sum_f32<6,  true>(exp_d, prb_d, res_d, dst_d, ne0, n_exp, n_tok, se1, se2, sp1, sp2, sr1, sd1, vec4, stream); break;
            case 8:  launch_moe_weighted_sum_f32<8,  true>(exp_d, prb_d, res_d, dst_d, ne0, n_exp, n_tok, se1, se2, sp1, sp2, sr1, sd1, vec4, stream); break;
            default: launch_moe_weighted_sum_f32<0,  true>(exp_d, prb_d, res_d, dst_d, ne0, n_exp, n_tok, se1, se2, sp1, sp2, sr1, sd1, vec4, stream); break;
        }
    } else {
        switch (n_exp) {
            case 2:  launch_moe_weighted_sum_f32<2,  false>(exp_d, prb_d, res_d, dst_d, ne0, n_exp, n_tok, se1, se2, sp1, sp2, sr1, sd1, vec4, stream); break;
            case 4:  launch_moe_weighted_sum_f32<4,  false>(exp_d, prb_d, res_d, dst_d, ne0, n_exp, n_tok, se1, se2, sp1, sp2, sr1, sd1, vec4, stream); break;
            case 6:  launch_moe_weighted_sum_f32<6,  false>(exp_d, prb_d, res_d, dst_d, ne0, n_exp, n_tok, se1, se2, sp1, sp2, sr1, sd1, vec4, stream); break;
            case 8:  launch_moe_weighted_sum_f32<8,  false>(exp_d, prb_d, res_d, dst_d, ne0, n_exp, n_tok, se1, se2, sp1, sp2, sr1, sd1, vec4, stream); break;
            default: launch_moe_weighted_sum_f32<0,  false>(exp_d, prb_d, res_d, dst_d, ne0, n_exp, n_tok, se1, se2, sp1, sp2, sr1, sd1, vec4, stream); break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_fused_mul(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int n_fuse) {
    GGML_ASSERT(2 <= n_fuse && n_fuse <= 8);

    switch (n_fuse) {
        case 2:
            ggml_cuda_op_fused_binbcast_impl<op_mul, 2>(ctx, dst);
            break;
        case 3:
            ggml_cuda_op_fused_binbcast_impl<op_mul, 3>(ctx, dst);
            break;
        case 4:
            ggml_cuda_op_fused_binbcast_impl<op_mul, 4>(ctx, dst);
            break;
        case 5:
            ggml_cuda_op_fused_binbcast_impl<op_mul, 5>(ctx, dst);
            break;
        case 6:
            ggml_cuda_op_fused_binbcast_impl<op_mul, 6>(ctx, dst);
            break;
        case 7:
            ggml_cuda_op_fused_binbcast_impl<op_mul, 7>(ctx, dst);
            break;
        case 8:
            ggml_cuda_op_fused_binbcast_impl<op_mul, 8>(ctx, dst);
            break;
        default:
            GGML_ASSERT(false && "Unsupported n_fuse value");
    }
}
void ggml_cuda_op_repeat_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_can_repeat(dst, src0));

    cudaStream_t stream = ctx.stream();

    GGML_TENSOR_UNARY_OP_LOCALS;

    GGML_ASSERT(ne2*ne3 <= (1 << 15));

    const size_t ts = ggml_type_size(src0->type);
    const size_t s00 = nb00 / ts;
    const size_t s01 = nb01 / ts;
    const size_t s02 = nb02 / ts;
    const size_t s03 = nb03 / ts;

    switch (dst->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            float       * dst_d  = (float       *) dst->data;
            repeat_back_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s00, s01, s02, s03, ne0, ne1, ne2, ne3, stream);
        } break;
        default:
            GGML_ASSERT(false);
    }
}
