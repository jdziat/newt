#include "norm.cuh"
#include <cstdint>
#include <climits>

// The row, channel and sample of a block. A grid dimension y or z is limited to 65535 blocks, and a tensor with more channels or samples than that is
// legal (the Qwen4 block-key norm reaches 66560 channels at 20 slots x 32k), so the whole grid is one x dimension (limit 2^31 - 1) that the block unfolds.
struct norm_block {
    int row;
    int channel;
    int sample;
};

static __device__ __forceinline__ norm_block norm_block_index(const int nrows, const int nchannels) {
    const int channel_sample = blockIdx.x / nrows;
    return { (int) (blockIdx.x - channel_sample * nrows), channel_sample % nchannels, channel_sample / nchannels };
}

static dim3 norm_grid(const int64_t nrows, const int64_t nchannels, const int64_t nsamples) {
    const int64_t n_blocks = nrows * nchannels * nsamples;
    GGML_ASSERT(n_blocks <= INT_MAX);
    return dim3((unsigned) n_blocks, 1, 1);
}

template <int block_size>
static __global__ void norm_f32(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps) {
    const auto [row, channel, sample] = norm_block_index(nrows, nchannels);
    const int tid = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float2 mean_var = make_float2(0.0f, 0.0f);

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        mean_var.x += xi;
        mean_var.y += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float2 s_sum2[];
    mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = (x[col] - mean) * inv_std;
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

template <int block_size, bool do_multiply = false, bool do_add = false>
static __global__ void rms_norm_f32(const float * x,
                                    float *       dst,
                                    const int     ncols,
                                    const int     nrows,
                                    const int     nchannels,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0)) {
    const auto [row, channel, sample] = norm_block_index(nrows, nchannels);
    const int tid = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    if constexpr (do_multiply) {
        const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
        const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
        const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
        mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
    }

    if constexpr (do_add) {
        const int add_row     = fastmodulo(row, add_nrows_packed);
        const int add_channel = fastmodulo(channel, add_nchannels_packed);
        const int add_sample  = fastmodulo(sample, add_nsamples_packed);
        add += add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
    }

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        if constexpr (do_multiply && do_add) {
            const int mul_col = fastmodulo(col, mul_ncols_packed);
            const int add_col = fastmodulo(col, add_ncols_packed);
            dst[col]          = scale * x[col] * mul[mul_col] + add[add_col];
        } else if constexpr (do_multiply) {
            const int mul_col = fastmodulo(col, mul_ncols_packed);
            dst[col]          = scale * x[col] * mul[mul_col];
        } else {
            dst[col] = scale * x[col];
        }
    }
}

// Fast vectorized float4 RMSNorm for 16-byte aligned rows with mul_ncols == ncols (and add_ncols == ncols).
// Caches x in registers when ncols <= block_size * 4 * max_v4_per_thread (zero second global read of x),
// eliminates inner-loop fastmodulo, and uses 1-warp (zero shared-mem / zero __syncthreads) for ncols <= 128.
template <int block_size, int max_v4_per_thread, bool do_multiply = false, bool do_add = false>
static __global__ void rms_norm_f32_vec4(
        const float * __restrict__ x,
        float * __restrict__       dst,
        const int                  ncols,
        const int                  nrows,
        const int                  nchannels,
        const int64_t              stride_row,
        const int64_t              stride_channel,
        const int64_t              stride_sample,
        const float                eps,
        const float * __restrict__ mul                  = nullptr,
        const int64_t              mul_stride_row       = 0,
        const int64_t              mul_stride_channel   = 0,
        const int64_t              mul_stride_sample    = 0,
        const uint3                mul_nrows_packed     = make_uint3(0, 0, 0),
        const uint3                mul_nchannels_packed = make_uint3(0, 0, 0),
        const uint3                mul_nsamples_packed  = make_uint3(0, 0, 0),
        const float * __restrict__ add                  = nullptr,
        const int64_t              add_stride_row       = 0,
        const int64_t              add_stride_channel   = 0,
        const int64_t              add_stride_sample    = 0,
        const uint3                add_nrows_packed     = make_uint3(0, 0, 0),
        const uint3                add_nchannels_packed = make_uint3(0, 0, 0),
        const uint3                add_nsamples_packed  = make_uint3(0, 0, 0)) {
    const auto [row, channel, sample] = norm_block_index(nrows, nchannels);
    const int tid = threadIdx.x;
    const int n4  = ncols >> 2;

    const float4 * x4   = (const float4 *) (x   + sample * stride_sample + channel * stride_channel + row * stride_row);
    float4       * dst4 = (float4 *)       (dst + ((sample * nchannels + channel) * nrows + row) * ncols);

    const float4 * mul4 = nullptr;
    if constexpr (do_multiply) {
        const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
        const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
        const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
        mul4 = (const float4 *) (mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row);
    }

    const float4 * add4 = nullptr;
    if constexpr (do_add) {
        const uint32_t add_row     = fastmodulo(row, add_nrows_packed);
        const uint32_t add_channel = fastmodulo(channel, add_nchannels_packed);
        const uint32_t add_sample  = fastmodulo(sample, add_nsamples_packed);
        add4 = (const float4 *) (add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row);
    }

    float tmp = 0.0f;
    if constexpr (max_v4_per_thread > 0) {
        float4 reg[max_v4_per_thread];
#pragma unroll
        for (int k = 0; k < max_v4_per_thread; ++k) {
            const int col4 = tid + k * block_size;
            if (col4 < n4) {
                const float4 v = x4[col4];
                reg[k] = v;
                tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }

        if constexpr (block_size == WARP_SIZE) {
            tmp = warp_reduce_sum<WARP_SIZE>(tmp);
        } else {
            extern __shared__ float s_sum[];
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
        }

        const float scale = rsqrtf(tmp / (float) ncols + eps);

#pragma unroll
        for (int k = 0; k < max_v4_per_thread; ++k) {
            const int col4 = tid + k * block_size;
            if (col4 < n4) {
                float4 v = reg[k];
                v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
                if constexpr (do_multiply) {
                    const float4 m = mul4[col4];
                    v.x *= m.x; v.y *= m.y; v.z *= m.z; v.w *= m.w;
                }
                if constexpr (do_add) {
                    const float4 a = add4[col4];
                    v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
                }
                dst4[col4] = v;
            }
        }
    } else {
        for (int col4 = tid; col4 < n4; col4 += block_size) {
            const float4 v = x4[col4];
            tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }

        extern __shared__ float s_sum[];
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

        const float scale = rsqrtf(tmp / (float) ncols + eps);

        for (int col4 = tid; col4 < n4; col4 += block_size) {
            float4 v = x4[col4];
            v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
            if constexpr (do_multiply) {
                const float4 m = mul4[col4];
                v.x *= m.x; v.y *= m.y; v.z *= m.z; v.w *= m.w;
            }
            if constexpr (do_add) {
                const float4 a = add4[col4];
                v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
            }
            dst4[col4] = v;
        }
    }
}

// Fused RMSNorm backward. When weight != nullptr, computes:
//   d_x = rms_norm_back(grad * weight, x)
// which fuses the MUL(grad, weight) + RMS_NORM_BACK into one kernel.
// weight is a 1D per-column tensor [ncols] that broadcasts over rows.
template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst,
        const float * weight, const int ncols, const float eps,
        const int64_t ne1, const int64_t ne2, const int64_t xs1, const int64_t xs2, const int64_t xs3) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    // grad and dst are dense; x may be a strided view (the qwen4exp Q projection holds q and its gate interleaved per head): its rows are addressed by the real element strides
    const int64_t i1 = row % ne1;
    const int64_t i2 = (row / ne1) % ne2;
    const int64_t i3 = row / (ne1*ne2);

    grad += int64_t(row)*ncols;
    xf   += i3*xs3 + i2*xs2 + i1*xs1;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        const float gi  = weight ? grad[col] * weight[col] : grad[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * gi;
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum(sum_xx);
    sum_xg = warp_reduce_sum(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        const float gi = weight ? grad[col] * weight[col] : grad[col];
        dst[col] = scale_grad*gi + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps) {
    const auto [row, channel, sample] = norm_block_index(nrows, nchannels);
    const int tid = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
    const float scale = rsqrtf(fmaxf(tmp, eps * eps));

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * x[col];
    }
}

static void norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num = norm_grid(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float2): 0, stream>>>(x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

static bool rms_norm_can_vec4(const float * ptr, const int64_t s_row, const int64_t s_chan, const int64_t s_samp) {
    return ((uintptr_t) ptr % 16 == 0) && (s_row % 4 == 0) && (s_chan % 4 == 0) && (s_samp % 4 == 0);
}

static void rms_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num = norm_grid(nrows, nchannels, nsamples);
    if ((ncols % 4 == 0) && ((uintptr_t) dst % 16 == 0) &&
        rms_norm_can_vec4(x, stride_row, stride_channel, stride_sample)) {
        if (ncols <= 128) {
            rms_norm_f32_vec4<WARP_SIZE, 1, false><<<blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps);
            return;
        }
        if (ncols <= 4096) {
            rms_norm_f32_vec4<256, 4, false><<<blocks_num, dim3(256, 1, 1), 32 * sizeof(float), stream>>>(
                x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps);
            return;
        }
        rms_norm_f32_vec4<256, 0, false><<<blocks_num, dim3(256, 1, 1), 32 * sizeof(float), stream>>>(
            x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps);
        return;
    }
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        rms_norm_f32<256, false><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_f32<1024, false><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps);
    }
}

static void rms_norm_mul_f32_cuda(const float *  x,
                                  const float *  mul,
                                  const float *  add,
                                  float *        dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream) {
    const dim3 blocks_num = norm_grid(nrows, nchannels, nsamples);
    if (mul == nullptr) {
        rms_norm_f32_cuda(x, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    const bool base_vec4 = (ncols % 4 == 0) && ((uintptr_t) dst % 16 == 0) &&
        rms_norm_can_vec4(x, stride_row, stride_channel, stride_sample) &&
        (mul_ncols == (uint32_t) ncols) &&
        rms_norm_can_vec4(mul, mul_stride_row, mul_stride_channel, mul_stride_sample);
    if (add == nullptr) {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
        if (base_vec4) {
            if (ncols <= 128) {
                rms_norm_f32_vec4<WARP_SIZE, 1, true><<<blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                    x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps,
                    mul, mul_stride_row, mul_stride_channel, mul_stride_sample,
                    mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed);
                return;
            }
            if (ncols <= 4096) {
                rms_norm_f32_vec4<256, 4, true><<<blocks_num, dim3(256, 1, 1), 32 * sizeof(float), stream>>>(
                    x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps,
                    mul, mul_stride_row, mul_stride_channel, mul_stride_sample,
                    mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed);
                return;
            }
            rms_norm_f32_vec4<256, 0, true><<<blocks_num, dim3(256, 1, 1), 32 * sizeof(float), stream>>>(
                x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps,
                mul, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed);
            return;
        }
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            rms_norm_f32<256, true><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(
                x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed);
        } else {
            const dim3 block_dims(1024, 1, 1);
            rms_norm_f32<1024, true><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(
                x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed);
        }
    } else {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        if (base_vec4 && (add_ncols == (uint32_t) ncols) &&
            rms_norm_can_vec4(add, add_stride_row, add_stride_channel, add_stride_sample)) {
            if (ncols <= 128) {
                rms_norm_f32_vec4<WARP_SIZE, 1, true, true><<<blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream>>>(
                    x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps,
                    mul, mul_stride_row, mul_stride_channel, mul_stride_sample,
                    mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                    add, add_stride_row, add_stride_channel, add_stride_sample,
                    add_nrows_packed, add_nchannels_packed, add_nsamples_packed);
                return;
            }
            if (ncols <= 4096) {
                rms_norm_f32_vec4<256, 4, true, true><<<blocks_num, dim3(256, 1, 1), 32 * sizeof(float), stream>>>(
                    x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps,
                    mul, mul_stride_row, mul_stride_channel, mul_stride_sample,
                    mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                    add, add_stride_row, add_stride_channel, add_stride_sample,
                    add_nrows_packed, add_nchannels_packed, add_nsamples_packed);
                return;
            }
            rms_norm_f32_vec4<256, 0, true, true><<<blocks_num, dim3(256, 1, 1), 32 * sizeof(float), stream>>>(
                x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps,
                mul, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add, add_stride_row, add_stride_channel, add_stride_sample,
                add_nrows_packed, add_nchannels_packed, add_nsamples_packed);
            return;
        }
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            rms_norm_f32<256, true, true><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(
                x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed);
        } else {
            const dim3 block_dims(1024, 1, 1);
            rms_norm_f32<1024, true, true><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(
                x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed);
        }
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const ggml_tensor * x, float * dst,
                                   const float * weight, const int ncols, const int nrows,
                                   const float eps, cudaStream_t stream) {
    GGML_ASSERT(x->nb[0] == sizeof(float));
    const float * xf  = (const float *) x->data;
    const int64_t ne1 = x->ne[1], ne2 = x->ne[2];
    const int64_t xs1 = x->nb[1]/sizeof(float), xs2 = x->nb[2]/sizeof(float), xs3 = x->nb[3]/sizeof(float);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, weight, ncols, eps, ne1, ne2, xs1, xs2, xs3);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, weight, ncols, eps, ne1, ne2, xs1, xs2, xs3);
    }
}

// Fused RMS_NORM + SET_ROWS: compute row-wise normalization and write the
// result directly into a gathered destination buffer using the SET_ROWS
// row index table.  Used by the Gemma-family V RMS_NORM → V KV cache
// store path, where the intermediate Vcur buffer is never read again.
//
// Layout (Gemma-4 V norm):
//   src has shape [v_head_dim, n_head_kv, n_tokens]; RMS_NORM normalises
//   over ne[0] (one head-slice per block).  The downstream SET_ROWS
//   flattens dims 0 and 1 to [n_embd_gqa, n_tokens] and gathers by token
//   index — so N head-slices for a given token land contiguously in
//   n_embd_gqa elements starting at `idxs[token] * set_rows_stride`.
//
// Grid: (n_head_kv, n_tokens, n_samples).
//   blockIdx.x = head index,  blockIdx.y = token index.
//   Destination offset = idxs[token] * set_rows_stride + head * ncols.
template <int block_size, typename dst_t>
static __global__ void rms_norm_set_rows_f32(const float * __restrict__ x,
                                             dst_t       * __restrict__ dst,
                                             const int64_t * __restrict__ row_indices,
                                             const int     ncols,
                                             const int64_t stride_row,
                                             const int64_t stride_channel,
                                             const int64_t stride_sample,
                                             const int64_t set_rows_stride,
                                             const float   eps) {
    const int head    = blockIdx.x;                 // rms-norm row == per-head slice
    const int token   = blockIdx.y;                 // maps to idxs[token]
    const int sample  = blockIdx.z;
    const int tid     = threadIdx.x;

    x   += sample * stride_sample + token * stride_channel + head * stride_row;
    dst += row_indices[token] * set_rows_stride + (int64_t) head * ncols;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        const float v = scale * x[col];
        if constexpr (std::is_same<dst_t, half>::value) {
            dst[col] = __float2half(v);
        } else {
            dst[col] = (dst_t) v;
        }
    }
}

template <typename dst_t>
static void rms_norm_set_rows_f32_cuda(const float *   x,
                                       dst_t *         dst,
                                       const int64_t * row_indices,
                                       const int       ncols,
                                       const int       nrows_per_channel,
                                       const int       n_tokens,
                                       const int       n_samples,
                                       const int64_t   stride_row,
                                       const int64_t   stride_channel,
                                       const int64_t   stride_sample,
                                       const int64_t   set_rows_stride,
                                       const float     eps,
                                       cudaStream_t    stream) {
    // nrows_per_channel here is n_head_kv (the "rows" of rms_norm).
    const dim3 blocks_num(nrows_per_channel, n_tokens, n_samples);
    const size_t smem = 32 * sizeof(float);
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        rms_norm_set_rows_f32<256, dst_t><<<blocks_num, block_dims, smem, stream>>>(
            x, dst, row_indices, ncols,
            stride_row, stride_channel, stride_sample,
            set_rows_stride, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_set_rows_f32<1024, dst_t><<<blocks_num, block_dims, smem, stream>>>(
            x, dst, row_indices, ncols,
            stride_row, stride_channel, stride_sample,
            set_rows_stride, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num = norm_grid(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        l2_norm_f32<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        l2_norm_f32<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream>>>(x, dst, ncols, nrows, nchannels, stride_row, stride_channel, stride_sample, eps);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float * src0_d = (const float *) rms_norm_src->data;
    const float * mul_d = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_d = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float * dst_d = (float *) mul_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    rms_norm_mul_f32_cuda(src0_d, mul_d, nullptr, dst_d,
                          ne00, ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ 0, 0, 0,
                          0, 0, 0, 0,
                          eps, stream);
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_d  = (const float *) rms_norm_src->data;
    const float *       mul_d   = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d   = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_d   = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const float *       add_d   = nullptr;
    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_d   = (float *) add_tensor->src[1]->data;
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_d   = (float *) add_tensor->src[0]->data;
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float *      dst_d  = (float *) add_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_mul_f32_cuda(src0_d, mul_d,add_d,dst_d,
                          ne00,ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ add_s01, add_s02, add_s03,
                          add_ncols, add_nrows, add_nchannels, add_nsamples,
                          eps, stream);
}

// Fused RMS_NORM + VIEW + SET_ROWS (weightless).  Writes the row-normalised
// output straight into the gathered destination (the KV cache V buffer, via
// the SET_ROWS row index table).  Caller is the CUDA backend graph walker,
// after the detection pass has verified the pattern.
void ggml_cuda_op_rms_norm_fused_set_rows(ggml_backend_cuda_context & ctx,
                                          ggml_tensor *               rms_norm,
                                          ggml_tensor *               set_rows) {
    const ggml_tensor * rms_src    = rms_norm->src[0];
    const ggml_tensor * row_idxs_t = set_rows->src[1];

    GGML_ASSERT(rms_src->type == GGML_TYPE_F32);
    GGML_ASSERT(set_rows->type == GGML_TYPE_F16 || set_rows->type == GGML_TYPE_F32);
    GGML_ASSERT(row_idxs_t->type == GGML_TYPE_I64);

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_src->ne[0];
    const int64_t ne01 = rms_src->ne[1];
    const int64_t ne02 = rms_src->ne[2];
    const int64_t ne03 = rms_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_src->type);
    GGML_ASSERT(rms_src->nb[0] == ts0);
    const int64_t s01 = rms_src->nb[1] / ts0;
    const int64_t s02 = rms_src->nb[2] / ts0;
    const int64_t s03 = rms_src->nb[3] / ts0;

    const int64_t set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    const int64_t * row_indices   = (const int64_t *) row_idxs_t->data;
    const float *   src0_d        = (const float *)   rms_src->data;
    cudaStream_t    stream        = ctx.stream();

    if (set_rows->type == GGML_TYPE_F16) {
        rms_norm_set_rows_f32_cuda<half>((const float *) src0_d,
                                         (half *) set_rows->data,
                                         row_indices,
                                         (int) ne00, (int) ne01, (int) ne02, (int) ne03,
                                         s01, s02, s03, set_rows_stride, eps, stream);
    } else {
        rms_norm_set_rows_f32_cuda<float>((const float *) src0_d,
                                          (float *) set_rows->data,
                                          row_indices,
                                          (int) ne00, (int) ne01, (int) ne02, (int) ne03,
                                          s01, s02, s03, set_rows_stride, eps, stream);
    }
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f, dst_d, nullptr, ne00, nrows, eps, stream);
}

template <int block_size>
static __global__ void norm_back_f32(
        const float * grad, const float * xf, float * dst,
        const int ncols, const float eps) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row) * ncols;
    xf   += int64_t(row) * ncols;
    dst  += int64_t(row) * ncols;

    float sum_x = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        sum_x += xf[col];
    }
    sum_x = warp_reduce_sum(sum_x);
    if constexpr (block_size > WARP_SIZE) {
        constexpr int n_warps = block_size / WARP_SIZE;
        __shared__ float s_x[n_warps];
        const int wid = tid / WARP_SIZE;
        const int lid = tid % WARP_SIZE;
        if (lid == 0) { s_x[wid] = sum_x; }
        __syncthreads();
        sum_x = warp_reduce_sum(lid < n_warps ? s_x[lid] : 0.0f);
    }
    const float mean = sum_x / (float) ncols;

    float sum_xc2 = 0.0f;
    float sum_dy  = 0.0f;
    float sum_dyx = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xc = xf[col] - mean;
        const float dy = grad[col];
        sum_xc2 += xc * xc;
        sum_dy  += dy;
        sum_dyx += dy * xc;
    }
    sum_xc2 = warp_reduce_sum(sum_xc2);
    sum_dy  = warp_reduce_sum(sum_dy);
    sum_dyx = warp_reduce_sum(sum_dyx);
    if constexpr (block_size > WARP_SIZE) {
        constexpr int n_warps = block_size / WARP_SIZE;
        __shared__ float s_a[n_warps];
        __shared__ float s_b[n_warps];
        __shared__ float s_c[n_warps];
        const int wid = tid / WARP_SIZE;
        const int lid = tid % WARP_SIZE;
        if (lid == 0) { s_a[wid] = sum_xc2; s_b[wid] = sum_dy; s_c[wid] = sum_dyx; }
        __syncthreads();
        sum_xc2 = warp_reduce_sum(lid < n_warps ? s_a[lid] : 0.0f);
        sum_dy  = warp_reduce_sum(lid < n_warps ? s_b[lid] : 0.0f);
        sum_dyx = warp_reduce_sum(lid < n_warps ? s_c[lid] : 0.0f);
    }

    const float var_eps = sum_xc2 / (float) ncols + eps;
    const float inv_std = rsqrtf(var_eps);
    const float c_dy    = sum_dy / (float) ncols;
    const float c_xc    = sum_dyx / ((float) ncols * var_eps);

    for (int col = tid; col < ncols; col += block_size) {
        const float xc = xf[col] - mean;
        dst[col] = inv_std * (grad[col] - c_dy - xc * c_xc);
    }
}

void ggml_cuda_op_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0];
    const ggml_tensor * src0f = dst->src[1];
    GGML_ASSERT(ggml_is_contiguous(grad) && ggml_is_contiguous(src0f) && ggml_is_contiguous(dst));
    GGML_ASSERT(grad->type == GGML_TYPE_F32 && src0f->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    const int ncols = (int) src0f->ne[0];
    const int nrows = (int) ggml_nrows(src0f);
    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);
    cudaStream_t stream = ctx.stream();
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(
            (const float *) grad->data, (const float *) src0f->data, (float *) dst->data, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(
            (const float *) grad->data, (const float *) src0f->data, (float *) dst->data, ncols, eps);
    }
}

// Fused MUL(grad, weight) + RMS_NORM_BACK(d_norm, x) → d_x
// Saves one kernel launch + one intermediate buffer read/write.
// mul_node is the MUL, rms_back_node is the RMS_NORM_BACK.
void ggml_cuda_op_rms_norm_back_fused(ggml_backend_cuda_context & ctx,
                                       ggml_tensor * mul_node,
                                       ggml_tensor * rms_back_node) {
    // rms_back_node->src[0] = MUL output (d_norm), src[1] = x (forward input)
    const ggml_tensor * src0f = rms_back_node->src[1]; // forward input x

    // Identify the weight tensor: it's the MUL src that is NOT the upstream gradient.
    // The upstream gradient has the same shape as src0f (2D), weight is 1D [ncols].
    const ggml_tensor * mul_src0 = mul_node->src[0];
    const ggml_tensor * mul_src1 = mul_node->src[1];

    const ggml_tensor * upstream_grad;
    const ggml_tensor * weight;
    if (ggml_nrows(mul_src0) > 1 && ggml_nrows(mul_src1) == 1) {
        upstream_grad = mul_src0;
        weight = mul_src1;
    } else if (ggml_nrows(mul_src1) > 1 && ggml_nrows(mul_src0) == 1) {
        upstream_grad = mul_src1;
        weight = mul_src0;
    } else {
        // Both have same shape — can't distinguish, use the backward convention:
        // ggml_mul(grad, weight) → src[0]=grad, src[1]=weight
        upstream_grad = mul_src0;
        weight = mul_src1;
    }

    const float * grad_d    = (const float *) upstream_grad->data;
    const float * weight_d  = (const float *) weight->data;
    float       * dst_d     = (float       *) rms_back_node->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(upstream_grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(weight->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, rms_back_node->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    GGML_ASSERT(ggml_is_contiguous(upstream_grad) && ggml_is_contiguous(rms_back_node));
    rms_norm_back_f32_cuda(grad_d, src0f, dst_d, weight_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}
