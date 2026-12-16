#include "ggml.h"
#include "common.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "convert.cuh"

template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false>
static __global__ void mul_mat_vec_f(
        const T * __restrict__ x, const float * __restrict__ y, const int32_t * __restrict__ ids, const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const int ncols2, const int nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
    const int row         = blockIdx.x;
    const int channel_dst = blockIdx.y;
    const int channel_x   = ids ? ids[channel_dst]          : fastdiv((uint32_t) channel_dst, channel_ratio);
    const int channel_y   = ids ? channel_dst % nchannels_y : channel_dst;
    const int sample_dst  = blockIdx.z;
    if (ids && channel_x < 0) {
        // a negative expert id is a skipped (token, slot) pair: its output row is exactly zero (no read of expert -1)
        if (threadIdx.x < ncols_dst) {
            dst[int64_t(sample_dst)*stride_sample_dst + channel_dst*stride_channel_dst + threadIdx.x*stride_col_dst + row] = 0.0f;
        }
        return;
    }
    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;
    const int tid         = threadIdx.x;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    x   += int64_t(sample_x)  *stride_sample_x   + channel_x  *stride_channel_x   + row*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + channel_y  *stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + channel_dst*stride_channel_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr;
        glu_op = fusion.glu_op;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + channel_x  *stride_channel_x   + row*stride_row;
    }
    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + channel_bias*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + channel_bias*stride_channel_dst;
        }
    }

    const float2 * y2 = (const float2 *) y;

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if constexpr (std::is_same_v<T, float>) {
        const float2 * x2 = (const float2 *) x;
        const float2 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const float2 *) gate_x;
            }
        }

        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
            float2 tmpx_gate = make_float2(0.0f, 0.0f);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
        }
    } else if constexpr (std::is_same_v<T, half>) {
        const half2 * x2 = (const half2 *) x;
        const half2 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const half2 *) gate_x;
            }
        }

        if (std::is_same_v<type_acc, float>) {
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = __half22float2(x2[col2]);
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = __half22float2(gate_x2[col2]);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else {
#ifdef FP16_AVAILABLE
            half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
            half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const half2 tmpx = x2[col2];
                half2 tmpx_gate = make_half2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                        }
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
            }

            if constexpr (has_fusion) {
                if (use_gate) {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                    }
                }
            }
#else
            NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
        }
    } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
        const int * x2 = (const int *) x;
        const int * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const int *) gate_x;
            }
        }
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const int tmpx = x2[col2];
            int tmpx_gate = 0;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                        const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                        ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                    }
                }
            }
        }
#else
        const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
        const nv_bfloat162 * gate_x2 = nullptr;
        if constexpr (has_fusion) {
            if (use_gate) {
                gate_x2 = (const nv_bfloat162 *) gate_x;
            }
        }
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const nv_bfloat162 tmpx = x2[col2];
            nv_bfloat162 tmpx_gate;
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmpx_gate = gate_x2[col2];
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float2 tmpy = y2[j*stride_col_y2 + col2];
                ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                if constexpr (has_fusion) {
                    if (use_gate) {
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                        ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                    }
                }
            }
        }
#endif
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size>(sumf_gate[j]);
            }
        }

        if (block_size > warp_size) {
            buf_iw[tid/warp_size] = sumf[j];
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid/warp_size] = sumf_gate[j];
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size>(sumf[j]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sumf_gate[j] = buf_iw_gate[tid];
                        sumf_gate[j] = warp_reduce_sum<warp_size>(sumf_gate[j]);
                    }
                }
            }

            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }

    float value = sumf[tid];

    if constexpr (has_fusion) {
        if (use_bias) {
            value += x_bias[tid*stride_col_dst + row];
        }

        if (use_gate) {
            float gate_value = sumf_gate[tid];
            if (use_gate_bias) {
                gate_value += gate_bias[tid*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                }
                default:
                    break;
            }
        }
    }

    dst[tid*stride_col_dst + row] = value;

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, glu_op, gate_x, x_bias, gate_bias, sumf_gate);
    }
}

// Vectorized BF16 x F32 matvec fast path for ncols_dst in 1..5 (8 BF16 elements = 16B uint4 per thread per iter).
// Reads BF16 weights once per row across all ncols_dst columns, avoiding shared-memory syncs when ncols <= 512.
template <int ROWS_PER_BLOCK, int WARPS_PER_ROW, int NCOLS_DST>
static __global__ void mul_mat_vec_bf16_vec8(
        const nv_bfloat16 * __restrict__ x,
        const float       * __restrict__ y,
        float             * __restrict__ dst,
        const int ncols8,
        const int nrows,
        const int stride_row8,
        const int stride_col_y4,
        const int stride_col_dst,
        const uint3 channel_ratio,
        const int stride_channel_x8,
        const int stride_channel_y4,
        const int stride_channel_dst,
        const uint3 sample_ratio,
        const int stride_sample_x8,
        const int stride_sample_y4,
        const int stride_sample_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x    = fastdiv((uint32_t) sample_dst,  sample_ratio);

    const uint4  * x8_base = (const uint4  *) x + (int64_t) sample_x   * stride_sample_x8 + (int64_t) channel_x   * stride_channel_x8;
    const float4 * y4      = (const float4 *) y + (int64_t) sample_dst * stride_sample_y4 + (int64_t) channel_dst * stride_channel_y4;
    float        * dst_p   = dst                + (int64_t) sample_dst * stride_sample_dst + (int64_t) channel_dst * stride_channel_dst;

    if constexpr (WARPS_PER_ROW == 1) {
        const int warp_id = threadIdx.x / warp_size;
        const int lane    = threadIdx.x & (warp_size - 1);
        const int row     = blockIdx.x * ROWS_PER_BLOCK + warp_id;
        if (row >= nrows) {
            return;
        }
        const uint4 * x8 = x8_base + (int64_t) row * stride_row8;
        float sum[NCOLS_DST];
        #pragma unroll
        for (int j = 0; j < NCOLS_DST; ++j) {
            sum[j] = 0.0f;
        }
        if constexpr (NCOLS_DST == 1) {
            int col8 = lane;
            for (; col8 + warp_size < ncols8; col8 += 2 * warp_size) {
                const uint4  w0  = x8[col8];
                const uint4  w1  = x8[col8 + warp_size];
                const float4 y00 = y4[col8 * 2 + 0];
                const float4 y01 = y4[col8 * 2 + 1];
                const float4 y10 = y4[(col8 + warp_size) * 2 + 0];
                const float4 y11 = y4[(col8 + warp_size) * 2 + 1];
                sum[0] = fmaf(__uint_as_float(w0.x << 16),         y00.x, sum[0]);
                sum[0] = fmaf(__uint_as_float(w0.x & 0xFFFF0000u), y00.y, sum[0]);
                sum[0] = fmaf(__uint_as_float(w0.y << 16),         y00.z, sum[0]);
                sum[0] = fmaf(__uint_as_float(w0.y & 0xFFFF0000u), y00.w, sum[0]);
                sum[0] = fmaf(__uint_as_float(w0.z << 16),         y01.x, sum[0]);
                sum[0] = fmaf(__uint_as_float(w0.z & 0xFFFF0000u), y01.y, sum[0]);
                sum[0] = fmaf(__uint_as_float(w0.w << 16),         y01.z, sum[0]);
                sum[0] = fmaf(__uint_as_float(w0.w & 0xFFFF0000u), y01.w, sum[0]);
                sum[0] = fmaf(__uint_as_float(w1.x << 16),         y10.x, sum[0]);
                sum[0] = fmaf(__uint_as_float(w1.x & 0xFFFF0000u), y10.y, sum[0]);
                sum[0] = fmaf(__uint_as_float(w1.y << 16),         y10.z, sum[0]);
                sum[0] = fmaf(__uint_as_float(w1.y & 0xFFFF0000u), y10.w, sum[0]);
                sum[0] = fmaf(__uint_as_float(w1.z << 16),         y11.x, sum[0]);
                sum[0] = fmaf(__uint_as_float(w1.z & 0xFFFF0000u), y11.y, sum[0]);
                sum[0] = fmaf(__uint_as_float(w1.w << 16),         y11.z, sum[0]);
                sum[0] = fmaf(__uint_as_float(w1.w & 0xFFFF0000u), y11.w, sum[0]);
            }
            if (col8 < ncols8) {
                const uint4  w  = x8[col8];
                const float4 y0 = y4[col8 * 2 + 0];
                const float4 y1 = y4[col8 * 2 + 1];
                sum[0] = fmaf(__uint_as_float(w.x << 16),         y0.x, sum[0]);
                sum[0] = fmaf(__uint_as_float(w.x & 0xFFFF0000u), y0.y, sum[0]);
                sum[0] = fmaf(__uint_as_float(w.y << 16),         y0.z, sum[0]);
                sum[0] = fmaf(__uint_as_float(w.y & 0xFFFF0000u), y0.w, sum[0]);
                sum[0] = fmaf(__uint_as_float(w.z << 16),         y1.x, sum[0]);
                sum[0] = fmaf(__uint_as_float(w.z & 0xFFFF0000u), y1.y, sum[0]);
                sum[0] = fmaf(__uint_as_float(w.w << 16),         y1.z, sum[0]);
                sum[0] = fmaf(__uint_as_float(w.w & 0xFFFF0000u), y1.w, sum[0]);
            }
        } else {
            for (int col8 = lane; col8 < ncols8; col8 += warp_size) {
                const uint4 w  = x8[col8];
                const float w0 = __uint_as_float(w.x << 16);
                const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
                const float w2 = __uint_as_float(w.y << 16);
                const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
                const float w4 = __uint_as_float(w.z << 16);
                const float w5 = __uint_as_float(w.z & 0xFFFF0000u);
                const float w6 = __uint_as_float(w.w << 16);
                const float w7 = __uint_as_float(w.w & 0xFFFF0000u);
                #pragma unroll
                for (int j = 0; j < NCOLS_DST; ++j) {
                    const float4 y0 = y4[(int64_t) j * stride_col_y4 + col8 * 2 + 0];
                    const float4 y1 = y4[(int64_t) j * stride_col_y4 + col8 * 2 + 1];
                    sum[j] = fmaf(w0, y0.x, sum[j]);
                    sum[j] = fmaf(w1, y0.y, sum[j]);
                    sum[j] = fmaf(w2, y0.z, sum[j]);
                    sum[j] = fmaf(w3, y0.w, sum[j]);
                    sum[j] = fmaf(w4, y1.x, sum[j]);
                    sum[j] = fmaf(w5, y1.y, sum[j]);
                    sum[j] = fmaf(w6, y1.z, sum[j]);
                    sum[j] = fmaf(w7, y1.w, sum[j]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < NCOLS_DST; ++j) {
            sum[j] = warp_reduce_sum<warp_size>(sum[j]);
            if (lane == 0) {
                dst_p[(int64_t) j * stride_col_dst + row] = sum[j];
            }
        }
    } else {
        constexpr int block_size = WARPS_PER_ROW * warp_size;
        const int row = blockIdx.x;
        const int tid = threadIdx.x;
        const uint4 * x8 = x8_base + (int64_t) row * stride_row8;
        float sum[NCOLS_DST];
        #pragma unroll
        for (int j = 0; j < NCOLS_DST; ++j) {
            sum[j] = 0.0f;
        }
        for (int col8 = tid; col8 < ncols8; col8 += block_size) {
            const uint4 w  = x8[col8];
            const float w0 = __uint_as_float(w.x << 16);
            const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(w.y << 16);
            const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
            const float w4 = __uint_as_float(w.z << 16);
            const float w5 = __uint_as_float(w.z & 0xFFFF0000u);
            const float w6 = __uint_as_float(w.w << 16);
            const float w7 = __uint_as_float(w.w & 0xFFFF0000u);
            #pragma unroll
            for (int j = 0; j < NCOLS_DST; ++j) {
                const float4 y0 = y4[(int64_t) j * stride_col_y4 + col8 * 2 + 0];
                const float4 y1 = y4[(int64_t) j * stride_col_y4 + col8 * 2 + 1];
                sum[j] = fmaf(w0, y0.x, sum[j]);
                sum[j] = fmaf(w1, y0.y, sum[j]);
                sum[j] = fmaf(w2, y0.z, sum[j]);
                sum[j] = fmaf(w3, y0.w, sum[j]);
                sum[j] = fmaf(w4, y1.x, sum[j]);
                sum[j] = fmaf(w5, y1.y, sum[j]);
                sum[j] = fmaf(w6, y1.z, sum[j]);
                sum[j] = fmaf(w7, y1.w, sum[j]);
            }
        }
        __shared__ float s_sum[WARPS_PER_ROW][NCOLS_DST];
        const int warp_id = tid / warp_size;
        const int lane    = tid & (warp_size - 1);
        #pragma unroll
        for (int j = 0; j < NCOLS_DST; ++j) {
            sum[j] = warp_reduce_sum<warp_size>(sum[j]);
            if (lane == 0) {
                s_sum[warp_id][j] = sum[j];
            }
        }
        __syncthreads();
        if (tid < NCOLS_DST) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_ROW; ++w) {
                total += s_sum[w][tid];
            }
            dst_p[(int64_t) tid * stride_col_dst + row] = total;
        }
    }
}

// Vectorized F16 matvec (8 halves per load = uint4, FP32 accumulation).
// Supports both standard MUL_MAT (ids == nullptr) and MoE MUL_MAT_ID (ids != nullptr, with negative id skip).
template <int ROWS_PER_BLOCK, int WARPS_PER_ROW, int NCOLS_DST>
static __global__ void mul_mat_vec_f16_vec8(
        const half    * __restrict__ x,
        const float   * __restrict__ y,
        const int32_t * __restrict__ ids,
        float         * __restrict__ dst,
        const int ncols8,
        const int nrows,
        const int nchannels_y,
        const int stride_row8,
        const int stride_col_y4,
        const int stride_col_dst,
        const uint3 channel_ratio,
        const int stride_channel_x8,
        const int stride_channel_y4,
        const int stride_channel_dst,
        const uint3 sample_ratio,
        const int stride_sample_x8,
        const int stride_sample_y4,
        const int stride_sample_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int channel_x   = ids ? ids[channel_dst] : fastdiv((uint32_t) channel_dst, channel_ratio);

    float * dst_p = dst + (int64_t) sample_dst * stride_sample_dst + (int64_t) channel_dst * stride_channel_dst;

    if constexpr (WARPS_PER_ROW == 1) {
        const int warp_id = threadIdx.x / warp_size;
        const int lane    = threadIdx.x & (warp_size - 1);
        const int row     = blockIdx.x * ROWS_PER_BLOCK + warp_id;
        if (row >= nrows) {
            return;
        }
        if (ids && channel_x < 0) {
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < NCOLS_DST; ++j) {
                    dst_p[(int64_t) j * stride_col_dst + row] = 0.0f;
                }
            }
            return;
        }
        const int channel_y = ids ? (channel_dst % nchannels_y) : channel_dst;
        const int sample_x  = fastdiv((uint32_t) sample_dst, sample_ratio);
        const uint4  * x8   = (const uint4  *) x + (int64_t) sample_x   * stride_sample_x8 + (int64_t) channel_x * stride_channel_x8 + (int64_t) row * stride_row8;
        const float4 * y4   = (const float4 *) y + (int64_t) sample_dst * stride_sample_y4 + (int64_t) channel_y * stride_channel_y4;

        float sum[NCOLS_DST];
        #pragma unroll
        for (int j = 0; j < NCOLS_DST; ++j) {
            sum[j] = 0.0f;
        }
        for (int col8 = lane; col8 < ncols8; col8 += warp_size) {
            const uint4 w = x8[col8];
            __half2 h01, h23, h45, h67;
            memcpy(&h01, &w.x, sizeof(h01));
            memcpy(&h23, &w.y, sizeof(h23));
            memcpy(&h45, &w.z, sizeof(h45));
            memcpy(&h67, &w.w, sizeof(h67));
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            const float2 f45 = __half22float2(h45);
            const float2 f67 = __half22float2(h67);
            #pragma unroll
            for (int j = 0; j < NCOLS_DST; ++j) {
                const float4 y0 = y4[(int64_t) j * stride_col_y4 + col8 * 2 + 0];
                const float4 y1 = y4[(int64_t) j * stride_col_y4 + col8 * 2 + 1];
                sum[j] = fmaf(f01.x, y0.x, sum[j]);
                sum[j] = fmaf(f01.y, y0.y, sum[j]);
                sum[j] = fmaf(f23.x, y0.z, sum[j]);
                sum[j] = fmaf(f23.y, y0.w, sum[j]);
                sum[j] = fmaf(f45.x, y1.x, sum[j]);
                sum[j] = fmaf(f45.y, y1.y, sum[j]);
                sum[j] = fmaf(f67.x, y1.z, sum[j]);
                sum[j] = fmaf(f67.y, y1.w, sum[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < NCOLS_DST; ++j) {
            sum[j] = warp_reduce_sum<warp_size>(sum[j]);
            if (lane == 0) {
                dst_p[(int64_t) j * stride_col_dst + row] = sum[j];
            }
        }
    } else {
        constexpr int block_size = WARPS_PER_ROW * warp_size;
        const int row = blockIdx.x;
        const int tid = threadIdx.x;
        if (ids && channel_x < 0) {
            if (tid < NCOLS_DST) {
                dst_p[(int64_t) tid * stride_col_dst + row] = 0.0f;
            }
            return;
        }
        const int channel_y = ids ? (channel_dst % nchannels_y) : channel_dst;
        const int sample_x  = fastdiv((uint32_t) sample_dst, sample_ratio);
        const uint4  * x8   = (const uint4  *) x + (int64_t) sample_x   * stride_sample_x8 + (int64_t) channel_x * stride_channel_x8 + (int64_t) row * stride_row8;
        const float4 * y4   = (const float4 *) y + (int64_t) sample_dst * stride_sample_y4 + (int64_t) channel_y * stride_channel_y4;

        float sum[NCOLS_DST];
        #pragma unroll
        for (int j = 0; j < NCOLS_DST; ++j) {
            sum[j] = 0.0f;
        }
        for (int col8 = tid; col8 < ncols8; col8 += block_size) {
            const uint4 w = x8[col8];
            __half2 h01, h23, h45, h67;
            memcpy(&h01, &w.x, sizeof(h01));
            memcpy(&h23, &w.y, sizeof(h23));
            memcpy(&h45, &w.z, sizeof(h45));
            memcpy(&h67, &w.w, sizeof(h67));
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            const float2 f45 = __half22float2(h45);
            const float2 f67 = __half22float2(h67);
            #pragma unroll
            for (int j = 0; j < NCOLS_DST; ++j) {
                const float4 y0 = y4[(int64_t) j * stride_col_y4 + col8 * 2 + 0];
                const float4 y1 = y4[(int64_t) j * stride_col_y4 + col8 * 2 + 1];
                sum[j] = fmaf(f01.x, y0.x, sum[j]);
                sum[j] = fmaf(f01.y, y0.y, sum[j]);
                sum[j] = fmaf(f23.x, y0.z, sum[j]);
                sum[j] = fmaf(f23.y, y0.w, sum[j]);
                sum[j] = fmaf(f45.x, y1.x, sum[j]);
                sum[j] = fmaf(f45.y, y1.y, sum[j]);
                sum[j] = fmaf(f67.x, y1.z, sum[j]);
                sum[j] = fmaf(f67.y, y1.w, sum[j]);
            }
        }
        __shared__ float s_sum[WARPS_PER_ROW][NCOLS_DST];
        const int warp_id = tid / warp_size;
        const int lane    = tid & (warp_size - 1);
        #pragma unroll
        for (int j = 0; j < NCOLS_DST; ++j) {
            sum[j] = warp_reduce_sum<warp_size>(sum[j]);
            if (lane == 0) {
                s_sum[warp_id][j] = sum[j];
            }
        }
        __syncthreads();
        if (tid < NCOLS_DST) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_ROW; ++w) {
                total += s_sum[w][tid];
            }
            dst_p[(int64_t) tid * stride_col_dst + row] = total;
        }
    }
}

template<typename T, typename type_acc, int ncols_dst, int block_size>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true><<<block_nums, block_dims, nbytes_shared, stream>>>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);
            return;
       }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    mul_mat_vec_f<T, type_acc, ncols_dst, block_size><<<block_nums, block_dims, nbytes_shared, stream>>>
        (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst);

}

template <typename T, typename type_acc, int ncols_dst>
void launch_mul_mat_vec_f_cuda(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        cudaStream_t stream) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if(ggml_cuda_info().devices[device].cc > GGML_CUDA_CC_OFFSET_AMD && ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

    if constexpr (std::is_same_v<T, nv_bfloat16> && ncols_dst <= 8) {
        if (!has_fusion && ids == nullptr &&
            (ncols & 7) == 0 && (stride_row & 7) == 0 &&
            (stride_col_y & 3) == 0 &&
            (stride_channel_x & 7) == 0 && (stride_sample_x & 7) == 0 &&
            (stride_channel_y & 3) == 0 && (stride_sample_y & 3) == 0 &&
            ((((uintptr_t) x) & 15) == 0) && ((((uintptr_t) y) & 15) == 0)) {
            if (ncols <= 512 || nrows >= 256) {
                constexpr int ROWS_PER_BLOCK = 4;
                const dim3 grid((unsigned) ((nrows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) nchannels_dst, (unsigned) nsamples_dst);
                const dim3 block((unsigned) (ROWS_PER_BLOCK * warp_size), 1, 1);
                mul_mat_vec_bf16_vec8<ROWS_PER_BLOCK, 1, ncols_dst><<<grid, block, 0, stream>>>(
                    x, y, dst, (int) (ncols >> 3), (int) nrows, (int) (stride_row >> 3),
                    (int) (stride_col_y >> 2), (int) stride_col_dst,
                    channel_ratio_fd, (int) (stride_channel_x >> 3), (int) (stride_channel_y >> 2), (int) stride_channel_dst,
                    sample_ratio_fd,  (int) (stride_sample_x  >> 3), (int) (stride_sample_y  >> 2), (int) stride_sample_dst);
            } else {
                constexpr int WARPS_PER_ROW = 4;
                const dim3 grid((unsigned) nrows, (unsigned) nchannels_dst, (unsigned) nsamples_dst);
                const dim3 block((unsigned) (WARPS_PER_ROW * warp_size), 1, 1);
                mul_mat_vec_bf16_vec8<1, WARPS_PER_ROW, ncols_dst><<<grid, block, 0, stream>>>(
                    x, y, dst, (int) (ncols >> 3), (int) nrows, (int) (stride_row >> 3),
                    (int) (stride_col_y >> 2), (int) stride_col_dst,
                    channel_ratio_fd, (int) (stride_channel_x >> 3), (int) (stride_channel_y >> 2), (int) stride_channel_dst,
                    sample_ratio_fd,  (int) (stride_sample_x  >> 3), (int) (stride_sample_y  >> 2), (int) stride_sample_dst);
            }
            return;
        }
    }

    if constexpr (std::is_same_v<T, half> && ncols_dst <= 8) {
        if (!has_fusion &&
            (ncols & 7) == 0 && (stride_row & 7) == 0 &&
            (stride_col_y & 3) == 0 &&
            (stride_channel_x & 7) == 0 && (stride_sample_x & 7) == 0 &&
            (stride_channel_y & 3) == 0 && (stride_sample_y & 3) == 0 &&
            ((((uintptr_t) x) & 15) == 0) && ((((uintptr_t) y) & 15) == 0)) {
            if (ids != nullptr) {
                constexpr int ROWS_PER_BLOCK = 8;
                const dim3 grid((unsigned) ((nrows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) nchannels_dst, (unsigned) nsamples_dst);
                const dim3 block((unsigned) (ROWS_PER_BLOCK * warp_size), 1, 1);
                mul_mat_vec_f16_vec8<ROWS_PER_BLOCK, 1, ncols_dst><<<grid, block, 0, stream>>>(
                    x, y, ids, dst, (int) (ncols >> 3), (int) nrows, (int) nchannels_y, (int) (stride_row >> 3),
                    (int) (stride_col_y >> 2), (int) stride_col_dst,
                    channel_ratio_fd, (int) (stride_channel_x >> 3), (int) (stride_channel_y >> 2), (int) stride_channel_dst,
                    sample_ratio_fd,  (int) (stride_sample_x  >> 3), (int) (stride_sample_y  >> 2), (int) stride_sample_dst);
            } else if (ncols <= 512 || nrows >= 256) {
                constexpr int ROWS_PER_BLOCK = 4;
                const dim3 grid((unsigned) ((nrows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) nchannels_dst, (unsigned) nsamples_dst);
                const dim3 block((unsigned) (ROWS_PER_BLOCK * warp_size), 1, 1);
                mul_mat_vec_f16_vec8<ROWS_PER_BLOCK, 1, ncols_dst><<<grid, block, 0, stream>>>(
                    x, y, nullptr, dst, (int) (ncols >> 3), (int) nrows, (int) nchannels_y, (int) (stride_row >> 3),
                    (int) (stride_col_y >> 2), (int) stride_col_dst,
                    channel_ratio_fd, (int) (stride_channel_x >> 3), (int) (stride_channel_y >> 2), (int) stride_channel_dst,
                    sample_ratio_fd,  (int) (stride_sample_x  >> 3), (int) (stride_sample_y  >> 2), (int) stride_sample_dst);
            } else {
                constexpr int WARPS_PER_ROW = 4;
                const dim3 grid((unsigned) nrows, (unsigned) nchannels_dst, (unsigned) nsamples_dst);
                const dim3 block((unsigned) (WARPS_PER_ROW * warp_size), 1, 1);
                mul_mat_vec_f16_vec8<1, WARPS_PER_ROW, ncols_dst><<<grid, block, 0, stream>>>(
                    x, y, nullptr, dst, (int) (ncols >> 3), (int) nrows, (int) nchannels_y, (int) (stride_row >> 3),
                    (int) (stride_col_y >> 2), (int) stride_col_dst,
                    channel_ratio_fd, (int) (stride_channel_x >> 3), (int) (stride_channel_y >> 2), (int) stride_channel_dst,
                    sample_ratio_fd,  (int) (stride_sample_x  >> 3), (int) (stride_sample_y  >> 2), (int) stride_sample_dst);
            }
            return;
        }
    }

    const int nbytes_shared = warp_size*sizeof(float) + (has_fusion ? warp_size*sizeof(float) : 0);
    const dim3 block_nums(nrows, nchannels_dst, nsamples_dst);
    const dim3 block_dims(block_size_best, 1, 1);
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, stream);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, stream);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, stream);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, stream);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, stream);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, stream);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, stream);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, stream);
        } break;
        default: {
            GGML_ABORT("fatal error");
        } break;
    }
}

template <typename T, typename type_acc>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        cudaStream_t stream) {
    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

template<typename T>
static void mul_mat_vec_f_cuda(
        const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        enum ggml_prec prec, cudaStream_t stream) {

    if constexpr(std::is_same_v<T, half>) {
        if (prec == GGML_PREC_DEFAULT) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 == 1); // Implementation is only correct for  batch size 1.
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_cuda_mul_mat_prec(dst) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        fusion_local.glu_op = fusion->glu_op;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    GGML_ASSERT(!ids || ncols_dst == 1);

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, s11, s1,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 prec, ctx.stream());
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, s11, s1,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 prec, ctx.stream());
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, s11, s1,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 prec, ctx.stream());
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne0  =  dst->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_cuda_mul_mat_prec(dst) : GGML_PREC_F32;

    // ggml_cuda_op provides single, contiguous matrices
    const int64_t stride_row         = ne00;
    const int64_t stride_col_y       = ne10;
    const int64_t stride_col_dst     = id == ctx.device ? ne0 : row_diff; // main device has larger memory buffer
    const int64_t nchannels_x        = 1;
    const int64_t nchannels_y        = 1;
    const int64_t nchannels_dst      = 1;
    const int64_t stride_channel_x   = 0;
    const int64_t stride_channel_y   = 0;
    const int64_t stride_channel_dst = 0;
    const int64_t nsamples_x         = 1;
    const int64_t nsamples_dst       = 1;
    const int64_t stride_sample_x    = 0;
    const int64_t stride_sample_y    = 0;
    const int64_t stride_sample_dst  = 0;

    ggml_cuda_mm_fusion_args_device empty{};
    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, prec, stream);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, prec, stream);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, prec, stream);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    GGML_UNUSED_VARS(ctx, src1, dst, src1_ddq_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmvf(enum ggml_type type, int cc, const int64_t * src0_ne, const size_t * src0_nb, int64_t ne11) {
    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type);
    if (src0_nb[0] != ts) {
        return false;
    }

    // Pointers not aligned to the size of half2/nv_bfloat162/float2 would result in a crash:
    for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
        if (src0_nb[i] % (2*ts) != 0) {
            return false;
        }
    }

    switch (type) {
        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    return ne11 <= 4;
                }
                return ne11 <= 3;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp32_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= 8;
            }
            return ne11 <= 8;
        case GGML_TYPE_F16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (fp16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= 8;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp16_mma_hardware_available(cc)) {
                    if (GGML_CUDA_CC_IS_RDNA3(cc)) {
                        return ne11 <= 3;
                    }
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        return ne11 <= 5;
                    }
                    return ne11 <= 2;
                }
                return ne11 <= 8;
            }
            return ne11 <= 8;
        case GGML_TYPE_BF16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= 8;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (bf16_mma_hardware_available(cc)) {
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        return ne11 <= 5;
                    }
                    return ne11 <= 3;
                }
                return ne11 <= 8;
            }
            return ne11 <= 8;
        default:
            return false;
    }
}
