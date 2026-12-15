#include "convert.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "rope.cuh"

struct rope_corr_dims {
    float v[2];
};


struct mrope_sections {
    int v[4];
};

static __device__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
template<bool forward>
static __device__ void rope_yarn(
        const float theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_norm(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 + i1 * s01 + i2 * s02 + i3 * s03;
    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0;
        idst += row_indices[i2] * set_rows_stride;
    }

    const auto & store_coaelsced = [&](float x0, float x1) {
        if constexpr (std::is_same_v<float, D>) {
            float2 v = make_float2(x0, x1);
            ggml_cuda_memcpy_1<8>(dst + idst, &v);
        } else if constexpr (std::is_same_v<half, D>) {
            half2 v = make_half2(x0, x1);
            ggml_cuda_memcpy_1<4>(dst + idst, &v);
        }
    };
    if (i0 >= n_dims) {
        store_coaelsced(x[ix + 0], x[ix + 1]);
        return;
    }

    const float theta_base = pos[i2]*powf(theta_scale, i0/2.0f);

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + 1];

    store_coaelsced(x0 * cos_theta - x1 * sin_theta, x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_neox(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 >= n_dims) {
        dst[idst + i0 / 2 + 0] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 0]);
        dst[idst + i0 / 2 + 1] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 1]);

        return;
    }

    const float theta_base = pos[i2]*powf(theta_scale, i0/2.0f);

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims/2];

    dst[idst + 0]          = ggml_cuda_cast<D>(x0 * cos_theta - x1 * sin_theta);
    dst[idst + n_dims / 2] = ggml_cuda_cast<D>(x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T>
static __global__ void rope_multi(const T *            x,
                                  T *                  dst,
                                  const int            ne00,
                                  const int            ne01,
                                  const int            ne02,
                                  const int            s01,
                                  const int            s02,
                                  const int            s03,
                                  const int            s1,
                                  const int            s2,
                                  const int            s3,
                                  const int            n_dims,
                                  const int32_t *      pos,
                                  const float          freq_scale,
                                  const float          ext_factor,
                                  const float          attn_factor,
                                  const rope_corr_dims corr_dims,
                                  const float          theta_scale,
                                  const float *        freq_factors,
                                  const mrope_sections sections,
                                  const bool           is_imrope) {
    const int i0 = 2 * (blockDim.y * blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    if (i0 >= n_dims) {
        dst[idst + i0/2 + 0] = x[ix + i0/2 + 0];
        dst[idst + i0/2 + 1] = x[ix + i0/2 + 1];

        return;
    }

    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w = sections.v[1] + sections.v[0];
    const int sector = (i0 / 2) % sect_dims;

    float theta_base = 0.0;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {         // h
            theta_base = pos[i2 + ne02 * 1] * powf(theta_scale, i0 / 2.0f);
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {  // w
            theta_base = pos[i2 + ne02 * 2] * powf(theta_scale, i0 / 2.0f);
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {  // t
            theta_base = pos[i2] * powf(theta_scale, i0 / 2.0f);
        } else {
            theta_base = pos[i2 + ne02 * 3] * powf(theta_scale, i0 / 2.0f);
        }
    } else {
        if (sector < sections.v[0]) {
            theta_base = pos[i2] * powf(theta_scale, i0 / 2.0f);
        } else if (sector >= sections.v[0] && sector < sec_w) {
            theta_base = pos[i2 + ne02 * 1] * powf(theta_scale, i0 / 2.0f);
        } else if (sector >= sec_w && sector < sec_w + sections.v[2]) {
            theta_base = pos[i2 + ne02 * 2] * powf(theta_scale, i0 / 2.0f);
        } else if (sector >= sec_w + sections.v[2]) {
            theta_base = pos[i2 + ne02 * 3] * powf(theta_scale, i0 / 2.0f);
        }
    }

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims/2];

    dst[idst + 0]        = x0*cos_theta - x1*sin_theta;
    dst[idst + n_dims/2] = x0*sin_theta + x1*cos_theta;
}

template <bool forward, bool has_ff, typename T>
static __global__ void rope_vision(const T *            x,
                                   T *                  dst,
                                   const int            ne00,
                                   const int            ne01,
                                   const int            ne02,
                                   const int            s01,
                                   const int            s02,
                                   const int            s03,
                                   const int            s1,
                                   const int            s2,
                                   const int            s3,
                                   const int            n_dims,
                                   const int32_t *      pos,
                                   const float          freq_scale,
                                   const float          ext_factor,
                                   const float          attn_factor,
                                   const rope_corr_dims corr_dims,
                                   const float          theta_scale,
                                   const float *        freq_factors,
                                   const mrope_sections sections) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    const int sect_dims = sections.v[0] + sections.v[1];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (i0 / 2) % sect_dims;

    float theta_base = 0.0;
    if (sector < sections.v[0]) {
        const int p = sector;
        theta_base  = pos[i2] * powf(theta_scale, p);
    } else if (sector >= sections.v[0] && sector < sec_w) {
        const int p = sector - sections.v[0];
        theta_base  = pos[i2 + ne02] * powf(theta_scale, p);
    }

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims];

    dst[idst + 0]      = x0*cos_theta - x1*sin_theta;
    dst[idst + n_dims] = x0*sin_theta + x1*cos_theta;
}

template <bool forward, typename T, typename D>
static void rope_norm_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        rope_norm<forward, false><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride);
    } else {
        rope_norm<forward, true><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride);
    }
}

template <bool forward, typename T, typename D>
static void rope_neox_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        rope_neox<forward, false><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride);
    } else {
        rope_neox<forward, true><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride);
    }
}

template <bool forward, typename T>
static void rope_multi_cuda(const T *            x,
                            T *                  dst,
                            const int            ne00,
                            const int            ne01,
                            const int            ne02,
                            const int            s01,
                            const int            s02,
                            const int            s03,
                            const int            s1,
                            const int            s2,
                            const int            s3,
                            const int            n_dims,
                            const int            nr,
                            const int32_t *      pos,
                            const float          freq_scale,
                            const float          freq_base,
                            const float          ext_factor,
                            const float          attn_factor,
                            const rope_corr_dims corr_dims,
                            const float *        freq_factors,
                            const mrope_sections sections,
                            const bool           is_imrope,
                            cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        rope_multi<forward, false, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope);
    } else {
        rope_multi<forward, true, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope);
    }
}

template <bool forward, typename T>
static void rope_vision_cuda(const T *            x,
                             T *                  dst,
                             const int            ne00,
                             const int            ne01,
                             const int            ne02,
                             const int            s01,
                             const int            s02,
                             const int            s03,
                             const int            s1,
                             const int            s2,
                             const int            s3,
                             const int            n_dims,
                             const int            nr,
                             const int32_t *      pos,
                             const float          freq_scale,
                             const float          freq_base,
                             const float          ext_factor,
                             const float          attn_factor,
                             const rope_corr_dims corr_dims,
                             const float *        freq_factors,
                             const mrope_sections sections,
                             cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);
    // break down (head_dim, heads, seq) into (CUDA_ROPE_BLOCK_SIZE, x, heads * seq)
    // where x ~= ceil(head_dim / CUDA_ROPE_BLOCK_SIZE);

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    if (freq_factors == nullptr) {
        rope_vision<forward, false, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    } else {
        rope_vision<forward, true, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    }
}

template <bool forward>
void ggml_cuda_op_rope_impl(ggml_backend_cuda_context & ctx,
                            ggml_tensor *               dst,
                            const ggml_tensor *         set_rows = nullptr) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;

    void *          dst_d           = dst->data;
    const int64_t * row_indices     = nullptr;
    ggml_type       dst_type        = dst->type;
    int             set_rows_stride = 0;

    if (set_rows != nullptr) {
        GGML_ASSERT(forward);
        dst_d           = set_rows->data;
        row_indices     = (const int64_t *) set_rows->src[1]->data;
        dst_type        = set_rows->type;
        set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    }
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    // When not fused, src0 and dst types must match
    // When fused (ROPE+VIEW+SET_ROWS), src0 may be F32 and dst may be F16
    GGML_ASSERT(src0->type == dst->type || (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16));

    const int64_t ne00 = src0->ne[0]; // head dims
    const int64_t ne01 = src0->ne[1]; // num heads
    const int64_t ne02 = src0->ne[2]; // num heads
    const int64_t nr = ggml_nrows(src0);

    const size_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const size_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    const size_t s03 = src0->nb[3] / ggml_type_size(src0->type);

    const size_t s1 = dst->nb[1] / ggml_type_size(dst->type);
    const size_t s2 = dst->nb[2] / ggml_type_size(dst->type);
    const size_t s3 = dst->nb[3] / ggml_type_size(dst->type);

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    //const int n_ctx      = ((int32_t *) dst->op_params)[3];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    mrope_sections sections;

    // RoPE alteration for extended context
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const bool is_neox = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (is_mrope) {
        GGML_ASSERT(sections.v[0] > 0 || sections.v[1] > 0 || sections.v[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne00/2);
    }

    const int32_t * pos = (const int32_t *) src1_d;

    const float * freq_factors = nullptr;
    if (src2 != nullptr) {
        freq_factors = (const float *) src2->data;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);

    // compute
    if (is_neox) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_neox_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_mrope && !is_vision) {
        if (src0->type == GGML_TYPE_F32) {
            rope_multi_cuda<forward>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                     s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                     corr_dims, freq_factors, sections, is_imrope, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_multi_cuda<forward>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                     s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                     corr_dims, freq_factors, sections, is_imrope, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_vision) {
        if (src0->type == GGML_TYPE_F32) {
            rope_vision_cuda<forward>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_vision_cuda<forward>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_norm_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    }
}

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<true>(ctx, dst);
}

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<false>(ctx, dst);
}

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * set_rows) {
    ggml_cuda_op_rope_impl<true>(ctx, rope, set_rows);
}

// Fast 1-warp zero-shmem kernel for RMS_NORM + MUL + NEOX ROPE (+ optional VIEW + SET_ROWS)
// when ne00 == 128 && n_dims == 128 (Qwen3, Llama, etc.).
// On 32-lane warps each lane holds 4 elements (t, t+32, t+64, t+96): both NeoX pairs
// (t, t+64) and (t+32, t+96) are already resident in the same lane's registers.
// On 64-lane wavefronts each lane holds 2 elements (t, t+64): 1 NeoX pair per lane.
template <bool has_ff, typename D>
static __global__ void rms_norm_mul_rope_neox_128_warp(
        const float * __restrict__ x,
        const float * __restrict__ w,
        D * __restrict__           dst,
        const int                  ne01,
        const int                  ne02,
        const int64_t              s01,
        const int64_t              s02,
        const int64_t              s03,
        const int64_t              s1,
        const int64_t              s2,
        const int64_t              s3,
        const float                eps,
        const int32_t * __restrict__ pos,
        const float                freq_scale,
        const float                ext_factor,
        const float                attn_factor,
        const rope_corr_dims       corr_dims,
        const float                theta_scale,
        const float * __restrict__ freq_factors,
        const int64_t * __restrict__ row_indices,
        const int64_t              set_rows_stride) {
    const int row_dst = blockIdx.x;
    const int i3      = row_dst / (ne01 * ne02);
    const int rem     = row_dst - i3 * (ne01 * ne02);
    const int i2      = rem / ne01;
    const int i1      = rem - i2 * ne01;

    const int64_t ix_row = (int64_t) i1 * s01 + (int64_t) i2 * s02 + (int64_t) i3 * s03;
    const int64_t idst_row = (set_rows_stride != 0)
        ? (row_indices[i2] * set_rows_stride + (int64_t) i1 * s1)
        : ((int64_t) i1 * s1 + (int64_t) i2 * s2 + (int64_t) i3 * s3);

    const float * xr = x + ix_row;
    D *           dr = dst + idst_row;

    const int   tid   = threadIdx.x;
    const float pos_f = (float) pos[i2];

    if constexpr (WARP_SIZE == 32) {
        const float x0 = xr[tid +  0];
        const float x1 = xr[tid + 32];
        const float x2 = xr[tid + 64];
        const float x3 = xr[tid + 96];

        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss = warp_reduce_sum(ss);
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

        const float v0 = x0 * inv_rms * w[tid +  0];
        const float v1 = x1 * inv_rms * w[tid + 32];
        const float v2 = x2 * inv_rms * w[tid + 64];
        const float v3 = x3 * inv_rms * w[tid + 96];

        // Pair 0: (tid, tid + 64), i0 = 2 * tid
        {
            const int   p0 = tid;
            const float ff = has_ff ? freq_factors[p0] : 1.0f;
            float cos_t, sin_t;
            rope_yarn<true>(pos_f * powf(theta_scale, (float) p0) / ff, freq_scale, corr_dims, 2 * p0, ext_factor, attn_factor, cos_t, sin_t);
            dr[p0 +  0] = ggml_cuda_cast<D>(v0 * cos_t - v2 * sin_t);
            dr[p0 + 64] = ggml_cuda_cast<D>(v0 * sin_t + v2 * cos_t);
        }
        // Pair 1: (tid + 32, tid + 96), i0 = 2 * (tid + 32)
        {
            const int   p1 = tid + 32;
            const float ff = has_ff ? freq_factors[p1] : 1.0f;
            float cos_t, sin_t;
            rope_yarn<true>(pos_f * powf(theta_scale, (float) p1) / ff, freq_scale, corr_dims, 2 * p1, ext_factor, attn_factor, cos_t, sin_t);
            dr[p1 +  0] = ggml_cuda_cast<D>(v1 * cos_t - v3 * sin_t);
            dr[p1 + 64] = ggml_cuda_cast<D>(v1 * sin_t + v3 * cos_t);
        }
    } else {
        // WARP_SIZE == 64 (AMD RDNA/CDNA wave64)
        const float x0 = xr[tid +  0];
        const float x1 = xr[tid + 64];

        float ss = x0 * x0 + x1 * x1;
        ss = warp_reduce_sum(ss);
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

        const float v0 = x0 * inv_rms * w[tid +  0];
        const float v1 = x1 * inv_rms * w[tid + 64];

        const float ff = has_ff ? freq_factors[tid] : 1.0f;
        float cos_t, sin_t;
        rope_yarn<true>(pos_f * powf(theta_scale, (float) tid) / ff, freq_scale, corr_dims, 2 * tid, ext_factor, attn_factor, cos_t, sin_t);
        dr[tid +  0] = ggml_cuda_cast<D>(v0 * cos_t - v1 * sin_t);
        dr[tid + 64] = ggml_cuda_cast<D>(v0 * sin_t + v1 * cos_t);
    }
}

// General fused RMS_NORM + MUL + ROPE (+ optional VIEW + SET_ROWS) for any even ne00 <= 512,
// supporting both NEOX and NORMAL RoPE, partial RoPE (n_dims < ne00), F32 or F16 output.
template <bool is_neox, bool has_ff, typename D>
static __global__ void rms_norm_mul_rope_general(
        const float * __restrict__ x,
        const float * __restrict__ w,
        D * __restrict__           dst,
        const int                  ne00,
        const int                  ne01,
        const int                  ne02,
        const int64_t              s01,
        const int64_t              s02,
        const int64_t              s03,
        const int64_t              s1,
        const int64_t              s2,
        const int64_t              s3,
        const int                  n_dims,
        const float                eps,
        const int32_t * __restrict__ pos,
        const float                freq_scale,
        const float                ext_factor,
        const float                attn_factor,
        const rope_corr_dims       corr_dims,
        const float                theta_scale,
        const float * __restrict__ freq_factors,
        const int64_t * __restrict__ row_indices,
        const int64_t              set_rows_stride) {
    __shared__ float s_row[512];
    __shared__ float s_warp[32];

    const int row_dst = blockIdx.x;
    const int i3      = row_dst / (ne01 * ne02);
    const int rem     = row_dst - i3 * (ne01 * ne02);
    const int i2      = rem / ne01;
    const int i1      = rem - i2 * ne01;

    const int64_t ix_row = (int64_t) i1 * s01 + (int64_t) i2 * s02 + (int64_t) i3 * s03;
    const int64_t idst_row = (set_rows_stride != 0)
        ? (row_indices[i2] * set_rows_stride + (int64_t) i1 * s1)
        : ((int64_t) i1 * s1 + (int64_t) i2 * s2 + (int64_t) i3 * s3);

    const float * xr = x + ix_row;
    D *           dr = dst + idst_row;

    const int tid = threadIdx.x;

    float ss = 0.0f;
    for (int col = tid; col < ne00; col += blockDim.x) {
        const float xi = xr[col];
        s_row[col] = xi;
        ss += xi * xi;
    }

    ss = warp_reduce_sum(ss);
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int nwarps  = blockDim.x / WARP_SIZE;
    if (nwarps > 1) {
        if (lane_id == 0) {
            s_warp[warp_id] = ss;
        }
        __syncthreads();
        ss = (tid < nwarps) ? s_warp[tid] : 0.0f;
        if (warp_id == 0) {
            ss = warp_reduce_sum(ss);
            if (lane_id == 0) {
                s_warp[0] = ss;
            }
        }
        __syncthreads();
        ss = s_warp[0];
    }

    const float inv_rms = rsqrtf(ss / (float) ne00 + eps);

    for (int col = tid; col < ne00; col += blockDim.x) {
        s_row[col] = s_row[col] * inv_rms * w[col];
    }
    __syncthreads();

    const float pos_f = (float) pos[i2];
    const int   half_ne00 = ne00 / 2;

    for (int p = tid; p < half_ne00; p += blockDim.x) {
        const int i0 = 2 * p;
        if (i0 >= n_dims) {
            dr[i0 + 0] = ggml_cuda_cast<D>(s_row[i0 + 0]);
            dr[i0 + 1] = ggml_cuda_cast<D>(s_row[i0 + 1]);
            continue;
        }

        const float ff = has_ff ? freq_factors[p] : 1.0f;
        float cos_t, sin_t;
        rope_yarn<true>(pos_f * powf(theta_scale, (float) p) / ff, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_t, sin_t);

        if constexpr (is_neox) {
            const float x0 = s_row[p];
            const float x1 = s_row[p + n_dims / 2];
            dr[p]              = ggml_cuda_cast<D>(x0 * cos_t - x1 * sin_t);
            dr[p + n_dims / 2] = ggml_cuda_cast<D>(x0 * sin_t + x1 * cos_t);
        } else {
            const float x0 = s_row[i0 + 0];
            const float x1 = s_row[i0 + 1];
            dr[i0 + 0] = ggml_cuda_cast<D>(x0 * cos_t - x1 * sin_t);
            dr[i0 + 1] = ggml_cuda_cast<D>(x0 * sin_t + x1 * cos_t);
        }
    }
}

template <typename D>
static void rms_norm_mul_rope_launch(
        const float * xd,
        const float * wd,
        D * dd,
        const int64_t ne00,
        const int64_t ne01,
        const int64_t ne02,
        const int64_t nr,
        const int64_t s01,
        const int64_t s02,
        const int64_t s03,
        const int64_t s1,
        const int64_t s2,
        const int64_t s3,
        const int n_dims,
        const bool is_neox,
        const float eps,
        const int32_t * pos,
        const float freq_scale,
        const float ext_factor,
        const float attn_factor,
        const rope_corr_dims corr_dims,
        const float theta_scale,
        const float * freq_factors,
        const int64_t * row_indices,
        const int64_t set_rows_stride,
        cudaStream_t stream) {
    if (is_neox && ne00 == 128 && n_dims == 128) {
        if (freq_factors == nullptr) {
            rms_norm_mul_rope_neox_128_warp<false, D><<<(unsigned int) nr, WARP_SIZE, 0, stream>>>(
                xd, wd, dd, (int) ne01, (int) ne02, s01, s02, s03, s1, s2, s3, eps,
                pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors,
                row_indices, set_rows_stride);
        } else {
            rms_norm_mul_rope_neox_128_warp<true, D><<<(unsigned int) nr, WARP_SIZE, 0, stream>>>(
                xd, wd, dd, (int) ne01, (int) ne02, s01, s02, s03, s1, s2, s3, eps,
                pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors,
                row_indices, set_rows_stride);
        }
        return;
    }
    const int block_sz = (ne00 <= 128) ? WARP_SIZE : 128;
    if (is_neox) {
        if (freq_factors == nullptr) {
            rms_norm_mul_rope_general<true, false, D><<<(unsigned int) nr, block_sz, 0, stream>>>(
                xd, wd, dd, (int) ne00, (int) ne01, (int) ne02, s01, s02, s03, s1, s2, s3, n_dims, eps,
                pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors,
                row_indices, set_rows_stride);
        } else {
            rms_norm_mul_rope_general<true, true, D><<<(unsigned int) nr, block_sz, 0, stream>>>(
                xd, wd, dd, (int) ne00, (int) ne01, (int) ne02, s01, s02, s03, s1, s2, s3, n_dims, eps,
                pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors,
                row_indices, set_rows_stride);
        }
    } else {
        if (freq_factors == nullptr) {
            rms_norm_mul_rope_general<false, false, D><<<(unsigned int) nr, block_sz, 0, stream>>>(
                xd, wd, dd, (int) ne00, (int) ne01, (int) ne02, s01, s02, s03, s1, s2, s3, n_dims, eps,
                pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors,
                row_indices, set_rows_stride);
        } else {
            rms_norm_mul_rope_general<false, true, D><<<(unsigned int) nr, block_sz, 0, stream>>>(
                xd, wd, dd, (int) ne00, (int) ne01, (int) ne02, s01, s02, s03, s1, s2, s3, n_dims, eps,
                pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors,
                row_indices, set_rows_stride);
        }
    }
}

void ggml_cuda_op_rms_norm_mul_rope_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms_norm,
        const ggml_tensor * mul,
        ggml_tensor * rope,
        ggml_tensor * set_rows) {
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
    const ggml_tensor * src1 = rope->src[1];
    const ggml_tensor * src2 = rope->src[2];

    GGML_ASSERT(x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && rope->type == GGML_TYPE_F32);
    GGML_ASSERT(x->ne[0] <= 512 && (x->ne[0] % 2) == 0);

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const int64_t ne00 = x->ne[0];
    const int64_t ne01 = x->ne[1];
    const int64_t ne02 = x->ne[2];
    const int64_t nr   = ggml_nrows(x);

    const int64_t s01 = x->nb[1] / sizeof(float);
    const int64_t s02 = x->nb[2] / sizeof(float);
    const int64_t s03 = x->nb[3] / sizeof(float);

    const int64_t s1 = rope->nb[1] / ggml_type_size(rope->type);
    const int64_t s2 = rope->nb[2] / ggml_type_size(rope->type);
    const int64_t s3 = rope->nb[3] / ggml_type_size(rope->type);

    void *          dst_d           = rope->data;
    const int64_t * row_indices     = nullptr;
    ggml_type       dst_type        = rope->type;
    int64_t         set_rows_stride = 0;

    if (set_rows != nullptr) {
        dst_d           = set_rows->data;
        row_indices     = (const int64_t *) set_rows->src[1]->data;
        dst_type        = set_rows->type;
        set_rows_stride = (int64_t) (set_rows->nb[1] / ggml_type_size(set_rows->type));
    }

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));

    const bool      is_neox      = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const int32_t * pos          = (const int32_t *) src1->data;
    const float *   freq_factors = src2 ? (const float *) src2->data : nullptr;
    const float     theta_scale  = powf(freq_base, -2.0f / n_dims);

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);

    cudaStream_t stream = ctx.stream();
    const float * xd = (const float *) x->data;
    const float * wd = (const float *) w->data;

    if (dst_type == GGML_TYPE_F32) {
        rms_norm_mul_rope_launch<float>(
            xd, wd, (float *) dst_d, ne00, ne01, ne02, nr, s01, s02, s03, s1, s2, s3, n_dims, is_neox,
            eps, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors,
            row_indices, set_rows_stride, stream);
    } else if (dst_type == GGML_TYPE_F16) {
        rms_norm_mul_rope_launch<half>(
            xd, wd, (half *) dst_d, ne00, ne01, ne02, nr, s01, s02, s03, s1, s2, s3, n_dims, is_neox,
            eps, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, freq_factors,
            row_indices, set_rows_stride, stream);
    } else {
        GGML_ABORT("rms_norm_mul_rope_fused: unsupported dst type");
    }
}
