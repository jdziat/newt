#include "common-context.cuh"
#include "common-reduce.cuh"
#include "cross-entropy-loss.cuh"
#include "sum.cuh"

#include <cmath>
#include <cstdint>

template <bool use_shared>
static __global__ void cross_entropy_loss_f32(
        const float * __restrict__ logits, const float * __restrict__ labels, float * __restrict__ dst,
        const int nclasses, const int k, const int64_t ne01, const int64_t ne02,
        const int64_t s00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s10, const int64_t s11, const int64_t s12, const int64_t s13) {
    extern __shared__ float tmp[];

    const int64_t row = blockIdx.x;
    const int64_t i1  = row % ne01;
    const int64_t i2  = (row / ne01) % ne02;
    const int64_t i3  = row / (ne01 * ne02);

    logits += i1*s01 + i2*s02 + i3*s03;
    labels += i1*s11 + i2*s12 + i3*s13;

    // Find maximum for softmax:
    float max_logit = -INFINITY;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float val = logits[int64_t(i)*s00];
        max_logit = fmaxf(max_logit, val);

        if (use_shared) {
            tmp[i] = val;
        }
    }
    max_logit = warp_reduce_max(max_logit);

    // Calculate log(softmax(logits)) which is just logits - max:
    float sum = 0.0f;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float logit_i = use_shared ? tmp[i] : logits[int64_t(i)*s00];
        sum += expf(logit_i - max_logit);
    }
    sum = warp_reduce_sum(sum);
    sum = logf(sum);

    // log(exp(logits - max) / sum) = (logits - max) - log(sum)
    float loss = 0.0f;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float logit_i = use_shared ? tmp[i] : logits[int64_t(i)*s00];
        loss += (logit_i - max_logit - sum) * labels[int64_t(i)*s10];
    }
    loss = -warp_reduce_sum<WARP_SIZE, true>(loss) / (float)k;

    if (threadIdx.x != 0) {
        return;
    }

    dst[blockIdx.x] = loss;
}

template <bool use_shared>
static __global__ void cross_entropy_loss_back_f32(
        const float * __restrict__ grad, const float * __restrict__ logits, const float * __restrict__ labels,
        float * __restrict__ dst, const int nclasses, const int64_t ne01, const int64_t ne02,
        const int64_t s00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s10, const int64_t s11, const int64_t s12, const int64_t s13,
        const int64_t sd0, const int64_t sd1, const int64_t sd2, const int64_t sd3) {
    extern __shared__ float tmp[];

    const int64_t row = blockIdx.x;
    const int64_t i1  = row % ne01;
    const int64_t i2  = (row / ne01) % ne02;
    const int64_t i3  = row / (ne01 * ne02);

    logits += i1*s01 + i2*s02 + i3*s03;
    labels += i1*s11 + i2*s12 + i3*s13;
    dst    += i1*sd1 + i2*sd2 + i3*sd3;

    float maxval = -INFINITY;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float val = logits[int64_t(i)*s00];
        maxval = fmaxf(maxval, val);

        if (use_shared) {
            tmp[i] = val;
        }
    }
    maxval = warp_reduce_max(maxval);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float logit_i = use_shared ? tmp[i] : logits[int64_t(i)*s00];
        const float val = expf(logit_i - maxval);
        sum += val;

        if (use_shared) {
            tmp[i] = val;
        } else {
            dst[int64_t(i)*sd0] = val;
        }
    }
    sum = warp_reduce_sum(sum);
    const float sm_scale = 1.0f/sum;

    const float d_by_nrows = *grad/gridDim.x;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float val = use_shared ? tmp[i] : dst[int64_t(i)*sd0];
        dst[int64_t(i)*sd0] = (val*sm_scale - labels[int64_t(i)*s10])*d_by_nrows;
    }
}

void ggml_cuda_cross_entropy_loss(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *) dst->data;

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t stream = ctx.stream();

    const dim3 blocks_dim(WARP_SIZE, 1, 1);
    const dim3 blocks_num(nrows, 1, 1);
    const size_t nbytes_shared = ne00*sizeof(float);

    const int    id    = ggml_cuda_get_device();
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    ggml_cuda_pool_alloc<float> dst_tmp(pool, blocks_num.x);

    const int64_t s00 = src0->nb[0] / sizeof(float);
    const int64_t s01 = src0->nb[1] / sizeof(float);
    const int64_t s02 = src0->nb[2] / sizeof(float);
    const int64_t s03 = src0->nb[3] / sizeof(float);
    const int64_t s10 = src1->nb[0] / sizeof(float);
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t s12 = src1->nb[2] / sizeof(float);
    const int64_t s13 = src1->nb[3] / sizeof(float);

    if (nbytes_shared <= smpbo) {
        CUDA_SET_SHARED_MEMORY_LIMIT((cross_entropy_loss_f32<true>), smpbo);
        cross_entropy_loss_f32<true><<<blocks_num, blocks_dim, nbytes_shared, stream>>>(
            src0_d, src1_d, dst_tmp.ptr, ne00, nrows, src0->ne[1], src0->ne[2],
            s00, s01, s02, s03, s10, s11, s12, s13);
    } else {
        cross_entropy_loss_f32<false><<<blocks_num, blocks_dim, 0, stream>>>(
            src0_d, src1_d, dst_tmp.ptr, ne00, nrows, src0->ne[1], src0->ne[2],
            s00, s01, s02, s03, s10, s11, s12, s13);
    }
    CUDA_CHECK(cudaGetLastError());

    // Combine results from individual blocks:
    sum_f32_cuda(pool, dst_tmp.ptr, dst_d, blocks_num.x, stream);
}

void ggml_cuda_cross_entropy_loss_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0];
    const ggml_tensor * src0f = dst->src[1];
    const ggml_tensor * src1f = dst->src[2];

    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(src1f->type == GGML_TYPE_F32);
    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_scalar(grad));
    GGML_ASSERT(ggml_are_same_shape(src0f, src1f));
    GGML_ASSERT(ggml_are_same_shape(src0f, dst));

    const int64_t ne00  = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    const float * src1f_d = (const float *) src1f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    const dim3 blocks_dim(WARP_SIZE, 1, 1);
    const dim3 blocks_num(nrows, 1, 1);
    const size_t nbytes_shared = ne00*sizeof(float);

    const int    id    = ggml_cuda_get_device();
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const int64_t s00 = src0f->nb[0] / sizeof(float);
    const int64_t s01 = src0f->nb[1] / sizeof(float);
    const int64_t s02 = src0f->nb[2] / sizeof(float);
    const int64_t s03 = src0f->nb[3] / sizeof(float);
    const int64_t s10 = src1f->nb[0] / sizeof(float);
    const int64_t s11 = src1f->nb[1] / sizeof(float);
    const int64_t s12 = src1f->nb[2] / sizeof(float);
    const int64_t s13 = src1f->nb[3] / sizeof(float);
    const int64_t sd0 = dst->nb[0] / sizeof(float);
    const int64_t sd1 = dst->nb[1] / sizeof(float);
    const int64_t sd2 = dst->nb[2] / sizeof(float);
    const int64_t sd3 = dst->nb[3] / sizeof(float);

    if (nbytes_shared <= smpbo) {
        CUDA_SET_SHARED_MEMORY_LIMIT((cross_entropy_loss_back_f32<true>), smpbo);
        cross_entropy_loss_back_f32<true><<<blocks_num, blocks_dim, nbytes_shared, stream>>>(
            grad_d, src0f_d, src1f_d, dst_d, ne00, src0f->ne[1], src0f->ne[2],
            s00, s01, s02, s03, s10, s11, s12, s13, sd0, sd1, sd2, sd3);
    } else {
        cross_entropy_loss_back_f32<false><<<blocks_num, blocks_dim, 0, stream>>>(
            grad_d, src0f_d, src1f_d, dst_d, ne00, src0f->ne[1], src0f->ne[2],
            s00, s01, s02, s03, s10, s11, s12, s13, sd0, sd1, sd2, sd3);
    }
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void topk_tail_kl_f32(
        const float   * __restrict__ logits,
        const int32_t * __restrict__ idx,
        const float   * __restrict__ logp_t,
        float         * __restrict__ dst_per_tok,
        const int64_t V,
        const int64_t K,
        const int64_t T) {
    const int64_t t = blockIdx.x;
    const float   * z_row   = logits + t * V;
    const int32_t * idx_row = idx    + t * K;
    const float   * lpt_row = logp_t + t * K;

    float max_z = -INFINITY;
    for (int64_t j = threadIdx.x; j < V; j += WARP_SIZE) {
        max_z = fmaxf(max_z, z_row[j]);
    }
    max_z = warp_reduce_max(max_z);

    float sum_exp = 0.0f;
    for (int64_t j = threadIdx.x; j < V; j += WARP_SIZE) {
        sum_exp += expf(z_row[j] - max_z);
    }
    sum_exp = warp_reduce_sum(sum_exp);
    const float lse = max_z + logf(sum_exp);

    float sum_pt = 0.0f, sum_ps = 0.0f, kl_top = 0.0f;
    for (int64_t k = threadIdx.x; k < K; k += WARP_SIZE) {
        const int32_t id = idx_row[k];
        if (id >= 0 && id < V) {
            const float lpt = lpt_row[k];
            const float pt  = expf(lpt);
            const float lps = z_row[id] - lse;
            const float ps  = expf(lps);
            sum_pt += pt;
            sum_ps += ps;
            kl_top += pt * (lpt - lps);
        }
    }
    sum_pt = warp_reduce_sum(sum_pt);
    sum_ps = warp_reduce_sum(sum_ps);
    kl_top = warp_reduce_sum(kl_top);

    if (threadIdx.x != 0) return;
    const float pt_tail  = fmaxf(0.0f, 1.0f - sum_pt);
    const float ps_top_c = fminf(sum_ps, 1.0f - 1e-7f);
    const float ps_tail  = fmaxf(1e-7f, 1.0f - ps_top_c);
    const float kl_tail  = (pt_tail > 1e-7f) ? pt_tail * (logf(fmaxf(pt_tail, 1e-12f)) - logf(ps_tail)) : 0.0f;
    dst_per_tok[t] = (kl_top + kl_tail) / (float) T;
}

static __global__ void topk_tail_kl_back_f32(
        const float   * __restrict__ grad,
        const float   * __restrict__ logits,
        const int32_t * __restrict__ idx,
        const float   * __restrict__ logp_t,
        float         * __restrict__ dst,
        const int64_t V,
        const int64_t K,
        const int64_t T) {
    const int64_t t = blockIdx.x;
    const float   * z_row   = logits + t * V;
    const int32_t * idx_row = idx    + t * K;
    const float   * lpt_row = logp_t + t * K;
    float         * dz_row  = dst    + t * V;

    float max_z = -INFINITY;
    for (int64_t j = threadIdx.x; j < V; j += WARP_SIZE) {
        max_z = fmaxf(max_z, z_row[j]);
    }
    max_z = warp_reduce_max(max_z);

    float sum_exp = 0.0f;
    for (int64_t j = threadIdx.x; j < V; j += WARP_SIZE) {
        sum_exp += expf(z_row[j] - max_z);
    }
    sum_exp = warp_reduce_sum(sum_exp);
    const float lse = max_z + logf(sum_exp);

    float sum_pt = 0.0f, sum_ps = 0.0f;
    for (int64_t k = threadIdx.x; k < K; k += WARP_SIZE) {
        const int32_t id = idx_row[k];
        if (id >= 0 && id < V) {
            sum_pt += expf(lpt_row[k]);
            sum_ps += expf(z_row[id] - lse);
        }
    }
    sum_pt = warp_reduce_sum(sum_pt);
    sum_ps = warp_reduce_sum(sum_ps);

    const float scale       = grad[0] / (float) T;
    const float pt_tail     = fmaxf(0.0f, 1.0f - sum_pt);
    const float raw_ps_tail = 1.0f - sum_ps;
    const bool  tail_active = (pt_tail > 1e-7f && raw_ps_tail > 1e-7f);
    const float out_mult    = tail_active ? (1.0f - pt_tail / raw_ps_tail) : sum_pt;
    const float in_ps_mult  = tail_active ? 1.0f : sum_pt;

    for (int64_t j = threadIdx.x; j < V; j += WARP_SIZE) {
        dz_row[j] = scale * expf(z_row[j] - lse) * out_mult;
    }
    __syncthreads();
    for (int64_t k = threadIdx.x; k < K; k += WARP_SIZE) {
        const int32_t id = idx_row[k];
        if (id >= 0 && id < V) {
            const float pt = expf(lpt_row[k]);
            const float ps = expf(z_row[id] - lse);
            dz_row[id] = scale * (ps * in_ps_mult - pt);
        }
    }
}

void ggml_cuda_topk_tail_kl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * logits = dst->src[0];
    const ggml_tensor * idx    = dst->src[1];
    const ggml_tensor * logp_t = dst->src[2];
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && idx->type == GGML_TYPE_I32 && logp_t->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(logits) && ggml_is_contiguous(idx) && ggml_is_contiguous(logp_t));
    const int64_t V = logits->ne[0];
    const int64_t T = logits->ne[1];
    const int64_t K = idx->ne[0];
    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> dst_tmp(pool, T);
    topk_tail_kl_f32<<<(unsigned int) T, WARP_SIZE, 0, stream>>>(
        (const float *) logits->data, (const int32_t *) idx->data, (const float *) logp_t->data, dst_tmp.ptr, V, K, T);
    CUDA_CHECK(cudaGetLastError());
    sum_f32_cuda(pool, dst_tmp.ptr, (float *) dst->data, T, stream);
}

void ggml_cuda_topk_tail_kl_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad   = dst->src[0];
    const ggml_tensor * logits = dst->src[1];
    const ggml_tensor * idx    = dst->src[2];
    const ggml_tensor * logp_t = dst->src[3];
    GGML_ASSERT(grad->type == GGML_TYPE_F32 && logits->type == GGML_TYPE_F32 && idx->type == GGML_TYPE_I32 && logp_t->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_scalar(grad) && ggml_is_contiguous(logits) && ggml_is_contiguous(idx) && ggml_is_contiguous(logp_t) && ggml_is_contiguous(dst));
    const int64_t V = logits->ne[0];
    const int64_t T = logits->ne[1];
    const int64_t K = idx->ne[0];
    topk_tail_kl_back_f32<<<(unsigned int) T, WARP_SIZE, 0, ctx.stream()>>>(
        (const float *) grad->data, (const float *) logits->data, (const int32_t *) idx->data, (const float *) logp_t->data,
        (float *) dst->data, V, K, T);
}
