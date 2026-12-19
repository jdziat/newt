#include "common-context.cuh"
#include "acc.cuh"

// dst = src0 with src1 added into the view (ne10..ne13, strides s1..s3 in elements, offset) of it.
// One thread per src1 element, addressing dst through the view strides. The earlier kernel recovered (i10..i13) from a flat dst index by successive division by the
// strides, which is only valid when the strides nest (s1 <= s2 <= s3); a view whose dims are not in stride order (the transposed V cache read: nb1 > nb2) got the wrong
// elements, so the gradient of V through the KV cache was garbage on CUDA. The view of a tensor does not overlap itself, so the add needs no atomics.
// y is contiguous (ggml_cuda_op_acc asserts it), so its flat index IS the (i10..i13) coordinate in row-major order; only dst is addressed through the view strides.
static __global__ void acc_f32_scatter(const float * y, float * dst, const int64_t n_y,
        const int64_t ne10, const int64_t ne11, const int64_t ne12,
        const int64_t s1, const int64_t s2, const int64_t s3, const int64_t offset) {
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n_y) {
        return;
    }
    int64_t tmp = i;
    const int64_t i13 = tmp / (ne10 * ne11 * ne12);
    tmp -= i13 * (ne10 * ne11 * ne12);
    const int64_t i12 = tmp / (ne10 * ne11);
    tmp -= i12 * (ne10 * ne11);
    const int64_t i11 = tmp / ne10;
    const int64_t i10 = tmp - i11 * ne10;
    dst[offset + i10 + i11 * s1 + i12 * s2 + i13 * s3] += y[i];
}

void ggml_cuda_op_acc(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *)  dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(dst->nb[0] == ggml_element_size(dst));
    GGML_ASSERT(ggml_is_contiguously_allocated(dst));

    const int64_t s1     = dst->op_params[0] / sizeof(float);
    const int64_t s2     = dst->op_params[1] / sizeof(float);
    const int64_t s3     = dst->op_params[2] / sizeof(float);
    const int64_t offset = dst->op_params[3] / sizeof(float);

    // ggml_acc makes dst the same shape as src0 (the view is only where src1 is added), so the copy is one flat block
    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    if (dst_d != src0_d) {
        CUDA_CHECK(cudaMemcpyAsync(dst_d, src0_d, ggml_nbytes(src0), cudaMemcpyDeviceToDevice, stream));
    }
    const int64_t n_y = ggml_nelements(src1);
    const int num_blocks = (n_y + CUDA_ACC_BLOCK_SIZE - 1) / CUDA_ACC_BLOCK_SIZE;
    acc_f32_scatter<<<num_blocks, CUDA_ACC_BLOCK_SIZE, 0, stream>>>(src1_d, dst_d, n_y, src1->ne[0], src1->ne[1], src1->ne[2], s1, s2, s3, offset);
}
