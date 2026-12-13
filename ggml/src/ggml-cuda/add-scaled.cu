#include "add-scaled.cuh"

#define MAX_GRIDDIM_X 0x7FFFFFFF

static __global__ void add_scaled_f32(
        const float * src0, const float * src1, float * dst,
        const float scale, const int64_t nelements) {
    int64_t tid = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * (int64_t)gridDim.x;

    for (int64_t i = tid; i < nelements; i += stride) {
        dst[i] = src0[i] + scale * src1[i];
    }
}

static void add_scaled_f32_cuda(
        const float * src0, const float * src1, float * dst,
        const float scale, const int64_t nelements, cudaStream_t stream) {
    const int64_t num_blocks = (nelements + CUDA_ADD_SCALED_BLOCK_SIZE - 1) / CUDA_ADD_SCALED_BLOCK_SIZE;
    add_scaled_f32<<<MIN(MAX_GRIDDIM_X, num_blocks), CUDA_ADD_SCALED_BLOCK_SIZE, 0, stream>>>(
        src0, src1, dst, scale, nelements);
}

void ggml_cuda_op_add_scaled(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    memcpy(&scale, (float *) dst->op_params, sizeof(float));

    add_scaled_f32_cuda(src0_d, src1_d, dst_d, scale, ggml_nelements(src0), stream);
}
