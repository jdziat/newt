#include "common.cuh"
#include "common-context.cuh"

void ggml_cuda_mul_mat_vec_pq3_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
