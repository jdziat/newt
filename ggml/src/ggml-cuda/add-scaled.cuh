#include "common.cuh"
#include "common-context.cuh"

#define CUDA_ADD_SCALED_BLOCK_SIZE 256

void ggml_cuda_op_add_scaled(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
