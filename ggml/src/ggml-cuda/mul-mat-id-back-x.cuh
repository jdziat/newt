#include "common.cuh"
#include "common-context.cuh"

// GGML_OP_MUL_MAT_ID_BACK_X: gradient of MUL_MAT_ID w.r.t. its activations against a frozen quantized expert stack.
bool ggml_cuda_mul_mat_id_back_x_supported(const ggml_tensor * dst);
void ggml_cuda_mul_mat_id_back_x(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
