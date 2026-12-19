#include "common.cuh"
#include "common-context.cuh"

// GGML_OP_MUL_MAT_ID_BACK_W: gradient of MUL_MAT_ID w.r.t. the stacked expert weights.
bool ggml_cuda_mul_mat_id_back_w_supported(const ggml_tensor * dst);
void ggml_cuda_mul_mat_id_back_w(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
