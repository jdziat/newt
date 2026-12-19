#include "common.cuh"
#include "common-context.cuh"

void ggml_cuda_opt_step_ex(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_opt_step_ex_supported(const ggml_tensor * dst);
