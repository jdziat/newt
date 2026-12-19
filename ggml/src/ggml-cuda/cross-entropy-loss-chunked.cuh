#pragma once

#include "common.cuh"
#include "common-context.cuh"

void ggml_cuda_cross_entropy_loss_chunked(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_cross_entropy_loss_chunked_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
