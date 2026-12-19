#pragma once

#include "common.cuh"
#include "common-context.cuh"

void ggml_cuda_op_sketch_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
