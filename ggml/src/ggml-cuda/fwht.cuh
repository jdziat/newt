#pragma once

#include "common.cuh"

void ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_fwht_supported(const ggml_tensor * op);

// Raw FWHT: callable directly (not through ggml graph). In-place on device memory.
void ggml_cuda_fwht_raw(float * data, int64_t n, int bsz, cudaStream_t stream);
