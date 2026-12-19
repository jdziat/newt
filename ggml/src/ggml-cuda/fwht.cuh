#pragma once

#include "common-context.cuh"

void ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_fwht_supported(const ggml_tensor * op);

// Raw FWHT: callable directly (not through ggml graph). In-place on device memory.
void ggml_cuda_fwht_raw(float * data, int64_t n, int bsz, cudaStream_t stream);

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);
