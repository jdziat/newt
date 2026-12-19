#pragma once
#include "common.cuh"
#include "common-context.cuh"

void ggml_cuda_mul_mat_vec_pq4_0(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1,
    const ggml_tensor * ids, ggml_tensor * dst);
