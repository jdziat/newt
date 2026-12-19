#pragma once

#include "common.cuh"
#include "common-context.cuh"

// GGML_OP_LITTLEBIT_MUL_MAT (docs/littlebit/format.md), one factor path:
//   y[b][k] = h[k] * sum_j U[k][j] * ( l[j] * sum_i V[i][j] * g[i] * x[b][i] )
// with U, V stored as packed sign bits (bit k of byte j = rank 8j+k, 1 = +1, 0 = -1).
void ggml_cuda_op_littlebit_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_littlebit_mul_mat_supported(const ggml_tensor * op);

// GGML_OP_LITTLEBIT_MUL_MAT_ID: the same per (slot, token) pair with the factors of expert ids[slot, token] (fused mat-vec kernels, or a sorted per-expert tensor-core path for prefill-sized batches).
void ggml_cuda_op_littlebit_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_littlebit_mul_mat_id_supported(const ggml_tensor * op);

// Kernels launched by the mat-vec path since the process started (host-side count, one per <<<>>>). The CUDA backend exposes it as
// the proc address "ggml_backend_cuda_littlebit_launch_count" so a test can state how many launches one decode op costs.
int64_t ggml_cuda_littlebit_launch_count();

// Invalidate any cached repacked LittleBit weights (MXINT popcount w32 cache) belonging to a freed CUDA buffer.
void ggml_cuda_littlebit_invalidate_buffer(int device, const void * base, size_t size);

// GGML_OP_LITTLEBIT_UNPACK: unpack packed 1-bit sign matrix I8 [ceil(r/8), rows] -> F32 [r, rows] (+1/-1).
void ggml_cuda_op_littlebit_unpack(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
