#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

// Fused weightless RMS_NORM + VIEW + SET_ROWS: writes normalised rows
// directly into the SET_ROWS destination (K/V cache).  Caller guarantees
// the preconditions checked in the should_fuse function.
void ggml_cuda_op_rms_norm_fused_set_rows(ggml_backend_cuda_context & ctx,
                                          ggml_tensor *               rms_norm,
                                          ggml_tensor *               set_rows);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_back_fused(ggml_backend_cuda_context & ctx,
                                       ggml_tensor * mul_node,
                                       ggml_tensor * rms_back_node);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
