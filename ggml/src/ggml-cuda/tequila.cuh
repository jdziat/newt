#pragma once

#include "common.cuh"

// Tequila 1.58-bit (TQ1_58) ternary linear & MoE expert stack
void ggml_cuda_op_tequila_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_tequila_mul_mat_supported(const ggml_tensor * op);

void ggml_cuda_op_tequila_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_tequila_mul_mat_id_supported(const ggml_tensor * op);

// BITCOS zero-density ternary (~1.48 bpw) linear & MoE expert stack
void ggml_cuda_op_bitcos_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_bitcos_mul_mat_supported(const ggml_tensor * op);

void ggml_cuda_op_bitcos_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_bitcos_mul_mat_id_supported(const ggml_tensor * op);

// Sparse CSR FP16/F32 super-weight residual linear & MoE expert stack
void ggml_cuda_op_sparse_csr_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_sparse_csr_mul_mat_supported(const ggml_tensor * op);

void ggml_cuda_op_sparse_csr_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_sparse_csr_mul_mat_id_supported(const ggml_tensor * op);

// Super-Expert routing (ids -> se_slot_ids I32 or se_mask F32)
void ggml_cuda_op_super_expert_route(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_super_expert_route_supported(const ggml_tensor * op);

// Fused Super-Expert route-mask + blend: dst = (ids in se_ids) ? y_se : y_low
void ggml_cuda_op_super_expert_blend(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * ids,
        const ggml_tensor         * se_ids,
        const ggml_tensor         * y_low,
        const ggml_tensor         * y_se,
        ggml_tensor               * dst);

// Fused affine residual blend: dst = (h + h_bias) * h_scale + (r + r_bias) * r_scale
void ggml_cuda_op_affine_res_blend(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * h,
        const ggml_tensor         * h_bias,
        const ggml_tensor         * h_scale,
        const ggml_tensor         * r,
        const ggml_tensor         * r_bias,
        const ggml_tensor         * r_scale,
        ggml_tensor               * dst);

// BITCOS zero-density ternary packing (~1.48 bpw) portable CUDA/HIP matvec verification & benchmark entry.
// All array pointers are device pointers; `stream` is cudaStream_t / hipStream_t cast to void* (nullptr = default).
extern "C" GGML_BACKEND_API int ggml_cuda_bitcos_matvec_f32(
        const uint8_t  * bitmap,
        const uint8_t  * signs,
        const uint32_t * row_nz_off,
        const float    * scales,
        const float    * bias,
        const float    * x,
        float          * y,
        int64_t          d_in,
        int64_t          d_out,
        int64_t          n_tok,
        bool             per_row_scale,
        void           * stream);
