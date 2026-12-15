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

// Fused ZAYA router down-projection: dst = x @ W^T + bias [+ prev_h * eda_scale]
void ggml_cuda_op_zaya_router_down(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w,
        const ggml_tensor         * x,
        const ggml_tensor         * bias,
        const ggml_tensor         * prev_h,
        const ggml_tensor         * eda_scale,
        ggml_tensor               * dst);

// Fused ZAYA router MLP: dst = out_w @ gelu_erf(fc2 @ gelu_erf(fc1 @ rms_norm(x, norm_w, eps) + fc1_b) + fc2_b)
void ggml_cuda_op_zaya_router_mlp(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor         * norm_w,
        float                       eps,
        const ggml_tensor         * fc1,
        const ggml_tensor         * fc1_b,
        const ggml_tensor         * fc2,
        const ggml_tensor         * fc2_b,
        const ggml_tensor         * out_w,
        ggml_tensor               * dst);

// Fused ZAYA router MLP + Softmax + BalBias + TopK(k=1) + Trailing Skip-Expert Mask:
//   Produces both out_weights ([1, 1, n_tok] F32) and out_safe_idx ([1, n_tok] I32) in one kernel.
void ggml_cuda_op_zaya_router_mlp_topk1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor         * norm_w,
        float                       eps,
        const ggml_tensor         * fc1,
        const ggml_tensor         * fc1_b,
        const ggml_tensor         * fc2,
        const ggml_tensor         * fc2_b,
        const ggml_tensor         * out_w,
        const ggml_tensor         * bal_bias,
        ggml_tensor               * out_weights,
        ggml_tensor               * out_safe_idx);

// Fused ZAYA CCA grouped temporal Conv1d (g_k = 2, F16 weights, F32 activations + optional bias):
//   h_dw: [head_dim * n_grp, l_mid, n_seqs] F32, w_grp: [head_dim, head_dim, n_grp, 2] F16, bias: [head_dim * n_grp] F32
//   dst:  [head_dim * n_grp, slice_tok * n_seqs] F32  (where l_mid == slice_tok + 1)
void ggml_cuda_op_zaya_cca_conv_grp(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * h_dw,
        const ggml_tensor         * w_grp,
        const ggml_tensor         * bias,
        int64_t                     head_dim,
        int64_t                     n_grp,
        int64_t                     slice_tok,
        ggml_tensor               * dst);

// Fused ZAYA CCA Depthwise (d_k = 2, F16 weights) + Grouped (g_k = 2, F16 weights) Temporal Conv1d:
//   Eliminates F16->F32 cast, transpose, depthwise mul/add chain, and intermediate h_dw buffer.
void ggml_cuda_op_zaya_cca_conv_dw_grp(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * pad_in,
        const ggml_tensor         * w_dw,
        const ggml_tensor         * dw_bias,
        const ggml_tensor         * w_grp,
        const ggml_tensor         * grp_bias,
        int64_t                     head_dim,
        int64_t                     n_grp,
        int64_t                     slice_tok,
        ggml_tensor               * dst);

// Fused ZAYA CCA QK Residual Averaging + Conv Add + L2 QK RMSNorm + per-KV-head qk_temp:
//   q_proj: [head_dim * n_head_q, n_tok] F32, k_proj: [head_dim * n_head_kv, n_tok] F32,
//   h_grp:  [head_dim * (n_head_q + n_head_kv), n_tok] F32, qk_temp: [n_head_kv] F32,
//   out_q:  [head_dim, n_head_q, n_tok] F32, out_k: [head_dim, n_head_kv, n_tok] F32
void ggml_cuda_op_zaya_cca_qk_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * q_proj,
        const ggml_tensor         * k_proj,
        const ggml_tensor         * h_grp,
        const ggml_tensor         * qk_temp,
        float                       eps,
        ggml_tensor               * out_q,
        ggml_tensor               * out_k);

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
