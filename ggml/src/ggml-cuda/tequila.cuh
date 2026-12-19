#pragma once

#include "common.cuh"
#include "common-context.cuh"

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

// Fused ADD + SCALE: dst = (a + b) * scale + bias
void ggml_cuda_op_add_scale(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * a,
        const ggml_tensor         * b,
        float                       scale,
        float                       bias,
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

// Fused ZAYA FFN RMSNorm + router down-projection (2 outputs: out_norm + out_rh, bs=1):
bool ggml_cuda_op_zaya_norm_router_down(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor         * norm_w,
        float                       eps,
        const ggml_tensor         * w,
        const ggml_tensor         * bias,
        const ggml_tensor         * prev_h,
        const ggml_tensor         * eda_scale,
        ggml_tensor               * out_norm,
        ggml_tensor               * out_rh);

// Fused ZAYA Attention RMSNorm + 4x Q8_0 DP4A projections (wq, wk, wv_cur, wv_del) in one kernel:
bool ggml_cuda_op_zaya_norm_qkv_q8_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor         * norm_w,
        float                       eps,
        const ggml_tensor         * wq,
        const ggml_tensor         * wk,
        const ggml_tensor         * wv_cur,
        const ggml_tensor         * wv_del,
        ggml_tensor               * out_q,
        ggml_tensor               * out_k,
        ggml_tensor               * out_vc,
        ggml_tensor               * out_vd);

// Fused ZAYA Attention Q8_0 DP4A wo projection + 5-op affine residual blend:
bool ggml_cuda_op_zaya_wo_res_q8_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * wo,
        const ggml_tensor         * attn_out,
        const ggml_tensor         * hb,
        const ggml_tensor         * hs,
        const ggml_tensor         * res,
        const ggml_tensor         * rb,
        const ggml_tensor         * rs,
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
        ggml_tensor               * out_safe_idx,
        bool                        skip_sentinel_neg1 = false);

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

// Fused bs=1 ZAYA CCA QK Mega-Kernel (51 nodes -> 1 kernel):
//   conv_state read + update + DW/Grp F16 Conv1d + QK residual average + QK RMSNorm + qk_temp + Q NeoX RoPE.
bool ggml_cuda_op_zaya_cca_qk_bs1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * conv_states,
        const ggml_tensor         * s_copy_main,
        const ggml_tensor         * q_proj,
        const ggml_tensor         * k_proj,
        const ggml_tensor         * w_dw,
        const ggml_tensor         * dw_bias,
        const ggml_tensor         * w_grp,
        const ggml_tensor         * grp_bias,
        const ggml_tensor         * qk_temp,
        const ggml_tensor         * inp_pos,
        float                       eps,
        int                         n_rot,
        float                       freq_base,
        float                       freq_scale,
        ggml_tensor               * dst_conv,
        ggml_tensor               * out_q,
        ggml_tensor               * out_k);

// Fused bs=1 ZAYA CCA Delayed-V State Read + Update + Concat (8 nodes -> 1 kernel):
//   Reads v_prev from v_states[s_copy_main[0]], writes v_del to dst_v_state, outputs concat(v_cur, v_prev).
bool ggml_cuda_op_zaya_cca_v_bs1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * v_states,
        const ggml_tensor         * s_copy_main,
        const ggml_tensor         * v_cur,
        const ggml_tensor         * v_del,
        ggml_tensor               * dst_v_state,
        ggml_tensor               * out_v_full);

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

// Fused BITCOS_MUL_MAT_ID + optional Sparse CSR residual + optional Super-Expert dense bypass.
// Eliminates up to 9 extra kernel launches per MoE projection and skips BITCOS+CSR entirely for SE slots.
bool ggml_cuda_op_bitcos_mul_mat_id_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * bitcos,
        const ggml_tensor         * csr,
        ggml_tensor               * dst,
        const ggml_tensor         * se_ids = nullptr,
        const ggml_tensor         * se_w   = nullptr);

// Fused L2Clip along dim 0: y = (x [* w]) / clamp(sqrt(sum((x [* w])^2)) * sc + sb, cmin, cmax).
bool ggml_cuda_op_l2_clip(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor         * mul_w,
        float                       sc,
        float                       sb,
        float                       cmin,
        float                       cmax,
        ggml_tensor               * dst);

// Fused dual unweighted RMSNorm + dim-0 concat: concat(rms_norm(a, eps_a), rms_norm(b, eps_b), dim=0).
bool ggml_cuda_op_dual_rms_norm_concat0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * a,
        float                       eps_a,
        const ggml_tensor         * b,
        float                       eps_b,
        ggml_tensor               * dst);

// Fused Inkling2LoopMessageGate tail: (h - tanh(fg_raw) * h) + tanh(mg_raw) * msg.
bool ggml_cuda_op_inkling_msg_gate(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * h,
        const ggml_tensor         * msg,
        const ggml_tensor         * fg_raw,
        const ggml_tensor         * mg_raw,
        ggml_tensor               * dst);

// Fused Inkling2LoopMessageGate down-projection: w_down @ concat(rms_norm(h), rms_norm(msg), dim=0).
bool ggml_cuda_op_inkling_msg_down(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * h,
        float                       eps_h,
        const ggml_tensor         * msg,
        float                       eps_m,
        const ggml_tensor         * w_down,
        ggml_tensor               * dst);

// Fused Inkling2LoopMessageGate up-projections + gate update:
//   (h - tanh(w_fg @ low) * h) + tanh(w_mg @ low) * msg
bool ggml_cuda_op_inkling_msg_gate_proj(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * h,
        const ggml_tensor         * msg,
        const ggml_tensor         * low,
        const ggml_tensor         * w_fg,
        const ggml_tensor         * w_mg,
        ggml_tensor               * dst);

// Fused Inkling static causal ShortConv + recurrent state write (+ optional spec snapshots) + residual scale (+ optional residual add).
bool ggml_cuda_op_inkling_static_sconv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * conv_prev,
        const ggml_tensor         * x,
        const ggml_tensor         * conv_w,
        float                       res_scale,
        ggml_tensor               * dst_slice,
        ggml_tensor               * dst_out,
        ggml_tensor               * snap_dst0       = nullptr,
        size_t                      snap_row_stride = 0,
        const ggml_tensor         * add_res         = nullptr);

// Fused Inkling dynamic causal ShortConv (Full attention K/V) + recurrent state write (+ optional spec snapshots) + residual scale.
bool ggml_cuda_op_inkling_dynamic_sconv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * conv_prev,
        const ggml_tensor         * x,
        const ggml_tensor         * static_w,
        const ggml_tensor         * dyn_w,
        int64_t                     nh_kv,
        int64_t                     hd,
        float                       res_scale,
        ggml_tensor               * dst_slice,
        ggml_tensor               * dst_out,
        ggml_tensor               * snap_dst0       = nullptr,
        size_t                      snap_row_stride = 0);

// Fused Inkling scaled QK + relative position bias gather/mask + causal mask + per-token sink softmax.
bool ggml_cuda_op_inkling_relpos_sink_softmax(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * kq_raw,
        float                       kq_scale,
        const ggml_tensor         * rel_logits,
        const ggml_tensor         * rel_idx,
        const ggml_tensor         * rel_valid,
        const ggml_tensor         * kq_mask,
        const ggml_tensor         * sink_raw,
        ggml_tensor               * probs);

// Fused Inkling bs=1 Flash-Attention decode:
//   QK^T + rel_proj @ rel_states + relpos gather/valid + mask + per-token sink online softmax + V @ probs -> [hd*nh, 1]
bool ggml_cuda_op_inkling_flash_attn_bs1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * K_p,
        const ggml_tensor         * Q_p,
        const ggml_tensor         * V_p,
        float                       kq_scale,
        const ggml_tensor         * rel_proj,
        const ggml_tensor         * rel_states,
        const ggml_tensor         * rel_idx,
        const ggml_tensor         * rel_valid,
        const ggml_tensor         * kq_mask,
        const ggml_tensor         * sink_raw,
        ggml_tensor               * attn_out);

// Fused BF16 matvec + sigmoid + elementwise mul: dst = other * sigmoid(W_bf16 @ x)
bool ggml_cuda_op_bf16_matvec_sigmoid_mul(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w_bf16,
        const ggml_tensor         * x,
        const ggml_tensor         * other,
        ggml_tensor               * dst);

// Fused shared-input multi-output matvec (2..5 BF16/F32 weight matrices sharing the same F32 input x).
bool ggml_cuda_op_bf16_multi_matvec(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor * const * weights,
        ggml_tensor       * const * dsts,
        int                         n_proj);

// Fused Inkling BlockAttentionResidual / MessageAttentionResidual with pre-normalized blocks
// (+ optional trailing weighted RMSNorm for n_q == 1):
// rms_norm(partial) + concat(blocks_norm, partial_norm) + dot(q) * scale + softmax + weighted sum (+ rms_norm * norm_w).
bool ggml_cuda_op_inkling_attn_res(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * blocks_norm,
        const ggml_tensor         * partial,
        const ggml_tensor         * query_w,
        float                       eps,
        float                       scale,
        ggml_tensor               * dst,
        const ggml_tensor         * norm_w   = nullptr,
        float                       norm_eps = 0.0f);

// Fused MoE Gate + Up (BITCOS+CSR+SE) + Inkling Softcapped SwiGLU:
//   out = (g_cap * tanh(gate * inv_g_cap) * sigmoid(gate)) * (u_cap * tanh(up * inv_u_cap))
bool ggml_cuda_op_bitcos_gate_up_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * g_bitcos,
        const ggml_tensor         * g_csr,
        const ggml_tensor         * g_se_ids,
        const ggml_tensor         * g_se_w,
        float                       inv_g_cap,
        float                       g_cap,
        const ggml_tensor         * u_bitcos,
        const ggml_tensor         * u_csr,
        const ggml_tensor         * u_se_ids,
        const ggml_tensor         * u_se_w,
        float                       inv_u_cap,
        float                       u_cap,
        ggml_tensor               * dst);

// Fused Inkling bs=1 post-projection Q/rel_states/K->cache/V->cache prep:
//   Qcur       = l2_clip(Qlin * q_scale) [* log_scale]
//   rel_states = l2_clip(rel_lin * rel_scale) [* log_scale]
//   K_cache[k_idxs] = f16(l2_clip(Kconv))
//   V_cache[v_idxs] = f16(rms_norm(Vconv))
bool ggml_cuda_op_inkling_qkv_prep_bs1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * Qlin,
        const ggml_tensor         * q_scale,
        float                       q_sc,
        float                       q_sb,
        float                       q_cmin,
        float                       q_cmax,
        const ggml_tensor         * q_log_scale,
        ggml_tensor               * Qcur,
        const ggml_tensor         * rel_lin,
        const ggml_tensor         * rel_scale,
        float                       r_sc,
        float                       r_sb,
        float                       r_cmin,
        float                       r_cmax,
        const ggml_tensor         * r_log_scale,
        ggml_tensor               * rel_states,
        const ggml_tensor         * Kconv,
        float                       k_sc,
        float                       k_sb,
        float                       k_cmin,
        float                       k_cmax,
        const ggml_tensor         * k_idxs,
        ggml_tensor               * k_cache,
        const ggml_tensor         * Vconv,
        float                       v_rms_eps,
        const ggml_tensor         * v_idxs,
        ggml_tensor               * v_cache);

// Fused Inkling bs=1 MoE weighted expert sum + static causal ShortConv (k=4) + optional residual add.
bool ggml_cuda_op_inkling_moe_wsum_sconv_bs1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * experts,
        const ggml_tensor         * weights,
        const ggml_tensor         * conv_prev,
        const ggml_tensor         * conv_w,
        float                       res_scale,
        ggml_tensor               * dst_slice,
        ggml_tensor               * dst_out,
        const ggml_tensor         * add_res = nullptr);

// Fused FlatQuant Kronecker OST rotation:
//   Y[t] = (P_L @ (X[t] * pre_scale) @ P_R^T) * ost_scale
// Collapses [optional MUL(pre_scale)] -> MUL_MAT(P_R) -> CONT(PERMUTE) -> MUL_MAT(P_L) -> CONT(PERMUTE) -> [optional MUL(ost_scale)]
// into a single LDS kernel (1 block/token, zero global intermediates).
bool ggml_cuda_op_flatquant_ost(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor         * pr,
        const ggml_tensor         * pl,
        const ggml_tensor         * pre_scale,
        const ggml_tensor         * ost_scale,
        ggml_tensor               * dst);
