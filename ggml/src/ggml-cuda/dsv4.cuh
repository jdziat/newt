#pragma once

#include "common.cuh"
#include "common-context.cuh"

// DeepSeek V4 ops on CUDA. The CPU kernels in ggml-cpu/ops.cpp are the reference; see each function for the contract.

// GGML_OP_DSV4_ACTQ: bit-identical to the CPU kernel (subnormals, NaN / Inf passthrough, rounding ties, ue8m0 scale rounding)
void ggml_cuda_op_dsv4_actq(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_dsv4_actq_supported(const ggml_tensor * op);

// GGML_OP_DSV4_MOE_WSUM: bit-identical to the CPU kernel (each product rounded before it is added, slot order)
void ggml_cuda_op_dsv4_moe_wsum(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_dsv4_moe_wsum_supported(const ggml_tensor * op);

// GGML_OP_DSV4_IDX_SCORE (one sequence and the batched form): F32, the sums are reordered (float noise against the CPU)
void ggml_cuda_op_dsv4_idx_score(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_dsv4_idx_score_supported(const ggml_tensor * op);

// GGML_OP_DSV4_TOPK: exact; value descending, ties to the lowest index, -0.0 == +0.0
void ggml_cuda_op_dsv4_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_dsv4_topk_supported(const ggml_tensor * op);

// GGML_OP_MHC_PRE / GGML_OP_MHC_POST (hc <= 8)
void ggml_cuda_op_mhc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_mhc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_mhc_supported(const ggml_tensor * op);

// GGML_OP_KDA_STEP / GGML_OP_KDA_CONV (GLM-5.3 KDA + Qwen4 / Qwen3.5 GDN scalar-decay decode)
void ggml_cuda_op_kda_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_op_kda_step_fused_cpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * s_dst);
bool ggml_cuda_kda_step_supported(const ggml_tensor * op);
void ggml_cuda_op_kda_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_op_kda_conv_fused_cpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * s_dst);
bool ggml_cuda_kda_conv_supported(const ggml_tensor * op);

// GGML_OP_DSA_IDX_REDUCE / GGML_OP_DSA_ATTN (GLM-5.3 DSA sparse latent attention & indexer reduction)
void ggml_cuda_op_dsa_idx_reduce(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_dsa_idx_reduce_supported(const ggml_tensor * op);
void ggml_cuda_op_dsa_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_dsa_attn_supported(const ggml_tensor * op);

// Fused Qwen4Exp gated residual write: dst[e, c, t] = R[e, c, t] + (s2 * sigmoid(s1 * inject[c, t])) * y[e, t]
bool ggml_cuda_op_q4x_hc_combine(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * R,
    const ggml_tensor         * y,
    const ggml_tensor         * inject,
    float                       s1_scale,
    float                       s2_scale,
    ggml_tensor               * dst);

// Fused Qwen4Exp gated residual read reduction: dst[e, t] = sum_c w[c, t] * (xn[e, c, t] * sigmoid(up[e, c, t]))
bool ggml_cuda_op_q4x_hc_gate_mean(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * xn,
    const ggml_tensor         * up,
    const ggml_tensor         * w,
    ggml_tensor               * dst);

// Fused Qwen4Exp HC down projection + scale + SiLU + optional inject projection (BF16/F16/Q8_0 weights, F32 activations, nt <= 8)
bool ggml_cuda_op_q4x_hc_down_silu_inject_bf16(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * w_down,
    const ggml_tensor         * xn,
    float                       scale,
    ggml_tensor               * lo_dst,
    const ggml_tensor         * w_inject,
    ggml_tensor               * inj_dst);

// Fused Qwen4Exp HC up projection + sigmoid + gated mean reduction (BF16/F16/Q8_0 weights, F32 activations, nt <= 8)
bool ggml_cuda_op_q4x_hc_up_gate_mean_bf16(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * w_up,
    const ggml_tensor         * lo,
    const ggml_tensor         * xn,
    const ggml_tensor         * w_mean,
    ggml_tensor               * dst);

// Fused scale + SiLU: dst[i] = silu(scale * x[i])
bool ggml_cuda_op_scale_silu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * x,
    float                       scale,
    ggml_tensor               * dst);

// Fused GDN gate: dst[i] = softplus(a[i] + b[i % nb]) * c[i % nc]
bool ggml_cuda_op_add_softplus_mul(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * a,
    const ggml_tensor         * b,
    const ggml_tensor         * c,
    ggml_tensor               * dst);

// Fused RMSNorm(x, eps) * w * sigmoid(z) (ncols <= 256, contiguous rows)
bool ggml_cuda_op_rms_norm_mul_sigmoid(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * x,
    float                       eps,
    const ggml_tensor         * w,
    const ggml_tensor         * z,
    ggml_tensor               * dst);

// Fused MoE + gated shared expert add: dst[e, t] = moe[e, t] + shexp[e, t] * sigmoid(sgate[0, t])
bool ggml_cuda_op_q4x_moe_shexp_add(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * moe,
    const ggml_tensor         * shexp,
    const ggml_tensor         * sgate_raw,
    ggml_tensor               * dst);

// Fused MoE + gated shared expert add + HC residual combine:
// dst[e, c, t] = R[e, c, t] + (s2 * sigmoid(s1 * inject[c, t])) * (moe[e, t] + shexp[e, t] * sigmoid(sgate[0, t]))
bool ggml_cuda_op_q4x_moe_shexp_hc_combine(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * R,
    const ggml_tensor         * moe,
    const ggml_tensor         * shexp,
    const ggml_tensor         * sgate_raw,
    const ggml_tensor         * inject,
    float                       s1_scale,
    float                       s2_scale,
    ggml_tensor               * dst);
