#pragma once
#include "common.cuh"
#include "common-context.cuh"

void ggml_cuda_mul_mat_pq4_1(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1,
    const ggml_tensor * ids, ggml_tensor * dst);

// Batched grouped-MoE PQ4_1 matmul for prefill (multi-token MUL_MAT_ID).
// Runs one FWHT->FP16 pass over all ne_sorted rows and one grouped WMMA launch
// across all active experts. Returns true if handled, false to fall back.
bool ggml_cuda_mul_mat_pq4_1_grouped(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const float * src1_sorted,
    float * dst_sorted,
    const int32_t * tokens_per_expert,
    int64_t n_experts,
    int64_t ne_sorted);

// Zero-sync GPU-resident grouped-MoE PQ4_1 matmul for prefill (multi-token MUL_MAT_ID).
// Performs expert grouping, tile descriptor construction, fused gather+FWHT->FP16,
// grouped MMA/WMMA GEMM, and scatter+invalid-zeroing entirely on GPU with zero host sync.
bool ggml_cuda_mul_mat_id_pq4_1_grouped_gpu_supported(const ggml_tensor * dst, int cc);
bool ggml_cuda_mul_mat_id_pq4_1_grouped_gpu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst);

// Fused triple dispatch for three PQ4_1 matmuls sharing the same src1
// (Q/K/V projection in attention).  One activation quantize + one kernel
// launch replaces 3 separate dispatches.  Returns false if preconditions
// not met (caller falls back to per-node dispatch).
bool ggml_cuda_mul_mat_pq4_1_qkv(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm_q,
    const ggml_tensor * mm_k,
    const ggml_tensor * mm_v);

// Fused FFN+GLU (GEGLU or SWIGLU) for two PQ4_1 matmuls (ffn_gate, ffn_up)
// sharing the same src1, followed by a GLU op. Writes directly to glu->data.
bool ggml_cuda_mul_mat_pq4_1_ffn_geglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm_gate,
    const ggml_tensor * mm_up,
    const ggml_tensor * glu);

// Fused MoE FFN+SWIGLU for two PQ4_1 MUL_MAT_ID ops (ffn_gate_exps, ffn_up_exps)
// sharing the same src1 and ids (1..8 tokens), followed by a SWIGLU GLU op.
// Writes directly to glu->data at the GLU node's graph position.
bool ggml_cuda_mul_mat_id_pq4_1_swiglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm_gate,
    const ggml_tensor * mm_up,
    const ggml_tensor * glu);

// Fused MoE down-projection + DSV4_MOE_WSUM for a PQ4_1 MUL_MAT_ID op
// (ffn_down_exps, 1..8 tokens) followed by GGML_OP_DSV4_MOE_WSUM.
// Accumulates weighted expert outputs directly in registers into wsum->data.
bool ggml_cuda_mul_mat_id_pq4_1_wsum(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm_down,
    const ggml_tensor * wsum);

// Fused Qwen4Exp HC down (PQ4_1) + SCALE + SILU (+ optional HC inject PQ4_1), 1..8 tokens.
bool ggml_cuda_op_q4x_hc_down_silu_inject_pq4_1(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * w_down,
    const ggml_tensor         * xn,
    float                       scale,
    ggml_tensor               * lo_dst,
    const ggml_tensor         * w_inject,
    ggml_tensor               * inj_dst);

// Fused Qwen4Exp HC up (PQ4_1) + SIGMOID + MUL(xn, gate) + RESHAPE + DSV4_MOE_WSUM, 1..8 tokens.
bool ggml_cuda_op_q4x_hc_up_gate_mean_pq4_1(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * w_up,
    const ggml_tensor         * lo,
    const ggml_tensor         * xn,
    const ggml_tensor         * w_mean,
    ggml_tensor               * dst);
