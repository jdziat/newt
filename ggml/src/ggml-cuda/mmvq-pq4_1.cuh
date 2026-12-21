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
