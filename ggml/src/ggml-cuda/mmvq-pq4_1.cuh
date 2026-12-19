#pragma once
#include "common.cuh"
#include "common-context.cuh"

void ggml_cuda_mul_mat_pq4_1(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1,
    const ggml_tensor * ids, ggml_tensor * dst);

// Fused triple dispatch for three PQ4_1 matmuls sharing the same src1
// (Q/K/V projection in attention).  One activation quantize + one kernel
// launch replaces 3 separate dispatches.  Returns false if preconditions
// not met (caller falls back to per-node dispatch).
bool ggml_cuda_mul_mat_pq4_1_qkv(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm_q,
    const ggml_tensor * mm_k,
    const ggml_tensor * mm_v);

// Fused FFN+GEGLU for two PQ4_1 matmuls (ffn_gate, ffn_up) sharing the same
// src1, followed by a GEGLU GLU op.  The kernel computes both dot products
// per output row and emits `gelu(gate) * up` directly — halving the FFN
// intermediate bandwidth and removing the standalone GLU launch.  Writes to
// glu->data.  Caller must dispatch at a graph position where glu->data is
// valid (the GLU's own position).  Returns false if preconditions not met.
bool ggml_cuda_mul_mat_pq4_1_ffn_geglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm_gate,
    const ggml_tensor * mm_up,
    const ggml_tensor * glu);
