#pragma once

#include "common.cuh"
#include "common-context.cuh"

// MonoMoE Weight-Major Fused MoE Decode Kernels (CUDA & ROCm HIP):
//   1. ggml_cuda_op_monomoe_gate_up_swiglu:
//      Fuses MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU(SWIGLU) for Q4_K and Q8_0 weights
//      during decode / small-batch (n_tok <= 4), quantizing input x to Q8_1 directly in
//      shared memory (zero quantize_row_q8_1 launch, zero intermediate DRAM traffic).
//   2. ggml_cuda_op_monomoe_down_wsum:
//      Fuses MUL_MAT_ID(down) + DSV4_MOE_WSUM (or MUL(weights) + VIEWs + ADDs) for Q4_K
//      and Q8_0 weights during decode (n_tok <= 4, n_used <= 16, n_ff <= 2048),
//      quantizing active expert hidden states into shared memory and accumulating
//      weighted down-projections deterministically in FP32 registers (zero atomicAdd,
//      zero [d_out, n_used] DRAM write).
//
// Set LLAMA_MONOMOE_DISABLE=1 in the environment to disable and fall back to standard ops.

bool ggml_cuda_op_monomoe_gate_up_swiglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * gate_node,
    const ggml_tensor         * up_node,
    ggml_tensor               * glu_dst);

bool ggml_cuda_op_monomoe_down_wsum(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * down_node,
    const ggml_tensor         * weights,
    ggml_tensor               * dst);
