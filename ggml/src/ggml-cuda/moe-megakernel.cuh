#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__)
#    include "common.cuh"
#else
#    include "ggml.h"
#    include "ggml-backend.h"
struct ggml_backend_cuda_context;
#endif

#include <cstdint>
#include "common-context.cuh"

// Single-Launch Cooperative MoE-Block Megakernel + Universal PDL (CUDA & ROCm HIP)
//
// Fuses ALL 7 MoE layer ops for n_tok == 1 decode (Q4_K / Q8_0 expert weights, F32 / F16
// norm & router weights, d_in <= 4096, n_ff <= 1024, d_out <= 4096, n_expert <= 512,
// n_used <= 16) into ONE cooperative kernel launch (or a PDL-chained multi-SM split when
// cooperative launch is unavailable):
//   Phase 1: x_norm = RMSNorm(x, w_norm, eps) + inline Q8_1 quantization of x_norm
//   Phase 2: logits = x_norm @ W_router^T -> Softmax/Sigmoid + Top-K + optional MoE-Skip
//            (top_p, skip_beta, min_k, renormalize; emits exp_id = -1 for skipped slots)
//   Phase 3: Fused h[u, r] = SiLU(dot(W_gate[e_u, r], x_norm_q8)) * dot(W_up[e_u, r], x_norm_q8)
//            (skipping e_u < 0) + inline Q8_1 quantization of h
//   Phase 4: Fused y[c] = sum_u w_u * dot(W_down[e_u, c], h_q8[u]) + (optional residual[c])
//
// Uses a persistent per-device static scratchpad (zero ggml_cuda_pool_alloc calls during hot
// decode) so CUDA/HIP Graph capture never sees pool-allocating ops.
//
// Environment controls:
//   LLAMA_MOE_MEGAKERNEL_DISABLE=1         -> disable megakernel (return false for fallback)
//   LLAMA_MOE_MEGAKERNEL_FORCE_PDL_SPLIT=1 -> force PDL-chained split path (for A/B testing)
//   LLAMA_CUDA_PDL=0                       -> disable Hopper/Blackwell PDL launch

struct ggml_cuda_moe_megakernel_params {
    float   rms_eps               = 1e-6f;  // RMSNorm epsilon (ignored if apply_rmsnorm == false)
    bool    apply_rmsnorm         = true;   // If false, x is used directly (optionally scaled by w_norm)
    bool    use_sigmoid           = false;  // false: Softmax over logits; true: Sigmoid over logits
    bool    delayed_softmax       = false;  // true: Top-K on raw logits, then Softmax over selected top-k
    bool    renormalize           = true;   // Renormalize kept expert weights to sum to 1.0
    float   norm_clamp            = 1e-20f; // Lower clamp for weight sum denominator
    float   routed_scaling_factor = 1.0f;   // Final multiplicative scaling applied to kept expert weights

    // MoE-Skip dynamic expert pruning (disabled when skip_top_p == 0 && skip_beta == 0):
    //   skip_top_p in (0, 1): stop adding experts once cumulative top-k mass >= skip_top_p * topk_sum
    //   skip_beta > 0:        skip expert u >= min_k whenever w[u] < skip_beta * w[0]
    //   min_k >= 1:           minimum number of highest-scoring experts always retained
    float   skip_top_p            = 0.0f;
    float   skip_beta             = 0.0f;
    int32_t min_k                 = 1;
};

// Universal Hopper/Blackwell PDL launch support check (cc >= 900 on NVIDIA and PDL enabled).
GGML_BACKEND_API bool llama_cuda_pdl_launch_supported(int cc);

// Returns true if the single-launch cooperative (or PDL-chained split) MoE-Block Megakernel
// executed successfully, or false if the configuration is unsupported or disabled (caller
// should fall back to standard unfused / MonoMoE ops).
GGML_BACKEND_API bool ggml_cuda_op_moe_block_megakernel(
        ggml_backend_cuda_context             & ctx,
        const ggml_tensor                     * x,
        const ggml_tensor                     * w_norm,
        const ggml_tensor                     * w_router,
        const ggml_tensor                     * router_bias,
        const ggml_tensor                     * w_gate,
        const ggml_tensor                     * w_up,
        const ggml_tensor                     * w_down,
        const ggml_tensor                     * residual,
        ggml_tensor                           * dst,
        int32_t                                 n_used,
        const ggml_cuda_moe_megakernel_params & params = {},
        ggml_tensor                           * out_ids = nullptr,
        ggml_tensor                           * out_weights = nullptr);
