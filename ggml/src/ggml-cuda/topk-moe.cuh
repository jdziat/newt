#pragma once

#include "common.cuh"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <initializer_list>

struct ggml_cuda_topk_moe_args {
    bool sigmoid{};
    bool softmax{};
    bool delayed_softmax{};
    bool prob_bias{};
    bool norm{};
    bool scale{};
};

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             clamp,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args);

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids);

#ifdef __cplusplus
extern "C" {
#endif

// Dynamically configure MoE-Skip (Top-P / Beta expert skipping) inside the fused CUDA/HIP topk_moe kernel.
// Setting top_p <= 0 (or >= 1) and skip_beta <= 0 disables skipping.
GGML_BACKEND_API void ggml_cuda_moe_skip_set_runtime(
    float   top_p,
    float   skip_beta,
    int32_t min_k,
    bool    renormalize);

GGML_BACKEND_API uint64_t ggml_cuda_moe_skip_get_generation(void);

GGML_BACKEND_API bool ggml_cuda_moe_skip_is_active(void);

#ifdef __cplusplus
}
#endif
