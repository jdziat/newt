#pragma once

#include <cstdint>
#include <vector>

struct npu_moe_context;

// Initialize NPU MoE context (lazy, called on first MUL_MAT_ID).
// Returns nullptr if NPU not available or GGML_VK_NPU_HYBRID env not set.
npu_moe_context * npu_moe_init();
void npu_moe_free(npu_moe_context * ctx);

// Check if NPU MoE is active and calibrated
bool npu_moe_enabled(const npu_moe_context * ctx);

// Calibrate GPU/NPU throughput ratio for expert dimensions.
// Must be called once with the expert K and N dimensions.
// Returns npu_fraction (0.0 = disabled, 0.25 = NPU gets 25% of work).
float npu_moe_calibrate(npu_moe_context * ctx, int64_t K, int64_t N);

// Check if expert weights are already cached
bool npu_moe_expert_cached(const npu_moe_context * ctx, uint32_t expert_id);

// Check if expert dimensions (K, N) are feasible for NPU execution
bool npu_moe_dims_feasible(int64_t K, int64_t N);

// Pre-quantize expert weights to INT8 (cached per expert_id).
// weight_data points to raw quantized weight data (in model format).
// ggml_type is the source quantization type (e.g., GGML_TYPE_Q4_K).
void npu_moe_cache_expert_weights(npu_moe_context * ctx,
    uint32_t expert_id, const void * weight_data, int64_t K, int64_t N,
    int ggml_type);

// Partition active experts between GPU and NPU based on calibrated ratio.
struct npu_moe_partition {
    std::vector<uint32_t> gpu_experts;
    std::vector<uint32_t> npu_experts;
};
npu_moe_partition npu_moe_partition_experts(npu_moe_context * ctx,
    const uint32_t * expert_offsets, uint32_t n_experts,
    uint32_t total_tokens);

// Opaque handle for async NPU expert execution
struct npu_moe_async_handle;

// Launch NPU expert matmuls asynchronously.
// Gathers activation rows directly from src1_host using sorted_token_ids,
// avoiding the need to wait for GPU reorder shader completion.
//
// src1_host: host ptr to raw F32 activation buffer (unsorted, UMA mapped)
// src1_row_stride: elements per row in src1 (= K typically)
// sorted_token_ids: encoded (ii1 << 16 | ii0) per assignment, from CPU sort
// expert_offsets: cumulative token counts per expert
// K: inner dimension, N_out: output dimension of expert weights
// sorted_output: host ptr to F32 sorted output buffer (UMA mapped)
npu_moe_async_handle * npu_moe_launch_experts(npu_moe_context * ctx,
    const std::vector<uint32_t> & npu_experts,
    const uint32_t * expert_offsets,
    const float * src1_host,
    int64_t src1_row_stride,
    const uint32_t * sorted_token_ids,
    int64_t K, int64_t N_out,
    float * sorted_output);

// Wait for NPU experts to complete. Frees the handle.
void npu_moe_wait(npu_moe_async_handle * handle);
