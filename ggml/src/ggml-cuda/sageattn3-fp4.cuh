#pragma once

// ============================================================================
// SageAttention3 Microscaling FP4 + Light Forcing / Sparse VideoGen2
// 3D Block-Sparse Attention for LTX-2.5 Video DiT
//
// Targets:
//   - NVIDIA Blackwell (sm_120) & DGX Spark (sm_121): native PTX E2M1 FP4
//     with per-16 unsigned FP8 E4M3FN micro-scales
//   - Pre-Blackwell CUDA / HIP fallback: branchless register-LUT E2M1/E4M3FN
//
// Zero Silent Fallback Guarantee:
//   Guard-frame and conditioning additive attention masks (`attn_mask`) are
//   applied directly inside the fused tiled online-softmax kernel alongside
//   the 3D spatio-temporal `block_mask`.
//
// Pure C/C++ compatible header (no CUDA SDK headers required in callers).
// ============================================================================

#include "ggml.h"
#include "ggml-backend.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Microscaled FP4 (NVFP4 E2M1 + per-16 unsigned FP8 E4M3FN scale) block.
typedef struct ggml_sageattn3_fp4_block16 {
    uint8_t scale_e4m3; // Unsigned FP8 E4M3FN scale for 16 elements (0x00..0x7E)
    uint8_t qs[8];      // 16 packed E2M1 nibbles (lo = 2*i, hi = 2*i + 1)
} ggml_sageattn3_fp4_block16;

// Parameters for fused SageAttention3 FP4 + 3D block-sparse masked attention.
// Layouts (contiguous FP32):
//   q          : [batch, n_heads, seq_q,  head_dim]
//   k          : [batch, n_heads, seq_kv, head_dim]
//   v          : [batch, n_heads, seq_kv, head_dim]
//   attn_mask  : optional [seq_q, seq_kv] FP32 additive mask (0.0f keep, -inf mask)
//   block_mask : optional [n_q_blocks, n_kv_blocks] uint8 (1 = active, 0 = skip)
//   out        : [batch, n_heads, seq_q,  head_dim]
typedef struct ggml_sageattn3_fp4_params {
    const float   * q;
    const float   * k;
    const float   * v;
    const float   * attn_mask;
    const uint8_t * block_mask;
    float         * out;

    int32_t batch;
    int32_t n_heads;
    int32_t seq_q;
    int32_t seq_kv;
    int32_t head_dim;

    int32_t block_q;        // query block size (default 16 or 32)
    int32_t block_kv;       // key/value block size (default 16 or 32)
    int32_t n_guard_tokens; // leading guard/conditioning tokens always attended
    float   scale;          // 1 / sqrt(head_dim)
    void  * stream;         // cudaStream_t cast to void* (NULL = default stream)
} ggml_sageattn3_fp4_params;

// Returns 1 if the current CUDA device is Blackwell sm_120+ (including DGX Spark sm_121)
// with native FP4 E2M1 hardware support, 0 otherwise.
GGML_BACKEND_API int ggml_cuda_sageattn3_has_blackwell_fp4(void);

// Launch fused SageAttention3 microscaled FP4 + Light Forcing 3D block-sparse
// masked attention on CUDA. Returns 0 on success, non-zero on invalid args or launch error.
GGML_BACKEND_API int ggml_cuda_sageattn3_fp4_sparse(const ggml_sageattn3_fp4_params * params);

#ifdef __cplusplus
}
#endif
