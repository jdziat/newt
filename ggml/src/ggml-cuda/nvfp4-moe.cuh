#pragma once

// ============================================================================
// W4A16 NVFP4 Grouped MoE Kernels (MUL_MAT_ID + Fused Gate+Up+SwiGLU)
//
// Targets:
//   - NVIDIA Blackwell (sm_120+): native PTX E2M1 + E4M3FN decode + PDL overlap
//   - NVIDIA Hopper/Ada/Ampere (sm_80..sm_90): E4M3FN PTX (sm_89+) / branchless
//     register-LUT E2M1 decode + PDL overlap (sm_90+)
//   - AMD ROCm HIP (RDNA3/3.5 gfx1151, RDNA4 gfx1201, CDNA): WARP_SIZE-safe
//     branchless register-LUT E2M1 + E4M3FN decode
//
// Weight format (exact 9-byte match to `llama_block_nvfp4`, 4.5 bpw):
//   - 1 byte  unsigned FP8 E4M3FN block scale (`scale_e4m3` in 0x00..0x7E)
//   - 8 bytes packed E2M1 nibbles (`qs[0..7]`, low nibble = 2*i, high = 2*i+1)
//   - Per-tensor `scale_global` (or optional per-expert `expert_scales[exp_id]`)
//
// Activations remain in FP16 (W4A16) or FP32 with zero activation quantization.
// Built-in `exp_id < 0` MoE-Skip fast exit skips 100% of weight DRAM reads and
// emits exact 0.0f.
//
// Header is pure C/C++ compatible (no CUDA/HIP SDK headers required in callers).
// ============================================================================

#include "ggml.h"
#include "ggml-backend.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Exact 9-byte layout match to `llama_block_nvfp4` (16 weights / block).
typedef struct ggml_nvfp4_block {
    uint8_t scale_e4m3; // Unsigned FP8 E4M3FN micro-scale (0x00..0x7E, max 448.0)
    uint8_t qs[8];      // 16 packed IEEE/Blackwell E2M1 nibbles (lo = 2*i, hi = 2*i+1)
} ggml_nvfp4_block;

// Returns 1 if compiled for Blackwell sm_120+ PTX E2M1 fast path on the current device, 0 otherwise.
GGML_BACKEND_API int ggml_cuda_nvfp4_moe_has_blackwell_ptx(void);

// W4A16 NVFP4 Grouped MoE MUL_MAT_ID:
//   dst[tok, u, r] = sum_{k=0}^{d_in-1} dequant(w[ids[tok, u], r, k]) * x[tok, x_u, k]
//   where x_u = (n_x == 1) ? 0 : (u % n_x).
//   If ids[tok, u] < 0 or >= n_expert, skips all weight DRAM reads and writes 0.0f.
//
// Parameters (device pointers):
//   w_nvfp4       : [n_expert, d_out, d_in / 16] packed 9-byte `ggml_nvfp4_block`
//   scale_global  : per-tensor FP32 global scale (used when `expert_scales == NULL`)
//   expert_scales : optional [n_expert] FP32 per-expert global scales (device ptr or NULL)
//   x             : [n_tok, n_x, d_in] FP16 (`x_is_f16 == true`) or FP32 (`x_is_f16 == false`)
//   ids           : [n_tok, n_used] int32 expert indices (`< 0` => MoE-Skip)
//   dst           : [n_tok, n_used, d_out] FP32 output
//   d_in          : inner dimension (must be positive multiple of 16)
//   d_out         : output rows per expert (> 0)
//   n_expert      : total number of experts (> 0)
//   n_used        : active experts per token (> 0)
//   n_tok         : number of tokens (> 0)
//   n_x           : activation expert multiplicity (1 or divides n_used)
//   x_is_f16      : true for FP16 activations (W4A16), false for FP32 activations
//   stream        : cudaStream_t / hipStream_t cast to void* (NULL for default stream)
//
// Returns 0 on success, non-zero on invalid arguments or launch error.
GGML_BACKEND_API int ggml_cuda_op_nvfp4_moe_mul_mat_id(
        const void    * w_nvfp4,
        float           scale_global,
        const float   * expert_scales,
        const void    * x,
        const int32_t * ids,
        float         * dst,
        int64_t         d_in,
        int64_t         d_out,
        int64_t         n_expert,
        int64_t         n_used,
        int64_t         n_tok,
        int64_t         n_x,
        bool            x_is_f16,
        void          * stream);

// W4A16 NVFP4 Fused Grouped MoE Gate + Up + SwiGLU:
//   g = w_gate[e] @ x,  u = w_up[e] @ x,  dst[tok, slot, r] = silu(g) * u
//   where silu(g) = g / (1 + exp(-g)).
//   Reads activations `x` once for both Gate and Up projections.
//   If ids[tok, slot] < 0 or >= n_expert, skips all weight DRAM reads and writes 0.0f.
//
// Parameters (device pointers):
//   w_gate_nvfp4       : [n_expert, n_ff, d_in / 16] packed 9-byte `ggml_nvfp4_block`
//   scale_gate_global  : per-tensor FP32 global scale for gate
//   expert_scales_gate : optional [n_expert] per-expert global scales for gate (or NULL)
//   w_up_nvfp4         : [n_expert, n_ff, d_in / 16] packed 9-byte `ggml_nvfp4_block`
//   scale_up_global    : per-tensor FP32 global scale for up
//   expert_scales_up   : optional [n_expert] per-expert global scales for up (or NULL)
//   x                  : [n_tok, n_x, d_in] FP16 or FP32 activations
//   ids                : [n_tok, n_used] int32 expert indices (`< 0` => MoE-Skip)
//   dst                : [n_tok, n_used, n_ff] FP32 SwiGLU output
//   d_in               : inner dimension (must be positive multiple of 16)
//   n_ff               : intermediate FFN rows per expert (> 0)
//   n_expert           : total number of experts (> 0)
//   n_used             : active experts per token (> 0)
//   n_tok              : number of tokens (> 0)
//   n_x                : activation expert multiplicity (1 or divides n_used)
//   x_is_f16           : true for FP16 activations (W4A16), false for FP32 activations
//   stream             : cudaStream_t / hipStream_t cast to void* (NULL for default stream)
//
// Returns 0 on success, non-zero on invalid arguments or launch error.
GGML_BACKEND_API int ggml_cuda_op_nvfp4_moe_gate_up_swiglu(
        const void    * w_gate_nvfp4,
        float           scale_gate_global,
        const float   * expert_scales_gate,
        const void    * w_up_nvfp4,
        float           scale_up_global,
        const float   * expert_scales_up,
        const void    * x,
        const int32_t * ids,
        float         * dst,
        int64_t         d_in,
        int64_t         n_ff,
        int64_t         n_expert,
        int64_t         n_used,
        int64_t         n_tok,
        int64_t         n_x,
        bool            x_is_f16,
        void          * stream);

#ifdef __cplusplus
} // extern "C"

static_assert(sizeof(ggml_nvfp4_block) == 9, "ggml_nvfp4_block must be exactly 9 bytes (4.5 bpw)");
#endif
