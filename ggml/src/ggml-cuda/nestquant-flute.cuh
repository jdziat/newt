#pragma once

// ============================================================================
// FLUTE Fused SRAM-LUT mpGEMM + NestQuant E8 Packed Lattice GEMM + SVDQuant
// Low-Rank Outlier Epilogue CUDA Kernels.
//
// Header is pure C/C++ compatible (no CUDA SDK headers required in callers).
// ============================================================================

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Free internal cached per-device workspace buffers (SVDQuant intermediate Z[N, rank]).
GGML_BACKEND_API void ggml_cuda_nestquant_flute_workspace_free(void);

// Kernel 1: FLUTE SRAM-LUT mpGEMM with optional fused SVDQuant FP16 low-rank outlier branch.
//
// Computes:
//   Y[N, M] = X[N, K] @ W_flute[M, K]^T  (+  (X[N, K] @ L2[rank, K]^T) @ L1[M, rank]^T)
//
// Parameters (all matrix pointers are device pointers):
//   X            : [N, K] row-major FP32 activations
//   W_packed     : [M, K / vals_per_byte] packed codes (bits=2 -> 4/byte, bits=4 -> 2/byte)
//   W_scales_f16 : [M, K / group_size] per-group IEEE-754 FP16 scales
//   vec_lut      : [256 * vals_per_byte] pre-expanded byte -> vector LUT loaded once into SRAM
//                  (256 x float4 for bits=2 [4 KB], 256 x float2 for bits=4 [2 KB])
//   L1_f16       : optional SVDQuant [M, rank] row-major IEEE-754 FP16 (NULL to disable)
//   L2_f16       : optional SVDQuant [rank, K] row-major IEEE-754 FP16 (NULL to disable)
//   Y            : [N, M] row-major FP32 output
//   M, N, K      : positive dimensions (K divisible by group_size, group_size divisible by 4)
//   bits         : 2 or 4
//   group_size   : group size (e.g. 64 or 128)
//   rank         : SVDQuant low-rank dimension (0 if L1_f16/L2_f16 are NULL)
//   stream       : cudaStream_t cast to void* (NULL for default stream)
//
// Returns 0 on success, non-zero on error.
GGML_BACKEND_API int ggml_cuda_flute_lut_gemm_f32(
        const float *    X,
        const uint8_t *  W_packed,
        const uint16_t * W_scales_f16,
        const float *    vec_lut,
        const uint16_t * L1_f16,
        const uint16_t * L2_f16,
        float *          Y,
        int              M,
        int              N,
        int              K,
        int              bits,
        int              group_size,
        int              rank,
        void *           stream);

// Kernel 2: NestQuant 8D Gosset E8 Packed Lattice GEMV/GEMM with optional fused SVDQuant epilogue.
//
// Computes:
//   Y[N, M] = X[N, K] @ W_e8[M, K]^T  (+  (X[N, K] @ L2[rank, K]^T) @ L1[M, rank]^T)
// with zero FP32 weight expansion:
//   - q == 2 (1.0 bpw): decodes uint8_t E8/2E8 coset codes via 256-entry [256, 8] SRAM LUT (8 KB).
//   - q == 4 (2.0 bpw): decodes uint16_t E8/4E8 coset codes via exact integer Conway-Sloane
//                       Voronoi decoder in registers (bit-identical to CPU).
//
// Parameters (all matrix pointers are device pointers):
//   X            : [N, K] row-major FP32 activations (in rotated basis if weights were Hadamard-rotated)
//   W_e8_codes   : [M, K / 8] packed E8 coset codes (const uint8_t* for q=2, const uint16_t* for q=4)
//   W_scales_f16 : [M, K / group_size] per-group IEEE-754 FP16 scales
//   e8_q2_lut    : optional [256 * 8] FP32 E8/2E8 Voronoi table (for q=2; if NULL, built on-the-fly in SRAM)
//   L1_f16       : optional SVDQuant [M, rank] row-major IEEE-754 FP16 (NULL to disable)
//   L2_f16       : optional SVDQuant [rank, K] row-major IEEE-754 FP16 (NULL to disable)
//   Y            : [N, M] row-major FP32 output
//   M, N, K      : positive dimensions (K divisible by group_size, group_size divisible by 8)
//   q            : nesting modulus (2 for 1.0 bpw, 4 for 2.0 bpw)
//   group_size   : group size (multiple of 8, e.g. 64 or 128)
//   rank         : SVDQuant low-rank dimension (0 if L1_f16/L2_f16 are NULL)
//   stream       : cudaStream_t cast to void* (NULL for default stream)
//
// Returns 0 on success, non-zero on error.
GGML_BACKEND_API int ggml_cuda_nestquant_e8_gemm_f32(
        const float *    X,
        const void *     W_e8_codes,
        const uint16_t * W_scales_f16,
        const float *    e8_q2_lut,
        const uint16_t * L1_f16,
        const uint16_t * L2_f16,
        float *          Y,
        int              M,
        int              N,
        int              K,
        int              q,
        int              group_size,
        int              rank,
        void *           stream);

// GPU benchmark helper (CUDA event timing): measures latency (ms per iteration) for:
//   - FLUTE 2-bit SRAM-LUT mpGEMM
//   - FLUTE 2-bit SRAM-LUT mpGEMM + fused SVDQuant FP16 low-rank outlier branch (rank `rank`)
//   - NestQuant E8 q=2 (1.0 bpw, 256-entry SRAM E8 coset table)
//   - NestQuant E8 q=4 (2.0 bpw, exact in-register Conway-Sloane Voronoi decode)
// Any output pointer may be NULL. Returns 0 on success.
GGML_BACKEND_API int ggml_cuda_nestquant_flute_benchmark(
        int     M,
        int     N,
        int     K,
        int     group_size,
        int     rank,
        int     warmup,
        int     iters,
        float * out_ms_flute_2b,
        float * out_ms_flute_2b_svdq,
        float * out_ms_e8_q2,
        float * out_ms_e8_q4);

#ifdef __cplusplus
}

// GGML CUDA backend op hooks (pure C++ forward declaration; no CUDA SDK headers required in callers).
struct ggml_backend_cuda_context;

void ggml_cuda_op_nestquant_e8_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_nestquant_e8_mul_mat_supported(const ggml_tensor * op);

void ggml_cuda_op_nestquant_e8_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_nestquant_e8_mul_mat_id_supported(const ggml_tensor * op);

void ggml_cuda_op_flute_lut_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_flute_lut_mul_mat_supported(const ggml_tensor * op);

void ggml_cuda_op_flute_lut_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_flute_lut_mul_mat_id_supported(const ggml_tensor * op);
bool ggml_cuda_op_flute_lut_mul_mat_id_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * flute_node,
        const ggml_tensor         * csr_node,
        const ggml_tensor         * bias_src,
        ggml_tensor               * dst,
        const ggml_tensor         * se_ids     = nullptr,
        const ggml_tensor         * se_weights = nullptr,
        const ggml_tensor         * add_ext    = nullptr);

bool ggml_cuda_op_flute_lut_mul_mat_id_gate_up_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * up_flute,
        const ggml_tensor         * up_csr,
        const ggml_tensor         * up_bias,
        const ggml_tensor         * up_se_ids,
        const ggml_tensor         * up_se_weights,
        const ggml_tensor         * gate_flute,
        const ggml_tensor         * gate_csr,
        const ggml_tensor         * gate_bias,
        const ggml_tensor         * gate_se_ids,
        const ggml_tensor         * gate_se_weights,
        ggml_tensor               * dst,
        const ggml_tensor         * up_add_ext   = nullptr,
        const ggml_tensor         * gate_add_ext = nullptr);

bool ggml_cuda_op_flute_lut_mul_mat_id_down_w_res(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * flute_node,
        const ggml_tensor         * csr_node,
        const ggml_tensor         * bias_src,
        const ggml_tensor         * se_ids,
        const ggml_tensor         * se_weights,
        const ggml_tensor         * weights,
        const ggml_tensor         * hb,
        const ggml_tensor         * hs,
        const ggml_tensor         * res,
        const ggml_tensor         * rb,
        const ggml_tensor         * rs,
        ggml_tensor               * dst,
        const ggml_tensor         * add_ext = nullptr);

void ggml_cuda_op_qtip_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_qtip_mul_mat_supported(const ggml_tensor * op);

void ggml_cuda_op_qtip_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_qtip_mul_mat_id_supported(const ggml_tensor * op);
bool ggml_cuda_op_qtip_mul_mat_id_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * qtip_node,
        const ggml_tensor         * csr_node,
        const ggml_tensor         * bias_src,
        ggml_tensor               * dst,
        const ggml_tensor         * se_ids     = nullptr,
        const ggml_tensor         * se_weights = nullptr);

bool ggml_cuda_op_qtip_mul_mat_id_gate_up_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * up_qtip,
        const ggml_tensor         * up_csr,
        const ggml_tensor         * up_bias,
        const ggml_tensor         * up_se_ids,
        const ggml_tensor         * up_se_weights,
        const ggml_tensor         * gate_qtip,
        const ggml_tensor         * gate_csr,
        const ggml_tensor         * gate_bias,
        const ggml_tensor         * gate_se_ids,
        const ggml_tensor         * gate_se_weights,
        ggml_tensor               * dst,
        const ggml_tensor         * up_add_ext   = nullptr,
        const ggml_tensor         * gate_add_ext = nullptr);

bool ggml_cuda_op_qtip_mul_mat_id_down_w_res(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * qtip_node,
        const ggml_tensor         * csr_node,
        const ggml_tensor         * bias_src,
        const ggml_tensor         * se_ids,
        const ggml_tensor         * se_weights,
        const ggml_tensor         * weights,
        const ggml_tensor         * hb,
        const ggml_tensor         * hs,
        const ggml_tensor         * res,
        const ggml_tensor         * rb,
        const ggml_tensor         * rs,
        ggml_tensor               * dst);

void ggml_cuda_op_tucker_contract(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_tucker_contract_supported(const ggml_tensor * op);
#endif
