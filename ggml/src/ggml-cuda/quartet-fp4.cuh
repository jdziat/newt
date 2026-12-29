#pragma once

// Real-FP4 Quartet II MS-EDEN Hardware Training Linear Kernels (Blackwell sm_120+ & fallback).
// Implements online randomized FWHT + MS-EDEN unbiased radial microscaling + real FP4 GEMM
// for forward (Y = X @ W^T) and backward (dX = dY @ W, dW = dY^T @ X).
//
// Header is pure C/C++ compatible (no CUDA SDK headers required in callers).

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_quartet_fp4_format {
    GGML_QUARTET_FP4_NVFP4 = 0, // B=16, UE4M3 microscales, Blackwell kind::mxf4nvf4 scale_vec::4X
    GGML_QUARTET_FP4_MXFP4 = 1, // B=32, E8M0  microscales, Blackwell kind::mxf4     scale_vec::2X
};

// Free internal cached per-device workspace buffers.
GGML_BACKEND_API void ggml_cuda_quartet_fp4_workspace_free(void);

// Returns 1 if the current CUDA device runs Blackwell sm_120+ hardware FP4 MMA, 0 if using software E2M1 fallback.
GGML_BACKEND_API int ggml_cuda_quartet_fp4_has_blackwell_mma(void);

// Real-FP4 Quartet II linear forward:
//   Y[M, N] = X[M, K] @ W[N, K]^T   (row-major FP32 device pointers)
// Parameters:
//   X, W, Y      : device FP32 pointers (X: [M, K], W: [N, K], Y: [M, N])
//   M, N, K      : positive matrix dimensions (K is padded internally to a multiple of 128)
//   seed         : PRNG seed for shared randomized FWHT signs and independent MS-EDEN stochastic rounding
//   use_hadamard : 1 = randomized block FWHT (unbiased & outlier-suppressed), 0 = identity
//   format       : GGML_QUARTET_FP4_NVFP4 (0) or GGML_QUARTET_FP4_MXFP4 (1)
//   stream       : cudaStream_t cast to void* (NULL for default stream)
// Returns 0 on success, non-zero on error.
GGML_BACKEND_API int ggml_cuda_quartet_fp4_linear_fwd(
        const float * X,
        const float * W,
        float *       Y,
        int           M,
        int           N,
        int           K,
        uint32_t      seed,
        int           use_hadamard,
        int           format,
        void *        stream);

// NVFP4 (B=16, UE4M3, Blackwell mxf4nvf4 scale_vec::4X) linear forward convenience wrapper.
GGML_BACKEND_API int ggml_cuda_quartet_nvfp4_linear_fwd(
        const float * X,
        const float * W,
        float *       Y,
        int           M,
        int           N,
        int           K,
        uint32_t      seed,
        int           use_hadamard,
        void *        stream);

// Real-FP4 Quartet II linear backward:
//   dX[M, K] = dY[M, N]   @ W[N, K]     (computed if dX != NULL)
//   dW[N, K] = dY[M, N]^T @ X[M, K]     (computed if dW != NULL)
// All pointers are row-major FP32 device pointers.
// Uses independent PRNG streams so E[dX_hat] = dX and E[dW_hat] = dW.
GGML_BACKEND_API int ggml_cuda_quartet_fp4_linear_bwd(
        const float * dY,
        const float * X,
        const float * W,
        float *       dX,
        float *       dW,
        int           M,
        int           N,
        int           K,
        uint32_t      seed,
        int           use_hadamard,
        int           format,
        void *        stream);

// NVFP4 (B=16, UE4M3, Blackwell mxf4nvf4 scale_vec::4X) linear backward convenience wrapper.
GGML_BACKEND_API int ggml_cuda_quartet_nvfp4_linear_bwd(
        const float * dY,
        const float * X,
        const float * W,
        float *       dX,
        float *       dW,
        int           M,
        int           N,
        int           K,
        uint32_t      seed,
        int           use_hadamard,
        void *        stream);

// GPU benchmark helper: measures pure FP4 Tensor Core GEMM, end-to-end Quartet FP4 linear fwd,
// FP16 cuBLAS Tensor Core GEMM, and BF16 cuBLAS Tensor Core GEMM (milliseconds per iteration).
// Any output pointer may be NULL. Returns 0 on success.
GGML_BACKEND_API int ggml_cuda_quartet_nvfp4_benchmark(
        int     M,
        int     N,
        int     K,
        int     warmup,
        int     iters,
        int     format,
        float * out_ms_fp4_gemm,
        float * out_ms_fp4_e2e,
        float * out_ms_fp16_cublas,
        float * out_ms_bf16_cublas);

// Quartet-II MS-EDEN standalone NVFP4 (B=16, UE4M3) device quantizer with Philox-4x32-10 RNG.
//   d_x_in       : [n_elems] device FP32 input (1 <= n_elems <= 2^30)
//   d_out_dequant: optional [n_elems] device FP32 dequantized output
//   d_out_scales : optional [n_blocks] device UE4M3 scale bytes (0x00..0x7E, never 0x7F NaN)
//   d_out_packed : optional [n_blocks * 8] device packed E2M1 nibbles
//   d_corr_sum   : optional single device double accumulator for EDEN correction sum
// Returns 0 on success, negative errno (-EINVAL, -ENODEV, -ENOMEM, -EIO) on error; never aborts.
GGML_BACKEND_API int ggml_cuda_quartet2_mseden_quantize_nvfp4(
        const float * d_x_in,
        uint64_t      n_elems,
        int           use_hadamard,
        uint32_t      seed,
        float *       d_out_dequant,
        uint8_t *     d_out_scales,
        uint8_t *     d_out_packed,
        double *      d_corr_sum,
        void *        stream);

// Quartet-II MS-EDEN standalone MXFP4 (B=32, E8M0) device quantizer with Philox-4x32-10 RNG.
//   d_x_in       : [n_elems] device FP32 input (1 <= n_elems <= 2^30)
//   d_out_dequant: optional [n_elems] device FP32 dequantized output
//   d_out_scales : optional [n_blocks] device E8M0 scale bytes (0x00..0xFE, never 0xFF NaN)
//   d_out_packed : optional [n_blocks * 16] device packed E2M1 nibbles
//   d_corr_sum   : optional single device double accumulator for EDEN correction sum
// Returns 0 on success, negative errno (-EINVAL, -ENODEV, -ENOMEM, -EIO) on error; never aborts.
GGML_BACKEND_API int ggml_cuda_quartet2_mseden_quantize_mxfp4(
        const float * d_x_in,
        uint64_t      n_elems,
        int           use_hadamard,
        uint32_t      seed,
        float *       d_out_dequant,
        uint8_t *     d_out_scales,
        uint8_t *     d_out_packed,
        double *      d_corr_sum,
        void *        stream);

// Host-pointer Quartet-II MS-EDEN quantizer (invocable via ggml_backend_reg_get_proc_address).
// Leak-free (owns and frees all temporary device buffers cleanly); never aborts.
// Returns 0 on success, negative errno on error.
GGML_BACKEND_API int ggml_cuda_quartet2_mseden_quantize_host(
        const float * x_in,
        uint64_t      n_elems,
        int           format,
        int           use_hadamard,
        uint32_t      seed,
        float *       out_dequant,
        uint8_t *     out_scales,
        uint8_t *     out_packed,
        uint64_t *    out_blocks,
        double *      out_mean_corr);

#ifdef __cplusplus
}
#endif
