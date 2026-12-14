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

#ifdef __cplusplus
}
#endif
