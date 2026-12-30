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

// Native BF16 fused single-pass Quartet-II NVFP4 linear forward:
//   Y[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T
// Uses 128-bit uint4 (8x BF16) loads, in-register 8-pt + 1-shuffle 16-pt randomized FWHT,
// MS-EDEN UE4M3 stochastic rounding, direct Blackwell 128x4 scale swizzle (zero extra pass),
// and 32-entry cached cuBLASLt FP4 MMA plans.
//   X_bf16, W_bf16 : device pointers to row-major BF16 (uint16_t / ggml_bf16_t)
//   Y              : device pointer to row-major BF16 (if out_is_f32 == 0) or FP32 (if out_is_f32 != 0)
// Returns 0 on success, non-zero on error.
GGML_BACKEND_API int ggml_cuda_quartet_nvfp4_linear_fwd_bf16(
        const void * X_bf16,
        const void * W_bf16,
        void *       Y,
        int          M,
        int          N,
        int          K,
        uint32_t     seed,
        int          use_hadamard,
        int          out_is_f32,
        void *       stream);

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

// Extended GPU benchmark helper reporting pure FP4 Tensor Core GEMM, fused F32-input E2E,
// fused native BF16-input/output E2E, FP16 cuBLAS, and BF16 cuBLAS timings (ms/iter).
// Any output pointer may be NULL. Returns 0 on success.
GGML_BACKEND_API int ggml_cuda_quartet_nvfp4_benchmark_ex(
        int     M,
        int     N,
        int     K,
        int     warmup,
        int     iters,
        int     format,
        float * out_ms_fp4_gemm,
        float * out_ms_fp4_e2e_f32,
        float * out_ms_fp4_e2e_bf16,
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
// Uses persistent per-device cached buffers (freed by ggml_cuda_quartet_fp4_workspace_free); never aborts.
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

// Device-resident Quartet-II MS-EDEN FP32 quantizer operating directly on GPU device pointers
// with persistent per-(device, stream) scratch workspace (zero per-call cudaMalloc/cudaFree,
// zero host syncs). Safe for both out-of-place and in-place (d_in == d_out_dequant) calls.
// Returns 0 on success, negative errno on error.
GGML_BACKEND_API int ggml_cuda_quartet2_mseden_quantize_device(
        const float * d_in,
        float *       d_out_dequant,
        uint64_t      n_elems,
        int           format,
        int           use_hadamard,
        uint32_t      seed,
        uint8_t *     d_out_scales,
        uint8_t *     d_out_packed,
        double *      d_corr_sum,
        void *        stream);

// Alias matching Llama device-resident naming convention.
GGML_BACKEND_API int llama_quartet2_mseden_quantize_device(
        const float * d_in,
        float *       d_out_dequant,
        uint64_t      n_elems,
        int           format,
        int           use_hadamard,
        uint32_t      seed,
        uint8_t *     d_out_scales,
        uint8_t *     d_out_packed,
        double *      d_corr_sum,
        void *        stream);

// Typed device-resident Quartet-II MS-EDEN quantizer operating directly on F32, F16, or BF16
// GPU device pointers (e.g. GGML_OPT_MASTER_FP32 master -> BF16/F16 weight, or in-place BF16/F16).
//   type_in, type_out : ggml_type enum values (GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16)
// Zero H2D/D2H transfers, zero per-call cudaMalloc/cudaFree, zero host syncs.
// Returns 0 on success, negative errno on error.
GGML_BACKEND_API int ggml_cuda_quartet2_mseden_quantize_device_typed(
        const void * d_in,
        int          type_in,
        void *       d_out_dequant,
        int          type_out,
        uint64_t     n_elems,
        int          format,
        int          use_hadamard,
        uint32_t     seed,
        uint8_t *    d_out_scales,
        uint8_t *    d_out_packed,
        double *     d_corr_sum,
        void *       stream);

// Returns the persistent per-(device, stream) device double accumulator pointer for EDEN correction telemetry.
// Pass device_id < 0 to use the current CUDA device. Returns NULL on error.
GGML_BACKEND_API double * ggml_cuda_quartet2_mseden_device_corr_ptr(
        int    device_id,
        void * stream);

// Synchronize the device-resident Quartet-II stream and optionally reset or read back the
// per-(device, stream) persistent EDEN correction accumulator.
//   reset_corr   : if non-zero, asynchronously zeroes the persistent accumulator (no host sync when out_corr_sum == NULL)
//   out_corr_sum : if non-NULL, synchronizes stream and copies the accumulated double into *out_corr_sum
//   If both reset_corr == 0 and out_corr_sum == NULL, synchronizes `stream` on `device_id`.
GGML_BACKEND_API int ggml_cuda_quartet2_mseden_device_sync(
        int      device_id,
        void *   stream,
        int      reset_corr,
        double * out_corr_sum);

// Pure GPU device-to-device bandwidth & latency benchmark for Quartet-II MS-EDEN.
// Allocates device input/output buffers once, runs warmup + timed iterations with zero H2D/D2H,
// and reports mean ms/iter, effective read+write GB/s, and optional mean EDEN correction factor.
GGML_BACKEND_API int ggml_cuda_quartet2_mseden_benchmark_device(
        uint64_t  n_elems,
        int       format,
        int       use_hadamard,
        uint32_t  seed,
        int       warmup,
        int       iters,
        float *   out_ms_per_iter,
        float *   out_gb_per_s,
        double *  out_mean_corr);

#ifdef __cplusplus
}
#endif
