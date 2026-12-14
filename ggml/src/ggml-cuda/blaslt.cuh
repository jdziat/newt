#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

struct ggml_backend_cuda_context;

// Backend-agnostic data type / compute type / epilogue enums for unified cuBLASLt + hipBLASLt.
enum ggml_blaslt_dtype : int32_t {
    GGML_BLASLT_DTYPE_F32           = 0,
    GGML_BLASLT_DTYPE_F16           = 1,
    GGML_BLASLT_DTYPE_BF16          = 2,
    GGML_BLASLT_DTYPE_FP8_E4M3      = 3,
    GGML_BLASLT_DTYPE_FP8_E4M3_FNUZ = 4,
    GGML_BLASLT_DTYPE_NVFP4_E2M1    = 5,
};

enum ggml_blaslt_compute : int32_t {
    GGML_BLASLT_COMPUTE_32F           = 0,
    GGML_BLASLT_COMPUTE_32F_FAST_TF32 = 1,
    GGML_BLASLT_COMPUTE_16F           = 2,
};

enum ggml_blaslt_epilogue : int32_t {
    GGML_BLASLT_EPILOGUE_DEFAULT   = 0,
    GGML_BLASLT_EPILOGUE_BIAS      = 1,
    GGML_BLASLT_EPILOGUE_GELU      = 2,
    GGML_BLASLT_EPILOGUE_GELU_BIAS = 3,
};

struct ggml_blaslt_gemm_params {
    // Column-major GEMM: D[m, n] = alpha * op(A) @ op(B) + beta * C (+ bias[m])
    // Row-major equivalent: Y[n, m] = X[n, k] @ W[m, k]^T (trans_a=true, trans_b=false).
    bool trans_a = true;
    bool trans_b = false;

    int64_t m = 0;
    int64_t n = 0;
    int64_t k = 0;

    int64_t lda = 0;
    int64_t ldb = 0;
    int64_t ldc = 0;
    int64_t ldd = 0;

    int32_t batch_count = 1;
    int64_t stride_a    = 0;
    int64_t stride_b    = 0;
    int64_t stride_c    = 0;
    int64_t stride_d    = 0;

    ggml_blaslt_dtype    dtype_a  = GGML_BLASLT_DTYPE_F16;
    ggml_blaslt_dtype    dtype_b  = GGML_BLASLT_DTYPE_F16;
    ggml_blaslt_dtype    dtype_c  = GGML_BLASLT_DTYPE_F32;
    ggml_blaslt_dtype    dtype_d  = GGML_BLASLT_DTYPE_F32;
    ggml_blaslt_compute  compute  = GGML_BLASLT_COMPUTE_32F;
    ggml_blaslt_epilogue epilogue = GGML_BLASLT_EPILOGUE_DEFAULT;
    ggml_blaslt_dtype    bias_dtype = GGML_BLASLT_DTYPE_F32;

    float alpha = 1.0f;
    float beta  = 0.0f;
    // Optional device pointer for alpha (e.g., NVFP4 global scale without D2H sync).
    // When non-null, pointer mode switches to DEVICE and beta must be 0.0f (or d_beta != nullptr).
    const float * d_alpha = nullptr;
    const float * d_beta  = nullptr;

    const void * A    = nullptr;
    const void * B    = nullptr;
    const void * C    = nullptr; // if null and beta == 0, aliases D
    void *       D    = nullptr;
    const void * bias = nullptr; // [m] broadcast over columns n

    // Optional FP8 per-tensor device scales (float*) or NVFP4 swizzled 128x4 UE4M3 block scales (uint8_t*).
    const void * scale_a = nullptr;
    const void * scale_b = nullptr;
};

// Runtime feature queries (safe to call from any TU without cublasLt/hipblasLt headers).
GGML_BACKEND_API bool ggml_cuda_blaslt_is_available(void);
GGML_BACKEND_API bool ggml_cuda_blaslt_is_enabled(void);
GGML_BACKEND_API bool ggml_cuda_blaslt_fp8_is_available(int device);
GGML_BACKEND_API bool ggml_cuda_blaslt_nvfp4_is_available(int device);
GGML_BACKEND_API const char * ggml_cuda_blaslt_backend_name(void);

// Internal context-bound dispatch (uses ggml_backend_cuda_context handle + 32 MiB workspace).
bool ggml_cuda_blaslt_gemm_ctx(
        ggml_backend_cuda_context &     ctx,
        int                             device,
        const ggml_blaslt_gemm_params & p,
        void *                          stream);

// Standalone dispatch (uses an internal per-device lazy handle + 32 MiB workspace;
// convenient for unit tests, DynaExq, and Quartet FP4).
GGML_BACKEND_API bool ggml_cuda_blaslt_gemm(
        int                             device,
        const ggml_blaslt_gemm_params & p,
        void *                          stream);

// Dynamic FP32 -> FP8 E4M3 quantization on GPU (zero D2H sync).
// Writes `*d_scale_out = max(amax / 448.0f, 1e-12f)` and `dst_fp8[i] = fp8_e4m3(src_f32[i] / scale)`.
GGML_BACKEND_API void ggml_cuda_blaslt_cast_f32_to_fp8_e4m3_dynamic(
        const float * src_f32,
        uint8_t *     dst_fp8,
        float *       d_scale_out,
        int64_t       n_elems,
        void *        stream);

// Multiply column-major matrix D[m, n] (row-major [n, m]) by per-row scale `row_scales[m]`.
GGML_BACKEND_API void ggml_cuda_blaslt_scale_rows_f32(
        float *       d_mat,
        const float * row_scales,
        int64_t       m,
        int64_t       n,
        int64_t       ldd,
        void *        stream);

// Compute Blackwell 128x4 swizzled block-scale buffer size in bytes for logical `[rows, k / 16]` UE4M3 scales.
GGML_BACKEND_API size_t ggml_cuda_blaslt_nvfp4_swizzled_scale_bytes(int64_t rows, int64_t k);

// Swizzle row-major `[rows, k / 16]` UE4M3 block-16 scales into Blackwell `128x4` layout required by
// `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`. Out-of-bounds padded lanes are zero-filled.
GGML_BACKEND_API void ggml_cuda_blaslt_nvfp4_swizzle_scales_128x4(
        const uint8_t * src_row_major,
        uint8_t *       dst_swizzled,
        int64_t         rows,
        int64_t         k,
        void *          stream);

// Free internal standalone handles, workspaces, and clear heuristic caches (for clean shutdown / tests).
GGML_BACKEND_API void ggml_cuda_blaslt_cache_clear(void);
GGML_BACKEND_API void ggml_cuda_blaslt_standalone_free(void);
