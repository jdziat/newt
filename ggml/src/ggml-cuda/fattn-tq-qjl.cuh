#pragma once

// =================================================================================================
//   1. Fused GPU FA-TurboQuant-QJL + DuoAttention Decode Kernel (`ggml_cuda_fattn_tq_qjl_decode`)
//      - Bit-exact GPU match to `src/llama-turboquant-qjl.cpp` (SplitMix64 signs, FWHT, JL,
//        2/3-bit Gaussian Lloyd-Max centroids, 1-bit QJL inner-product & MMSE V reconstruction).
//      - In-kernel DuoAttention streaming vs retrieval head dispatch (skips middle KV tokens).
//      - Supports packed TQ(+QJL) V or FP16 V across d in {64, 128, 256} and arbitrary GQA.
//      - Compiles cleanly on NVIDIA CUDA (SM80/89/120) and AMD ROCm HIP (gfx1151 & gfx1201).
//
//   2. Native RDNA 3.5 (`gfx1151`) D=256 Split-Tile WMMA FlashAttention Prefill Kernel
//      (`ggml_cuda_fattn_rdna35_d256_wmma`)
//      - Directly invokes `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` (no rocWMMA dependency)
//        splitting D=256 into two 128-wide sub-tiles (`d_half = 0, 128`), with exact online
//        softmax rescaling, causal/arbitrary mask, GQA, ALiBi, logit softcap, 1D sinks, and LSE.
//      - Includes a lane-identical portable CUDA/HIP fallback for testing on any GPU.
// =================================================================================================

#include "ggml.h"
#include "common-context.cuh"
#include "ggml-backend.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#    include "common.cuh"
#elif defined(GGML_USE_HIP)
#    include <hip/hip_runtime.h>
#    include <hip/hip_fp16.h>
#    ifndef cudaStream_t
typedef hipStream_t cudaStream_t;
#    endif
#elif defined(GGML_USE_CUDA) && !defined(GGML_USE_MUSA)
#    include <cuda_runtime.h>
#    include <cuda_fp16.h>
#endif

// Kernel 1: Fused GPU FA-TurboQuant-QJL + DuoAttention Decode Kernel.
GGML_BACKEND_API bool ggml_cuda_fattn_tq_qjl_decode(
    cudaStream_t    stream,
    const float   * q_d,                // [n_head_q, d] FP32
    const uint8_t * k_packed_d,         // [n_head_kv, n_kv, k_stride_bytes] TurboQuant+QJL packed K
    const uint8_t * v_packed_d,         // [n_head_kv, n_kv, v_stride_bytes] TurboQuant(+QJL) packed V (or nullptr if v_fp16_d != nullptr)
    const half    * v_fp16_d,           // optional [n_head_kv, n_kv, d] FP16 V
    float         * out_d,              // [n_head_q, d] FP32
    int32_t         n_head_q,
    int32_t         n_head_kv,
    int32_t         n_kv,
    int32_t         d,                  // power-of-2: 64, 128, 256
    int32_t         k_bits,             // 2 or 3
    int32_t         v_bits,             // 2 or 3 (when v_packed_d != nullptr)
    bool            k_with_qjl,
    bool            v_with_qjl,
    float           scale,
    uint64_t        rot_seed,
    uint64_t        jl_seed,
    const uint8_t * duo_is_streaming_d, // optional [n_head_kv]: 1=streaming, 0=retrieval
    int32_t         duo_sink_len,
    int32_t         duo_window_len);

#if defined(__CUDACC__) || defined(__HIPCC__)
// Kernel 2: Native RDNA 3.5 (gfx1151) D=256 Split-Tile WMMA FlashAttention Prefill Kernel.
bool ggml_cuda_fattn_rdna35_d256_wmma(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Graph-Native KV-Cache Compression (OSCAR2, TQ2_QJL, TQ3_QJL) & 2KB Token Ops for CUDA/HIP.
void ggml_cuda_set_rows_kv_compress(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
void ggml_cuda_cpy_kv_compress(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1);
void ggml_cuda_flash_attn_ext_kv_compress(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_kv_2kb_encode(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_kv_2kb_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif
