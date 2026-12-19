#pragma once

// =================================================================================================
// DynaExq CUDA Post-Floor Hot-Expert Override Kernels & GGML Op Entry Points
//
// Computes zero-stall blended MoE inference on GPU:
//   Step 1: Always-resident 1-bit VRAM floor computes `y_floor [d_out, n_used, n_tok]`.
//   Step 2: `ggml_cuda_dynaexq_override_f32` / `ggml_cuda_dynaexq_override_ggml_op` replaces
//           every `(slot, tok)` whose expert is RESIDENT in the hot FP8 E4M3 / F16 VRAM pool
//           with exact `W_hp[slot_ptr] @ x[:, slot % n_x, tok]`, leaving cold/in-flight
//           experts bit-exact in `y_floor`.
//   Step 3: Lock-free refcounted slot handles are released asynchronously on stream completion
//           via `cudaLaunchHostFunc` (zero use-after-free under concurrent background eviction).
//
// Header is pure C/C++ compatible for callers outside `ggml-cuda` and also integrates cleanly
// with `ggml-cuda.cu` when compiled with NVCC/HIPCC.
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
#    ifndef cudaStream_t
typedef hipStream_t cudaStream_t;
#    endif
#elif defined(GGML_USE_CUDA) && !defined(GGML_USE_MUSA)
#    include <cuda_runtime.h>
#endif

// Must match `enum llama_dynaexq_hp_dtype` in `include/llama-dynaexq.h`.
#define GGML_DYNAEXQ_DTYPE_FP8_E4M3 0
#define GGML_DYNAEXQ_DTYPE_Q8_0     1
#define GGML_DYNAEXQ_DTYPE_Q4_K     2
#define GGML_DYNAEXQ_DTYPE_F16      3

#ifdef __cplusplus
extern "C" {
#endif

// ABI-stable callback vtable decoupling `ggml-cuda` from `libllama`.
// Must match `struct llama_dynaexq_op_hooks` in `src/llama-dynaexq-gguf.h`.
typedef int32_t (*ggml_dynaexq_acquire_fn)(
    void          * mgr,
    int32_t         layer,
    const int32_t * expert_ids,
    int32_t         n_ids,
    void         ** out_slot_ptrs,
    int32_t       * out_slot_handles);

typedef void (*ggml_dynaexq_release_fn)(
    void          * mgr,
    const int32_t * slot_handles,
    int32_t         n_ids);

typedef void (*ggml_dynaexq_record_routing_fn)(
    void          * mgr,
    int32_t         layer,
    const int32_t * expert_ids,
    int32_t         n_ids);

struct ggml_dynaexq_op_hooks {
    ggml_dynaexq_acquire_fn        acquire_slots;
    ggml_dynaexq_release_fn        release_slots;
    ggml_dynaexq_record_routing_fn record_routing;
};

// Packed inside `ggml_tensor::op_params` (32 bytes <= GGML_MAX_OP_PARAMS = 64 bytes).
// Must match `struct llama_dynaexq_override_params` in `src/llama-dynaexq-gguf.h`.
struct ggml_dynaexq_override_params {
    void                               * mgr;
    const struct ggml_dynaexq_op_hooks * hooks;
    int32_t                              layer;
    int32_t                              hp_dtype;
    int32_t                              record_routing;
    int32_t                              reserved;
};

// Optional process-wide fallback hooks when `ggml_dynaexq_override_params::hooks == NULL`.
GGML_BACKEND_API void ggml_cuda_dynaexq_register_hooks(const struct ggml_dynaexq_op_hooks * hooks);

// Free cached per-(device, stream) device pointer staging buffers.
GGML_BACKEND_API void ggml_cuda_dynaexq_workspace_free(void);

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(GGML_USE_HIP) || (defined(GGML_USE_CUDA) && !defined(GGML_USE_MUSA))

// Launch warp-parallel FP8 E4M3 / F16 hot-expert override over contiguous `y_dst [d_out, n_used, n_tok]`.
//   - `x`              : device pointer to F32 activations `[d_in, n_x, n_tok]` (`n_used % n_x == 0`)
//   - `ids_host`       : optional host pointer to routed expert ids `[n_used, n_tok]` (may be NULL)
//   - `slot_ptrs_host` : host array of `n_used * n_tok` device pointers (NULL => cold, keep y_floor!)
//   - `y_dst`          : device pointer to F32 output `[d_out, n_used, n_tok]` (modified in-place)
//   - `hp_dtype`       : `GGML_DYNAEXQ_DTYPE_FP8_E4M3` (0) or `GGML_DYNAEXQ_DTYPE_F16` (3)
//   - `stream`         : CUDA stream on which to execute
// Returns 0 on success, non-zero on error.
GGML_BACKEND_API int ggml_cuda_dynaexq_override_f32(
    const float   * x,
    const int32_t * ids_host,
    void * const  * slot_ptrs_host,
    float         * y_dst,
    int64_t         d_out,
    int64_t         d_in,
    int64_t         n_used,
    int64_t         n_tok,
    int64_t         n_x,
    int             hp_dtype,
    cudaStream_t    stream);

// Strided variant supporting arbitrary GGML tensor strides (`x_nb1`, `x_nb2`, `y_nb1`, `y_nb2` in bytes).
GGML_BACKEND_API int ggml_cuda_dynaexq_override_strided_f32(
    const float   * x,
    const int32_t * ids_host,
    void * const  * slot_ptrs_host,
    float         * y_dst,
    int64_t         d_out,
    int64_t         d_in,
    int64_t         n_used,
    int64_t         n_tok,
    int64_t         n_x,
    size_t          x_nb1,
    size_t          x_nb2,
    size_t          y_nb1,
    size_t          y_nb2,
    int             hp_dtype,
    cudaStream_t    stream);

#endif

#ifdef __cplusplus
} // extern "C"

#if defined(__CUDACC__) || defined(__HIPCC__)
// GGML CUDA backend op hooks for `ggml-cuda.cu`:
//   src[0] = y_floor [d_out, n_used, n_tok] F32
//   src[1] = x       [d_in,  n_x,    n_tok] F32 (`n_used % n_x == 0`)
//   src[2] = ids     [n_used, n_tok]        I32
//   dst    = output  [d_out, n_used, n_tok] F32 (in-place aliasing y_floor or out-of-place)
bool ggml_cuda_dynaexq_override_supported(const ggml_tensor * op);
void ggml_cuda_dynaexq_override_ggml_op(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif
#endif
