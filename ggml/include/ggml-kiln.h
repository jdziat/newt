#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_kiln_init(int device);

GGML_BACKEND_API bool ggml_backend_is_kiln(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_kiln_buffer_type(int device);

GGML_BACKEND_API int ggml_backend_kiln_get_device_count(void);

GGML_BACKEND_API bool ggml_backend_kiln_has_npu(int device);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_kiln_reg(void);

// Resolve any pointer inside a KILN buffer to its owning visible device,
// GPU virtual address, CPU-mapped host pointer (if mappable), and remaining bytes.
GGML_BACKEND_API bool ggml_backend_kiln_lookup_ptr(
        const void * ptr,
        int *        out_device,
        uint64_t *   out_gpu_va,
        void **      out_host_ptr,
        size_t *     out_remaining_bytes);

// Wait for all pending asynchronous work on visible device index to finish.
GGML_BACKEND_API void ggml_backend_kiln_sync_device(int device);

// -----------------------------------------------------------------------------
// Extreme KV-Cache Compression GPU Kernels (zero ROCm/HIP/LLVM, GFX11 + GFX12)
// All device pointers must reside inside KILN buffers on `device` (NULL for
// optional inputs).
// -----------------------------------------------------------------------------

// 1A. TurboQuant / PolarQuant + 1-bit QJL batch packer (d in {64, 128, 256}, bits in {2, 3}).
GGML_BACKEND_API bool ggml_kiln_kv_tq_qjl_pack(
        int           device,
        const float * src_d,       // [n_vec, d] FP32
        uint8_t *     dst_d,       // [n_vec, dst_stride] uint8_t
        int32_t       n_vec,
        int32_t       d,
        int32_t       bits,
        bool          with_qjl,
        uint64_t      rot_seed,
        uint64_t      jl_seed);

// 1B. Fused TurboQuant + QJL + DuoAttention decode attention.
GGML_BACKEND_API bool ggml_kiln_fattn_tq_qjl_decode(
        int              device,
        const float *    q_d,                 // [n_head_q, d] FP32
        const uint8_t *  k_packed_d,          // [n_head_kv, n_kv, k_stride] uint8_t
        const uint8_t *  v_packed_d,          // [n_head_kv, n_kv, v_stride] uint8_t (NULL if v_fp16_d)
        const uint16_t * v_fp16_d,            // optional [n_head_kv, n_kv, d] FP16
        float *          out_d,               // [n_head_q, d] FP32
        int32_t          n_head_q,
        int32_t          n_head_kv,
        int32_t          n_kv,
        int32_t          d,
        int32_t          k_bits,
        int32_t          v_bits,
        bool             k_with_qjl,
        bool             v_with_qjl,
        float            scale,
        uint64_t         rot_seed,
        uint64_t         jl_seed,
        const uint8_t *  duo_is_streaming_d,  // optional [n_head_kv] uint8_t
        int32_t          duo_sink_len,
        int32_t          duo_window_len);

// 2A. OSCAR (ICLR 2026) orthogonal rotation + clipped INT2 packer (4 + d/4 B/vec = 2.25 bpw @ d=128).
GGML_BACKEND_API bool ggml_kiln_kv_oscar_pack(
        int           device,
        const float * src_d,       // [n_vec, d] FP32
        const float * rot_d,       // optional [n_head_kv, d, d] FP32 (NULL = identity)
        uint8_t *     dst_d,       // [n_vec, 4 + d/4] uint8_t
        int32_t       n_vec,
        int32_t       vecs_per_h,  // vectors per KV head (0 -> single shared R[d, d])
        int32_t       d,
        float         clip_sigma);

// 2B. Fused OSCAR INT2 decode attention + exact FP16 sink/recent protection + single R_V^T unrotate.
GGML_BACKEND_API bool ggml_kiln_fattn_oscar_decode(
        int              device,
        const float *    q_d,          // [n_head_q, d] FP32
        const uint8_t *  k_packed_d,   // [n_head_kv, n_kv, 4 + d/4] uint8_t
        const uint8_t *  v_packed_d,   // [n_head_kv, n_kv, 4 + d/4] uint8_t
        const float *    rot_k_d,      // optional [n_head_kv, d, d] FP32
        const float *    rot_v_d,      // optional [n_head_kv, d, d] FP32
        const uint16_t * k_exact_d,    // optional [n_head_kv, n_kv, d] FP16
        const uint16_t * v_exact_d,    // optional [n_head_kv, n_kv, d] FP16
        float *          out_d,        // [n_head_q, d] FP32
        int32_t          n_head_q,
        int32_t          n_head_kv,
        int32_t          n_kv,
        int32_t          d,
        float            scale,
        int32_t          n_sink,
        int32_t          n_recent);

// 3A. 2KB Token / KVBits (Dec 2026) shared cross-layer INT4 latent block encoder (18 B / 32 elems).
GGML_BACKEND_API bool ggml_kiln_kv_2kb_encode(
        int           device,
        const float * src_d,       // [n_tok, d_lat] FP32
        uint8_t *     dst_d,       // [n_tok, (d_lat/32) * 18] uint8_t
        int32_t       n_tok,
        int32_t       d_lat);

// 3B. 2KB Token / KVBits cyclic sector-sharded direct INT4 code-space decode attention (zero BF16 unpack).
GGML_BACKEND_API bool ggml_kiln_fattn_2kb_decode(
        int              device,
        const float *    q_d,             // [n_head_q, d_head] FP32
        const uint8_t *  codes_packed_d,  // [n_kv, (d_lat/32) * 18] uint8_t
        const float *    wk_dec_d,        // [n_head_kv, d_head, slice_blocks * 32] FP32
        const float *    wv_dec_d,        // [n_head_kv, d_head, slice_blocks * 32] FP32
        const uint16_t * k_exact_d,       // optional [n_head_kv, n_kv, d_head] FP16
        const uint16_t * v_exact_d,       // optional [n_head_kv, n_kv, d_head] FP16
        float *          out_d,           // [n_head_q, d_head] FP32
        int32_t          n_head_q,
        int32_t          n_head_kv,
        int32_t          n_kv,
        int32_t          d_head,
        int32_t          d_lat,
        int32_t          slice_block_off,
        int32_t          slice_blocks,
        float            scale,
        int32_t          n_sink,
        int32_t          n_recent);

#ifdef  __cplusplus
}
#endif
