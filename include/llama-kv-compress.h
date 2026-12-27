#pragma once

// =================================================================================================
// Llama Extreme KV-Cache Compression Primitives
//
// Companion to `llama-turboquant-qjl.h` adding:
//   1. OSCAR (Together AI, ICLR 2026) - Offline covariance-aware orthogonal rotation
//      (Jacobi eigendecomposition + Walsh-Hadamard variance equalization) + clipped 2-bit
//      quantization (36 B / d=128 = 2.25 bpw, 7.11x vs FP16) with exact FP16 sink/recent protection.
//   2. 2KB Token / KVBits (Lucian Bicsi, Dec 2026) - Shared cross-layer INT4 latent KV cache
//      (18 B per 32-elem Q4_0-compatible block -> 2,016 B/token across all 32 layers at d_lat=3584,
//      64-72x vs FP16) with cyclic sector sharding and direct code-space attention (zero BF16 unpack).
// =================================================================================================

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// -------------------------------------------------------------------------------------------------
// 1. OSCAR (ICLR 2026): Per-head Orthogonal Rotation + Clipped 2-bit KV Compression
//    Wire layout per vector (d in {64, 128, 256}, multiple of 4):
//      [0..1]  FP16 scale = (hi - lo) / 3.0
//      [2..3]  FP16 zero  = lo
//      [4..]   d/4 bytes of 2-bit unsigned indices q in {0, 1, 2, 3} (4 per byte, LE)
//    Dequantization: x_rot_hat[i] = zero + q[i] * scale
// -------------------------------------------------------------------------------------------------

LLAMA_API size_t llama_oscar_vec_bytes(int32_t d);

// Fit an orthogonal covariance-aware rotation matrix R [d, d] (row-major, R^T R = I)
// from a calibration sample matrix X [n_samples, d] via cyclic Jacobi eigendecomposition
// of Sigma = (1/N) X^T X followed by normalized Walsh-Hadamard variance spreading (R = H * U^T).
// When n_samples == 0 or samples == NULL, outputs normalized Walsh-Hadamard H_d.
LLAMA_API bool llama_oscar_fit_rotation(
        const float * samples,
        int32_t       n_samples,
        int32_t       d,
        float       * out_rot_rowmajor);

// Pack a single FP32 vector x[d] using optional orthogonal rotation R [d, d] (row-major; NULL = identity).
// clip_sigma > 0 clips rotated coords to [mean - clip_sigma * sd, mean + clip_sigma * sd] (2.15f recommended);
// clip_sigma <= 0 uses exact [min, max].
LLAMA_API bool llama_oscar_pack_vec_f32(
        const float * x,
        const float * rot_rowmajor,
        int32_t       d,
        float         clip_sigma,
        uint8_t     * dst,
        size_t        dst_bytes);

// Decode a single OSCAR-packed vector back to FP32 (applying R^T when rot_rowmajor != NULL).
LLAMA_API bool llama_oscar_decode_vec_f32(
        const uint8_t * src,
        const float   * rot_rowmajor,
        int32_t         d,
        float         * out_x);

// Exact CPU reference fused OSCAR decode attention with optional FP16 sink/recent exact tokens
// and single final R_V^T unrotation per query head.
//   q            : [n_head_q, d] FP32
//   k_packed     : [n_head_kv, n_kv, oscar_vec_bytes(d)] uint8_t
//   v_packed     : [n_head_kv, n_kv, oscar_vec_bytes(d)] uint8_t
//   rot_k        : optional [n_head_kv, d, d] FP32 (NULL = identity)
//   rot_v        : optional [n_head_kv, d, d] FP32 (NULL = identity)
//   k_exact_fp16 : optional [n_head_kv, n_kv, d] FP16 (used for t < n_sink or t >= n_kv - n_recent)
//   v_exact_fp16 : optional [n_head_kv, n_kv, d] FP16
//   out          : [n_head_q, d] FP32
LLAMA_API bool llama_oscar_fattn_decode_cpu(
        const float    * q,
        const uint8_t  * k_packed,
        const uint8_t  * v_packed,
        const float    * rot_k,
        const float    * rot_v,
        const uint16_t * k_exact_fp16,
        const uint16_t * v_exact_fp16,
        float          * out,
        int32_t          n_head_q,
        int32_t          n_head_kv,
        int32_t          n_kv,
        int32_t          d,
        float            scale,
        int32_t          n_sink,
        int32_t          n_recent);

// -------------------------------------------------------------------------------------------------
// 2. The 2KB Token / KVBits (Dec 2026): Shared Cross-Layer INT4 Latent KV Cache
//    Wire layout per token (d_lat multiple of 32; n_lat_blocks = d_lat / 32):
//      n_lat_blocks consecutive 18-byte Q4_0-compatible blocks:
//        [0..1]  FP16 block scale d_blk = max(|z|) / 7.0
//        [2..17] 16 bytes of 32 packed INT4 signed nibbles q+8 in [0..15]:
//                  byte[k] low nibble  = z[k]       (k in 0..15)
//                  byte[k] high nibble = z[k + 16]  (k in 0..15)
//    Cyclic sector sharding:
//      Layer l attends directly to `slice_blocks` contiguous blocks starting at
//      `slice_block_off` modulo `n_lat_blocks` without unpacking to BF16/FP16.
// -------------------------------------------------------------------------------------------------

LLAMA_API size_t llama_2kb_token_bytes(int32_t d_lat);

// Compute nominal KV compression ratio relative to FP16 across all layers.
LLAMA_API double llama_2kb_compression_ratio(
        int32_t n_layers,
        int32_t n_head_kv,
        int32_t d_head,
        int32_t d_lat);

// Compute cyclic sector starting block offset for layer `layer_idx` out of `n_layers`.
LLAMA_API int32_t llama_2kb_layer_sector_offset(
        int32_t layer_idx,
        int32_t n_layers,
        int32_t n_lat_blocks);

// Encode a single shared cross-layer latent vector z_lat[d_lat] into packed INT4 blocks.
LLAMA_API bool llama_2kb_encode_cpu(
        const float * z_lat,
        int32_t       d_lat,
        uint8_t     * dst,
        size_t        dst_bytes);

// Decode a packed INT4 latent code back to FP32.
LLAMA_API bool llama_2kb_decode_cpu(
        const uint8_t * src,
        int32_t         d_lat,
        float         * out_z);

// Exact CPU reference direct code-space decode attention over cyclic-sharded INT4 latent codes.
//   q            : [n_head_q, d_head] FP32
//   codes_packed : [n_kv, (d_lat/32)*18] uint8_t (shared across ALL layers!)
//   wk_dec       : [n_head_kv, d_head, d_slice] FP32 (row-major; maps q -> q_code = q @ wk_dec)
//   wv_dec       : [n_head_kv, d_head, d_slice] FP32 (row-major; maps z_code -> out = wv_dec @ z_code)
//   k_exact_fp16 : optional [n_head_kv, n_kv, d_head] FP16 for exact sink/recent tokens
//   v_exact_fp16 : optional [n_head_kv, n_kv, d_head] FP16
//   out          : [n_head_q, d_head] FP32
LLAMA_API bool llama_2kb_fattn_decode_cpu(
        const float    * q,
        const uint8_t  * codes_packed,
        const float    * wk_dec,
        const float    * wv_dec,
        const uint16_t * k_exact_fp16,
        const uint16_t * v_exact_fp16,
        float          * out,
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

// -------------------------------------------------------------------------------------------------
// 3. Binary Sidecar File Formats (.oscar & .2kb) shared by llama-kv-calibrate & llama_kv_cache
// -------------------------------------------------------------------------------------------------

#define LLAMA_OSCAR_MAGIC   0x5243534Fu // "OSCR"
#define LLAMA_OSCAR_VERSION 1u

struct llama_oscar_file_header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers; // number of layer entries following
    uint32_t d_head;   // rotation dimension per layer (must match head dim)
};

// Followed by n_layers entries, each:
//   uint32_t il;                   // model layer index
//   float    rot_k[d_head*d_head]; // row-major orthogonal pre-rotation applied before OSCAR2 block-wise H_128
//   float    rot_v[d_head*d_head]; // row-major orthogonal pre-rotation applied before OSCAR2 block-wise H_128

#define LLAMA_2KB_MAGIC   0x54424B32u // "2KBT"
#define LLAMA_2KB_VERSION 1u

struct llama_2kb_file_header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;     // number of attention layer entries following
    uint32_t n_head_kv;    // KV heads per attention layer
    uint32_t d_head;       // head dimension
    uint32_t d_lat;        // shared latent dimension (multiple of 32, e.g. 3584 -> 2,016 B/tok)
    uint32_t slice_blocks; // contiguous 32-dim blocks per layer sector (<= d_lat / 32)
};

// Followed by n_layers entries, each:
//   uint32_t il;                                    // model layer index
//   uint32_t sector_off;                            // starting block offset in [0, d_lat/32)
//   float    w_enc_k[d_lat * n_head_kv * d_head];   // ggml [n_head_kv * d_head, d_lat]
//   float    w_enc_v[d_lat * n_head_kv * d_head];   // ggml [n_head_kv * d_head, d_lat]
//   float    w_dec_k[n_head_kv * d_head * d_slice]; // ggml [d_slice, d_head, n_head_kv], d_slice = slice_blocks * 32
//   float    w_dec_v[n_head_kv * d_head * d_slice]; // ggml [d_slice, d_head, n_head_kv], d_slice = slice_blocks * 32

#ifdef __cplusplus
}
#endif
