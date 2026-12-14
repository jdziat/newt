#pragma once

// Cross-Loop KV Cache Compression for Looped Transformer Architectures (e.g. Inkling-2-Loop)
//
// Looped models reuse the same physical layers across P passes (e.g. P = 3), producing
// strongly correlated per-pass KV states for the same token position. This module provides
// two fast, portable, zero-host-sync compression codecs:
//
//   1. ResidualQuant (`llama_loop_kv_residual_quant`):
//        Stores pass 0 as a full-precision anchor (FP16/FP32) and encodes each subsequent pass
//        via `delta = target - anchor` quantized in groups of G (default G = 32) into asymmetric
//        2-bit codes (4 values/byte) + per-group FP16 `(scale, min)`.
//        - Single residual pass: 3.0 bpw (G = 32, 5.33x vs FP16, 10.67x vs FP32) or
//          2.5 bpw (G = 64, 6.40x vs FP16, 12.80x vs FP32).
//        - Full 3-pass cache (1 FP16 anchor + 2 residual passes): >4.3x vs FP32 (>2.18x vs FP16)
//          with >0.995 cosine similarity on correlated cross-loop KV states.
//
//   2. LoopVQ (`llama_loop_kv_vq`):
//        Sub-1-bit cross-loop vector quantization across all P passes simultaneously.
//        Groups C channels x P passes (default d_vec = 4 * 3 = 12 floats) into a k-means
//        codebook of K = 256 (8-bit codes -> 0.67 bpw + FP16 block scale = 0.75 bpw) or
//        K = 64 (6-bit packed codes -> 0.50 bpw + FP16 block scale = 0.58 bpw).

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// Reconstruction quality and compression telemetry for cross-loop KV codecs.
struct llama_loop_kv_metrics {
    size_t n_elems                 = 0;
    size_t compressed_bytes        = 0;
    size_t uncompressed_fp16_bytes = 0;
    size_t uncompressed_fp32_bytes = 0;
    double bpw                     = 0.0; // effective bits per element of compressed payload
    double ratio_vs_fp16           = 0.0; // uncompressed_fp16_bytes / compressed_bytes
    double ratio_vs_fp32           = 0.0; // uncompressed_fp32_bytes / compressed_bytes
    double mse                     = 0.0;
    double snr_db                  = 0.0;
    double cosine_sim              = 0.0;
};

// Compute reconstruction MSE, SNR (dB), cosine similarity, effective bpw, and compression ratios.
LLAMA_API llama_loop_kv_metrics llama_loop_kv_eval_metrics(
        const float * ref,
        const float * recon,
        size_t        n_elems,
        size_t        compressed_bytes);

// =================================================================================================
// 1. ResidualQuant — Group-Wise Asymmetric 2-Bit Cross-Pass Residual Quantizer
// =================================================================================================

// Wire layout for one residual vector of `n_embd_kv` elements with group size `G` (default 32):
//   `n_groups = (n_embd_kv + G - 1) / G` sequential groups.
//   Group `g` covering `m = min(G, n_embd_kv - g * G)` elements stores:
//     - uint16_t scale_f16 (2 bytes, IEEE-754 binary16)
//     - uint16_t min_f16   (2 bytes, IEEE-754 binary16)
//     - uint8_t  codes[(m + 3) / 4] (4 asymmetric 2-bit codes in {0,1,2,3} per byte, LSB-first)
class llama_loop_kv_residual_quant {
public:
    static constexpr uint32_t DEFAULT_GROUP_SIZE = 32;

    LLAMA_API explicit llama_loop_kv_residual_quant(uint32_t group_size = DEFAULT_GROUP_SIZE);

    uint32_t group_size() const { return group_size_; }

    // Exact encoded byte count for one vector of `n_embd_kv` elements (handles non-multiples of G).
    LLAMA_API size_t encoded_bytes(size_t n_embd_kv) const;

    // Effective bits per element for one residual pass vector.
    LLAMA_API double effective_bpw(size_t n_embd_kv) const;

    // Effective compression ratio across `n_passes` passes (1 FP16 anchor + (n_passes - 1) 2-bit
    // residual passes) compared against uncompressed FP32 or FP16 storage for all `n_passes`.
    LLAMA_API double multipass_ratio_vs_fp32(size_t n_embd_kv, uint32_t n_passes = 3) const;
    LLAMA_API double multipass_ratio_vs_fp16(size_t n_embd_kv, uint32_t n_passes = 3) const;

    // Single-vector encode/decode (FP32 inputs/outputs). Returns bytes written on encode, or 0 on error.
    LLAMA_API size_t encode(
            const float * anchor,
            const float * target,
            size_t        n_embd_kv,
            uint8_t *     dst,
            size_t        dst_cap) const;

    LLAMA_API bool decode(
            const float *   anchor,
            const uint8_t * src,
            size_t          src_bytes,
            size_t          n_embd_kv,
            float *         dst) const;

    // Single-vector encode/decode (FP16 inputs/outputs).
    LLAMA_API size_t encode_f16(
            const ggml_fp16_t * anchor,
            const ggml_fp16_t * target,
            size_t              n_embd_kv,
            uint8_t *           dst,
            size_t              dst_cap) const;

    LLAMA_API bool decode_f16(
            const ggml_fp16_t * anchor,
            const uint8_t *     src,
            size_t              src_bytes,
            size_t              n_embd_kv,
            ggml_fp16_t *       dst) const;

    // Batched encode/decode across `n_tokens` contiguous vectors `[n_tokens, n_embd_kv]`.
    LLAMA_API size_t encode_batch(
            const float * anchors,
            const float * targets,
            size_t        n_tokens,
            size_t        n_embd_kv,
            uint8_t *     dst,
            size_t        dst_cap) const;

    LLAMA_API bool decode_batch(
            const float *   anchors,
            const uint8_t * src,
            size_t          src_bytes,
            size_t          n_tokens,
            size_t          n_embd_kv,
            float *         dst) const;

    LLAMA_API size_t encode_batch_f16(
            const ggml_fp16_t * anchors,
            const ggml_fp16_t * targets,
            size_t              n_tokens,
            size_t              n_embd_kv,
            uint8_t *           dst,
            size_t              dst_cap) const;

    LLAMA_API bool decode_batch_f16(
            const ggml_fp16_t * anchors,
            const uint8_t *     src,
            size_t              src_bytes,
            size_t              n_tokens,
            size_t              n_embd_kv,
            ggml_fp16_t *       dst) const;

    // Convenience round-trip evaluation returning compression ratio, bpw, MSE, SNR, and cosine similarity.
    LLAMA_API llama_loop_kv_metrics measure(
            const float * anchors,
            const float * targets,
            size_t        n_tokens,
            size_t        n_embd_kv) const;

private:
    uint32_t group_size_ = DEFAULT_GROUP_SIZE;
};

// =================================================================================================
// 2. LoopVQ — Sub-1-Bit Joint Cross-Loop Vector Quantizer
// =================================================================================================

struct llama_loop_kv_vq_config {
    uint32_t n_passes       = 3;   // loop passes jointly compressed
    uint32_t group_channels = 4;   // channels grouped per VQ vector (d_vec = group_channels * n_passes)
    uint32_t codebook_size  = 256; // K in [2, 256]; <=64 packs 6-bit codes, 65..256 packs 8-bit codes
    uint32_t block_vecs     = 32;  // vectors sharing one FP16 RMS scale factor
    uint32_t kmeans_iters   = 20;  // Lloyd's k-means iterations during fit_codebook
    uint32_t seed           = 42;  // deterministic RNG seed for k-means++ initialization
};

// Jointly quantizes `[n_tokens, n_passes, n_embd_kv]` cross-loop KV states into sub-1-bit VQ codes
// plus per-block FP16 scales.
class llama_loop_kv_vq {
public:
    LLAMA_API explicit llama_loop_kv_vq(const llama_loop_kv_vq_config & cfg = {});

    const llama_loop_kv_vq_config & config() const { return cfg_; }
    uint32_t vec_dim()       const { return cfg_.group_channels * cfg_.n_passes; }
    uint32_t bits_per_code() const { return cfg_.codebook_size <= 64u ? 6u : 8u; }
    bool     is_fitted()     const { return !codebook_.empty(); }

    const std::vector<float> & codebook() const { return codebook_; }

    // Load a pre-fitted codebook of shape `[codebook_size, vec_dim]`.
    LLAMA_API bool set_codebook(const float * centroids, size_t n_centroids, size_t d_vec);

    // Encoded byte size per token for all `n_passes * n_embd_kv` elements.
    LLAMA_API size_t encoded_bytes_per_token(size_t n_embd_kv) const;

    // Effective bits per element across all `n_passes * n_embd_kv` elements.
    LLAMA_API double effective_bpw(size_t n_embd_kv) const;

    // Fit codebook via k-means++ initialization + Lloyd iterations on `[n_tokens, n_passes, n_embd_kv]`.
    LLAMA_API bool fit_codebook(
            const float * samples,
            size_t        n_tokens,
            size_t        n_embd_kv);

    // Encode `[n_tokens, n_passes, n_embd_kv]` FP32 KV states into `dst`. Returns bytes written or 0.
    LLAMA_API size_t encode(
            const float * multi_pass_kv,
            size_t        n_tokens,
            size_t        n_embd_kv,
            uint8_t *     dst,
            size_t        dst_cap) const;

    // Decode `src` back into `[n_tokens, n_passes, n_embd_kv]` FP32 KV states.
    LLAMA_API bool decode(
            const uint8_t * src,
            size_t          src_bytes,
            size_t          n_tokens,
            size_t          n_embd_kv,
            float *         dst) const;

    // Convenience round-trip evaluation returning effective bpw, compression ratio, MSE, SNR, and cosine.
    LLAMA_API llama_loop_kv_metrics measure(
            const float * multi_pass_kv,
            size_t        n_tokens,
            size_t        n_embd_kv) const;

private:
    llama_loop_kv_vq_config cfg_;
    std::vector<float>           codebook_; // [K * d_vec]
};
