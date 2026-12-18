#pragma once

// SinkState (arXiv, Late 2026):
// Online low-rank recurrent state compression for linear-attention / SSM / hybrid models
// (GDN, KDA, Mamba2) whose per-layer recurrent state has shape [n_heads, d_k, d_v].
//
// Exploits the "linear attention sink" spectral concentration of recurrent state matrices:
//   - Compresses each head S_h [d_k, d_v] via deterministic randomized subspace power-iteration
//     SVD + modified Gram-Schmidt QR + cyclic Jacobi eigendecomposition (zero external LAPACK).
//   - Stores balanced FP16 low-rank factors U_h [d_k, r_h], V_h [d_v, r_h] with a per-head FP32
//     scale factor (`S_h ~= scale_h * (U_h @ V_h^T)`) so factors stay strictly in [-1, 1] with
//     zero FP16 overflow/underflow regardless of state magnitude.
//   - Supports fixed-rank (`target_rank`) and adaptive per-head energy-threshold rank
//     (`energy_threshold` in (0, 1), clamped to [min_rank, max_rank]).
//   - Serializes into a validated self-describing blob (magic + version + IEEE CRC-32 + bounds
//     checks) suitable for direct storage in `server_radix_prefix_cache`.

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <vector>
extern "C" {
#endif

#define LLAMA_SINKSTATE_MAGIC        0x534B5354u // little-endian bytes "TSKS" (big-endian ASCII "SKST")
#define LLAMA_SINKSTATE_VERSION      1u
#define LLAMA_SINKSTATE_HEADER_BYTES 32u

struct llama_sinkstate_params {
    int32_t  target_rank;      // Fixed rank per head when energy_threshold <= 0 or >= 1 (default: 16)
    int32_t  min_rank;         // Adaptive mode minimum rank per head (default: 4)
    int32_t  max_rank;         // Adaptive mode maximum rank per head (default: 32)
    float    energy_threshold; // Adaptive Frobenius energy threshold in (0, 1), e.g. 0.995f; <= 0 => fixed rank
    int32_t  n_power_iters;    // Subspace power-iteration steps (default: 2, clamped to [0, 8])
    int32_t  oversample;       // Randomized subspace oversampling width (default: 4, clamped to [0, 32])
    uint64_t seed;             // Deterministic PRNG seed (default: 0x514B5354ULL)
};

struct llama_sinkstate_stats {
    int32_t n_heads;
    int32_t d_k;
    int32_t d_v;
    int32_t min_rank_used;
    int32_t max_rank_used;
    double  avg_rank_used;
    size_t  raw_bytes;         // n_heads * d_k * d_v * sizeof(float)
    size_t  compressed_bytes;  // exact serialized blob size in bytes
    double  compression_ratio; // raw_bytes / compressed_bytes
    double  frobenius_rel_err; // ||S - S_hat||_F / ||S||_F
    double  cosine_sim;        // <S, S_hat> / (||S||_F * ||S_hat||_F)
    double  energy_retained;   // max(0, 1 - frobenius_rel_err^2)
};

struct llama_sinkstate_header_info {
    uint32_t version;
    int32_t  n_heads;
    int32_t  d_k;
    int32_t  d_v;
    int32_t  min_rank;
    int32_t  max_rank;
    double   avg_rank;
    size_t   raw_bytes;
    size_t   compressed_bytes;
};

LLAMA_API struct llama_sinkstate_params llama_sinkstate_default_params(void);

// Upper-bound serialized size in bytes for [n_heads, d_k, d_v] with per-head rank <= max_rank.
// Returns 0 on invalid dimensions or overflow.
LLAMA_API size_t llama_sinkstate_max_compressed_bytes(
    int32_t n_heads,
    int32_t d_k,
    int32_t d_v,
    int32_t max_rank);

// Compress dense FP32 recurrent state [n_heads, d_k, d_v] into a validated SinkState blob.
// Returns exact bytes written into `dst_blob`, or 0 on invalid arguments / insufficient `dst_cap`.
// If `out_stats` is non-NULL, populates exact post-FP16 reconstruction error and ratio telemetry.
LLAMA_API size_t llama_sinkstate_compress(
    const float                              * state_f32,
    int32_t                                    n_heads,
    int32_t                                    d_k,
    int32_t                                    d_v,
    const struct llama_sinkstate_params * params,
    uint8_t                                  * dst_blob,
    size_t                                     dst_cap,
    struct llama_sinkstate_stats        * out_stats);

// Validate magic, version, size bounds, per-head metadata, and IEEE CRC-32 of a SinkState blob.
// Optionally fills `out_info`. Returns true iff the blob is well-formed and intact.
LLAMA_API bool llama_sinkstate_validate(
    const uint8_t                                 * blob,
    size_t                                          blob_bytes,
    struct llama_sinkstate_header_info       * out_info);

// Reconstruct dense FP32 recurrent state [n_heads, d_k, d_v] from a validated SinkState blob.
// `dst_elems` must be >= (size_t) n_heads * d_k * d_v. Returns true on success.
LLAMA_API bool llama_sinkstate_decompress(
    const uint8_t * blob,
    size_t          blob_bytes,
    float         * dst_f32,
    size_t          dst_elems);

// In-place low-rank subspace projection of a live FP32 recurrent state [n_heads, d_k, d_v].
// Projects each head onto its top-r subspace (respecting fixed or adaptive rank in `params`)
// and optionally fills `out_stats` (with theoretical compressed size & reconstruction telemetry).
LLAMA_API bool llama_sinkstate_project_inplace(
    float                                    * state_f32,
    int32_t                                    n_heads,
    int32_t                                    d_k,
    int32_t                                    d_v,
    const struct llama_sinkstate_params * params,
    struct llama_sinkstate_stats        * out_stats);

// Evaluate Frobenius relative error, cosine similarity, energy retention, and compression ratio
// between a reference FP32 state and a reconstructed FP32 state.
LLAMA_API bool llama_sinkstate_eval_stats(
    const float                       * ref_f32,
    const float                       * recon_f32,
    int32_t                             n_heads,
    int32_t                             d_k,
    int32_t                             d_v,
    size_t                              compressed_bytes,
    struct llama_sinkstate_stats * out_stats);

#ifdef __cplusplus
} // extern "C"

inline bool llama_sinkstate_compress_vec(
        const float                        * state_f32,
        int32_t                              n_heads,
        int32_t                              d_k,
        int32_t                              d_v,
        const llama_sinkstate_params  & params,
        std::vector<uint8_t>               & out_blob,
        llama_sinkstate_stats         * out_stats = nullptr) {
    const int32_t rank_bound = (params.energy_threshold > 0.0f && params.energy_threshold < 1.0f)
        ? params.max_rank
        : params.target_rank;
    const size_t max_bytes = llama_sinkstate_max_compressed_bytes(n_heads, d_k, d_v, rank_bound);
    if (max_bytes == 0) {
        out_blob.clear();
        return false;
    }
    out_blob.resize(max_bytes);
    const size_t written = llama_sinkstate_compress(
        state_f32, n_heads, d_k, d_v, &params, out_blob.data(), out_blob.size(), out_stats);
    if (written == 0) {
        out_blob.clear();
        return false;
    }
    out_blob.resize(written);
    return true;
}

inline bool llama_sinkstate_decompress_vec(
        const std::vector<uint8_t>       & blob,
        std::vector<float>               & out_f32,
        llama_sinkstate_header_info * out_info = nullptr) {
    llama_sinkstate_header_info info{};
    if (!llama_sinkstate_validate(blob.data(), blob.size(), &info)) {
        out_f32.clear();
        return false;
    }
    constexpr size_t kMaxRawBytes = 1024ull * 1024ull * 1024ull; // 1 GiB safety cap
    if ((info.raw_bytes % sizeof(float)) != 0 || info.raw_bytes > kMaxRawBytes) {
        out_f32.clear();
        return false;
    }
    const size_t n_elems = info.raw_bytes / sizeof(float);
    out_f32.resize(n_elems);
    if (!llama_sinkstate_decompress(blob.data(), blob.size(), out_f32.data(), out_f32.size())) {
        out_f32.clear();
        return false;
    }
    if (out_info) {
        *out_info = info;
    }
    return true;
}
#endif
