#pragma once

// DuoAttention + ShadowKV Long-Context Serving
//
// 1. DuoAttention (ICLR 2025):
//    Classifies KV attention heads into:
//      - Retrieval Heads (fraction `retrieval_ratio`): retain full causal KV cache `[0..q_pos]`.
//      - Streaming Heads (remaining heads): retain ONLY `[0, n_sink) U [max(0, q_pos - n_window + 1), q_pos]`,
//        enabling O(1)-memory ring-buffer KV compaction of exactly `n_sink + n_window` physical slots.
//    Supports both pre-calibrated per-head retrieval scores (float array or JSON) and online
//    auto-calibration from observed attention-mass-outside-window ratios.
//
// 2. ShadowKV (ByteDance, ICML 2025):
//    Asymmetric long-context KV store separating:
//      - Compact GPU-resident tier: per-chunk key landmarks (FP16 chunk mean + top-principal key
//        deviation) plus per-token low-rank K projections (`k_rank` FP16 coords/token).
//      - Contiguous Host-RAM tier (`std::vector<uint16_t>`): full FP16 V chunks (and full FP16 K
//        chunks for exact sparse re-scoring of selected chunks).
//    During decode attention, queries score ONLY the GPU landmarks to select `sink_tokens` +
//    `local_window` + `top_k_chunks`, sparsely gather ONLY the selected chunks from Host RAM,
//    and compute exact softmax attention over the selected token subset.

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// =================================================================================================
// Part 1: DuoAttention Head Classifier, Mask Engine & Streaming KV Compaction
// =================================================================================================

struct llama_duo_attn_config {
    int32_t n_layers;         // Number of transformer layers (> 0)
    int32_t n_heads;          // Number of query heads per layer (>= n_heads_kv)
    int32_t n_heads_kv;       // Number of KV heads per layer (> 0)
    int32_t n_sink;           // Number of permanent initial sink tokens (default: 4)
    int32_t n_window;         // Local sliding window size (default: 256)
    float   retrieval_ratio;  // Fraction of KV heads kept as retrieval heads in [0, 1] (default: 0.25f)
};

struct llama_duo_attn_memory_stats {
    int32_t total_kv_heads;
    int32_t retrieval_kv_heads;
    int32_t streaming_kv_heads;
    size_t  dense_kv_bytes;          // Full-sequence KV cache bytes for all heads (K + V)
    size_t  duo_kv_bytes;            // DuoAttention compacted KV cache bytes (K + V)
    double  memory_reduction_ratio;  // dense_kv_bytes / duo_kv_bytes (>= 1.0 when seq_len > sink+window)
};

struct llama_duo_attn_state;

// Returns sensible defaults (`n_sink = 4`, `n_window = 256`, `retrieval_ratio = 0.25f`).
LLAMA_API struct llama_duo_attn_config llama_duo_attn_default_config(void);

// Allocate and initialize a DuoAttention state from `cfg`. Returns nullptr on invalid config.
LLAMA_API struct llama_duo_attn_state * llama_duo_attn_create(
    const struct llama_duo_attn_config * cfg);

LLAMA_API void llama_duo_attn_free(struct llama_duo_attn_state * state);

// Load explicit retrieval scores for all `n_layers * n_heads_kv` KV heads (row-major `[layer][kv_head]`)
// and classify the top `retrieval_ratio` heads as retrieval heads.
LLAMA_API bool llama_duo_attn_set_head_scores(
    struct llama_duo_attn_state * state,
    const float                      * scores,
    int32_t                            n_scores);

// Load explicit per-head retrieval scores from a JSON string:
// accepts flat array `[s0, s1, ...]`, 2D array `[[l0h0, ...], [l1h0, ...]]`, or object containing
// `"scores"` / `"head_scores"`.
LLAMA_API bool llama_duo_attn_load_scores_json(
    struct llama_duo_attn_state * state,
    const char                       * json_str);

// Online auto-calibration: observe attention weights `attn_weights[0..n_kv-1]` for `(layer, kv_head)`
// at query position `q_pos`, accumulate attention mass strictly outside `[0, n_sink) U [window_start, q_pos]`,
// update the head's retrieval score, and reclassify heads.
LLAMA_API bool llama_duo_attn_update_head_scores(
    struct llama_duo_attn_state * state,
    int32_t                            layer,
    int32_t                            kv_head,
    const float                      * attn_weights,
    int32_t                            q_pos,
    int32_t                            n_kv);

// Directly record a precomputed outside-window attention mass ratio in [0, 1] for `(layer, kv_head)`.
LLAMA_API bool llama_duo_attn_observe_ratio(
    struct llama_duo_attn_state * state,
    int32_t                            layer,
    int32_t                            kv_head,
    float                              outside_window_ratio);

// Reset online calibration accumulators (scores and counts).
LLAMA_API void llama_duo_attn_reset_calibration(struct llama_duo_attn_state * state);

// Recompute binary retrieval vs streaming classification from current scores and `retrieval_ratio`.
LLAMA_API bool llama_duo_attn_reclassify(struct llama_duo_attn_state * state);

LLAMA_API bool llama_duo_attn_is_retrieval(
    const struct llama_duo_attn_state * state,
    int32_t                                  layer,
    int32_t                                  kv_head);

LLAMA_API float llama_duo_attn_get_score(
    const struct llama_duo_attn_state * state,
    int32_t                                  layer,
    int32_t                                  kv_head);

LLAMA_API int32_t llama_duo_attn_count_retrieval(
    const struct llama_duo_attn_state * state);

LLAMA_API int32_t llama_duo_attn_count_streaming(
    const struct llama_duo_attn_state * state);

// Build additive attention mask `mask_out[0..n_kv-1]` for `(layer, kv_head)` at query position `q_pos`:
//   - Retrieval head: 0.0f for j in [0, min(q_pos, n_kv - 1)], -INFINITY for j > q_pos.
//   - Streaming head: 0.0f for j in [0, n_sink) U [max(0, q_pos - n_window + 1), q_pos] (causal),
//                     -INFINITY everywhere else.
LLAMA_API bool llama_duo_attn_build_head_mask(
    const struct llama_duo_attn_state * state,
    int32_t                                  layer,
    int32_t                                  kv_head,
    int32_t                                  q_pos,
    int32_t                                  n_kv,
    float                                  * mask_out);

// Stateless mask builder given config and explicit `is_retrieval` flag.
LLAMA_API bool llama_duo_attn_build_mask_for_type(
    const struct llama_duo_attn_config * cfg,
    bool                                      is_retrieval,
    int32_t                                   q_pos,
    int32_t                                   n_kv,
    float                                   * mask_out);

// Physical KV slot count needed by a streaming head (`n_sink + n_window`).
LLAMA_API int32_t llama_duo_attn_streaming_capacity(
    const struct llama_duo_attn_config * cfg);

// Exact logical-to-physical KV slot mapping at sequence length `current_seq_len`:
//   - Retrieval head: returns `logical_pos` if in `[0, current_seq_len)`, else -1.
//   - Streaming head: maps `[0, n_sink)` -> `[0, n_sink)` and live window positions
//     `[max(n_sink, current_seq_len - n_window), current_seq_len)` bijectively onto
//     `[n_sink, n_sink + n_window)` via ring modulo; returns -1 for evicted or out-of-range positions.
LLAMA_API int32_t llama_duo_attn_map_logical_to_physical(
    const struct llama_duo_attn_state * state,
    int32_t                                  layer,
    int32_t                                  kv_head,
    int32_t                                  logical_pos,
    int32_t                                  current_seq_len);

// Inverse mapping for a streaming head: writes the logical token position currently stored in each
// physical slot `p in [0, min(out_capacity, n_sink + n_window))` (or -1 if unused).
LLAMA_API bool llama_duo_attn_streaming_physical_to_logical(
    const struct llama_duo_attn_config * cfg,
    int32_t                                   current_seq_len,
    int32_t                                 * logical_pos_out,
    int32_t                                   out_capacity);

// Compute exact dense vs DuoAttention compacted KV memory usage for a sequence of `seq_len` tokens.
LLAMA_API struct llama_duo_attn_memory_stats llama_duo_attn_estimate_memory(
    const struct llama_duo_attn_state * state,
    int32_t                                  seq_len,
    int32_t                                  head_dim,
    size_t                                   bytes_per_elem);

// =================================================================================================
// Part 2: ShadowKV Asymmetric Low-Rank K + Host-RAM V Store
// =================================================================================================

struct llama_shadowkv_config {
    int32_t  n_layers;      // Number of transformer layers (> 0)
    int32_t  n_heads_kv;    // Number of KV heads per layer (> 0)
    int32_t  head_dim;      // Head dimension (> 0, e.g. 64, 128)
    int32_t  chunk_size;    // Tokens per landmark chunk (default: 8)
    int32_t  k_rank;        // Low-rank projection dimension for GPU-resident K (default: 16)
    int32_t  top_k_chunks;  // Number of highest-scoring middle chunks gathered per query (default: 32)
    int32_t  local_window;  // Recent tokens always attended in full (default: 64)
    int32_t  sink_tokens;   // Initial sink tokens always attended in full (default: 4)
    uint64_t seed;          // Deterministic seed for low-rank K projection basis
};

struct llama_shadowkv_stats {
    size_t   gpu_landmark_bytes;          // GPU FP16 chunk mean + top-principal key landmarks
    size_t   gpu_lowrank_k_bytes;         // GPU FP16 per-token low-rank K + projection basis
    size_t   gpu_bytes;                   // Total GPU-resident bytes (landmarks + low-rank K)
    size_t   host_v_bytes;                // Host-RAM contiguous FP16 V chunk bytes
    size_t   host_k_bytes;                // Host-RAM contiguous FP16 K chunk bytes (for sparse gather)
    size_t   host_bytes;                  // Total Host-RAM tier bytes
    size_t   dense_fp16_kv_bytes;         // Equivalent dense FP16 K + V bytes for stored tokens
    double   gpu_compression_ratio;       // dense_fp16_kv_bytes / gpu_bytes
    uint64_t total_tokens_stored;         // Total tokens appended across all (layer, kv_head)
    uint64_t total_chunks_stored;         // Total landmark chunks stored across all (layer, kv_head)
    uint64_t total_attends;               // Number of `llama_shadowkv_attend` calls
    uint64_t total_host_v_tokens_gathered;// Cumulative V tokens sparsely gathered from Host RAM
    uint64_t total_dense_tokens_avoided;  // Cumulative tokens skipped vs dense attention
};

struct llama_shadowkv_store;

// Returns sensible defaults (`chunk_size = 8`, `k_rank = 16`, `top_k_chunks = 32`,
// `local_window = 64`, `sink_tokens = 4`).
LLAMA_API struct llama_shadowkv_config llama_shadowkv_default_config(void);

LLAMA_API struct llama_shadowkv_store * llama_shadowkv_create(
    const struct llama_shadowkv_config * cfg);

LLAMA_API void llama_shadowkv_free(struct llama_shadowkv_store * store);

LLAMA_API void llama_shadowkv_clear(struct llama_shadowkv_store * store);

// Online append: stores FP16 K/V into the contiguous Host-RAM tier, projects K into GPU low-rank
// storage, and updates the chunk's GPU landmark (mean + top-principal key deviation).
LLAMA_API bool llama_shadowkv_append_token(
    struct llama_shadowkv_store * store,
    int32_t                            layer,
    int32_t                            kv_head,
    const float                      * k_vec,
    const float                      * v_vec);

LLAMA_API int32_t llama_shadowkv_seq_len(
    const struct llama_shadowkv_store * store,
    int32_t                                  layer,
    int32_t                                  kv_head);

// Score query `q_vec[head_dim]` against GPU chunk landmarks of `(layer, kv_head)` and write up to
// `min(top_k_chunks, max_chunks)` highest-scoring chunk indices (descending score) to `chunk_ids_out`.
// Returns number of chunks written, or -1 on error.
LLAMA_API int32_t llama_shadowkv_select_chunks(
    const struct llama_shadowkv_store * store,
    int32_t                                  layer,
    int32_t                                  kv_head,
    const float                            * q_vec,
    int32_t                                * chunk_ids_out,
    int32_t                                  max_chunks);

// Fast sparse attention:
//   1. Score `q_vec` against GPU chunk landmarks.
//   2. Select `sink_tokens` + `local_window` + top-`top_k_chunks` chunks.
//   3. Sparsely gather ONLY the selected chunks from Host RAM.
//   4. Compute exact scaled softmax attention over the selected tokens into `out_vec[head_dim]`.
// If `out_n_selected_tokens != nullptr`, writes the exact number of gathered tokens.
LLAMA_API bool llama_shadowkv_attend(
    struct llama_shadowkv_store * store,
    int32_t                            layer,
    int32_t                            kv_head,
    const float                      * q_vec,
    float                              scale,
    float                            * out_vec,
    int32_t                          * out_n_selected_tokens);

// Snapshot GPU vs Host-RAM byte breakdown and sparse-gather telemetry.
LLAMA_API struct llama_shadowkv_stats llama_shadowkv_stats_get(
    const struct llama_shadowkv_store * store);

#ifdef __cplusplus
} // extern "C"
#endif
