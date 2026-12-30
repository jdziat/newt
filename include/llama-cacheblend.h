#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

//
// Llama Hybrid-CLS-v3: CacheBlend + EPIC LegoLink Position-Independent Stitching
//
// Enables stitching an arbitrary ordered list of independently prefilled file/chunk
// contexts without full quadratic re-prefill:
//   1. RoPE position delta computation (delta_pos = new_start - old_start) & in-place K rotation
//   2. EPIC LegoLink boundary attention-sink suppression at stitched chunk seams
//   3. Top-blend_ratio (default 15%, clamped [0.01, 1.0]) HKV-divergence selective recomputation
//   4. Hybrid DeltaNet (Qwen4-35B-A3B, NemoChonk-95B) exact prefix reuse + O(N) chunkwise
//      DeltaNet-only tail refresh plan (skipping full O(N^2) attention prefill)
//

struct llama_cacheblend_config {
    float    blend_ratio          = 0.15f;            // fraction of tokens selected for KV recompute [0.01, 1.0]
    uint32_t epic_boundary_window = 4;                // leading boundary tokens checked per stitched chunk
    float    epic_sink_threshold  = 2.0f;             // attention/key norm spike ratio triggering EPIC suppression
    bool     is_hybrid_deltanet   = false;            // emit O(N) DeltaNet-only tail refresh plan on reordered tail
    uint32_t kpool_size           = 64;               // QSA k-pool width in tokens
    uint32_t max_chunks           = 256;              // hard DoS cap on chunks per compose call
    uint32_t max_total_tokens     = 4u * 1024u * 1024u; // hard DoS cap on composed sequence length
};

struct llama_cacheblend_chunk_input {
    std::string          context_id;
    std::string          label;
    uint64_t             segment_id            = 0;
    uint32_t             old_start_pos         = 0;   // original token start position during prefill
    uint32_t             n_tokens              = 0;   // token count (if 0, inferred from tokens.size())
    uint32_t             pool_start            = 0;
    uint32_t             pool_count            = 0;
    uint32_t             leading_primer_tokens = 0;   // optional leading __deltanet_primer_64__ token length
    std::vector<int32_t> tokens;                      // optional exact token IDs
    std::vector<float>   hkv_divergence_scores;       // optional per-token or per-pool divergence scores
    std::vector<float>   boundary_attn_norms;         // optional leading-token attention-sink norms
};

struct llama_cacheblend_chunk_plan {
    std::string           context_id;
    std::string           label;
    uint32_t              old_start_pos                = 0;
    uint32_t              new_start_pos                = 0;
    int64_t               rope_delta_pos               = 0;     // new_start_pos - old_start_pos
    uint32_t              n_tokens                     = 0;
    uint32_t              primer_tokens_stripped       = 0;     // duplicate leading primer tokens stripped (chunks 1..N-1)
    uint32_t              deltanet_only_refresh_tokens = 0;     // tail tokens refreshed via O(N) DeltaNet-only state propagation
    bool                  exact_prefix_match           = false; // true iff contiguous prefix with zero RoPE shift
    std::vector<uint32_t> epic_suppressed_positions;            // composed token offsets with EPIC sink suppression
    std::vector<uint32_t> recompute_positions;                  // composed token offsets selected for KV recompute
};

struct llama_cacheblend_plan {
    std::vector<llama_cacheblend_chunk_plan> chunks;
    uint32_t              total_tokens                 = 0;
    uint32_t              chunks_stitched              = 0;
    uint32_t              recompute_tokens             = 0;
    float                 recompute_ratio              = 0.0f;
    uint32_t              epic_sinks_suppressed        = 0;
    uint32_t              deltanet_prefix_reuse_tokens = 0;
    uint32_t              deltanet_tail_tokens         = 0;
    uint32_t              deltanet_only_refresh_tokens = 0;
    uint32_t              primer_tokens_stripped       = 0;
    bool                  deltanet_chunkwise_refresh   = false;
    std::vector<uint32_t> deltanet_refresh_chunk_indices;
    double                estimated_ttft_speedup       = 1.0;
};

// Returns true if `path` identifies the synthetic DeltaNet 64-token static primer span.
bool llama_cacheblend_is_primer_span(const std::string & path);

struct llama_cacheblend_compose_result {
    llama_cacheblend_plan plan;
    std::vector<int32_t>       composed_tokens;
    std::vector<uint8_t>       epic_sink_mask; // 1 = EPIC LegoLink boundary sink suppressed
    std::vector<uint8_t>       recompute_mask; // 1 = selected for selective KV recompute
};

// Build a CacheBlend + EPIC LegoLink stitching plan for an ordered list of prefilled chunks.
bool llama_cacheblend_build_plan(
        const std::vector<llama_cacheblend_chunk_input> & chunks,
        const llama_cacheblend_config &                   cfg,
        llama_cacheblend_plan &                           out_plan,
        std::string &                                          err);

// Execute full composition: builds plan, assembles composed token sequence, EPIC sink mask,
// and selective recompute mask.
bool llama_cacheblend_compose(
        const std::vector<llama_cacheblend_chunk_input> & chunks,
        const llama_cacheblend_config &                   cfg,
        llama_cacheblend_compose_result &                 out_res,
        std::string &                                          err);

// In-place exact RoPE rotation of a key vector [n_heads * head_dim] by `delta_pos` positions.
// Uses standard interleaved complex pairs (2i, 2i+1) with inv_freq = base^(-2i/head_dim).
void llama_cacheblend_apply_rope_delta(
        float *  k_vec,
        uint32_t n_heads,
        uint32_t head_dim,
        int64_t  delta_pos,
        float    rope_freq_base = 10000.0f);

// Batch in-place exact RoPE rotation for `n_vecs` key vectors sharing the same `delta_pos`,
// computing the cos/sin rotation table once per chunk instead of once per pool.
void llama_cacheblend_apply_rope_delta_batch(
        float * const * k_vecs,
        size_t          n_vecs,
        uint32_t        n_heads,
        uint32_t        head_dim,
        int64_t         delta_pos,
        float           rope_freq_base = 10000.0f);

// Apply EPIC LegoLink boundary attention-sink suppression in-place to per-token key/attention rows
// `[n_tokens, stride]` for positions marked 1 in `epic_sink_mask`.
void llama_cacheblend_suppress_epic_sinks(
        float *                      rows,
        uint32_t                     n_tokens,
        uint32_t                     stride,
        const std::vector<uint8_t> & epic_sink_mask,
        float                        damping = 0.05f);
