#pragma once

// PEARL Async Parallel Speculative Decoding + P-EAGLE Single-Pass Parallel Block Drafter
// + ZAYA1.5 True Single-Forward Masked Verification Layout & Fast Top-1 Utilities.
//
// References:
//   - PEARL: Parallel Speculative Decoding with Adaptive Draft Length (Liu et al., ICLR 2025/2026)
//     Pre-Verify fast-reject + Post-Verify zero-bubble async draft-verify overlap.
//   - P-EAGLE: Single-Pass Parallel Block Drafting with learned/donor position queries,
//     causal prefix attention, and optional low-rank Markov bigram coupling.
//   - ZAYA1.5 Single-Forward Shared Draft Canvas: constant-size [verify | MASK] batch layout
//     keeping CUDA/HIP graphs enabled and eliminating the second 40-layer forward pass.

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// =================================================================================================
// 1. PEARL Async Parallel Speculative Decoding Engine
// =================================================================================================

typedef struct llama_pearl_config {
    int32_t  n_vocab;                  // vocabulary size (required > 0)
    int32_t  gamma_min;                // minimum adaptive draft length (default: 2)
    int32_t  gamma_max;                // maximum adaptive draft length (default: 12)
    int32_t  gamma_init;               // initial draft length (default: 4)
    double   ewma_decay;               // EWMA smoothing factor for acceptance rate alpha (default: 0.25)
    double   expand_alpha_threshold;   // alpha threshold to expand gamma (default: 0.70)
    double   shrink_alpha_threshold;   // alpha threshold to shrink gamma (default: 0.45)
    int32_t  expand_streak_threshold;  // consecutive high-accept steps to expand gamma (default: 2)
    float    temperature;              // <= 0.0f: exact greedy; > 0.0f: lossless rejection sampling
    float    draft_temperature;        // <= 0.0f: match temperature (or 1.0f if greedy)
    uint64_t seed;                     // PRNG seed for stochastic verification
    bool     enable_overlap;           // true: run post-verify draft concurrently on worker thread
    bool     enable_pre_verify_cancel; // true: immediately cancel in-flight draft on token-0 reject
} llama_pearl_config;

typedef struct llama_pearl_stats {
    uint64_t total_steps;
    uint64_t total_drafted;
    uint64_t total_accepted;
    uint64_t overlap_hits;
    uint64_t overlap_cancels;
    uint64_t pre_verify_rejects;
    double   mean_accept_len;
    int32_t  current_gamma;
    double   draft_time_ms;
    double   verify_time_ms;
    double   overlapped_ms;
} llama_pearl_stats;

typedef struct llama_pearl_step_result {
    int32_t  n_drafted;         // number of draft tokens verified in this step
    int32_t  n_accepted;        // number of draft tokens accepted in [0, n_drafted]
    int32_t  n_emitted;         // total emitted tokens (1 + n_accepted)
    int32_t  next_gamma;        // updated adaptive gamma after this step
    bool     used_overlap;      // true if this step's draft came from a prior overlapped post-verify hit
    bool     post_verify_hit;   // true if the concurrent post-verify draft for the next step hit
    bool     pre_verify_reject; // true if token 0 rejected (fast-reject cancel + gamma shrink)
    double   draft_ms;          // foreground draft latency for this step (0.0 on overlap hit)
    double   verify_ms;         // target verification latency for this step
} llama_pearl_step_result;

// Draft callback invoked by PEARL (strictly serialized: never called concurrently by two threads,
// but runs concurrently with `verify_fn` on the PEARL background worker thread).
//
// Parameters:
//   prefix_tokens : committed (or speculatively predicted) token prefix ending at anchor
//   n_prefix      : length of prefix_tokens (>= 1)
//   n_past        : starting position of the anchor token (output position of first draft is n_past + 1)
//   n_draft       : requested number of draft tokens to produce
//   out_tokens    : output buffer of size >= n_draft
//   out_probs     : if non-NULL (stochastic mode), write n_draft normalized probability rows of
//                   length n_vocab (`out_probs[i * n_vocab + v] = q_i(v)`). NULL in greedy mode.
//   cancel_token  : opaque cancellation token; poll via `llama_pearl_is_cancelled(cancel_token)`
//   user_data     : caller-supplied context pointer
//
// Returns number of tokens drafted in [0, n_draft], or < 0 on error.
typedef int32_t (*llama_pearl_draft_fn)(
        const llama_token * prefix_tokens,
        int32_t                  n_prefix,
        int32_t                  n_past,
        int32_t                  n_draft,
        llama_token       * out_tokens,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data);

// Target verification callback invoked on the caller thread while PEARL's background worker
// concurrently executes post-verify drafting for the predicted continuation.
//
// Parameters:
//   verify_tokens     : [anchor, d_0, ..., d_{n_draft-1}] of length n_verify = 1 + n_draft
//   n_verify          : number of tokens in verify_tokens
//   n_past            : position of verify_tokens[0] (anchor)
//   out_target_logits : output buffer of size n_verify * n_vocab (row i predicts token after verify_tokens[i])
//   user_data         : caller-supplied context pointer
//
// Returns true on success.
typedef bool (*llama_pearl_verify_fn)(
        const llama_token * verify_tokens,
        int32_t                  n_verify,
        int32_t                  n_past,
        float                  * out_target_logits,
        void                   * user_data);

// Optional commit / KV-rollback callback invoked after each verified step.
typedef bool (*llama_pearl_commit_fn)(
        const llama_token * emitted_tokens,
        int32_t                  n_emitted,
        int32_t                  n_accepted,
        int32_t                  n_drafted,
        int32_t                  n_past,
        void                   * user_data);

struct llama_pearl_engine;

LLAMA_API llama_pearl_config llama_pearl_config_default(int32_t n_vocab);

LLAMA_API bool llama_pearl_is_cancelled(const void * cancel_token);

LLAMA_API struct llama_pearl_engine * llama_pearl_create(
        const llama_pearl_config * cfg,
        llama_pearl_draft_fn       draft_fn,
        llama_pearl_verify_fn      verify_fn,
        llama_pearl_commit_fn      commit_fn,
        void                          * user_data);

LLAMA_API void llama_pearl_destroy(struct llama_pearl_engine * engine);

LLAMA_API void llama_pearl_reset(struct llama_pearl_engine * engine);

// Execute one PEARL verify+overlap step given current committed prefix `prefix[0..n_prefix-1]`
// (ending at the anchor token at position `n_past`). Writes `1 + n_accepted` emitted tokens
// into `out_emitted` (capacity >= gamma_max + 1).
LLAMA_API bool llama_pearl_step(
        struct llama_pearl_engine * engine,
        const llama_token         * prefix,
        int32_t                          n_prefix,
        int32_t                          n_past,
        llama_token               * out_emitted,
        int32_t                          out_capacity,
        llama_pearl_step_result   * out_result);

// Explicit async post-verify prefetch API (for external verify loops such as common/speculative.cpp).
LLAMA_API bool llama_pearl_prefetch_async(
        struct llama_pearl_engine * engine,
        const llama_token         * predicted_prefix,
        int32_t                          n_prefix,
        int32_t                          n_past,
        int32_t                          n_draft);

LLAMA_API void llama_pearl_cancel_prefetch(struct llama_pearl_engine * engine);

// Wait until any in-flight background prefetch finishes (without discarding a completed result).
LLAMA_API void llama_pearl_wait_prefetch(struct llama_pearl_engine * engine);

// Consume a prefetched draft matching `(expected_anchor, expected_n_past)`:
// validates `bg_out_tokens[0] == expected_anchor` (predicted bonus token matches actual target bonus)
// and copies continuation tokens `bg_out_tokens[1..]` into `out_tokens`.
// Returns number of tokens copied to `out_tokens` (0 on miss or cancel).
LLAMA_API int32_t llama_pearl_take_prefetch(
        struct llama_pearl_engine * engine,
        llama_token                 expected_anchor,
        int32_t                          expected_n_past,
        llama_token               * out_tokens,
        int32_t                          max_tokens);

// Manually feed acceptance feedback to the adaptive gamma controller (returns updated gamma).
LLAMA_API int32_t llama_pearl_observe_accept(
        struct llama_pearl_engine * engine,
        int32_t                          n_drafted,
        int32_t                          n_accepted);

LLAMA_API int32_t llama_pearl_get_gamma(const struct llama_pearl_engine * engine);

LLAMA_API void llama_pearl_get_stats(
        const struct llama_pearl_engine * engine,
        llama_pearl_stats               * out_stats);

// Exact lossless verification primitive:
//   - Greedy (temperature <= 0.0f): exact argmax match.
//   - Stochastic (temperature > 0.0f): speculative rejection sampling min(1, p_target(x)/p_draft(x))
//     with residual resampling norm(max(0, p_target - p_draft)).
//   - Optional post-verification of `post_verify_token` against target row `n_draft` when all
//     `n_draft` draft tokens are accepted (sets `*out_post_verify_hit`).
// Writes `1 + n_accepted` emitted tokens into `out_emitted` and returns `n_accepted` in [0, n_draft].
LLAMA_API int32_t llama_pearl_verify_exact(
        const float            * target_logits,
        int32_t                  n_vocab,
        const llama_token * draft_tokens,
        const float            * draft_probs,
        int32_t                  n_draft,
        float                    temperature,
        uint64_t               * rng_state,
        const llama_token * post_verify_token,
        const float            * post_verify_probs,
        bool                   * out_post_verify_hit,
        llama_token       * out_emitted);

// Helper: compute temperature-scaled softmax distribution and draw one sample.
LLAMA_API llama_token llama_pearl_softmax_sample(
        const float * logits,
        int32_t       n_vocab,
        float         temperature,
        uint64_t    * rng_state,
        float       * out_probs);

// =================================================================================================
// 2. P-EAGLE Single-Pass Parallel Block Drafter
// =================================================================================================

typedef struct llama_peagle_config {
    int32_t          n_vocab;             // vocabulary size (required > 0)
    int32_t          n_embd;              // hidden/query embedding width (0 if token-only)
    int32_t          block_size;          // parallel block size K (default: 8)
    llama_token mask_token;          // query/placeholder token id for slots 1..K-1
    bool             causal_block_mask;   // true: causal prefix + causal block; false: bidir block
    bool             use_markov_coupling; // true: add low-rank Markov bigram bias across block slots
    int32_t          markov_rank;         // Markov coupling rank R (0 if disabled)
    float            p_min;               // optional confidence floor (<= 0.0f disables cutoff)
    float            temperature;         // <= 0.0f: greedy; > 0.0f: stochastic sampling
    uint64_t         seed;                // PRNG seed for stochastic mode
} llama_peagle_config;

typedef struct llama_peagle_stats {
    uint64_t total_blocks;
    uint64_t total_forward_calls;
    uint64_t total_tokens_drafted;
    double   mean_block_len;
    double   total_draft_ms;
} llama_peagle_stats;

// Single-pass batched forward callback for P-EAGLE:
// Evaluates all `block_len` (K) slots in ONE batched forward pass.
//   block_tokens  : [block_len] input tokens ([anchor, donor_1/mask, ..., donor_{K-1}/mask])
//   block_queries : [block_len * n_embd] F32 query embeddings (anchor_hidden + pos_emb[j]), or NULL
//   attn_mask     : [block_len * (n_past + block_len)] F32 mask (0.0f visible, -INFINITY masked)
//   n_past        : committed prefix length
//   block_len     : K
//   out_logits    : [block_len * n_vocab] F32 base logits for all K slots
typedef bool (*llama_peagle_forward_block_fn)(
        const llama_token * block_tokens,
        const float            * block_queries,
        const float            * attn_mask,
        int32_t                  n_past,
        int32_t                  block_len,
        float                  * out_logits,
        void                   * user_data);

struct llama_peagle_drafter;

LLAMA_API llama_peagle_config llama_peagle_config_default(
        int32_t n_vocab,
        int32_t n_embd,
        int32_t block_size);

LLAMA_API struct llama_peagle_drafter * llama_peagle_create(
        const llama_peagle_config     * cfg,
        llama_peagle_forward_block_fn   forward_fn,
        void                               * user_data);

LLAMA_API void llama_peagle_destroy(struct llama_peagle_drafter * drafter);

LLAMA_API void llama_peagle_reset(struct llama_peagle_drafter * drafter);

// Attach learned or donor position query embeddings [n_positions * n_embd] F32.
LLAMA_API bool llama_peagle_set_pos_embeddings(
        struct llama_peagle_drafter * drafter,
        const float                      * pos_emb,
        int32_t                            n_positions,
        int32_t                            n_embd);

// Attach optional rank-R Markov bigram coupling weights:
//   w1 : [n_vocab * markov_rank] F32 (row prev_tok = w1 + prev_tok * R)
//   w2 : [n_vocab * markov_rank] F32 (row v = w2 + v * R; bias[v] = dot(w1[prev_tok], w2[v]))
LLAMA_API bool llama_peagle_set_markov_weights(
        struct llama_peagle_drafter * drafter,
        const float                      * w1,
        const float                      * w2,
        int32_t                            n_vocab,
        int32_t                            markov_rank);

// Draft up to `n_draft` (<= block_size) tokens in ONE batched forward callback invocation.
LLAMA_API int32_t llama_peagle_draft_block(
        struct llama_peagle_drafter * drafter,
        llama_token                   anchor_token,
        const float                      * anchor_hidden,
        const llama_token           * donor_tokens,
        int32_t                            n_past,
        int32_t                            n_draft,
        llama_token                 * out_tokens,
        float                            * out_probs,
        float                            * out_top_probs);

// PEARL draft callback adapter: pass `llama_peagle_drafter *` as `user_data` (or wrapped in
// `llama_peagle_pearl_bridge`) to run P-EAGLE single-pass drafting inside PEARL async overlap.
LLAMA_API int32_t llama_peagle_pearl_draft_adapter(
        const llama_token * prefix_tokens,
        int32_t                  n_prefix,
        int32_t                  n_past,
        int32_t                  n_draft,
        llama_token       * out_tokens,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data);

LLAMA_API void llama_peagle_get_stats(
        const struct llama_peagle_drafter * drafter,
        llama_peagle_stats                * out_stats);

// =================================================================================================
// 3. ZAYA1.5 True Single-Forward Masked Verification Layout & Fast Top-1 Selection
// =================================================================================================

typedef struct llama_zaya_sf_layout {
    int32_t          n_draft;      // fixed draft capacity D
    int32_t          n_verify;     // 1 + D (causal verify rows: [id_last, d_0 .. d_{D-1}])
    int32_t          n_mask;       // M (bidirectional MASK canvas rows: [MASK_0 .. MASK_{M-1}])
    int32_t          total_tokens; // V + M (strictly constant so CUDA/HIP graphs stay enabled)
    llama_token mask_token;   // ZAYA diffusion mask token ID
    llama_pos   pos_verify_0; // starting KV position of verify rows (= n_past)
    llama_pos   pos_mask_0;   // starting KV position of ephemeral MASK rows (= n_past + n_verify)
} llama_zaya_sf_layout;

LLAMA_API llama_zaya_sf_layout llama_zaya_sf_plan(
        int32_t          n_draft,
        int32_t          block_size,
        llama_token mask_token,
        llama_pos   n_past);

// Build the fixed-size [id_last, draft_0..draft_{D-1}, MASK_0..MASK_{M-1}] batch.
// Pads missing drafts (when n_draft_actual < layout->n_draft) with mask_token so total_tokens is constant.
// Returns layout->total_tokens on success, 0 on error.
LLAMA_API int32_t llama_zaya_sf_build_batch(
        const llama_zaya_sf_layout * layout,
        llama_token                  id_last,
        const llama_token          * draft_tokens,
        int32_t                           n_draft_actual,
        llama_token                * out_tokens,
        llama_pos                  * out_positions,
        int8_t                          * out_logits_mask);

// Compute the exact MASK canvas hidden-state row slice `[out_row_start, out_row_start + out_n_avail)`
// after accepting `n_accepted` drafts (+1 bonus token) out of `layout->n_verify` verify rows.
LLAMA_API bool llama_zaya_sf_hidden_range(
        const llama_zaya_sf_layout * layout,
        int32_t                           n_accepted,
        int32_t                         * out_row_start,
        int32_t                         * out_n_avail);

// Extract `[n_avail * n_embd]` masked hidden states from `all_hidden` (`[total_tokens * n_embd]`)
// into `out_hidden` for the next draft block without a second backbone forward pass.
// Returns `n_avail` (0 on invalid input).
LLAMA_API int32_t llama_zaya_sf_extract_hidden(
        const llama_zaya_sf_layout * layout,
        const float                     * all_hidden,
        int32_t                           n_embd,
        int32_t                           n_accepted,
        float                           * out_hidden);

// Fast top-1 selection avoiding 262K CPU std::exp() loops:
//   - p_min <= 0.0f: pure argmax (0 exp() calls).
//   - p_min >  0.0f: thresholded early-exit softmax top-1 probability check.
// Returns true iff the top-1 token satisfies p_top >= p_min (always true when p_min <= 0.0f).
LLAMA_API bool llama_zaya_fast_top1(
        const float      * logits,
        int32_t            n_vocab,
        float              p_min,
        llama_token * out_token,
        float            * out_prob,
        uint64_t         * out_exp_calls);

// =================================================================================================
// 4. SD-HC + Mirror-SD Asynchronous Heterogeneous Draft-Verify Pipeline
// =================================================================================================
//
// References:
//   - SD-HC (May 2026): Heterogeneous-core speculative decoding overlapping GPU target verification
//     (e.g., Strix Halo 40-CU RDNA3.5 KILN) with an async CPU AVX-512 / XDNA2 NPU / async-GPU
//     draft lane via double-buffered lock-free handoff and O(1) surgical KV rollback.
//   - Mirror-SD (Apple 2025/2026): Dual-branch speculative lookahead pre-drafting BOTH the primary
//     continuation (assuming step N accepts) AND the fallback continuation at the most uncertain
//     draft position `pos_uncertain` using its top-2 alternative token.

typedef enum llama_sdhc_lane {
    LLAMA_SDHC_LANE_CPU_AVX512 = 0, // Zen 5 AVX-512 CPU background draft lane
    LLAMA_SDHC_LANE_XDNA_NPU   = 1, // Ryzen AI XDNA2 NPU background draft lane
    LLAMA_SDHC_LANE_GPU_ASYNC  = 2, // Async GPU compute queue background draft lane
} llama_sdhc_lane;

typedef struct llama_sdhc_config {
    int32_t              n_vocab;              // vocabulary size (required > 0)
    llama_sdhc_lane lane;                 // heterogeneous draft execution lane (default: CPU_AVX512)
    bool                 enable_mirror_branch; // true: pre-draft Mirror-SD top-2 fallback at pos_uncertain
    bool                 enable_async_overlap; // true: double-buffered async draft-verify overlap
    int32_t              draft_block_size;     // draft block length K per step (default: 8)
    int32_t              max_rollback_depth;   // O(1) KV snapshot ring capacity (default: 64)
    int32_t              cpu_pin_threads;      // worker CPU affinity pin width (0 = unpinned, default: 4)
    float                temperature;          // <= 0.0f: exact greedy; > 0.0f: lossless rejection sampling
    uint64_t             seed;                 // PRNG seed for stochastic verification (default: 42)
} llama_sdhc_config;

// O(1) surgical KV-cache snapshot: tracks exact committed/speculative KV positions and generation.
typedef struct llama_sdhc_kv_snapshot {
    int32_t  n_past;        // committed prefix KV length
    int32_t  draft_kv_pos;  // draft lane KV end position (including speculative lookahead)
    int32_t  target_kv_pos; // target lane KV end position (after verify batch)
    uint64_t seq_gen;       // monotonic sequence/branch generation counter
} llama_sdhc_kv_snapshot;

// Exact O(1) rollback delta emitted without reallocating or scanning KV caches.
typedef struct llama_sdhc_kv_rollback {
    int32_t  new_n_past;       // exact post-step committed KV length
    int32_t  cells_to_drop;    // exact target KV cells to drop: max(0, target_kv_pos - new_n_past)
    int32_t  draft_cells_drop; // exact draft KV cells to drop: max(0, draft_kv_pos - new_n_past)
    uint64_t seq_gen;          // new monotonic generation after commit/rollback
    bool     rolled_back;      // true iff cells_to_drop > 0 || draft_cells_drop > 0
} llama_sdhc_kv_rollback;

typedef struct llama_sdhc_stats {
    uint64_t total_steps;
    uint64_t total_drafted;
    uint64_t total_accepted;
    uint64_t total_emitted;
    uint64_t overlap_hits;          // total async overlap hits (primary_overlap_hits + mirror_branch_hits)
    uint64_t primary_overlap_hits;  // primary speculative continuation hits
    uint64_t mirror_branch_hits;    // Mirror-SD top-2 fallback branch hits
    uint64_t overlap_misses;        // steps where async draft missed and required foreground draft
    uint64_t kv_rollbacks;          // number of non-zero surgical KV rollbacks performed
    uint64_t kv_cells_dropped;      // cumulative target KV cells dropped in O(1)
    double   mean_accept_len;       // mean accepted draft tokens per step
    double   draft_wait_ms;         // time GPU main thread actually stalled waiting on draft
    double   draft_hidden_ms;       // draft latency 100% hidden behind GPU target verify
    double   total_draft_ms;        // total draft compute time (foreground + background)
    double   total_verify_ms;       // total GPU target verify time
    double   total_wall_ms;         // cumulative wall-clock step time
    double   hidden_latency_ratio;  // draft_hidden_ms / (draft_hidden_ms + draft_wait_ms)
    double   effective_tok_per_sec; // total_emitted / (total_wall_ms / 1000.0)
} llama_sdhc_stats;

typedef struct llama_sdhc_step_result {
    int32_t                     n_drafted;          // number of draft tokens verified in this step
    int32_t                     n_accepted;         // number of draft tokens accepted in [0, n_drafted]
    int32_t                     n_emitted;          // total emitted tokens (1 + n_accepted)
    int32_t                     pos_uncertain;      // most uncertain draft position chosen for Mirror-SD (-1 if none)
    llama_token            mirror_alt_token;   // top-2 alternative token pre-drafted by Mirror-SD (-1 if none)
    bool                        used_overlap;       // true if this step's draft came from async overlap
    bool                        used_mirror_branch; // true if this step's draft came from Mirror-SD fallback
    bool                        primary_hit;        // true if step N's async primary branch hit for step N+1
    bool                        mirror_hit;         // true if step N's async Mirror-SD branch hit for step N+1
    double                      draft_wait_ms;      // GPU stall waiting on draft for this step
    double                      draft_hidden_ms;    // draft time hidden behind GPU verify for this step
    double                      verify_ms;          // target verify latency for this step
    double                      step_wall_ms;       // total wall-clock time for this step
    llama_sdhc_kv_rollback kv_rollback;        // exact O(1) KV-cache rollback delta for this step
} llama_sdhc_step_result;

// Heterogeneous draft callback invoked on the configured SD-HC lane (strictly serialized across
// draft calls, running concurrently with `verify_fn` on the main GPU thread).
//
// Parameters:
//   prefix_tokens    : committed or speculative token prefix ending at anchor
//   n_prefix         : length of prefix_tokens (>= 1)
//   n_past           : KV position of anchor token (first output draft predicts position n_past + 1)
//   n_draft          : number of draft tokens requested
//   lane             : heterogeneous execution lane from config
//   is_mirror_branch : false for primary speculative continuation, true for Mirror-SD fallback branch
//   out_tokens       : [n_draft] top-1 drafted tokens
//   out_alt_tokens   : optional [n_draft] top-2 alternative tokens for Mirror-SD (pre-filled with -1)
//   out_confidences  : optional [n_draft] top-1 confidence/probability in [0, 1] (pre-filled with 1.0f)
//   out_probs        : optional [n_draft * n_vocab] normalized probabilities (stochastic mode; NULL if greedy)
//   cancel_token     : opaque cancellation token (poll with `llama_pearl_is_cancelled(cancel_token)`)
//   user_data        : caller-supplied context pointer
//
// Returns number of tokens drafted in [0, n_draft], or < 0 on error.
typedef int32_t (*llama_sdhc_draft_fn)(
        const llama_token * prefix_tokens,
        int32_t                  n_prefix,
        int32_t                  n_past,
        int32_t                  n_draft,
        llama_sdhc_lane     lane,
        bool                     is_mirror_branch,
        llama_token       * out_tokens,
        llama_token       * out_alt_tokens,
        float                  * out_confidences,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data);

// Target verification callback executed on the main GPU thread while the background draft lane
// concurrently prepares step N+1 (primary + Mirror-SD fallback).
typedef bool (*llama_sdhc_verify_fn)(
        const llama_token * verify_tokens,
        int32_t                  n_verify,
        int32_t                  n_past,
        float                  * out_target_logits,
        void                   * user_data);

// Optional commit + O(1) surgical KV-rollback callback invoked after each verified step.
typedef bool (*llama_sdhc_commit_fn)(
        const llama_token            * emitted_tokens,
        int32_t                             n_emitted,
        int32_t                             n_accepted,
        int32_t                             n_drafted,
        const llama_sdhc_kv_rollback * kv_rollback,
        void                              * user_data);

struct llama_sdhc_pipeline;

LLAMA_API llama_sdhc_config llama_sdhc_config_default(int32_t n_vocab);

LLAMA_API const char * llama_sdhc_lane_name(llama_sdhc_lane lane);

LLAMA_API struct llama_sdhc_pipeline * llama_sdhc_create(
        const llama_sdhc_config * cfg,
        llama_sdhc_draft_fn       draft_fn,
        llama_sdhc_verify_fn      verify_fn,
        llama_sdhc_commit_fn      commit_fn,
        void                         * user_data);

LLAMA_API void llama_sdhc_destroy(struct llama_sdhc_pipeline * pipe);

LLAMA_API void llama_sdhc_reset(struct llama_sdhc_pipeline * pipe);

// Execute one SD-HC + Mirror-SD async verify/draft overlapped step.
LLAMA_API bool llama_sdhc_step(
        struct llama_sdhc_pipeline * pipe,
        const llama_token          * prefix,
        int32_t                           n_prefix,
        int32_t                           n_past,
        llama_token                * out_emitted,
        int32_t                           out_capacity,
        llama_sdhc_step_result     * out_result);

LLAMA_API void llama_sdhc_get_stats(
        const struct llama_sdhc_pipeline * pipe,
        llama_sdhc_stats                 * out_stats);

// O(1) KV-cache snapshot inspection and surgical rollback delta computation.
LLAMA_API bool llama_sdhc_kv_get_snapshot(
        const struct llama_sdhc_pipeline * pipe,
        llama_sdhc_kv_snapshot           * out_snap);

LLAMA_API bool llama_sdhc_kv_compute_rollback(
        const llama_sdhc_kv_snapshot * snap,
        int32_t                             new_n_past,
        llama_sdhc_kv_rollback       * out_rb);

// O(1) ring-buffer lookup & surgical rollback to a historical sequence generation within max_rollback_depth.
LLAMA_API bool llama_sdhc_kv_rollback_to_gen(
        struct llama_sdhc_pipeline * pipe,
        uint64_t                          target_seq_gen,
        llama_sdhc_kv_rollback     * out_rb);

#ifdef __cplusplus
} // extern "C"

#include <algorithm>
#include <functional>
#include <memory>
#include <vector>

namespace newt {

// Thin RAII C++ wrapper around llama_pearl_engine.
class PearlEngine {
public:
    using DraftCallback = std::function<int32_t(
            const std::vector<llama_token> & prefix,
            int32_t                               n_past,
            int32_t                               n_draft,
            std::vector<llama_token> &       out_tokens,
            std::vector<float> *                  out_probs,
            const void *                          cancel_token)>;

    using VerifyCallback = std::function<bool(
            const std::vector<llama_token> & verify_tokens,
            int32_t                               n_past,
            std::vector<float> &                  out_target_logits)>;

    using CommitCallback = std::function<bool(
            const std::vector<llama_token> & emitted,
            int32_t                               n_accepted,
            int32_t                               n_drafted,
            int32_t                               n_past)>;

    PearlEngine(
            const llama_pearl_config & cfg,
            DraftCallback                   draft_cb,
            VerifyCallback                  verify_cb,
            CommitCallback                  commit_cb = {})
        : n_vocab_(cfg.n_vocab)
        , draft_cb_(std::move(draft_cb))
        , verify_cb_(std::move(verify_cb))
        , commit_cb_(std::move(commit_cb)) {
        engine_ = llama_pearl_create(
                &cfg,
                &PearlEngine::c_draft_trampoline,
                &PearlEngine::c_verify_trampoline,
                commit_cb_ ? &PearlEngine::c_commit_trampoline : nullptr,
                this);
    }

    ~PearlEngine() {
        if (engine_) {
            llama_pearl_destroy(engine_);
            engine_ = nullptr;
        }
    }

    PearlEngine(const PearlEngine &) = delete;
    PearlEngine & operator=(const PearlEngine &) = delete;

    bool valid() const { return engine_ != nullptr; }

    void reset() {
        if (engine_) {
            llama_pearl_reset(engine_);
        }
    }

    bool step(
            const std::vector<llama_token> & prefix,
            int32_t                               n_past,
            std::vector<llama_token> &       out_emitted,
            llama_pearl_step_result *        out_result = nullptr) {
        if (!engine_ || prefix.empty()) {
            return false;
        }
        llama_pearl_stats st{};
        llama_pearl_get_stats(engine_, &st);
        const int32_t cap = std::max<int32_t>(32, st.current_gamma + 4);
        out_emitted.resize((size_t) cap);
        llama_pearl_step_result local_res{};
        const bool ok = llama_pearl_step(
                engine_,
                prefix.data(),
                (int32_t) prefix.size(),
                n_past,
                out_emitted.data(),
                cap,
                &local_res);
        if (!ok) {
            out_emitted.clear();
            return false;
        }
        out_emitted.resize((size_t) local_res.n_emitted);
        if (out_result) {
            *out_result = local_res;
        }
        return true;
    }

    void cancel_prefetch() {
        if (engine_) {
            llama_pearl_cancel_prefetch(engine_);
        }
    }

    int32_t current_gamma() const {
        return engine_ ? llama_pearl_get_gamma(engine_) : 0;
    }

    llama_pearl_stats stats() const {
        llama_pearl_stats s{};
        if (engine_) {
            llama_pearl_get_stats(engine_, &s);
        }
        return s;
    }

    llama_pearl_engine * raw() const { return engine_; }

private:
    static int32_t c_draft_trampoline(
            const llama_token * prefix_tokens,
            int32_t                  n_prefix,
            int32_t                  n_past,
            int32_t                  n_draft,
            llama_token       * out_tokens,
            float                  * out_probs,
            const void             * cancel_token,
            void                   * user_data) {
        auto * self = static_cast<PearlEngine *>(user_data);
        if (!self || !self->draft_cb_) {
            return -1;
        }
        std::vector<llama_token> pref(prefix_tokens, prefix_tokens + n_prefix);
        std::vector<llama_token> toks;
        std::vector<float> probs;
        std::vector<float> * probs_ptr = out_probs ? &probs : nullptr;
        const int32_t k = self->draft_cb_(pref, n_past, n_draft, toks, probs_ptr, cancel_token);
        if (k < 0) {
            return k;
        }
        const int32_t eff = (k < (int32_t) toks.size()) ? k : (int32_t) toks.size();
        const int32_t clamped = (eff < n_draft) ? eff : n_draft;
        if (out_probs && clamped > 0) {
            const size_t n_floats = (size_t) clamped * (size_t) self->n_vocab_;
            if (!probs_ptr || probs.size() < n_floats) {
                return -1;
            }
            for (size_t i = 0; i < n_floats; ++i) {
                out_probs[i] = probs[i];
            }
        }
        for (int32_t i = 0; i < clamped; ++i) {
            out_tokens[i] = toks[(size_t) i];
        }
        return clamped;
    }

    static bool c_verify_trampoline(
            const llama_token * verify_tokens,
            int32_t                  n_verify,
            int32_t                  n_past,
            float                  * out_target_logits,
            void                   * user_data) {
        auto * self = static_cast<PearlEngine *>(user_data);
        if (!self || !self->verify_cb_) {
            return false;
        }
        std::vector<llama_token> vtoks(verify_tokens, verify_tokens + n_verify);
        std::vector<float> logits((size_t) n_verify * (size_t) self->n_vocab_, 0.0f);
        if (!self->verify_cb_(vtoks, n_past, logits)) {
            return false;
        }
        const size_t n_floats = (size_t) n_verify * (size_t) self->n_vocab_;
        if (logits.size() < n_floats) {
            return false;
        }
        for (size_t i = 0; i < n_floats; ++i) {
            out_target_logits[i] = logits[i];
        }
        return true;
    }

    static bool c_commit_trampoline(
            const llama_token * emitted_tokens,
            int32_t                  n_emitted,
            int32_t                  n_accepted,
            int32_t                  n_drafted,
            int32_t                  n_past,
            void                   * user_data) {
        auto * self = static_cast<PearlEngine *>(user_data);
        if (!self || !self->commit_cb_) {
            return true;
        }
        std::vector<llama_token> em(emitted_tokens, emitted_tokens + n_emitted);
        return self->commit_cb_(em, n_accepted, n_drafted, n_past);
    }

    int32_t                   n_vocab_ = 0;
    DraftCallback             draft_cb_;
    VerifyCallback            verify_cb_;
    CommitCallback            commit_cb_;
    llama_pearl_engine * engine_  = nullptr;
};

// Thin RAII C++ wrapper around llama_sdhc_pipeline.
class SdhcPipeline {
public:
    using DraftCallback = std::function<int32_t(
            const std::vector<llama_token> & prefix,
            int32_t                               n_past,
            int32_t                               n_draft,
            llama_sdhc_lane                  lane,
            bool                                  is_mirror_branch,
            std::vector<llama_token> &       out_tokens,
            std::vector<llama_token> &       out_alt_tokens,
            std::vector<float> &                  out_confidences,
            std::vector<float> *                  out_probs,
            const void *                          cancel_token)>;

    using VerifyCallback = std::function<bool(
            const std::vector<llama_token> & verify_tokens,
            int32_t                               n_past,
            std::vector<float> &                  out_target_logits)>;

    using CommitCallback = std::function<bool(
            const std::vector<llama_token> & emitted,
            int32_t                               n_accepted,
            int32_t                               n_drafted,
            const llama_sdhc_kv_rollback &   kv_rollback)>;

    SdhcPipeline(
            const llama_sdhc_config & cfg,
            DraftCallback                  draft_cb,
            VerifyCallback                 verify_cb,
            CommitCallback                 commit_cb = {})
        : n_vocab_(cfg.n_vocab)
        , draft_block_size_(cfg.draft_block_size > 0 ? cfg.draft_block_size : 8)
        , draft_cb_(std::move(draft_cb))
        , verify_cb_(std::move(verify_cb))
        , commit_cb_(std::move(commit_cb)) {
        pipe_ = llama_sdhc_create(
                &cfg,
                &SdhcPipeline::c_draft_trampoline,
                &SdhcPipeline::c_verify_trampoline,
                commit_cb_ ? &SdhcPipeline::c_commit_trampoline : nullptr,
                this);
    }

    ~SdhcPipeline() {
        if (pipe_) {
            llama_sdhc_destroy(pipe_);
            pipe_ = nullptr;
        }
    }

    SdhcPipeline(const SdhcPipeline &) = delete;
    SdhcPipeline & operator=(const SdhcPipeline &) = delete;

    bool valid() const { return pipe_ != nullptr; }

    void reset() {
        if (pipe_) {
            llama_sdhc_reset(pipe_);
        }
    }

    bool step(
            const std::vector<llama_token> & prefix,
            int32_t                               n_past,
            std::vector<llama_token> &       out_emitted,
            llama_sdhc_step_result *         out_result = nullptr) {
        if (!pipe_ || prefix.empty()) {
            return false;
        }
        const int32_t cap = std::max<int32_t>(32, draft_block_size_ + 4);
        out_emitted.resize((size_t) cap);
        llama_sdhc_step_result local_res{};
        const bool ok = llama_sdhc_step(
                pipe_,
                prefix.data(),
                (int32_t) prefix.size(),
                n_past,
                out_emitted.data(),
                cap,
                &local_res);
        if (!ok) {
            out_emitted.clear();
            return false;
        }
        out_emitted.resize((size_t) local_res.n_emitted);
        if (out_result) {
            *out_result = local_res;
        }
        return true;
    }

    llama_sdhc_stats stats() const {
        llama_sdhc_stats s{};
        if (pipe_) {
            llama_sdhc_get_stats(pipe_, &s);
        }
        return s;
    }

    bool kv_snapshot(llama_sdhc_kv_snapshot & out_snap) const {
        return pipe_ && llama_sdhc_kv_get_snapshot(pipe_, &out_snap);
    }

    bool kv_rollback_to_gen(uint64_t target_seq_gen, llama_sdhc_kv_rollback & out_rb) {
        return pipe_ && llama_sdhc_kv_rollback_to_gen(pipe_, target_seq_gen, &out_rb);
    }

    llama_sdhc_pipeline * raw() const { return pipe_; }

private:
    static int32_t c_draft_trampoline(
            const llama_token * prefix_tokens,
            int32_t                  n_prefix,
            int32_t                  n_past,
            int32_t                  n_draft,
            llama_sdhc_lane     lane,
            bool                     is_mirror_branch,
            llama_token       * out_tokens,
            llama_token       * out_alt_tokens,
            float                  * out_confidences,
            float                  * out_probs,
            const void             * cancel_token,
            void                   * user_data) {
        auto * self = static_cast<SdhcPipeline *>(user_data);
        if (!self || !self->draft_cb_) {
            return -1;
        }
        std::vector<llama_token> pref(prefix_tokens, prefix_tokens + n_prefix);
        std::vector<llama_token> toks;
        std::vector<llama_token> alts((size_t) n_draft, (llama_token) -1);
        std::vector<float>            confs((size_t) n_draft, 1.0f);
        std::vector<float>            probs;
        std::vector<float> *          probs_ptr = out_probs ? &probs : nullptr;
        const int32_t k = self->draft_cb_(
                pref, n_past, n_draft, lane, is_mirror_branch,
                toks, alts, confs, probs_ptr, cancel_token);
        if (k < 0) {
            return k;
        }
        const int32_t eff     = std::min<int32_t>(k, (int32_t) toks.size());
        const int32_t clamped = std::min<int32_t>(eff, n_draft);
        if (out_probs && clamped > 0) {
            const size_t n_floats = (size_t) clamped * (size_t) self->n_vocab_;
            if (!probs_ptr || probs.size() < n_floats) {
                return -1;
            }
            for (size_t i = 0; i < n_floats; ++i) {
                out_probs[i] = probs[i];
            }
        }
        for (int32_t i = 0; i < clamped; ++i) {
            out_tokens[i] = toks[(size_t) i];
            if (out_alt_tokens && (size_t) i < alts.size()) {
                out_alt_tokens[i] = alts[(size_t) i];
            }
            if (out_confidences && (size_t) i < confs.size()) {
                out_confidences[i] = confs[(size_t) i];
            }
        }
        return clamped;
    }

    static bool c_verify_trampoline(
            const llama_token * verify_tokens,
            int32_t                  n_verify,
            int32_t                  n_past,
            float                  * out_target_logits,
            void                   * user_data) {
        auto * self = static_cast<SdhcPipeline *>(user_data);
        if (!self || !self->verify_cb_) {
            return false;
        }
        std::vector<llama_token> vtoks(verify_tokens, verify_tokens + n_verify);
        std::vector<float> logits((size_t) n_verify * (size_t) self->n_vocab_, 0.0f);
        if (!self->verify_cb_(vtoks, n_past, logits)) {
            return false;
        }
        const size_t n_floats = (size_t) n_verify * (size_t) self->n_vocab_;
        if (logits.size() < n_floats) {
            return false;
        }
        for (size_t i = 0; i < n_floats; ++i) {
            out_target_logits[i] = logits[i];
        }
        return true;
    }

    static bool c_commit_trampoline(
            const llama_token            * emitted_tokens,
            int32_t                             n_emitted,
            int32_t                             n_accepted,
            int32_t                             n_drafted,
            const llama_sdhc_kv_rollback * kv_rollback,
            void                              * user_data) {
        auto * self = static_cast<SdhcPipeline *>(user_data);
        if (!self || !self->commit_cb_ || !kv_rollback) {
            return true;
        }
        std::vector<llama_token> em(emitted_tokens, emitted_tokens + n_emitted);
        return self->commit_cb_(em, n_accepted, n_drafted, *kv_rollback);
    }

    int32_t                    n_vocab_          = 0;
    int32_t                    draft_block_size_ = 8;
    DraftCallback              draft_cb_;
    VerifyCallback             verify_cb_;
    CommitCallback             commit_cb_;
    llama_sdhc_pipeline * pipe_             = nullptr;
};

} // namespace newt
#endif // __cplusplus
