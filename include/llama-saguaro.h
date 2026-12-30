#pragma once

// ============================================================================
// Saguaro: Async Speculative Speculative Decoding (arXiv:2603.03251)
//
// Overlaps next-step speculative drafting with target verification by
// pre-speculating a bounded geometric fan-out of draft trees across the top-B
// most likely verification outcomes `(prefix_hash, verified_len, accepted_last_token)`.
//
// Features:
//   - Striped low-contention bounded LRU speculation cache (strict memory cap)
//   - Asynchronous pre-speculation worker with atomic generation cancellation
//   - Backend-adaptive overlap policy:
//       * BLACKWELL_DUAL_STREAM : concurrent non-blocking GPU stream (sm_120, gfx942)
//       * UNIFIED_BW_GUARDED    : CPU/NPU-cooperative paced async worker avoiding
//                                 LPDDR5X contention during target verify
//                                 (Strix Halo gfx1151, DGX Spark sm_121, Apple M5)
//       * SYNC_ONLY             : deterministic synchronous fallback
//   - 100% lossless: cache misses cleanly fall back to normal drafting; target
//     verification acceptance semantics are never altered.
// ============================================================================

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LLAMA_SAGUARO_MAX_TREE_NODES 64
#define LLAMA_SAGUARO_MAX_BRANCHES   16

enum llama_saguaro_overlap_mode {
    LLAMA_SAGUARO_OVERLAP_AUTO                  = 0,
    LLAMA_SAGUARO_OVERLAP_BLACKWELL_DUAL_STREAM = 1,
    LLAMA_SAGUARO_OVERLAP_UNIFIED_BW_GUARDED    = 2,
    LLAMA_SAGUARO_OVERLAP_SYNC_ONLY             = 3,
};

typedef struct llama_saguaro_config {
    enum llama_saguaro_overlap_mode overlap_mode;
    int32_t  fanout_branches;   // Top-B likely verification outcomes to pre-speculate (default: 4)
    int32_t  max_draft_depth;   // Draft depth D_0 for top-1 outcome (default: 8)
    float    fanout_decay;      // Geometric depth decay in (0, 1] per rank b (default: 0.72f)
    uint32_t max_cache_entries; // Hard upper bound on cached entries (LRU eviction, default: 256)
    int32_t  max_tree_nodes;    // Hard upper bound on nodes per cached tree (default: 32)
    uint32_t bw_guard_yield_us; // Pacing yield (us) in UNIFIED_BW_GUARDED mode (default: 25)
    bool     enable_circuit_breaker; // Auto-throttle fanout when rolling hit rate < 15% (default: true)
    float    min_hit_rate_threshold; // Rolling hit-rate floor over 16 steps (default: 0.15f)
} llama_saguaro_config;

typedef struct llama_saguaro_candidate_alt {
    int32_t          verified_len; // Number of draft tokens accepted before this token in [0..n_draft]
    llama_token token;        // Likely bonus / correction token emitted by target
    float            prob;         // Prior likelihood weight in [0, 1]
} llama_saguaro_candidate_alt;

typedef struct llama_saguaro_tree {
    int32_t          n_nodes;                                      // Total nodes including root=0
    llama_token tokens[LLAMA_SAGUARO_MAX_TREE_NODES];    // tokens[0] = accepted_last_token
    int32_t          parents[LLAMA_SAGUARO_MAX_TREE_NODES];   // parents[0] = -1, 0 <= parents[u] < u
    int32_t          depths[LLAMA_SAGUARO_MAX_TREE_NODES];    // depths[0] = 0
    float            probs[LLAMA_SAGUARO_MAX_TREE_NODES];     // per-node conditional prob
    int32_t          verified_len;                                 // Outcome key: verified_len
    llama_token accepted_last_token;                          // Outcome key: accepted_last_token
    uint64_t         prefix_hash;                                  // Outcome key: prefix_hash
} llama_saguaro_tree;

typedef struct llama_saguaro_stats {
    uint64_t lookups;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t host_fallbacks;
    uint64_t prefetch_submitted;
    uint64_t prefetch_completed;
    uint64_t prefetch_cancelled;
    uint64_t outcomes_populated;
    uint64_t cache_evictions;
    uint32_t active_cache_entries;
    uint32_t max_cache_entries;
    double   accept_rate_ema;
    enum llama_saguaro_overlap_mode resolved_mode;
    uint64_t circuit_breaker_trips;
    uint64_t prefetch_throttled;
    double   rolling_hit_rate;
    int32_t  effective_fanout_branches;
    bool     circuit_breaker_open;
} llama_saguaro_stats;

typedef struct llama_dspark_mega_cache_stats {
    uint64_t weight_uploads;
    uint64_t weight_cache_hits;
    uint64_t weight_cache_invalidations;
    uint32_t resident_slots;
} llama_dspark_mega_cache_stats;

// Async draft callback invoked on the Saguaro worker thread (serialized per engine).
// Callers must ensure `user_data` remains valid until `llama_saguaro_destroy` completes and is
// synchronized against concurrent target-thread access.
// Produces up to `max_depth` continuation tokens starting after `prefix[0..n_prefix-1]`.
// Returns number of tokens written in [0, max_depth], or < 0 on error/cancellation.
typedef int32_t (*llama_saguaro_draft_fn)(
        const llama_token * prefix,
        int32_t                  n_prefix,
        int32_t                  max_depth,
        llama_token       * out_tokens,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data);

struct llama_saguaro_engine;

LLAMA_API llama_saguaro_config llama_saguaro_config_default(void);

LLAMA_API enum llama_saguaro_overlap_mode llama_saguaro_resolve_overlap_mode(
        enum llama_saguaro_overlap_mode requested);

LLAMA_API const char * llama_saguaro_overlap_mode_name(
        enum llama_saguaro_overlap_mode mode);

// Deterministic 64-bit window prefix hash over the trailing 64 token IDs seeded with n_tokens.
LLAMA_API uint64_t llama_saguaro_hash_prefix(
        const llama_token * tokens,
        size_t                   n_tokens);

// Bounded window prefix hash identical to llama_saguaro_hash_prefix(full, total_len),
// computed from only the trailing `n_tail` tokens (up to 64) and logical `total_len`.
LLAMA_API uint64_t llama_saguaro_hash_prefix_window(
        const llama_token * tail_tokens,
        size_t                   n_tail,
        size_t                   total_len);

// Anchor-position + horizon key hash combining (anchor_pos, suffix_hash, draft_step_horizon).
LLAMA_API uint64_t llama_saguaro_hash_anchor_outcome(
        int64_t                  anchor_pos,
        const llama_token * tail_tokens,
        size_t                   n_tail,
        int32_t                  draft_step_horizon);

LLAMA_API struct llama_saguaro_engine * llama_saguaro_create(
        const llama_saguaro_config * cfg,
        llama_saguaro_draft_fn       draft_fn,
        void                            * user_data);

LLAMA_API void llama_saguaro_destroy(struct llama_saguaro_engine * engine);

LLAMA_API bool llama_saguaro_is_cancelled(const void * cancel_token);

LLAMA_API void llama_saguaro_reset(struct llama_saguaro_engine * engine);

// Direct bounded cache insertion (used internally by worker and for deterministic seeding).
LLAMA_API bool llama_saguaro_put(
        struct llama_saguaro_engine * engine,
        uint64_t                           prefix_hash,
        int32_t                            verified_len,
        llama_token                   accepted_last_token,
        const llama_saguaro_tree    * tree);

// Low-contention O(1) lookup by `(prefix_hash, verified_len, accepted_last_token)`.
// Returns true on cache hit and fills `out_tree`; returns false on miss and increments
// miss/fallback telemetry cleanly.
LLAMA_API bool llama_saguaro_lookup(
        struct llama_saguaro_engine * engine,
        uint64_t                           prefix_hash,
        int32_t                            verified_len,
        llama_token                   accepted_last_token,
        llama_saguaro_tree          * out_tree);

// Lookup by full post-verification prefix hash (`hash(prompt_{T+1})`, keyed by `hash(work_prefix)`),
// with optional fallback to pre-verification `(pre_prefix_hash, verified_len, accepted_last_token)`
// in a single atomic lookup telemetry increment.
LLAMA_API bool llama_saguaro_lookup_prefix(
        struct llama_saguaro_engine * engine,
        const llama_token           * full_prefix,
        size_t                             n_full_prefix,
        uint64_t                           fallback_pre_hash,
        int32_t                            fallback_verified_len,
        llama_token                   accepted_last_token,
        llama_saguaro_tree          * out_tree);

// O(1) anchor-position & horizon-aware lookup using only a bounded trailing prefix window
// (zero full-prompt copy). Queries:
//   1. (anchor_pos, suffix_hash, draft_step_horizon, accepted_last_token)
//   2. (hash_window(tail, total_len), 0, accepted_last_token)
//   3. (fallback_pre_hash, fallback_verified_len, accepted_last_token)
LLAMA_API bool llama_saguaro_lookup_outcome(
        struct llama_saguaro_engine * engine,
        int64_t                            anchor_pos,
        const llama_token           * tail_prefix,
        size_t                             n_tail_prefix,
        size_t                             total_prefix_len,
        uint64_t                           fallback_pre_hash,
        int32_t                            fallback_verified_len,
        llama_token                   accepted_last_token,
        int32_t                            draft_step_horizon,
        llama_saguaro_tree          * out_tree);

// Launch asynchronous geometric fan-out pre-speculation over the top-B likely verification
// outcomes while the target verifies `current_draft[0..n_draft-1]` after `prefix[0..n_prefix-1]`.
LLAMA_API bool llama_saguaro_prefetch_async(
        struct llama_saguaro_engine        * engine,
        const llama_token                  * prefix,
        int32_t                                   n_prefix,
        const llama_token                  * current_draft,
        int32_t                                   n_draft,
        const llama_saguaro_candidate_alt  * alts,
        int32_t                                   n_alts);

// Anchor-position & horizon-aware async prefetch using bounded prefix tail (O(1) copy)
// and bonus-shifted full-accept indexing. Respects the adaptive hit-rate circuit breaker.
LLAMA_API bool llama_saguaro_prefetch_outcome_async(
        struct llama_saguaro_engine        * engine,
        int64_t                                   anchor_pos,
        const llama_token                  * tail_prefix,
        int32_t                                   n_tail_prefix,
        size_t                                    total_prefix_len,
        const llama_token                  * current_draft,
        int32_t                                   n_draft,
        int32_t                                   draft_step_horizon,
        const llama_saguaro_candidate_alt  * alts,
        int32_t                                   n_alts);

LLAMA_API void llama_saguaro_cancel_prefetch(struct llama_saguaro_engine * engine);

LLAMA_API void llama_saguaro_wait_idle(struct llama_saguaro_engine * engine);

LLAMA_API void llama_saguaro_observe_accept(
        struct llama_saguaro_engine * engine,
        int32_t                            n_drafted,
        int32_t                            n_accepted);

// Acceptance-aware circuit breaker hook: tracks Saguaro-hit acceptance vs baseline neural
// acceptance separately and opens the circuit breaker whenever hit acceptance drops below
// 85% of baseline acceptance so Saguaro never degrades DFlash2/DSpark acceptance!
LLAMA_API void llama_saguaro_observe_accept_source(
        struct llama_saguaro_engine * engine,
        int32_t                            n_drafted,
        int32_t                            n_accepted,
        bool                               was_saguaro_hit);

// Feed step wall-clock latency (us) into the adaptive circuit breaker so Saguaro
// automatically throttles back if net step latency regresses under low hit rate.
LLAMA_API void llama_saguaro_observe_step_latency(
        struct llama_saguaro_engine * engine,
        double                             step_latency_us,
        bool                               was_hit);

LLAMA_API void llama_saguaro_get_stats(
        const struct llama_saguaro_engine * engine,
        llama_saguaro_stats               * out_stats);

// Persistent device-resident weight cache telemetry for Weights That Stay DSpark megakernel.
LLAMA_API void llama_dspark_mega_get_cache_stats(
        llama_dspark_mega_cache_stats * out_stats);
LLAMA_API void llama_dspark_mega_reset_cache(void);

#ifdef __cplusplus
}
#endif
