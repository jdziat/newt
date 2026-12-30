#pragma once

// Tiered Zero-VRAM CPU SuffixDecoding + SP-MoE Cascade Controller
//
// 1. Multi-source compressed suffix index over token ID sequences (`int32_t` / `llama_token`):
//      - Source priority: PREDICTION (FastApply) > REPO_CLS (Hybrid-CLS-v2) > PROMPT > HISTORY
//      - Flat power-of-2 intrusive hash chains over multi-order suffix anchors (16, 8, 4, 2)
//      - Strictly O(1) per-token append and O(1) bounded ring-buffer eviction (zero VRAM)
//      - Sequential FastApply cursor hint with automatic suffix re-sync across code edits
//      - Sub-10 us median lookup latency on 32K+ token corpora
//
// 2. SP-MoE + Cascade dynamic draft-length controller (implemented in src/llama-ecospec.cpp):
//      - Lossless default (`Cascade`): models active-expert union explosion U(K+1) on MoE models
//        calibrated to (n_expert, n_expert_used, reuse EMA, acceptance EMA) and selects optimal K*
//        before HBM bandwidth saturates, while emitting speculative next-layer expert prefetch hints.
//      - Optional approximate cap: `LLAMA_MOE_SPEC_EXPERT_CAP` / `--moe-spec-expert-cap N`
//        (0 = lossless disabled by default).

#include "llama.h"
#include "llama-ecospec.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// -----------------------------------------------------------------------------
// Part 1: Tiered Zero-VRAM CPU SuffixDecoding
// -----------------------------------------------------------------------------

enum llama_suffix_source {
    LLAMA_SUFFIX_SRC_NONE       = 0,
    LLAMA_SUFFIX_SRC_HISTORY    = 1, // Rolling cross-turn session output history
    LLAMA_SUFFIX_SRC_PROMPT     = 2, // Active prompt tokens
    LLAMA_SUFFIX_SRC_REPO_CLS   = 3, // Hybrid-CLS-v2 repo file token spans
    LLAMA_SUFFIX_SRC_PREDICTION = 4, // OpenAI `prediction` (FastApply) target content (highest priority)
};

#define LLAMA_SUFFIX_MAX_DRAFT_TOKENS 128

struct llama_suffix_config {
    uint32_t max_tokens_history;    // Bounded ring capacity for rolling session history (default 32768)
    uint32_t max_tokens_prompt;     // Bounded ring capacity for active prompt (default 32768)
    uint32_t max_tokens_repo_cls;   // Bounded ring capacity for Hybrid-CLS-v2 repo spans (default 65536)
    uint32_t max_tokens_prediction; // Bounded ring capacity for OpenAI prediction content (default 65536)

    int32_t  min_match_len;         // Minimum verified suffix match length (default 2)
    int32_t  max_match_len;         // Maximum backward verification length (default 64)
    int32_t  max_chain_steps;       // Hard cap on hash-chain probes per order for <10us guarantee (default 16)

    float    weight_history;        // Priority weight for rolling history (default 1.0)
    float    weight_prompt;         // Priority weight for active prompt (default 2.0)
    float    weight_repo_cls;       // Priority weight for Hybrid-CLS-v2 repo spans (default 4.0)
    float    weight_prediction;     // Priority weight for OpenAI prediction (default 16.0)

    float    confidence_threshold;  // Default Tier-0 trigger threshold (default 0.65)
};

struct llama_suffix_match {
    int32_t                       n_draft;       // Number of candidate draft tokens written to `draft_tokens`
    int32_t                       match_len;     // Verified longest suffix match length in winning source
    int32_t                       n_contexts;    // Number of matching suffix occurrences that voted
    float                         confidence;    // Calibrated overall match confidence in [0, 1]
    float                         score;         // Priority-weighted ranking score
    enum llama_suffix_source source;        // Winning source tier
    int32_t                       pred_offset;   // Continuation offset in prediction buffer (-1 if non-prediction)

    int32_t                       draft_tokens[LLAMA_SUFFIX_MAX_DRAFT_TOKENS];
    float                         token_probs[LLAMA_SUFFIX_MAX_DRAFT_TOKENS];
};

struct llama_suffix_stats {
    uint64_t lookups;
    uint64_t hits;
    uint64_t prediction_hits;
    uint64_t repo_cls_hits;
    uint64_t prompt_hits;
    uint64_t history_hits;
    uint64_t tokens_evicted;
    uint32_t tokens_indexed_total;
    uint32_t tokens_indexed_history;
    uint32_t tokens_indexed_prompt;
    uint32_t tokens_indexed_repo_cls;
    uint32_t tokens_indexed_prediction;
};

struct llama_suffix_tree;

LLAMA_API struct llama_suffix_config llama_suffix_config_default(void);

LLAMA_API struct llama_suffix_tree * llama_suffix_tree_create(
    const struct llama_suffix_config * cfg);

LLAMA_API void llama_suffix_tree_destroy(struct llama_suffix_tree * tree);

// Clear all sources (or a single source while preserving other tiers, e.g. keep HISTORY across turns).
LLAMA_API void llama_suffix_tree_clear_all(struct llama_suffix_tree * tree);
LLAMA_API void llama_suffix_tree_clear_source(
    struct llama_suffix_tree * tree,
    enum llama_suffix_source   source);

// O(1) amortized append of tokens into a source tier (with bounded ring-buffer eviction).
LLAMA_API void llama_suffix_tree_append(
    struct llama_suffix_tree * tree,
    enum llama_suffix_source   source,
    const int32_t                 * tokens,
    size_t                          n_tokens);

// Convenience: replace a source tier with `tokens` (fast O(delta) sync if prefix matches).
LLAMA_API void llama_suffix_tree_sync_source(
    struct llama_suffix_tree * tree,
    enum llama_suffix_source   source,
    const int32_t                 * tokens,
    size_t                          n_tokens);

// Lookup best continuation tokens given the trailing context `context_tokens[0..n_context)`.
// Returns true if a valid continuation was found (`out_match->n_draft > 0`).
LLAMA_API bool llama_suffix_tree_lookup(
    struct llama_suffix_tree  * tree,
    const int32_t                  * context_tokens,
    size_t                           n_context,
    int32_t                          max_draft,
    struct llama_suffix_match * out_match);

// Online Beta calibration feedback + FastApply prediction cursor advance.
LLAMA_API void llama_suffix_tree_observe(
    struct llama_suffix_tree        * tree,
    const struct llama_suffix_match * last_match,
    int32_t                                n_accepted);

// Inspect indexed counts and lookup statistics.
LLAMA_API struct llama_suffix_stats llama_suffix_tree_get_stats(
    const struct llama_suffix_tree * tree);

// Query whether the prediction tier currently has active tokens.
LLAMA_API bool llama_suffix_tree_has_prediction(
    const struct llama_suffix_tree * tree);

// Query current adaptive FastApply prediction draft window length, cursor offset (-1 if unset),
// and whether the prediction cursor is currently locked onto a matching span.
LLAMA_API int32_t llama_suffix_tree_pred_window(
    const struct llama_suffix_tree * tree);

LLAMA_API int32_t llama_suffix_tree_pred_cursor(
    const struct llama_suffix_tree * tree);

LLAMA_API bool llama_suffix_tree_pred_locked(
    const struct llama_suffix_tree * tree);

// -----------------------------------------------------------------------------
// Part 2: SP-MoE + Cascade Dynamic Draft-Length Controller & Expert Prefetch Hints
// -----------------------------------------------------------------------------

#define LLAMA_SPMOE_MAX_PREFETCH_IDS 64

struct llama_spmoe_config {
    bool    enabled;            // Lossless Cascade active on MoE models (default true)
    int32_t n_expert;           // Total routed experts per MoE layer (0 = dense model)
    int32_t n_expert_used;      // Top-k active experts per token per layer (e.g. 8)
    int32_t k_min;              // Minimum draft length to consider (default 1)
    int32_t k_max;              // Maximum draft length ceiling (default 32)
    int32_t expert_cap;         // Optional approximate verification-time expert budget cap (0 = lossless disabled)
    float   moe_bw_fraction;    // Fraction of step latency bound by MoE expert HBM traffic (default 0.78)
    float   attn_cost_per_tok;  // Incremental attention/KV cost per additional batch token (default 0.015)
    float   draft_cost_ratio;   // Default draft latency / single-token verify latency (default 0.05)
    float   reuse_ema_alpha;    // EMA smoothing for observed expert reuse ratio (default 0.15)
    float   accept_ema_alpha;   // EMA smoothing for per-token acceptance probability (default 0.20)
};

struct llama_spmoe_decision {
    int32_t optimal_k;               // Selected lossless Cascade draft length K*
    float   expected_unique_experts; // Expected unique experts activated per MoE layer U(K*+1)
    float   bw_amplification;        // Relative MoE HBM amplification U(K*+1) / n_expert_used
    float   expected_accepted;       // Expected committed tokens 1 + sum_{j=1..K*} prod p_j
    float   throughput_gain;         // Expected tokens/time speedup over K=0 baseline
    int32_t effective_expert_cap;    // 0 when lossless uncapped, else clamped verification-time cap
};

struct llama_spmoe_prefetch_hints {
    int32_t                              next_layer_id;
    int32_t                              predicted_unique_experts;
    int32_t                              n_prefetch_ids;
    int32_t                              prefetch_expert_ids[LLAMA_SPMOE_MAX_PREFETCH_IDS];
    struct llama_ecospec_expert_set next_layer_mask;
};

struct llama_spmoe_controller;

LLAMA_API struct llama_spmoe_config llama_spmoe_config_default(void);
LLAMA_API struct llama_spmoe_config llama_spmoe_config_from_env(void);

// Parse optional `--moe-spec-expert-cap N` CLI flag (returns true if found and valid).
LLAMA_API bool llama_spmoe_parse_cli_expert_cap(
    int                  argc,
    const char * const * argv,
    int32_t            * out_cap);

LLAMA_API struct llama_spmoe_controller * llama_spmoe_controller_create(
    const struct llama_spmoe_config * cfg);

LLAMA_API void llama_spmoe_controller_destroy(
    struct llama_spmoe_controller * ctrl);

LLAMA_API void llama_spmoe_controller_reset(
    struct llama_spmoe_controller * ctrl);

// Expected unique experts activated per MoE layer for a verify batch of `batch_len` tokens.
LLAMA_API float llama_spmoe_expected_unique_experts(
    int32_t n_expert,
    int32_t n_expert_used,
    int32_t batch_len,
    float   reuse_factor);

// Dynamically pick optimal lossless Cascade draft length K* given model geometry, EMAs,
// and optional per-position conditional acceptance probabilities `per_pos_probs[0..n_probs)`.
LLAMA_API struct llama_spmoe_decision llama_spmoe_select_k(
    const struct llama_spmoe_controller * ctrl,
    int32_t                                    k_upper,
    float                                      draft_cost_ratio_override,
    const float                              * per_pos_probs,
    int32_t                                    n_probs);

// Update controller acceptance EMA and optional observed unique-experts-per-layer telemetry.
LLAMA_API void llama_spmoe_observe_step(
    struct llama_spmoe_controller * ctrl,
    int32_t                              n_drafted,
    int32_t                              n_accepted,
    float                                observed_unique_experts_per_layer);

// Query current runtime config & telemetry EMAs.
LLAMA_API struct llama_spmoe_config llama_spmoe_get_config(
    const struct llama_spmoe_controller * ctrl);

LLAMA_API float llama_spmoe_get_accept_ema(
    const struct llama_spmoe_controller * ctrl);

LLAMA_API float llama_spmoe_get_reuse_ema(
    const struct llama_spmoe_controller * ctrl);

// Emit speculative next-layer expert prefetch hints for a draft token batch.
LLAMA_API bool llama_spmoe_compute_prefetch_hints(
    const struct llama_spmoe_controller * ctrl,
    const struct llama_ecospec_predictor * pred,
    int32_t                                    current_layer,
    const int32_t                            * draft_tokens,
    int32_t                                    n_draft,
    struct llama_spmoe_prefetch_hints   * out_hints);

#ifdef __cplusplus
} // extern "C"

#include "llama-cls-v2.h"
#include <string>
#include <vector>

// C++ helper: ingest active Hybrid-CLS-v2 repo file token spans into the REPO_CLS suffix tier.
inline size_t llama_suffix_tree_ingest_cls_context(
        llama_suffix_tree             * tree,
        const llama_cls_context_manager & cls_mgr,
        const std::string                  & context_id) {
    if (!tree || context_id.empty()) {
        return 0;
    }
    llama_cls_context_info info;
    if (!cls_mgr.get_context(context_id, info)) {
        return 0;
    }
    llama_suffix_tree_clear_source(tree, LLAMA_SUFFIX_SRC_REPO_CLS);

    size_t total = 0;
    bool has_file_tokens = false;
    for (const auto & span : info.files) {
        if (!span.tombstoned && !span.tokens.empty()) {
            llama_suffix_tree_append(
                    tree, LLAMA_SUFFIX_SRC_REPO_CLS,
                    span.tokens.data(), span.tokens.size());
            total += span.tokens.size();
            has_file_tokens = true;
        }
    }
    if (!has_file_tokens) {
        std::vector<int32_t> all_tokens;
        if (cls_mgr.get_context_tokens(context_id, all_tokens) && !all_tokens.empty()) {
            llama_suffix_tree_append(
                    tree, LLAMA_SUFFIX_SRC_REPO_CLS,
                    all_tokens.data(), all_tokens.size());
            total = all_tokens.size();
        }
    }
    return total;
}

#endif // __cplusplus
