#pragma once

// EcoSpec (arXiv:2607.12696): Expert-Reuse-Aware Speculative Tree Selection
//
// Speculative verification over large MoE models (e.g., 256-expert Qwen4 with top-8 routing)
// suffers severe HBM bandwidth amplification when draft tree branches activate disjoint experts.
// EcoSpec keeps a lightweight per-layer online router proxy mapping tokens (or token clusters)
// to predicted top-k expert bitsets (`uint64_t[4]` covering up to 256 experts) and greedily
// constructs the verify tree by maximizing:
//
//   score(node) = log_prob_gain(node) - lambda * marginal_new_experts(node, active_union)
//
// Online observation (`llama_ecospec_observe_routing`) adapts the router proxy live to
// the active session's token->expert distribution with zero offline training required.
//
// Environment variables:
//   LLAMA_ECOSPEC           - 0/1 bool (default 0)
//   LLAMA_ECOSPEC_LAMBDA    - float >= 0 (default 0.08)
//   LLAMA_ECOSPEC_MAX_NODES - int >= 1 (default 32)
//   LLAMA_ECOSPEC_EMA_DECAY - float in (0, 1] (default 0.90)
//   LLAMA_ECOSPEC_TOP_K     - int >= 1 (default 8)
//   LLAMA_ECOSPEC_CLUSTERS  - int >= 0 (default 4096; 0 = direct vocab indexing)

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LLAMA_ECOSPEC_MAX_EXPERTS  256
#define LLAMA_ECOSPEC_BITSET_WORDS 4

// Fixed 256-bit expert activation mask (uint64_t[4]) covering Qwen4's 256 experts.
struct llama_ecospec_expert_set {
    uint64_t bits[LLAMA_ECOSPEC_BITSET_WORDS];
};

struct llama_ecospec_config {
    bool    enabled;
    float   lambda;              // cost penalty per marginal new expert
    int32_t max_nodes;           // target selected tree size including root (e.g. 32 or 64)
    int32_t max_depth;           // optional max depth below root (0 = unlimited)
    int32_t max_expert_budget;   // optional soft per-layer unique expert cap (0 = off)
    float   ema_decay;           // online router EMA decay in (0, 1] (default 0.90)
    int32_t top_k;               // predicted active experts per token per layer (default 8)
    int32_t n_clusters;          // bucket count for lightweight proxy (0 = direct n_vocab)
    bool    normalize_by_layers; // average marginal_new_experts across n_layers (default true)
};

// Opaque lightweight per-layer router proxy.
struct llama_ecospec_predictor;

// Dynamic active-expert union tracker across all MoE layers for a speculative verify set.
struct llama_ecospec_union_tracker {
    int32_t                                n_layers;
    struct llama_ecospec_expert_set * layer_unions;
    int32_t                                total_unique_experts;
};

// Candidate speculative draft tree in topological order (parent_idx[0] == -1, 0 <= parent_idx[i] < i).
struct llama_ecospec_candidate_tree {
    int32_t         n_candidates;
    const int32_t * token_ids;    // [n_candidates]
    const int32_t * parent_idx;   // [n_candidates]
    const float   * logprobs;     // [n_candidates] conditional log-probs (optional if cum_logprobs given)
    const float   * cum_logprobs; // [n_candidates] cumulative path log-probs (optional if logprobs given)
};

// Selected rooted prefix tree (in strict topological order) + selection telemetry.
struct llama_ecospec_selected_tree {
    int32_t   n_selected;
    int32_t * selected_cand_idx; // [out_capacity] required: original indices into candidate tree
    int32_t * out_token_ids;     // [out_capacity] optional
    int32_t * out_parent_idx;    // [out_capacity] optional: remapped parents in [0..n_selected-1] (-1 for root)
    int32_t * out_positions;     // [out_capacity] optional: depth from root
    float   * out_logprobs;      // [out_capacity] optional
    float   * out_cum_logprobs;  // [out_capacity] optional

    // Comparison telemetry (selected EcoSpec tree vs lambda=0 best-first baseline of same size).
    float     avg_unique_experts_selected;
    float     avg_unique_experts_baseline;
    float     expected_mass_selected;
    float     expected_mass_baseline;
    int32_t   total_unique_experts_selected;
    int32_t   total_unique_experts_baseline;
};

// -----------------------------------------------------------------------------
// Bitset helpers (256 experts in 4 x uint64_t)
// -----------------------------------------------------------------------------

static inline int32_t llama_ecospec_popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (int32_t) __builtin_popcountll(x);
#else
    x = x - ((x >> 1) & UINT64_C(0x5555555555555555));
    x = (x & UINT64_C(0x3333333333333333)) + ((x >> 2) & UINT64_C(0x3333333333333333));
    x = (x + (x >> 4)) & UINT64_C(0x0F0F0F0F0F0F0F0F);
    return (int32_t) ((x * UINT64_C(0x0101010101010101)) >> 56);
#endif
}

static inline void llama_ecospec_bitset_clear(struct llama_ecospec_expert_set * set) {
    if (set != NULL) {
        set->bits[0] = 0;
        set->bits[1] = 0;
        set->bits[2] = 0;
        set->bits[3] = 0;
    }
}

static inline void llama_ecospec_bitset_set(struct llama_ecospec_expert_set * set, int32_t expert_id) {
    if (set != NULL && expert_id >= 0 && expert_id < LLAMA_ECOSPEC_MAX_EXPERTS) {
        set->bits[expert_id >> 6] |= (UINT64_C(1) << (expert_id & 63));
    }
}

static inline bool llama_ecospec_bitset_test(const struct llama_ecospec_expert_set * set, int32_t expert_id) {
    if (set == NULL || expert_id < 0 || expert_id >= LLAMA_ECOSPEC_MAX_EXPERTS) {
        return false;
    }
    return ((set->bits[expert_id >> 6] >> (expert_id & 63)) & UINT64_C(1)) != 0;
}

static inline int32_t llama_ecospec_bitset_popcount(const struct llama_ecospec_expert_set * set) {
    if (set == NULL) {
        return 0;
    }
    return llama_ecospec_popcnt64(set->bits[0]) +
           llama_ecospec_popcnt64(set->bits[1]) +
           llama_ecospec_popcnt64(set->bits[2]) +
           llama_ecospec_popcnt64(set->bits[3]);
}

static inline int32_t llama_ecospec_bitset_marginal_new(
    const struct llama_ecospec_expert_set * active_union,
    const struct llama_ecospec_expert_set * candidate) {
    if (candidate == NULL) {
        return 0;
    }
    if (active_union == NULL) {
        return llama_ecospec_bitset_popcount(candidate);
    }
    return llama_ecospec_popcnt64(candidate->bits[0] & ~active_union->bits[0]) +
           llama_ecospec_popcnt64(candidate->bits[1] & ~active_union->bits[1]) +
           llama_ecospec_popcnt64(candidate->bits[2] & ~active_union->bits[2]) +
           llama_ecospec_popcnt64(candidate->bits[3] & ~active_union->bits[3]);
}

static inline int32_t llama_ecospec_bitset_union_inplace(
    struct llama_ecospec_expert_set       * dst,
    const struct llama_ecospec_expert_set * src) {
    if (dst == NULL || src == NULL) {
        return 0;
    }
    int32_t added = 0;
    for (int32_t w = 0; w < LLAMA_ECOSPEC_BITSET_WORDS; ++w) {
        const uint64_t newly = src->bits[w] & ~dst->bits[w];
        dst->bits[w] |= src->bits[w];
        added += llama_ecospec_popcnt64(newly);
    }
    return added;
}

// -----------------------------------------------------------------------------
// Configuration API
// -----------------------------------------------------------------------------

LLAMA_API struct llama_ecospec_config llama_ecospec_config_default(void);
LLAMA_API struct llama_ecospec_config llama_ecospec_config_from_env(void);

// -----------------------------------------------------------------------------
// Lightweight Per-Layer Online Router Proxy API
// -----------------------------------------------------------------------------

LLAMA_API struct llama_ecospec_predictor * llama_ecospec_predictor_create(
    int32_t n_layers,
    int32_t n_expert,
    int32_t top_k,
    int32_t n_vocab,
    int32_t n_clusters,
    float   ema_decay);

LLAMA_API void llama_ecospec_predictor_destroy(struct llama_ecospec_predictor * pred);
LLAMA_API void llama_ecospec_predictor_reset(struct llama_ecospec_predictor * pred);

LLAMA_API int32_t llama_ecospec_predictor_n_layers(const struct llama_ecospec_predictor * pred);
LLAMA_API int32_t llama_ecospec_predictor_n_expert(const struct llama_ecospec_predictor * pred);

// Optional explicit semantic token -> cluster map [n_vocab] (cluster IDs in [0, n_clusters)).
LLAMA_API bool llama_ecospec_set_token_clusters(
    struct llama_ecospec_predictor * pred,
    const int32_t                       * token_to_cluster,
    int32_t                               n_vocab);

// Seed a predicted bitset directly for `(layer, bucket_or_token)` (e.g. from static W_router * E_tok).
LLAMA_API bool llama_ecospec_set_predicted_mask(
    struct llama_ecospec_predictor        * pred,
    int32_t                                      layer,
    int32_t                                      token_or_cluster,
    const struct llama_ecospec_expert_set * mask);

// Online zero-training router observation update.
// `token_ids` [n_tokens], `expert_ids` [n_tokens * k] row-major, optional `weights` [n_tokens * k].
LLAMA_API void llama_ecospec_observe_routing(
    struct llama_ecospec_predictor * pred,
    int32_t                               layer,
    const int32_t                       * token_ids,
    const int32_t                       * expert_ids,
    const float                         * weights,
    int32_t                               k,
    int32_t                               n_tokens);

// Predict top-k expert bitset for `(layer, token_id)`.
// Returns true if backed by direct observations/seed, false if falling back to layer global prior.
LLAMA_API bool llama_ecospec_predict_token(
    const struct llama_ecospec_predictor * pred,
    int32_t                                     layer,
    int32_t                                     token_id,
    struct llama_ecospec_expert_set      * out_mask);

// -----------------------------------------------------------------------------
// Active-Expert Union Tracker API
// -----------------------------------------------------------------------------

LLAMA_API bool llama_ecospec_tracker_init(
    struct llama_ecospec_union_tracker * tracker,
    int32_t                                   n_layers);

LLAMA_API void llama_ecospec_tracker_free(
    struct llama_ecospec_union_tracker * tracker);

LLAMA_API void llama_ecospec_tracker_reset(
    struct llama_ecospec_union_tracker * tracker);

// Compute total marginal newly activated experts across all layers for `token_id`.
LLAMA_API int32_t llama_ecospec_tracker_marginal_new(
    const struct llama_ecospec_union_tracker * tracker,
    const struct llama_ecospec_predictor     * pred,
    int32_t                                         token_id);

// Add `token_id`'s predicted experts to `tracker` across all layers; returns marginal new experts added.
LLAMA_API int32_t llama_ecospec_tracker_add_token(
    struct llama_ecospec_union_tracker   * tracker,
    const struct llama_ecospec_predictor * pred,
    int32_t                                     token_id);

// -----------------------------------------------------------------------------
// Greedy Marginal-Utility Speculative Tree Selector
// -----------------------------------------------------------------------------

// Selects up to `cfg->max_nodes` rooted prefix nodes from `candidates` maximizing:
//   log_prob_gain(node) - lambda * marginal_new_experts(node, active_union)
// Returns number of selected nodes (`out->n_selected`), or -1 on invalid arguments.
LLAMA_API int32_t llama_ecospec_select_tree(
    const struct llama_ecospec_predictor      * pred,
    const struct llama_ecospec_candidate_tree * candidates,
    const struct llama_ecospec_config         * cfg,
    struct llama_ecospec_selected_tree        * out,
    int32_t                                          out_capacity);

#ifdef __cplusplus
} // extern "C"
#endif
