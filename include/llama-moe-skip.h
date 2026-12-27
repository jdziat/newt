#pragma once

// Training-Free Dynamic Top-K / Top-P / Beta Expert Skipping (MoE-Skip)
//
// Dynamically prunes low-contribution MoE experts per token after top-k gating:
//   - Always keeps at least `min_k` highest-weight experts (`1 <= min_k <= k`).
//   - Top-P cutoff (`0 < top_p < 1`): skips remaining slots once cumulative kept weight
//     reaches `top_p * total_w`.
//   - Relative Beta floor (`skip_beta > 0`): skips remaining slots `j` where
//     `w_j < skip_beta * max_w`.
//   - Emits sentinel `ids[j] = -1` and `weights[j] = 0.0f` so downstream `MUL_MAT_ID`
//     kernels (MMVQ, MMQ, CPU) early-exit before touching skipped expert weights.
//   - Optional renormalization (`renormalize = true`): rescales kept weights by
//     `total_w / kept_w`, preserving the original total weight scale (1.0 for normalized
//     softmax, or the original top-k sum for unnormalized sigmoid/softmax weights).
//
// Environment variables:
//   LLAMA_MOE_TOP_P          - float in (0, 1), 0 = off (e.g. 0.92)
//   LLAMA_MOE_SKIP_BETA      - float > 0, 0 = off (e.g. 0.05)
//   LLAMA_MOE_MIN_K          - int >= 1 (default 1)
//   LLAMA_MOE_SKIP_RENORM    - 0/1 bool (default 1)
//   LLAMA_MOE_ACE            - 0/1 bool (default 0): enable ACE calibration-free skipping
//   LLAMA_MOE_ACE_TARGET_SKIP - float in [0, 1), default 0.0: target cold-expert skip fraction
//   LLAMA_MOE_ACE_RCR_GAMMA  - float >= 0, default 0.35: Router-Conditioned Refinement strength over GSP
//   LLAMA_MOE_SUPER_EXPERTS  - comma-separated pinned Super Expert IDs (never skipped)

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LLAMA_MOE_MAX_EXPERTS  512
#define LLAMA_MOE_BITSET_WORDS (LLAMA_MOE_MAX_EXPERTS / 64)

struct llama_moe_skip_config {
    float   top_p;
    float   skip_beta;
    int32_t min_k;
    bool    renormalize;
    bool    enabled;
};

struct llama_moe_skip_stats {
    uint64_t total_slots;
    uint64_t skipped_slots;
};

// ACE (Adaptive Calibration-Free Expert Skipping) + Super Expert Pinning configuration.
struct llama_ace_config {
    bool     enabled;                                        // LLAMA_MOE_ACE (default false)
    float    target_skip;                                    // LLAMA_MOE_ACE_TARGET_SKIP in [0, 1) (default 0.0f)
    float    rcr_gamma;                                      // LLAMA_MOE_ACE_RCR_GAMMA >= 0 (default 0.35f)
    float    top_p;                                          // optional top-p cutoff in (0, 1), 0 = off
    float    skip_beta;                                      // optional relative score floor > 0, 0 = off
    int32_t  min_k;                                          // minimum experts kept per token >= 1 (default 1)
    bool     renormalize;                                    // rescale kept weights to preserve total_w (default true)
    uint64_t super_expert_mask[LLAMA_MOE_BITSET_WORDS]; // pinned Super Experts from LLAMA_MOE_SUPER_EXPERTS
};

// Per-layer calibration-free spectral profile + Super Expert bitmask for ACE.
struct llama_ace_layer_profile {
    int32_t          n_expert;        // number of experts in this layer
    const float    * gsp;             // [n_expert] Global Spectral Proxy derived from weight norms / spectral energy (NULL => uniform)
    float            mean_gsp;        // mean(gsp) > 0; if <= 0, computed automatically from gsp[0..n_expert-1]
    const uint64_t * is_super_expert; // bitmask of ceil(n_expert / 64) uint64_t words (bit e => expert e pinned); NULL => none
    int32_t          n_mask_words;    // number of words in is_super_expert (<= 0 => defaults to (n_expert + 63) / 64)
};

// Telemetry returned by MoE-Spec (arXiv:2602.16052) verify-batch expert budgeting.
struct llama_moe_spec_budget_result {
    int32_t  unique_experts_before;
    int32_t  unique_experts_after;
    uint64_t total_slots;
    uint64_t skipped_slots;
    int32_t  protected_experts;
};

// Default disabled configuration (`top_p = 0`, `skip_beta = 0`, `min_k = 1`, `renormalize = true`, `enabled = false`).
LLAMA_API struct llama_moe_skip_config llama_moe_skip_config_default(void);

// Parse configuration from LLAMA_MOE_* environment variables.
LLAMA_API struct llama_moe_skip_config llama_moe_skip_config_from_env(void);

// Returns true iff `cfg != NULL`, `cfg->enabled`, and at least one of `top_p` in (0, 1) or `skip_beta > 0` is set.
LLAMA_API bool llama_moe_skip_is_active(const struct llama_moe_skip_config * cfg);

// Process-wide runtime configuration (lazily initialized from environment on first read).
LLAMA_API struct llama_moe_skip_config llama_moe_skip_get_config(void);

// Override process-wide runtime configuration. Passing NULL resets to default (disabled) config.
LLAMA_API void llama_moe_skip_set_config(const struct llama_moe_skip_config * cfg);

// Atomic telemetry counters.
LLAMA_API void llama_moe_skip_record_stats(uint64_t total_slots, uint64_t skipped_slots);
LLAMA_API struct llama_moe_skip_stats llama_moe_skip_get_stats(void);
LLAMA_API void llama_moe_skip_reset_stats(void);

// Reference CPU MoE-Skip filter operating in-place on `[k, n_tokens]` row-major routing arrays.
// Handles both sorted-descending and unsorted `(ids, weights)` per token.
// Passing `cfg == NULL` uses `llama_moe_skip_get_config()`.
// Returns the number of expert slots newly marked skipped (`ids[j] = -1`, `weights[j] = 0.0f`).
LLAMA_API uint64_t llama_moe_skip_filter_f32(
    int32_t                                 * ids,
    float                                   * weights,
    int32_t                                   k,
    int32_t                                   n_tokens,
    const struct llama_moe_skip_config * cfg);

// -----------------------------------------------------------------------------
// ACE (Adaptive Calibration-Free Expert Skipping) + Super Expert Pinning API
// -----------------------------------------------------------------------------

LLAMA_API struct llama_ace_config llama_ace_config_default(void);
LLAMA_API struct llama_ace_config llama_ace_config_from_env(void);
LLAMA_API bool llama_ace_is_active(const struct llama_ace_config * cfg);
LLAMA_API struct llama_ace_config llama_ace_get_config(void);
LLAMA_API void llama_ace_set_config(const struct llama_ace_config * cfg);

// Parse comma-separated expert IDs (e.g. "0,7,42,128") into a uint64_t bitmask.
// Returns the number of valid expert IDs parsed.
LLAMA_API int32_t llama_ace_parse_super_experts(
    const char * csv,
    uint64_t   * mask,
    int32_t      n_mask_words);

// Derive per-expert Global Spectral Proxy `out_gsp[n_expert]` and `out_mean_gsp`
// calibration-free from expert weight norms / spectral energies (gate/up/down norms;
// any subset of the three norm arrays may be NULL).
LLAMA_API bool llama_ace_compute_gsp_from_norms(
    const float * gate_norms,
    const float * up_norms,
    const float * down_norms,
    int32_t       n_expert,
    float       * out_gsp,
    float       * out_mean_gsp);

// ACE calibration-free dynamic expert skipping filter with Super Expert Pinning.
// Computes Router-Conditioned Refinement score:
//   s_j = w_j * (1 + rcr_gamma * (gsp[e_j] / mean_gsp - 1))
// Guarantees:
//   - NEVER skips any expert pinned in `layer_profile->is_super_expert` or `ace_cfg->super_expert_mask`.
//   - Always preserves at least `min_k` experts per token.
//   - Skips remaining lowest-`s_j` experts up to `target_skip` / `top_p` / `skip_beta`.
//   - Renormalizes kept weights to preserve exact original total weight per token when `renormalize = true`.
// Passing `ace_cfg == NULL` uses `llama_ace_get_config()`.
// Returns the number of expert slots newly marked skipped (`ids[j] = -1`, `weights[j] = 0.0f`).
LLAMA_API uint64_t llama_moe_skip_ace_filter_f32(
    int32_t                                   * ids,
    float                                     * weights,
    int32_t                                     k,
    int32_t                                     n_tokens,
    int32_t                                     n_expert,
    const struct llama_ace_layer_profile * layer_profile,
    const struct llama_ace_config        * ace_cfg);

// -----------------------------------------------------------------------------
// MoE-Spec (arXiv:2602.16052) Verify-Batch Expert Budgeting API
// -----------------------------------------------------------------------------

// Limits unique active experts across a speculative verification batch `[k, n_tokens]`
// to `budget_B` while preserving 100% of experts used by `protect_tokens[t] == true`
// and 100% of active experts set in `super_expert_mask` (ceil(n_expert / 64) words).
// Pruned slots are marked (`ids[j] = -1`, `weights[j] = 0.0f`) and kept weights of
// partially pruned tokens are renormalized to preserve original weight sum.
LLAMA_API struct llama_moe_spec_budget_result llama_moe_spec_batch_budget_f32(
    int32_t        * ids,
    float          * weights,
    int32_t          k,
    int32_t          n_tokens,
    int32_t          n_expert,
    int32_t          budget_B,
    const bool     * protect_tokens,
    const uint64_t * super_expert_mask);

static inline void llama_moe_bitset_set(uint64_t * mask, int32_t expert_id, int32_t n_words) {
    if (mask != NULL && expert_id >= 0) {
        const int32_t word = expert_id >> 6;
        if (word < n_words) {
            mask[word] |= (UINT64_C(1) << (expert_id & 63));
        }
    }
}

static inline void llama_moe_bitset_clear(uint64_t * mask, int32_t expert_id, int32_t n_words) {
    if (mask != NULL && expert_id >= 0) {
        const int32_t word = expert_id >> 6;
        if (word < n_words) {
            mask[word] &= ~(UINT64_C(1) << (expert_id & 63));
        }
    }
}

static inline bool llama_moe_bitset_test(const uint64_t * mask, int32_t expert_id, int32_t n_words) {
    if (mask == NULL || expert_id < 0) {
        return false;
    }
    const int32_t word = expert_id >> 6;
    if (word >= n_words) {
        return false;
    }
    return ((mask[word] >> (expert_id & 63)) & UINT64_C(1)) != 0;
}

#ifdef __cplusplus
} // extern "C"

static inline double llama_moe_skip_skip_rate(const llama_moe_skip_stats & stats) {
    return stats.total_slots > 0 ? (double) stats.skipped_slots / (double) stats.total_slots : 0.0;
}
#endif
