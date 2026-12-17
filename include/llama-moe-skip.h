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
//   LLAMA_MOE_TOP_P       - float in (0, 1), 0 = off (e.g. 0.92)
//   LLAMA_MOE_SKIP_BETA   - float > 0, 0 = off (e.g. 0.05)
//   LLAMA_MOE_MIN_K       - int >= 1 (default 1)
//   LLAMA_MOE_SKIP_RENORM - 0/1 bool (default 1)

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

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

#ifdef __cplusplus
} // extern "C"

static inline double llama_moe_skip_skip_rate(const llama_moe_skip_stats & stats) {
    return stats.total_slots > 0 ? (double) stats.skipped_slots / (double) stats.total_slots : 0.0;
}
#endif
