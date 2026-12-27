#pragma once

// JuDi (Sun et al., Jan 2026) + Fuzzy Speculative Decoding (FSD, 2025) + DIVERSED
// Training-Free KL-Divergence Relaxed Verifier for Speculative Decoding (DFlash / DFlare / EAGLE).
//
// Guarantees:
//   - Strictly lossless fast-path when `relaxed_kl <= 0` or `x_d == x*`.
//   - Entropy gate `H(p_t) >= entropy_min`: never relaxes low-entropy deterministic tokens
//     (syntax, code delimiters, math/digits where H(p_t) < 0.3 nats).
//   - Probability floor `p_target(x_d) >= p_floor`.
//   - Per-token pointwise KL bound `delta_kl = log(p_target(x*) / max(p_target(x_d), 1e-12)) <= relaxed_kl`.
//   - Cumulative sequence KL budget `cum_kl + delta_kl <= seq_kl_budget`.
//   - Optional full-distribution / top-K `D_KL(p_draft || p_target)` and Total Variation gate
//     `TV(p_draft, p_target) <= tv_max` when draft logits are provided.
//   - Max consecutive relaxed streak (`max_streak`) before requiring an exact target match.
//
// Environment variables:
//   LLAMA_SPEC_RELAXED_KL      - float >= 0 (default 0.0 = off / strictly lossless)
//   LLAMA_SPEC_JUDI_TV_MAX     - float in (0, 1], 0 = off (default 0.50)
//   LLAMA_SPEC_JUDI_SEQ_KL_BUDGET - float >= 0, <0 = unlimited (default 4.0)
//   LLAMA_SPEC_JUDI_ENTROPY_MIN   - float >= 0 (default 0.30 nats)
//   LLAMA_SPEC_JUDI_P_FLOOR       - float in [0, 1] (default 0.05)
//   LLAMA_SPEC_JUDI_MAX_STREAK    - int >= 0 (default 2)

#ifndef LLAMA_API
#    if defined(__has_include)
#        if __has_include("llama.h") && __has_include("ggml.h")
#            include "llama.h"
#        endif
#    endif
#endif

#ifndef LLAMA_API
#    ifdef LLAMA_SHARED
#        if defined(_WIN32) && !defined(__MINGW32__)
#            ifdef LLAMA_BUILD
#                define LLAMA_API __declspec(dllexport)
#            else
#                define LLAMA_API __declspec(dllimport)
#            endif
#        else
#            define LLAMA_API __attribute__ ((visibility ("default")))
#        endif
#    else
#        define LLAMA_API
#    endif
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum llama_judi_decision {
    LLAMA_JUDI_EXACT_ACCEPT   = 0, // x_d == x* (lossless exact match)
    LLAMA_JUDI_RELAXED_ACCEPT = 1, // x_d != x*, passed all JuDi/FSD gates
    LLAMA_JUDI_REJECT_OFF     = 2, // relaxed_kl <= 0 (strictly lossless mode)
    LLAMA_JUDI_REJECT_ENTROPY = 3, // H(p_target) < entropy_min
    LLAMA_JUDI_REJECT_P_FLOOR = 4, // p_target(x_d) < p_floor
    LLAMA_JUDI_REJECT_KL      = 5, // delta_kl > relaxed_kl
    LLAMA_JUDI_REJECT_BUDGET  = 6, // cum_kl + delta_kl > seq_kl_budget
    LLAMA_JUDI_REJECT_STREAK  = 7, // cur_streak >= max_streak
    LLAMA_JUDI_REJECT_TV      = 8, // TV(p_draft, p_target) > tv_max
    LLAMA_JUDI_REJECT_INVALID = 9, // invalid token id, vocab size, or null logits
};

struct llama_judi_config {
    float   relaxed_kl;    // per-token KL bound (nats); <= 0 disables relaxation (strictly lossless)
    float   tv_max;        // max TV(p_draft, p_target) when draft_logits != NULL; <= 0 or >= 1 disables
    float   seq_kl_budget; // cumulative sequence KL budget (nats); < 0 disables cumulative cap
    float   entropy_min;   // minimum target Shannon entropy H(p_t) in nats to allow relaxation
    float   p_floor;       // minimum target probability p_target(x_d) to allow relaxation
    int32_t max_streak;    // max consecutive relaxed tokens before requiring an exact match
    float   eval_temp;     // softmax evaluation temperature (<= 0 falls back to 1.0)
    int32_t dist_top_k;    // 0 = exact full-vocab D_KL/TV; > 0 = fast top-K union approximation
};

struct llama_judi_state {
    double   cum_kl;             // cumulative accepted delta_kl across the sequence (nats)
    int32_t  cur_streak;         // current consecutive relaxed accept count
    uint64_t n_exact_accepted;   // total exact matches accepted
    uint64_t n_relaxed_accepted; // total relaxed matches accepted
    uint64_t n_rejected;         // total rejected draft positions
    uint64_t n_blocked_entropy;  // rejections blocked by entropy gate
    uint64_t n_blocked_p_floor;  // rejections blocked by probability floor
    uint64_t n_blocked_kl;       // rejections blocked by per-token KL bound
    uint64_t n_blocked_budget;   // rejections blocked by cumulative sequence KL budget
    uint64_t n_blocked_streak;   // rejections blocked by max consecutive streak
    uint64_t n_blocked_tv;       // rejections blocked by TV(p_draft, p_target) bound
};

struct llama_judi_token_eval {
    int32_t                       draft_token;
    int32_t                       argmax_token;   // x* = argmax(target_logits)
    float                         p_target_draft; // exact p_target(x_d)
    float                         p_target_max;   // exact p_target(x*)
    float                         entropy;        // exact target Shannon entropy H(p_t) in nats
    float                         delta_kl;       // log(p_target(x*) / max(p_target(x_d), 1e-12))
    float                         dist_kl;        // D_KL(p_draft || p_target) if draft_logits != NULL, else -1.0f
    float                         tv_dist;        // TV(p_draft, p_target) if draft_logits != NULL, else -1.0f
    enum llama_judi_decision decision;
    bool                          accepted;
};

struct llama_judi_block_result {
    int32_t                       n_accepted;     // accepted draft tokens in [0, n_draft]
    int32_t                       n_exact;        // exact matches among accepted tokens
    int32_t                       n_relaxed;      // relaxed matches among accepted tokens
    int32_t                       bonus_token;    // exact target argmax at stop pos (or row n_draft if all accepted)
    double                        block_kl;       // total delta_kl accumulated in this block
    double                        cum_kl_after;   // state->cum_kl after this block
    int32_t                       streak_after;   // state->cur_streak after this block
    enum llama_judi_decision stop_reason;    // rejection reason at stop pos, or last accept decision
};

// Default strictly lossless configuration (`relaxed_kl = 0.0f`).
LLAMA_API struct llama_judi_config llama_judi_config_default(void);

// Parse configuration from LLAMA_SPEC_RELAXED_KL and LLAMA_SPEC_JUDI_* env vars.
LLAMA_API struct llama_judi_config llama_judi_config_from_env(void);

// Returns true iff `cfg != NULL` and `cfg->relaxed_kl > 0.0f` and `cfg->max_streak > 0`.
LLAMA_API bool llama_judi_is_active(const struct llama_judi_config * cfg);

// Process-wide runtime configuration (lazily initialized from environment on first read).
LLAMA_API struct llama_judi_config llama_judi_get_config(void);

// Override process-wide runtime configuration. Passing NULL resets to default (lossless) config.
LLAMA_API void llama_judi_set_config(const struct llama_judi_config * cfg);

// Initialize/reset per-sequence cumulative verification state.
LLAMA_API void llama_judi_state_reset(struct llama_judi_state * state);

// Exact numerically stable single-pass logit evaluation for a single draft token `draft_token`.
//   target_logits : [n_vocab] target model logits at this position (required)
//   draft_logits  : [n_vocab] optional draft model logits for D_KL / TV computation (may be NULL)
//   n_vocab       : vocabulary size (> 0)
//   draft_token   : proposed draft token id x_d
//   cum_kl        : cumulative sequence KL prior to this token (nats)
//   cur_streak    : consecutive relaxed accepts immediately preceding this token
//   cfg           : verifier config (NULL -> uses process-wide config)
// Note: pure evaluation - does not mutate any external state.
LLAMA_API struct llama_judi_token_eval llama_judi_eval_token(
        const float                         * target_logits,
        const float                         * draft_logits,
        int32_t                               n_vocab,
        int32_t                               draft_token,
        double                                cum_kl,
        int32_t                               cur_streak,
        const struct llama_judi_config * cfg);

// Verify a DFlash / DFlare / speculative block of `n_draft` draft tokens sequentially.
//   target_logits       : [n_target_rows, n_vocab] row-major target logits; row i verifies draft_tokens[i].
//                         If n_target_rows > n_draft and all n_draft tokens are accepted, row n_draft
//                         supplies the exact argmax `bonus_token`.
//   draft_logits        : optional [n_draft, n_vocab] row-major draft logits (may be NULL).
//   n_vocab             : vocabulary size (> 0)
//   draft_tokens        : [n_draft] candidate draft token ids
//   n_draft             : number of draft tokens in the block (>= 0)
//   n_target_rows       : number of rows available in target_logits (>= n_draft)
//   cfg                 : verifier config (NULL -> uses process-wide config)
//   state               : optional persistent per-sequence state (updated in place; may be NULL)
//   out_accepted_tokens : optional [n_draft] buffer receiving accepted draft tokens (may be NULL)
//   out_per_token_eval  : optional [n_draft] buffer receiving per-position eval diagnostics up to
//                         stop position (may be NULL)
LLAMA_API struct llama_judi_block_result llama_judi_verify_block(
        const float                         * target_logits,
        const float                         * draft_logits,
        int32_t                               n_vocab,
        const int32_t                       * draft_tokens,
        int32_t                               n_draft,
        int32_t                               n_target_rows,
        const struct llama_judi_config * cfg,
        struct llama_judi_state        * state,
        int32_t                             * out_accepted_tokens,
        struct llama_judi_token_eval   * out_per_token_eval);

// Human-readable name for a decision enum value.
LLAMA_API const char * llama_judi_decision_name(enum llama_judi_decision decision);

#ifdef __cplusplus
} // extern "C"

static inline double llama_judi_relaxed_ratio(const llama_judi_state & state) {
    const uint64_t total = state.n_exact_accepted + state.n_relaxed_accepted;
    return total > 0 ? static_cast<double>(state.n_relaxed_accepted) / static_cast<double>(total) : 0.0;
}
#endif
