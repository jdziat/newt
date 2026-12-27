#pragma once

// TiDAR (arXiv:2511.08923) + S2D2 (2026) Single-Model Hybrid Block-Diffusion + AR Engine
//
// Single-pass hybrid Verify + Draft layout:
//   Batch tokens:  [ verify_tokens (V, causal) | draft_mask_tokens (D, bidirectional) ]
//   Query length:  Q    = V + D
//   KV length:     N_KV = n_past + V + D
//
// Structured Hybrid Attention Mask (row-major [Q, N_KV]):
//   - Prefix [0 .. n_past - 1]: visible to ALL V + D query tokens (0.0f).
//   - Verify block [n_past .. n_past + V - 1]: strictly lower-triangular causal
//     (j <= i -> 0.0f, j > i -> -inf) and NEVER attends to the draft block (-inf).
//   - Draft block [n_past + V .. n_past + V + D - 1]: attends to prefix [0 .. n_past - 1],
//     attends to configurable verify anchor prefix [n_past .. n_past + V_k - 1], and attends
//     bidirectionally to all D tokens within the draft block (0.0f).
//
// Single-Pass Step State Machine:
//   - Verifies V verify-block tokens (anchor + V-1 candidates) under strict lossless or
//     optional JuDi KL-relaxed verification, emitting 1..V tokens (accepted drafts + bonus).
//   - Computes exact O(1) KV commit/rollback range: keep [0, n_past + n_accepted), drop
//     rejected verify cells and temporary draft KV cells in O(1).
//   - Extracts the next D parallel draft tokens from the draft-block logits of the SAME pass.
//   - Integrates S2D2 training-free confidence-gated adaptive block-size control so TiDAR
//     works both with a LoRA-adapted model and safely degrades toward AR (D_next -> 1).

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// =================================================================================================
// Verification Modes & Configuration
// =================================================================================================

typedef enum llama_tidar_verify_mode {
    // Exact lossless verification: greedy argmax when temperature <= 0, or exact Leviathan /
    // deterministic-draft rejection sampling when temperature > 0.
    LLAMA_TIDAR_VERIFY_STRICT  = 0,
    // Optional JuDi KL-relaxed verification: accepts candidates within `judi_kl_threshold`
    // (KL(p_target || q_draft) when draft probs are provided, or NLL gap log(p_max / p_cand)).
    LLAMA_TIDAR_VERIFY_JUDI_KL = 1,
} llama_tidar_verify_mode;

typedef struct llama_tidar_s2d2_config {
    bool    enabled;               // enable adaptive S2D2 block-size scaling (default: true)
    bool    training_free_mode;    // stricter gating & fast fallback to d_min=1 on low accept
    int32_t d_min;                 // minimum draft block size (default: 1)
    int32_t d_max;                 // maximum draft block size (default: 16)
    int32_t d_init;                // initial draft block size (default: 4)
    float   ewma_alpha;            // EWMA smoothing factor in (0, 1] (default: 0.30f)
    float   high_conf_threshold;   // mean draft confidence to allow expansion (default: 0.75f)
    float   low_conf_threshold;    // mean draft confidence triggering shrink (default: 0.40f)
    float   high_accept_threshold; // acceptance rate to allow expansion (default: 0.70f)
    float   low_accept_threshold;  // acceptance rate triggering shrink (default: 0.35f)
    float   token_conf_gate;       // per-token confidence cutoff (0 = disabled; >0 truncates draft)
    int32_t expand_step;           // additive block-size increment on high confidence (default: 2)
    int32_t expand_streak_req;     // consecutive high steps required before expanding (default: 2)
    float   shrink_factor;         // multiplicative shrink factor in (0, 1) (default: 0.50f)
} llama_tidar_s2d2_config;

typedef struct llama_tidar_s2d2_state {
    llama_tidar_s2d2_config cfg;
    int32_t  current_d;
    float    ewma_accept;
    float    ewma_conf;
    int32_t  expand_streak;
    int32_t  low_streak;
    int32_t  zero_accept_streak;
    uint64_t n_updates;
} llama_tidar_s2d2_state;

typedef struct llama_tidar_config {
    int32_t                      n_vocab;              // vocabulary size (required > 0)
    llama_token             mask_token_id;        // [MASK] token ID for draft block
    llama_tidar_verify_mode verify_mode;          // STRICT or JUDI_KL
    float                        temperature;          // <= 0.0f: greedy; > 0.0f: stochastic
    float                        draft_temperature;    // <= 0.0f: greedy draft; > 0.0f: stochastic
    float                        judi_kl_threshold;    // max KL/NLL gap in nats (<= 0 => strict)
    float                        judi_min_target_prob; // min p_target(cand) for JuDi accept
    int32_t                      verify_anchor_len;    // < 0: full V; >= 0: speculative V_k prefix
    uint64_t                     seed;                 // deterministic PRNG seed
    llama_tidar_s2d2_config s2d2;                 // S2D2 adaptive block-size controller config
} llama_tidar_config;

typedef struct llama_tidar_stats {
    uint64_t total_steps;
    uint64_t total_verify_tokens;
    uint64_t total_draft_candidates;
    uint64_t total_draft_accepted;
    uint64_t total_emitted;
    uint64_t total_judi_relaxed_accepts;
    uint64_t total_kv_cells_dropped;
    double   mean_accept_rate;
    double   mean_emitted_per_step;
    double   mean_draft_confidence;
    int32_t  current_d;
} llama_tidar_stats;

typedef struct llama_tidar_step_result {
    int32_t          n_verify;                 // input V (anchor + candidates)
    int32_t          n_draft_in;               // input D (draft mask tokens in this pass)
    int32_t          n_draft_candidates;       // V - 1 candidates verified
    int32_t          n_draft_accepted;         // accepted draft candidates in [0, V - 1]
    int32_t          n_accepted;               // verify tokens committed to KV (1 + n_draft_accepted)
    int32_t          n_emitted;                // emitted tokens (n_draft_accepted + 1 bonus)
    llama_token bonus_token;              // bonus/corrected token (next step's anchor)
    int32_t          kv_keep_start;            // always 0
    int32_t          kv_keep_len;              // exact KV commit length: n_past + n_accepted
    int32_t          kv_drop_start;            // first KV cell dropped: n_past + n_accepted
    int32_t          kv_drop_verify;           // rejected verify KV cells: n_verify - n_accepted
    int32_t          kv_drop_draft;            // temporary draft KV cells: n_draft_in
    int32_t          kv_drop_total;            // total KV cells dropped in O(1)
    int32_t          n_next_draft;             // draft tokens written to out_next_draft
    int32_t          next_draft_block_size;    // S2D2-recommended D_next for the next forward pass
    float            mean_draft_confidence;    // mean top-1 softmax probability in draft block
    float            mean_verify_kl;           // mean KL/NLL divergence on verified candidates
    int32_t          judi_relaxed_accepts;     // candidates accepted via JuDi KL relaxation
    bool             draft_conditioning_exact; // true iff draft saw no rejected verify tokens
    bool             all_accepted;             // true iff n_draft_accepted == n_draft_candidates
} llama_tidar_step_result;

struct llama_tidar_state;
typedef struct llama_tidar_state llama_tidar_state;

// =================================================================================================
// Default Configs & IEEE-754 Half-Precision Conversion Helpers
// =================================================================================================

LLAMA_API llama_tidar_s2d2_config llama_tidar_s2d2_default_config(
        bool training_free_mode);

LLAMA_API llama_tidar_config llama_tidar_default_config(
        int32_t          n_vocab,
        llama_token mask_token_id,
        bool             training_free_mode);

LLAMA_API ggml_fp16_t llama_tidar_fp32_to_fp16(float x);
LLAMA_API float       llama_tidar_fp16_to_fp32(ggml_fp16_t h);

// =================================================================================================
// Structured Hybrid Attention Mask & Batch Builders
// =================================================================================================

// Build the exact TiDAR single-forward hybrid attention mask in F32.
//
// Shape: row-major [Q, N_KV] where Q = n_verify + n_draft, N_KV = n_past + n_verify + n_draft.
//   - verify_anchor_len < 0  => draft block attends to all n_verify tokens.
//   - 0 <= verify_anchor_len <= n_verify => draft block attends to verify prefix [0..V_k-1].
// Returns false on invalid arguments (negative dims, Q <= 0, verify_anchor_len > n_verify, NULL).
LLAMA_API bool llama_tidar_build_mask_f32(
        int32_t n_past,
        int32_t n_verify,
        int32_t n_draft,
        int32_t verify_anchor_len,
        float * out_mask);

// Build the exact TiDAR single-forward hybrid attention mask in IEEE-754 F16 (ggml_fp16_t).
// Uses 0x0000 for 0.0f (visible) and 0xFC00 for -INFINITY (masked).
LLAMA_API bool llama_tidar_build_mask_f16(
        int32_t       n_past,
        int32_t       n_verify,
        int32_t       n_draft,
        int32_t       verify_anchor_len,
        ggml_fp16_t * out_mask);

// Build RoPE position IDs for the single-forward batch [verify (V) | draft (D)].
//   - Verify token i (0 <= i < V):   pos = n_past + i
//   - Draft token  d (0 <= d < D):   pos = n_past + eff_anchor + d
//     where eff_anchor = (verify_anchor_len < 0) ? n_verify : verify_anchor_len.
LLAMA_API bool llama_tidar_build_positions(
        int32_t          n_past,
        int32_t          n_verify,
        int32_t          n_draft,
        int32_t          verify_anchor_len,
        llama_pos * out_positions);

// Assemble tokens, positions, and optional F32/F16 mask for a single-forward TiDAR batch:
//   out_tokens[0]            = anchor_token
//   out_tokens[1 .. V - 1]   = candidate_tokens[0 .. n_candidates - 1]  (V = 1 + n_candidates)
//   out_tokens[V .. V+D - 1] = mask_token_id
// out_mask_f32 and out_mask_f16 are independently optional (pass NULL to skip).
LLAMA_API bool llama_tidar_prepare_batch(
        int32_t                  n_past,
        llama_token         anchor_token,
        const llama_token * candidate_tokens,
        int32_t                  n_candidates,
        int32_t                  n_draft,
        llama_token         mask_token_id,
        int32_t                  verify_anchor_len,
        llama_token       * out_tokens,
        llama_pos         * out_positions,
        float                  * out_mask_f32,
        ggml_fp16_t            * out_mask_f16);

// =================================================================================================
// S2D2 Training-Free Confidence-Gated Adaptive Block-Size Controller
// =================================================================================================

LLAMA_API bool llama_tidar_s2d2_init(
        llama_tidar_s2d2_state        * s2d2,
        const llama_tidar_s2d2_config * cfg);

LLAMA_API void llama_tidar_s2d2_reset(llama_tidar_s2d2_state * s2d2);

// Update S2D2 controller with step acceptance ratio (`< 0.0f` if no candidates were verified)
// and mean draft confidence in [0, 1]. Returns updated D_next in [d_min, d_max].
LLAMA_API int32_t llama_tidar_s2d2_update(
        llama_tidar_s2d2_state * s2d2,
        float                         accept_ratio,
        float                         mean_draft_confidence);

// =================================================================================================
// TiDAR Single-Pass Step State Machine
// =================================================================================================

LLAMA_API llama_tidar_state * llama_tidar_create(
        const llama_tidar_config * cfg);

LLAMA_API void llama_tidar_destroy(llama_tidar_state * state);

LLAMA_API void llama_tidar_reset(llama_tidar_state * state);

LLAMA_API int32_t llama_tidar_get_block_size(const llama_tidar_state * state);

LLAMA_API bool llama_tidar_get_stats(
        const llama_tidar_state * state,
        llama_tidar_stats       * out_stats);

// Execute one TiDAR single-pass verify + draft extraction step.
//
// Parameters:
//   state                : TiDAR engine state
//   n_past               : committed KV length prior to this forward pass (>= 0)
//   verify_tokens        : [anchor, cand_0, ..., cand_{V-2}] of length n_verify (V >= 1)
//   n_verify             : number of verify tokens V >= 1
//   n_draft              : number of draft mask tokens D >= 0 in the forward pass
//   verify_anchor_len    : verify anchor prefix seen by draft (< 0 => full n_verify)
//   logits               : flat [(n_verify + n_draft) * n_vocab] logits from ONE forward pass
//   prev_draft_probs     : optional [(n_verify - 1) * n_vocab] normalized draft probs from t-1
//   out_emitted          : output buffer for emitted tokens (capacity >= n_verify)
//   max_emitted          : capacity of out_emitted
//   out_next_draft       : output buffer for parallel draft tokens (may be NULL if n_draft == 0)
//   max_next_draft       : capacity of out_next_draft
//   out_next_draft_probs : optional [n_draft * n_vocab] output draft softmax probs (may be NULL)
//   out_result           : required step metadata (KV commit range, acceptance counts, S2D2 D_next)
//
// Returns true on success.
LLAMA_API bool llama_tidar_step(
        llama_tidar_state       * state,
        int32_t                        n_past,
        const llama_token       * verify_tokens,
        int32_t                        n_verify,
        int32_t                        n_draft,
        int32_t                        verify_anchor_len,
        const float                  * logits,
        const float                  * prev_draft_probs,
        llama_token             * out_emitted,
        int32_t                        max_emitted,
        llama_token             * out_next_draft,
        int32_t                        max_next_draft,
        float                        * out_next_draft_probs,
        llama_tidar_step_result * out_result);

#ifdef __cplusplus
}
#endif
