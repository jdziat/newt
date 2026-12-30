#pragma once

// ============================================================================
// Newt Frontier RLVR v2 Engine: SDPO + GSPO + CISPO + TTRL
//
// Components:
//   1. Rich Feedback Capture & Sanitization (ANSI/NUL strip, head+tail bounded
//      truncation preserving final AssertionError / compiler diagnostics).
//   2. SDPO (arXiv:2601.20802) Self-Conditioned Teacher Prompt builder, exact
//      per-token Forward/Reverse/JS KL distillation loss & analytical student
//      gradients, and logprob-only token-aligned advantage shaping.
//   3. GSPO (Group Sequence Policy Optimization) exact length-normalized
//      sequence geometric-mean IS ratio & surrogate eliminating MoE router
//      token-level variance spikes.
//   4. CISPO (Clipped Importance Sampling Policy Optimization) detached
//      clipped IS weight preserving non-zero bounded gradients on clipped
//      rare reasoning tokens.
//   5. Unified per-step weight & telemetry engine covering DAPO, SDPO, GSPO,
//      CISPO, SDPO_GSPO, and TTRL.
//   6. TTRL (Test-Time Reinforcement Learning) unsupervised majority-vote
//      consensus engine with canonical answer extraction, tie/threshold
//      rejection, zero-mean group advantage normalization, and entropy-aware
//      confidence scoring.
// ============================================================================

#include "llama.h"

#ifdef __cplusplus

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// ----------------------------------------------------------------------------
// Mode & Configuration Enums
// ----------------------------------------------------------------------------

enum llama_rlvr_v2_mode : uint32_t {
    LLAMA_RLVR_V2_DAPO       = 0,
    LLAMA_RLVR_V2_SDPO       = 1,
    LLAMA_RLVR_V2_GSPO       = 2,
    LLAMA_RLVR_V2_CISPO      = 3,
    LLAMA_RLVR_V2_SDPO_GSPO  = 4,
    LLAMA_RLVR_V2_TTRL       = 5,
    LLAMA_RLVR_V2_SDPO_CISPO = 6,
};

enum llama_sdpo_kl_mode : uint32_t {
    LLAMA_SDPO_KL_FORWARD = 0, // KL(p_teacher || p_student)
    LLAMA_SDPO_KL_REVERSE = 1, // KL(p_student || p_teacher)
    LLAMA_SDPO_KL_JS      = 2, // Symmetric Jensen-Shannon divergence
};

LLAMA_API bool         llama_rlvr_v2_mode_from_str(const char * s, llama_rlvr_v2_mode & out);
LLAMA_API const char * llama_rlvr_v2_mode_name(llama_rlvr_v2_mode mode);
LLAMA_API bool         llama_rlvr_mode_uses_sdpo(llama_rlvr_v2_mode mode);

LLAMA_API bool         llama_sdpo_kl_mode_from_str(const char * s, llama_sdpo_kl_mode & out);
LLAMA_API const char * llama_sdpo_kl_mode_name(llama_sdpo_kl_mode mode);

// ----------------------------------------------------------------------------
// 1. Rich Feedback Sanitization & SDPO Self-Conditioned Teacher Prompt
// ----------------------------------------------------------------------------

// Strip NUL bytes and ANSI escape sequences, normalize CRLF, and bound output
// to `max_bytes` (default 8192 B) by preserving head (~25%) + "\n...[truncated]...\n"
// + tail (~75%) so final AssertionError / compiler errors are never lost.
LLAMA_API std::string llama_sdpo_sanitize_feedback(
    const std::string & raw_feedback,
    size_t              max_bytes = 8192);

struct llama_sdpo_prompt_cfg {
    size_t      max_feedback_bytes = 8192;
    std::string reflection_instruction; // uses built-in concise default when empty
};

LLAMA_API std::string llama_sdpo_build_teacher_prompt(
    const std::string                & original_prompt,
    const std::string                & verifier_feedback,
    const llama_sdpo_prompt_cfg & cfg = llama_sdpo_prompt_cfg());

// ----------------------------------------------------------------------------
// 2. SDPO Per-Token KL Distillation Loss, Exact Gradients & Advantage Shaping
// ----------------------------------------------------------------------------

struct llama_sdpo_kl_cfg {
    llama_sdpo_kl_mode kl_mode    = LLAMA_SDPO_KL_REVERSE;
    float                   sdpo_alpha = 0.5f;   // distillation weight / blend factor
    float                   sdpo_temp  = 1.0f;   // softmax temperature T (> 0)
    float                   kl_clip    = 5.0f;   // symmetric clamp for logprob advantage shaping
    float                   min_prob   = 1e-12f; // underflow floor
};

struct llama_sdpo_token_kl_result {
    float              loss         = 0.0f; // sdpo_alpha * T^2 * D(p_teacher, p_student)
    float              raw_kl       = 0.0f; // unweighted D(p_teacher, p_student) >= 0
    std::vector<float> grad_student;        // exact d(loss) / d(log_p_student[k]), size n_bins
    bool               valid        = false;
};

// Computes exact per-token KL distillation loss and exact gradient wrt log_p_student
// over full or sparse top-K distributions with temperature T and weight sdpo_alpha.
// Non-finite inputs return valid=false with zero loss and zero gradients.
LLAMA_API llama_sdpo_token_kl_result llama_sdpo_compute_token_kl(
    const float                  * log_p_teacher,
    const float                  * log_p_student,
    size_t                         n_bins,
    const llama_sdpo_kl_cfg & cfg = llama_sdpo_kl_cfg());

// Sequence-level token-aligned advantage shaping for logprob-only RLVR loops:
//   adv_t = (1 - alpha) * scalar_adv + alpha * clamp((log_p_teacher[t] - log_p_student[t]) / T, -kl_clip, +kl_clip)
LLAMA_API std::vector<float> llama_sdpo_shape_token_advantages(
    float                          scalar_adv,
    const float                  * log_p_teacher,
    const float                  * log_p_student,
    size_t                         n_tokens,
    const llama_sdpo_kl_cfg & cfg             = llama_sdpo_kl_cfg(),
    float                        * out_mean_kl     = nullptr);

// ----------------------------------------------------------------------------
// 3. GSPO (Group Sequence Policy Optimization) & CISPO
// ----------------------------------------------------------------------------

// Exact length-normalized sequence geometric mean IS ratio:
//   exp(clamp((1/L) * sum_t (logp_cur[t] - logp_old[t]), -log_ratio_clamp, +log_ratio_clamp))
LLAMA_API float llama_gspo_sequence_ratio(
    const float * logp_cur,
    const float * logp_old,
    size_t        n_tokens,
    float         log_ratio_clamp = 10.0f);

struct llama_gspo_result {
    float seq_ratio      = 1.0f;
    float clipped_ratio  = 1.0f;
    float surrogate_loss = 0.0f; // -min(seq_ratio * adv, clipped_ratio * adv)
    float grad_scale     = 0.0f; // -seq_ratio * adv if unclipped, else 0.0f
    bool  clipped        = false;
};

LLAMA_API llama_gspo_result llama_gspo_sequence_surrogate(
    const float * logp_cur,
    const float * logp_old,
    size_t        n_tokens,
    float         advantage,
    float         eps_low         = 0.20f,
    float         eps_high        = 0.28f,
    float         log_ratio_clamp = 10.0f);

struct llama_cispo_token_result {
    float raw_ratio      = 1.0f; // exp(clamp(logp_cur - logp_old, -20, +20))
    float clipped_weight = 1.0f; // w_t = clamp(raw_ratio, 1 - eps_low, 1 + eps_high)
    float loss           = 0.0f; // -sg(w_t) * advantage * logp_cur
    float grad_logp_cur  = 0.0f; // -w_t * advantage (non-zero even when clipped)
    bool  clipped        = false;
};

LLAMA_API llama_cispo_token_result llama_cispo_token_loss(
    float logp_cur,
    float logp_old,
    float advantage,
    float eps_low  = 0.20f,
    float eps_high = 0.28f);

// ----------------------------------------------------------------------------
// 4. Unified RLVR v2 Step Weights & Per-Step Telemetry
// ----------------------------------------------------------------------------

struct llama_rlvr_step_cfg {
    llama_rlvr_v2_mode mode            = LLAMA_RLVR_V2_DAPO;
    llama_sdpo_kl_cfg  sdpo_cfg;
    float                   eps_low         = 0.20f;
    float                   eps_high        = 0.28f;
    float                   log_ratio_clamp = 10.0f;
    float                   adv_clip        = 2.5f;
};

struct llama_rlvr_step_telemetry {
    float  mean_seq_ratio      = 1.0f;
    float  clip_frac           = 0.0f;
    float  mean_sdpo_kl        = 0.0f;
    float  effective_grad_norm = 0.0f;
    size_t active_tokens       = 0;
};

struct llama_rlvr_step_weights {
    std::vector<float>             is_weights;    // [T] per-token effective IS grad multiplier (0 on masked or pessimistically clipped DAPO/GSPO; clamped non-zero for CISPO)
    std::vector<float>             shaped_adv;    // [T] per-token advantage (includes SDPO shaping when enabled)
    std::vector<float>             effective_adv; // [T] is_weights[t] * shaped_adv[t] (exact analytical gradient multiplier wrt logp_cur)
    std::vector<float>             seq_ratios;    // [B] sequence-level geometric mean ratio per sequence
    llama_rlvr_step_telemetry telemetry;
};

// Computes per-token IS weights, shaped advantages, effective gradient multipliers, and telemetry:
//   - DAPO / SDPO / TTRL: token-level pessimistic PPO clip-higher (w_t = 0 when pessimistically clipped, else r_t).
//   - GSPO / SDPO_GSPO:   sequence-level pessimistic PPO clip-higher aligned with llama_gspo_sequence_surrogate
//                         (w_t = 0 when (adv_t > 0 && seq_r > 1 + eps_high) || (adv_t < 0 && seq_r < 1 - eps_low),
//                          else uniform w_t = seq_r across the sequence).
//   - CISPO / SDPO_CISPO: detached token-level clipped IS weight w_t = clamp(r_t, 1 - eps_low, 1 + eps_high)
//                         (always non-zero even when clipped, preserving signal on rare reasoning tokens).
LLAMA_API llama_rlvr_step_weights llama_rlvr_compute_step_weights(
    const std::vector<float>       & logp_cur,
    const std::vector<float>       & logp_old,
    const std::vector<float>       & scalar_seq_adv,
    const std::vector<float>       & token_mask,
    const std::vector<size_t>      & seq_offsets,
    const std::vector<float>       * logp_teacher = nullptr,
    const llama_rlvr_step_cfg & cfg          = llama_rlvr_step_cfg());

// ----------------------------------------------------------------------------
// 4B. RLVR Group Filtering & SDPO Zero-Variance Bypass
// ----------------------------------------------------------------------------

struct llama_rlvr_group_item {
    bool  passed       = false;
    float reward       = 0.0f;
    bool  truncated    = false;
    bool  has_feedback = false;
};

struct llama_rlvr_group_filter_cfg {
    llama_rlvr_v2_mode mode              = LLAMA_RLVR_V2_DAPO;
    float                   keep_all_pass_adv = 0.25f;
    bool                    mask_overlong     = true;
    float                   adv_clip          = 2.5f;
    bool                    hard_only         = false; // skip trivial all-pass (pass_rate >= 1.0) groups
};

struct llama_rlvr_group_filter_result {
    std::vector<bool>  keep;        // [G] trace participates in backward pass
    std::vector<bool>  sdpo_only;   // [G] kept solely for dense SDPO KL (scalar advantage = 0.0f)
    std::vector<float> advantage;   // [G] scalar policy-gradient advantage
    size_t             n_kept                   = 0;
    size_t             n_sdpo_kept              = 0;
    size_t             n_pass                   = 0;
    double             mean_reward              = 0.0;
    double             std_reward               = 0.0;
    bool               is_hard_informative      = false; // true for mixed (0<pass<G) or 0%-pass w/ SDPO/partial-test signal
    bool               skipped_trivial_all_pass = false; // true when hard_only skipped a 100%-pass group
};

// Filters a G-rollout task group and assigns scalar advantages:
//   - Pure DAPO/GSPO/CISPO: skips 0%-pass zero-variance groups and overlong truncated traces.
//   - SDPO modes (sdpo, sdpo-gspo, sdpo-cispo): NEVER skips 0%-pass groups when verifier feedback
//     is present; sets scalar advantage to 0.0f and keeps feedback-bearing traces so dense per-token
//     teacher-student KL updates run even when reward variance is zero or rollouts hit max_gen.
//   - hard_only=true: skips trivial 100%-pass groups and flags Hard informative groups accurately.
LLAMA_API llama_rlvr_group_filter_result llama_rlvr_filter_group(
    const std::vector<llama_rlvr_group_item> & items,
    const llama_rlvr_group_filter_cfg        & cfg = llama_rlvr_group_filter_cfg());

// Within-group pass-conciseness reward shaper:
//   - Applies ONLY among passing rollouts (passed_flags[i] == true) when >= 2 rollouts pass
//     with differing token counts (max_pass_len > min_pass_len) and weight > 0.
//   - Computes len_norm = (max_pass_len - len[i]) / max(1, max_pass_len - min_pass_len) in [0, 1]
//     and updates rewards[i] = max(0.75f, rewards[i] + weight * (len_norm - 0.5f)).
//   - Failing/partial rollouts are never modified; passing rollouts always stay >= 0.75f.
//   - Returns the number of passing rollouts adjusted (0 if skipped).
LLAMA_API size_t llama_rlvr_apply_pass_conciseness(
    std::vector<float>      & rewards,
    const std::vector<bool> & passed_flags,
    const std::vector<int>  & gen_token_counts,
    float                     weight);

// ----------------------------------------------------------------------------
// 5. TTRL (Test-Time Reinforcement Learning) Majority-Vote Engine
// ----------------------------------------------------------------------------

struct llama_ttrl_cfg {
    float min_consensus = 0.4f;
    float adv_clip      = 2.5f;
    float adv_eps       = 1e-6f;
    bool  reject_ties   = true;
};

struct llama_ttrl_group_result {
    std::vector<std::string> extracted_answers;
    std::vector<float>       rewards;
    std::vector<float>       advantages;
    std::string              consensus_answer;
    size_t                   mode_count      = 0;
    float                    consensus_ratio = 0.0f;
    float                    entropy         = 0.0f;
    float                    confidence      = 0.0f;
    bool                     has_tie         = false;
    bool                     accepted        = false;
};

LLAMA_API std::string llama_ttrl_extract_canonical_answer(const std::string & completion);

LLAMA_API llama_ttrl_group_result llama_ttrl_score_group(
    const std::vector<std::string> & completions,
    const llama_ttrl_cfg      & cfg = llama_ttrl_cfg());

#endif // __cplusplus
