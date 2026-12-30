#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <mutex>
#include <unordered_map>
#include <vector>

//
// Llama Hybrid-CLS-v3: Dual-Mode DeepConf Reasoning Compression
//
// Builds directly on top of `llama_confidence_stats` and
// `llama_deepconf_calibrate_threshold` from `common/sampling.h`:
//
//   Mode 1 - Single-Stream <think> Confidence Brake:
//     Monitors sliding-window confidence convergence AND repetition/overthinking loops
//     inside <think>...</think> blocks. Once `think_tokens >= min_think_tokens`, triggers
//     clean `</think>` closing transition injection and reports `deepconf_tokens_saved`.
//
//   Mode 2 - Parallel Best-of-N Mid-Flight Branch Pruning:
//     Tracks per-branch running min_group_conf (C_least), normalizes eta (both fraction
//     0.25 and percentage 25.0), calibrates online threshold after warmup branches via
//     `llama_deepconf_calibrate_threshold`, and prunes low-confidence sibling slots
//     mid-flight to save GPU compute.
//

// Normalize eta whether supplied as a fraction in (0, 1] (e.g. 0.25 -> 25%) or percentage (e.g. 25.0 -> 25%).
float llama_deepconf_normalize_eta_pct(float eta);

// Read opt-in single-stream brake threshold from env `LLAMA_DEEPCONF_BRAKE`
// ("1"/"true" -> 0.85f, numeric value -> parsed float, unset/"0" -> 0.0f disabled).
float llama_deepconf_brake_threshold_from_env();

//
// Mode 1: Single-Stream <think> Confidence Brake
//

struct llama_deepconf_brake_config {
    float   brake_threshold    = 0.0f;  // 0 = disabled; (0,1] = normalized conf scale, >1 = raw DeepConf C_G scale
    int32_t min_think_tokens   = 128;   // brake MUST NEVER trigger before this many tokens inside <think>
    int32_t convergence_window = 32;    // sliding window width for convergence variance check
    int32_t max_think_budget   = 1024;  // reference budget for estimating deepconf_tokens_saved
    float   max_rel_stddev     = 0.12f; // max relative stddev in convergence window to qualify as converged
    int32_t loop_ngram_len     = 6;     // token n-gram length for overthinking loop detection
    int32_t loop_repeat_limit  = 3;     // consecutive/recent repeats triggering loop brake
};

struct llama_deepconf_brake_status {
    bool        enabled              = false;
    bool        in_think             = false;
    bool        brake_triggered      = false;
    bool        inject_close_think   = false; // true on the exact token where </think> should be forced
    std::string brake_reason         = "none"; // "none" | "confidence_converged" | "think_loop_detected"
    int32_t     think_tokens         = 0;
    int32_t     think_tokens_at_brake = 0;
    int32_t     tokens_saved         = 0;
    float       window_mean_conf     = 0.0f;
    float       window_norm_conf     = 0.0f;
    float       window_rel_stddev    = 0.0f;
    int32_t     loop_hits            = 0;
};

class llama_deepconf_think_brake {
public:
    llama_deepconf_think_brake() = default;
    explicit llama_deepconf_think_brake(const llama_deepconf_brake_config & cfg);

    void configure(const llama_deepconf_brake_config & cfg);
    void reset();

    bool is_enabled() const { return cfg_.brake_threshold > 0.0f; }
    bool is_in_think() const { return in_think_; }
    bool triggered() const { return triggered_; }

    // Set initial in-think state (e.g. when chat template prefilled `<think>\n` in the prompt).
    void set_in_think(bool v) { in_think_ = v; }

    // Observe one newly generated token + its DeepConf confidence metrics from `llama_confidence_stats`.
    // Returns updated status (`inject_close_think == true` on the triggering step).
    llama_deepconf_brake_status observe(
            int32_t             token_id,
            const std::string & token_piece,
            float               token_conf,
            float               group_conf,
            bool                conf_active = true);

    // Explicitly account for an additional token skipped after the brake fired (e.g. in replay/bench).
    void record_saved_tokens(int32_t n);

    llama_deepconf_brake_status status() const;

private:
    llama_deepconf_brake_config cfg_;
    bool                             in_think_             = false;
    bool                             triggered_            = false;
    bool                             closed_after_trigger_ = false;
    std::string                      brake_reason_         = "none";
    int32_t                          think_tokens_         = 0;
    int32_t                          think_tokens_at_brake_ = 0;
    int32_t                          tokens_saved_         = 0;
    int32_t                          loop_hits_            = 0;
    float                            last_win_mean_        = 0.0f;
    float                            last_win_norm_        = 0.0f;
    float                            last_win_rel_std_     = 0.0f;

    std::string                      tag_tail_;       // rolling piece tail to detect split `<think>` / `</think>`
    std::deque<float>                conf_window_;
    std::deque<int32_t>              recent_tokens_;
    std::unordered_map<uint64_t, int32_t> ngram_counts_;

    bool detect_token_loop_locked();
};

//
// Mode 2: Parallel Best-of-N Mid-Flight Branch Pruning Coordinator
//

struct llama_deepconf_branch_info {
    int     branch_id      = -1;
    int32_t n_tokens       = 0;
    float   group_conf     = 0.0f;
    float   min_group_conf = 0.0f;
    bool    has_conf       = false;
    bool    finished       = false;
    bool    pruned         = false;
};

struct llama_deepconf_group_summary {
    int32_t total_branches       = 0;
    int32_t warmup_target        = 0;
    int32_t finished_branches    = 0;
    int32_t pruned_branches      = 0;
    int32_t active_branches      = 0;
    bool    calibrated           = false;
    float   eta_pct              = 0.0f;
    float   calibrated_threshold = 0.0f;
    int32_t tokens_saved_est     = 0;
};

class llama_deepconf_branch_coordinator {
public:
    using calibrate_fn_t = std::function<float(const std::vector<float> &, float)>;

    llama_deepconf_branch_coordinator() = default;
    llama_deepconf_branch_coordinator(
            int32_t total_branches,
            float   eta,
            int32_t warmup_branches = 0,
            int32_t min_tokens_before_prune = 16);

    void configure(
            int32_t total_branches,
            float   eta,
            int32_t warmup_branches = 0,
            int32_t min_tokens_before_prune = 16);

    void register_branch(int branch_id);

    // Update live running confidence for an active branch; returns true if this branch
    // should be pruned mid-flight now.
    bool update_branch(
            int     branch_id,
            int32_t n_tokens,
            float   group_conf,
            float   min_group_conf);

    // Mark a branch finished and, if warmup target is reached, calibrate the online threshold
    // using `calibrator` (pass `llama_deepconf_calibrate_threshold` from common/sampling.h).
    // Populates `out_newly_pruned_branches` with active sibling branch IDs that immediately fall
    // below the newly calibrated threshold.
    bool finish_branch(
            int                branch_id,
            int32_t            n_tokens,
            float              min_group_conf,
            bool               was_pruned,
            std::vector<int> & out_newly_pruned_branches,
            calibrate_fn_t     calibrator = nullptr);

    // Online mid-flight calibration when >= warmup_target active branches have generated at least
    // `min_warmup_tokens` (enables pruning even when all N branches decode in lockstep!).
    bool try_calibrate_online(
            int32_t            min_warmup_tokens,
            std::vector<int> & out_newly_pruned_branches,
            calibrate_fn_t     calibrator = nullptr);

    bool  is_calibrated() const { std::lock_guard<std::mutex> lk(mtx_); return calibrated_; }
    float calibrated_threshold() const { std::lock_guard<std::mutex> lk(mtx_); return calibrated_threshold_; }
    float eta_pct() const { std::lock_guard<std::mutex> lk(mtx_); return eta_pct_; }

    llama_deepconf_group_summary summary() const;

private:
    mutable std::mutex mtx_;
    int32_t total_branches_          = 1;
    int32_t warmup_target_           = 1;
    int32_t min_tokens_before_prune_ = 16;
    float   eta_pct_                 = 0.0f;
    bool    calibrated_              = false;
    float   calibrated_threshold_    = 0.0f;
    int32_t max_finished_tokens_     = 0;

    std::vector<float>                                  warmup_min_confs_;
    std::unordered_map<int, llama_deepconf_branch_info> branches_;

    static float default_calibrate(const std::vector<float> & confs, float eta_pct);
    void collect_prunable_active_branches(std::vector<int> & out_pruned);
};
