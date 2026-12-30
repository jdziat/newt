#include "llama-deepconf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace {

uint64_t hash_ngram(const std::deque<int32_t> & toks, size_t start, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        const uint32_t v = static_cast<uint32_t>(toks[start + i]);
        h ^= (v & 0xFFu);         h *= 1099511628211ULL;
        h ^= ((v >> 8) & 0xFFu);  h *= 1099511628211ULL;
        h ^= ((v >> 16) & 0xFFu); h *= 1099511628211ULL;
        h ^= ((v >> 24) & 0xFFu); h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

float llama_deepconf_normalize_eta_pct(float eta) {
    if (!std::isfinite(eta) || !(eta > 0.0f)) {
        return 0.0f;
    }
    if (eta <= 1.0f) {
        return std::clamp(eta * 100.0f, 1.0f, 100.0f);
    }
    return std::clamp(eta, 1.0f, 100.0f);
}

float llama_deepconf_brake_threshold_from_env() {
    const char * raw = std::getenv("LLAMA_DEEPCONF_BRAKE");
    if (!raw || raw[0] == '\0') {
        return 0.0f;
    }
    std::string s(raw);
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (s == "0" || s == "false" || s == "no" || s == "off") {
        return 0.0f;
    }
    if (s == "1" || s == "true" || s == "yes" || s == "on") {
        return 0.85f;
    }
    char * end = nullptr;
    float v = std::strtof(raw, &end);
    if (end && end != raw && std::isfinite(v) && v > 0.0f) {
        return v;
    }
    return 0.0f;
}

//
// Mode 1: Single-Stream <think> Confidence Brake
//

llama_deepconf_think_brake::llama_deepconf_think_brake(const llama_deepconf_brake_config & cfg) {
    configure(cfg);
}

void llama_deepconf_think_brake::configure(const llama_deepconf_brake_config & cfg) {
    cfg_ = cfg;
    if (!std::isfinite(cfg_.brake_threshold) || cfg_.brake_threshold < 0.0f) {
        cfg_.brake_threshold = 0.0f;
    }
    cfg_.min_think_tokens   = std::max<int32_t>(1, cfg_.min_think_tokens);
    cfg_.convergence_window = std::clamp<int32_t>(cfg_.convergence_window, 4, 2048);
    cfg_.max_think_budget   = std::max<int32_t>(cfg_.min_think_tokens, cfg_.max_think_budget);
    cfg_.max_rel_stddev     = std::clamp(std::isfinite(cfg_.max_rel_stddev) ? cfg_.max_rel_stddev : 0.12f, 0.005f, 1.0f);
    cfg_.loop_ngram_len     = std::clamp<int32_t>(cfg_.loop_ngram_len, 3, 32);
    cfg_.loop_repeat_limit  = std::clamp<int32_t>(cfg_.loop_repeat_limit, 2, 16);
    reset();
}

void llama_deepconf_think_brake::reset() {
    in_think_              = false;
    triggered_             = false;
    closed_after_trigger_  = false;
    brake_reason_          = "none";
    think_tokens_          = 0;
    think_tokens_at_brake_ = 0;
    tokens_saved_          = 0;
    loop_hits_             = 0;
    last_win_mean_         = 0.0f;
    last_win_norm_         = 0.0f;
    last_win_rel_std_      = 0.0f;
    tag_tail_.clear();
    conf_window_.clear();
    recent_tokens_.clear();
    ngram_counts_.clear();
}

bool llama_deepconf_think_brake::detect_token_loop_locked() {
    const size_t n = recent_tokens_.size();
    const size_t k = static_cast<size_t>(cfg_.loop_ngram_len);
    if (n < k) {
        return false;
    }

    // 1. Exact periodic suffix cycle check: period p in [4, 48] repeated >= loop_repeat_limit times
    const size_t max_p = std::min<size_t>(48u, n / static_cast<size_t>(cfg_.loop_repeat_limit));
    for (size_t p = 4; p <= max_p; ++p) {
        const size_t reps = static_cast<size_t>(cfg_.loop_repeat_limit);
        bool match = true;
        for (size_t r = 1; r < reps && match; ++r) {
            const size_t base_a = n - p;
            const size_t base_b = n - (r + 1u) * p;
            for (size_t i = 0; i < p; ++i) {
                if (recent_tokens_[base_a + i] != recent_tokens_[base_b + i]) {
                    match = false;
                    break;
                }
            }
        }
        if (match) {
            ++loop_hits_;
            return true;
        }
    }

    // 2. Repeated k-gram frequency check across the rolling think window
    const uint64_t h = hash_ngram(recent_tokens_, n - k, k);
    const int32_t cnt = ++ngram_counts_[h];
    if (cnt >= cfg_.loop_repeat_limit) {
        ++loop_hits_;
        return true;
    }
    return false;
}

llama_deepconf_brake_status llama_deepconf_think_brake::observe(
        int32_t             token_id,
        const std::string & token_piece,
        float               token_conf,
        float               group_conf,
        bool                conf_active) {
    llama_deepconf_brake_status st = status();
    st.inject_close_think = false;

    if (!is_enabled()) {
        return st;
    }

    // Track `<think>` / `</think>` boundaries even when split across multiple token pieces
    tag_tail_ += token_piece;
    if (tag_tail_.size() > 64u) {
        tag_tail_.erase(0, tag_tail_.size() - 64u);
    }

    const size_t open_pos  = tag_tail_.rfind("<think>");
    const size_t open_alt  = tag_tail_.rfind("<|content_thinking|>");
    const size_t close_pos = tag_tail_.rfind("</think>");
    const size_t close_alt = tag_tail_.rfind("<|content_text|>");

    auto latest_pos = [](size_t a, size_t b) -> size_t {
        if (a == std::string::npos) return b;
        if (b == std::string::npos) return a;
        return std::max(a, b);
    };
    const size_t last_open  = latest_pos(open_pos, open_alt);
    const size_t last_close = latest_pos(close_pos, close_alt);

    if (!in_think_ && last_open != std::string::npos &&
        (last_close == std::string::npos || last_open > last_close)) {
        in_think_             = true;
        triggered_            = false;
        closed_after_trigger_ = false;
        think_tokens_         = 0;
        conf_window_.clear();
        recent_tokens_.clear();
        ngram_counts_.clear();
        tag_tail_.clear();
        return status();
    }

    if (in_think_ && last_close != std::string::npos &&
        (last_open == std::string::npos || last_close > last_open)) {
        in_think_ = false;
        if (triggered_) {
            closed_after_trigger_ = true;
        }
        tag_tail_.clear();
        return status();
    }

    if (!in_think_) {
        return status();
    }

    ++think_tokens_;

    // Update rolling token history (bounded to 512 tokens to cap memory)
    recent_tokens_.push_back(token_id);
    if (recent_tokens_.size() > 512u) {
        recent_tokens_.pop_front();
    }

    // Update confidence convergence window
    const float obs_conf = (conf_active && std::isfinite(token_conf) && token_conf > 0.0f)
            ? token_conf
            : ((conf_active && std::isfinite(group_conf) && group_conf > 0.0f) ? group_conf : 0.0f);
    if (conf_active) {
        conf_window_.push_back(obs_conf);
        while (static_cast<int32_t>(conf_window_.size()) > cfg_.convergence_window) {
            conf_window_.pop_front();
        }
    }

    // Recompute sliding-window mean & relative stddev
    if (!conf_window_.empty()) {
        double sum = 0.0;
        for (float v : conf_window_) sum += static_cast<double>(v);
        const double mean = sum / static_cast<double>(conf_window_.size());
        double var = 0.0;
        for (float v : conf_window_) {
            const double d = static_cast<double>(v) - mean;
            var += d * d;
        }
        const double stddev  = std::sqrt(var / static_cast<double>(conf_window_.size()));
        const double rel_std = stddev / std::max(1.0, std::fabs(mean));

        last_win_mean_    = static_cast<float>(mean);
        last_win_norm_    = static_cast<float>(1.0 - std::exp(-std::max(0.0, mean) / 3.0));
        last_win_rel_std_ = static_cast<float>(rel_std);
    }

    // Safety invariant: NEVER trigger before `min_think_tokens` or if already triggered
    if (triggered_ || think_tokens_ < cfg_.min_think_tokens) {
        return status();
    }

    // Check Criterion A: Repetition / overthinking loop inside <think>
    if (detect_token_loop_locked()) {
        triggered_             = true;
        brake_reason_          = "think_loop_detected";
        think_tokens_at_brake_ = think_tokens_;
        if (cfg_.max_think_budget > think_tokens_) {
            tokens_saved_ = cfg_.max_think_budget - think_tokens_;
        }
        st = status();
        st.inject_close_think = true;
        return st;
    }

    // Check Criterion B: Sliding-window confidence convergence
    if (conf_active && static_cast<int32_t>(conf_window_.size()) >= cfg_.convergence_window) {
        const bool high_conf = (cfg_.brake_threshold <= 1.0f)
                ? (last_win_norm_ >= cfg_.brake_threshold)
                : (last_win_mean_ >= cfg_.brake_threshold);
        const bool stable = (last_win_rel_std_ <= cfg_.max_rel_stddev);
        if (high_conf && stable) {
            triggered_             = true;
            brake_reason_          = "confidence_converged";
            think_tokens_at_brake_ = think_tokens_;
            if (cfg_.max_think_budget > think_tokens_) {
                tokens_saved_ = cfg_.max_think_budget - think_tokens_;
            }
            st = status();
            st.inject_close_think = true;
            return st;
        }
    }

    return status();
}

void llama_deepconf_think_brake::record_saved_tokens(int32_t n) {
    if (n > 0) {
        tokens_saved_ += n;
    }
}

llama_deepconf_brake_status llama_deepconf_think_brake::status() const {
    llama_deepconf_brake_status st;
    st.enabled               = is_enabled();
    st.in_think              = in_think_;
    st.brake_triggered       = triggered_;
    st.inject_close_think    = false;
    st.brake_reason          = brake_reason_;
    st.think_tokens          = think_tokens_;
    st.think_tokens_at_brake = think_tokens_at_brake_;
    st.tokens_saved          = tokens_saved_;
    st.window_mean_conf      = last_win_mean_;
    st.window_norm_conf      = last_win_norm_;
    st.window_rel_stddev     = last_win_rel_std_;
    st.loop_hits             = loop_hits_;
    return st;
}

//
// Mode 2: Parallel Best-of-N Mid-Flight Branch Pruning Coordinator
//

llama_deepconf_branch_coordinator::llama_deepconf_branch_coordinator(
        int32_t total_branches,
        float   eta,
        int32_t warmup_branches,
        int32_t min_tokens_before_prune) {
    configure(total_branches, eta, warmup_branches, min_tokens_before_prune);
}

void llama_deepconf_branch_coordinator::configure(
        int32_t total_branches,
        float   eta,
        int32_t warmup_branches,
        int32_t min_tokens_before_prune) {
    std::lock_guard<std::mutex> lk(mtx_);
    total_branches_          = std::max<int32_t>(1, total_branches);
    eta_pct_                 = llama_deepconf_normalize_eta_pct(eta);
    warmup_target_           = warmup_branches > 0
            ? std::clamp<int32_t>(warmup_branches, 1, total_branches_)
            : std::max<int32_t>(1, total_branches_ / 4);
    min_tokens_before_prune_ = std::max<int32_t>(1, min_tokens_before_prune);
    calibrated_              = false;
    calibrated_threshold_    = 0.0f;
    max_finished_tokens_     = 0;
    warmup_min_confs_.clear();
    branches_.clear();
}

void llama_deepconf_branch_coordinator::register_branch(int branch_id) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto & b = branches_[branch_id];
    b.branch_id = branch_id;
}

float llama_deepconf_branch_coordinator::default_calibrate(
        const std::vector<float> & confs,
        float                      eta_pct) {
    if (confs.empty() || !(eta_pct > 0.0f)) {
        return 0.0f;
    }
    std::vector<float> sorted;
    sorted.reserve(confs.size());
    for (float v : confs) {
        if (std::isfinite(v)) {
            sorted.push_back(v);
        }
    }
    if (sorted.empty()) {
        return 0.0f;
    }
    std::sort(sorted.begin(), sorted.end());
    const float  clamped = std::clamp(eta_pct, 1.0f, 100.0f);
    const double q       = static_cast<double>(100.0f - clamped) / 100.0;
    const double pos     = q * static_cast<double>(sorted.size() - 1u);
    const size_t lo      = static_cast<size_t>(std::floor(pos));
    const size_t hi      = std::min(sorted.size() - 1u, lo + 1u);
    const double frac    = pos - static_cast<double>(lo);
    return static_cast<float>(sorted[lo] * (1.0 - frac) + sorted[hi] * frac);
}

void llama_deepconf_branch_coordinator::collect_prunable_active_branches(std::vector<int> & out_pruned) {
    out_pruned.clear();
    if (!calibrated_ || !(calibrated_threshold_ > 0.0f)) {
        return;
    }
    for (auto & [bid, b] : branches_) {
        if (b.finished || b.pruned || !b.has_conf) {
            continue;
        }
        if (b.n_tokens >= min_tokens_before_prune_ &&
            (b.group_conf < calibrated_threshold_ || b.min_group_conf < calibrated_threshold_)) {
            b.pruned = true;
            out_pruned.push_back(bid);
        }
    }
    std::sort(out_pruned.begin(), out_pruned.end());
}

bool llama_deepconf_branch_coordinator::update_branch(
        int     branch_id,
        int32_t n_tokens,
        float   group_conf,
        float   min_group_conf) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto & b = branches_[branch_id];
    b.branch_id = branch_id;
    b.n_tokens  = n_tokens;
    bool got_finite = false;
    if (std::isfinite(group_conf)) {
        b.group_conf = group_conf;
        got_finite = true;
    }
    if (std::isfinite(min_group_conf)) {
        b.min_group_conf = b.has_conf ? std::min(b.min_group_conf, min_group_conf) : min_group_conf;
        got_finite = true;
    }
    if (got_finite) {
        b.has_conf = true;
    }

    if (b.pruned) {
        return true;
    }
    if (calibrated_ && calibrated_threshold_ > 0.0f &&
        !b.finished && n_tokens >= min_tokens_before_prune_ &&
        (b.group_conf < calibrated_threshold_ || b.min_group_conf < calibrated_threshold_)) {
        b.pruned = true;
        return true;
    }
    return false;
}

bool llama_deepconf_branch_coordinator::finish_branch(
        int                branch_id,
        int32_t            n_tokens,
        float              min_group_conf,
        bool               was_pruned,
        std::vector<int> & out_newly_pruned_branches,
        calibrate_fn_t     calibrator) {
    std::lock_guard<std::mutex> lk(mtx_);
    out_newly_pruned_branches.clear();
    auto & b = branches_[branch_id];
    b.branch_id = branch_id;
    b.n_tokens  = std::max(b.n_tokens, n_tokens);
    b.finished  = true;
    if (was_pruned) {
        b.pruned = true;
    } else if (n_tokens > max_finished_tokens_) {
        max_finished_tokens_ = n_tokens;
    }
    if (std::isfinite(min_group_conf) && n_tokens > 0) {
        b.min_group_conf = b.has_conf ? std::min(b.min_group_conf, min_group_conf) : min_group_conf;
        b.has_conf       = true;
    }

    if (!calibrated_ && !b.pruned && n_tokens > 0 && std::isfinite(b.min_group_conf)) {
        warmup_min_confs_.push_back(b.min_group_conf);
    }

    if (!calibrated_ && eta_pct_ > 0.0f &&
        static_cast<int32_t>(warmup_min_confs_.size()) >= warmup_target_) {
        calibrated_threshold_ = calibrator
                ? calibrator(warmup_min_confs_, eta_pct_)
                : default_calibrate(warmup_min_confs_, eta_pct_);
        calibrated_ = true;
        collect_prunable_active_branches(out_newly_pruned_branches);
        return true;
    }
    return false;
}

bool llama_deepconf_branch_coordinator::try_calibrate_online(
        int32_t            min_warmup_tokens,
        std::vector<int> & out_newly_pruned_branches,
        calibrate_fn_t     calibrator) {
    std::lock_guard<std::mutex> lk(mtx_);
    out_newly_pruned_branches.clear();
    if (calibrated_ || !(eta_pct_ > 0.0f)) {
        return false;
    }
    std::vector<float> ready_confs;
    for (const auto & [bid, b] : branches_) {
        (void) bid;
        if (!b.pruned && b.has_conf && b.n_tokens >= min_warmup_tokens && std::isfinite(b.min_group_conf)) {
            ready_confs.push_back(b.min_group_conf);
        }
    }
    if (static_cast<int32_t>(ready_confs.size()) < warmup_target_) {
        return false;
    }
    warmup_min_confs_     = std::move(ready_confs);
    calibrated_threshold_ = calibrator
            ? calibrator(warmup_min_confs_, eta_pct_)
            : default_calibrate(warmup_min_confs_, eta_pct_);
    calibrated_ = true;
    collect_prunable_active_branches(out_newly_pruned_branches);
    return true;
}

llama_deepconf_group_summary llama_deepconf_branch_coordinator::summary() const {
    std::lock_guard<std::mutex> lk(mtx_);
    llama_deepconf_group_summary s;
    s.total_branches       = total_branches_;
    s.warmup_target        = warmup_target_;
    s.calibrated           = calibrated_;
    s.eta_pct              = eta_pct_;
    s.calibrated_threshold = calibrated_threshold_;
    int32_t ref_tokens = max_finished_tokens_;
    for (const auto & [bid, b] : branches_) {
        (void) bid;
        if (b.n_tokens > ref_tokens) ref_tokens = b.n_tokens;
    }
    for (const auto & [bid, b] : branches_) {
        (void) bid;
        if (b.finished) ++s.finished_branches;
        if (b.pruned) {
            ++s.pruned_branches;
            if (ref_tokens > b.n_tokens) {
                s.tokens_saved_est += (ref_tokens - b.n_tokens);
            }
        }
        if (!b.finished && !b.pruned) {
            ++s.active_branches;
        }
    }
    return s;
}
