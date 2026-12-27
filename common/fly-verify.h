#pragma once

// FLy (ICLR 2026, arXiv:2511.22972) Entropy-Gated Verification
// + arXiv:2610.23818 Length-Inflation Guard (AIMD fly_ratio controller + loop fallback).

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

enum common_fly_tok_flag : uint8_t {
    FLY_TOK_NONE        = 0,
    FLY_TOK_STRICT_CTRL = 1u << 0, // EOG, BOS, EOS, control/special, <think>, </think>
    FLY_TOK_STRICT_DIG  = 1u << 1, // contains ASCII digit 0..9
    FLY_TOK_STRICT_CODE = 1u << 2, // code/math operators, delimiters, indentation
    FLY_TOK_THINK_OPEN  = 1u << 3, // <think> / <thought> / <|thought|>
    FLY_TOK_THINK_CLOSE = 1u << 4, // </think> / </thought> / <|/thought|>
    FLY_TOK_FENCE_TICK  = 1u << 5, // contains backtick '`'
};

struct common_fly_stats {
    uint64_t n_exact_acc       = 0;
    uint64_t n_fly_acc         = 0;
    uint64_t n_fly_rolled_back = 0;
    uint64_t n_rejected        = 0;
    double   sum_delta_kl      = 0.0;
    float    eff_entropy_min   = 1.2f;
    float    eff_tau           = 0.25f;

    double fly_ratio() const {
        const uint64_t tot = n_exact_acc + n_fly_acc;
        return tot > 0 ? (double) n_fly_acc / (double) tot : 0.0;
    }
};

struct common_fly_dist {
    static constexpr int32_t kTopK = 64;

    llama_token ids[kTopK]   = {};
    float       probs[kTopK] = {};
    int32_t     n            = 0;
    float       entropy      = 0.0f; // Shannon entropy H(p_t) in nats
    float       p_max        = 1.0f; // p(x*)
    llama_token argmax       = LLAMA_TOKEN_NULL;
    float       max_logit    = -INFINITY;
    float       sum_exp      = 1.0f;
    float       eval_temp    = 1.0f;

    float prob_of(llama_token tok, const float * raw_logits = nullptr, int32_t n_vocab = 0) const {
        for (int32_t i = 0; i < n; ++i) {
            if (ids[i] == tok) {
                return probs[i];
            }
        }
        if (raw_logits != nullptr && tok >= 0 && tok < n_vocab && sum_exp > 0.0f) {
            const float v = raw_logits[tok];
            if (std::isfinite(v)) {
                return std::exp((v - max_logit) / eval_temp) / sum_exp;
            }
        }
        return 0.0f;
    }
};

// Per-verification-round deferred-confirmation state.
struct common_fly_round_state {
    int32_t            defer_streak   = 0;
    float              defer_kl       = 0.0f;
    int32_t            last_exact_len = 0;
    llama_token        rollback_tok   = LLAMA_TOKEN_NULL;
    std::vector<float> pending_kls;

    void reset() {
        defer_streak   = 0;
        defer_kl       = 0.0f;
        last_exact_len = 0;
        rollback_tok   = LLAMA_TOKEN_NULL;
        pending_kls.clear();
    }

    bool has_pending() const {
        return !pending_kls.empty();
    }
};

struct common_fly_verifier {
    static constexpr size_t kWindowSize = 128;
    static constexpr size_t kRepWindow  = 64;
    static constexpr size_t kTailCap    = 32;

    common_params_speculative_fly cfg;
    common_fly_stats              stats;

    std::vector<uint8_t>     tok_flags;
    std::vector<std::string> tok_pieces; // stored only for fence/think boundary tokens or test pieces

    // Live region tracking
    bool        in_think      = false;
    bool        in_code_fence = false;
    int32_t     tick_run      = 0;
    std::string text_tail;

    // Sliding-window AIMD fly_ratio controller (arXiv:2610.23818)
    std::array<uint8_t, kWindowSize> win_is_fly = {};
    size_t   win_head   = 0;
    size_t   win_count  = 0;
    uint32_t win_fly_ct = 0;
    float    eff_entropy_min = 1.2f;
    float    eff_tau         = 0.25f;

    // Repetition / loop detector ring buffer (arXiv:2610.23818 strict fallback)
    std::array<llama_token, kRepWindow> rep_ring = {};
    size_t rep_head  = 0;
    size_t rep_count = 0;

    static std::string normalize_piece(std::string_view raw) {
        std::string out;
        out.reserve(raw.size());
        for (size_t i = 0; i < raw.size();) {
            const unsigned char c0 = (unsigned char) raw[i];
            // GPT-2/BPE byte-level space (U+0120: 0xC4 0xA0) and newline (U+010A: 0xC4 0x8A)
            if (c0 == 0xC4 && i + 1 < raw.size()) {
                const unsigned char c1 = (unsigned char) raw[i + 1];
                if (c1 == 0xA0) {
                    out.push_back(' ');
                    i += 2;
                    continue;
                }
                if (c1 == 0x8A) {
                    out.push_back('\n');
                    i += 2;
                    continue;
                }
            }
            // SentencePiece space (U+2581: 0xE2 0x96 0x81)
            if (c0 == 0xE2 && i + 2 < raw.size() &&
                    (unsigned char) raw[i + 1] == 0x96 &&
                    (unsigned char) raw[i + 2] == 0x81) {
                out.push_back(' ');
                i += 3;
                continue;
            }
            out.push_back((char) c0);
            ++i;
        }
        return out;
    }

    static uint8_t classify_piece(std::string_view raw_piece, bool is_ctrl_or_eog) {
        uint8_t flags = is_ctrl_or_eog ? FLY_TOK_STRICT_CTRL : FLY_TOK_NONE;
        if (raw_piece.empty()) {
            return flags;
        }

        const std::string norm = normalize_piece(raw_piece);
        if (norm == "<think>" || norm == "<thought>" || norm == "<|thought|>") {
            flags |= FLY_TOK_STRICT_CTRL | FLY_TOK_THINK_OPEN;
            return flags;
        }
        if (norm == "</think>" || norm == "</thought>" || norm == "<|/thought|>") {
            flags |= FLY_TOK_STRICT_CTRL | FLY_TOK_THINK_CLOSE;
            return flags;
        }

        // Indentation check: tab, 2+ consecutive spaces, or newline + space
        int space_run = 0;
        bool saw_nl   = false;
        for (size_t i = 0; i < norm.size(); ++i) {
            const unsigned char c = (unsigned char) norm[i];
            if (c == ' ') {
                space_run++;
                if (space_run >= 2 || saw_nl) {
                    flags |= FLY_TOK_STRICT_CODE;
                }
            } else {
                space_run = 0;
                if (c == '\t') {
                    flags |= FLY_TOK_STRICT_CODE;
                } else if (c == '\n') {
                    saw_nl = true;
                } else {
                    saw_nl = false;
                }
            }

            if (c >= '0' && c <= '9') {
                flags |= FLY_TOK_STRICT_DIG;
            } else if (c == '`') {
                flags |= FLY_TOK_FENCE_TICK | FLY_TOK_STRICT_CODE;
            } else if (c == '{' || c == '}' || c == '[' || c == ']' ||
                       c == '(' || c == ')' || c == ';' || c == '=' ||
                       c == '+' || c == '-' || c == '*' || c == '/' ||
                       c == '%' || c == '<' || c == '>' || c == '&' ||
                       c == '|' || c == '^' || c == '~' || c == '!' ||
                       c == ':' || c == '\\' || c == '#' || c == '$' ||
                       c == '@') {
                flags |= FLY_TOK_STRICT_CODE;
            }
        }
        return flags;
    }

    void reset_runtime() {
        stats               = {};
        eff_entropy_min     = cfg.entropy_min;
        eff_tau             = cfg.tau;
        stats.eff_entropy_min = eff_entropy_min;
        stats.eff_tau         = eff_tau;

        in_think      = false;
        in_code_fence = false;
        tick_run      = 0;
        text_tail.clear();

        win_is_fly.fill(0);
        win_head   = 0;
        win_count  = 0;
        win_fly_ct = 0;

        rep_ring.fill(LLAMA_TOKEN_NULL);
        rep_head  = 0;
        rep_count = 0;
    }

    void init_from_vocab(const llama_vocab * vocab, const common_params_speculative_fly & params) {
        cfg = params;
        reset_runtime();
        tok_flags.clear();
        tok_pieces.clear();
        if (!vocab) {
            return;
        }
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        const llama_token bos = llama_vocab_bos(vocab);
        const llama_token eos = llama_vocab_eos(vocab);
        tok_flags.resize((size_t) n_vocab, FLY_TOK_NONE);
        tok_pieces.resize((size_t) n_vocab);

        for (int32_t tid = 0; tid < n_vocab; ++tid) {
            const bool is_ctrl = llama_vocab_is_eog(vocab, tid) ||
                                 llama_vocab_is_control(vocab, tid) ||
                                 tid == bos || tid == eos;
            const char * txt = llama_vocab_get_text(vocab, tid);
            const std::string_view sv = txt ? std::string_view(txt) : std::string_view();
            const uint8_t f = classify_piece(sv, is_ctrl);
            tok_flags[(size_t) tid] = f;
            // Store piece text for tokens that can participate in <think> or ``` boundaries
            if ((f & (FLY_TOK_FENCE_TICK | FLY_TOK_THINK_OPEN | FLY_TOK_THINK_CLOSE)) != 0 ||
                sv.find('<') != std::string_view::npos ||
                sv.find('>') != std::string_view::npos ||
                sv.find("think") != std::string_view::npos) {
                tok_pieces[(size_t) tid] = normalize_piece(sv);
            }
        }
    }

    void init_from_pieces(
            const std::vector<std::string> & pieces,
            const std::vector<bool>        & is_ctrl,
            const common_params_speculative_fly & params) {
        cfg = params;
        reset_runtime();
        const size_t n = pieces.size();
        tok_flags.resize(n, FLY_TOK_NONE);
        tok_pieces.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const bool ctrl = (i < is_ctrl.size()) && is_ctrl[i];
            tok_flags[i]    = classify_piece(pieces[i], ctrl);
            tok_pieces[i]   = normalize_piece(pieces[i]);
        }
    }

    bool is_strict_token(llama_token tok) const {
        if (tok < 0 || (size_t) tok >= tok_flags.size()) {
            return true;
        }
        const uint8_t f = tok_flags[(size_t) tok];
        if (f & FLY_TOK_STRICT_CTRL) {
            return true;
        }
        if (cfg.strict_code && (f & (FLY_TOK_STRICT_DIG | FLY_TOK_STRICT_CODE))) {
            return true;
        }
        return false;
    }

    double window_fly_ratio() const {
        if (win_count == 0) {
            return 0.0;
        }
        const size_t denom = std::max<size_t>(16, win_count);
        return (double) win_fly_ct / (double) denom;
    }

    // Detect short repetition cycles or repeated 4-grams in the recent committed token stream.
    bool is_repeating() const {
        if (rep_count < 6) {
            return false;
        }
        auto at_back = [&](size_t back) -> llama_token {
            // back == 0 is the most recently committed token
            const size_t idx = (rep_head + kRepWindow - 1 - back) % kRepWindow;
            return rep_ring[idx];
        };

        // 1. Same token repeated >= 4 times in the last 6 tokens
        const llama_token last = at_back(0);
        int same_cnt = 0;
        for (size_t b = 0; b < 6; ++b) {
            if (at_back(b) == last) {
                same_cnt++;
            }
        }
        if (same_cnt >= 4) {
            return true;
        }

        // 2. Period-p cycle repeating immediately at tail (1 <= p <= 8, 2 full periods + match)
        for (size_t p = 1; p <= 8; ++p) {
            const size_t need = (p == 1) ? 4 : (p * 3 <= rep_count ? p * 3 : p * 2);
            if (rep_count < need || need < p * 2) {
                continue;
            }
            bool match = true;
            for (size_t k = 0; k < need - p; ++k) {
                if (at_back(k) != at_back(k + p)) {
                    match = false;
                    break;
                }
            }
            if (match && (p >= 2 || need >= 4)) {
                return true;
            }
        }

        // 3. Repeated 4-gram occurring >= 2 earlier times in the last 48 tokens
        if (rep_count >= 12) {
            const size_t scan_lim = std::min<size_t>(rep_count, 48);
            int hits = 0;
            for (size_t off = 4; off + 4 <= scan_lim; ++off) {
                if (at_back(0) == at_back(off) &&
                    at_back(1) == at_back(off + 1) &&
                    at_back(2) == at_back(off + 2) &&
                    at_back(3) == at_back(off + 3)) {
                    if (++hits >= 2) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    bool is_strict_region() const {
        if (!cfg.enabled) {
            return true;
        }
        if (cfg.strict_think && in_think) {
            return true;
        }
        if (cfg.strict_code && in_code_fence) {
            return true;
        }
        if (is_repeating()) {
            return true;
        }
        // Hard ceiling on arXiv:2610.23818 length-inflation guard
        if (cfg.max_ratio > 0.0f && win_count >= 16 &&
                window_fly_ratio() > (double) cfg.max_ratio * 1.35) {
            return true;
        }
        return false;
    }

    // Fast O(V) top-64 logit softmax + Shannon entropy H(p_t) in nats (zero heap allocs).
    // Works even when target sampling temp == 0.0f by falling back to raw temperature 1.0f.
    static common_fly_dist compute_top64_dist(const float * logits, int32_t n_vocab, float eval_temp = 1.0f) {
        common_fly_dist dist;
        if (!logits || n_vocab <= 0) {
            return dist;
        }
        const float t = (std::isfinite(eval_temp) && eval_temp > 0.05f) ? eval_temp : 1.0f;
        dist.eval_temp = t;

        const int32_t k = std::min<int32_t>(common_fly_dist::kTopK, n_vocab);
        float       top_val[common_fly_dist::kTopK];
        llama_token top_id[common_fly_dist::kTopK];

        int32_t min_idx = 0;
        float   min_val = INFINITY;
        for (int32_t i = 0; i < k; ++i) {
            const float v = std::isfinite(logits[i]) ? logits[i] : -1e30f;
            top_val[i] = v;
            top_id[i]  = i;
            if (v < min_val) {
                min_val = v;
                min_idx = i;
            }
        }

        for (int32_t i = k; i < n_vocab; ++i) {
            const float v = logits[i];
            if (v > min_val && std::isfinite(v)) {
                top_val[min_idx] = v;
                top_id[min_idx]  = i;
                min_val = top_val[0];
                min_idx = 0;
                for (int32_t j = 1; j < k; ++j) {
                    if (top_val[j] < min_val) {
                        min_val = top_val[j];
                        min_idx = j;
                    }
                }
            }
        }

        float   max_v = top_val[0];
        int32_t max_i = 0;
        for (int32_t i = 1; i < k; ++i) {
            if (top_val[i] > max_v) {
                max_v = top_val[i];
                max_i = i;
            }
        }

        dist.n         = k;
        dist.max_logit = max_v;
        dist.argmax    = top_id[max_i];

        // Full-vocabulary partition function and entropy (avoids top-64 truncation inflation in prob_of)
        double sum_all = 0.0;
        double sum_xe  = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) {
                continue;
            }
            const float d = (v - max_v) / t;
            if (d > -18.0f) {
                const double e = std::exp((double) d);
                sum_all += e;
                sum_xe  += (double) d * e;
            }
        }
        dist.sum_exp = (sum_all > 0.0) ? (float) sum_all : 1.0f;
        const float inv = 1.0f / dist.sum_exp;

        for (int32_t i = 0; i < k; ++i) {
            dist.ids[i]   = top_id[i];
            dist.probs[i] = std::exp((top_val[i] - max_v) / t) * inv;
        }
        const double ent = (sum_all > 0.0)
            ? std::max(0.0, std::log(sum_all) - sum_xe / sum_all)
            : 0.0;
        dist.entropy = (float) ent;
        dist.p_max   = dist.probs[max_i];
        return dist;
    }

    // Evaluate whether candidate draft token `draft_tok` passes FLy entropy-gated relaxation
    // given precomputed `dist`, target exact token `exact_tok`, and current round state.
    bool can_accept_relaxed(
            const common_fly_dist        & dist,
            const float                  * raw_logits,
            int32_t                        n_vocab,
            llama_token                    exact_tok,
            llama_token                    draft_tok,
            const common_fly_round_state & rs,
            float                        * out_delta_kl = nullptr,
            float                        * out_p_draft  = nullptr) const {
        if (!cfg.enabled || is_strict_region()) {
            return false;
        }
        if (rs.defer_streak >= cfg.defer_window) {
            return false;
        }
        if (is_strict_token(exact_tok) || is_strict_token(draft_tok)) {
            return false;
        }
        if (dist.entropy < eff_entropy_min) {
            return false;
        }
        const float p_d   = dist.prob_of(draft_tok, raw_logits, n_vocab);
        const float ratio = (dist.p_max > 1e-12f) ? (p_d / dist.p_max) : 0.0f;
        if (p_d < cfg.p_floor || ratio < eff_tau) {
            return false;
        }
        const float delta_kl = (ratio > 1e-12f) ? -std::log(ratio) : 1e9f;
        if (rs.defer_kl + delta_kl > cfg.kl_budget) {
            return false;
        }
        if (out_delta_kl) *out_delta_kl = delta_kl;
        if (out_p_draft)  *out_p_draft  = p_d;
        return true;
    }

    // Record exact match: confirms any pending unconfirmed FLy streak.
    void on_exact_match(common_fly_round_state & rs, int32_t new_exact_len) {
        if (!rs.pending_kls.empty()) {
            for (float kl : rs.pending_kls) {
                stats.n_fly_acc++;
                stats.sum_delta_kl += (double) kl;
                push_window(true);
            }
            rs.pending_kls.clear();
        }
        stats.n_exact_acc++;
        push_window(false);
        rs.defer_streak   = 0;
        rs.defer_kl       = 0.0f;
        rs.last_exact_len = new_exact_len;
        rs.rollback_tok   = LLAMA_TOKEN_NULL;
    }

    // Record tentative FLy acceptance.
    void on_tentative_fly(common_fly_round_state & rs, float delta_kl, llama_token exact_tok_if_first) {
        if (rs.pending_kls.empty()) {
            rs.rollback_tok = exact_tok_if_first;
        }
        rs.defer_streak++;
        rs.defer_kl += delta_kl;
        rs.pending_kls.push_back(delta_kl);
    }

    // Finalize round on stop (miss or end-of-draft).
    // Returns true if trailing unconfirmed FLy tokens were rolled back (caller must truncate to rs.last_exact_len).
    bool finalize_round(common_fly_round_state & rs) {
        if (!rs.pending_kls.empty()) {
            if (cfg.confirm_next) {
                stats.n_fly_rolled_back += (uint64_t) rs.pending_kls.size();
                stats.n_rejected++;
                rs.pending_kls.clear();
                rs.defer_streak = 0;
                rs.defer_kl     = 0.0f;
                update_aimd();
                return true;
            }
            for (float kl : rs.pending_kls) {
                stats.n_fly_acc++;
                stats.sum_delta_kl += (double) kl;
                push_window(true);
            }
            rs.pending_kls.clear();
            rs.defer_streak = 0;
            rs.defer_kl     = 0.0f;
        }
        stats.n_rejected++;
        update_aimd();
        return false;
    }

    // Observe a committed token to keep <think>, fenced ``` code blocks, and repetition detector in sync.
    void observe_committed(llama_token tok) {
        // 1. Update repetition ring buffer
        rep_ring[rep_head] = tok;
        rep_head = (rep_head + 1) % kRepWindow;
        if (rep_count < kRepWindow) {
            rep_count++;
        }

        if (tok < 0 || (size_t) tok >= tok_flags.size()) {
            return;
        }
        const uint8_t f = tok_flags[(size_t) tok];
        if (f & FLY_TOK_THINK_OPEN) {
            in_think = true;
            text_tail.clear();
            return;
        }
        if (f & FLY_TOK_THINK_CLOSE) {
            in_think = false;
            text_tail.clear();
            return;
        }

        const std::string & piece = tok_pieces[(size_t) tok];
        if (piece.empty()) {
            if (tick_run >= 3) {
                in_code_fence = !in_code_fence;
            }
            tick_run = 0;
            return;
        }

        // Track consecutive backticks across token boundaries for fenced ``` blocks
        for (char c : piece) {
            if (c == '`') {
                tick_run++;
            } else {
                if (tick_run >= 3) {
                    in_code_fence = !in_code_fence;
                }
                tick_run = 0;
            }
        }
        if (tick_run >= 3) {
            in_code_fence = !in_code_fence;
            tick_run = 0;
        }

        // Track multi-token <think> / </think> tags via short rolling tail
        text_tail.append(piece);
        if (text_tail.size() > kTailCap) {
            text_tail.erase(0, text_tail.size() - kTailCap);
        }
        if (text_tail.find("</think>") != std::string::npos ||
            text_tail.find("</thought>") != std::string::npos) {
            in_think = false;
            text_tail.clear();
        } else if (text_tail.find("<think>") != std::string::npos ||
                   text_tail.find("<thought>") != std::string::npos) {
            in_think = true;
            text_tail.clear();
        }
    }

    // Update AIMD thresholds based on sliding-window fly_ratio (arXiv:2610.23818).
    void update_aimd() {
        if (cfg.max_ratio <= 0.0f) {
            eff_entropy_min       = cfg.entropy_min;
            eff_tau               = cfg.tau;
            stats.eff_entropy_min = eff_entropy_min;
            stats.eff_tau         = eff_tau;
            return;
        }
        const double r = window_fly_ratio();
        if (r > (double) cfg.max_ratio) {
            eff_entropy_min = std::min(cfg.entropy_min * 2.5f + 1.0f, eff_entropy_min + 0.15f);
            eff_tau         = std::min(0.95f, eff_tau * 1.15f + 0.02f);
        } else if (r < (double) cfg.max_ratio * 0.75) {
            eff_entropy_min = std::max(cfg.entropy_min, eff_entropy_min - 0.03f);
            eff_tau         = std::max(cfg.tau, eff_tau - 0.01f);
        }
        stats.eff_entropy_min = eff_entropy_min;
        stats.eff_tau         = eff_tau;
    }

private:
    void push_window(bool is_fly) {
        if (win_count == kWindowSize) {
            win_fly_ct -= win_is_fly[win_head];
        } else {
            win_count++;
        }
        win_is_fly[win_head] = is_fly ? 1u : 0u;
        win_fly_ct += win_is_fly[win_head];
        win_head = (win_head + 1) % kWindowSize;
    }
};
