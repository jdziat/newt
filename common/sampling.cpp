#include "sampling.h"
#include "fly-verify.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"

#include "ggml.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <unordered_map>
#include <functional>
#include <unordered_set>
#include <vector>

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    bool pop_back() {
        if (sz == 0) {
            return false;
        }
        pos = (pos + capacity - 1) % capacity;
        sz--;
        return true;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    // true when chain reduces to pure argmax over raw logits (temp==0, no penalties/bias/grammar/probs)
    bool is_pure_greedy = false;

    // Jump-Forward & Speculative Rollback state (O(1) circular ring; GBNF snapshotting gated on enable_rollback)
    static constexpr size_t                          kMaxRollbackHistory = 64;
    const llama_vocab *                              vocab                = nullptr;
    struct llama_sampler *                           ff_companion         = nullptr;
    bool                                             jump_forward_enabled = false;
    bool                                             enable_rollback      = false;
    std::array<llama_sampler *, kMaxRollbackHistory> grmr_ring            = {};
    size_t                                           grmr_ring_head       = 0;
    size_t                                           grmr_ring_count      = 0;
    std::array<bool, kMaxRollbackHistory>            accept_ring          = {};
    size_t                                           accept_ring_head     = 0;
    size_t                                           accept_ring_count    = 0;

    void push_grmr_snapshot(llama_sampler * snap) {
        if (grmr_ring[grmr_ring_head] != nullptr) {
            llama_sampler_free(grmr_ring[grmr_ring_head]);
        }
        grmr_ring[grmr_ring_head] = snap;
        grmr_ring_head = (grmr_ring_head + 1) % kMaxRollbackHistory;
        if (grmr_ring_count < kMaxRollbackHistory) {
            ++grmr_ring_count;
        }
    }

    void push_accept_flag(bool accepted_grmr) {
        accept_ring[accept_ring_head] = accepted_grmr;
        accept_ring_head = (accept_ring_head + 1) % kMaxRollbackHistory;
        if (accept_ring_count < kMaxRollbackHistory) {
            ++accept_ring_count;
        }
    }

    void clear_grmr_history() {
        for (auto & snap : grmr_ring) {
            if (snap != nullptr) {
                llama_sampler_free(snap);
                snap = nullptr;
            }
        }
        grmr_ring_head    = 0;
        grmr_ring_count   = 0;
        accept_ring_head  = 0;
        accept_ring_count = 0;
    }

    void reset() {
        prev.clear();
        clear_grmr_history();

        llama_sampler_reset(chain);
    }

    void set_logits(struct llama_context * ctx, int idx) {
        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            cur.resize(n_vocab);
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d, think_branch_penalty = %.3f\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, think_branch_penalty,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

//
// Training-free <think> overthinking-marker logit penalty sampler (Lotfi et al., 2026)
//

namespace {

std::string tbp_ascii_lower(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back((c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : (char) c);
    }
    return out;
}

std::string tbp_trim_ws(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && std::isspace((unsigned char) s[b])) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace((unsigned char) s[e - 1])) {
        --e;
    }
    return s.substr(b, e - b);
}

bool tbp_is_leading_punct(char c) {
    switch (c) {
        case '.': case ',': case '!': case '?':
        case ';': case ':': case '-': case '(':
        case ')': case '"': case '\'':
            return true;
        default:
            return false;
    }
}

bool tbp_is_trailing_punct(char c) {
    switch (c) {
        case '.': case ',': case '!': case '?':
        case ';': case ':': case '-':
            return true;
        default:
            return false;
    }
}

void tbp_normalize_piece(const std::string & piece, std::string & out_exact, std::string & out_stripped) {
    size_t b = 0;
    while (b < piece.size() && (std::isspace((unsigned char) piece[b]) || tbp_is_leading_punct(piece[b]))) {
        ++b;
    }
    size_t e = piece.size();
    while (e > b && std::isspace((unsigned char) piece[e - 1])) {
        --e;
    }
    out_exact = tbp_ascii_lower(piece.substr(b, e - b));
    out_stripped = out_exact;
    while (!out_stripped.empty() && tbp_is_trailing_punct(out_stripped.back())) {
        out_stripped.pop_back();
    }
}

std::vector<std::string> tbp_split_words(const std::string & s) {
    std::vector<std::string> words;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && std::isspace((unsigned char) s[i])) {
            ++i;
        }
        const size_t start = i;
        while (i < s.size() && !std::isspace((unsigned char) s[i])) {
            ++i;
        }
        if (i > start) {
            words.push_back(s.substr(start, i - start));
        }
    }
    return words;
}

bool tbp_is_generic_starter(const std::string & w) {
    static const std::unordered_set<std::string> k_generic = {
        "let", "on", "in", "at", "to", "a", "an", "the", "i", "we",
        "it", "so", "or", "if", "as", "of", "for", "and", "is", "are",
    };
    return k_generic.count(w) > 0;
}

bool tbp_ends_with_phrase(const std::string & text, const std::string & prefix) {
    if (text.size() < prefix.size()) {
        return false;
    }
    const size_t start = text.size() - prefix.size();
    if (text.compare(start, prefix.size(), prefix) != 0) {
        return false;
    }
    if (start == 0) {
        return true;
    }
    return !std::isalnum((unsigned char) text[start - 1]);
}

const std::vector<std::string> & tbp_default_markers() {
    static const std::vector<std::string> k_defaults = {
        "Wait",
        "But",
        "Alternatively",
        "Hold on",
        "Let me double check",
        "However",
        "Wait,",
        "But,",
        "Actually",
        "Let me check",
        "Let me re-verify",
        "On the other hand",
    };
    return k_defaults;
}

struct think_branch_phrase_rule {
    std::string prefix_lower;
    std::vector<llama_token> next_tokens;
};

struct llama_sampler_think_branch_penalty {
    const llama_vocab * vocab = nullptr;
    std::vector<std::string> vocab_pieces;
    float penalty = 0.0f;

    std::vector<llama_token> think_open_tokens;
    std::vector<llama_token> think_close_tokens;
    std::vector<llama_token> branch_tokens;
    std::vector<think_branch_phrase_rule> phrase_rules;

    bool in_think = false;
    std::string recent_text;

    std::vector<llama_token> to_search;
    std::vector<llama_token> active_phrase_tokens;
};

const char * llama_sampler_think_branch_penalty_name(const struct llama_sampler * /*smpl*/) {
    return "think-branch-penalty";
}

void llama_sampler_think_branch_penalty_accept(struct llama_sampler * smpl, llama_token token) {
    auto * ctx = (llama_sampler_think_branch_penalty *) smpl->ctx;

    if (std::binary_search(ctx->think_open_tokens.begin(), ctx->think_open_tokens.end(), token)) {
        ctx->in_think = true;
        ctx->recent_text.clear();
        return;
    }

    if (std::binary_search(ctx->think_close_tokens.begin(), ctx->think_close_tokens.end(), token)) {
        ctx->in_think = false;
        ctx->recent_text.clear();
        return;
    }

    std::string piece;
    if (ctx->vocab != nullptr) {
        if (token >= 0 && token < llama_vocab_n_tokens(ctx->vocab)) {
            piece = common_token_to_piece(ctx->vocab, token, /*special=*/ true);
        }
    } else if (token >= 0 && (size_t) token < ctx->vocab_pieces.size()) {
        piece = ctx->vocab_pieces[token];
    }

    if (piece.empty()) {
        return;
    }

    ctx->recent_text += tbp_ascii_lower(piece);
    constexpr size_t k_max_recent = 64;
    if (ctx->recent_text.size() > k_max_recent) {
        ctx->recent_text.erase(0, ctx->recent_text.size() - k_max_recent);
    }

    static const std::string k_open      = "<think>";
    static const std::string k_close     = "</think>";
    static const std::string k_open_ink  = "<|content_thinking|>";
    static const std::string k_close_ink = "<|end_message|>";
    static const std::string k_text_ink  = "<|content_text|>";

    size_t pos_open = std::string::npos;
    size_t len_open = 0;
    for (const auto * tag : { &k_open, &k_open_ink }) {
        const size_t p = ctx->recent_text.rfind(*tag);
        if (p != std::string::npos && (pos_open == std::string::npos || p > pos_open)) {
            pos_open = p;
            len_open = tag->size();
        }
    }

    size_t pos_close = std::string::npos;
    size_t len_close = 0;
    for (const auto * tag : { &k_close, &k_close_ink, &k_text_ink }) {
        const size_t p = ctx->recent_text.rfind(*tag);
        if (p != std::string::npos && (pos_close == std::string::npos || p > pos_close)) {
            pos_close = p;
            len_close = tag->size();
        }
    }

    if (pos_open != std::string::npos || pos_close != std::string::npos) {
        if (pos_close != std::string::npos && (pos_open == std::string::npos || pos_close > pos_open)) {
            ctx->in_think = false;
            ctx->recent_text.erase(0, pos_close + len_close);
        } else {
            ctx->in_think = true;
            ctx->recent_text.erase(0, pos_open + len_open);
        }
    }
}

bool tbp_apply_tokens(
        llama_token_data_array * cur_p,
        const std::vector<llama_token> & tokens,
        float penalty,
        std::vector<llama_token> & to_search) {
    if (tokens.empty()) {
        return false;
    }
    bool modified = false;
    to_search.clear();

    for (llama_token tok : tokens) {
        if (tok >= 0 && cur_p->size > (size_t) tok && cur_p->data[tok].id == tok) {
            cur_p->data[tok].logit -= penalty;
            modified = true;
        } else {
            to_search.push_back(tok);
        }
    }

    if (!to_search.empty()) {
        for (size_t i = 0; i < cur_p->size; ++i) {
            if (std::binary_search(to_search.begin(), to_search.end(), cur_p->data[i].id)) {
                cur_p->data[i].logit -= penalty;
                modified = true;
            }
        }
    }

    return modified;
}

void llama_sampler_think_branch_penalty_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = (llama_sampler_think_branch_penalty *) smpl->ctx;

    if (!ctx->in_think || ctx->penalty <= 0.0f) {
        return;
    }

    bool modified = tbp_apply_tokens(cur_p, ctx->branch_tokens, ctx->penalty, ctx->to_search);

    if (!ctx->phrase_rules.empty() && !ctx->recent_text.empty()) {
        size_t trimmed_len = ctx->recent_text.size();
        while (trimmed_len > 0 && std::isspace((unsigned char) ctx->recent_text[trimmed_len - 1])) {
            --trimmed_len;
        }
        if (trimmed_len > 0) {
            const std::string trimmed = ctx->recent_text.substr(0, trimmed_len);
            ctx->active_phrase_tokens.clear();
            for (const auto & rule : ctx->phrase_rules) {
                if (tbp_ends_with_phrase(trimmed, rule.prefix_lower)) {
                    ctx->active_phrase_tokens.insert(
                        ctx->active_phrase_tokens.end(),
                        rule.next_tokens.begin(),
                        rule.next_tokens.end());
                }
            }
            if (!ctx->active_phrase_tokens.empty()) {
                std::sort(ctx->active_phrase_tokens.begin(), ctx->active_phrase_tokens.end());
                ctx->active_phrase_tokens.erase(
                    std::unique(ctx->active_phrase_tokens.begin(), ctx->active_phrase_tokens.end()),
                    ctx->active_phrase_tokens.end());
                if (tbp_apply_tokens(cur_p, ctx->active_phrase_tokens, ctx->penalty, ctx->to_search)) {
                    modified = true;
                }
            }
        }
    }

    if (modified) {
        cur_p->sorted = false;
    }
}

void llama_sampler_think_branch_penalty_reset(struct llama_sampler * smpl) {
    auto * ctx = (llama_sampler_think_branch_penalty *) smpl->ctx;
    ctx->in_think = false;
    ctx->recent_text.clear();
}

struct llama_sampler * llama_sampler_think_branch_penalty_clone(const struct llama_sampler * smpl) {
    const auto * ctx = (const llama_sampler_think_branch_penalty *) smpl->ctx;
    auto * copy = new llama_sampler_think_branch_penalty(*ctx);
    copy->to_search.clear();
    copy->active_phrase_tokens.clear();
    return llama_sampler_init(smpl->iface, copy);
}

void llama_sampler_think_branch_penalty_free(struct llama_sampler * smpl) {
    delete (llama_sampler_think_branch_penalty *) smpl->ctx;
}

struct llama_sampler_i llama_sampler_think_branch_penalty_i = {
    /* .name              = */ llama_sampler_think_branch_penalty_name,
    /* .accept            = */ llama_sampler_think_branch_penalty_accept,
    /* .apply             = */ llama_sampler_think_branch_penalty_apply,
    /* .reset             = */ llama_sampler_think_branch_penalty_reset,
    /* .clone             = */ llama_sampler_think_branch_penalty_clone,
    /* .free              = */ llama_sampler_think_branch_penalty_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

template <typename PieceFn>
llama_sampler_think_branch_penalty * tbp_build_ctx(
        const llama_vocab * vocab,
        int32_t n_vocab,
        PieceFn && get_piece,
        float penalty,
        const std::vector<std::string> & markers) {
    auto * ctx = new llama_sampler_think_branch_penalty();
    ctx->vocab   = vocab;
    ctx->penalty = penalty;

    const auto & effective_markers = markers.empty() ? tbp_default_markers() : markers;

    std::unordered_set<std::string> direct_targets;
    std::map<std::string, std::unordered_set<std::string>> phrase_targets;

    for (const auto & raw_marker : effective_markers) {
        const std::string trimmed = tbp_trim_ws(tbp_ascii_lower(raw_marker));
        if (trimmed.empty()) {
            continue;
        }
        auto words = tbp_split_words(trimmed);
        std::vector<std::string> clean_words;
        clean_words.reserve(words.size());
        for (const auto & w : words) {
            std::string cw = w;
            while (!cw.empty() && tbp_is_trailing_punct(cw.back())) {
                cw.pop_back();
            }
            if (!cw.empty()) {
                clean_words.push_back(std::move(cw));
            }
        }
        if (clean_words.empty()) {
            continue;
        }

        direct_targets.insert(trimmed);
        {
            std::string full_clean = clean_words[0];
            for (size_t i = 1; i < clean_words.size(); ++i) {
                full_clean += ' ';
                full_clean += clean_words[i];
            }
            direct_targets.insert(full_clean);
        }

        if (clean_words.size() == 1) {
            direct_targets.insert(clean_words[0]);
        } else {
            if (!tbp_is_generic_starter(clean_words[0])) {
                direct_targets.insert(clean_words[0]);
            }

            const size_t min_prefix_words = (clean_words.size() >= 3 && tbp_is_generic_starter(clean_words[0])) ? 2 : 1;
            std::string prefix = clean_words[0];
            for (size_t i = 1; i < clean_words.size(); ++i) {
                if (i >= min_prefix_words) {
                    const std::string & next_w = clean_words[i];
                    phrase_targets[prefix].insert(next_w);
                    const size_t dash = next_w.find('-');
                    if (dash != std::string::npos && dash > 0 && dash + 1 < next_w.size()) {
                        const std::string head = next_w.substr(0, dash);
                        const std::string tail = next_w.substr(dash + 1);
                        phrase_targets[prefix].insert(head);
                        phrase_targets[prefix + " " + head + "-"].insert(tail);
                        phrase_targets[prefix + " " + head].insert(tail);
                    }
                    if (i + 1 < clean_words.size()) {
                        std::string rem = next_w;
                        for (size_t j = i + 1; j < clean_words.size(); ++j) {
                            rem += ' ';
                            rem += clean_words[j];
                        }
                        phrase_targets[prefix].insert(rem);
                    }
                }
                prefix += ' ';
                prefix += clean_words[i];
            }
        }
    }

    ctx->phrase_rules.reserve(phrase_targets.size());
    std::unordered_map<std::string, std::vector<size_t>> target_to_rules;
    for (const auto & kv : phrase_targets) {
        const size_t rule_idx = ctx->phrase_rules.size();
        ctx->phrase_rules.push_back({ kv.first, {} });
        for (const auto & target : kv.second) {
            target_to_rules[target].push_back(rule_idx);
        }
    }

    std::string norm_exact;
    std::string norm_stripped;
    for (llama_token tok = 0; tok < n_vocab; ++tok) {
        const std::string piece = get_piece(tok);
        if (piece.empty()) {
            continue;
        }
        if (piece.find('<') != std::string::npos) {
            const std::string tl = tbp_trim_ws(tbp_ascii_lower(piece));
            if (tl == "<think>" || tl == "<|content_thinking|>") {
                ctx->think_open_tokens.push_back(tok);
                continue;
            }
            if (tl == "</think>" || tl == "<|end_message|>" || tl == "<|content_text|>") {
                ctx->think_close_tokens.push_back(tok);
                continue;
            }
        }

        tbp_normalize_piece(piece, norm_exact, norm_stripped);
        if (norm_exact.empty() && norm_stripped.empty()) {
            continue;
        }

        if (direct_targets.count(norm_exact) || (!norm_stripped.empty() && direct_targets.count(norm_stripped))) {
            ctx->branch_tokens.push_back(tok);
            continue;
        }

        auto it_e = target_to_rules.find(norm_exact);
        if (it_e != target_to_rules.end()) {
            for (size_t r : it_e->second) {
                ctx->phrase_rules[r].next_tokens.push_back(tok);
            }
        }
        if (!norm_stripped.empty() && norm_stripped != norm_exact) {
            auto it_s = target_to_rules.find(norm_stripped);
            if (it_s != target_to_rules.end()) {
                for (size_t r : it_s->second) {
                    ctx->phrase_rules[r].next_tokens.push_back(tok);
                }
            }
        }
    }

    // Deduplicate and prune empty phrase rules
    for (auto & rule : ctx->phrase_rules) {
        std::sort(rule.next_tokens.begin(), rule.next_tokens.end());
        rule.next_tokens.erase(
            std::unique(rule.next_tokens.begin(), rule.next_tokens.end()),
            rule.next_tokens.end());
    }
    ctx->phrase_rules.erase(
        std::remove_if(ctx->phrase_rules.begin(), ctx->phrase_rules.end(),
            [](const think_branch_phrase_rule & r) { return r.next_tokens.empty(); }),
        ctx->phrase_rules.end());

    return ctx;
}

} // namespace

llama_sampler * llama_sampler_init_think_branch_penalty(
        const llama_vocab * vocab,
        float penalty,
        const std::vector<std::string> & markers) {
    const int32_t n_vocab = vocab ? llama_vocab_n_tokens(vocab) : 0;
    auto * ctx = tbp_build_ctx(
        vocab,
        n_vocab,
        [vocab](llama_token tok) {
            return common_token_to_piece(vocab, tok, /*special=*/ true);
        },
        penalty,
        markers);
    return llama_sampler_init(&llama_sampler_think_branch_penalty_i, ctx);
}

llama_sampler * llama_sampler_init_think_branch_penalty_from_pieces(
        const std::vector<std::string> & vocab_pieces,
        float penalty,
        const std::vector<std::string> & markers) {
    auto * ctx = tbp_build_ctx(
        nullptr,
        (int32_t) vocab_pieces.size(),
        [&vocab_pieces](llama_token tok) -> const std::string & {
            return vocab_pieces[(size_t) tok];
        },
        penalty,
        markers);
    ctx->vocab_pieces = vocab_pieces;
    return llama_sampler_init(&llama_sampler_think_branch_penalty_i, ctx);
}

void llama_sampler_think_branch_penalty_set_in_think(llama_sampler * smpl, bool in_think) {
    if (!smpl || smpl->iface != &llama_sampler_think_branch_penalty_i) {
        return;
    }
    auto * ctx = (llama_sampler_think_branch_penalty *) smpl->ctx;
    ctx->in_think = in_think;
    ctx->recent_text.clear();
}

bool llama_sampler_think_branch_penalty_get_in_think(const llama_sampler * smpl) {
    if (!smpl || smpl->iface != &llama_sampler_think_branch_penalty_i) {
        return false;
    }
    const auto * ctx = (const llama_sampler_think_branch_penalty *) smpl->ctx;
    return ctx->in_think;
}

// =================================================================================================
// Reasoning-budget sampler: caps thinking tokens inside <think>...</think> and forces </think>.
// =================================================================================================

struct llama_sampler_reasoning_budget {
    const llama_vocab * vocab = nullptr;
    std::vector<std::string> vocab_pieces;
    int32_t budget = -1;

    std::vector<llama_token> think_open_tokens;
    std::vector<llama_token> think_close_tokens;
    llama_token force_close_token = LLAMA_TOKEN_NULL;

    bool in_think = false;
    int32_t think_tokens = 0;
    std::string recent_text;
};

static const char * llama_sampler_reasoning_budget_name(const struct llama_sampler * /*smpl*/) {
    return "reasoning-budget";
}

static void llama_sampler_reasoning_budget_accept(struct llama_sampler * smpl, llama_token token) {
    auto * ctx = (llama_sampler_reasoning_budget *) smpl->ctx;

    if (std::binary_search(ctx->think_open_tokens.begin(), ctx->think_open_tokens.end(), token)) {
        ctx->in_think = true;
        ctx->think_tokens = 0;
        ctx->recent_text.clear();
        return;
    }

    if (std::binary_search(ctx->think_close_tokens.begin(), ctx->think_close_tokens.end(), token)) {
        ctx->in_think = false;
        ctx->recent_text.clear();
        return;
    }

    if (ctx->in_think) {
        ++ctx->think_tokens;
    }

    std::string piece;
    if (ctx->vocab != nullptr) {
        if (token >= 0 && token < llama_vocab_n_tokens(ctx->vocab)) {
            piece = common_token_to_piece(ctx->vocab, token, /*special=*/ true);
        }
    } else if (token >= 0 && (size_t) token < ctx->vocab_pieces.size()) {
        piece = ctx->vocab_pieces[token];
    }

    if (piece.empty()) {
        return;
    }

    ctx->recent_text += tbp_ascii_lower(piece);
    constexpr size_t k_max_recent = 64;
    if (ctx->recent_text.size() > k_max_recent) {
        ctx->recent_text.erase(0, ctx->recent_text.size() - k_max_recent);
    }

    static const std::string k_open  = "<think>";
    static const std::string k_close = "</think>";
    const size_t pos_open  = ctx->recent_text.rfind(k_open);
    const size_t pos_close = ctx->recent_text.rfind(k_close);

    if (pos_open != std::string::npos || pos_close != std::string::npos) {
        if (pos_close != std::string::npos && (pos_open == std::string::npos || pos_close > pos_open)) {
            ctx->in_think = false;
            ctx->recent_text.erase(0, pos_close + k_close.size());
        } else {
            ctx->in_think = true;
            ctx->think_tokens = 0;
            ctx->recent_text.erase(0, pos_open + k_open.size());
        }
    }
}

static void llama_sampler_reasoning_budget_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = (llama_sampler_reasoning_budget *) smpl->ctx;
    if (ctx->budget == 0) {
        if (ctx->think_open_tokens.empty()) {
            return;
        }
        bool has_other = false;
        for (size_t i = 0; i < cur_p->size; ++i) {
            if (cur_p->data[i].logit > -INFINITY &&
                !std::binary_search(ctx->think_open_tokens.begin(), ctx->think_open_tokens.end(), cur_p->data[i].id)) {
                has_other = true;
                break;
            }
        }
        if (!has_other) {
            return;
        }
        bool modified = false;
        for (size_t i = 0; i < cur_p->size; ++i) {
            if (cur_p->data[i].logit > -INFINITY &&
                std::binary_search(ctx->think_open_tokens.begin(), ctx->think_open_tokens.end(), cur_p->data[i].id)) {
                cur_p->data[i].logit = -INFINITY;
                modified = true;
            }
        }
        if (modified) {
            cur_p->sorted = false;
        }
        return;
    }
    if (!ctx->in_think || ctx->budget <= 0 || ctx->think_tokens < ctx->budget || ctx->force_close_token == LLAMA_TOKEN_NULL) {
        return;
    }

    bool found = false;
    for (size_t i = 0; i < cur_p->size; ++i) {
        if (cur_p->data[i].id == ctx->force_close_token) {
            cur_p->data[i].logit = 0.0f;
            found = true;
        } else {
            cur_p->data[i].logit = -INFINITY;
        }
    }
    if (found) {
        cur_p->sorted = false;
    }
}

static void llama_sampler_reasoning_budget_reset(struct llama_sampler * smpl) {
    auto * ctx = (llama_sampler_reasoning_budget *) smpl->ctx;
    ctx->in_think = false;
    ctx->think_tokens = 0;
    ctx->recent_text.clear();
}

static struct llama_sampler * llama_sampler_reasoning_budget_clone(const struct llama_sampler * smpl) {
    const auto * ctx = (const llama_sampler_reasoning_budget *) smpl->ctx;
    auto * copy = new llama_sampler_reasoning_budget(*ctx);
    return llama_sampler_init(smpl->iface, copy);
}

static void llama_sampler_reasoning_budget_free(struct llama_sampler * smpl) {
    delete (llama_sampler_reasoning_budget *) smpl->ctx;
}

static struct llama_sampler_i llama_sampler_reasoning_budget_i = {
    /* .name              = */ llama_sampler_reasoning_budget_name,
    /* .accept            = */ llama_sampler_reasoning_budget_accept,
    /* .apply             = */ llama_sampler_reasoning_budget_apply,
    /* .reset             = */ llama_sampler_reasoning_budget_reset,
    /* .clone             = */ llama_sampler_reasoning_budget_clone,
    /* .free              = */ llama_sampler_reasoning_budget_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static llama_sampler_reasoning_budget * rb_build_ctx(
        int32_t n_vocab,
        const std::function<std::string(llama_token)> & get_piece,
        int32_t budget) {
    auto * ctx = new llama_sampler_reasoning_budget();
    ctx->budget = budget;

    llama_token preferred_close = LLAMA_TOKEN_NULL;
    llama_token fallback_close  = LLAMA_TOKEN_NULL;

    for (llama_token tid = 0; tid < n_vocab; ++tid) {
        const std::string piece = get_piece(tid);
        if (piece.empty()) {
            continue;
        }
        const std::string lower = tbp_ascii_lower(piece);
        if (lower == "<think>" || lower == "<|start_thinking|>" || lower == "<seed:think>" || lower == "[think]" ||
            lower == "<|content_thinking|>") {
            ctx->think_open_tokens.push_back(tid);
        } else if (lower == "</think>" || lower == "<|end_thinking|>" || lower == "</seed:think>" || lower == "[/think]" ||
                   lower == "<|end_message|>") {
            ctx->think_close_tokens.push_back(tid);
            if (lower == "</think>" && preferred_close == LLAMA_TOKEN_NULL) {
                preferred_close = tid;
            } else if (lower != "<|end_message|>" && fallback_close == LLAMA_TOKEN_NULL) {
                fallback_close = tid;
            } else if (lower == "<|end_message|>" && fallback_close == LLAMA_TOKEN_NULL) {
                fallback_close = tid;
            }
        }
    }

    std::sort(ctx->think_open_tokens.begin(), ctx->think_open_tokens.end());
    std::sort(ctx->think_close_tokens.begin(), ctx->think_close_tokens.end());
    ctx->force_close_token = preferred_close != LLAMA_TOKEN_NULL ? preferred_close : fallback_close;
    return ctx;
}

llama_sampler * llama_sampler_init_reasoning_budget(const llama_vocab * vocab, int32_t budget) {
    const int32_t n_vocab = vocab ? llama_vocab_n_tokens(vocab) : 0;
    auto * ctx = rb_build_ctx(
            n_vocab,
            [vocab](llama_token tid) {
                return common_token_to_piece(vocab, tid, /*special=*/ true);
            },
            budget);
    ctx->vocab = vocab;
    return llama_sampler_init(&llama_sampler_reasoning_budget_i, ctx);
}

llama_sampler * llama_sampler_init_reasoning_budget_from_pieces(
        const std::vector<std::string> & vocab_pieces,
        int32_t budget) {
    auto * ctx = rb_build_ctx(
            (int32_t) vocab_pieces.size(),
            [&vocab_pieces](llama_token tid) {
                return vocab_pieces[tid];
            },
            budget);
    ctx->vocab_pieces = vocab_pieces;
    return llama_sampler_init(&llama_sampler_reasoning_budget_i, ctx);
}

void llama_sampler_reasoning_budget_set_in_think(llama_sampler * smpl, bool in_think) {
    if (!smpl || smpl->iface != &llama_sampler_reasoning_budget_i) {
        return;
    }
    auto * ctx = (llama_sampler_reasoning_budget *) smpl->ctx;
    ctx->in_think = in_think;
    ctx->think_tokens = 0;
    ctx->recent_text.clear();
}

bool llama_sampler_reasoning_budget_get_in_think(const llama_sampler * smpl) {
    if (!smpl || smpl->iface != &llama_sampler_reasoning_budget_i) {
        return false;
    }
    const auto * ctx = (const llama_sampler_reasoning_budget *) smpl->ctx;
    return ctx->in_think;
}

void common_sampler_set_in_think(struct common_sampler * gsmpl, bool in_think) {
    if (!gsmpl || !gsmpl->chain) {
        return;
    }
    const int n = llama_sampler_chain_n(gsmpl->chain);
    for (int i = 0; i < n; ++i) {
        llama_sampler * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        if (smpl && smpl->iface == &llama_sampler_think_branch_penalty_i) {
            llama_sampler_think_branch_penalty_set_in_think(smpl, in_think);
        } else if (smpl && smpl->iface == &llama_sampler_reasoning_budget_i) {
            llama_sampler_reasoning_budget_set_in_think(smpl, in_think);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// DeepConf + Self-Certainty Confidence Tracker Sampler (arXiv:2508.15260, 2502.18581)
// -------------------------------------------------------------------------------------------------

struct llama_sampler_confidence {
    int32_t            topk            = 20;
    int32_t            window          = 512;
    float              prune_threshold = 0.0f;

    std::vector<float> ring;
    int32_t            ring_head       = 0;
    int32_t            ring_count      = 0;
    double             ring_sum        = 0.0;

    int32_t            n_tokens        = 0;
    float              last_token_conf = 0.0f;
    float              group_conf      = 0.0f;
    float              min_group_conf  = std::numeric_limits<float>::infinity();
    double             conf_sum        = 0.0;
    double             sc_sum          = 0.0;
    bool               should_prune    = false;
    bool               suppress_next   = false;

    std::vector<float> scratch_logits;
};

static const char * llama_sampler_confidence_name(const struct llama_sampler * /*smpl*/) {
    return "confidence-deepconf";
}

static void llama_sampler_confidence_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = (llama_sampler_confidence *) smpl->ctx;
    if (!ctx || !cur_p || cur_p->size == 0) {
        return;
    }
    if (ctx->suppress_next) {
        ctx->suppress_next = false;
        return;
    }

    const size_t n = cur_p->size;
    float max_l = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const float l = cur_p->data[i].logit;
        if (std::isfinite(l) && l > max_l) {
            max_l = l;
        }
    }
    if (!std::isfinite(max_l)) {
        return;
    }

    double sum_exp = 0.0;
    double sum_finite_logits = 0.0;
    size_t n_finite = 0;
    ctx->scratch_logits.clear();
    ctx->scratch_logits.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        const float l = cur_p->data[i].logit;
        if (std::isfinite(l)) {
            const double diff = static_cast<double>(l - max_l);
            sum_exp += std::exp(diff);
            const double clamped_l = std::max(diff, -50.0);
            sum_finite_logits += (static_cast<double>(max_l) + clamped_l);
            ++n_finite;
            ctx->scratch_logits.push_back(l);
        }
    }
    if (n_finite == 0 || !(sum_exp > 0.0)) {
        return;
    }

    const double lse = static_cast<double>(max_l) + std::log(sum_exp);

    const size_t k = std::min<size_t>(static_cast<size_t>(std::max<int32_t>(1, ctx->topk)), ctx->scratch_logits.size());
    if (k < ctx->scratch_logits.size()) {
        std::nth_element(
            ctx->scratch_logits.begin(),
            ctx->scratch_logits.begin() + static_cast<std::ptrdiff_t>(k),
            ctx->scratch_logits.end(),
            std::greater<float>());
    }
    double neg_logp_sum = 0.0;
    for (size_t j = 0; j < k; ++j) {
        const double logp = std::max(static_cast<double>(ctx->scratch_logits[j]) - lse, -50.0);
        neg_logp_sum += -logp;
    }
    const float c_i = static_cast<float>(neg_logp_sum / static_cast<double>(k));

    const double mean_l = sum_finite_logits / static_cast<double>(n_finite);
    const double sc_i = std::max(0.0, lse - std::log(static_cast<double>(n_finite)) - mean_l);

    if (ctx->ring.empty()) {
        ctx->ring.assign(static_cast<size_t>(std::max<int32_t>(1, ctx->window)), 0.0f);
    }
    const int32_t w = static_cast<int32_t>(ctx->ring.size());
    if (ctx->ring_count == w) {
        ctx->ring_sum -= static_cast<double>(ctx->ring[static_cast<size_t>(ctx->ring_head)]);
    } else {
        ++ctx->ring_count;
    }
    ctx->ring[static_cast<size_t>(ctx->ring_head)] = c_i;
    ctx->ring_sum += static_cast<double>(c_i);
    ctx->ring_head = (ctx->ring_head + 1) % w;

    ++ctx->n_tokens;
    ctx->last_token_conf = c_i;
    ctx->group_conf      = static_cast<float>(ctx->ring_sum / static_cast<double>(ctx->ring_count));
    ctx->conf_sum       += static_cast<double>(c_i);
    ctx->sc_sum         += sc_i;

    if (ctx->group_conf < ctx->min_group_conf) {
        ctx->min_group_conf = ctx->group_conf;
    }

    const int32_t min_prune_tokens = std::min<int32_t>(w, 16);
    if (ctx->prune_threshold > 0.0f && ctx->n_tokens >= min_prune_tokens && ctx->group_conf < ctx->prune_threshold) {
        ctx->should_prune = true;
    }
}

static void llama_sampler_confidence_reset(struct llama_sampler * smpl) {
    auto * ctx = (llama_sampler_confidence *) smpl->ctx;
    std::fill(ctx->ring.begin(), ctx->ring.end(), 0.0f);
    ctx->ring_head       = 0;
    ctx->ring_count      = 0;
    ctx->ring_sum        = 0.0;
    ctx->n_tokens        = 0;
    ctx->last_token_conf = 0.0f;
    ctx->group_conf      = 0.0f;
    ctx->min_group_conf  = std::numeric_limits<float>::infinity();
    ctx->conf_sum        = 0.0;
    ctx->sc_sum          = 0.0;
    ctx->should_prune    = false;
    ctx->suppress_next   = false;
}

static struct llama_sampler * llama_sampler_confidence_clone(const struct llama_sampler * smpl) {
    const auto * ctx = (const llama_sampler_confidence *) smpl->ctx;
    auto * copy = new llama_sampler_confidence(*ctx);
    return llama_sampler_init(smpl->iface, copy);
}

static void llama_sampler_confidence_free(struct llama_sampler * smpl) {
    auto * ctx = (llama_sampler_confidence *) smpl->ctx;
    delete ctx;
}

static struct llama_sampler_i llama_sampler_confidence_i = {
    /* .name              = */ llama_sampler_confidence_name,
    /* .accept            = */ nullptr,
    /* .apply             = */ llama_sampler_confidence_apply,
    /* .reset             = */ llama_sampler_confidence_reset,
    /* .clone             = */ llama_sampler_confidence_clone,
    /* .free              = */ llama_sampler_confidence_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

llama_sampler * llama_sampler_init_confidence(
        int32_t topk,
        int32_t window,
        float   prune_threshold) {
    auto * ctx = new llama_sampler_confidence();
    ctx->topk            = std::max<int32_t>(1, topk);
    ctx->window          = std::max<int32_t>(1, window);
    ctx->prune_threshold = std::max<float>(0.0f, prune_threshold);
    ctx->ring.assign(static_cast<size_t>(ctx->window), 0.0f);
    return llama_sampler_init(&llama_sampler_confidence_i, ctx);
}

void llama_sampler_confidence_set_threshold(llama_sampler * smpl, float threshold) {
    if (!smpl || smpl->iface != &llama_sampler_confidence_i) {
        return;
    }
    auto * ctx = (llama_sampler_confidence *) smpl->ctx;
    ctx->prune_threshold = std::max<float>(0.0f, threshold);
    const int32_t min_prune_tokens = std::min<int32_t>(std::max<int32_t>(1, ctx->window), 16);
    if (ctx->prune_threshold > 0.0f && ctx->n_tokens >= min_prune_tokens && ctx->group_conf < ctx->prune_threshold) {
        ctx->should_prune = true;
    }
}

llama_confidence_stats llama_sampler_confidence_get_stats(const llama_sampler * smpl) {
    llama_confidence_stats st;
    if (!smpl || smpl->iface != &llama_sampler_confidence_i) {
        return st;
    }
    const auto * ctx = (const llama_sampler_confidence *) smpl->ctx;
    st.active          = true;
    st.n_tokens        = ctx->n_tokens;
    st.last_token_conf = ctx->last_token_conf;
    st.group_conf      = ctx->group_conf;
    st.min_group_conf  = (ctx->n_tokens > 0 && std::isfinite(ctx->min_group_conf)) ? ctx->min_group_conf : 0.0f;
    st.mean_conf       = (ctx->n_tokens > 0) ? static_cast<float>(ctx->conf_sum / static_cast<double>(ctx->n_tokens)) : 0.0f;
    st.self_certainty  = (ctx->n_tokens > 0) ? static_cast<float>(ctx->sc_sum / static_cast<double>(ctx->n_tokens)) : 0.0f;
    st.prune_threshold = ctx->prune_threshold;
    st.should_prune    = ctx->should_prune;
    return st;
}

llama_confidence_stats common_sampler_get_confidence_stats(const struct common_sampler * gsmpl) {
    llama_confidence_stats st;
    if (!gsmpl || !gsmpl->chain) {
        return st;
    }
    const int n = llama_sampler_chain_n(gsmpl->chain);
    for (int i = 0; i < n; ++i) {
        const llama_sampler * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        if (smpl && smpl->iface == &llama_sampler_confidence_i) {
            return llama_sampler_confidence_get_stats(smpl);
        }
    }
    return st;
}

void common_sampler_set_confidence_threshold(struct common_sampler * gsmpl, float threshold) {
    if (!gsmpl || !gsmpl->chain) {
        return;
    }
    const int n = llama_sampler_chain_n(gsmpl->chain);
    for (int i = 0; i < n; ++i) {
        llama_sampler * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        if (smpl && smpl->iface == &llama_sampler_confidence_i) {
            llama_sampler_confidence_set_threshold(smpl, threshold);
        }
    }
}

float llama_deepconf_calibrate_threshold(const std::vector<float> & warmup_min_confs, float eta_keep_pct) {
    if (warmup_min_confs.empty() || !(eta_keep_pct > 0.0f)) {
        return 0.0f;
    }
    std::vector<float> sorted;
    sorted.reserve(warmup_min_confs.size());
    for (float v : warmup_min_confs) {
        if (std::isfinite(v)) {
            sorted.push_back(v);
        }
    }
    if (sorted.empty()) {
        return 0.0f;
    }
    std::sort(sorted.begin(), sorted.end());
    const float clamped_eta = std::clamp(eta_keep_pct, 1.0f, 100.0f);
    const double q = static_cast<double>(100.0f - clamped_eta) / 100.0;
    const double pos = q * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(sorted.size() - 1, lo + 1);
    const double frac = pos - static_cast<double>(lo);
    return static_cast<float>(sorted[lo] * (1.0 - frac) + sorted[hi] * frac);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!common_grammar_value(params.grammar).empty()) {
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
        if (!grmr) {
            throw std::runtime_error("failed to parse grammar: llguidance grammar could not be compiled");
        }
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    throw std::runtime_error(
                        "unknown grammar trigger type: " + std::to_string(trigger.type));
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    {
        std::vector<llama_logit_bias> merged = params.logit_bias;

        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
        }
    }

    if (params.think_branch_penalty > 0.0f) {
        samplers.push_back(llama_sampler_init_think_branch_penalty(vocab, params.think_branch_penalty, params.think_branch_markers));
    }

    if (params.reasoning_budget >= 0) {
        samplers.push_back(llama_sampler_init_reasoning_budget(vocab, params.reasoning_budget));
    }

    bool is_pure_greedy = false;

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below
        bool has_infill     = false;

        for (const auto & cnstr : params.samplers) {
            if (cnstr == COMMON_SAMPLER_TYPE_ADAPTIVE_P) { use_adaptive_p = true; }
            if (cnstr == COMMON_SAMPLER_TYPE_INFILL)     { has_infill     = true; }
        }

        const bool greedy = !use_adaptive_p && params.n_probs == 0 && !params.samplers.empty() &&
            ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
             (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));

        const bool no_logit_mods =
            samplers.empty() && !grmr && !rbudget && !has_infill &&
            params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f &&
            params.dry_multiplier == 0.0f && params.no_repeat_ngram_size == 0 && params.eos_ramp_max_tokens == 0;

        is_pure_greedy = greedy && no_logit_mods;

        if (is_pure_greedy) {
            // Pure greedy argmax is invariant under top_k/top_p/min_p/xtc/typ_p/temp; emitting only
            // greedy allows 100% GPU backend offload (GGML_OP_ARGMAX) and skips dead CPU filters.
            samplers.push_back(llama_sampler_init_greedy());
        } else {
            for (const auto & cnstr : params.samplers) {
                switch (cnstr) {
                    case COMMON_SAMPLER_TYPE_DRY:
                        {
                            std::vector<const char *> c_breakers;
                            c_breakers.reserve(params.dry_sequence_breakers.size());
                            for (const auto & str : params.dry_sequence_breakers) {
                                c_breakers.push_back(str.c_str());
                            }
                            samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                        }
                        break;
                    case COMMON_SAMPLER_TYPE_TOP_K:
                        samplers.push_back(llama_sampler_init_top_k(params.top_k));
                        break;
                    case COMMON_SAMPLER_TYPE_TOP_P:
                        samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                        break;
                    case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                        samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                        break;
                    case COMMON_SAMPLER_TYPE_MIN_P:
                        samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                        break;
                    case COMMON_SAMPLER_TYPE_XTC:
                        samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                        break;
                    case COMMON_SAMPLER_TYPE_TYPICAL_P:
                        samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                        break;
                    case COMMON_SAMPLER_TYPE_TEMPERATURE:
                        samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                        break;
                    case COMMON_SAMPLER_TYPE_INFILL:
                        samplers.push_back(llama_sampler_init_infill(vocab));
                        break;
                    case COMMON_SAMPLER_TYPE_PENALTIES:
                        samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                        break;
                    case COMMON_SAMPLER_TYPE_NO_REPEAT_NGRAM:
                        samplers.push_back(llama_sampler_init_no_repeat_ngram(
                            params.no_repeat_ngram_size,
                            params.no_repeat_ngram_window,
                            nullptr, 0));
                        break;
                    case COMMON_SAMPLER_TYPE_EOS_RAMP:
                        {
                            llama_token eos = llama_vocab_eos(vocab);
                            samplers.push_back(llama_sampler_init_eos_ramp(
                                eos,
                                params.eos_ramp_strategy,
                                params.eos_ramp_max_tokens,
                                params.eos_ramp_threshold,
                                params.eos_ramp_boost,
                                params.eos_ramp_entropy_threshold,
                                params.eos_ramp_entropy_smoothing));
                        }
                        break;
                    case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                        // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                        // a single token, so we will add `dist` at the end of the chain by default,
                        // unless the user specifically included `adaptive-p`. we set this flag here
                        // so we know to add the sampler at the very end.
                        use_adaptive_p = true;
                        break;
                    default:
                        GGML_ASSERT(false && "unknown sampler type");
                }
            }
            if (use_adaptive_p) {
                // only if user explicitly included adaptive-p sampler
                samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
            } else {
                // Keep distribution sampling when callers request probabilities.
                samplers.push_back(greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(params.seed));
            }
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    const bool need_conf_tracker =
        params.confidence_tracking || params.deepconf_eta > 0.0f || params.deepconf_min_conf > 0.0f;
    if (need_conf_tracker) {
        samplers.push_back(llama_sampler_init_confidence(
            params.deepconf_topk,
            params.deepconf_window,
            params.deepconf_min_conf));
    }

    if ((grmr || need_conf_tracker || params.think_branch_penalty > 0.0f || params.reasoning_budget >= 0) && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, confidence, think_branch_penalty, or reasoning_budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    auto * result = new common_sampler {
        /* .params               = */ params,
        /* .grmr                 = */ grmr,
        /* .rbudget              = */ rbudget,
        /* .chain                = */ chain,
        /* .prev                 = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur                  = */ {},
        /* .cur_p                = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng                  = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
        /* .is_pure_greedy       = */ is_pure_greedy,
        /* .vocab                = */ vocab,
        /* .ff_companion         = */ nullptr,
        /* .jump_forward_enabled = */ (grmr != nullptr && llama_sampler_is_llg(grmr) && common_llg_jump_forward_enabled()),
        /* .enable_rollback      = */ false,
        /* .grmr_ring            = */ {},
        /* .grmr_ring_head       = */ 0,
        /* .grmr_ring_count      = */ 0,
        /* .accept_ring          = */ {},
        /* .accept_ring_head     = */ 0,
        /* .accept_ring_count    = */ 0,
    };

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->clear_grmr_history();
    llama_sampler_free(gsmpl->ff_companion);
    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                    if (gsmpl->ff_companion) {
                        llama_sampler_accept(gsmpl->ff_companion, end_token);
                    }
                }
            }
        }
    }

    if (gsmpl->grmr) {
        if (gsmpl->enable_rollback || llama_sampler_is_llg(gsmpl->grmr)) {
            gsmpl->push_accept_flag(accept_grammar);
        }

        if (accept_grammar) {
            // Only snapshot native GBNF grammar state when speculative rollback is explicitly enabled;
            // non-speculative GBNF requests pay zero cloning overhead.
            if (gsmpl->enable_rollback && !llama_sampler_is_llg(gsmpl->grmr)) {
                gsmpl->push_grmr_snapshot(llama_sampler_clone(gsmpl->grmr));
            }
            llama_sampler_accept(gsmpl->grmr, token);
            if (gsmpl->ff_companion) {
                llama_sampler_accept(gsmpl->ff_companion, token);
            }
        }
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    // Copy only the live grammar/sampler state; start the clone with an empty rollback ring
    // to avoid O(64) deep-cloning historical GBNF snapshots.
    return new common_sampler {
        /* .params               = */ gsmpl->params,
        /* .grmr                 = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget              = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain                = */ llama_sampler_clone(gsmpl->chain),
        /* .prev                 = */ gsmpl->prev,
        /* .cur                  = */ gsmpl->cur,
        /* .cur_p                = */ gsmpl->cur_p,
        /* .rng                  = */ gsmpl->rng,
        /* .is_pure_greedy       = */ gsmpl->is_pure_greedy,
        /* .vocab                = */ gsmpl->vocab,
        /* .ff_companion         = */ gsmpl->ff_companion ? llama_sampler_clone(gsmpl->ff_companion) : nullptr,
        /* .jump_forward_enabled = */ gsmpl->jump_forward_enabled,
        /* .enable_rollback      = */ gsmpl->enable_rollback,
        /* .grmr_ring            = */ {},
        /* .grmr_ring_head       = */ 0,
        /* .grmr_ring_count      = */ 0,
        /* .accept_ring          = */ {},
        /* .accept_ring_head     = */ 0,
        /* .accept_ring_count    = */ 0,
    };
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    if (src->grmr && dst->grmr) {
        if (src->grmr->iface && src->grmr->iface->copy_state) {
            llama_sampler_copy(src->grmr, dst->grmr);
        } else {
            // Native GBNF grammar sampler has no copy_state hook; clone only the live PDA state
            llama_sampler_free(dst->grmr);
            dst->grmr = llama_sampler_clone(src->grmr);
        }
    }
    if (src->rbudget && dst->rbudget) {
        if (src->rbudget->iface && src->rbudget->iface->copy_state) {
            llama_sampler_copy(src->rbudget, dst->rbudget);
        } else {
            llama_sampler_free(dst->rbudget);
            dst->rbudget = llama_sampler_clone(src->rbudget);
        }
    }
    llama_sampler_copy(src->chain, dst->chain);

    llama_sampler_free(dst->ff_companion);
    dst->ff_companion = src->ff_companion ? llama_sampler_clone(src->ff_companion) : nullptr;

    // Do NOT deep-clone historical snapshots on copy; start with an empty rollback ring.
    dst->clear_grmr_history();
    dst->enable_rollback      = src->enable_rollback;
    dst->jump_forward_enabled = src->jump_forward_enabled;
    dst->vocab                = src->vocab;

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->rng        = src->rng;
    dst->t_total_us = src->t_total_us;
}

void common_sampler_set_jump_forward(
        struct common_sampler * gsmpl,
        bool                    enabled,
        const std::string     & json_schema) {
    if (!gsmpl) {
        return;
    }
    const bool eff_enabled = enabled && common_llg_jump_forward_enabled();
    gsmpl->jump_forward_enabled = eff_enabled;

    llama_sampler_free(gsmpl->ff_companion);
    gsmpl->ff_companion = nullptr;

    if (eff_enabled && gsmpl->grmr && !llama_sampler_is_llg(gsmpl->grmr) &&
        !json_schema.empty() && gsmpl->vocab != nullptr) {
        gsmpl->ff_companion = llama_sampler_init_llg(gsmpl->vocab, "json_schema", json_schema.c_str());
    }
}

bool common_sampler_is_jump_forward_enabled(const struct common_sampler * gsmpl) {
    return gsmpl != nullptr && gsmpl->jump_forward_enabled && common_llg_jump_forward_enabled();
}

void common_sampler_set_rollback_enabled(struct common_sampler * gsmpl, bool enabled) {
    if (!gsmpl) {
        return;
    }
    gsmpl->enable_rollback = enabled;
    if (!enabled) {
        gsmpl->clear_grmr_history();
    }
}

bool common_sampler_is_rollback_enabled(const struct common_sampler * gsmpl) {
    return gsmpl != nullptr && gsmpl->enable_rollback;
}

size_t common_sampler_rollback_history_size(const struct common_sampler * gsmpl) {
    return gsmpl ? gsmpl->grmr_ring_count : 0;
}

void common_sampler_restore_non_grammar(const struct common_sampler * src, struct common_sampler * dst) {
    if (!src || !dst) {
        return;
    }
    if (src->chain && dst->chain) {
        llama_sampler_copy(src->chain, dst->chain);
    }
    if (src->rbudget && dst->rbudget) {
        llama_sampler_copy(src->rbudget, dst->rbudget);
    }
    dst->rng = src->rng;
}

void common_sampler_apply_grammar(struct common_sampler * gsmpl, llama_token_data_array * cur_p) {
    if (!gsmpl || !gsmpl->grmr || !cur_p) {
        return;
    }
    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(gsmpl->grmr, cur_p);
    }
}

std::vector<llama_token> common_sampler_compute_ff_tokens(
        struct common_sampler * gsmpl,
        size_t                  max_tokens) {
    if (!gsmpl || max_tokens == 0 || !gsmpl->jump_forward_enabled || !common_llg_jump_forward_enabled()) {
        return {};
    }
    if (!grammar_should_apply(gsmpl)) {
        return {};
    }
    if (llama_sampler_is_llg(gsmpl->grmr)) {
        return llama_sampler_llg_compute_ff_tokens(gsmpl->grmr, max_tokens);
    }
    if (gsmpl->ff_companion != nullptr) {
        auto cand = llama_sampler_llg_compute_ff_tokens(gsmpl->ff_companion, max_tokens);
        if (cand.empty()) {
            return {};
        }
        // Cross-validate every fast-forward token against a clone of the active GBNF grammar
        // so we guarantee 100% grammar soundness even if GBNF formatting differs slightly.
        llama_sampler * probe = llama_sampler_clone(gsmpl->grmr);
        if (!probe) {
            return {};
        }
        std::vector<llama_token> verified;
        verified.reserve(cand.size());
        for (llama_token tok : cand) {
            llama_token_data       td  = { tok, 0.0f, 0.0f };
            llama_token_data_array arr = { &td, 1, -1, false };
            llama_sampler_apply(probe, &arr);
            if (td.logit == -INFINITY) {
                break;
            }
            llama_sampler_accept(probe, tok);
            verified.push_back(tok);
        }
        llama_sampler_free(probe);
        return verified;
    }
    return {};
}

bool common_sampler_rollback(struct common_sampler * gsmpl, size_t n_tokens) {
    if (!gsmpl) {
        return false;
    }
    if (n_tokens == 0) {
        return true;
    }

    constexpr size_t kCap = common_sampler::kMaxRollbackHistory;
    size_t n_grmr_rewinds = 0;
    if (gsmpl->grmr) {
        if (n_tokens > gsmpl->accept_ring_count) {
            return false;
        }
        for (size_t i = 0; i < n_tokens; ++i) {
            const size_t idx = (gsmpl->accept_ring_head + kCap - 1 - i) % kCap;
            if (gsmpl->accept_ring[idx]) {
                ++n_grmr_rewinds;
            }
        }

        if (n_grmr_rewinds > 0) {
            if (llama_sampler_is_llg(gsmpl->grmr)) {
                if (!llama_sampler_llg_rollback(gsmpl->grmr, n_grmr_rewinds)) {
                    return false;
                }
            } else {
                if (n_grmr_rewinds > gsmpl->grmr_ring_count) {
                    return false;
                }
                llama_sampler * restored = nullptr;
                for (size_t i = 0; i < n_grmr_rewinds; ++i) {
                    gsmpl->grmr_ring_head = (gsmpl->grmr_ring_head + kCap - 1) % kCap;
                    llama_sampler * snap = gsmpl->grmr_ring[gsmpl->grmr_ring_head];
                    gsmpl->grmr_ring[gsmpl->grmr_ring_head] = nullptr;
                    --gsmpl->grmr_ring_count;
                    if (i + 1 == n_grmr_rewinds) {
                        restored = snap;
                    } else if (snap != nullptr) {
                        llama_sampler_free(snap);
                    }
                }
                if (!restored) {
                    return false;
                }
                llama_sampler_free(gsmpl->grmr);
                gsmpl->grmr = restored;
            }

            if (gsmpl->ff_companion) {
                llama_sampler_llg_rollback(gsmpl->ff_companion, n_grmr_rewinds);
            }
        }

        gsmpl->accept_ring_head   = (gsmpl->accept_ring_head + kCap - (n_tokens % kCap)) % kCap;
        gsmpl->accept_ring_count -= n_tokens;
    }

    for (size_t i = 0; i < n_tokens; ++i) {
        gsmpl->prev.pop_back();
    }
    return true;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);
        LOG_INF("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

bool common_sampler_is_backend_sampling(const struct common_sampler * gsmpl) {
    return gsmpl != nullptr && gsmpl->params.backend_sampling;
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    // Fast path 1: backend sampler already produced the exact token on GPU.
    // Avoid touching host logits (which are skipped when backend sampling is active).
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            if (gsmpl->params.n_probs > 0) {
                gsmpl->set_logits(ctx, idx);
                for (size_t i = 0; i < cur_p.size; ++i) {
                    if (cur_p.data[i].id == id) {
                        cur_p.selected = i;
                        break;
                    }
                }
            }

            return id;
        }
    }

    // Fast path 2: pure greedy argmax directly on raw logits (avoids allocating/filling a
    // full-vocab llama_token_data vector during speculative tree verification).
    if (gsmpl->is_pure_greedy && !grmr &&
        (!rbudget || common_reasoning_budget_get_state(rbudget) != REASONING_BUDGET_FORCING)) {
        const float * logits = llama_get_logits_ith(ctx, idx);
        if (logits != nullptr) {
            const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
            if (n_vocab > 0) {
                int best_i0 = 0, best_i1 = 0, best_i2 = 0, best_i3 = 0;
                float best_v0 = logits[0], best_v1 = -INFINITY, best_v2 = -INFINITY, best_v3 = -INFINITY;
                int v = 0;
                for (; v + 3 < n_vocab; v += 4) {
                    const float l0 = logits[v + 0];
                    const float l1 = logits[v + 1];
                    const float l2 = logits[v + 2];
                    const float l3 = logits[v + 3];
                    if (l0 > best_v0) { best_v0 = l0; best_i0 = v + 0; }
                    if (l1 > best_v1) { best_v1 = l1; best_i1 = v + 1; }
                    if (l2 > best_v2) { best_v2 = l2; best_i2 = v + 2; }
                    if (l3 > best_v3) { best_v3 = l3; best_i3 = v + 3; }
                }
                int best_i = best_i0;
                float best_v = best_v0;
                if (best_v1 > best_v || (best_v1 == best_v && best_i1 < best_i)) { best_v = best_v1; best_i = best_i1; }
                if (best_v2 > best_v || (best_v2 == best_v && best_i2 < best_i)) { best_v = best_v2; best_i = best_i2; }
                if (best_v3 > best_v || (best_v3 == best_v && best_i3 < best_i)) { best_v = best_v3; best_i = best_i3; }
                for (; v < n_vocab; ++v) {
                    if (logits[v] > best_v) { best_v = logits[v]; best_i = v; }
                }
                return (llama_token) best_i;
            }
        }
    }

    gsmpl->set_logits(ctx, idx);

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    gsmpl->set_logits(ctx, idx);

    llama_sampler_apply(rbudget,  &cur_p);

    if (chain) {
        const int n_smpl = llama_sampler_chain_n(chain);
        for (int i = 0; i < n_smpl; ++i) {
            llama_sampler * s = llama_sampler_chain_get(chain, i);
            if (s && s->iface == &llama_sampler_confidence_i) {
                ((llama_sampler_confidence *) s->ctx)->suppress_next = true;
            }
        }
    }

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const auto & q     = draft_q[i];

        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // q_x is never 0 for a token the draft produced, but guard the divide
        const float q_x = prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

bool common_sampler_has_grammar(const struct common_sampler * gsmpl) {
    return gsmpl != nullptr && (gsmpl->grmr != nullptr || gsmpl->rbudget != nullptr);
}

std::vector<llama_token> common_sampler_sample_and_accept_n_fly(
        struct common_sampler  * gsmpl,
        struct llama_context   * ctx,
        const std::vector<int> & idxs,
        const llama_tokens     & draft,
        common_fly_verifier    * fly,
        float                    eval_temp,
        bool                     grammar_first) {
    if (fly == nullptr || !fly->cfg.enabled || common_sampler_has_grammar(gsmpl)) {
        return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
    }

    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    const llama_vocab * vocab   = llama_model_get_vocab(llama_get_model(ctx));
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    common_fly_round_state rs;
    common_sampler_ptr smpl_confirm_ckpt;
    bool updated_aimd = false;

    size_t i = 0;
    for (; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        if (draft[i] == id) {
            common_sampler_accept(gsmpl, id, true);
            result.push_back(id);
            fly->on_exact_match(rs, (int32_t) (i + 1));
            smpl_confirm_ckpt.reset();

            if (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size()) {
                break;
            }
            continue;
        }

        const float * logits = llama_get_logits_ith(ctx, idxs[i]);
        const common_fly_dist dist = common_fly_verifier::compute_top64_dist(logits, n_vocab, eval_temp);
        float delta_kl = 0.0f;
        if (logits != nullptr &&
                fly->can_accept_relaxed(dist, logits, n_vocab, id, draft[i], rs, &delta_kl)) {
            if (!rs.has_pending()) {
                smpl_confirm_ckpt.reset(common_sampler_clone(gsmpl));
            }
            fly->on_tentative_fly(rs, delta_kl, id);
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }

        const llama_token rollback_tok = rs.rollback_tok;
        const int32_t     last_exact   = rs.last_exact_len;
        if (fly->finalize_round(rs)) {
            const size_t n_rewind = result.size() > (size_t) last_exact ? (result.size() - (size_t) last_exact) : 0;
            result.resize((size_t) last_exact);
            if (n_rewind > 0 && common_sampler_is_rollback_enabled(gsmpl) && common_sampler_rollback(gsmpl, n_rewind)) {
                if (smpl_confirm_ckpt) {
                    common_sampler_restore_non_grammar(smpl_confirm_ckpt.get(), gsmpl);
                }
            } else if (smpl_confirm_ckpt) {
                common_sampler_copy(smpl_confirm_ckpt.get(), gsmpl);
            }
            common_sampler_accept(gsmpl, rollback_tok, true);
            result.push_back(rollback_tok);
        } else {
            common_sampler_accept(gsmpl, id, true);
            result.push_back(id);
        }
        goto fly_done;
    }

    if (rs.has_pending()) {
        const llama_token rollback_tok = rs.rollback_tok;
        const int32_t     last_exact   = rs.last_exact_len;
        if (fly->finalize_round(rs)) {
            const size_t n_rewind = result.size() > (size_t) last_exact ? (result.size() - (size_t) last_exact) : 0;
            result.resize((size_t) last_exact);
            if (n_rewind > 0 && common_sampler_is_rollback_enabled(gsmpl) && common_sampler_rollback(gsmpl, n_rewind)) {
                // O(1) grammar/PDA rollback succeeded; restore non-grammar chain/rbudget/rng if checkpointed
                if (smpl_confirm_ckpt) {
                    common_sampler_restore_non_grammar(smpl_confirm_ckpt.get(), gsmpl);
                }
            } else if (smpl_confirm_ckpt) {
                common_sampler_copy(smpl_confirm_ckpt.get(), gsmpl);
            }
            common_sampler_accept(gsmpl, rollback_tok, true);
            result.push_back(rollback_tok);
            goto fly_done;
        }
        updated_aimd = true;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);
        if (!updated_aimd) {
            fly->update_aimd();
        }
    }

fly_done:
    for (llama_token tok : result) {
        fly->observe_committed(tok);
    }
    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n_fly(
        struct common_sampler * gsmpl,
        struct llama_context  * ctx,
        const llama_tokens    & draft,
        common_fly_verifier   * fly,
        float                   eval_temp,
        bool                    grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = (int) i;
    }
    return common_sampler_sample_and_accept_n_fly(gsmpl, ctx, idxs, draft, fly, eval_temp, grammar_first);
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        case COMMON_SAMPLER_TYPE_NO_REPEAT_NGRAM: return 'n';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        case COMMON_SAMPLER_TYPE_NO_REPEAT_NGRAM: return "no_repeat_ngram";
        case COMMON_SAMPLER_TYPE_EOS_RAMP:       return "eos_ramp";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",             COMMON_SAMPLER_TYPE_DRY             },
            { "top_k",           COMMON_SAMPLER_TYPE_TOP_K           },
            { "top_p",           COMMON_SAMPLER_TYPE_TOP_P           },
            { "top_n_sigma",     COMMON_SAMPLER_TYPE_TOP_N_SIGMA     },
            { "typ_p",           COMMON_SAMPLER_TYPE_TYPICAL_P       },
            { "min_p",           COMMON_SAMPLER_TYPE_MIN_P           },
            { "temperature",     COMMON_SAMPLER_TYPE_TEMPERATURE     },
            { "xtc",             COMMON_SAMPLER_TYPE_XTC             },
            { "infill",          COMMON_SAMPLER_TYPE_INFILL          },
            { "penalties",       COMMON_SAMPLER_TYPE_PENALTIES       },
            { "adaptive_p",      COMMON_SAMPLER_TYPE_ADAPTIVE_P      },
            { "no_repeat_ngram", COMMON_SAMPLER_TYPE_NO_REPEAT_NGRAM },
            { "eos_ramp",        COMMON_SAMPLER_TYPE_EOS_RAMP        },
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus",   COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",      COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",       COMMON_SAMPLER_TYPE_TYPICAL_P});
        alias_name_map.insert({"typical",   COMMON_SAMPLER_TYPE_TYPICAL_P});
        alias_name_map.insert({"typical-p", COMMON_SAMPLER_TYPE_TYPICAL_P});
        alias_name_map.insert({"ngram-ban", COMMON_SAMPLER_TYPE_NO_REPEAT_NGRAM});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_NO_REPEAT_NGRAM), COMMON_SAMPLER_TYPE_NO_REPEAT_NGRAM },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}
