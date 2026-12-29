#include "llama-suffix-tree.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

constexpr int32_t kNumOrders = 4;
constexpr std::array<int32_t, kNumOrders> kOrders = { 16, 8, 4, 2 };
constexpr int32_t kNumSources = 4; // HISTORY=0, PROMPT=1, REPO_CLS=2, PREDICTION=3
constexpr int32_t kLenBuckets = 6;
constexpr int32_t kMaxAlive   = 16;

inline int source_to_idx(enum llama_suffix_source src) {
    switch (src) {
        case LLAMA_SUFFIX_SRC_HISTORY:    return 0;
        case LLAMA_SUFFIX_SRC_PROMPT:     return 1;
        case LLAMA_SUFFIX_SRC_REPO_CLS:   return 2;
        case LLAMA_SUFFIX_SRC_PREDICTION: return 3;
        default:                               return -1;
    }
}

inline enum llama_suffix_source idx_to_source(int idx) {
    switch (idx) {
        case 0:  return LLAMA_SUFFIX_SRC_HISTORY;
        case 1:  return LLAMA_SUFFIX_SRC_PROMPT;
        case 2:  return LLAMA_SUFFIX_SRC_REPO_CLS;
        case 3:  return LLAMA_SUFFIX_SRC_PREDICTION;
        default: return LLAMA_SUFFIX_SRC_NONE;
    }
}

inline uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 1u) {
        return 1u;
    }
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

inline int len_bucket_of(int32_t match_len) {
    if (match_len < 2)  return 0;
    if (match_len < 4)  return 1;
    if (match_len < 8)  return 2;
    if (match_len < 16) return 3;
    if (match_len < 32) return 4;
    return 5;
}

inline uint64_t hash_step(uint64_t h, int32_t tok) {
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h *= 1099511628211ull;
    return h;
}

inline uint32_t hash_fold_u32(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return static_cast<uint32_t>(h);
}

struct source_index {
    uint32_t max_tokens   = 32768u;
    uint32_t ring_cap     = 0u;
    uint32_t ring_mask    = 0u;
    uint32_t hash_cap     = 0u;
    uint32_t hash_mask    = 0u;

    uint64_t total_pushed = 0u;
    uint64_t base_pos     = 0u;
    uint64_t evicted      = 0u;

    std::vector<int32_t>                        tokens;
    std::array<std::vector<uint32_t>, kNumOrders> head;
    std::array<std::vector<uint32_t>, kNumOrders> prev;

    void configure(uint32_t max_tok) {
        max_tokens = std::max<uint32_t>(64u, max_tok);
    }

    void ensure_allocated() {
        if (ring_cap != 0u) {
            return;
        }
        ring_cap  = next_pow2_u32(max_tokens);
        ring_mask = ring_cap - 1u;
        hash_cap  = std::clamp<uint32_t>(ring_cap, 4096u, 65536u);
        hash_mask = hash_cap - 1u;

        tokens.assign(ring_cap, 0);
        for (int o = 0; o < kNumOrders; ++o) {
            head[static_cast<size_t>(o)].assign(hash_cap, 0u);
            prev[static_cast<size_t>(o)].assign(ring_cap, 0u);
        }
    }

    void clear() {
        total_pushed = 0u;
        base_pos     = 0u;
        if (ring_cap != 0u) {
            for (int o = 0; o < kNumOrders; ++o) {
                std::fill(head[static_cast<size_t>(o)].begin(), head[static_cast<size_t>(o)].end(), 0u);
            }
        }
    }

    inline uint32_t live_size() const {
        return static_cast<uint32_t>(total_pushed - base_pos);
    }

    inline int32_t at_global(uint64_t g) const {
        return tokens[static_cast<size_t>(g & static_cast<uint64_t>(ring_mask))];
    }

    inline uint32_t hash_tail_at(uint64_t end_excl, int32_t n) const {
        uint64_t h = 1469598103934665603ull ^ static_cast<uint64_t>(n);
        const uint64_t from = end_excl - static_cast<uint64_t>(n);
        for (int32_t j = 0; j < n; ++j) {
            h = hash_step(h, at_global(from + static_cast<uint64_t>(j)));
        }
        return hash_fold_u32(h) & hash_mask;
    }

    void compact_if_near_u32_limit() {
        // Keep 1-based global indices safely inside uint32_t range.
        if (total_pushed < 0xF0000000ull) {
            return;
        }
        const uint32_t n_live = live_size();
        std::vector<int32_t> saved(n_live);
        for (uint32_t i = 0; i < n_live; ++i) {
            saved[i] = at_global(base_pos + i);
        }
        clear();
        append(saved.data(), saved.size(), 2);
    }

    void append(const int32_t * toks, size_t n_toks, int32_t min_match_len) {
        if (toks == nullptr || n_toks == 0) {
            return;
        }
        ensure_allocated();
        compact_if_near_u32_limit();

        for (size_t i = 0; i < n_toks; ++i) {
            const uint64_t g        = total_pushed;
            const size_t   ring_idx = static_cast<size_t>(g & static_cast<uint64_t>(ring_mask));
            tokens[ring_idx]        = toks[i];
            total_pushed            = g + 1u;

            if (total_pushed > static_cast<uint64_t>(max_tokens)) {
                base_pos = total_pushed - static_cast<uint64_t>(max_tokens);
                ++evicted;
            }

            const uint64_t live = total_pushed - base_pos;
            const uint32_t end1 = static_cast<uint32_t>(total_pushed); // 1-based continuation offset

            for (int o = 0; o < kNumOrders; ++o) {
                const int32_t n = kOrders[static_cast<size_t>(o)];
                if (n < min_match_len || static_cast<uint64_t>(n) > live) {
                    continue;
                }
                const uint32_t slot = hash_tail_at(total_pushed, n);
                auto & h_vec = head[static_cast<size_t>(o)];
                auto & p_vec = prev[static_cast<size_t>(o)];
                p_vec[ring_idx] = h_vec[slot];
                h_vec[slot]     = end1;
            }
        }
    }

    void sync(const int32_t * toks, size_t n_toks, int32_t min_match_len) {
        if (toks == nullptr || n_toks == 0) {
            clear();
            return;
        }
        const uint64_t cur_n = live_size();
        bool prefix_matches  = (base_pos == 0u && static_cast<uint64_t>(n_toks) >= cur_n);
        if (prefix_matches && cur_n > 0u) {
            if (at_global(0u) != toks[0] || at_global(cur_n - 1u) != toks[cur_n - 1u]) {
                prefix_matches = false;
            } else {
                const uint64_t check_back = std::min<uint64_t>(cur_n, 8u);
                for (uint64_t k = 1u; k < check_back; ++k) {
                    if (at_global(cur_n - 1u - k) != toks[cur_n - 1u - k]) {
                        prefix_matches = false;
                        break;
                    }
                }
            }
        }
        if (!prefix_matches) {
            clear();
            append(toks, n_toks, min_match_len);
            return;
        }
        if (static_cast<uint64_t>(n_toks) > cur_n) {
            append(toks + cur_n, n_toks - static_cast<size_t>(cur_n), min_match_len);
        }
    }
};

struct candidate_occ {
    uint64_t cont_pos; // global index in source_index where continuation starts
    int32_t  match_len;
};

} // namespace

struct llama_suffix_tree {
    llama_suffix_config cfg;
    std::array<source_index, kNumSources> sources;

    // Online Beta calibration per (source, len_bucket)
    float beta_a[kNumSources][kLenBuckets];
    float beta_b[kNumSources][kLenBuckets];

    // FastApply sequential cursor hint into PREDICTION tier
    uint64_t pred_cursor       = 0u;
    bool     pred_cursor_valid = false;

    // Telemetry
    uint64_t lookups         = 0u;
    uint64_t hits            = 0u;
    uint64_t prediction_hits = 0u;
    uint64_t repo_cls_hits   = 0u;
    uint64_t prompt_hits     = 0u;
    uint64_t history_hits    = 0u;

    void init_priors() {
        static constexpr float kPriorMean[kLenBuckets] = {
            0.42f, 0.62f, 0.78f, 0.88f, 0.94f, 0.97f
        };
        static constexpr float kSourceBoost[kNumSources] = {
            -0.05f, 0.00f, 0.03f, 0.08f
        };
        static constexpr float kStrength = 6.0f;
        for (int s = 0; s < kNumSources; ++s) {
            for (int b = 0; b < kLenBuckets; ++b) {
                const float m = std::clamp(kPriorMean[b] + kSourceBoost[s], 0.15f, 0.99f);
                beta_a[s][b] = m * kStrength;
                beta_b[s][b] = (1.0f - m) * kStrength;
            }
        }
    }

    float source_weight(int src_idx) const {
        switch (src_idx) {
            case 0:  return cfg.weight_history;
            case 1:  return cfg.weight_prompt;
            case 2:  return cfg.weight_repo_cls;
            case 3:  return cfg.weight_prediction;
            default: return 1.0f;
        }
    }

    bool query_source(
            int                      src_idx,
            const int32_t          * ctx_toks,
            size_t                   n_ctx,
            int32_t                  max_draft,
            llama_suffix_match & out) const {
        const source_index & src = sources[static_cast<size_t>(src_idx)];
        if (src.live_size() < 2u || n_ctx == 0u || max_draft <= 0) {
            return false;
        }

        const int32_t min_m    = std::max<int32_t>(1, cfg.min_match_len);
        const int32_t max_m    = std::max<int32_t>(min_m, cfg.max_match_len);
        const int32_t max_step = std::max<int32_t>(1, cfg.max_chain_steps);
        const int32_t k_cap    = std::min<int32_t>(max_draft, LLAMA_SUFFIX_MAX_DRAFT_TOKENS);

        candidate_occ alive[kMaxAlive];
        int32_t n_alive = 0;

        // FastApply O(1) sequential cursor check for PREDICTION tier.
        if (src_idx == 3 && pred_cursor_valid && pred_cursor < src.total_pushed) {
            uint64_t check_pos = pred_cursor;
            // At the start of generation (cursor == 0), lock onto pred[1..] if last context token == pred[0].
            if (check_pos == src.base_pos && src.total_pushed > src.base_pos + 1u &&
                src.at_global(src.base_pos) == ctx_toks[n_ctx - 1u]) {
                alive[n_alive++] = { src.base_pos + 1u, 1 };
            } else if (check_pos > src.base_pos && check_pos < src.total_pushed) {
                int32_t ml = 0;
                const uint64_t avail_src = check_pos - src.base_pos;
                const int32_t  limit     = static_cast<int32_t>(
                        std::min<uint64_t>(static_cast<uint64_t>(max_m),
                        std::min<uint64_t>(avail_src, static_cast<uint64_t>(n_ctx))));
                while (ml < limit &&
                       src.at_global(check_pos - 1u - static_cast<uint64_t>(ml)) ==
                       ctx_toks[n_ctx - 1u - static_cast<size_t>(ml)]) {
                    ++ml;
                }
                if (ml >= 1) {
                    alive[n_alive++] = { check_pos, ml };
                }
            }
        }

        // Compressed multi-order suffix chain lookup (longest order first).
        if (n_alive == 0) {
            for (int o = 0; o < kNumOrders && n_alive == 0; ++o) {
                const int32_t n = kOrders[static_cast<size_t>(o)];
                if (n < min_m || static_cast<size_t>(n) > n_ctx || static_cast<uint64_t>(n) >= src.live_size()) {
                    continue;
                }

                uint64_t h = 1469598103934665603ull ^ static_cast<uint64_t>(n);
                const size_t from = n_ctx - static_cast<size_t>(n);
                for (int32_t j = 0; j < n; ++j) {
                    h = hash_step(h, ctx_toks[from + static_cast<size_t>(j)]);
                }
                const uint32_t slot = hash_fold_u32(h) & src.hash_mask;

                const auto & h_vec = src.head[static_cast<size_t>(o)];
                const auto & p_vec = src.prev[static_cast<size_t>(o)];

                uint32_t cur = h_vec[slot];
                int32_t steps = 0;
                while (cur != 0u && steps < max_step && n_alive < kMaxAlive) {
                    ++steps;
                    const uint64_t e = static_cast<uint64_t>(cur);
                    // Require the full n-gram [e-n .. e-1] to still be live (not evicted).
                    if (e < src.base_pos + static_cast<uint64_t>(n)) {
                        break;
                    }
                    // Skip continuation offset at end of buffer (no continuation token yet).
                    if (e < src.total_pushed) {
                        const uint64_t avail_src = e - src.base_pos;
                        const int32_t  limit     = static_cast<int32_t>(
                                std::min<uint64_t>(static_cast<uint64_t>(max_m),
                                std::min<uint64_t>(avail_src, static_cast<uint64_t>(n_ctx))));
                        int32_t ml = 0;
                        while (ml < limit &&
                               src.at_global(e - 1u - static_cast<uint64_t>(ml)) ==
                               ctx_toks[n_ctx - 1u - static_cast<size_t>(ml)]) {
                            ++ml;
                        }
                        if (ml >= n) {
                            alive[n_alive++] = { e, ml };
                        }
                    }

                    const uint32_t nxt = p_vec[static_cast<size_t>((e - 1u) & static_cast<uint64_t>(src.ring_mask))];
                    if (nxt >= cur) {
                        break; // Strict monotonicity guard prevents wrap-around cycles
                    }
                    cur = nxt;
                }
            }
        }

        if (n_alive == 0) {
            return false;
        }

        int32_t best_ml      = 0;
        uint64_t best_cont   = 0u;
        for (int32_t i = 0; i < n_alive; ++i) {
            if (alive[i].match_len > best_ml) {
                best_ml   = alive[i].match_len;
                best_cont = alive[i].cont_pos;
            }
        }

        // Frequency-weighted continuation rollout across matching contexts (stack-allocated, zero heap allocs).
        candidate_occ cur_set[kMaxAlive];
        candidate_occ nxt_set[kMaxAlive];
        int32_t cur_n = n_alive;
        for (int32_t i = 0; i < cur_n; ++i) {
            cur_set[i] = alive[i];
        }

        const int lb = len_bucket_of(best_ml);
        const float prior_p = beta_a[src_idx][lb] / (beta_a[src_idx][lb] + beta_b[src_idx][lb]);

        int32_t n_draft = 0;
        float   conf_sum = 0.0f;

        for (int32_t pos = 0; pos < k_cap && cur_n > 0; ++pos) {
            int32_t win_tok = 0;
            double  w_sum   = 0.0;
            double  w_win   = 0.0;

            for (int32_t x = 0; x < cur_n; ++x) {
                const uint64_t idx_x = cur_set[x].cont_pos + static_cast<uint64_t>(pos);
                if (idx_x >= src.total_pushed) {
                    continue;
                }
                const int32_t tok_x = src.at_global(idx_x);
                double w_tok = 0.0;
                for (int32_t y = 0; y < cur_n; ++y) {
                    const uint64_t idx_y = cur_set[y].cont_pos + static_cast<uint64_t>(pos);
                    if (idx_y < src.total_pushed && src.at_global(idx_y) == tok_x) {
                        w_tok += static_cast<double>(cur_set[y].match_len);
                    }
                }
                w_sum += static_cast<double>(cur_set[x].match_len);
                if (w_tok > w_win) {
                    w_win   = w_tok;
                    win_tok = tok_x;
                }
            }

            if (w_sum <= 0.0) {
                break;
            }

            const float agreement = static_cast<float>(w_win / w_sum);
            // Smooth decay over draft horizon calibrated by source Beta posterior & match agreement
            const float decay = (src_idx == 3)
                    ? std::pow(0.992f, static_cast<float>(pos))
                    : std::pow(0.965f, static_cast<float>(pos));
            const float p_tok = std::clamp(prior_p * (0.35f + 0.65f * agreement) * decay, 0.05f, 0.995f);

            out.draft_tokens[n_draft] = win_tok;
            out.token_probs[n_draft]  = p_tok;
            conf_sum += p_tok;
            ++n_draft;

            int32_t nxt_n = 0;
            for (int32_t x = 0; x < cur_n; ++x) {
                const uint64_t idx_x = cur_set[x].cont_pos + static_cast<uint64_t>(pos);
                if (idx_x < src.total_pushed && src.at_global(idx_x) == win_tok) {
                    nxt_set[nxt_n++] = cur_set[x];
                }
            }
            cur_n = nxt_n;
            for (int32_t x = 0; x < cur_n; ++x) {
                cur_set[x] = nxt_set[x];
            }
        }

        if (n_draft <= 0) {
            return false;
        }

        const float len_factor = 1.0f - std::exp(-0.40f * static_cast<float>(best_ml));
        const float first_p    = out.token_probs[0];
        const float mean_p     = conf_sum / static_cast<float>(n_draft);
        float conf = std::clamp(0.60f * first_p + 0.40f * mean_p, 0.05f, 0.995f);
        conf = std::clamp(conf * (0.55f + 0.45f * len_factor), 0.05f, 0.995f);

        if (src_idx == 3) {
            // FastApply predicted output carries strong structural prior
            const float pred_floor = (best_ml >= 3) ? 0.90f : (best_ml >= 2 ? 0.82f : 0.72f);
            conf = std::max(conf, pred_floor);
        }

        out.n_draft     = n_draft;
        out.match_len   = best_ml;
        out.n_contexts  = n_alive;
        out.confidence  = conf;
        out.source      = idx_to_source(src_idx);
        out.pred_offset = (src_idx == 3) ? static_cast<int32_t>(best_cont - src.base_pos) : -1;
        out.score       = source_weight(src_idx) * static_cast<float>(best_ml) * conf;
        return true;
    }
};

extern "C" {

struct llama_suffix_config llama_suffix_config_default(void) {
    struct llama_suffix_config cfg;
    cfg.max_tokens_history    = 32768u;
    cfg.max_tokens_prompt     = 32768u;
    cfg.max_tokens_repo_cls   = 65536u;
    cfg.max_tokens_prediction = 65536u;
    cfg.min_match_len         = 2;
    cfg.max_match_len         = 64;
    cfg.max_chain_steps       = 16;
    cfg.weight_history        = 1.0f;
    cfg.weight_prompt         = 2.0f;
    cfg.weight_repo_cls       = 4.0f;
    cfg.weight_prediction     = 16.0f;
    cfg.confidence_threshold  = 0.65f;
    return cfg;
}

struct llama_suffix_tree * llama_suffix_tree_create(
        const struct llama_suffix_config * cfg) {
    auto * tree = new llama_suffix_tree();
    tree->cfg = (cfg != nullptr) ? *cfg : llama_suffix_config_default();
    tree->sources[0].configure(tree->cfg.max_tokens_history);
    tree->sources[1].configure(tree->cfg.max_tokens_prompt);
    tree->sources[2].configure(tree->cfg.max_tokens_repo_cls);
    tree->sources[3].configure(tree->cfg.max_tokens_prediction);
    tree->init_priors();
    return tree;
}

void llama_suffix_tree_destroy(struct llama_suffix_tree * tree) {
    delete tree;
}

void llama_suffix_tree_clear_all(struct llama_suffix_tree * tree) {
    if (!tree) {
        return;
    }
    for (auto & s : tree->sources) {
        s.clear();
    }
    tree->pred_cursor       = 0u;
    tree->pred_cursor_valid = false;
}

void llama_suffix_tree_clear_source(
        struct llama_suffix_tree * tree,
        enum llama_suffix_source   source) {
    if (!tree) {
        return;
    }
    const int idx = source_to_idx(source);
    if (idx < 0 || idx >= kNumSources) {
        return;
    }
    tree->sources[static_cast<size_t>(idx)].clear();
    if (idx == 3) {
        tree->pred_cursor       = 0u;
        tree->pred_cursor_valid = false;
    }
}

void llama_suffix_tree_append(
        struct llama_suffix_tree * tree,
        enum llama_suffix_source   source,
        const int32_t                 * tokens,
        size_t                          n_tokens) {
    if (!tree || !tokens || n_tokens == 0) {
        return;
    }
    const int idx = source_to_idx(source);
    if (idx < 0 || idx >= kNumSources) {
        return;
    }
    const bool was_empty = (tree->sources[static_cast<size_t>(idx)].live_size() == 0u);
    tree->sources[static_cast<size_t>(idx)].append(tokens, n_tokens, tree->cfg.min_match_len);
    if (idx == 3 && was_empty) {
        tree->pred_cursor       = tree->sources[3].base_pos;
        tree->pred_cursor_valid = true;
    }
}

void llama_suffix_tree_sync_source(
        struct llama_suffix_tree * tree,
        enum llama_suffix_source   source,
        const int32_t                 * tokens,
        size_t                          n_tokens) {
    if (!tree) {
        return;
    }
    const int idx = source_to_idx(source);
    if (idx < 0 || idx >= kNumSources) {
        return;
    }
    tree->sources[static_cast<size_t>(idx)].sync(tokens, n_tokens, tree->cfg.min_match_len);
    if (idx == 3) {
        tree->pred_cursor       = tree->sources[3].base_pos;
        tree->pred_cursor_valid = (tree->sources[3].live_size() > 0u);
    }
}

bool llama_suffix_tree_lookup(
        struct llama_suffix_tree  * tree,
        const int32_t                  * context_tokens,
        size_t                           n_context,
        int32_t                          max_draft,
        struct llama_suffix_match * out_match) {
    if (out_match != nullptr) {
        std::memset(out_match, 0, sizeof(*out_match));
        out_match->source      = LLAMA_SUFFIX_SRC_NONE;
        out_match->pred_offset = -1;
    }
    if (!tree || !context_tokens || n_context == 0 || max_draft <= 0 || !out_match) {
        return false;
    }

    ++tree->lookups;

    bool has_best = false;
    llama_suffix_match best{};
    best.source      = LLAMA_SUFFIX_SRC_NONE;
    best.pred_offset = -1;

    // Evaluate sources from highest priority to lowest (PREDICTION -> REPO_CLS -> PROMPT -> HISTORY).
    for (int s = kNumSources - 1; s >= 0; --s) {
        if (tree->sources[static_cast<size_t>(s)].live_size() < 2u) {
            continue;
        }
        llama_suffix_match cand{};
        if (!tree->query_source(s, context_tokens, n_context, max_draft, cand)) {
            continue;
        }
        if (!has_best || cand.score > best.score) {
            best     = cand;
            has_best = true;
            // Fast short-circuit when PREDICTION hits a strong multi-token match (zero extra probes).
            if (s == 3 && cand.match_len >= 4) {
                break;
            }
        }
    }

    if (!has_best) {
        return false;
    }

    *out_match = best;
    ++tree->hits;
    switch (best.source) {
        case LLAMA_SUFFIX_SRC_PREDICTION: ++tree->prediction_hits; break;
        case LLAMA_SUFFIX_SRC_REPO_CLS:   ++tree->repo_cls_hits;   break;
        case LLAMA_SUFFIX_SRC_PROMPT:     ++tree->prompt_hits;     break;
        case LLAMA_SUFFIX_SRC_HISTORY:    ++tree->history_hits;    break;
        default: break;
    }
    return true;
}

void llama_suffix_tree_observe(
        struct llama_suffix_tree        * tree,
        const struct llama_suffix_match * last_match,
        int32_t                                n_accepted) {
    if (!tree || !last_match || last_match->n_draft <= 0) {
        return;
    }
    const int s = source_to_idx(last_match->source);
    if (s < 0 || s >= kNumSources) {
        return;
    }
    const int lb  = len_bucket_of(last_match->match_len);
    const int acc = std::clamp<int>(n_accepted, 0, last_match->n_draft);

    // Update online Beta calibration with bounded effective sample size (prevents stale lock-in).
    const float sum = tree->beta_a[s][lb] + tree->beta_b[s][lb];
    if (sum > 200.0f) {
        tree->beta_a[s][lb] *= 0.5f;
        tree->beta_b[s][lb] *= 0.5f;
    }
    tree->beta_a[s][lb] += static_cast<float>(acc);
    if (acc < last_match->n_draft) {
        tree->beta_b[s][lb] += 1.0f;
    }

    // Advance FastApply cursor sequentially on accepted prediction tokens.
    if (s == 3 && last_match->pred_offset >= 0) {
        const uint64_t next_pos = tree->sources[3].base_pos +
                                  static_cast<uint64_t>(last_match->pred_offset) +
                                  static_cast<uint64_t>(acc);
        if (next_pos < tree->sources[3].total_pushed) {
            tree->pred_cursor       = next_pos;
            tree->pred_cursor_valid = true;
        } else {
            tree->pred_cursor_valid = false;
        }
    }
}

struct llama_suffix_stats llama_suffix_tree_get_stats(
        const struct llama_suffix_tree * tree) {
    struct llama_suffix_stats st{};
    if (!tree) {
        return st;
    }
    st.lookups                   = tree->lookups;
    st.hits                      = tree->hits;
    st.prediction_hits           = tree->prediction_hits;
    st.repo_cls_hits             = tree->repo_cls_hits;
    st.prompt_hits               = tree->prompt_hits;
    st.history_hits              = tree->history_hits;
    st.tokens_indexed_history    = tree->sources[0].live_size();
    st.tokens_indexed_prompt     = tree->sources[1].live_size();
    st.tokens_indexed_repo_cls   = tree->sources[2].live_size();
    st.tokens_indexed_prediction = tree->sources[3].live_size();
    st.tokens_indexed_total      = st.tokens_indexed_history + st.tokens_indexed_prompt +
                                   st.tokens_indexed_repo_cls + st.tokens_indexed_prediction;
    st.tokens_evicted            = tree->sources[0].evicted + tree->sources[1].evicted +
                                   tree->sources[2].evicted + tree->sources[3].evicted;
    return st;
}

bool llama_suffix_tree_has_prediction(const struct llama_suffix_tree * tree) {
    return tree != nullptr && tree->sources[3].live_size() > 0u;
}

} // extern "C"
