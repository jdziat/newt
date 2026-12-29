#include "llama-ecospec.h"
#include "llama-suffix-tree.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr int32_t kSketchCapacity = 24;

struct sketch_entry {
    uint16_t expert_id;
    float    score;
};

struct bucket_state {
    llama_ecospec_expert_set mask;
    uint32_t                      obs_count;
    uint8_t                       n_entries;
    sketch_entry                  entries[kSketchCapacity];
};

float parse_env_float(const char * name, float fallback) {
    const char * val = std::getenv(name);
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    char * end = nullptr;
    const float parsed = std::strtof(val, &end);
    if (end == val || !std::isfinite(parsed)) {
        return fallback;
    }
    return parsed;
}

int32_t parse_env_int32(const char * name, int32_t fallback) {
    const char * val = std::getenv(name);
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    char * end = nullptr;
    errno = 0;
    const long parsed = std::strtol(val, &end, 10);
    if (errno == ERANGE || end == val || parsed < INT32_MIN || parsed > INT32_MAX) {
        return fallback;
    }
    return static_cast<int32_t>(parsed);
}

bool parse_env_bool(const char * name, bool fallback) {
    const char * val = std::getenv(name);
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    std::string lower;
    for (const char * p = val; *p != '\0'; ++p) {
        if (!std::isspace(static_cast<unsigned char>(*p))) {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
        }
    }
    if (lower == "0" || lower == "false" || lower == "off" || lower == "no") {
        return false;
    }
    if (lower == "1" || lower == "true" || lower == "on" || lower == "yes") {
        return true;
    }
    return fallback;
}

void rebuild_bucket_mask(bucket_state & st, int32_t top_k) {
    llama_ecospec_bitset_clear(&st.mask);
    if (st.n_entries == 0 || top_k <= 0) {
        return;
    }
    const int32_t n = static_cast<int32_t>(st.n_entries);
    std::array<int32_t, kSketchCapacity> order{};
    for (int32_t i = 0; i < n; ++i) {
        order[static_cast<size_t>(i)] = i;
    }
    const int32_t take = std::min<int32_t>(top_k, n);
    auto cmp = [&st](int32_t a, int32_t b) {
        const float sa = st.entries[a].score;
        const float sb = st.entries[b].score;
        if (sa != sb) {
            return sa > sb;
        }
        return st.entries[a].expert_id < st.entries[b].expert_id;
    };
    if (take < n) {
        std::partial_sort(order.begin(), order.begin() + take, order.begin() + n, cmp);
    } else {
        std::sort(order.begin(), order.begin() + n, cmp);
    }
    for (int32_t r = 0; r < take; ++r) {
        const auto & e = st.entries[order[static_cast<size_t>(r)]];
        if (e.score > 0.0f) {
            llama_ecospec_bitset_set(&st.mask, static_cast<int32_t>(e.expert_id));
        }
    }
}

void update_bucket_sketch(
        bucket_state  & st,
        const int32_t * exp_ids,
        const float   * weights,
        int32_t         k,
        int32_t         n_expert,
        int32_t         top_k,
        float           ema_decay) {
    const bool  first_obs = (st.obs_count == 0);
    const float alpha     = first_obs ? 1.0f : (1.0f - ema_decay);

    if (!first_obs) {
        for (uint8_t i = 0; i < st.n_entries; ++i) {
            st.entries[i].score *= ema_decay;
        }
    }

    const float uniform_w = (k > 0) ? (1.0f / static_cast<float>(k)) : 0.0f;

    for (int32_t j = 0; j < k; ++j) {
        const int32_t e = exp_ids[j];
        if (e < 0 || e >= n_expert || e >= LLAMA_ECOSPEC_MAX_EXPERTS) {
            continue;
        }
        float w = uniform_w;
        if (weights != nullptr) {
            const float raw = weights[j];
            if (!std::isfinite(raw) || raw <= 0.0f) {
                continue;
            }
            w = raw;
        }
        const float delta = alpha * w;
        if (delta <= 0.0f) {
            continue;
        }

        int32_t found = -1;
        for (uint8_t i = 0; i < st.n_entries; ++i) {
            if (static_cast<int32_t>(st.entries[i].expert_id) == e) {
                found = static_cast<int32_t>(i);
                break;
            }
        }
        if (found >= 0) {
            st.entries[found].score += delta;
        } else if (st.n_entries < kSketchCapacity) {
            st.entries[st.n_entries].expert_id = static_cast<uint16_t>(e);
            st.entries[st.n_entries].score     = delta;
            ++st.n_entries;
        } else {
            // Space-Saving heavy-hitter replacement: evict lowest-score entry if beat.
            int32_t min_idx = 0;
            float   min_val = st.entries[0].score;
            for (int32_t i = 1; i < kSketchCapacity; ++i) {
                if (st.entries[i].score < min_val) {
                    min_val = st.entries[i].score;
                    min_idx = i;
                }
            }
            if (delta > min_val) {
                st.entries[min_idx].expert_id = static_cast<uint16_t>(e);
                st.entries[min_idx].score     = delta;
            }
        }
    }

    ++st.obs_count;
    rebuild_bucket_mask(st, top_k);
}

} // namespace

struct llama_ecospec_predictor {
    int32_t                   n_layers   = 0;
    int32_t                   n_expert   = 0;
    int32_t                   top_k      = 8;
    int32_t                   n_vocab    = 0;
    int32_t                   n_buckets  = 0;
    float                     ema_decay  = 0.90f;
    bool                      use_direct = false;

    std::vector<int32_t>      token_to_cluster; // optional [n_vocab]
    std::vector<bucket_state> table;            // [n_layers * n_buckets]
    std::vector<bucket_state> layer_priors;     // [n_layers] fallback heavy-hitter prior

    int32_t map_token(int32_t token_id) const {
        if (n_buckets <= 0) {
            return -1;
        }
        if (!token_to_cluster.empty() && token_id >= 0 && static_cast<size_t>(token_id) < token_to_cluster.size()) {
            const int32_t c = token_to_cluster[static_cast<size_t>(token_id)];
            if (c >= 0 && c < n_buckets) {
                return c;
            }
        }
        if (use_direct && token_id >= 0 && token_id < n_buckets) {
            return token_id;
        }
        const uint32_t h = static_cast<uint32_t>(token_id) * UINT32_C(2654435761);
        return static_cast<int32_t>(h % static_cast<uint32_t>(n_buckets));
    }
};

extern "C" {

struct llama_ecospec_config llama_ecospec_config_default(void) {
    struct llama_ecospec_config cfg;
    cfg.enabled             = false;
    cfg.lambda              = 0.08f;
    cfg.max_nodes           = 32;
    cfg.max_depth           = 0;
    cfg.max_expert_budget   = 0;
    cfg.ema_decay           = 0.90f;
    cfg.top_k               = 8;
    cfg.n_clusters          = 4096;
    cfg.normalize_by_layers = true;
    return cfg;
}

struct llama_ecospec_config llama_ecospec_config_from_env(void) {
    struct llama_ecospec_config cfg = llama_ecospec_config_default();
    cfg.enabled    = parse_env_bool("LLAMA_ECOSPEC", false);
    cfg.lambda     = std::max(0.0f, parse_env_float("LLAMA_ECOSPEC_LAMBDA", 0.08f));
    cfg.max_nodes  = std::max<int32_t>(1, parse_env_int32("LLAMA_ECOSPEC_MAX_NODES", 32));
    cfg.ema_decay  = parse_env_float("LLAMA_ECOSPEC_EMA_DECAY", 0.90f);
    if (!std::isfinite(cfg.ema_decay) || cfg.ema_decay <= 0.0f || cfg.ema_decay > 1.0f) {
        cfg.ema_decay = 0.90f;
    }
    cfg.top_k      = std::max<int32_t>(1, parse_env_int32("LLAMA_ECOSPEC_TOP_K", 8));
    cfg.n_clusters = std::max<int32_t>(0, parse_env_int32("LLAMA_ECOSPEC_CLUSTERS", 4096));
    return cfg;
}

struct llama_ecospec_predictor * llama_ecospec_predictor_create(
        int32_t n_layers,
        int32_t n_expert,
        int32_t top_k,
        int32_t n_vocab,
        int32_t n_clusters,
        float   ema_decay) {
    if (n_layers <= 0 || n_expert <= 0 || n_expert > LLAMA_ECOSPEC_MAX_EXPERTS || top_k <= 0) {
        return nullptr;
    }
    const int32_t clamped_expert = n_expert;
    const int32_t clamped_topk   = std::min<int32_t>(top_k, clamped_expert);

    int32_t n_buckets  = 0;
    bool    use_direct = false;
    if (n_clusters > 0) {
        n_buckets  = n_clusters;
        use_direct = (n_vocab > 0 && n_clusters >= n_vocab);
    } else if (n_vocab > 0) {
        n_buckets  = n_vocab;
        use_direct = true;
    } else {
        n_buckets  = 4096;
        use_direct = false;
    }

    auto * pred = new llama_ecospec_predictor();
    pred->n_layers   = n_layers;
    pred->n_expert   = clamped_expert;
    pred->top_k      = clamped_topk;
    pred->n_vocab    = std::max<int32_t>(0, n_vocab);
    pred->n_buckets  = n_buckets;
    pred->ema_decay  = (std::isfinite(ema_decay) && ema_decay > 0.0f && ema_decay <= 1.0f) ? ema_decay : 0.90f;
    pred->use_direct = use_direct;

    pred->table.assign(static_cast<size_t>(n_layers) * static_cast<size_t>(n_buckets), bucket_state{});
    pred->layer_priors.assign(static_cast<size_t>(n_layers), bucket_state{});
    return pred;
}

void llama_ecospec_predictor_destroy(struct llama_ecospec_predictor * pred) {
    delete pred;
}

void llama_ecospec_predictor_reset(struct llama_ecospec_predictor * pred) {
    if (pred == nullptr) {
        return;
    }
    std::fill(pred->table.begin(), pred->table.end(), bucket_state{});
    std::fill(pred->layer_priors.begin(), pred->layer_priors.end(), bucket_state{});
}

int32_t llama_ecospec_predictor_n_layers(const struct llama_ecospec_predictor * pred) {
    return pred != nullptr ? pred->n_layers : 0;
}

int32_t llama_ecospec_predictor_n_expert(const struct llama_ecospec_predictor * pred) {
    return pred != nullptr ? pred->n_expert : 0;
}

bool llama_ecospec_set_token_clusters(
        struct llama_ecospec_predictor * pred,
        const int32_t                       * token_to_cluster,
        int32_t                               n_vocab) {
    if (pred == nullptr || token_to_cluster == nullptr || n_vocab <= 0) {
        return false;
    }
    pred->token_to_cluster.assign(token_to_cluster, token_to_cluster + n_vocab);
    pred->n_vocab = n_vocab;
    return true;
}

bool llama_ecospec_set_predicted_mask(
        struct llama_ecospec_predictor        * pred,
        int32_t                                      layer,
        int32_t                                      token_or_cluster,
        const struct llama_ecospec_expert_set * mask) {
    if (pred == nullptr || mask == nullptr || layer < 0 || layer >= pred->n_layers) {
        return false;
    }
    const int32_t bucket = pred->map_token(token_or_cluster);
    if (bucket < 0 || bucket >= pred->n_buckets) {
        return false;
    }
    bucket_state & st = pred->table[static_cast<size_t>(layer) * static_cast<size_t>(pred->n_buckets) + static_cast<size_t>(bucket)];
    st.mask = *mask;
    // Mask out any bits >= n_expert.
    for (int32_t e = pred->n_expert; e < LLAMA_ECOSPEC_MAX_EXPERTS; ++e) {
        st.mask.bits[e >> 6] &= ~(UINT64_C(1) << (e & 63));
    }
    // Seed sketch entries from mask so subsequent online observations smoothly blend with the seed.
    st.n_entries = 0;
    const float seed_w = 1.0f / static_cast<float>(std::max<int32_t>(1, llama_ecospec_bitset_popcount(&st.mask)));
    for (int32_t e = 0; e < pred->n_expert && st.n_entries < kSketchCapacity; ++e) {
        if (llama_ecospec_bitset_test(&st.mask, e)) {
            st.entries[st.n_entries].expert_id = static_cast<uint16_t>(e);
            st.entries[st.n_entries].score     = seed_w;
            ++st.n_entries;
        }
    }
    if (st.obs_count == 0) {
        st.obs_count = 1;
    }
    return true;
}

void llama_ecospec_observe_routing(
        struct llama_ecospec_predictor * pred,
        int32_t                               layer,
        const int32_t                       * token_ids,
        const int32_t                       * expert_ids,
        const float                         * weights,
        int32_t                               k,
        int32_t                               n_tokens) {
    if (pred == nullptr || token_ids == nullptr || expert_ids == nullptr ||
        layer < 0 || layer >= pred->n_layers || k <= 0 || n_tokens <= 0) {
        return;
    }

    const size_t layer_offset = static_cast<size_t>(layer) * static_cast<size_t>(pred->n_buckets);
    bucket_state & prior      = pred->layer_priors[static_cast<size_t>(layer)];
    const float prior_decay   = std::max(pred->ema_decay, 0.98f);

    for (int32_t t = 0; t < n_tokens; ++t) {
        const int32_t   tok    = token_ids[t];
        const int32_t   bucket = pred->map_token(tok);
        const int32_t * ids_t  = expert_ids + static_cast<size_t>(t) * static_cast<size_t>(k);
        const float   * w_t    = (weights != nullptr) ? (weights + static_cast<size_t>(t) * static_cast<size_t>(k)) : nullptr;

        if (bucket >= 0 && bucket < pred->n_buckets) {
            update_bucket_sketch(
                pred->table[layer_offset + static_cast<size_t>(bucket)],
                ids_t, w_t, k, pred->n_expert, pred->top_k, pred->ema_decay);
        }
        update_bucket_sketch(prior, ids_t, w_t, k, pred->n_expert, pred->top_k, prior_decay);
    }
}

bool llama_ecospec_predict_token(
        const struct llama_ecospec_predictor * pred,
        int32_t                                     layer,
        int32_t                                     token_id,
        struct llama_ecospec_expert_set      * out_mask) {
    if (out_mask != nullptr) {
        llama_ecospec_bitset_clear(out_mask);
    }
    if (pred == nullptr || out_mask == nullptr || layer < 0 || layer >= pred->n_layers) {
        return false;
    }
    const int32_t bucket = pred->map_token(token_id);
    if (bucket >= 0 && bucket < pred->n_buckets) {
        const bucket_state & st =
            pred->table[static_cast<size_t>(layer) * static_cast<size_t>(pred->n_buckets) + static_cast<size_t>(bucket)];
        if (st.obs_count > 0) {
            *out_mask = st.mask;
            return true;
        }
    }
    *out_mask = pred->layer_priors[static_cast<size_t>(layer)].mask;
    return false;
}

bool llama_ecospec_tracker_init(
        struct llama_ecospec_union_tracker * tracker,
        int32_t                                   n_layers) {
    if (tracker == nullptr || n_layers <= 0) {
        return false;
    }
    tracker->n_layers             = n_layers;
    tracker->total_unique_experts = 0;
    tracker->layer_unions         = new llama_ecospec_expert_set[static_cast<size_t>(n_layers)]();
    return true;
}

void llama_ecospec_tracker_free(struct llama_ecospec_union_tracker * tracker) {
    if (tracker == nullptr) {
        return;
    }
    delete[] tracker->layer_unions;
    tracker->layer_unions         = nullptr;
    tracker->n_layers             = 0;
    tracker->total_unique_experts = 0;
}

void llama_ecospec_tracker_reset(struct llama_ecospec_union_tracker * tracker) {
    if (tracker == nullptr || tracker->layer_unions == nullptr) {
        return;
    }
    for (int32_t l = 0; l < tracker->n_layers; ++l) {
        llama_ecospec_bitset_clear(&tracker->layer_unions[l]);
    }
    tracker->total_unique_experts = 0;
}

int32_t llama_ecospec_tracker_marginal_new(
        const struct llama_ecospec_union_tracker * tracker,
        const struct llama_ecospec_predictor     * pred,
        int32_t                                         token_id) {
    if (tracker == nullptr || tracker->layer_unions == nullptr || pred == nullptr) {
        return 0;
    }
    const int32_t n_layers = std::min<int32_t>(tracker->n_layers, pred->n_layers);
    int32_t marginal = 0;
    for (int32_t l = 0; l < n_layers; ++l) {
        llama_ecospec_expert_set mask;
        llama_ecospec_predict_token(pred, l, token_id, &mask);
        marginal += llama_ecospec_bitset_marginal_new(&tracker->layer_unions[l], &mask);
    }
    return marginal;
}

int32_t llama_ecospec_tracker_add_token(
        struct llama_ecospec_union_tracker   * tracker,
        const struct llama_ecospec_predictor * pred,
        int32_t                                     token_id) {
    if (tracker == nullptr || tracker->layer_unions == nullptr || pred == nullptr) {
        return 0;
    }
    const int32_t n_layers = std::min<int32_t>(tracker->n_layers, pred->n_layers);
    int32_t added = 0;
    for (int32_t l = 0; l < n_layers; ++l) {
        llama_ecospec_expert_set mask;
        llama_ecospec_predict_token(pred, l, token_id, &mask);
        added += llama_ecospec_bitset_union_inplace(&tracker->layer_unions[l], &mask);
    }
    tracker->total_unique_experts += added;
    return added;
}

int32_t llama_ecospec_select_tree(
        const struct llama_ecospec_predictor      * pred,
        const struct llama_ecospec_candidate_tree * candidates,
        const struct llama_ecospec_config         * cfg,
        struct llama_ecospec_selected_tree        * out,
        int32_t                                          out_capacity) {
    if (pred == nullptr || candidates == nullptr || out == nullptr ||
        out->selected_cand_idx == nullptr || out_capacity <= 0 ||
        candidates->n_candidates <= 0 || candidates->token_ids == nullptr ||
        candidates->parent_idx == nullptr) {
        return -1;
    }

    const int32_t N = candidates->n_candidates;
    if (candidates->parent_idx[0] != -1) {
        return -1;
    }
    for (int32_t i = 1; i < N; ++i) {
        if (candidates->parent_idx[i] < 0 || candidates->parent_idx[i] >= i) {
            return -1; // candidate tree must be in valid topological order
        }
    }

    const llama_ecospec_config eff = (cfg != nullptr) ? *cfg : llama_ecospec_config_default();
    const float   lambda              = (std::isfinite(eff.lambda) && eff.lambda > 0.0f) ? eff.lambda : 0.0f;
    const int32_t max_nodes           = std::min<int32_t>(std::max<int32_t>(1, eff.max_nodes), std::min<int32_t>(N, out_capacity));
    const int32_t max_depth           = std::max<int32_t>(0, eff.max_depth);
    const int32_t max_expert_budget   = std::max<int32_t>(0, eff.max_expert_budget);
    const int32_t n_layers            = pred->n_layers;
    const float   inv_layers          = (eff.normalize_by_layers && n_layers > 0) ? (1.0f / static_cast<float>(n_layers)) : 1.0f;

    std::vector<int32_t> depths(static_cast<size_t>(N), 0);
    std::vector<float>   logp(static_cast<size_t>(N), 0.0f);
    std::vector<float>   cum_lp(static_cast<size_t>(N), 0.0f);
    std::vector<std::vector<int32_t>> children(static_cast<size_t>(N));

    for (int32_t i = 1; i < N; ++i) {
        const int32_t p = candidates->parent_idx[i];
        depths[static_cast<size_t>(i)] = depths[static_cast<size_t>(p)] + 1;
        children[static_cast<size_t>(p)].push_back(i);
    }

    if (candidates->cum_logprobs != nullptr) {
        for (int32_t i = 0; i < N; ++i) {
            const float v = candidates->cum_logprobs[i];
            cum_lp[static_cast<size_t>(i)] = std::isfinite(v) ? v : -1e9f;
        }
        if (candidates->logprobs != nullptr) {
            for (int32_t i = 0; i < N; ++i) {
                const float v = candidates->logprobs[i];
                logp[static_cast<size_t>(i)] = std::isfinite(v) ? v : 0.0f;
            }
        } else {
            logp[0] = 0.0f;
            for (int32_t i = 1; i < N; ++i) {
                logp[static_cast<size_t>(i)] = cum_lp[static_cast<size_t>(i)] - cum_lp[static_cast<size_t>(candidates->parent_idx[i])];
            }
        }
    } else if (candidates->logprobs != nullptr) {
        logp[0]   = 0.0f;
        cum_lp[0] = 0.0f;
        for (int32_t i = 1; i < N; ++i) {
            const float v = candidates->logprobs[i];
            logp[static_cast<size_t>(i)]   = std::isfinite(v) ? v : -1e9f;
            cum_lp[static_cast<size_t>(i)] = cum_lp[static_cast<size_t>(candidates->parent_idx[i])] + logp[static_cast<size_t>(i)];
        }
    }

    // Pre-fetch predicted expert bitsets for every candidate across all layers.
    std::vector<llama_ecospec_expert_set> cand_masks(static_cast<size_t>(N) * static_cast<size_t>(n_layers));
    for (int32_t i = 0; i < N; ++i) {
        const int32_t tok = candidates->token_ids[i];
        llama_ecospec_expert_set * row = cand_masks.data() + static_cast<size_t>(i) * static_cast<size_t>(n_layers);
        for (int32_t l = 0; l < n_layers; ++l) {
            llama_ecospec_predict_token(pred, l, tok, &row[l]);
        }
    }

    // Helper: run greedy selection with given lambda and optional budget.
    auto run_greedy = [&](float use_lambda, int32_t use_budget, std::vector<int32_t> & order_out, int32_t & total_unique_out, float & expected_mass_out) {
        order_out.clear();
        order_out.reserve(static_cast<size_t>(max_nodes));

        std::vector<llama_ecospec_expert_set> active_unions(static_cast<size_t>(n_layers));
        for (int32_t l = 0; l < n_layers; ++l) {
            active_unions[static_cast<size_t>(l)] = cand_masks[static_cast<size_t>(l)];
        }
        int32_t total_unique = 0;
        for (int32_t l = 0; l < n_layers; ++l) {
            total_unique += llama_ecospec_bitset_popcount(&active_unions[static_cast<size_t>(l)]);
        }

        order_out.push_back(0);
        double mass = 0.0;

        std::vector<int32_t> frontier;
        frontier.reserve(static_cast<size_t>(N));
        for (int32_t c : children[0]) {
            if (max_depth == 0 || depths[static_cast<size_t>(c)] <= max_depth) {
                frontier.push_back(c);
            }
        }

        const int32_t total_budget_cap = (use_budget > 0) ? (use_budget * n_layers) : 0;

        while (static_cast<int32_t>(order_out.size()) < max_nodes && !frontier.empty()) {
            int32_t best_pos      = -1;
            int32_t best_node     = -1;
            bool    best_in_cap   = false;
            float   best_score    = -std::numeric_limits<float>::infinity();
            float   best_cum_lp   = -std::numeric_limits<float>::infinity();

            for (size_t fi = 0; fi < frontier.size(); ++fi) {
                const int32_t u = frontier[fi];
                int32_t marginal_raw = 0;
                if (use_lambda > 0.0f || total_budget_cap > 0) {
                    const llama_ecospec_expert_set * row =
                        cand_masks.data() + static_cast<size_t>(u) * static_cast<size_t>(n_layers);
                    for (int32_t l = 0; l < n_layers; ++l) {
                        marginal_raw += llama_ecospec_bitset_marginal_new(&active_unions[static_cast<size_t>(l)], &row[l]);
                    }
                }
                const bool  in_cap   = (total_budget_cap == 0) || (total_unique + marginal_raw <= total_budget_cap);
                const float marginal = static_cast<float>(marginal_raw) * inv_layers;
                const float clp      = cum_lp[static_cast<size_t>(u)];
                const float score    = clp - use_lambda * marginal;

                bool better = false;
                if (best_pos < 0) {
                    better = true;
                } else if (in_cap != best_in_cap) {
                    better = in_cap;
                } else if (score != best_score) {
                    better = score > best_score;
                } else if (clp != best_cum_lp) {
                    better = clp > best_cum_lp;
                } else if (depths[static_cast<size_t>(u)] != depths[static_cast<size_t>(best_node)]) {
                    better = depths[static_cast<size_t>(u)] < depths[static_cast<size_t>(best_node)];
                } else {
                    better = u < best_node;
                }

                if (better) {
                    best_pos    = static_cast<int32_t>(fi);
                    best_node   = u;
                    best_in_cap = in_cap;
                    best_score  = score;
                    best_cum_lp = clp;
                }
            }

            if (best_pos < 0) {
                break;
            }

            // Swap-pop chosen node from frontier.
            frontier[static_cast<size_t>(best_pos)] = frontier.back();
            frontier.pop_back();

            order_out.push_back(best_node);
            mass += std::exp(static_cast<double>(cum_lp[static_cast<size_t>(best_node)]));

            const llama_ecospec_expert_set * row =
                cand_masks.data() + static_cast<size_t>(best_node) * static_cast<size_t>(n_layers);
            for (int32_t l = 0; l < n_layers; ++l) {
                total_unique += llama_ecospec_bitset_union_inplace(&active_unions[static_cast<size_t>(l)], &row[l]);
            }

            for (int32_t c : children[static_cast<size_t>(best_node)]) {
                if (max_depth == 0 || depths[static_cast<size_t>(c)] <= max_depth) {
                    frontier.push_back(c);
                }
            }
        }

        total_unique_out  = total_unique;
        expected_mass_out = static_cast<float>(mass);
    };

    // Baseline (lambda = 0, no budget cap) for telemetry comparison.
    std::vector<int32_t> baseline_order;
    int32_t baseline_unique = 0;
    float   baseline_mass   = 0.0f;
    run_greedy(0.0f, 0, baseline_order, baseline_unique, baseline_mass);

    // EcoSpec selection.
    std::vector<int32_t> selected_order;
    int32_t selected_unique = 0;
    float   selected_mass   = 0.0f;
    if (lambda == 0.0f && max_expert_budget == 0) {
        selected_order  = baseline_order;
        selected_unique = baseline_unique;
        selected_mass   = baseline_mass;
    } else {
        run_greedy(lambda, max_expert_budget, selected_order, selected_unique, selected_mass);
    }

    const int32_t n_sel = static_cast<int32_t>(selected_order.size());
    std::vector<int32_t> cand_to_out(static_cast<size_t>(N), -1);
    for (int32_t idx = 0; idx < n_sel; ++idx) {
        const int32_t c = selected_order[static_cast<size_t>(idx)];
        cand_to_out[static_cast<size_t>(c)] = idx;
        out->selected_cand_idx[idx]         = c;

        if (out->out_token_ids != nullptr) {
            out->out_token_ids[idx] = candidates->token_ids[c];
        }
        if (out->out_parent_idx != nullptr) {
            const int32_t cp = candidates->parent_idx[c];
            out->out_parent_idx[idx] = (cp < 0) ? -1 : cand_to_out[static_cast<size_t>(cp)];
        }
        if (out->out_positions != nullptr) {
            out->out_positions[idx] = depths[static_cast<size_t>(c)];
        }
        if (out->out_logprobs != nullptr) {
            out->out_logprobs[idx] = logp[static_cast<size_t>(c)];
        }
        if (out->out_cum_logprobs != nullptr) {
            out->out_cum_logprobs[idx] = cum_lp[static_cast<size_t>(c)];
        }
    }

    out->n_selected                    = n_sel;
    out->total_unique_experts_selected = selected_unique;
    out->total_unique_experts_baseline = baseline_unique;
    out->avg_unique_experts_selected   = (n_layers > 0) ? (static_cast<float>(selected_unique) / static_cast<float>(n_layers)) : 0.0f;
    out->avg_unique_experts_baseline   = (n_layers > 0) ? (static_cast<float>(baseline_unique) / static_cast<float>(n_layers)) : 0.0f;
    out->expected_mass_selected        = selected_mass;
    out->expected_mass_baseline        = baseline_mass;

    return n_sel;
}

// =============================================================================
// SP-MoE + Cascade Dynamic Draft-Length Controller & Next-Layer Prefetch Hints
// =============================================================================

struct llama_spmoe_controller {
    llama_spmoe_config cfg;
    float                   accept_ema = 0.70f;
    float                   reuse_ema  = 0.15f;
    uint64_t                n_steps    = 0;
};

struct llama_spmoe_config llama_spmoe_config_default(void) {
    struct llama_spmoe_config cfg;
    cfg.enabled           = true;
    cfg.n_expert          = 0;
    cfg.n_expert_used     = 0;
    cfg.k_min             = 1;
    cfg.k_max             = 32;
    cfg.expert_cap        = 0; // 0 = lossless disabled by default
    cfg.moe_bw_fraction   = 0.78f;
    cfg.attn_cost_per_tok = 0.015f;
    cfg.draft_cost_ratio  = 0.05f;
    cfg.reuse_ema_alpha   = 0.15f;
    cfg.accept_ema_alpha  = 0.20f;
    return cfg;
}

struct llama_spmoe_config llama_spmoe_config_from_env(void) {
    struct llama_spmoe_config cfg = llama_spmoe_config_default();
    cfg.enabled         = parse_env_bool("LLAMA_SPMOE_CASCADE", true);
    cfg.expert_cap      = std::max<int32_t>(0, parse_env_int32("LLAMA_MOE_SPEC_EXPERT_CAP", 0));
    cfg.k_max           = std::clamp<int32_t>(parse_env_int32("LLAMA_SPMOE_K_MAX", 32), 1, 128);
    const float bw_frac = parse_env_float("LLAMA_SPMOE_BW_FRAC", 0.78f);
    cfg.moe_bw_fraction = std::clamp(bw_frac, 0.0f, 0.98f);
    return cfg;
}

bool llama_spmoe_parse_cli_expert_cap(
        int                  argc,
        const char * const * argv,
        int32_t            * out_cap) {
    if (argc <= 0 || argv == nullptr || out_cap == nullptr) {
        return false;
    }
    static constexpr const char * kFlag   = "--moe-spec-expert-cap";
    static constexpr const char * kFlagEq = "--moe-spec-expert-cap=";
    const size_t eq_len = std::strlen(kFlagEq);

    for (int i = 0; i < argc; ++i) {
        if (argv[i] == nullptr) {
            continue;
        }
        const char * val = nullptr;
        if (std::strcmp(argv[i], kFlag) == 0 && i + 1 < argc && argv[i + 1] != nullptr) {
            val = argv[i + 1];
        } else if (std::strncmp(argv[i], kFlagEq, eq_len) == 0) {
            val = argv[i] + eq_len;
        }
        if (val != nullptr && val[0] != '\0') {
            char * end = nullptr;
            const long parsed = std::strtol(val, &end, 10);
            if (end != val && *end == '\0' && parsed >= 0 && parsed <= LLAMA_ECOSPEC_MAX_EXPERTS) {
                *out_cap = static_cast<int32_t>(parsed);
                return true;
            }
        }
    }
    return false;
}

struct llama_spmoe_controller * llama_spmoe_controller_create(
        const struct llama_spmoe_config * cfg) {
    auto * ctrl = new llama_spmoe_controller();
    ctrl->cfg = (cfg != nullptr) ? *cfg : llama_spmoe_config_from_env();
    ctrl->cfg.k_min             = std::max<int32_t>(0, ctrl->cfg.k_min);
    ctrl->cfg.k_max             = std::max<int32_t>(std::max<int32_t>(1, ctrl->cfg.k_min), ctrl->cfg.k_max);
    ctrl->cfg.expert_cap        = std::max<int32_t>(0, ctrl->cfg.expert_cap);
    ctrl->cfg.moe_bw_fraction   = std::clamp(ctrl->cfg.moe_bw_fraction, 0.0f, 0.98f);
    ctrl->cfg.attn_cost_per_tok = std::max(0.0f, ctrl->cfg.attn_cost_per_tok);
    ctrl->cfg.draft_cost_ratio  = std::max(0.0f, ctrl->cfg.draft_cost_ratio);
    ctrl->cfg.reuse_ema_alpha   = std::clamp(ctrl->cfg.reuse_ema_alpha, 0.01f, 1.0f);
    ctrl->cfg.accept_ema_alpha  = std::clamp(ctrl->cfg.accept_ema_alpha, 0.01f, 1.0f);
    return ctrl;
}

void llama_spmoe_controller_destroy(struct llama_spmoe_controller * ctrl) {
    delete ctrl;
}

void llama_spmoe_controller_reset(struct llama_spmoe_controller * ctrl) {
    if (!ctrl) {
        return;
    }
    ctrl->accept_ema = 0.70f;
    ctrl->reuse_ema  = 0.15f;
    ctrl->n_steps    = 0;
}

float llama_spmoe_expected_unique_experts(
        int32_t n_expert,
        int32_t n_expert_used,
        int32_t batch_len,
        float   reuse_factor) {
    if (n_expert <= 1 || n_expert_used <= 0 || batch_len <= 0) {
        return 0.0f;
    }
    const int32_t A = std::min<int32_t>(n_expert_used, n_expert);
    if (batch_len == 1 || A >= n_expert) {
        return static_cast<float>(A);
    }
    const double E        = static_cast<double>(n_expert);
    const double p_miss   = std::clamp(1.0 - static_cast<double>(A) / E, 0.0, 1.0);
    const double u_indep  = E * (1.0 - std::pow(p_miss, static_cast<double>(batch_len)));
    const double reuse    = std::clamp(static_cast<double>(reuse_factor), 0.0, 0.95);
    const double u_eff    = static_cast<double>(A) + (1.0 - reuse) * std::max(0.0, u_indep - static_cast<double>(A));
    return static_cast<float>(std::clamp(u_eff, static_cast<double>(A), E));
}

struct llama_spmoe_decision llama_spmoe_select_k(
        const struct llama_spmoe_controller * ctrl,
        int32_t                                    k_upper,
        float                                      draft_cost_ratio_override,
        const float                              * per_pos_probs,
        int32_t                                    n_probs) {
    struct llama_spmoe_decision dec{};
    if (!ctrl || k_upper <= 0) {
        dec.optimal_k       = 0;
        dec.bw_amplification = 1.0f;
        dec.expected_accepted = 1.0f;
        dec.throughput_gain   = 1.0f;
        return dec;
    }

    const auto & cfg = ctrl->cfg;
    const bool is_moe = (cfg.n_expert > 1 && cfg.n_expert_used > 0 && cfg.n_expert_used < cfg.n_expert);
    const int32_t A   = is_moe ? std::min<int32_t>(cfg.n_expert_used, cfg.n_expert) : 0;
    const int32_t eff_cap = (is_moe && cfg.expert_cap > 0)
            ? std::clamp<int32_t>(cfg.expert_cap, A, cfg.n_expert)
            : 0;
    const int32_t hi  = std::min<int32_t>(k_upper, cfg.k_max);

    if (!cfg.enabled) {
        dec.optimal_k               = hi;
        dec.expected_unique_experts = is_moe
                ? llama_spmoe_expected_unique_experts(cfg.n_expert, A, hi + 1, ctrl->reuse_ema)
                : 0.0f;
        dec.bw_amplification        = (is_moe && A > 0) ? (dec.expected_unique_experts / static_cast<float>(A)) : 1.0f;
        dec.expected_accepted       = 1.0f + static_cast<float>(hi) * ctrl->accept_ema;
        dec.throughput_gain         = 1.0f;
        dec.effective_expert_cap    = eff_cap;
        return dec;
    }

    const double f_moe      = is_moe ? static_cast<double>(cfg.moe_bw_fraction) : 0.0;
    const double attn_c     = static_cast<double>(cfg.attn_cost_per_tok);
    const double draft_cost = (draft_cost_ratio_override >= 0.0f)
            ? static_cast<double>(draft_cost_ratio_override)
            : static_cast<double>(cfg.draft_cost_ratio);

    const double base_rate  = 1.0; // K=0: 1 token / 1.0 unit step time
    int32_t best_k          = 0;
    double  best_rate       = base_rate;
    double  best_u          = is_moe ? static_cast<double>(A) : 0.0;
    double  best_bw_amp     = 1.0;
    double  best_exp_acc    = 1.0;

    double surv    = 1.0;
    double exp_acc = 1.0;

    for (int32_t k = 1; k <= hi; ++k) {
        double p_k = static_cast<double>(ctrl->accept_ema);
        if (per_pos_probs != nullptr && n_probs > 0) {
            const int32_t idx = std::min<int32_t>(k - 1, n_probs - 1);
            p_k = std::clamp(static_cast<double>(per_pos_probs[idx]), 0.0, 1.0);
        }
        surv    *= p_k;
        exp_acc += surv;

        const double u_raw = is_moe
                ? static_cast<double>(llama_spmoe_expected_unique_experts(cfg.n_expert, A, k + 1, ctrl->reuse_ema))
                : 0.0;

        // Under optional approximate expert cap, halt further K expansion once union exceeds 1.5x budget
        // to avoid excessive expert-drop quality degradation.
        if (eff_cap > 0 && k > cfg.k_min && u_raw > 1.5 * static_cast<double>(eff_cap)) {
            break;
        }

        const double u_cost = (eff_cap > 0) ? std::min(u_raw, static_cast<double>(eff_cap)) : u_raw;
        const double bw_amp = (is_moe && A > 0) ? (u_cost / static_cast<double>(A)) : 1.0;
        const double t_ver  = (1.0 - f_moe) + f_moe * bw_amp + attn_c * static_cast<double>(k);
        const double t_step = draft_cost + t_ver;
        const double rate   = exp_acc / std::max(1e-6, t_step);

        if (k >= cfg.k_min && rate > best_rate * (1.0 + 1e-6)) {
            best_rate    = rate;
            best_k       = k;
            best_u       = u_raw;
            best_bw_amp  = bw_amp;
            best_exp_acc = exp_acc;
        }
    }

    dec.optimal_k               = best_k;
    dec.expected_unique_experts = static_cast<float>(best_u);
    dec.bw_amplification        = static_cast<float>(best_bw_amp);
    dec.expected_accepted       = static_cast<float>(best_exp_acc);
    dec.throughput_gain         = static_cast<float>(best_rate / base_rate);
    dec.effective_expert_cap    = eff_cap;
    return dec;
}

void llama_spmoe_observe_step(
        struct llama_spmoe_controller * ctrl,
        int32_t                              n_drafted,
        int32_t                              n_accepted,
        float                                observed_unique_experts_per_layer) {
    if (!ctrl || n_drafted <= 0) {
        return;
    }
    const int32_t acc = std::clamp<int32_t>(n_accepted, 0, n_drafted);
    // Exact geometric MLE for per-token acceptance probability: acc / (acc + I[acc < drafted])
    const float trials  = static_cast<float>(acc + (acc < n_drafted ? 1 : 0));
    const float obs_acc = std::clamp(static_cast<float>(acc) / std::max(1.0f, trials), 0.05f, 0.99f);
    const float a_acc   = (ctrl->n_steps == 0) ? 0.5f : ctrl->cfg.accept_ema_alpha;
    ctrl->accept_ema    = (1.0f - a_acc) * ctrl->accept_ema + a_acc * obs_acc;

    const auto & cfg = ctrl->cfg;
    if (observed_unique_experts_per_layer > 0.0f &&
        cfg.n_expert > 1 && cfg.n_expert_used > 0 && cfg.n_expert_used < cfg.n_expert) {
        const float u_indep = llama_spmoe_expected_unique_experts(
                cfg.n_expert, cfg.n_expert_used, n_drafted + 1, 0.0f);
        const float denom = u_indep - static_cast<float>(cfg.n_expert_used);
        if (denom > 1e-3f) {
            const float obs_reuse = std::clamp(
                    1.0f - (observed_unique_experts_per_layer - static_cast<float>(cfg.n_expert_used)) / denom,
                    0.0f, 0.95f);
            const float a_r = ctrl->cfg.reuse_ema_alpha;
            ctrl->reuse_ema = (1.0f - a_r) * ctrl->reuse_ema + a_r * obs_reuse;
        }
    }

    ++ctrl->n_steps;
}

struct llama_spmoe_config llama_spmoe_get_config(
        const struct llama_spmoe_controller * ctrl) {
    return ctrl ? ctrl->cfg : llama_spmoe_config_default();
}

float llama_spmoe_get_accept_ema(const struct llama_spmoe_controller * ctrl) {
    return ctrl ? ctrl->accept_ema : 0.70f;
}

float llama_spmoe_get_reuse_ema(const struct llama_spmoe_controller * ctrl) {
    return ctrl ? ctrl->reuse_ema : 0.15f;
}

bool llama_spmoe_compute_prefetch_hints(
        const struct llama_spmoe_controller  * ctrl,
        const struct llama_ecospec_predictor * pred,
        int32_t                                     current_layer,
        const int32_t                             * draft_tokens,
        int32_t                                     n_draft,
        struct llama_spmoe_prefetch_hints    * out_hints) {
    if (!out_hints) {
        return false;
    }
    std::memset(out_hints, 0, sizeof(*out_hints));
    out_hints->next_layer_id = current_layer + 1;
    llama_ecospec_bitset_clear(&out_hints->next_layer_mask);

    if (!pred || !draft_tokens || n_draft <= 0) {
        return false;
    }
    const int32_t next_layer = current_layer + 1;
    if (next_layer < 0 || next_layer >= pred->n_layers) {
        return false;
    }

    const int32_t n_exp = std::min<int32_t>(pred->n_expert, LLAMA_ECOSPEC_MAX_EXPERTS);
    std::array<uint16_t, LLAMA_ECOSPEC_MAX_EXPERTS> freq{};

    for (int32_t i = 0; i < n_draft; ++i) {
        llama_ecospec_expert_set tok_mask;
        llama_ecospec_predict_token(pred, next_layer, draft_tokens[i], &tok_mask);
        llama_ecospec_bitset_union_inplace(&out_hints->next_layer_mask, &tok_mask);
        for (int32_t e = 0; e < n_exp; ++e) {
            if (llama_ecospec_bitset_test(&tok_mask, e)) {
                ++freq[static_cast<size_t>(e)];
            }
        }
    }

    const int32_t unique_cnt = llama_ecospec_bitset_popcount(&out_hints->next_layer_mask);
    out_hints->predicted_unique_experts = unique_cnt;

    std::vector<int32_t> active_ids;
    active_ids.reserve(static_cast<size_t>(unique_cnt));
    for (int32_t e = 0; e < n_exp; ++e) {
        if (freq[static_cast<size_t>(e)] > 0) {
            active_ids.push_back(e);
        }
    }
    std::sort(active_ids.begin(), active_ids.end(), [&freq](int32_t a, int32_t b) {
        if (freq[static_cast<size_t>(a)] != freq[static_cast<size_t>(b)]) {
            return freq[static_cast<size_t>(a)] > freq[static_cast<size_t>(b)];
        }
        return a < b;
    });

    int32_t cap = LLAMA_SPMOE_MAX_PREFETCH_IDS;
    if (ctrl && ctrl->cfg.expert_cap > 0) {
        cap = std::min<int32_t>(cap, ctrl->cfg.expert_cap);
    }
    const int32_t n_emit = std::min<int32_t>(cap, static_cast<int32_t>(active_ids.size()));
    out_hints->n_prefetch_ids = n_emit;
    for (int32_t i = 0; i < n_emit; ++i) {
        out_hints->prefetch_expert_ids[i] = active_ids[static_cast<size_t>(i)];
    }
    return n_emit > 0;
}

} // extern "C"
