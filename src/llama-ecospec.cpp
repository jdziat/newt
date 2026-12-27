#include "llama-ecospec.h"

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

} // extern "C"
