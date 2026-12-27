#include "llama-moe-skip.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

std::mutex                 g_config_mutex;
bool                       g_config_initialized = false;
llama_moe_skip_config g_config             = { 0.0f, 0.0f, 1, true, false };

std::mutex                 g_ace_config_mutex;
bool                       g_ace_config_initialized = false;
llama_ace_config      g_ace_config             = { false, 0.0f, 0.35f, 0.0f, 0.0f, 1, true, { 0 } };

std::atomic<uint64_t> g_total_slots{ 0 };
std::atomic<uint64_t> g_skipped_slots{ 0 };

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
    const long parsed = std::strtol(val, &end, 10);
    if (end == val) {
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

llama_moe_skip_config sanitize_config(llama_moe_skip_config cfg) {
    if (!std::isfinite(cfg.top_p) || cfg.top_p <= 0.0f || cfg.top_p >= 1.0f) {
        cfg.top_p = 0.0f;
    }
    if (!std::isfinite(cfg.skip_beta) || cfg.skip_beta <= 0.0f) {
        cfg.skip_beta = 0.0f;
    }
    if (cfg.min_k < 1) {
        cfg.min_k = 1;
    }
    if (cfg.top_p == 0.0f && cfg.skip_beta == 0.0f) {
        cfg.enabled = false;
    }
    return cfg;
}

void propagate_config_to_gpu(const llama_moe_skip_config & cfg) {
    using cuda_moe_skip_set_runtime_fn = void (*)(float top_p, float skip_beta, int32_t min_k, bool renormalize);
    const size_t n_regs = ggml_backend_reg_count();
    for (size_t i = 0; i < n_regs; ++i) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        void * sym = ggml_backend_reg_get_proc_address(reg, "ggml_cuda_moe_skip_set_runtime");
        if (sym != nullptr) {
            cuda_moe_skip_set_runtime_fn fn = nullptr;
            std::memcpy(&fn, &sym, sizeof(fn));
            fn(cfg.enabled ? cfg.top_p : 0.0f,
               cfg.enabled ? cfg.skip_beta : 0.0f,
               cfg.min_k,
               cfg.renormalize);
        }
    }
}

} // namespace

extern "C" {

struct llama_moe_skip_config llama_moe_skip_config_default(void) {
    struct llama_moe_skip_config cfg;
    cfg.top_p       = 0.0f;
    cfg.skip_beta   = 0.0f;
    cfg.min_k       = 1;
    cfg.renormalize = true;
    cfg.enabled     = false;
    return cfg;
}

struct llama_moe_skip_config llama_moe_skip_config_from_env(void) {
    struct llama_moe_skip_config cfg = llama_moe_skip_config_default();
    cfg.top_p       = parse_env_float("LLAMA_MOE_TOP_P", 0.0f);
    cfg.skip_beta   = parse_env_float("LLAMA_MOE_SKIP_BETA", 0.0f);
    cfg.min_k       = parse_env_int32("LLAMA_MOE_MIN_K", 1);
    cfg.renormalize = parse_env_bool("LLAMA_MOE_SKIP_RENORM", true);
    cfg.enabled     = (cfg.top_p > 0.0f && cfg.top_p < 1.0f) || (cfg.skip_beta > 0.0f);
    return sanitize_config(cfg);
}

bool llama_moe_skip_is_active(const struct llama_moe_skip_config * cfg) {
    if (cfg == nullptr || !cfg->enabled) {
        return false;
    }
    const bool use_top_p = std::isfinite(cfg->top_p) && cfg->top_p > 0.0f && cfg->top_p < 1.0f;
    const bool use_beta  = std::isfinite(cfg->skip_beta) && cfg->skip_beta > 0.0f;
    return use_top_p || use_beta;
}

struct llama_moe_skip_config llama_moe_skip_get_config(void) {
    std::lock_guard<std::mutex> lock(g_config_mutex);
    if (!g_config_initialized) {
        g_config             = llama_moe_skip_config_from_env();
        g_config_initialized = true;
        propagate_config_to_gpu(g_config);
    }
    return g_config;
}

void llama_moe_skip_set_config(const struct llama_moe_skip_config * cfg) {
    std::lock_guard<std::mutex> lock(g_config_mutex);
    if (cfg == nullptr) {
        g_config = llama_moe_skip_config_default();
    } else {
        g_config = sanitize_config(*cfg);
    }
    g_config_initialized = true;
    propagate_config_to_gpu(g_config);
}

void llama_moe_skip_record_stats(uint64_t total_slots, uint64_t skipped_slots) {
    g_total_slots.fetch_add(total_slots, std::memory_order_relaxed);
    g_skipped_slots.fetch_add(skipped_slots, std::memory_order_relaxed);
}

struct llama_moe_skip_stats llama_moe_skip_get_stats(void) {
    struct llama_moe_skip_stats stats;
    stats.total_slots   = g_total_slots.load(std::memory_order_relaxed);
    stats.skipped_slots = g_skipped_slots.load(std::memory_order_relaxed);
    return stats;
}

void llama_moe_skip_reset_stats(void) {
    g_total_slots.store(0, std::memory_order_relaxed);
    g_skipped_slots.store(0, std::memory_order_relaxed);
}

uint64_t llama_moe_skip_filter_f32(
        int32_t                                 * ids,
        float                                   * weights,
        int32_t                                   k,
        int32_t                                   n_tokens,
        const struct llama_moe_skip_config * cfg) {
    if (ids == nullptr || weights == nullptr || k <= 0 || n_tokens <= 0) {
        return 0;
    }

    const llama_moe_skip_config effective =
        cfg != nullptr ? sanitize_config(*cfg) : llama_moe_skip_get_config();

    if (!llama_moe_skip_is_active(&effective)) {
        return 0;
    }

    const bool use_top_p = effective.top_p > 0.0f && effective.top_p < 1.0f;
    const bool use_beta  = effective.skip_beta > 0.0f;

    int32_t              stack_order[64];
    std::vector<int32_t> heap_order;
    int32_t *            order = stack_order;
    if (k > 64) {
        heap_order.resize(static_cast<size_t>(k));
        order = heap_order.data();
    }

    uint64_t total_skipped = 0;

    for (int32_t t = 0; t < n_tokens; ++t) {
        int32_t * tok_ids = ids + static_cast<size_t>(t) * static_cast<size_t>(k);
        float   * tok_w   = weights + static_cast<size_t>(t) * static_cast<size_t>(k);

        int32_t n_valid = 0;
        for (int32_t j = 0; j < k; ++j) {
            if (tok_ids[j] >= 0) {
                order[n_valid++] = j;
            }
        }
        if (n_valid == 0) {
            continue;
        }

        // Sort valid slot indices in descending finite weight order with non-finite
        // weights (NaN / Inf) strictly last; break ties by smaller slot index so
        // already-sorted inputs preserve exact order.
        std::sort(order, order + n_valid, [tok_w](int32_t a, int32_t b) {
            const float wa = tok_w[a];
            const float wb = tok_w[b];
            const bool  na = !std::isfinite(wa);
            const bool  nb = !std::isfinite(wb);
            if (na != nb) {
                return !na;
            }
            if (!na && wa != wb) {
                return wa > wb;
            }
            return a < b;
        });

        float total_w = 0.0f;
        for (int32_t r = 0; r < n_valid; ++r) {
            const float w = tok_w[order[r]];
            if (std::isfinite(w) && w > 0.0f) {
                total_w += w;
            }
        }
        const float first_w = tok_w[order[0]];
        const float max_w   = (std::isfinite(first_w) && first_w > 0.0f) ? first_w : 0.0f;

        const int32_t min_k_eff    = std::max<int32_t>(1, std::min<int32_t>(effective.min_k, n_valid));
        const float   top_p_thresh = std::isfinite(total_w) ? (effective.top_p * total_w) : 0.0f;
        const float   beta_thresh  = effective.skip_beta * max_w;

        float   cum_kept_w  = 0.0f;
        int32_t skipped_tok = 0;

        for (int32_t r = 0; r < n_valid; ++r) {
            const int32_t j      = order[r];
            const float   w      = tok_w[j];
            const bool    finite = std::isfinite(w);
            const float   w_eff  = (finite && w > 0.0f) ? w : 0.0f;

            bool skip = false;
            if (!finite) {
                skip = true;
            } else if (r >= min_k_eff) {
                const bool skip_p = use_top_p && std::isfinite(total_w) && (total_w > 0.0f) && (cum_kept_w >= top_p_thresh);
                const bool skip_b = use_beta  && (max_w > 0.0f)         && (w_eff < beta_thresh);
                skip = skip_p || skip_b;
            }

            if (skip) {
                tok_ids[j] = -1;
                tok_w[j]   = 0.0f;
                ++skipped_tok;
            } else {
                cum_kept_w += w_eff;
            }
        }

        if (effective.renormalize && skipped_tok > 0 && cum_kept_w > 0.0f && total_w > 0.0f && std::isfinite(total_w)) {
            const float renorm = total_w / cum_kept_w;
            if (std::isfinite(renorm)) {
                for (int32_t j = 0; j < k; ++j) {
                    if (tok_ids[j] >= 0) {
                        tok_w[j] *= renorm;
                    }
                }
            }
        }

        total_skipped += static_cast<uint64_t>(skipped_tok);
    }

    llama_moe_skip_record_stats(
        static_cast<uint64_t>(k) * static_cast<uint64_t>(n_tokens),
        total_skipped);

    return total_skipped;
}

// -----------------------------------------------------------------------------
// ACE (Adaptive Calibration-Free Expert Skipping) + Super Expert Pinning
// -----------------------------------------------------------------------------

static llama_ace_config sanitize_ace_config(llama_ace_config cfg) {
    if (!std::isfinite(cfg.target_skip) || cfg.target_skip <= 0.0f) {
        cfg.target_skip = 0.0f;
    } else if (cfg.target_skip >= 0.99f) {
        cfg.target_skip = 0.99f;
    }
    if (!std::isfinite(cfg.rcr_gamma) || cfg.rcr_gamma < 0.0f) {
        cfg.rcr_gamma = 0.0f;
    }
    if (!std::isfinite(cfg.top_p) || cfg.top_p <= 0.0f || cfg.top_p >= 1.0f) {
        cfg.top_p = 0.0f;
    }
    if (!std::isfinite(cfg.skip_beta) || cfg.skip_beta <= 0.0f) {
        cfg.skip_beta = 0.0f;
    }
    if (cfg.min_k < 1) {
        cfg.min_k = 1;
    }
    if (cfg.target_skip == 0.0f && cfg.top_p == 0.0f && cfg.skip_beta == 0.0f) {
        cfg.enabled = false;
    }
    return cfg;
}

int32_t llama_ace_parse_super_experts(
        const char * csv,
        uint64_t   * mask,
        int32_t      n_mask_words) {
    if (mask != nullptr && n_mask_words > 0) {
        std::memset(mask, 0, static_cast<size_t>(n_mask_words) * sizeof(uint64_t));
    }
    if (csv == nullptr || csv[0] == '\0' || mask == nullptr || n_mask_words <= 0) {
        return 0;
    }

    const int32_t max_experts = n_mask_words * 64;
    int32_t parsed_count = 0;
    const char * p = csv;
    while (*p != '\0') {
        while (*p != '\0' && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',' || *p == ';')) {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        char * end = nullptr;
        const long id = std::strtol(p, &end, 10);
        if (end == p) {
            while (*p != '\0' && *p != ',' && *p != ';') {
                ++p;
            }
            continue;
        }
        if (id >= 0 && id < max_experts) {
            const int32_t eid = static_cast<int32_t>(id);
            if (!llama_moe_bitset_test(mask, eid, n_mask_words)) {
                llama_moe_bitset_set(mask, eid, n_mask_words);
                ++parsed_count;
            }
        }
        p = end;
    }
    return parsed_count;
}

struct llama_ace_config llama_ace_config_default(void) {
    struct llama_ace_config cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.enabled     = false;
    cfg.target_skip = 0.0f;
    cfg.rcr_gamma   = 0.35f;
    cfg.top_p       = 0.0f;
    cfg.skip_beta   = 0.0f;
    cfg.min_k       = 1;
    cfg.renormalize = true;
    return cfg;
}

struct llama_ace_config llama_ace_config_from_env(void) {
    struct llama_ace_config cfg = llama_ace_config_default();
    cfg.enabled     = parse_env_bool("LLAMA_MOE_ACE", false);
    cfg.target_skip = parse_env_float("LLAMA_MOE_ACE_TARGET_SKIP", 0.0f);
    cfg.rcr_gamma   = parse_env_float("LLAMA_MOE_ACE_RCR_GAMMA", 0.35f);
    cfg.top_p       = parse_env_float("LLAMA_MOE_TOP_P", 0.0f);
    cfg.skip_beta   = parse_env_float("LLAMA_MOE_SKIP_BETA", 0.0f);
    cfg.min_k       = parse_env_int32("LLAMA_MOE_MIN_K", 1);
    cfg.renormalize = parse_env_bool("LLAMA_MOE_SKIP_RENORM", true);
    llama_ace_parse_super_experts(
        std::getenv("LLAMA_MOE_SUPER_EXPERTS"),
        cfg.super_expert_mask,
        LLAMA_MOE_BITSET_WORDS);
    return sanitize_ace_config(cfg);
}

bool llama_ace_is_active(const struct llama_ace_config * cfg) {
    if (cfg == nullptr || !cfg->enabled) {
        return false;
    }
    const bool use_target = std::isfinite(cfg->target_skip) && cfg->target_skip > 0.0f && cfg->target_skip < 1.0f;
    const bool use_top_p  = std::isfinite(cfg->top_p) && cfg->top_p > 0.0f && cfg->top_p < 1.0f;
    const bool use_beta   = std::isfinite(cfg->skip_beta) && cfg->skip_beta > 0.0f;
    return use_target || use_top_p || use_beta;
}

struct llama_ace_config llama_ace_get_config(void) {
    std::lock_guard<std::mutex> lock(g_ace_config_mutex);
    if (!g_ace_config_initialized) {
        g_ace_config             = llama_ace_config_from_env();
        g_ace_config_initialized = true;
    }
    return g_ace_config;
}

void llama_ace_set_config(const struct llama_ace_config * cfg) {
    std::lock_guard<std::mutex> lock(g_ace_config_mutex);
    if (cfg == nullptr) {
        g_ace_config = llama_ace_config_default();
    } else {
        g_ace_config = sanitize_ace_config(*cfg);
    }
    g_ace_config_initialized = true;
}

bool llama_ace_compute_gsp_from_norms(
        const float * gate_norms,
        const float * up_norms,
        const float * down_norms,
        int32_t       n_expert,
        float       * out_gsp,
        float       * out_mean_gsp) {
    if (n_expert <= 0 || out_gsp == nullptr ||
        (gate_norms == nullptr && up_norms == nullptr && down_norms == nullptr)) {
        return false;
    }

    double sum = 0.0;
    int32_t valid = 0;
    for (int32_t e = 0; e < n_expert; ++e) {
        double sq = 0.0;
        if (gate_norms != nullptr && std::isfinite(gate_norms[e]) && gate_norms[e] > 0.0f) {
            const double v = static_cast<double>(gate_norms[e]);
            sq += v * v;
        }
        if (up_norms != nullptr && std::isfinite(up_norms[e]) && up_norms[e] > 0.0f) {
            const double v = static_cast<double>(up_norms[e]);
            sq += v * v;
        }
        if (down_norms != nullptr && std::isfinite(down_norms[e]) && down_norms[e] > 0.0f) {
            const double v = static_cast<double>(down_norms[e]);
            sq += v * v;
        }
        const float g = static_cast<float>(std::sqrt(sq));
        out_gsp[e] = g;
        if (g > 0.0f && std::isfinite(g)) {
            sum += static_cast<double>(g);
            ++valid;
        }
    }

    const float mean = (valid > 0) ? static_cast<float>(sum / static_cast<double>(valid)) : 1.0f;
    if (out_mean_gsp != nullptr) {
        *out_mean_gsp = mean;
    }
    return valid > 0;
}

uint64_t llama_moe_skip_ace_filter_f32(
        int32_t                                   * ids,
        float                                     * weights,
        int32_t                                     k,
        int32_t                                     n_tokens,
        int32_t                                     n_expert,
        const struct llama_ace_layer_profile * layer_profile,
        const struct llama_ace_config        * ace_cfg) {
    if (ids == nullptr || weights == nullptr || k <= 0 || n_tokens <= 0 || n_expert <= 0) {
        return 0;
    }

    const llama_ace_config effective =
        ace_cfg != nullptr ? sanitize_ace_config(*ace_cfg) : llama_ace_get_config();

    if (!llama_ace_is_active(&effective)) {
        return 0;
    }

    const float * gsp     = (layer_profile != nullptr) ? layer_profile->gsp : nullptr;
    const int32_t gsp_len = (layer_profile != nullptr && layer_profile->n_expert > 0)
        ? std::min<int32_t>(layer_profile->n_expert, n_expert)
        : n_expert;

    float mean_gsp = 1.0f;
    if (gsp != nullptr) {
        if (layer_profile->mean_gsp > 0.0f && std::isfinite(layer_profile->mean_gsp)) {
            mean_gsp = layer_profile->mean_gsp;
        } else {
            double sum = 0.0;
            int32_t cnt = 0;
            for (int32_t e = 0; e < gsp_len; ++e) {
                if (std::isfinite(gsp[e]) && gsp[e] > 0.0f) {
                    sum += static_cast<double>(gsp[e]);
                    ++cnt;
                }
            }
            if (cnt > 0) {
                mean_gsp = static_cast<float>(sum / static_cast<double>(cnt));
            }
        }
    }
    const float inv_mean_gsp = (mean_gsp > 0.0f && std::isfinite(mean_gsp)) ? (1.0f / mean_gsp) : 1.0f;

    const uint64_t * prof_super_mask  = (layer_profile != nullptr) ? layer_profile->is_super_expert : nullptr;
    const int32_t    prof_mask_words  = (prof_super_mask == nullptr)
        ? 0
        : ((layer_profile->n_mask_words > 0) ? layer_profile->n_mask_words : ((n_expert + 63) / 64));

    auto is_super_expert = [&](int32_t e) -> bool {
        if (e < 0 || e >= n_expert) {
            return false;
        }
        if (prof_super_mask != nullptr && llama_moe_bitset_test(prof_super_mask, e, prof_mask_words)) {
            return true;
        }
        return llama_moe_bitset_test(effective.super_expert_mask, e, LLAMA_MOE_BITSET_WORDS);
    };

    const bool use_target = effective.target_skip > 0.0f && effective.target_skip < 1.0f;
    const bool use_top_p  = effective.top_p > 0.0f && effective.top_p < 1.0f;
    const bool use_beta   = effective.skip_beta > 0.0f;

    const size_t total_entries = static_cast<size_t>(n_tokens) * static_cast<size_t>(k);
    std::vector<uint8_t> kept(total_entries, 0);
    std::vector<uint8_t> mandatory(total_entries, 0);
    std::vector<float>   eff_scores(total_entries, 0.0f);
    std::vector<float>   tok_total_w(static_cast<size_t>(n_tokens), 0.0f);
    std::vector<float>   tok_total_s(static_cast<size_t>(n_tokens), 0.0f);

    struct skip_candidate {
        float   norm_score;
        float   raw_score;
        int32_t token;
        int32_t slot;
    };
    std::vector<skip_candidate> pool;
    if (use_target) {
        pool.reserve(total_entries);
    }

    int32_t              stack_order[64];
    std::vector<int32_t> heap_order;
    int32_t *            order = stack_order;
    if (k > 64) {
        heap_order.resize(static_cast<size_t>(k));
        order = heap_order.data();
    }

    uint64_t total_valid_slots = 0;
    uint64_t already_skipped   = 0;

    for (int32_t t = 0; t < n_tokens; ++t) {
        const size_t base    = static_cast<size_t>(t) * static_cast<size_t>(k);
        int32_t *    tok_ids = ids + base;
        float   *    tok_w   = weights + base;

        int32_t n_valid = 0;
        for (int32_t j = 0; j < k; ++j) {
            if (tok_ids[j] >= 0) {
                order[n_valid++] = j;
            }
        }
        if (n_valid == 0) {
            continue;
        }
        total_valid_slots += static_cast<uint64_t>(n_valid);

        float total_w = 0.0f;
        float total_s = 0.0f;
        int32_t n_valid_finite = 0;

        for (int32_t idx = 0; idx < n_valid; ++idx) {
            const int32_t j = order[idx];
            const int32_t e = tok_ids[j];
            const float   w = tok_w[j];
            if (!std::isfinite(w)) {
                eff_scores[base + static_cast<size_t>(j)] = -1.0f;
                continue;
            }
            ++n_valid_finite;
            const float w_eff = (w > 0.0f) ? w : 0.0f;
            float gsp_ratio = 1.0f;
            if (gsp != nullptr && e >= 0 && e < gsp_len && std::isfinite(gsp[e]) && gsp[e] > 0.0f) {
                gsp_ratio = gsp[e] * inv_mean_gsp;
            }
            // Router-Conditioned Refinement (RCR) over Global Spectral Proxy:
            //   s_j = w_j * (1 + rcr_gamma * (gsp[e_j] / mean_gsp - 1))
            const float rcr_mult = std::max(1e-4f, 1.0f + effective.rcr_gamma * (gsp_ratio - 1.0f));
            const float s_j      = w_eff * rcr_mult;

            eff_scores[base + static_cast<size_t>(j)] = s_j;
            total_w += w_eff;
            total_s += s_j;
        }

        tok_total_w[static_cast<size_t>(t)] = total_w;
        tok_total_s[static_cast<size_t>(t)] = total_s;

        // Sort valid slots descending by RCR score `s_j`, breaking ties by `w_j` then slot index.
        std::sort(order, order + n_valid, [&](int32_t a, int32_t b) {
            const float sa = eff_scores[base + static_cast<size_t>(a)];
            const float sb = eff_scores[base + static_cast<size_t>(b)];
            const bool  na = (sa < 0.0f);
            const bool  nb = (sb < 0.0f);
            if (na != nb) {
                return !na;
            }
            if (sa != sb) {
                return sa > sb;
            }
            if (tok_w[a] != tok_w[b]) {
                return tok_w[a] > tok_w[b];
            }
            return a < b;
        });

        const int32_t min_k_eff = (n_valid_finite > 0)
            ? std::max<int32_t>(1, std::min<int32_t>(effective.min_k, n_valid_finite))
            : 0;

        // Pass 1: Pin all valid finite Super Experts unconditionally.
        int32_t n_mandatory = 0;
        for (int32_t r = 0; r < n_valid; ++r) {
            const int32_t j = order[r];
            if (eff_scores[base + static_cast<size_t>(j)] < 0.0f) {
                continue;
            }
            if (is_super_expert(tok_ids[j])) {
                mandatory[base + static_cast<size_t>(j)] = 1;
                ++n_mandatory;
            }
        }

        // Pass 2: Protect top-ranked slots up to `min_k_eff`.
        for (int32_t r = 0; r < n_valid && n_mandatory < min_k_eff; ++r) {
            const int32_t j = order[r];
            if (eff_scores[base + static_cast<size_t>(j)] < 0.0f) {
                continue;
            }
            if (!mandatory[base + static_cast<size_t>(j)]) {
                mandatory[base + static_cast<size_t>(j)] = 1;
                ++n_mandatory;
            }
        }

        const float max_s        = (n_valid_finite > 0) ? eff_scores[base + static_cast<size_t>(order[0])] : 0.0f;
        const float top_p_thresh = std::isfinite(total_s) ? (effective.top_p * total_s) : 0.0f;
        const float beta_thresh  = effective.skip_beta * max_s;

        // Pass 3: Apply per-token top_p / skip_beta cutoffs on non-mandatory slots.
        float cum_kept_s = 0.0f;
        for (int32_t r = 0; r < n_valid; ++r) {
            const int32_t j  = order[r];
            const size_t  at = base + static_cast<size_t>(j);
            const float   sj = eff_scores[at];

            if (sj < 0.0f) {
                kept[at] = 0;
                ++already_skipped;
                continue;
            }
            if (mandatory[at]) {
                kept[at] = 1;
                cum_kept_s += sj;
                continue;
            }

            const bool skip_p = use_top_p && std::isfinite(total_s) && (total_s > 0.0f) && (cum_kept_s >= top_p_thresh);
            const bool skip_b = use_beta  && (max_s > 0.0f) && (sj < beta_thresh);
            if (skip_p || skip_b) {
                kept[at] = 0;
                ++already_skipped;
            } else {
                kept[at] = 1;
                cum_kept_s += sj;
                if (use_target) {
                    const float norm_s = (total_s > 0.0f) ? (sj / total_s) : 0.0f;
                    pool.push_back(skip_candidate{ norm_s, sj, t, j });
                }
            }
        }
    }

    // Pass 4: Adaptive global target_skip pruning over remaining non-mandatory slots.
    if (use_target && total_valid_slots > 0) {
        const uint64_t desired_skips = static_cast<uint64_t>(
            std::llround(static_cast<double>(effective.target_skip) * static_cast<double>(total_valid_slots)));
        if (desired_skips > already_skipped && !pool.empty()) {
            const size_t need = std::min<size_t>(static_cast<size_t>(desired_skips - already_skipped), pool.size());
            auto cmp_asc = [](const skip_candidate & a, const skip_candidate & b) {
                if (a.norm_score != b.norm_score) {
                    return a.norm_score < b.norm_score;
                }
                if (a.raw_score != b.raw_score) {
                    return a.raw_score < b.raw_score;
                }
                if (a.token != b.token) {
                    return a.token < b.token;
                }
                return a.slot < b.slot;
            };
            if (need < pool.size()) {
                std::partial_sort(pool.begin(), pool.begin() + static_cast<ptrdiff_t>(need), pool.end(), cmp_asc);
            } else {
                std::sort(pool.begin(), pool.end(), cmp_asc);
            }
            for (size_t i = 0; i < need; ++i) {
                const size_t at = static_cast<size_t>(pool[i].token) * static_cast<size_t>(k) + static_cast<size_t>(pool[i].slot);
                kept[at] = 0;
            }
        }
    }

    // Pass 5: Materialize skips (`ids = -1`, `weights = 0.0f`) and exact weight renormalization.
    uint64_t total_skipped = 0;
    for (int32_t t = 0; t < n_tokens; ++t) {
        const size_t base    = static_cast<size_t>(t) * static_cast<size_t>(k);
        int32_t *    tok_ids = ids + base;
        float   *    tok_w   = weights + base;

        int32_t skipped_tok = 0;
        float   kept_w      = 0.0f;
        for (int32_t j = 0; j < k; ++j) {
            if (tok_ids[j] < 0) {
                continue;
            }
            if (!kept[base + static_cast<size_t>(j)]) {
                tok_ids[j] = -1;
                tok_w[j]   = 0.0f;
                ++skipped_tok;
            } else {
                const float w = tok_w[j];
                if (std::isfinite(w) && w > 0.0f) {
                    kept_w += w;
                }
            }
        }

        const float total_w = tok_total_w[static_cast<size_t>(t)];
        if (effective.renormalize && skipped_tok > 0 && kept_w > 0.0f && total_w > 0.0f && std::isfinite(total_w)) {
            const float renorm = total_w / kept_w;
            if (std::isfinite(renorm)) {
                for (int32_t j = 0; j < k; ++j) {
                    if (tok_ids[j] >= 0) {
                        tok_w[j] *= renorm;
                    }
                }
            }
        }

        total_skipped += static_cast<uint64_t>(skipped_tok);
    }

    llama_moe_skip_record_stats(
        static_cast<uint64_t>(k) * static_cast<uint64_t>(n_tokens),
        total_skipped);

    return total_skipped;
}

// -----------------------------------------------------------------------------
// MoE-Spec (arXiv:2602.16052) Verify-Batch Expert Budgeting
// -----------------------------------------------------------------------------

struct llama_moe_spec_budget_result llama_moe_spec_batch_budget_f32(
        int32_t        * ids,
        float          * weights,
        int32_t          k,
        int32_t          n_tokens,
        int32_t          n_expert,
        int32_t          budget_B,
        const bool     * protect_tokens,
        const uint64_t * super_expert_mask) {
    struct llama_moe_spec_budget_result res;
    std::memset(&res, 0, sizeof(res));

    if (ids == nullptr || weights == nullptr || k <= 0 || n_tokens <= 0 || n_expert <= 0) {
        return res;
    }

    const int32_t n_mask_words = (n_expert + 63) / 64;
    res.total_slots = static_cast<uint64_t>(k) * static_cast<uint64_t>(n_tokens);

    std::vector<uint8_t> active(static_cast<size_t>(n_expert), 0);
    std::vector<uint8_t> protected_exp(static_cast<size_t>(n_expert), 0);
    std::vector<double>  exp_mass(static_cast<size_t>(n_expert), 0.0);
    std::vector<int32_t> exp_hits(static_cast<size_t>(n_expert), 0);

    for (int32_t t = 0; t < n_tokens; ++t) {
        const bool      is_prot_tok = (protect_tokens != nullptr) && protect_tokens[t];
        const int32_t * tok_ids     = ids + static_cast<size_t>(t) * static_cast<size_t>(k);
        const float   * tok_w       = weights + static_cast<size_t>(t) * static_cast<size_t>(k);

        for (int32_t j = 0; j < k; ++j) {
            const int32_t e = tok_ids[j];
            if (e < 0 || e >= n_expert) {
                continue;
            }
            active[static_cast<size_t>(e)] = 1;
            ++exp_hits[static_cast<size_t>(e)];
            const float w = tok_w[j];
            if (std::isfinite(w) && w > 0.0f) {
                exp_mass[static_cast<size_t>(e)] += static_cast<double>(w);
            }
            if (is_prot_tok ||
                (super_expert_mask != nullptr && llama_moe_bitset_test(super_expert_mask, e, n_mask_words))) {
                protected_exp[static_cast<size_t>(e)] = 1;
            }
        }
    }

    int32_t unique_before  = 0;
    int32_t protected_cnt  = 0;
    std::vector<int32_t> optional_experts;
    optional_experts.reserve(static_cast<size_t>(n_expert));

    for (int32_t e = 0; e < n_expert; ++e) {
        if (!active[static_cast<size_t>(e)]) {
            continue;
        }
        ++unique_before;
        if (protected_exp[static_cast<size_t>(e)]) {
            ++protected_cnt;
        } else {
            optional_experts.push_back(e);
        }
    }

    res.unique_experts_before = unique_before;
    res.unique_experts_after  = unique_before;
    res.protected_experts     = protected_cnt;

    if (budget_B <= 0 || unique_before <= budget_B) {
        llama_moe_skip_record_stats(res.total_slots, 0);
        return res;
    }

    std::vector<uint8_t> allowed(static_cast<size_t>(n_expert), 0);
    for (int32_t e = 0; e < n_expert; ++e) {
        if (protected_exp[static_cast<size_t>(e)]) {
            allowed[static_cast<size_t>(e)] = 1;
        }
    }

    const int32_t rem_budget = std::max<int32_t>(0, budget_B - protected_cnt);
    if (rem_budget > 0 && !optional_experts.empty()) {
        const size_t take = std::min<size_t>(static_cast<size_t>(rem_budget), optional_experts.size());
        auto cmp_desc = [&](int32_t a, int32_t b) {
            if (exp_mass[static_cast<size_t>(a)] != exp_mass[static_cast<size_t>(b)]) {
                return exp_mass[static_cast<size_t>(a)] > exp_mass[static_cast<size_t>(b)];
            }
            if (exp_hits[static_cast<size_t>(a)] != exp_hits[static_cast<size_t>(b)]) {
                return exp_hits[static_cast<size_t>(a)] > exp_hits[static_cast<size_t>(b)];
            }
            return a < b;
        };
        if (take < optional_experts.size()) {
            std::partial_sort(optional_experts.begin(), optional_experts.begin() + static_cast<ptrdiff_t>(take), optional_experts.end(), cmp_desc);
        } else {
            std::sort(optional_experts.begin(), optional_experts.end(), cmp_desc);
        }
        for (size_t i = 0; i < take; ++i) {
            allowed[static_cast<size_t>(optional_experts[i])] = 1;
        }
    }

    std::vector<uint8_t> active_after(static_cast<size_t>(n_expert), 0);
    uint64_t skipped_slots = 0;

    for (int32_t t = 0; t < n_tokens; ++t) {
        int32_t * tok_ids = ids + static_cast<size_t>(t) * static_cast<size_t>(k);
        float   * tok_w   = weights + static_cast<size_t>(t) * static_cast<size_t>(k);

        float   total_w     = 0.0f;
        float   kept_w      = 0.0f;
        int32_t skipped_tok = 0;

        for (int32_t j = 0; j < k; ++j) {
            const int32_t e = tok_ids[j];
            if (e < 0 || e >= n_expert) {
                continue;
            }
            const float w     = tok_w[j];
            const float w_eff = (std::isfinite(w) && w > 0.0f) ? w : 0.0f;
            total_w += w_eff;

            if (!allowed[static_cast<size_t>(e)]) {
                tok_ids[j] = -1;
                tok_w[j]   = 0.0f;
                ++skipped_tok;
            } else {
                kept_w += w_eff;
                active_after[static_cast<size_t>(e)] = 1;
            }
        }

        if (skipped_tok > 0 && kept_w > 0.0f && total_w > 0.0f && std::isfinite(total_w)) {
            const float renorm = total_w / kept_w;
            if (std::isfinite(renorm)) {
                for (int32_t j = 0; j < k; ++j) {
                    if (tok_ids[j] >= 0) {
                        tok_w[j] *= renorm;
                    }
                }
            }
        }

        skipped_slots += static_cast<uint64_t>(skipped_tok);
    }

    int32_t unique_after = 0;
    for (int32_t e = 0; e < n_expert; ++e) {
        unique_after += active_after[static_cast<size_t>(e)];
    }

    res.unique_experts_after = unique_after;
    res.skipped_slots        = skipped_slots;

    llama_moe_skip_record_stats(res.total_slots, skipped_slots);
    return res;
}

} // extern "C"
