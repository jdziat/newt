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

std::mutex                g_config_mutex;
bool                      g_config_initialized = false;
llama_moe_skip_config g_config            = { 0.0f, 0.0f, 1, true, false };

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

} // extern "C"
