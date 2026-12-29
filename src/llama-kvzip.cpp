#include "llama-kvzip.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <string>

namespace {

float vec_l2_norm(const std::vector<float> & v) {
    double s = 0.0;
    for (float x : v) {
        if (std::isfinite(x)) {
            s += static_cast<double>(x) * static_cast<double>(x);
        }
    }
    return static_cast<float>(std::sqrt(s));
}

float cosine_unit(const std::vector<float> & a, const std::vector<float> & b) {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0f;
    double dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(std::clamp(dot, -1.0, 1.0));
}

bool env_flag_bool(const char * name, bool def) {
    const char * raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return def;
    std::string s(raw);
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "0" || s == "false" || s == "no" || s == "off") return false;
    if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
    return def;
}

} // namespace

llama_kvzip_config llama_kvzip_config_from_env() {
    llama_kvzip_config cfg;
    cfg.enabled = env_flag_bool("LLAMA_KVZIP_ENABLED", true);

    if (const char * raw = std::getenv("LLAMA_KVZIP_MIN_TOKENS")) {
        if (raw[0] != '\0') {
            char * end = nullptr;
            unsigned long v = std::strtoul(raw, &end, 10);
            if (end && end != raw) {
                cfg.min_tokens = static_cast<uint32_t>(std::min<unsigned long>(v, 16UL * 1024UL * 1024UL));
            }
        }
    }
    if (const char * raw = std::getenv("LLAMA_KVZIP_KEEP_RATIO")) {
        if (raw[0] != '\0') {
            char * end = nullptr;
            float r = std::strtof(raw, &end);
            if (end && end != raw && std::isfinite(r)) {
                cfg.keep_ratio = std::clamp(r, 0.05f, 1.0f);
            }
        }
    }
    return cfg;
}

llama_kvzip_result llama_kvzip_compress(
        const std::vector<llama_kvzip_pool_descriptor> & pools,
        uint32_t                                              total_tokens,
        const llama_kvzip_config &                       cfg) {
    llama_kvzip_result res;
    res.total_pools = static_cast<uint32_t>(pools.size());

    if (pools.empty()) {
        return res;
    }

    const uint32_t n = static_cast<uint32_t>(pools.size());
    const uint32_t mandatory_min = std::min(n, cfg.sink_pools + cfg.recent_pools);

    if (!cfg.enabled || total_tokens < cfg.min_tokens || n <= mandatory_min) {
        res.applied               = false;
        res.kept_pools            = n;
        res.pruned_pools          = 0;
        res.effective_keep_ratio  = 1.0f;
        res.reconstruction_cosine = 1.0f;
        res.kept_pool_ids.reserve(n);
        for (const auto & p : pools) {
            res.kept_pool_ids.push_back(p.pool_id);
        }
        return res;
    }

    // 1. Normalize pooled key signatures & compute energy weights + global centroid
    size_t dim = 0;
    for (const auto & p : pools) {
        if (p.key_signature.size() > dim) {
            dim = p.key_signature.size();
        }
    }

    std::vector<std::vector<float>> unit_keys(n);
    std::vector<float>              energies(n, 1.0f);
    std::vector<float>              centroid(dim, 0.0f);
    double                          total_energy = 0.0;

    for (uint32_t i = 0; i < n; ++i) {
        const float an = (std::isfinite(pools[i].attn_norm) && pools[i].attn_norm > 0.0f)
                ? pools[i].attn_norm
                : 1e-4f;
        const float kn = vec_l2_norm(pools[i].key_signature);
        energies[i] = an * std::max(kn, 1e-4f);
        total_energy += static_cast<double>(energies[i]);

        if (dim > 0) {
            unit_keys[i].assign(dim, 0.0f);
            if (kn > 1e-12f) {
                const float inv = 1.0f / kn;
                for (size_t d = 0; d < pools[i].key_signature.size(); ++d) {
                    const float v = std::isfinite(pools[i].key_signature[d]) ? pools[i].key_signature[d] * inv : 0.0f;
                    unit_keys[i][d] = v;
                    centroid[d] += v;
                }
            }
        }
    }

    if (dim > 0) {
        const float cn = vec_l2_norm(centroid);
        if (cn > 1e-12f) {
            const float inv = 1.0f / cn;
            for (float & v : centroid) v *= inv;
        }
    }

    // 2. Query-agnostic context-reconstruction importance scoring:
    //    Combines attention-norm energy with global centroid novelty & neighbor key diversity.
    res.importance_scores.resize(n, 0.0f);
    std::vector<uint8_t> mandatory(n, 0u);
    uint32_t n_mandatory = 0;

    for (uint32_t i = 0; i < n; ++i) {
        const bool is_sink   = (i < cfg.sink_pools);
        const bool is_recent = (i + cfg.recent_pools >= n);
        if (is_sink || is_recent || pools[i].pinned) {
            mandatory[i] = 1u;
            ++n_mandatory;
        }

        float global_div   = 1.0f;
        float neighbor_div = 1.0f;
        if (dim > 0) {
            global_div = 1.0f - std::max(0.0f, cosine_unit(unit_keys[i], centroid));
            if (i > 0) {
                neighbor_div = 1.0f - std::max(0.0f, cosine_unit(unit_keys[i], unit_keys[i - 1u]));
            }
        }
        const float diversity = 0.5f * global_div + 0.5f * neighbor_div;
        res.importance_scores[i] = energies[i] * (0.40f + 0.60f * diversity);
    }

    // Rank non-mandatory pools by descending query-agnostic importance score
    std::vector<uint32_t> optional_order;
    optional_order.reserve(n - n_mandatory);
    for (uint32_t i = 0; i < n; ++i) {
        if (!mandatory[i]) {
            optional_order.push_back(i);
        }
    }
    std::sort(optional_order.begin(), optional_order.end(), [&](uint32_t a, uint32_t b) {
        if (res.importance_scores[a] != res.importance_scores[b]) {
            return res.importance_scores[a] > res.importance_scores[b];
        }
        return a < b;
    });

    // Helper: evaluate energy-weighted context-reconstruction cosine similarity for a keep mask.
    // Every kept pool reconstructs itself with cosine 1.0; every pruned pool is reconstructed
    // by its best-matching kept prototype key (exact FastKVzip context-reconstruction proxy).
    auto eval_reconstruction_cosine = [&](const std::vector<uint8_t> & keep_mask) -> float {
        if (dim == 0 || total_energy <= 1e-12) {
            return 1.0f;
        }
        std::vector<uint32_t> kept_indices;
        kept_indices.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            if (keep_mask[i]) {
                kept_indices.push_back(i);
            }
        }
        if (kept_indices.empty()) {
            return 0.0f;
        }
        if (kept_indices.size() == n) {
            return 1.0f;
        }

        // Bound prototype scan to <= 128 strided kept prototypes on very large contexts (O(N) fast path)
        std::vector<uint32_t> prototypes;
        if (kept_indices.size() <= 128u) {
            prototypes = kept_indices;
        } else {
            prototypes.reserve(128u);
            const double step = static_cast<double>(kept_indices.size()) / 128.0;
            for (size_t k = 0; k < 128u; ++k) {
                prototypes.push_back(kept_indices[std::min(kept_indices.size() - 1u, static_cast<size_t>(k * step))]);
            }
        }

        double weighted_cos = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            if (keep_mask[i]) {
                weighted_cos += static_cast<double>(energies[i]);
            } else {
                float best_cos = 0.0f;
                for (uint32_t pk : prototypes) {
                    const float c = cosine_unit(unit_keys[i], unit_keys[pk]);
                    if (c > best_cos) {
                        best_cos = c;
                        if (best_cos >= 0.9999f) break;
                    }
                }
                weighted_cos += static_cast<double>(energies[i]) * static_cast<double>(best_cos);
            }
        }
        return static_cast<float>(std::clamp(weighted_cos / total_energy, 0.0, 1.0));
    };

    // 3. Select target keep ratio & enforce RULER drift guard (auto-widen if cosine < min_recon_cosine)
    float cur_ratio = std::clamp(std::isfinite(cfg.keep_ratio) ? cfg.keep_ratio : 0.35f, 0.05f, 1.0f);
    const float min_cos   = std::clamp(std::isfinite(cfg.min_recon_cosine) ? cfg.min_recon_cosine : 0.995f, 0.0f, 1.0f);
    const float step      = std::clamp(std::isfinite(cfg.widen_step) ? cfg.widen_step : 0.10f, 0.01f, 0.50f);

    std::vector<uint8_t> keep_mask(n, 0u);
    float recon_cos = 1.0f;
    uint32_t widen_iters = 0;

    while (true) {
        std::fill(keep_mask.begin(), keep_mask.end(), 0u);
        uint32_t kept_cnt = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (mandatory[i]) {
                keep_mask[i] = 1u;
                ++kept_cnt;
            }
        }

        const uint32_t target_keep = std::clamp<uint32_t>(
                static_cast<uint32_t>(std::ceil(static_cast<double>(n) * static_cast<double>(cur_ratio))),
                n_mandatory,
                n);
        for (uint32_t idx : optional_order) {
            if (kept_cnt >= target_keep) break;
            keep_mask[idx] = 1u;
            ++kept_cnt;
        }

        recon_cos = eval_reconstruction_cosine(keep_mask);
        if (recon_cos >= min_cos || kept_cnt >= n || cur_ratio >= 0.9999f) {
            break;
        }
        cur_ratio = std::min(1.0f, cur_ratio + step);
        ++widen_iters;
    }

    res.applied               = true;
    res.reconstruction_cosine = recon_cos;
    res.widen_iterations      = widen_iters;
    for (uint32_t i = 0; i < n; ++i) {
        if (keep_mask[i]) {
            res.kept_pool_ids.push_back(pools[i].pool_id);
        } else {
            res.pruned_pool_ids.push_back(pools[i].pool_id);
        }
    }
    res.kept_pools           = static_cast<uint32_t>(res.kept_pool_ids.size());
    res.pruned_pools         = static_cast<uint32_t>(res.pruned_pool_ids.size());
    res.effective_keep_ratio = static_cast<float>(res.kept_pools) / static_cast<float>(n);
    return res;
}
