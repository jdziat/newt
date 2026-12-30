#include "llama-kvzip.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <string>
#include <unordered_map>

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

inline float dot_unit_ptr(const float * a, const float * b, size_t dim) {
    float dot = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        dot += a[i] * b[i];
    }
    return std::clamp(dot, -1.0f, 1.0f);
}

// Pack the top-4 highest-magnitude signed coordinates of a unit key vector into a 32-bit
// locality-sensitive bucket key (noise-tolerant for cluster representatives, O(dim) per pool).
uint32_t compute_coarse_axis_key(const float * u, size_t dim) {
    if (!u || dim == 0) return 0u;
    float    top_val[4] = { -1.0f, -1.0f, -1.0f, -1.0f };
    uint32_t top_tok[4] = { 0u, 0u, 0u, 0u };
    for (size_t d = 0; d < dim; ++d) {
        const float v = u[d];
        const float a = std::fabs(v);
        if (a <= top_val[3]) continue;
        const uint32_t tok = (static_cast<uint32_t>(d & 0x7Fu) << 1) | (v < 0.0f ? 1u : 0u);
        int pos = 3;
        while (pos > 0 && a > top_val[pos - 1]) {
            top_val[pos] = top_val[pos - 1];
            top_tok[pos] = top_tok[pos - 1];
            --pos;
        }
        top_val[pos] = a;
        top_tok[pos] = tok;
    }
    uint32_t key = 0u;
    for (int k = 0; k < 4; ++k) {
        if (top_val[k] > 1e-4f) {
            key |= (top_tok[k] & 0xFFu) << (k * 8);
        }
    }
    return key;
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
    if (const char * raw = std::getenv("LLAMA_KVZIP_MIN_RECON_COSINE")) {
        if (raw[0] != '\0') {
            char * end = nullptr;
            float c = std::strtof(raw, &end);
            if (end && end != raw && std::isfinite(c)) {
                cfg.min_recon_cosine = std::clamp(c, 0.0f, 1.0f);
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

    // 1. Normalize pooled key signatures into a flat contiguous matrix & compute energies + global centroid
    size_t dim = 0;
    for (const auto & p : pools) {
        if (p.key_signature.size() > dim) {
            dim = p.key_signature.size();
        }
    }

    std::vector<float> unit_keys;
    std::vector<float> centroid(dim, 0.0f);
    std::vector<float> energies(n, 1.0f);
    if (dim > 0) {
        unit_keys.assign(static_cast<size_t>(n) * dim, 0.0f);
    }

    for (uint32_t i = 0; i < n; ++i) {
        const float an = (std::isfinite(pools[i].attn_norm) && pools[i].attn_norm > 0.0f)
                ? pools[i].attn_norm
                : 1e-4f;
        const float kn = vec_l2_norm(pools[i].key_signature);
        energies[i] = an * std::max(kn, 1e-4f);

        if (dim > 0 && kn > 1e-12f) {
            float * dst = unit_keys.data() + static_cast<size_t>(i) * dim;
            const float inv = 1.0f / kn;
            const size_t sz = pools[i].key_signature.size();
            for (size_t d = 0; d < sz; ++d) {
                const float v = std::isfinite(pools[i].key_signature[d]) ? pools[i].key_signature[d] * inv : 0.0f;
                dst[d] = v;
                centroid[d] += v;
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

    // Build a deterministic strided peer sample (<= 128 pools) for O(N) uniqueness/redundancy scoring.
    // Repetitive haystack pools match many peers (high max_peer_cos -> low uniqueness), while unique
    // needle/fact pools have low similarity to peers (high uniqueness -> ranked at the top).
    std::vector<uint32_t> peer_ids;
    std::vector<float>    peer_keys;
    if (dim > 0 && n > 1u) {
        const size_t n_peers = std::min<size_t>(n, 128u);
        peer_ids.reserve(n_peers);
        peer_keys.resize(n_peers * dim);
        const double step = static_cast<double>(n) / static_cast<double>(n_peers);
        for (size_t k = 0; k < n_peers; ++k) {
            const uint32_t pid = std::min<uint32_t>(n - 1u, static_cast<uint32_t>(k * step));
            peer_ids.push_back(pid);
            const float * src = unit_keys.data() + static_cast<size_t>(pid) * dim;
            std::copy(src, src + dim, peer_keys.data() + k * dim);
        }
    }

    // 2. Query-agnostic salient-energy & needle-preserving importance scoring:
    //    Combines attention-norm energy, global centroid novelty, bidirectional neighbor diversity,
    //    peer-redundancy uniqueness, and optional corpus TF-IDF token rarity.
    res.importance_scores.resize(n, 0.0f);
    std::vector<float>   salient_weights(n, 1.0f);
    std::vector<uint8_t> mandatory(n, 0u);
    uint32_t n_mandatory = 0;
    double   total_salient_weight = 0.0;

    for (uint32_t i = 0; i < n; ++i) {
        const bool is_sink   = (i < cfg.sink_pools);
        const bool is_recent = (i + cfg.recent_pools >= n);
        if (is_sink || is_recent || pools[i].pinned) {
            mandatory[i] = 1u;
            ++n_mandatory;
        }

        float global_div   = 1.0f;
        float neighbor_div = 1.0f;
        float uniqueness   = 1.0f;
        if (dim > 0) {
            const float * ui = unit_keys.data() + static_cast<size_t>(i) * dim;
            global_div = 1.0f - std::max(0.0f, dot_unit_ptr(ui, centroid.data(), dim));

            float max_nb_cos = 0.0f;
            if (i > 0) {
                const float c = dot_unit_ptr(ui, ui - dim, dim);
                if (c > max_nb_cos) max_nb_cos = c;
            }
            if (i + 1u < n) {
                const float c = dot_unit_ptr(ui, ui + dim, dim);
                if (c > max_nb_cos) max_nb_cos = c;
            }
            neighbor_div = 1.0f - max_nb_cos;

            if (!peer_ids.empty()) {
                float max_peer_cos = 0.0f;
                const size_t n_peers = peer_ids.size();
                for (size_t k = 0; k < n_peers; ++k) {
                    if (peer_ids[k] == i) continue;
                    const float c = dot_unit_ptr(ui, peer_keys.data() + k * dim, dim);
                    if (c > max_peer_cos) {
                        max_peer_cos = c;
                        if (max_peer_cos >= 0.9999f) break;
                    }
                }
                uniqueness = 1.0f - max_peer_cos;
            }
        }

        const float rarity = (std::isfinite(pools[i].token_rarity) && pools[i].token_rarity > 0.0f)
                ? pools[i].token_rarity
                : 0.0f;
        const float diversity = 0.25f * global_div + 0.25f * neighbor_div + 0.50f * uniqueness;
        res.importance_scores[i] = energies[i] * (0.25f + 0.75f * diversity) * (1.0f + 2.5f * rarity);
        salient_weights[i]       = std::max(res.importance_scores[i], 0.10f * energies[i]);
        total_salient_weight    += static_cast<double>(salient_weights[i]);
    }

    // Rank non-mandatory pools by descending importance, then apply O(N) submodular duplicate
    // damping by coarse dominant-axis bucket so the first representative of EVERY distinct
    // boilerplate cluster/pattern is covered before keeping redundant copies of a single cluster.
    std::vector<uint32_t> coarse_keys(n, 0u);
    if (dim > 0) {
        for (uint32_t i = 0; i < n; ++i) {
            coarse_keys[i] = compute_coarse_axis_key(unit_keys.data() + static_cast<size_t>(i) * dim, dim);
        }
    }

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

    if (dim > 0 && !optional_order.empty()) {
        std::unordered_map<uint32_t, uint32_t> bucket_counts;
        bucket_counts.reserve(std::min<size_t>(n, 4096u));
        for (uint32_t i = 0; i < n; ++i) {
            if (mandatory[i]) {
                ++bucket_counts[coarse_keys[i]];
            }
        }
        std::vector<float> coverage_scores(n, 0.0f);
        for (uint32_t idx : optional_order) {
            const uint32_t dup_rank = bucket_counts[coarse_keys[idx]]++;
            coverage_scores[idx] = res.importance_scores[idx] / (1.0f + 0.85f * static_cast<float>(dup_rank));
        }
        std::sort(optional_order.begin(), optional_order.end(), [&](uint32_t a, uint32_t b) {
            if (coverage_scores[a] != coverage_scores[b]) {
                return coverage_scores[a] > coverage_scores[b];
            }
            if (res.importance_scores[a] != res.importance_scores[b]) {
                return res.importance_scores[a] > res.importance_scores[b];
            }
            return a < b;
        });
    }

    // Helper: evaluate salient-energy-weighted context-reconstruction cosine similarity for a keep mask.
    // Every kept pool reconstructs itself with cosine 1.0; every pruned pool is reconstructed
    // by its best-matching kept prototype key (O(1) coarse-bucket representative + immediate kept
    // left/right neighbors + top-salient & strided kept prototypes for fast O(N) subspace coverage).
    std::vector<uint32_t> kept_indices;
    std::vector<uint32_t> proto_ids;
    std::vector<uint8_t>  proto_seen(n, 0u);
    std::vector<float>    proto_keys;
    std::vector<int32_t>  prev_kept(n, -1);
    std::vector<int32_t>  next_kept(n, -1);
    std::unordered_map<uint32_t, uint32_t> kept_bucket_rep;

    auto eval_reconstruction_cosine = [&](const std::vector<uint8_t> & keep_mask) -> float {
        if (dim == 0 || total_salient_weight <= 1e-12) {
            return 1.0f;
        }
        kept_indices.clear();
        kept_indices.reserve(n);
        kept_bucket_rep.clear();
        kept_bucket_rep.reserve(std::min<size_t>(n, 4096u));
        int32_t last_k = -1;
        for (uint32_t i = 0; i < n; ++i) {
            prev_kept[i] = last_k;
            if (keep_mask[i]) {
                kept_indices.push_back(i);
                kept_bucket_rep.emplace(coarse_keys[i], i);
                last_k = static_cast<int32_t>(i);
            }
        }
        if (kept_indices.empty()) {
            return 0.0f;
        }
        if (kept_indices.size() == n) {
            return 1.0f;
        }
        last_k = -1;
        for (int32_t i = static_cast<int32_t>(n) - 1; i >= 0; --i) {
            next_kept[static_cast<size_t>(i)] = last_k;
            if (keep_mask[static_cast<size_t>(i)]) {
                last_k = i;
            }
        }

        // Select up to 256 deduplicated kept prototypes:
        //   - all kept pools if kept <= 256
        //   - otherwise top-64 highest-importance kept pools + up to 192 evenly-strided kept pools
        proto_ids.clear();
        if (kept_indices.size() <= 256u) {
            proto_ids = kept_indices;
        } else {
            proto_ids.reserve(256u);
            auto try_add_proto = [&](uint32_t idx) {
                if (!proto_seen[idx]) {
                    proto_seen[idx] = 1u;
                    proto_ids.push_back(idx);
                }
            };
            // Top-64 highest-importance optional kept pools
            size_t top_added = 0;
            for (uint32_t idx : optional_order) {
                if (keep_mask[idx]) {
                    try_add_proto(idx);
                    if (++top_added >= 64u) break;
                }
            }
            // Up to 192 evenly-strided kept pools across the full context span
            const size_t n_stride = 256u - proto_ids.size();
            const double step = static_cast<double>(kept_indices.size()) / static_cast<double>(n_stride);
            for (size_t k = 0; k < n_stride; ++k) {
                const uint32_t idx = kept_indices[std::min(kept_indices.size() - 1u, static_cast<size_t>(k * step))];
                try_add_proto(idx);
            }
            for (uint32_t idx : proto_ids) {
                proto_seen[idx] = 0u;
            }
        }

        const size_t n_protos = proto_ids.size();
        proto_keys.resize(n_protos * dim);
        for (size_t k = 0; k < n_protos; ++k) {
            const float * src = unit_keys.data() + static_cast<size_t>(proto_ids[k]) * dim;
            std::copy(src, src + dim, proto_keys.data() + k * dim);
        }

        double weighted_cos = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            if (keep_mask[i]) {
                weighted_cos += static_cast<double>(salient_weights[i]);
            } else {
                const float * ui = unit_keys.data() + static_cast<size_t>(i) * dim;
                float best_cos = 0.0f;
                auto bit = kept_bucket_rep.find(coarse_keys[i]);
                if (bit != kept_bucket_rep.end()) {
                    const float c = dot_unit_ptr(ui, unit_keys.data() + static_cast<size_t>(bit->second) * dim, dim);
                    if (c > best_cos) best_cos = c;
                }
                if (best_cos < 0.9999f && prev_kept[i] >= 0) {
                    const float c = dot_unit_ptr(ui, unit_keys.data() + static_cast<size_t>(prev_kept[i]) * dim, dim);
                    if (c > best_cos) best_cos = c;
                }
                if (best_cos < 0.9999f && next_kept[i] >= 0) {
                    const float c = dot_unit_ptr(ui, unit_keys.data() + static_cast<size_t>(next_kept[i]) * dim, dim);
                    if (c > best_cos) best_cos = c;
                }
                if (best_cos < 0.9999f) {
                    for (size_t k = 0; k < n_protos; ++k) {
                        const float c = dot_unit_ptr(ui, proto_keys.data() + k * dim, dim);
                        if (c > best_cos) {
                            best_cos = c;
                            if (best_cos >= 0.9999f) break;
                        }
                    }
                }
                weighted_cos += static_cast<double>(salient_weights[i]) * static_cast<double>(best_cos);
            }
        }
        return static_cast<float>(std::clamp(weighted_cos / total_salient_weight, 0.0, 1.0));
    };

    // 3. Select target keep ratio & enforce RULER drift guard (auto-widen if cosine < min_recon_cosine)
    float cur_ratio     = std::clamp(std::isfinite(cfg.keep_ratio) ? cfg.keep_ratio : 0.35f, 0.05f, 1.0f);
    const float min_cos = std::clamp(std::isfinite(cfg.min_recon_cosine) ? cfg.min_recon_cosine : 0.85f, 0.0f, 1.0f);
    const float step    = std::clamp(std::isfinite(cfg.widen_step) ? cfg.widen_step : 0.10f, 0.01f, 0.50f);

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
    res.kept_pool_ids.reserve(n);
    res.pruned_pool_ids.reserve(n);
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
