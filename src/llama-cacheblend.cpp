#include "llama-cacheblend.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace {

constexpr float kMinBlendRatio = 0.01f;
constexpr float kMaxBlendRatio = 1.00f;

float sanitize_blend_ratio(float r) {
    if (!std::isfinite(r)) {
        return 0.15f;
    }
    return std::clamp(r, kMinBlendRatio, kMaxBlendRatio);
}

uint64_t fnv1a_cid_hash(const std::string & s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

// Compute a deterministic HKV divergence score for token `local_idx` inside a chunk
// when explicit layer-1 HKV divergence scores are not provided by the caller.
// Tokens near stitched boundaries and structurally distinct tokens carry higher cross-chunk drift.
inline float fallback_token_divergence(
        const llama_cacheblend_chunk_input & ch,
        uint32_t                                  local_idx,
        uint32_t                                  token_offset,
        uint32_t                                  n_tok,
        float                                     delta_scale,
        uint64_t                                  cid_hash) {
    const float boundary_dist  = static_cast<float>(std::min(local_idx, n_tok > 0 ? (n_tok - 1u - local_idx) : 0u));
    const float boundary_boost = 1.0f / (1.0f + 0.15f * boundary_dist);

    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(local_idx) * 0x9e3779b97f4a7c15ULL);
    const size_t src_idx = static_cast<size_t>(token_offset) + local_idx;
    if (src_idx < ch.tokens.size()) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(ch.tokens[src_idx])) * 0xbf58476d1ce4e5b9ULL;
    } else {
        h ^= cid_hash;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    const float jitter = static_cast<float>(h & 0xFFFFu) * (1.0f / 65535.0f);

    return delta_scale * (0.65f * boundary_boost + 0.35f * jitter);
}

// Resolve per-token divergence score from explicit per-token, per-pool, or deterministic fallback.
inline float resolve_token_divergence(
        const llama_cacheblend_chunk_input & ch,
        uint32_t                                  local_idx,
        uint32_t                                  token_offset,
        uint32_t                                  orig_n_tok,
        uint32_t                                  n_tok,
        uint32_t                                  kpool_size,
        float                                     delta_scale,
        uint64_t                                  cid_hash) {
    if (!ch.hkv_divergence_scores.empty()) {
        const size_t src_idx = static_cast<size_t>(token_offset) + local_idx;
        if (ch.hkv_divergence_scores.size() == orig_n_tok && src_idx < ch.hkv_divergence_scores.size()) {
            const float v = ch.hkv_divergence_scores[src_idx];
            return std::isfinite(v) ? v : 0.0f;
        }
        if (ch.hkv_divergence_scores.size() == n_tok) {
            const float v = ch.hkv_divergence_scores[local_idx];
            return std::isfinite(v) ? v : 0.0f;
        }
        const uint32_t eff_kp = std::max<uint32_t>(1, kpool_size);
        const size_t pool_rel = std::min(ch.hkv_divergence_scores.size() - 1u, static_cast<size_t>(src_idx / eff_kp));
        const float v = ch.hkv_divergence_scores[pool_rel];
        return std::isfinite(v) ? v : 0.0f;
    }
    return fallback_token_divergence(ch, local_idx, token_offset, n_tok, delta_scale, cid_hash);
}

// Compute how many redundant leading __deltanet_primer_64__ tokens should be stripped from chunk `ci > 0`.
uint32_t compute_primer_strip_len(
        const llama_cacheblend_chunk_input & ch0,
        const llama_cacheblend_chunk_input & ch,
        uint32_t                                  orig_n_tok,
        uint32_t                                  kpool_size) {
    if (orig_n_tok <= 1u) {
        return 0u;
    }
    if (ch.leading_primer_tokens > 0u) {
        return std::min<uint32_t>(ch.leading_primer_tokens, orig_n_tok - 1u);
    }
    if (!llama_cacheblend_is_primer_span(ch.label)) {
        return 0u;
    }
    const uint32_t max_primer = std::max<uint32_t>(256u, std::max<uint32_t>(1u, kpool_size) * 2u);
    if (!ch0.tokens.empty() && !ch.tokens.empty()) {
        const size_t limit = std::min<size_t>({
            static_cast<size_t>(max_primer),
            ch0.tokens.size(),
            ch.tokens.size() > 1u ? (ch.tokens.size() - 1u) : 0u,
            static_cast<size_t>(orig_n_tok - 1u),
        });
        size_t cpl = 0;
        while (cpl < limit && ch0.tokens[cpl] == ch.tokens[cpl]) {
            ++cpl;
        }
        if (cpl >= 16u) {
            return static_cast<uint32_t>(cpl);
        }
    }
    if (ch0.leading_primer_tokens > 0u && ch0.leading_primer_tokens < orig_n_tok) {
        return ch0.leading_primer_tokens;
    }
    return 0u;
}

} // namespace

bool llama_cacheblend_is_primer_span(const std::string & path) {
    return path == "__deltanet_primer_64__";
}

bool llama_cacheblend_build_plan(
        const std::vector<llama_cacheblend_chunk_input> & chunks,
        const llama_cacheblend_config &                   cfg,
        llama_cacheblend_plan &                           out_plan,
        std::string &                                          err) {
    out_plan = llama_cacheblend_plan{};

    if (chunks.empty()) {
        err = "cacheblend: chunks list must be non-empty";
        return false;
    }
    const uint32_t max_chunks = std::max<uint32_t>(1, cfg.max_chunks);
    if (chunks.size() > max_chunks) {
        err = "cacheblend: chunk count exceeds hard limit (" + std::to_string(max_chunks) + ")";
        return false;
    }

    const float    blend_ratio   = sanitize_blend_ratio(cfg.blend_ratio);
    const uint32_t max_tokens    = std::max<uint32_t>(1, cfg.max_total_tokens);
    const uint32_t boundary_win  = std::min<uint32_t>(cfg.epic_boundary_window, 64u);
    const float    sink_thresh   = (std::isfinite(cfg.epic_sink_threshold) && cfg.epic_sink_threshold > 0.0f)
            ? cfg.epic_sink_threshold
            : 2.0f;

    out_plan.chunks.reserve(chunks.size());

    struct scored_token {
        uint32_t chunk_idx;
        uint32_t composed_pos;
        float    score;
    };

    std::vector<uint32_t> orig_counts(chunks.size(), 0u);
    std::vector<uint32_t> strip_counts(chunks.size(), 0u);

    uint64_t total_tok_u64 = 0;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const auto & ch = chunks[ci];
        const uint32_t orig_n = ch.n_tokens > 0 ? ch.n_tokens : static_cast<uint32_t>(ch.tokens.size());
        if (orig_n == 0) {
            err = "cacheblend: chunk " + std::to_string(ci) + " has zero tokens";
            return false;
        }
        const uint32_t strip_n = (ci > 0)
                ? compute_primer_strip_len(chunks[0], ch, orig_n, cfg.kpool_size)
                : 0u;
        const uint32_t n_tok = orig_n - strip_n;
        if (n_tok > max_tokens || total_tok_u64 > static_cast<uint64_t>(max_tokens) - n_tok) {
            err = "cacheblend: composed token count exceeds hard limit (" + std::to_string(max_tokens) + ")";
            return false;
        }
        orig_counts[ci]  = orig_n;
        strip_counts[ci] = strip_n;
        total_tok_u64 += n_tok;
    }

    const uint32_t total_tokens = static_cast<uint32_t>(total_tok_u64);
    std::vector<scored_token> candidates;
    candidates.reserve(total_tokens);

    uint32_t cur_pos = 0;
    bool prefix_intact = true;
    uint32_t deltanet_prefix_reuse = 0;
    uint32_t total_primer_stripped = 0;

    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const auto & ch = chunks[ci];
        const uint32_t orig_n  = orig_counts[ci];
        const uint32_t strip_n = strip_counts[ci];
        const uint32_t n_tok   = orig_n - strip_n;
        total_primer_stripped += strip_n;

        llama_cacheblend_chunk_plan cp;
        cp.context_id             = ch.context_id;
        cp.label                  = ch.label.empty() ? ch.context_id : ch.label;
        cp.old_start_pos          = ch.old_start_pos + strip_n;
        cp.new_start_pos          = cur_pos;
        cp.rope_delta_pos         = static_cast<int64_t>(cp.new_start_pos) - static_cast<int64_t>(cp.old_start_pos);
        cp.n_tokens               = n_tok;
        cp.primer_tokens_stripped = strip_n;

        if (prefix_intact && cp.rope_delta_pos == 0 && strip_n == 0) {
            cp.exact_prefix_match = true;
            deltanet_prefix_reuse += n_tok;
        } else {
            cp.exact_prefix_match = false;
            prefix_intact = false;
            if (cfg.is_hybrid_deltanet) {
                out_plan.deltanet_refresh_chunk_indices.push_back(static_cast<uint32_t>(ci));
            }
        }

        // EPIC LegoLink attention-sink suppression:
        // Only chunk 0 retains the true global BOS attention sink; every subsequent stitched
        // chunk (ci > 0) has spurious leading BOS/boundary sink spikes suppressed!
        if (ci > 0 && boundary_win > 0) {
            const uint32_t win = std::min<uint32_t>(boundary_win, n_tok);
            if (!ch.boundary_attn_norms.empty()) {
                // Compute baseline median/mean norm from non-initial entries (or 1.0 fallback)
                double base_sum = 0.0;
                size_t base_cnt = 0;
                for (size_t j = 1; j < ch.boundary_attn_norms.size(); ++j) {
                    if (std::isfinite(ch.boundary_attn_norms[j]) && ch.boundary_attn_norms[j] > 0.0f) {
                        base_sum += static_cast<double>(ch.boundary_attn_norms[j]);
                        ++base_cnt;
                    }
                }
                const float baseline = (base_cnt > 0)
                        ? static_cast<float>(base_sum / static_cast<double>(base_cnt))
                        : 1.0f;
                const uint32_t check_n = std::min<uint32_t>(win, static_cast<uint32_t>(ch.boundary_attn_norms.size()));
                for (uint32_t j = 0; j < check_n; ++j) {
                    const float norm_val = ch.boundary_attn_norms[j];
                    if (std::isfinite(norm_val) && norm_val >= baseline * sink_thresh) {
                        cp.epic_suppressed_positions.push_back(cur_pos + j);
                    }
                }
                // Always suppress the leading boundary anchor token at position 0 of a stitched
                // chunk if its norm was not explicitly below baseline.
                if (cp.epic_suppressed_positions.empty() && ch.boundary_attn_norms[0] >= baseline) {
                    cp.epic_suppressed_positions.push_back(cur_pos);
                }
            } else {
                // Default EPIC LegoLink rule: suppress the leading sink anchor(s) of each stitched chunk
                const uint32_t n_sink = std::min<uint32_t>(2u, win);
                for (uint32_t j = 0; j < n_sink; ++j) {
                    cp.epic_suppressed_positions.push_back(cur_pos + j);
                }
            }
            out_plan.epic_sinks_suppressed += static_cast<uint32_t>(cp.epic_suppressed_positions.size());
        }

        // Collect HKV-divergence recompute candidates for non-prefix chunks (or all chunks when
        // cross-chunk attention shifts even for later tokens). Prefix-exact chunk 0 does not need
        // cross-chunk recomputation unless it is the only chunk with explicit divergence.
        if (!cp.exact_prefix_match) {
            const float delta_scale = (cp.rope_delta_pos != 0)
                    ? (1.0f + 0.10f * std::log1p(static_cast<float>(std::llabs(cp.rope_delta_pos))))
                    : 0.25f;
            const uint64_t cid_hash = ch.tokens.empty() ? fnv1a_cid_hash(ch.context_id) : 0ULL;
            for (uint32_t j = 0; j < n_tok; ++j) {
                const float div = resolve_token_divergence(ch, j, strip_n, orig_n, n_tok, cfg.kpool_size, delta_scale, cid_hash);
                candidates.push_back({ static_cast<uint32_t>(ci), cur_pos + j, div });
            }
        }

        cur_pos += n_tok;
        out_plan.chunks.push_back(std::move(cp));
    }

    out_plan.total_tokens                 = total_tokens;
    out_plan.chunks_stitched              = static_cast<uint32_t>(chunks.size());
    out_plan.primer_tokens_stripped       = total_primer_stripped;
    out_plan.deltanet_prefix_reuse_tokens = deltanet_prefix_reuse;
    out_plan.deltanet_tail_tokens         = cfg.is_hybrid_deltanet
            ? (total_tokens > deltanet_prefix_reuse ? (total_tokens - deltanet_prefix_reuse) : 0u)
            : 0u;
    out_plan.deltanet_chunkwise_refresh   = cfg.is_hybrid_deltanet && (out_plan.deltanet_tail_tokens > 0);

    // Select top `blend_ratio` highest HKV-divergence tokens across all stitched non-prefix chunks
    uint32_t n_select = 0;
    if (!candidates.empty()) {
        const size_t target = std::max<size_t>(
                1u,
                static_cast<size_t>(std::llround(static_cast<double>(total_tokens) * static_cast<double>(blend_ratio))));
        n_select = static_cast<uint32_t>(std::min(target, candidates.size()));

        if (n_select < candidates.size()) {
            std::nth_element(
                    candidates.begin(),
                    candidates.begin() + static_cast<std::ptrdiff_t>(n_select),
                    candidates.end(),
                    [](const scored_token & a, const scored_token & b) {
                        if (a.score != b.score) return a.score > b.score;
                        return a.composed_pos < b.composed_pos;
                    });
        }
        std::vector<uint32_t> chunk_counts(out_plan.chunks.size(), 0u);
        for (uint32_t i = 0; i < n_select; ++i) {
            ++chunk_counts[candidates[i].chunk_idx];
        }
        for (size_t ci = 0; ci < out_plan.chunks.size(); ++ci) {
            if (chunk_counts[ci] > 0) {
                out_plan.chunks[ci].recompute_positions.reserve(chunk_counts[ci]);
            }
        }
        for (uint32_t i = 0; i < n_select; ++i) {
            out_plan.chunks[candidates[i].chunk_idx].recompute_positions.push_back(candidates[i].composed_pos);
        }
        for (auto & cp : out_plan.chunks) {
            std::sort(cp.recompute_positions.begin(), cp.recompute_positions.end());
            if (cfg.is_hybrid_deltanet && !cp.exact_prefix_match) {
                const uint32_t rec_n = static_cast<uint32_t>(cp.recompute_positions.size());
                cp.deltanet_only_refresh_tokens = (cp.n_tokens > rec_n) ? (cp.n_tokens - rec_n) : 0u;
            }
        }
    }

    out_plan.recompute_tokens = n_select;
    out_plan.recompute_ratio  = total_tokens > 0
            ? static_cast<float>(n_select) / static_cast<float>(total_tokens)
            : 0.0f;
    out_plan.deltanet_only_refresh_tokens = (cfg.is_hybrid_deltanet && out_plan.deltanet_tail_tokens > n_select)
            ? (out_plan.deltanet_tail_tokens - n_select)
            : 0u;

    // Analytical TTFT speedup vs full quadratic prefill:
    //   Full prefill work = 1.0
    //   CacheBlend work   = recompute_ratio + RoPE/gather overhead (0.015)
    //                       + O(N) DeltaNet-only linear chunkwise state refresh (0.035 * deltanet_only_frac)
    if (out_plan.recompute_tokens == 0 && out_plan.deltanet_tail_tokens == 0) {
        out_plan.estimated_ttft_speedup = 20.0;
    } else {
        const double dn_only_frac = total_tokens > 0
                ? static_cast<double>(out_plan.deltanet_only_refresh_tokens) / static_cast<double>(total_tokens)
                : 0.0;
        const double rope_overhead = 0.015;
        const double deltanet_linear_overhead = cfg.is_hybrid_deltanet ? (0.035 * dn_only_frac) : 0.0;
        const double eff_work = std::min(1.0, static_cast<double>(out_plan.recompute_ratio) + rope_overhead + deltanet_linear_overhead);
        out_plan.estimated_ttft_speedup = (eff_work > 1e-6) ? std::min(20.0, 1.0 / eff_work) : 20.0;
    }

    return true;
}

bool llama_cacheblend_compose(
        const std::vector<llama_cacheblend_chunk_input> & chunks,
        const llama_cacheblend_config &                   cfg,
        llama_cacheblend_compose_result &                 out_res,
        std::string &                                          err) {
    out_res = llama_cacheblend_compose_result{};
    if (!llama_cacheblend_build_plan(chunks, cfg, out_res.plan, err)) {
        return false;
    }

    const uint32_t total = out_res.plan.total_tokens;
    out_res.composed_tokens.reserve(total);
    out_res.epic_sink_mask.assign(total, 0u);
    out_res.recompute_mask.assign(total, 0u);

    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const auto & ch = chunks[ci];
        const auto & cp = out_res.plan.chunks[ci];
        const size_t strip_off = std::min<size_t>(cp.primer_tokens_stripped, ch.tokens.size());
        const size_t avail     = ch.tokens.size() - strip_off;
        if (avail == cp.n_tokens) {
            out_res.composed_tokens.insert(
                    out_res.composed_tokens.end(),
                    ch.tokens.begin() + static_cast<std::ptrdiff_t>(strip_off),
                    ch.tokens.end());
        } else if (avail > 0) {
            const size_t copy_n = std::min<size_t>(avail, cp.n_tokens);
            out_res.composed_tokens.insert(
                    out_res.composed_tokens.end(),
                    ch.tokens.begin() + static_cast<std::ptrdiff_t>(strip_off),
                    ch.tokens.begin() + static_cast<std::ptrdiff_t>(strip_off + copy_n));
            if (copy_n < cp.n_tokens) {
                out_res.composed_tokens.insert(out_res.composed_tokens.end(), cp.n_tokens - copy_n, 0);
            }
        } else {
            out_res.composed_tokens.insert(out_res.composed_tokens.end(), cp.n_tokens, 0);
        }

        for (uint32_t p : cp.epic_suppressed_positions) {
            if (p < total) {
                out_res.epic_sink_mask[p] = 1u;
            }
        }
        for (uint32_t p : cp.recompute_positions) {
            if (p < total) {
                out_res.recompute_mask[p] = 1u;
            }
        }
    }

    return true;
}

void llama_cacheblend_apply_rope_delta_batch(
        float * const * k_vecs,
        size_t          n_vecs,
        uint32_t        n_heads,
        uint32_t        head_dim,
        int64_t         delta_pos,
        float           rope_freq_base) {
    if (!k_vecs || n_vecs == 0 || n_heads == 0 || head_dim < 2 || delta_pos == 0) {
        return;
    }
    const double base = (std::isfinite(rope_freq_base) && rope_freq_base > 1.0f)
            ? static_cast<double>(rope_freq_base)
            : 10000.0;
    const uint32_t half_dim = head_dim / 2u;
    const double   dp       = static_cast<double>(delta_pos);
    const double   inv_step = std::pow(base, -2.0 / static_cast<double>(head_dim));

    constexpr uint32_t kStackHalf = 256u;
    float cos_stack[kStackHalf];
    float sin_stack[kStackHalf];
    std::vector<float> cos_heap;
    std::vector<float> sin_heap;
    float * cos_tab = cos_stack;
    float * sin_tab = sin_stack;
    if (half_dim > kStackHalf) {
        cos_heap.resize(half_dim);
        sin_heap.resize(half_dim);
        cos_tab = cos_heap.data();
        sin_tab = sin_heap.data();
    }

    double inv_freq = 1.0;
    for (uint32_t i = 0; i < half_dim; ++i) {
        const double theta = dp * inv_freq;
        cos_tab[i] = static_cast<float>(std::cos(theta));
        sin_tab[i] = static_cast<float>(std::sin(theta));
        inv_freq *= inv_step;
    }

    for (size_t v = 0; v < n_vecs; ++v) {
        float * k_vec = k_vecs[v];
        if (!k_vec) continue;
        for (uint32_t h = 0; h < n_heads; ++h) {
            float * hk = k_vec + static_cast<size_t>(h) * head_dim;
            for (uint32_t i = 0; i < half_dim; ++i) {
                const float x0 = hk[2u * i];
                const float x1 = hk[2u * i + 1u];
                const float c  = cos_tab[i];
                const float s  = sin_tab[i];
                hk[2u * i]      = x0 * c - x1 * s;
                hk[2u * i + 1u] = x0 * s + x1 * c;
            }
        }
    }
}

void llama_cacheblend_apply_rope_delta(
        float *  k_vec,
        uint32_t n_heads,
        uint32_t head_dim,
        int64_t  delta_pos,
        float    rope_freq_base) {
    if (!k_vec || n_heads == 0 || head_dim < 2 || delta_pos == 0) {
        return;
    }
    float * ptrs[1] = { k_vec };
    llama_cacheblend_apply_rope_delta_batch(ptrs, 1u, n_heads, head_dim, delta_pos, rope_freq_base);
}

void llama_cacheblend_suppress_epic_sinks(
        float *                      rows,
        uint32_t                     n_tokens,
        uint32_t                     stride,
        const std::vector<uint8_t> & epic_sink_mask,
        float                        damping) {
    if (!rows || n_tokens == 0 || stride == 0 || epic_sink_mask.empty()) {
        return;
    }
    const float scale = std::isfinite(damping) ? std::clamp(damping, 0.0f, 1.0f) : 0.05f;
    const uint32_t limit = std::min<uint32_t>(n_tokens, static_cast<uint32_t>(epic_sink_mask.size()));
    for (uint32_t t = 0; t < limit; ++t) {
        if (epic_sink_mask[t] != 0u) {
            float * row = rows + static_cast<size_t>(t) * stride;
            for (uint32_t j = 0; j < stride; ++j) {
                row[j] *= scale;
            }
        }
    }
}
