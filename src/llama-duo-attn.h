#pragma once

// DuoAttention (Xiao et al. / NVIDIA): training-free head-type bifurcation into
//   - Retrieval heads: retain full causal KV cache across the entire context.
//   - Streaming heads: retain only attention sinks [0, n_sink) and a local sliding
//     window [pos - n_window, pos], evicting middle tokens for 50-70%+ KV reduction.
//
// Header-only engine providing:
//   - llama_duo_attn_profile: per-layer, per-KV-head retrieval scores alpha[l][h] in [0, 1]
//   - llama_duo_attn_calibrate_heads: passkey / long-distance attention-mass recall scoring
//   - llama_duo_attn_build_mask: per-head additive causal mask [n_kv, n_q, n_head_kv]
//   - llama_duo_attn_evict_indices: streaming KV retention index set
//   - llama_duo_attn_kv_budget_ratio / stats: exact KV memory & bandwidth savings
//   - llama_duo_attn_save_json / load_json: zero-dependency JSON persistence

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct llama_duo_attn_profile {
    int32_t n_layer   = 0;
    int32_t n_head_kv = 0;
    int32_t n_sink    = 64;
    int32_t n_window  = 256;
    float   tau       = 0.5f;

    // Per-layer, per-KV-head retrieval score alpha[layer][kv_head] in [0, 1].
    // Heads with alpha[layer][kv_head] >= tau are Retrieval (full KV);
    // heads with alpha[layer][kv_head] <  tau are Streaming (sink + local window).
    std::vector<std::vector<float>> alpha;

    bool is_retrieval(int32_t layer, int32_t kv_head) const {
        if (layer < 0 || layer >= n_layer || kv_head < 0 || kv_head >= n_head_kv) {
            throw std::out_of_range("llama_duo_attn_profile::is_retrieval: index out of range");
        }
        return alpha[(size_t) layer][(size_t) kv_head] >= tau;
    }

    bool is_streaming(int32_t layer, int32_t kv_head) const {
        return !is_retrieval(layer, kv_head);
    }

    int32_t total_kv_heads() const {
        return n_layer * n_head_kv;
    }

    int32_t count_retrieval_heads() const {
        int32_t n = 0;
        for (int32_t l = 0; l < n_layer; ++l) {
            for (int32_t h = 0; h < n_head_kv; ++h) {
                if (alpha[(size_t) l][(size_t) h] >= tau) {
                    ++n;
                }
            }
        }
        return n;
    }

    int32_t count_streaming_heads() const {
        return total_kv_heads() - count_retrieval_heads();
    }
};

struct llama_duo_attn_kv_stats {
    int64_t tokens_full   = 0;
    int64_t tokens_duo    = 0;
    int32_t n_retrieval   = 0;
    int32_t n_streaming   = 0;
    float   budget_ratio  = 1.0f; // tokens_duo / tokens_full in (0, 1]
    float   savings_ratio = 0.0f; // 1.0f - budget_ratio in [0, 1)
};

// Calibrate per-layer, per-KV-head retrieval scores alpha[l][h] in [0, 1] from attention
// weight maps `attn_weights` of shape [n_layer, n_head_kv, n_q, n_kv] (row-major float).
// For each query q at absolute position q_pos = base_pos + q (default base_pos = n_kv - n_q),
// computes the fraction of causal attention mass placed in the non-streaming middle region
// [n_sink, q_pos - n_window). Retrieval heads attend strongly to distant passkey/middle tokens
// (high alpha >= tau); streaming heads concentrate attention in [0, n_sink) U [q_pos - n_window, q_pos]
// (low alpha < tau).
inline llama_duo_attn_profile llama_duo_attn_calibrate_heads(
        const float * attn_weights,
        int32_t n_layer,
        int32_t n_head_kv,
        int32_t n_q,
        int32_t n_kv,
        int32_t n_sink     = 64,
        int32_t n_window   = 256,
        float   tau        = 0.5f,
        int32_t pos_offset = -1) {
    if (!attn_weights || n_layer <= 0 || n_head_kv <= 0 || n_q <= 0 || n_kv <= 0) {
        throw std::invalid_argument("llama_duo_attn_calibrate_heads: invalid shape or null input");
    }
    if (n_sink < 0 || n_window < 0) {
        throw std::invalid_argument("llama_duo_attn_calibrate_heads: negative n_sink or n_window");
    }

    const int32_t base_pos = (pos_offset >= 0) ? pos_offset : std::max<int32_t>(0, n_kv - n_q);

    llama_duo_attn_profile prof;
    prof.n_layer   = n_layer;
    prof.n_head_kv = n_head_kv;
    prof.n_sink    = n_sink;
    prof.n_window  = n_window;
    prof.tau       = tau;
    prof.alpha.assign((size_t) n_layer, std::vector<float>((size_t) n_head_kv, 0.0f));

    for (int32_t l = 0; l < n_layer; ++l) {
        for (int32_t h = 0; h < n_head_kv; ++h) {
            double recall_sum = 0.0;
            int32_t n_valid   = 0;

            for (int32_t q = 0; q < n_q; ++q) {
                const int32_t q_pos   = base_pos + q;
                const int32_t k_limit = std::min<int32_t>(n_kv - 1, q_pos);
                const int32_t mid_beg = n_sink;
                const int32_t mid_end = std::min<int32_t>(k_limit + 1, q_pos - n_window);

                if (mid_beg >= mid_end) {
                    continue;
                }

                const size_t row_off = ((((size_t) l * (size_t) n_head_kv + (size_t) h) * (size_t) n_q) + (size_t) q) * (size_t) n_kv;
                const float * row = attn_weights + row_off;

                double total_mass = 0.0;
                double mid_mass   = 0.0;
                for (int32_t k = 0; k <= k_limit; ++k) {
                    const double w = row[k] > 0.0f ? (double) row[k] : 0.0;
                    total_mass += w;
                    if (k >= mid_beg && k < mid_end) {
                        mid_mass += w;
                    }
                }
                if (total_mass > 1e-12) {
                    recall_sum += mid_mass / total_mass;
                    ++n_valid;
                }
            }

            float score = (n_valid > 0) ? (float) (recall_sum / (double) n_valid) : 0.0f;
            score = std::max(0.0f, std::min(1.0f, score));
            prof.alpha[(size_t) l][(size_t) h] = score;
        }
    }

    return prof;
}

// Build per-head additive causal attention mask of shape [n_kv, n_q, n_head_kv]
// (ggml layout: key index k fastest, element (k, q, h) at ((h * n_q + q) * n_kv + k)).
//   - Causal: k > pos -> -INFINITY.
//   - Retrieval head (alpha >= tau): 0.0f for all k <= pos.
//   - Streaming head (alpha <  tau): 0.0f for k in [0, n_sink) U [pos - n_window, pos],
//     -INFINITY elsewhere.
inline std::vector<float> llama_duo_attn_build_mask(
        const llama_duo_attn_profile & profile,
        int32_t layer,
        int32_t n_q,
        int32_t n_kv,
        int32_t pos_offset = -1) {
    if (layer < 0 || layer >= profile.n_layer) {
        throw std::out_of_range("llama_duo_attn_build_mask: layer out of range");
    }
    if (n_q <= 0 || n_kv <= 0 || profile.n_head_kv <= 0) {
        throw std::invalid_argument("llama_duo_attn_build_mask: invalid dimensions");
    }

    const int32_t base_pos = (pos_offset >= 0) ? pos_offset : std::max<int32_t>(0, n_kv - n_q);
    const float neg_inf    = -std::numeric_limits<float>::infinity();

    std::vector<float> mask((size_t) profile.n_head_kv * (size_t) n_q * (size_t) n_kv, neg_inf);

    for (int32_t h = 0; h < profile.n_head_kv; ++h) {
        const bool retrieval = profile.is_retrieval(layer, h);
        for (int32_t q = 0; q < n_q; ++q) {
            const int32_t pos = base_pos + q;
            const int32_t k_max = std::min<int32_t>(n_kv - 1, pos);
            float * dst = mask.data() + ((size_t) h * (size_t) n_q + (size_t) q) * (size_t) n_kv;

            if (retrieval) {
                for (int32_t k = 0; k <= k_max; ++k) {
                    dst[k] = 0.0f;
                }
            } else {
                const int32_t win_start = pos - profile.n_window;
                for (int32_t k = 0; k <= k_max; ++k) {
                    if (k < profile.n_sink || k >= win_start) {
                        dst[k] = 0.0f;
                    }
                }
            }
        }
    }

    return mask;
}

// Compute the exact sorted list of retained KV token positions for a single (layer, kv_head)
// at context length `seq_len`. Retrieval heads retain all [0, seq_len); streaming heads
// retain [0, n_sink) U [seq_len - n_window, seq_len).
inline std::vector<int32_t> llama_duo_attn_evict_indices(
        const llama_duo_attn_profile & profile,
        int32_t layer,
        int32_t kv_head,
        int32_t seq_len) {
    if (seq_len <= 0) {
        return {};
    }
    const bool retrieval = profile.is_retrieval(layer, kv_head);
    const int32_t cap = profile.n_sink + profile.n_window;
    if (retrieval || seq_len <= cap) {
        std::vector<int32_t> idx((size_t) seq_len);
        for (int32_t i = 0; i < seq_len; ++i) {
            idx[(size_t) i] = i;
        }
        return idx;
    }

    std::vector<int32_t> idx;
    idx.reserve((size_t) cap);
    const int32_t sink_end = std::min<int32_t>(seq_len, profile.n_sink);
    for (int32_t i = 0; i < sink_end; ++i) {
        idx.push_back(i);
    }
    const int32_t win_beg = std::max<int32_t>(sink_end, seq_len - profile.n_window);
    for (int32_t i = win_beg; i < seq_len; ++i) {
        idx.push_back(i);
    }
    return idx;
}

// Compute exact KV cache memory & bandwidth budget statistics at sequence length `seq_len`.
inline llama_duo_attn_kv_stats llama_duo_attn_kv_budget_stats(
        const llama_duo_attn_profile & profile,
        int32_t seq_len) {
    llama_duo_attn_kv_stats st;
    if (seq_len <= 0 || profile.n_layer <= 0 || profile.n_head_kv <= 0) {
        return st;
    }

    st.n_retrieval = profile.count_retrieval_heads();
    st.n_streaming = profile.count_streaming_heads();

    const int64_t total_heads   = (int64_t) profile.total_kv_heads();
    const int64_t streaming_cap = std::min<int64_t>((int64_t) seq_len, (int64_t) profile.n_sink + (int64_t) profile.n_window);

    st.tokens_full = total_heads * (int64_t) seq_len;
    st.tokens_duo  = (int64_t) st.n_retrieval * (int64_t) seq_len + (int64_t) st.n_streaming * streaming_cap;

    if (st.tokens_full > 0) {
        st.budget_ratio  = (float) ((double) st.tokens_duo / (double) st.tokens_full);
        st.savings_ratio = 1.0f - st.budget_ratio;
    }
    return st;
}

// Report exact retained KV budget ratio (used_kv / full_kv in (0, 1]) at sequence length `seq_len`.
// Exact KV memory & bandwidth reduction is (1.0f - llama_duo_attn_kv_budget_ratio(profile, seq_len)).
inline float llama_duo_attn_kv_budget_ratio(
        const llama_duo_attn_profile & profile,
        int32_t seq_len) {
    return llama_duo_attn_kv_budget_stats(profile, seq_len).budget_ratio;
}

// Save calibrated DuoAttention profile to a JSON file.
inline void llama_duo_attn_save_json(
        const std::string & path,
        const llama_duo_attn_profile & profile) {
    if (profile.n_layer < 0 || profile.n_head_kv < 0 ||
        (int32_t) profile.alpha.size() != profile.n_layer) {
        throw std::invalid_argument("llama_duo_attn_save_json: inconsistent profile dimensions");
    }
    for (int32_t l = 0; l < profile.n_layer; ++l) {
        if ((int32_t) profile.alpha[(size_t) l].size() != profile.n_head_kv) {
            throw std::invalid_argument("llama_duo_attn_save_json: inconsistent head count in alpha");
        }
    }

    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        throw std::runtime_error("llama_duo_attn_save_json: cannot open " + path + " for writing");
    }

    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"n_layer\": %d,\n",   profile.n_layer);
    std::fprintf(f, "  \"n_head_kv\": %d,\n", profile.n_head_kv);
    std::fprintf(f, "  \"n_sink\": %d,\n",    profile.n_sink);
    std::fprintf(f, "  \"n_window\": %d,\n",  profile.n_window);
    std::fprintf(f, "  \"tau\": %.8f,\n",     (double) profile.tau);
    std::fprintf(f, "  \"alpha\": [\n");
    for (int32_t l = 0; l < profile.n_layer; ++l) {
        std::fprintf(f, "    [");
        for (int32_t h = 0; h < profile.n_head_kv; ++h) {
            std::fprintf(f, "%s%.8f", h ? ", " : "", (double) profile.alpha[(size_t) l][(size_t) h]);
        }
        std::fprintf(f, "]%s\n", (l + 1 < profile.n_layer) ? "," : "");
    }
    std::fprintf(f, "  ]\n");
    std::fprintf(f, "}\n");
    std::fclose(f);
}

namespace llama_duo_attn_detail {

inline double parse_json_number_field(const std::string & json, const std::string & key) {
    const std::string needle = "\"" + key + "\"";
    const size_t kpos = json.find(needle);
    if (kpos == std::string::npos) {
        throw std::runtime_error("llama_duo_attn_load_json: missing field " + needle);
    }
    const size_t colon = json.find(':', kpos + needle.size());
    if (colon == std::string::npos) {
        throw std::runtime_error("llama_duo_attn_load_json: malformed field " + needle);
    }
    const char * start = json.c_str() + colon + 1;
    char * end = nullptr;
    const double val = std::strtod(start, &end);
    if (!end || end == start) {
        throw std::runtime_error("llama_duo_attn_load_json: invalid numeric value for " + needle);
    }
    return val;
}

} // namespace llama_duo_attn_detail

// Load a previously saved DuoAttention profile from a JSON file.
inline llama_duo_attn_profile llama_duo_attn_load_json(const std::string & path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("llama_duo_attn_load_json: cannot open " + path);
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string s = ss.str();

    llama_duo_attn_profile prof;
    prof.n_layer   = (int32_t) std::llround(llama_duo_attn_detail::parse_json_number_field(s, "n_layer"));
    prof.n_head_kv = (int32_t) std::llround(llama_duo_attn_detail::parse_json_number_field(s, "n_head_kv"));
    prof.n_sink    = (int32_t) std::llround(llama_duo_attn_detail::parse_json_number_field(s, "n_sink"));
    prof.n_window  = (int32_t) std::llround(llama_duo_attn_detail::parse_json_number_field(s, "n_window"));
    prof.tau       = (float) llama_duo_attn_detail::parse_json_number_field(s, "tau");

    if (prof.n_layer < 0 || prof.n_head_kv < 0 || prof.n_sink < 0 || prof.n_window < 0) {
        throw std::runtime_error("llama_duo_attn_load_json: negative metadata dimension in " + path);
    }

    const size_t apos = s.find("\"alpha\"");
    if (apos == std::string::npos) {
        throw std::runtime_error("llama_duo_attn_load_json: missing \"alpha\" array in " + path);
    }
    const size_t outer_lb = s.find('[', apos);
    if (outer_lb == std::string::npos) {
        throw std::runtime_error("llama_duo_attn_load_json: malformed \"alpha\" array in " + path);
    }

    prof.alpha.clear();
    prof.alpha.reserve((size_t) prof.n_layer);

    size_t pos = outer_lb + 1;
    for (int32_t l = 0; l < prof.n_layer; ++l) {
        const size_t row_lb = s.find('[', pos);
        const size_t row_rb = (row_lb == std::string::npos) ? std::string::npos : s.find(']', row_lb);
        if (row_lb == std::string::npos || row_rb == std::string::npos) {
            throw std::runtime_error("llama_duo_attn_load_json: truncated \"alpha\" row in " + path);
        }

        std::vector<float> row;
        row.reserve((size_t) prof.n_head_kv);
        const std::string inner = s.substr(row_lb + 1, row_rb - row_lb - 1);
        std::stringstream is(inner);
        std::string tok;
        while (std::getline(is, tok, ',')) {
            char * end = nullptr;
            const double v = std::strtod(tok.c_str(), &end);
            if (end && end != tok.c_str()) {
                row.push_back((float) v);
            }
        }
        if ((int32_t) row.size() != prof.n_head_kv) {
            throw std::runtime_error("llama_duo_attn_load_json: row length mismatch in " + path);
        }
        prof.alpha.push_back(std::move(row));
        pos = row_rb + 1;
    }

    return prof;
}
