#include "../include/llama-duo-shadowkv.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Self-contained IEEE-754 FP32 <-> FP16 (round-to-nearest-even, finite overflow clamped to 65504.0).
inline uint16_t fp32_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));

    const uint16_t sign = (uint16_t) ((bits >> 16) & 0x8000U);
    const uint32_t exp  = (bits >> 23) & 0xFFU;
    const uint32_t mant = bits & 0x007FFFFFU;

    if (exp == 255U) {
        if (mant == 0U) {
            return (uint16_t) (sign | 0x7C00U);
        }
        return (uint16_t) (sign | 0x7E00U | (uint16_t) (mant >> 13));
    }

    const int32_t new_exp = (int32_t) exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t) (sign | 0x7BFFU);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return sign;
        }
        const uint32_t full_mant = mant | 0x00800000U;
        const uint32_t shift     = (uint32_t) (14 - new_exp);
        const uint32_t half_lsb  = 1U << (shift - 1U);
        const uint32_t mask      = (1U << shift) - 1U;
        const uint32_t rem       = full_mant & mask;
        uint32_t res             = full_mant >> shift;
        if (rem > half_lsb || (rem == half_lsb && (res & 1U))) {
            ++res;
        }
        return (uint16_t) (sign | (uint16_t) res);
    }

    uint32_t res_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (res_mant & 1U))) {
        ++res_mant;
        if (res_mant == 0x0400U) {
            res_mant = 0;
            if (new_exp + 1 >= 31) {
                return (uint16_t) (sign | 0x7BFFU);
            }
            return (uint16_t) (sign | (uint16_t) ((new_exp + 1) << 10));
        }
    }
    return (uint16_t) (sign | (uint16_t) (new_exp << 10) | (uint16_t) res_mant);
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000U) << 16;
    const uint32_t exp  = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;

    uint32_t bits = 0;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e  = -14;
            while ((m & 0x0400U) == 0U) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            bits = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float dot_f32_fp16(const float * a, const uint16_t * b, int32_t d) {
    float acc = 0.0f;
    for (int32_t i = 0; i < d; ++i) {
        acc += a[i] * fp16_to_fp32(b[i]);
    }
    return acc;
}

inline float dot_f32(const float * a, const float * b, int32_t d) {
    float acc = 0.0f;
    for (int32_t i = 0; i < d; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

inline bool duo_cfg_valid(const llama_duo_attn_config * cfg) {
    if (cfg == nullptr) {
        return false;
    }
    if (cfg->n_layers <= 0 || cfg->n_heads <= 0 || cfg->n_heads_kv <= 0) {
        return false;
    }
    if (cfg->n_heads < cfg->n_heads_kv) {
        return false;
    }
    if (cfg->n_sink < 0 || cfg->n_window < 0) {
        return false;
    }
    if (!std::isfinite(cfg->retrieval_ratio) || cfg->retrieval_ratio < 0.0f || cfg->retrieval_ratio > 1.0f) {
        return false;
    }
    return true;
}

inline bool shadowkv_cfg_valid(const llama_shadowkv_config * cfg) {
    if (cfg == nullptr) {
        return false;
    }
    if (cfg->n_layers <= 0 || cfg->n_heads_kv <= 0 || cfg->head_dim <= 0) {
        return false;
    }
    if (cfg->chunk_size <= 0 || cfg->k_rank < 0 || cfg->top_k_chunks < 0) {
        return false;
    }
    if (cfg->local_window < 0 || cfg->sink_tokens < 0) {
        return false;
    }
    return true;
}

} // namespace

// =================================================================================================
// Part 1: DuoAttention Implementation
// =================================================================================================

struct llama_duo_attn_state {
    llama_duo_attn_config cfg;
    int32_t                    total_kv_heads = 0;
    std::vector<float>         scores;            // [n_layers * n_heads_kv]
    std::vector<double>        outside_mass_sum;  // online calibration numerator
    std::vector<double>        total_mass_sum;    // online calibration denominator
    std::vector<uint8_t>       is_retrieval;      // 1 = retrieval, 0 = streaming

    int32_t flat_index(int32_t layer, int32_t kv_head) const {
        if (layer < 0 || layer >= cfg.n_layers || kv_head < 0 || kv_head >= cfg.n_heads_kv) {
            return -1;
        }
        return layer * cfg.n_heads_kv + kv_head;
    }
};

struct llama_duo_attn_config llama_duo_attn_default_config(void) {
    llama_duo_attn_config cfg;
    cfg.n_layers        = 1;
    cfg.n_heads         = 8;
    cfg.n_heads_kv      = 8;
    cfg.n_sink          = 4;
    cfg.n_window        = 256;
    cfg.retrieval_ratio = 0.25f;
    return cfg;
}

struct llama_duo_attn_state * llama_duo_attn_create(
        const struct llama_duo_attn_config * cfg) {
    if (!duo_cfg_valid(cfg)) {
        return nullptr;
    }
    const int64_t total64 = (int64_t) cfg->n_layers * (int64_t) cfg->n_heads_kv;
    if (total64 <= 0 || total64 > (int64_t) std::numeric_limits<int32_t>::max()) {
        return nullptr;
    }

    auto * st = new (std::nothrow) llama_duo_attn_state();
    if (st == nullptr) {
        return nullptr;
    }
    try {
        st->cfg            = *cfg;
        st->total_kv_heads = (int32_t) total64;
        st->scores.assign((size_t) st->total_kv_heads, 0.0f);
        st->outside_mass_sum.assign((size_t) st->total_kv_heads, 0.0);
        st->total_mass_sum.assign((size_t) st->total_kv_heads, 0.0);
        st->is_retrieval.assign((size_t) st->total_kv_heads, 0U);
        llama_duo_attn_reclassify(st);
    } catch (...) {
        delete st;
        return nullptr;
    }

    return st;
}

void llama_duo_attn_free(struct llama_duo_attn_state * state) {
    delete state;
}

bool llama_duo_attn_reclassify(struct llama_duo_attn_state * state) {
    if (state == nullptr || state->total_kv_heads <= 0) {
        return false;
    }

    const int32_t total = state->total_kv_heads;
    int32_t target_retrieval = 0;
    if (state->cfg.retrieval_ratio <= 0.0f) {
        target_retrieval = 0;
    } else if (state->cfg.retrieval_ratio >= 1.0f) {
        target_retrieval = total;
    } else {
        target_retrieval = (int32_t) std::llround((double) state->cfg.retrieval_ratio * (double) total);
        target_retrieval = std::max<int32_t>(0, std::min<int32_t>(total, target_retrieval));
    }

    std::vector<int32_t> order((size_t) total);
    for (int32_t i = 0; i < total; ++i) {
        order[(size_t) i] = i;
    }

    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const float sa = state->scores[(size_t) a];
        const float sb = state->scores[(size_t) b];
        if (sa != sb) {
            return sa > sb;
        }
        return a < b;
    });

    std::fill(state->is_retrieval.begin(), state->is_retrieval.end(), 0U);
    for (int32_t k = 0; k < target_retrieval; ++k) {
        state->is_retrieval[(size_t) order[(size_t) k]] = 1U;
    }
    return true;
}

bool llama_duo_attn_set_head_scores(
        struct llama_duo_attn_state * state,
        const float                      * scores,
        int32_t                            n_scores) {
    if (state == nullptr || scores == nullptr || n_scores != state->total_kv_heads) {
        return false;
    }
    for (int32_t i = 0; i < n_scores; ++i) {
        if (!std::isfinite(scores[i])) {
            return false;
        }
    }
    for (int32_t i = 0; i < n_scores; ++i) {
        state->scores[(size_t) i] = scores[i];
    }
    return llama_duo_attn_reclassify(state);
}

bool llama_duo_attn_load_scores_json(
        struct llama_duo_attn_state * state,
        const char                       * json_str) {
    if (state == nullptr || json_str == nullptr) {
        return false;
    }

    const char * p = json_str;
    while (*p != '\0' && std::isspace((unsigned char) *p)) {
        ++p;
    }

    // If JSON object, locate exact `"head_scores"` or `"scores"` member key followed by ':'.
    if (*p == '{') {
        auto find_json_key_value = [](const char * obj, const char * quoted_key) -> const char * {
            const size_t klen = std::strlen(quoted_key);
            const char * q = obj;
            while ((q = std::strstr(q, quoted_key)) != nullptr) {
                // Ensure key sits at a JSON object member boundary (`{` or `,` after skipping whitespace).
                const char * prev = q;
                while (prev > obj && std::isspace((unsigned char) prev[-1])) {
                    --prev;
                }
                if (prev > obj && (prev[-1] == '{' || prev[-1] == ',')) {
                    const char * after = q + klen;
                    while (*after != '\0' && std::isspace((unsigned char) *after)) {
                        ++after;
                    }
                    if (*after == ':') {
                        ++after;
                        while (*after != '\0' && std::isspace((unsigned char) *after)) {
                            ++after;
                        }
                        return after;
                    }
                }
                q += klen;
            }
            return nullptr;
        };

        const char * val = find_json_key_value(p, "\"head_scores\"");
        if (val == nullptr) {
            val = find_json_key_value(p, "\"scores\"");
        }
        if (val == nullptr) {
            return false;
        }
        p = val;
    }

    if (*p != '[') {
        return false;
    }

    std::vector<float> parsed;
    parsed.reserve((size_t) state->total_kv_heads);

    int32_t bracket_depth = 0;
    while (*p != '\0') {
        const unsigned char ch = (unsigned char) *p;
        if (std::isspace(ch) || ch == ',') {
            ++p;
            continue;
        }
        if (ch == '[') {
            ++bracket_depth;
            ++p;
            continue;
        }
        if (ch == ']') {
            --bracket_depth;
            ++p;
            if (bracket_depth <= 0) {
                break;
            }
            continue;
        }
        if (ch == '-' || ch == '+' || ch == '.' || std::isdigit(ch)) {
            char * end_ptr = nullptr;
            const float val = std::strtof(p, &end_ptr);
            if (end_ptr == p || !std::isfinite(val)) {
                return false;
            }
            parsed.push_back(val);
            p = end_ptr;
            continue;
        }
        return false;
    }

    if (bracket_depth != 0 || (int32_t) parsed.size() != state->total_kv_heads) {
        return false;
    }
    return llama_duo_attn_set_head_scores(state, parsed.data(), (int32_t) parsed.size());
}

bool llama_duo_attn_update_head_scores(
        struct llama_duo_attn_state * state,
        int32_t                            layer,
        int32_t                            kv_head,
        const float                      * attn_weights,
        int32_t                            q_pos,
        int32_t                            n_kv) {
    if (state == nullptr || attn_weights == nullptr || q_pos < 0 || n_kv <= 0) {
        return false;
    }
    const int32_t idx = state->flat_index(layer, kv_head);
    if (idx < 0) {
        return false;
    }

    const int32_t causal_end   = std::min<int32_t>(q_pos, n_kv - 1);
    const int32_t window_start = (state->cfg.n_window > 0)
        ? std::max<int32_t>(0, q_pos - state->cfg.n_window + 1)
        : (q_pos + 1);

    // If sink and local window already cover the entire prefix, there is no outside-window region yet.
    if (window_start <= state->cfg.n_sink) {
        return true;
    }

    const int32_t outside_begin = state->cfg.n_sink;
    const int32_t outside_end   = std::min<int32_t>(window_start - 1, causal_end);

    double total_mass   = 0.0;
    double outside_mass = 0.0;
    for (int32_t j = 0; j <= causal_end; ++j) {
        const float w = attn_weights[j];
        if (!std::isfinite(w) || w <= 0.0f) {
            continue;
        }
        total_mass += (double) w;
        if (j >= outside_begin && j <= outside_end) {
            outside_mass += (double) w;
        }
    }

    if (total_mass <= 0.0) {
        return true;
    }

    state->outside_mass_sum[(size_t) idx] += outside_mass;
    state->total_mass_sum[(size_t) idx]   += total_mass;
    state->scores[(size_t) idx] = (float) (
        state->outside_mass_sum[(size_t) idx] / state->total_mass_sum[(size_t) idx]);

    return llama_duo_attn_reclassify(state);
}

bool llama_duo_attn_observe_ratio(
        struct llama_duo_attn_state * state,
        int32_t                            layer,
        int32_t                            kv_head,
        float                              outside_window_ratio) {
    if (state == nullptr || !std::isfinite(outside_window_ratio)) {
        return false;
    }
    const int32_t idx = state->flat_index(layer, kv_head);
    if (idx < 0) {
        return false;
    }
    const double clamped = std::max<double>(0.0, std::min<double>(1.0, (double) outside_window_ratio));
    state->outside_mass_sum[(size_t) idx] += clamped;
    state->total_mass_sum[(size_t) idx]   += 1.0;
    state->scores[(size_t) idx] = (float) (
        state->outside_mass_sum[(size_t) idx] / state->total_mass_sum[(size_t) idx]);
    return llama_duo_attn_reclassify(state);
}

void llama_duo_attn_reset_calibration(struct llama_duo_attn_state * state) {
    if (state == nullptr) {
        return;
    }
    std::fill(state->scores.begin(), state->scores.end(), 0.0f);
    std::fill(state->outside_mass_sum.begin(), state->outside_mass_sum.end(), 0.0);
    std::fill(state->total_mass_sum.begin(), state->total_mass_sum.end(), 0.0);
    llama_duo_attn_reclassify(state);
}

bool llama_duo_attn_is_retrieval(
        const struct llama_duo_attn_state * state,
        int32_t                                  layer,
        int32_t                                  kv_head) {
    if (state == nullptr) {
        return false;
    }
    const int32_t idx = state->flat_index(layer, kv_head);
    if (idx < 0) {
        return false;
    }
    return state->is_retrieval[(size_t) idx] != 0U;
}

float llama_duo_attn_get_score(
        const struct llama_duo_attn_state * state,
        int32_t                                  layer,
        int32_t                                  kv_head) {
    if (state == nullptr) {
        return 0.0f;
    }
    const int32_t idx = state->flat_index(layer, kv_head);
    if (idx < 0) {
        return 0.0f;
    }
    return state->scores[(size_t) idx];
}

int32_t llama_duo_attn_count_retrieval(const struct llama_duo_attn_state * state) {
    if (state == nullptr) {
        return 0;
    }
    int32_t count = 0;
    for (uint8_t flag : state->is_retrieval) {
        count += (flag != 0U) ? 1 : 0;
    }
    return count;
}

int32_t llama_duo_attn_count_streaming(const struct llama_duo_attn_state * state) {
    if (state == nullptr) {
        return 0;
    }
    return state->total_kv_heads - llama_duo_attn_count_retrieval(state);
}

bool llama_duo_attn_build_mask_for_type(
        const struct llama_duo_attn_config * cfg,
        bool                                      is_retrieval,
        int32_t                                   q_pos,
        int32_t                                   n_kv,
        float                                   * mask_out) {
    if (!duo_cfg_valid(cfg) || mask_out == nullptr || q_pos < 0 || n_kv < 0) {
        return false;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int32_t window_start = (cfg->n_window > 0)
        ? std::max<int32_t>(0, q_pos - cfg->n_window + 1)
        : (q_pos + 1);

    for (int32_t j = 0; j < n_kv; ++j) {
        if (j > q_pos) {
            mask_out[j] = neg_inf;
        } else if (is_retrieval) {
            mask_out[j] = 0.0f;
        } else {
            const bool in_sink   = (j < cfg->n_sink);
            const bool in_window = (j >= window_start);
            mask_out[j] = (in_sink || in_window) ? 0.0f : neg_inf;
        }
    }
    return true;
}

bool llama_duo_attn_build_head_mask(
        const struct llama_duo_attn_state * state,
        int32_t                                  layer,
        int32_t                                  kv_head,
        int32_t                                  q_pos,
        int32_t                                  n_kv,
        float                                  * mask_out) {
    if (state == nullptr) {
        return false;
    }
    const int32_t idx = state->flat_index(layer, kv_head);
    if (idx < 0) {
        return false;
    }
    return llama_duo_attn_build_mask_for_type(
        &state->cfg, state->is_retrieval[(size_t) idx] != 0U, q_pos, n_kv, mask_out);
}

int32_t llama_duo_attn_streaming_capacity(const struct llama_duo_attn_config * cfg) {
    if (!duo_cfg_valid(cfg)) {
        return 0;
    }
    return cfg->n_sink + cfg->n_window;
}

int32_t llama_duo_attn_map_logical_to_physical(
        const struct llama_duo_attn_state * state,
        int32_t                                  layer,
        int32_t                                  kv_head,
        int32_t                                  logical_pos,
        int32_t                                  current_seq_len) {
    if (state == nullptr || current_seq_len <= 0 || logical_pos < 0 || logical_pos >= current_seq_len) {
        return -1;
    }
    const int32_t idx = state->flat_index(layer, kv_head);
    if (idx < 0) {
        return -1;
    }

    if (state->is_retrieval[(size_t) idx] != 0U) {
        return logical_pos;
    }

    const int32_t n_sink   = state->cfg.n_sink;
    const int32_t n_window = state->cfg.n_window;
    if (logical_pos < n_sink) {
        return logical_pos;
    }
    if (n_window <= 0) {
        return -1;
    }

    const int32_t q_pos        = current_seq_len - 1;
    const int32_t window_start = std::max<int32_t>(n_sink, q_pos - n_window + 1);
    if (logical_pos < window_start) {
        return -1; // Evicted from compacted streaming KV ring
    }
    return n_sink + ((logical_pos - n_sink) % n_window);
}

bool llama_duo_attn_streaming_physical_to_logical(
        const struct llama_duo_attn_config * cfg,
        int32_t                                   current_seq_len,
        int32_t                                 * logical_pos_out,
        int32_t                                   out_capacity) {
    if (!duo_cfg_valid(cfg) || logical_pos_out == nullptr || current_seq_len < 0 || out_capacity < 0) {
        return false;
    }
    const int32_t cap = std::min<int32_t>(out_capacity, cfg->n_sink + cfg->n_window);
    for (int32_t p = 0; p < out_capacity; ++p) {
        logical_pos_out[p] = -1;
    }
    if (current_seq_len == 0 || cap == 0) {
        return true;
    }

    // Permanent sink slots [0, min(n_sink, current_seq_len))
    const int32_t live_sink = std::min<int32_t>(cfg->n_sink, current_seq_len);
    for (int32_t pos = 0; pos < live_sink && pos < cap; ++pos) {
        logical_pos_out[pos] = pos;
    }

    // Ring window slots [n_sink, n_sink + n_window)
    if (cfg->n_window > 0 && current_seq_len > cfg->n_sink) {
        const int32_t q_pos        = current_seq_len - 1;
        const int32_t window_start = std::max<int32_t>(cfg->n_sink, q_pos - cfg->n_window + 1);
        for (int32_t pos = window_start; pos <= q_pos; ++pos) {
            const int32_t phys = cfg->n_sink + ((pos - cfg->n_sink) % cfg->n_window);
            if (phys < cap) {
                logical_pos_out[phys] = pos;
            }
        }
    }
    return true;
}

struct llama_duo_attn_memory_stats llama_duo_attn_estimate_memory(
        const struct llama_duo_attn_state * state,
        int32_t                                  seq_len,
        int32_t                                  head_dim,
        size_t                                   bytes_per_elem) {
    llama_duo_attn_memory_stats st = {};
    if (state == nullptr || seq_len <= 0 || head_dim <= 0 || bytes_per_elem == 0) {
        return st;
    }

    st.total_kv_heads     = state->total_kv_heads;
    st.retrieval_kv_heads = llama_duo_attn_count_retrieval(state);
    st.streaming_kv_heads = st.total_kv_heads - st.retrieval_kv_heads;

    const size_t bytes_per_token_per_head = (size_t) head_dim * bytes_per_elem * 2U; // K + V
    const size_t streaming_tokens = (size_t) std::min<int32_t>(
        seq_len, state->cfg.n_sink + state->cfg.n_window);

    st.dense_kv_bytes = (size_t) st.total_kv_heads * (size_t) seq_len * bytes_per_token_per_head;
    st.duo_kv_bytes   = ((size_t) st.retrieval_kv_heads * (size_t) seq_len +
                         (size_t) st.streaming_kv_heads * streaming_tokens) * bytes_per_token_per_head;

    if (st.duo_kv_bytes > 0) {
        st.memory_reduction_ratio = (double) st.dense_kv_bytes / (double) st.duo_kv_bytes;
    }
    return st;
}

// =================================================================================================
// Part 2: ShadowKV Asymmetric Low-Rank K + Host-RAM V Implementation
// =================================================================================================

struct llama_shadowkv_store {
    struct head_tier {
        // GPU-resident compact tier:
        std::vector<uint16_t> gpu_chunk_mean_fp16;   // [n_chunks * head_dim]
        std::vector<uint16_t> gpu_chunk_princ_fp16;  // [n_chunks * head_dim]
        std::vector<uint16_t> gpu_lowrank_k_fp16;    // [n_tokens * eff_rank]
        std::vector<uint16_t> gpu_proj_basis_fp16;   // [eff_rank * head_dim]

        // Host-RAM contiguous FP16 tier:
        std::vector<uint16_t> host_v_fp16;           // [n_tokens * head_dim]
        std::vector<uint16_t> host_k_fp16;           // [n_tokens * head_dim] (sparsely gathered for top-k)

        int32_t n_tokens = 0;
        int32_t n_chunks = 0;
    };

    llama_shadowkv_config cfg;
    int32_t                    eff_rank = 0;
    std::vector<head_tier>     heads;

    uint64_t total_attends                = 0;
    uint64_t total_host_v_tokens_gathered = 0;
    uint64_t total_dense_tokens_avoided   = 0;

    const head_tier * get_head(int32_t layer, int32_t kv_head) const {
        if (layer < 0 || layer >= cfg.n_layers || kv_head < 0 || kv_head >= cfg.n_heads_kv) {
            return nullptr;
        }
        return &heads[(size_t) layer * (size_t) cfg.n_heads_kv + (size_t) kv_head];
    }

    head_tier * get_head_mut(int32_t layer, int32_t kv_head) {
        if (layer < 0 || layer >= cfg.n_layers || kv_head < 0 || kv_head >= cfg.n_heads_kv) {
            return nullptr;
        }
        return &heads[(size_t) layer * (size_t) cfg.n_heads_kv + (size_t) kv_head];
    }

    void init_projection_basis(head_tier & h, int32_t layer, int32_t kv_head) const {
        if (eff_rank <= 0) {
            return;
        }
        h.gpu_proj_basis_fp16.resize((size_t) eff_rank * (size_t) cfg.head_dim);
        const float scale = 1.0f / std::sqrt((float) cfg.head_dim);
        uint64_t seed = splitmix64(cfg.seed ^ ((uint64_t) (uint32_t) layer << 32) ^ (uint64_t) (uint32_t) kv_head);
        for (int32_t r = 0; r < eff_rank; ++r) {
            for (int32_t i = 0; i < cfg.head_dim; ++i) {
                seed = splitmix64(seed + 0x9e3779b97f4a7c15ULL);
                const float sgn = (seed & 1ULL) ? scale : -scale;
                h.gpu_proj_basis_fp16[(size_t) r * (size_t) cfg.head_dim + (size_t) i] = fp32_to_fp16(sgn);
            }
        }
    }

    // Update GPU chunk landmark (mean_k + top-principal deviation scaled by max amplitude) for chunk `c`.
    void update_chunk_landmark(head_tier & h, int32_t chunk_id) const {
        const int32_t d     = cfg.head_dim;
        const int32_t start = chunk_id * cfg.chunk_size;
        const int32_t end   = std::min<int32_t>(h.n_tokens, start + cfg.chunk_size);
        const int32_t m     = end - start;
        if (m <= 0) {
            return;
        }

        std::vector<float> mean_k((size_t) d, 0.0f);
        for (int32_t t = start; t < end; ++t) {
            const uint16_t * k_ptr = h.host_k_fp16.data() + (size_t) t * (size_t) d;
            for (int32_t i = 0; i < d; ++i) {
                mean_k[(size_t) i] += fp16_to_fp32(k_ptr[i]);
            }
        }
        const float inv_m = 1.0f / (float) m;
        for (int32_t i = 0; i < d; ++i) {
            mean_k[(size_t) i] *= inv_m;
        }

        std::vector<float> princ_k((size_t) d, 0.0f);
        if (m > 1) {
            // Centered deviations `devs[m][d]`
            std::vector<float> devs((size_t) m * (size_t) d);
            int32_t best_local = 0;
            float   best_norm2 = -1.0f;
            for (int32_t loc = 0; loc < m; ++loc) {
                const uint16_t * k_ptr = h.host_k_fp16.data() + (size_t) (start + loc) * (size_t) d;
                float * dev_ptr = devs.data() + (size_t) loc * (size_t) d;
                float n2 = 0.0f;
                for (int32_t i = 0; i < d; ++i) {
                    const float v = fp16_to_fp32(k_ptr[i]) - mean_k[(size_t) i];
                    dev_ptr[i] = v;
                    n2 += v * v;
                }
                if (n2 > best_norm2) {
                    best_norm2 = n2;
                    best_local = loc;
                }
            }

            if (best_norm2 > 1e-12f) {
                std::vector<float> p((size_t) d);
                const float inv_n = 1.0f / std::sqrt(best_norm2);
                const float * init_dev = devs.data() + (size_t) best_local * (size_t) d;
                for (int32_t i = 0; i < d; ++i) {
                    p[(size_t) i] = init_dev[i] * inv_n;
                }

                // 3 power iterations for top principal component of chunk covariance
                std::vector<float> p_next((size_t) d, 0.0f);
                for (int iter = 0; iter < 3; ++iter) {
                    std::fill(p_next.begin(), p_next.end(), 0.0f);
                    for (int32_t loc = 0; loc < m; ++loc) {
                        const float * dv = devs.data() + (size_t) loc * (size_t) d;
                        const float proj = dot_f32(dv, p.data(), d);
                        for (int32_t i = 0; i < d; ++i) {
                            p_next[(size_t) i] += proj * dv[i];
                        }
                    }
                    const float n2 = dot_f32(p_next.data(), p_next.data(), d);
                    if (n2 <= 1e-12f) {
                        break;
                    }
                    const float inv_pn = 1.0f / std::sqrt(n2);
                    for (int32_t i = 0; i < d; ++i) {
                        p[(size_t) i] = p_next[(size_t) i] * inv_pn;
                    }
                }

                float max_proj = 0.0f;
                for (int32_t loc = 0; loc < m; ++loc) {
                    const float * dv = devs.data() + (size_t) loc * (size_t) d;
                    const float a = std::fabs(dot_f32(dv, p.data(), d));
                    if (a > max_proj) {
                        max_proj = a;
                    }
                }
                for (int32_t i = 0; i < d; ++i) {
                    princ_k[(size_t) i] = max_proj * p[(size_t) i];
                }
            }
        }

        uint16_t * mean_dst  = h.gpu_chunk_mean_fp16.data()  + (size_t) chunk_id * (size_t) d;
        uint16_t * princ_dst = h.gpu_chunk_princ_fp16.data() + (size_t) chunk_id * (size_t) d;
        for (int32_t i = 0; i < d; ++i) {
            mean_dst[i]  = fp32_to_fp16(mean_k[(size_t) i]);
            princ_dst[i] = fp32_to_fp16(princ_k[(size_t) i]);
        }
    }
};

struct llama_shadowkv_config llama_shadowkv_default_config(void) {
    llama_shadowkv_config cfg;
    cfg.n_layers     = 1;
    cfg.n_heads_kv   = 1;
    cfg.head_dim     = 128;
    cfg.chunk_size   = 8;
    cfg.k_rank       = 16;
    cfg.top_k_chunks = 32;
    cfg.local_window = 64;
    cfg.sink_tokens  = 4;
    cfg.seed         = 0x534841444F574B56ULL; // "SHADOWKV"
    return cfg;
}

struct llama_shadowkv_store * llama_shadowkv_create(
        const struct llama_shadowkv_config * cfg) {
    if (!shadowkv_cfg_valid(cfg)) {
        return nullptr;
    }
    const int64_t total_heads = (int64_t) cfg->n_layers * (int64_t) cfg->n_heads_kv;
    if (total_heads <= 0 || total_heads > (int64_t) std::numeric_limits<int32_t>::max()) {
        return nullptr;
    }

    auto * store = new (std::nothrow) llama_shadowkv_store();
    if (store == nullptr) {
        return nullptr;
    }
    store->cfg      = *cfg;
    store->eff_rank = std::min<int32_t>(cfg->k_rank, cfg->head_dim);
    store->heads.resize((size_t) total_heads);

    for (int32_t l = 0; l < cfg->n_layers; ++l) {
        for (int32_t h = 0; h < cfg->n_heads_kv; ++h) {
            auto & tier = store->heads[(size_t) l * (size_t) cfg->n_heads_kv + (size_t) h];
            store->init_projection_basis(tier, l, h);
        }
    }
    return store;
}

void llama_shadowkv_free(struct llama_shadowkv_store * store) {
    delete store;
}

void llama_shadowkv_clear(struct llama_shadowkv_store * store) {
    if (store == nullptr) {
        return;
    }
    for (auto & h : store->heads) {
        h.gpu_chunk_mean_fp16.clear();
        h.gpu_chunk_princ_fp16.clear();
        h.gpu_lowrank_k_fp16.clear();
        h.host_v_fp16.clear();
        h.host_k_fp16.clear();
        h.n_tokens = 0;
        h.n_chunks = 0;
    }
    store->total_attends                = 0;
    store->total_host_v_tokens_gathered = 0;
    store->total_dense_tokens_avoided   = 0;
}

bool llama_shadowkv_append_token(
        struct llama_shadowkv_store * store,
        int32_t                            layer,
        int32_t                            kv_head,
        const float                      * k_vec,
        const float                      * v_vec) {
    if (store == nullptr || k_vec == nullptr || v_vec == nullptr) {
        return false;
    }
    auto * h = store->get_head_mut(layer, kv_head);
    if (h == nullptr) {
        return false;
    }

    const int32_t d = store->cfg.head_dim;

    // 1. Append full FP16 K and V to contiguous Host-RAM tier
    const size_t old_kv_elems = h->host_v_fp16.size();
    h->host_k_fp16.resize(old_kv_elems + (size_t) d);
    h->host_v_fp16.resize(old_kv_elems + (size_t) d);
    for (int32_t i = 0; i < d; ++i) {
        h->host_k_fp16[old_kv_elems + (size_t) i] = fp32_to_fp16(k_vec[i]);
        h->host_v_fp16[old_kv_elems + (size_t) i] = fp32_to_fp16(v_vec[i]);
    }

    // 2. Project K into compact GPU low-rank storage (`eff_rank` FP16 coords)
    if (store->eff_rank > 0) {
        const size_t old_lr = h->gpu_lowrank_k_fp16.size();
        h->gpu_lowrank_k_fp16.resize(old_lr + (size_t) store->eff_rank);
        for (int32_t r = 0; r < store->eff_rank; ++r) {
            const uint16_t * basis_row = h->gpu_proj_basis_fp16.data() + (size_t) r * (size_t) d;
            const float coeff = dot_f32_fp16(k_vec, basis_row, d);
            h->gpu_lowrank_k_fp16[old_lr + (size_t) r] = fp32_to_fp16(coeff);
        }
    }

    // 3. Allocate chunk landmark slot if starting a new chunk, then refresh landmark
    const int32_t pos      = h->n_tokens;
    const int32_t chunk_id = pos / store->cfg.chunk_size;
    ++h->n_tokens;
    if (chunk_id >= h->n_chunks) {
        h->n_chunks = chunk_id + 1;
        h->gpu_chunk_mean_fp16.resize((size_t) h->n_chunks * (size_t) d, 0U);
        h->gpu_chunk_princ_fp16.resize((size_t) h->n_chunks * (size_t) d, 0U);
    }

    store->update_chunk_landmark(*h, chunk_id);
    return true;
}

int32_t llama_shadowkv_seq_len(
        const struct llama_shadowkv_store * store,
        int32_t                                  layer,
        int32_t                                  kv_head) {
    if (store == nullptr) {
        return 0;
    }
    const auto * h = store->get_head(layer, kv_head);
    return (h != nullptr) ? h->n_tokens : 0;
}

int32_t llama_shadowkv_select_chunks(
        const struct llama_shadowkv_store * store,
        int32_t                                  layer,
        int32_t                                  kv_head,
        const float                            * q_vec,
        int32_t                                * chunk_ids_out,
        int32_t                                  max_chunks) {
    if (store == nullptr || q_vec == nullptr || chunk_ids_out == nullptr || max_chunks < 0) {
        return -1;
    }
    const auto * h = store->get_head(layer, kv_head);
    if (h == nullptr) {
        return -1;
    }
    if (h->n_chunks == 0 || max_chunks == 0 || store->cfg.top_k_chunks == 0) {
        return 0;
    }

    const int32_t d = store->cfg.head_dim;
    std::vector<std::pair<float, int32_t>> scored((size_t) h->n_chunks);
    for (int32_t c = 0; c < h->n_chunks; ++c) {
        const uint16_t * mean_ptr  = h->gpu_chunk_mean_fp16.data()  + (size_t) c * (size_t) d;
        const uint16_t * princ_ptr = h->gpu_chunk_princ_fp16.data() + (size_t) c * (size_t) d;
        const float s_raw = dot_f32_fp16(q_vec, mean_ptr, d) + std::fabs(dot_f32_fp16(q_vec, princ_ptr, d));
        const float s = std::isfinite(s_raw) ? s_raw : -std::numeric_limits<float>::infinity();
        scored[(size_t) c] = { s, c };
    }

    const int32_t k = std::min<int32_t>({ h->n_chunks, store->cfg.top_k_chunks, max_chunks });
    std::partial_sort(
        scored.begin(), scored.begin() + k, scored.end(),
        [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        });

    for (int32_t i = 0; i < k; ++i) {
        chunk_ids_out[i] = scored[(size_t) i].second;
    }
    return k;
}

bool llama_shadowkv_attend(
        struct llama_shadowkv_store * store,
        int32_t                            layer,
        int32_t                            kv_head,
        const float                      * q_vec,
        float                              scale,
        float                            * out_vec,
        int32_t                          * out_n_selected_tokens) {
    if (store == nullptr || q_vec == nullptr || out_vec == nullptr) {
        return false;
    }
    const auto * h = store->get_head(layer, kv_head);
    if (h == nullptr) {
        return false;
    }

    const int32_t d = store->cfg.head_dim;
    const int32_t n = h->n_tokens;
    std::memset(out_vec, 0, (size_t) d * sizeof(float));
    if (out_n_selected_tokens != nullptr) {
        *out_n_selected_tokens = 0;
    }
    if (n == 0) {
        return true;
    }

    std::vector<uint8_t> selected_mask((size_t) n, 0U);

    // 1. Always retain initial sink tokens and recent local window tokens
    const int32_t sink_end    = std::min<int32_t>(store->cfg.sink_tokens, n);
    const int32_t local_start = std::max<int32_t>(0, n - store->cfg.local_window);
    for (int32_t t = 0; t < sink_end; ++t) {
        selected_mask[(size_t) t] = 1U;
    }
    for (int32_t t = local_start; t < n; ++t) {
        selected_mask[(size_t) t] = 1U;
    }

    // 2. Score GPU landmarks for chunks that contain at least one unselected middle token
    if (store->cfg.top_k_chunks > 0 && sink_end < local_start) {
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve((size_t) h->n_chunks);
        for (int32_t c = 0; c < h->n_chunks; ++c) {
            const int32_t c_start = c * store->cfg.chunk_size;
            const int32_t c_end   = std::min<int32_t>(n, c_start + store->cfg.chunk_size);
            // Skip chunks already 100% covered by sink or local window
            if (c_end <= sink_end || c_start >= local_start) {
                continue;
            }
            const uint16_t * mean_ptr  = h->gpu_chunk_mean_fp16.data()  + (size_t) c * (size_t) d;
            const uint16_t * princ_ptr = h->gpu_chunk_princ_fp16.data() + (size_t) c * (size_t) d;
            const float s_raw = dot_f32_fp16(q_vec, mean_ptr, d) + std::fabs(dot_f32_fp16(q_vec, princ_ptr, d));
            const float s = std::isfinite(s_raw) ? s_raw : -std::numeric_limits<float>::infinity();
            cand.push_back({ s, c });
        }

        const int32_t k = std::min<int32_t>((int32_t) cand.size(), store->cfg.top_k_chunks);
        if (k > 0) {
            std::partial_sort(
                cand.begin(), cand.begin() + k, cand.end(),
                [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                    if (a.first != b.first) {
                        return a.first > b.first;
                    }
                    return a.second < b.second;
                });
            for (int32_t i = 0; i < k; ++i) {
                const int32_t c_start = cand[(size_t) i].second * store->cfg.chunk_size;
                const int32_t c_end   = std::min<int32_t>(n, c_start + store->cfg.chunk_size);
                for (int32_t t = c_start; t < c_end; ++t) {
                    selected_mask[(size_t) t] = 1U;
                }
            }
        }
    }

    // 3. Sparsely gather ONLY selected tokens from Host RAM and compute exact scaled logits
    std::vector<int32_t> selected_tokens;
    const int64_t est_sel = (int64_t) store->cfg.sink_tokens + (int64_t) store->cfg.local_window +
                            (int64_t) store->cfg.top_k_chunks * (int64_t) store->cfg.chunk_size;
    selected_tokens.reserve((size_t) std::min<int64_t>((int64_t) n, est_sel));
    for (int32_t t = 0; t < n; ++t) {
        if (selected_mask[(size_t) t] != 0U) {
            selected_tokens.push_back(t);
        }
    }

    const int32_t n_sel = (int32_t) selected_tokens.size();
    if (out_n_selected_tokens != nullptr) {
        *out_n_selected_tokens = n_sel;
    }

    ++store->total_attends;
    store->total_host_v_tokens_gathered += (uint64_t) n_sel;
    store->total_dense_tokens_avoided   += (uint64_t) (n - n_sel);

    if (n_sel == 0) {
        return true;
    }

    std::vector<float> logits((size_t) n_sel);
    float max_logit = -std::numeric_limits<float>::infinity();
    for (int32_t idx = 0; idx < n_sel; ++idx) {
        const int32_t t = selected_tokens[(size_t) idx];
        const uint16_t * k_ptr = h->host_k_fp16.data() + (size_t) t * (size_t) d;
        const float sc = scale * dot_f32_fp16(q_vec, k_ptr, d);
        logits[(size_t) idx] = sc;
        if (sc > max_logit) {
            max_logit = sc;
        }
    }

    double sum_exp = 0.0;
    for (int32_t idx = 0; idx < n_sel; ++idx) {
        const float e = std::exp(logits[(size_t) idx] - max_logit);
        logits[(size_t) idx] = e;
        sum_exp += (double) e;
    }

    if (sum_exp <= 0.0 || !std::isfinite(sum_exp)) {
        return true;
    }

    // 4. Weighted sum over ONLY the sparsely gathered Host-RAM FP16 V vectors
    const float inv_sum = (float) (1.0 / sum_exp);
    for (int32_t idx = 0; idx < n_sel; ++idx) {
        const float w = logits[(size_t) idx] * inv_sum;
        const int32_t t = selected_tokens[(size_t) idx];
        const uint16_t * v_ptr = h->host_v_fp16.data() + (size_t) t * (size_t) d;
        for (int32_t i = 0; i < d; ++i) {
            out_vec[i] += w * fp16_to_fp32(v_ptr[i]);
        }
    }

    return true;
}

struct llama_shadowkv_stats llama_shadowkv_stats_get(
        const struct llama_shadowkv_store * store) {
    llama_shadowkv_stats st = {};
    if (store == nullptr) {
        return st;
    }

    for (const auto & h : store->heads) {
        st.gpu_landmark_bytes  += (h.gpu_chunk_mean_fp16.size() + h.gpu_chunk_princ_fp16.size()) * sizeof(uint16_t);
        st.gpu_lowrank_k_bytes += (h.gpu_lowrank_k_fp16.size() + h.gpu_proj_basis_fp16.size()) * sizeof(uint16_t);
        st.host_v_bytes        += h.host_v_fp16.size() * sizeof(uint16_t);
        st.host_k_bytes        += h.host_k_fp16.size() * sizeof(uint16_t);
        st.total_tokens_stored += (uint64_t) h.n_tokens;
        st.total_chunks_stored += (uint64_t) h.n_chunks;
    }

    st.gpu_bytes           = st.gpu_landmark_bytes + st.gpu_lowrank_k_bytes;
    st.host_bytes          = st.host_v_bytes + st.host_k_bytes;
    st.dense_fp16_kv_bytes = (size_t) st.total_tokens_stored * (size_t) store->cfg.head_dim * 4U; // FP16 K + V
    if (st.gpu_bytes > 0) {
        st.gpu_compression_ratio = (double) st.dense_fp16_kv_bytes / (double) st.gpu_bytes;
    }
    st.total_attends                = store->total_attends;
    st.total_host_v_tokens_gathered = store->total_host_v_tokens_gathered;
    st.total_dense_tokens_avoided   = store->total_dense_tokens_avoided;
    return st;
}
