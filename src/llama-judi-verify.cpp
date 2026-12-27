#include "llama-judi-verify.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

namespace {

constexpr double kExpCutoff      = -80.0;
constexpr double kDistExpCutoff  = -40.0;
constexpr double kProbEps        = 1e-12;
constexpr double kDistProbEps    = 1e-30;
constexpr int32_t kMaxTopKStack  = 256;

std::mutex            g_judi_cfg_mutex;
bool                  g_judi_cfg_initialized = false;
llama_judi_config g_judi_cfg = {
    0.0f,  // relaxed_kl (off / strictly lossless)
    0.50f, // tv_max
    4.0f,  // seq_kl_budget
    0.30f, // entropy_min
    0.05f, // p_floor
    2,     // max_streak
    1.0f,  // eval_temp
    0,     // dist_top_k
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
    const long parsed = std::strtol(val, &end, 10);
    if (end == val) {
        return fallback;
    }
    return static_cast<int32_t>(parsed);
}

llama_judi_config sanitize_config(llama_judi_config cfg) {
    if (!std::isfinite(cfg.relaxed_kl) || cfg.relaxed_kl < 0.0f) {
        cfg.relaxed_kl = 0.0f;
    }
    if (!std::isfinite(cfg.tv_max) || cfg.tv_max <= 0.0f || cfg.tv_max >= 1.0f) {
        cfg.tv_max = 0.0f;
    }
    if (!std::isfinite(cfg.seq_kl_budget)) {
        cfg.seq_kl_budget = -1.0f;
    }
    if (!std::isfinite(cfg.entropy_min) || cfg.entropy_min < 0.0f) {
        cfg.entropy_min = 0.0f;
    }
    if (!std::isfinite(cfg.p_floor) || cfg.p_floor < 0.0f) {
        cfg.p_floor = 0.0f;
    } else if (cfg.p_floor > 1.0f) {
        cfg.p_floor = 1.0f;
    }
    if (cfg.max_streak < 0) {
        cfg.max_streak = 0;
    }
    if (!std::isfinite(cfg.eval_temp) || cfg.eval_temp <= 1e-6f) {
        cfg.eval_temp = 1.0f;
    }
    if (cfg.dist_top_k < 0) {
        cfg.dist_top_k = 0;
    }
    return cfg;
}

int32_t fast_argmax(const float * logits, int32_t n_vocab) {
    int32_t best_id  = -1;
    float   best_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && (best_id < 0 || v > best_val)) {
            best_val = v;
            best_id  = i;
        }
    }
    return best_id;
}

struct topk_tracker {
    std::array<int32_t, kMaxTopKStack> ids{};
    std::array<float, kMaxTopKStack>   vals{};
    int32_t cap     = 0;
    int32_t count   = 0;
    int32_t min_pos = 0;
    float   min_val = std::numeric_limits<float>::infinity();

    explicit topk_tracker(int32_t k) : cap(std::min<int32_t>(k, kMaxTopKStack)) {}

    inline void push(int32_t id, float v) {
        if (count < cap) {
            ids[static_cast<size_t>(count)]  = id;
            vals[static_cast<size_t>(count)] = v;
            if (v < min_val) {
                min_val = v;
                min_pos = count;
            }
            ++count;
        } else if (v > min_val) {
            ids[static_cast<size_t>(min_pos)]  = id;
            vals[static_cast<size_t>(min_pos)] = v;
            min_val = vals[0];
            min_pos = 0;
            for (int32_t j = 1; j < cap; ++j) {
                if (vals[static_cast<size_t>(j)] < min_val) {
                    min_val = vals[static_cast<size_t>(j)];
                    min_pos = j;
                }
            }
        }
    }
};

struct online_softmax_stats {
    double  max_z   = -std::numeric_limits<double>::infinity();
    double  sum_exp = 0.0;
    double  sum_zex = 0.0; // sum_i (z_i - max_z) * exp(z_i - max_z)
    int32_t argmax  = -1;
    bool    has_any = false;

    inline void update(int32_t idx, double z) {
        if (!has_any) {
            max_z   = z;
            sum_exp = 1.0;
            sum_zex = 0.0;
            argmax  = idx;
            has_any = true;
            return;
        }
        if (z > max_z) {
            const double diff  = max_z - z; // < 0
            const double alpha = (diff > kExpCutoff) ? std::exp(diff) : 0.0;
            sum_zex = alpha * (sum_zex + diff * sum_exp);
            sum_exp = alpha * sum_exp + 1.0;
            max_z   = z;
            argmax  = idx;
        } else {
            const double diff = z - max_z; // <= 0
            if (diff > kExpCutoff) {
                const double w = std::exp(diff);
                sum_exp += w;
                sum_zex += diff * w;
            }
        }
    }

    inline double entropy() const {
        if (!has_any || sum_exp <= 0.0) {
            return 0.0;
        }
        const double h = std::log(sum_exp) - (sum_zex / sum_exp);
        return h > 0.0 ? h : 0.0;
    }

    inline double prob_of_scaled(double z) const {
        if (!has_any || sum_exp <= 0.0 || !std::isfinite(z)) {
            return 0.0;
        }
        const double diff = z - max_z;
        if (diff <= -700.0) {
            return 0.0;
        }
        return std::exp(diff) / sum_exp;
    }
};

void compute_draft_target_divergences_topk(
        const float                * target_logits,
        const float                * draft_logits,
        double                       inv_temp,
        const online_softmax_stats & tgt,
        const online_softmax_stats & drf,
        const topk_tracker         & top_t,
        const topk_tracker         & top_d,
        float                      & out_dist_kl,
        float                      & out_tv) {
    std::array<int32_t, kMaxTopKStack * 2> union_ids{};
    int32_t n_union = 0;
    for (int32_t i = 0; i < top_t.count; ++i) {
        union_ids[static_cast<size_t>(n_union++)] = top_t.ids[static_cast<size_t>(i)];
    }
    for (int32_t i = 0; i < top_d.count; ++i) {
        union_ids[static_cast<size_t>(n_union++)] = top_d.ids[static_cast<size_t>(i)];
    }
    std::sort(union_ids.begin(), union_ids.begin() + n_union);
    n_union = static_cast<int32_t>(
            std::unique(union_ids.begin(), union_ids.begin() + n_union) - union_ids.begin());

    double kl     = 0.0;
    double l1     = 0.0;
    double sum_pd = 0.0;
    double sum_pt = 0.0;
    for (int32_t k = 0; k < n_union; ++k) {
        const int32_t id = union_ids[static_cast<size_t>(k)];
        const float   vt = target_logits[id];
        const float   vd = draft_logits[id];
        const double  pt = std::isfinite(vt) ? tgt.prob_of_scaled(static_cast<double>(vt) * inv_temp) : 0.0;
        const double  pd = std::isfinite(vd) ? drf.prob_of_scaled(static_cast<double>(vd) * inv_temp) : 0.0;
        sum_pt += pt;
        sum_pd += pd;
        l1 += std::fabs(pd - pt);
        if (pd > kDistProbEps) {
            kl += pd * std::log(pd / std::max(pt, kDistProbEps));
        }
    }
    const double rem_d = std::max(0.0, 1.0 - sum_pd);
    const double rem_t = std::max(0.0, 1.0 - sum_pt);
    l1 += std::fabs(rem_d - rem_t);
    if (rem_d > kDistProbEps) {
        kl += rem_d * std::log(rem_d / std::max(rem_t, kDistProbEps));
    }

    out_dist_kl = static_cast<float>(std::max(0.0, kl));
    out_tv      = static_cast<float>(std::min(1.0, std::max(0.0, 0.5 * l1)));
}

void compute_draft_target_divergences_exact(
        const float                * target_logits,
        const float                * draft_logits,
        int32_t                      n_vocab,
        double                       inv_temp,
        const online_softmax_stats & tgt,
        const online_softmax_stats & drf,
        float                      & out_dist_kl,
        float                      & out_tv) {
    const double inv_zt = 1.0 / tgt.sum_exp;
    const double inv_zd = 1.0 / drf.sum_exp;
    const double log_zt = std::log(tgt.sum_exp);
    const double log_zd = std::log(drf.sum_exp);
    const double mt     = tgt.max_z;
    const double md     = drf.max_z;

    double kl = 0.0;
    double l1 = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float vt = target_logits[i];
        const float vd = draft_logits[i];
        const bool  ft = std::isfinite(vt);
        const bool  fd = std::isfinite(vd);
        if (!ft && !fd) {
            continue;
        }
        const double dt = ft ? (static_cast<double>(vt) * inv_temp - mt) : -1e9;
        const double dd = fd ? (static_cast<double>(vd) * inv_temp - md) : -1e9;
        if (dt < kDistExpCutoff && dd < kDistExpCutoff) {
            continue;
        }
        const double pt = (dt >= kDistExpCutoff) ? (std::exp(dt) * inv_zt) : 0.0;
        const double pd = (dd >= kDistExpCutoff) ? (std::exp(dd) * inv_zd) : 0.0;
        l1 += std::fabs(pd - pt);
        if (pd > kDistProbEps) {
            if (ft && dt > -700.0) {
                const double log_pd = dd - log_zd;
                const double log_pt = dt - log_zt;
                kl += pd * (log_pd - log_pt);
            } else {
                kl += pd * std::log(pd / kDistProbEps);
            }
        }
    }
    out_dist_kl = static_cast<float>(std::max(0.0, kl));
    out_tv      = static_cast<float>(std::min(1.0, std::max(0.0, 0.5 * l1)));
}

void record_rejection_reason(llama_judi_state & st, llama_judi_decision d) {
    st.n_rejected++;
    switch (d) {
        case LLAMA_JUDI_REJECT_ENTROPY: st.n_blocked_entropy++; break;
        case LLAMA_JUDI_REJECT_P_FLOOR: st.n_blocked_p_floor++; break;
        case LLAMA_JUDI_REJECT_KL:      st.n_blocked_kl++;      break;
        case LLAMA_JUDI_REJECT_BUDGET:  st.n_blocked_budget++;  break;
        case LLAMA_JUDI_REJECT_STREAK:  st.n_blocked_streak++;  break;
        case LLAMA_JUDI_REJECT_TV:      st.n_blocked_tv++;      break;
        default: break;
    }
}

} // namespace

extern "C" {

struct llama_judi_config llama_judi_config_default(void) {
    llama_judi_config cfg;
    cfg.relaxed_kl    = 0.0f;  // off / strictly lossless
    cfg.tv_max        = 0.50f;
    cfg.seq_kl_budget = 4.0f;
    cfg.entropy_min   = 0.30f;
    cfg.p_floor       = 0.05f;
    cfg.max_streak    = 2;
    cfg.eval_temp     = 1.0f;
    cfg.dist_top_k    = 0;
    return cfg;
}

struct llama_judi_config llama_judi_config_from_env(void) {
    llama_judi_config cfg = llama_judi_config_default();
    cfg.relaxed_kl    = parse_env_float("LLAMA_SPEC_RELAXED_KL", cfg.relaxed_kl);
    cfg.tv_max        = parse_env_float("LLAMA_SPEC_JUDI_TV_MAX", cfg.tv_max);
    cfg.seq_kl_budget = parse_env_float("LLAMA_SPEC_JUDI_SEQ_KL_BUDGET", cfg.seq_kl_budget);
    cfg.entropy_min   = parse_env_float("LLAMA_SPEC_JUDI_ENTROPY_MIN", cfg.entropy_min);
    cfg.p_floor       = parse_env_float("LLAMA_SPEC_JUDI_P_FLOOR", cfg.p_floor);
    cfg.max_streak    = parse_env_int32("LLAMA_SPEC_JUDI_MAX_STREAK", cfg.max_streak);
    return sanitize_config(cfg);
}

bool llama_judi_is_active(const struct llama_judi_config * cfg) {
    if (cfg == nullptr) {
        return false;
    }
    return std::isfinite(cfg->relaxed_kl) && cfg->relaxed_kl > 0.0f && cfg->max_streak > 0;
}

struct llama_judi_config llama_judi_get_config(void) {
    std::lock_guard<std::mutex> lock(g_judi_cfg_mutex);
    if (!g_judi_cfg_initialized) {
        g_judi_cfg             = llama_judi_config_from_env();
        g_judi_cfg_initialized = true;
    }
    return g_judi_cfg;
}

void llama_judi_set_config(const struct llama_judi_config * cfg) {
    std::lock_guard<std::mutex> lock(g_judi_cfg_mutex);
    g_judi_cfg             = cfg != nullptr ? sanitize_config(*cfg) : llama_judi_config_default();
    g_judi_cfg_initialized = true;
}

void llama_judi_state_reset(struct llama_judi_state * state) {
    if (state == nullptr) {
        return;
    }
    std::memset(state, 0, sizeof(*state));
}

struct llama_judi_token_eval llama_judi_eval_token(
        const float                         * target_logits,
        const float                         * draft_logits,
        int32_t                               n_vocab,
        int32_t                               draft_token,
        double                                cum_kl,
        int32_t                               cur_streak,
        const struct llama_judi_config * cfg_in) {
    llama_judi_token_eval out{};
    out.draft_token    = draft_token;
    out.argmax_token   = -1;
    out.p_target_draft = 0.0f;
    out.p_target_max   = 0.0f;
    out.entropy        = 0.0f;
    out.delta_kl       = std::numeric_limits<float>::infinity();
    out.dist_kl        = -1.0f;
    out.tv_dist        = -1.0f;
    out.decision       = LLAMA_JUDI_REJECT_INVALID;
    out.accepted       = false;

    if (target_logits == nullptr || n_vocab <= 0 || draft_token < 0 || draft_token >= n_vocab) {
        return out;
    }

    const llama_judi_config cfg = sanitize_config(
            cfg_in != nullptr ? *cfg_in : llama_judi_get_config());
    const double inv_temp = 1.0 / static_cast<double>(cfg.eval_temp);

    online_softmax_stats tgt;
    online_softmax_stats drf;

    const bool want_dist = (draft_logits != nullptr);
    const bool use_topk  = want_dist && cfg.dist_top_k > 0;
    const int32_t k_eff  = use_topk ? std::min<int32_t>(cfg.dist_top_k, std::min<int32_t>(n_vocab, kMaxTopKStack)) : 0;
    topk_tracker top_t(k_eff);
    topk_tracker top_d(k_eff);

    // Single pass over target_logits (and draft_logits when provided).
    if (!want_dist) {
        for (int32_t i = 0; i < n_vocab; ++i) {
            const float vt = target_logits[i];
            if (std::isfinite(vt)) {
                tgt.update(i, static_cast<double>(vt) * inv_temp);
            }
        }
    } else if (use_topk) {
        for (int32_t i = 0; i < n_vocab; ++i) {
            const float vt = target_logits[i];
            const float vd = draft_logits[i];
            if (std::isfinite(vt)) {
                tgt.update(i, static_cast<double>(vt) * inv_temp);
                top_t.push(i, vt);
            }
            if (std::isfinite(vd)) {
                drf.update(i, static_cast<double>(vd) * inv_temp);
                top_d.push(i, vd);
            }
        }
    } else {
        for (int32_t i = 0; i < n_vocab; ++i) {
            const float vt = target_logits[i];
            const float vd = draft_logits[i];
            if (std::isfinite(vt)) {
                tgt.update(i, static_cast<double>(vt) * inv_temp);
            }
            if (std::isfinite(vd)) {
                drf.update(i, static_cast<double>(vd) * inv_temp);
            }
        }
    }

    if (!tgt.has_any || tgt.argmax < 0) {
        return out;
    }

    const double p_max = 1.0 / tgt.sum_exp;
    const float  v_xd  = target_logits[draft_token];
    const double p_xd  = (draft_token == tgt.argmax)
            ? p_max
            : (std::isfinite(v_xd) ? tgt.prob_of_scaled(static_cast<double>(v_xd) * inv_temp) : 0.0);
    const double ent   = tgt.entropy();
    const double dkl   = (draft_token == tgt.argmax)
            ? 0.0
            : std::max(0.0, std::log(p_max / std::max(p_xd, kProbEps)));

    out.argmax_token   = tgt.argmax;
    out.p_target_max   = static_cast<float>(p_max);
    out.p_target_draft = static_cast<float>(p_xd);
    out.entropy        = static_cast<float>(ent);
    out.delta_kl       = static_cast<float>(dkl);

    if (want_dist && drf.has_any) {
        if (use_topk) {
            compute_draft_target_divergences_topk(
                    target_logits, draft_logits, inv_temp, tgt, drf, top_t, top_d,
                    out.dist_kl, out.tv_dist);
        } else {
            compute_draft_target_divergences_exact(
                    target_logits, draft_logits, n_vocab, inv_temp, tgt, drf,
                    out.dist_kl, out.tv_dist);
        }
    }

    // (a) Strictly lossless fast-path when x_d == x* or relaxed_kl <= 0.
    if (draft_token == tgt.argmax) {
        out.decision = LLAMA_JUDI_EXACT_ACCEPT;
        out.accepted = true;
        return out;
    }
    if (cfg.relaxed_kl <= 0.0f) {
        out.decision = LLAMA_JUDI_REJECT_OFF;
        out.accepted = false;
        return out;
    }

    // (e) Max consecutive relaxed streak check.
    if (cfg.max_streak <= 0 || cur_streak >= cfg.max_streak) {
        out.decision = LLAMA_JUDI_REJECT_STREAK;
        out.accepted = false;
        return out;
    }

    // (b) Entropy gate: never relax deterministic low-entropy tokens (syntax/code/math).
    if (out.entropy < cfg.entropy_min) {
        out.decision = LLAMA_JUDI_REJECT_ENTROPY;
        out.accepted = false;
        return out;
    }

    // (c) Target probability floor.
    if (out.p_target_draft < cfg.p_floor) {
        out.decision = LLAMA_JUDI_REJECT_P_FLOOR;
        out.accepted = false;
        return out;
    }

    // (d1) Per-token pointwise KL bound.
    if (out.delta_kl > cfg.relaxed_kl) {
        out.decision = LLAMA_JUDI_REJECT_KL;
        out.accepted = false;
        return out;
    }

    // (d2) Cumulative sequence KL budget.
    if (cfg.seq_kl_budget >= 0.0f && (cum_kl + dkl) > static_cast<double>(cfg.seq_kl_budget) + 1e-9) {
        out.decision = LLAMA_JUDI_REJECT_BUDGET;
        out.accepted = false;
        return out;
    }

    // Optional FSD / DIVERSED Total Variation gate when draft logits are provided.
    if (want_dist && cfg.tv_max > 0.0f && out.tv_dist >= 0.0f && out.tv_dist > cfg.tv_max) {
        out.decision = LLAMA_JUDI_REJECT_TV;
        out.accepted = false;
        return out;
    }

    out.decision = LLAMA_JUDI_RELAXED_ACCEPT;
    out.accepted = true;
    return out;
}

struct llama_judi_block_result llama_judi_verify_block(
        const float                         * target_logits,
        const float                         * draft_logits,
        int32_t                               n_vocab,
        const int32_t                       * draft_tokens,
        int32_t                               n_draft,
        int32_t                               n_target_rows,
        const struct llama_judi_config * cfg_in,
        struct llama_judi_state        * state_in,
        int32_t                             * out_accepted_tokens,
        struct llama_judi_token_eval   * out_per_token_eval) {
    llama_judi_block_result res{};
    res.n_accepted   = 0;
    res.n_exact      = 0;
    res.n_relaxed    = 0;
    res.bonus_token  = -1;
    res.block_kl     = 0.0;
    res.cum_kl_after = state_in != nullptr ? state_in->cum_kl : 0.0;
    res.streak_after = state_in != nullptr ? state_in->cur_streak : 0;
    res.stop_reason  = LLAMA_JUDI_REJECT_INVALID;

    if (target_logits == nullptr || n_vocab <= 0 || n_draft < 0 || n_target_rows < n_draft) {
        return res;
    }
    if (n_draft > 0 && draft_tokens == nullptr) {
        return res;
    }

    const llama_judi_config cfg = sanitize_config(
            cfg_in != nullptr ? *cfg_in : llama_judi_get_config());
    const bool active = llama_judi_is_active(&cfg);

    llama_judi_state local_state{};
    llama_judi_state & st = (state_in != nullptr) ? *state_in : local_state;

    bool rejected = false;
    res.stop_reason = LLAMA_JUDI_EXACT_ACCEPT;

    for (int32_t i = 0; i < n_draft; ++i) {
        const float * row_t = target_logits + static_cast<size_t>(i) * static_cast<size_t>(n_vocab);
        const float * row_d = (draft_logits != nullptr)
                ? (draft_logits + static_cast<size_t>(i) * static_cast<size_t>(n_vocab))
                : nullptr;
        const int32_t xd = draft_tokens[i];

        // Ultra-fast lossless argmax fast-path when relaxation is disabled (or exact match without diagnostics).
        if (!active && out_per_token_eval == nullptr) {
            const int32_t xstar = fast_argmax(row_t, n_vocab);
            if (xstar < 0 || xd < 0 || xd >= n_vocab) {
                res.bonus_token = xstar;
                res.stop_reason = LLAMA_JUDI_REJECT_INVALID;
                st.cur_streak   = 0;
                record_rejection_reason(st, res.stop_reason);
                rejected = true;
                break;
            }
            if (xd == xstar) {
                if (out_accepted_tokens != nullptr) {
                    out_accepted_tokens[res.n_accepted] = xd;
                }
                res.n_accepted++;
                res.n_exact++;
                st.n_exact_accepted++;
                st.cur_streak = 0;
                continue;
            }
            res.bonus_token = xstar;
            res.stop_reason = LLAMA_JUDI_REJECT_OFF;
            st.cur_streak   = 0;
            record_rejection_reason(st, res.stop_reason);
            rejected = true;
            break;
        }

        // Exact-match fast-path even when active (skip exp/log on the ~75-85% exact-match tokens).
        if (out_per_token_eval == nullptr && xd >= 0 && xd < n_vocab) {
            const int32_t xstar = fast_argmax(row_t, n_vocab);
            if (xstar == xd) {
                if (out_accepted_tokens != nullptr) {
                    out_accepted_tokens[res.n_accepted] = xd;
                }
                res.n_accepted++;
                res.n_exact++;
                st.n_exact_accepted++;
                st.cur_streak   = 0;
                res.stop_reason = LLAMA_JUDI_EXACT_ACCEPT;
                continue;
            }
        }

        const llama_judi_token_eval ev = llama_judi_eval_token(
                row_t, row_d, n_vocab, xd, st.cum_kl, st.cur_streak, &cfg);
        if (out_per_token_eval != nullptr) {
            out_per_token_eval[i] = ev;
        }

        if (ev.accepted) {
            if (out_accepted_tokens != nullptr) {
                out_accepted_tokens[res.n_accepted] = xd;
            }
            res.n_accepted++;
            res.stop_reason = ev.decision;
            if (ev.decision == LLAMA_JUDI_EXACT_ACCEPT) {
                res.n_exact++;
                st.n_exact_accepted++;
                st.cur_streak = 0;
            } else {
                res.n_relaxed++;
                res.block_kl += static_cast<double>(ev.delta_kl);
                st.cum_kl    += static_cast<double>(ev.delta_kl);
                st.n_relaxed_accepted++;
                st.cur_streak++;
            }
        } else {
            res.bonus_token = ev.argmax_token;
            res.stop_reason = ev.decision;
            st.cur_streak   = 0; // emitting exact bonus_token resets consecutive relaxed streak
            record_rejection_reason(st, ev.decision);
            rejected = true;
            break;
        }
    }

    if (!rejected && n_target_rows > n_draft) {
        const float * bonus_row = target_logits + static_cast<size_t>(n_draft) * static_cast<size_t>(n_vocab);
        res.bonus_token = fast_argmax(bonus_row, n_vocab);
        st.cur_streak   = 0; // exact bonus token emitted after full-block acceptance
    }

    res.cum_kl_after = st.cum_kl;
    res.streak_after = st.cur_streak;
    return res;
}

const char * llama_judi_decision_name(enum llama_judi_decision decision) {
    switch (decision) {
        case LLAMA_JUDI_EXACT_ACCEPT:   return "exact_accept";
        case LLAMA_JUDI_RELAXED_ACCEPT: return "relaxed_accept";
        case LLAMA_JUDI_REJECT_OFF:     return "reject_off";
        case LLAMA_JUDI_REJECT_ENTROPY: return "reject_entropy";
        case LLAMA_JUDI_REJECT_P_FLOOR: return "reject_p_floor";
        case LLAMA_JUDI_REJECT_KL:      return "reject_kl";
        case LLAMA_JUDI_REJECT_BUDGET:  return "reject_budget";
        case LLAMA_JUDI_REJECT_STREAK:  return "reject_streak";
        case LLAMA_JUDI_REJECT_TV:      return "reject_tv";
        case LLAMA_JUDI_REJECT_INVALID: return "reject_invalid";
        default:                             return "unknown";
    }
}

} // extern "C"
