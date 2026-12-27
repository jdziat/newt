#include "llama-pearl-spec.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace {

using steady_clock = std::chrono::steady_clock;

inline double elapsed_ms(steady_clock::time_point t0, steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// SplitMix64 PRNG: fast, deterministic, zero-dependency, passes BigCrush.
inline uint64_t rng_next_u64(uint64_t * state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

inline double rng_next_uniform01(uint64_t * state) {
    // 53 bits of uniform randomness in [0, 1).
    return (double) (rng_next_u64(state) >> 11) * (1.0 / 9007199254740992.0);
}

inline llama_token argmax_row(const float * logits, int32_t n_vocab) {
    llama_token best = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    bool found_finite = false;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float lv = logits[v];
        if (std::isfinite(lv) && (!found_finite || lv > best_val)) {
            best_val = lv;
            best = (llama_token) v;
            found_finite = true;
        }
    }
    return best;
}

inline void softmax_row_d(const float * logits, int32_t n_vocab, float temperature, std::vector<double> & out_p) {
    out_p.resize((size_t) n_vocab);
    const double inv_t = 1.0 / (double) (temperature > 1e-6f ? temperature : 1.0f);
    double max_l = -std::numeric_limits<double>::infinity();
    bool found_finite = false;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double lv = (double) logits[v];
        if (std::isfinite(lv) && (!found_finite || lv > max_l)) {
            max_l = lv;
            found_finite = true;
        }
    }
    double sum = 0.0;
    if (found_finite) {
        for (int32_t v = 0; v < n_vocab; ++v) {
            const double lv = (double) logits[v];
            const double e = std::isfinite(lv) ? std::exp((lv - max_l) * inv_t) : 0.0;
            out_p[(size_t) v] = e;
            sum += e;
        }
    }
    if (sum > 0.0 && std::isfinite(sum)) {
        const double inv_sum = 1.0 / sum;
        for (int32_t v = 0; v < n_vocab; ++v) {
            out_p[(size_t) v] *= inv_sum;
        }
    } else {
        const double u = 1.0 / (double) n_vocab;
        for (int32_t v = 0; v < n_vocab; ++v) {
            out_p[(size_t) v] = u;
        }
    }
}

inline llama_token sample_discrete_d(const double * probs, int32_t n_vocab, uint64_t * rng_state) {
    const double u = rng_next_uniform01(rng_state);
    double cdf = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        cdf += probs[v];
        if (u < cdf) {
            return (llama_token) v;
        }
    }
    return (llama_token) (n_vocab - 1);
}

inline llama_token sample_residual_d(
        const double * p_target,
        const float  * p_draft,
        int32_t        n_vocab,
        uint64_t     * rng_state,
        std::vector<double> & scratch_res) {
    scratch_res.resize((size_t) n_vocab);
    double sum_res = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double qv = (std::isfinite((double) p_draft[v]) && p_draft[v] > 0.0f) ? (double) p_draft[v] : 0.0;
        const double diff = p_target[v] - qv;
        const double r = diff > 0.0 ? diff : 0.0;
        scratch_res[(size_t) v] = r;
        sum_res += r;
    }
    if (sum_res <= 1e-15) {
        return sample_discrete_d(p_target, n_vocab, rng_state);
    }
    const double inv_sum = 1.0 / sum_res;
    for (int32_t v = 0; v < n_vocab; ++v) {
        scratch_res[(size_t) v] *= inv_sum;
    }
    return sample_discrete_d(scratch_res.data(), n_vocab, rng_state);
}

} // namespace

// =================================================================================================
// 1. PEARL Async Parallel Speculative Decoding Engine
// =================================================================================================

struct llama_pearl_engine {
    llama_pearl_config    cfg{};
    llama_pearl_draft_fn  draft_fn  = nullptr;
    llama_pearl_verify_fn verify_fn = nullptr;
    llama_pearl_commit_fn commit_fn = nullptr;
    void                     * user_data = nullptr;

    // Adaptive gamma controller state (guarded by mu when read from stats)
    int32_t  current_gamma      = 4;
    double   ewma_alpha         = 0.5;
    bool     ewma_seeded        = false;
    int32_t  high_accept_streak = 0;
    int32_t  reject_streak      = 0;
    uint64_t rng_state          = 42;

    // Telemetry
    llama_pearl_stats stats{};

    // Cached draft produced by previous step's overlapped post-verify hit
    bool                          cached_ready  = false;
    llama_token              cached_anchor = 0;
    int32_t                       cached_n_past = -1;
    std::vector<llama_token> cached_tokens;
    std::vector<float>            cached_probs;

    // Reusable caller-thread scratch buffers
    std::vector<llama_token> cur_draft_tokens;
    std::vector<float>            cur_draft_probs;
    std::vector<llama_token> verify_tokens;
    std::vector<float>            target_logits;
    std::vector<llama_token> predicted_prefix;
    std::vector<double>           scratch_p;
    std::vector<double>           scratch_res;

    // Dedicated background draft worker thread & synchronization
    std::thread             worker;
    mutable std::mutex      mu;
    std::condition_variable cv_job;
    std::condition_variable cv_done;
    std::atomic<bool>       cancel_flag{ false };

    bool     shutdown    = false;
    bool     job_pending = false;
    bool     job_running = false;
    bool     job_ready   = false;
    uint64_t job_gen     = 0;

    // Background job input (written under mu when !job_pending && !job_running)
    std::vector<llama_token> bg_in_prefix;
    int32_t                       bg_in_n_past     = 0;
    int32_t                       bg_in_n_draft    = 0;
    bool                          bg_in_need_probs = false;
    llama_token              bg_in_anchor     = 0;

    // Background job output (written by worker under mu on completion)
    std::vector<llama_token> bg_out_tokens;
    std::vector<float>            bg_out_probs;
    double                        bg_out_ms = 0.0;
    bool                          bg_out_ok = false;

    void worker_loop() {
        std::vector<llama_token> loc_tokens;
        std::vector<float>            loc_probs;

        for (;;) {
            uint64_t my_gen     = 0;
            int32_t  n_past     = 0;
            int32_t  n_draft    = 0;
            bool     need_probs = false;

            {
                std::unique_lock<std::mutex> lk(mu);
                cv_job.wait(lk, [&]() { return shutdown || job_pending; });
                if (shutdown) {
                    break;
                }
                job_pending = false;
                job_running = true;
                my_gen      = job_gen;
                n_past      = bg_in_n_past;
                n_draft     = bg_in_n_draft;
                need_probs  = bg_in_need_probs;
            }

            // Execute draft_fn outside the mutex so target verify runs in true parallel.
            loc_tokens.assign((size_t) std::max<int32_t>(1, n_draft), 0);
            if (need_probs) {
                loc_probs.assign((size_t) n_draft * (size_t) cfg.n_vocab, 0.0f);
            } else {
                loc_probs.clear();
            }

            const auto t0 = steady_clock::now();
            int32_t k = 0;
            if (draft_fn && n_draft > 0 && !bg_in_prefix.empty() && !cancel_flag.load(std::memory_order_acquire)) {
                k = draft_fn(
                        bg_in_prefix.data(),
                        (int32_t) bg_in_prefix.size(),
                        n_past,
                        n_draft,
                        loc_tokens.data(),
                        need_probs ? loc_probs.data() : nullptr,
                        &cancel_flag,
                        user_data);
            }
            const auto t1 = steady_clock::now();
            const double dt_ms = elapsed_ms(t0, t1);

            {
                std::lock_guard<std::mutex> lk(mu);
                bg_out_ms = dt_ms;
                if (my_gen == job_gen && !cancel_flag.load(std::memory_order_acquire) && k > 0) {
                    const int32_t clamped = std::min<int32_t>(k, n_draft);
                    loc_tokens.resize((size_t) clamped);
                    bg_out_tokens.swap(loc_tokens);
                    if (need_probs) {
                        loc_probs.resize((size_t) clamped * (size_t) cfg.n_vocab);
                        bg_out_probs.swap(loc_probs);
                    } else {
                        bg_out_probs.clear();
                    }
                    bg_out_ok = true;
                    job_ready = true;
                } else {
                    bg_out_tokens.clear();
                    bg_out_probs.clear();
                    bg_out_ok = false;
                    job_ready = false;
                }
                job_running = false;
            }
            cv_done.notify_all();
        }
    }

    void cancel_and_drain() {
        cancel_flag.store(true, std::memory_order_release);
        std::unique_lock<std::mutex> lk(mu);
        job_pending = false;
        job_ready   = false;
        job_gen++;
        cv_done.wait(lk, [&]() { return !job_running; });
        bg_out_tokens.clear();
        bg_out_probs.clear();
        bg_out_ok = false;
    }

    bool submit_bg_job(
            const llama_token * pref,
            int32_t                  n_pref,
            int32_t                  n_past,
            int32_t                  n_draft,
            bool                     need_probs) {
        if (!draft_fn || !pref || n_pref <= 0 || n_draft <= 0) {
            return false;
        }
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return !job_running && !job_pending; });
        if (shutdown) {
            return false;
        }
        cancel_flag.store(false, std::memory_order_release);
        bg_in_prefix.assign(pref, pref + n_pref);
        bg_in_n_past     = n_past;
        bg_in_n_draft    = n_draft;
        bg_in_need_probs = need_probs;
        bg_in_anchor     = pref[n_pref - 1];
        bg_out_tokens.clear();
        bg_out_probs.clear();
        bg_out_ms = 0.0;
        bg_out_ok = false;
        job_ready   = false;
        job_pending = true;
        job_gen++;
        lk.unlock();
        cv_job.notify_one();
        return true;
    }

    int32_t update_gamma(int32_t n_drafted, int32_t n_accepted) {
        if (n_drafted <= 0) {
            return current_gamma;
        }
        const double step_rate = (double) std::clamp<int32_t>(n_accepted, 0, n_drafted) / (double) n_drafted;
        if (!ewma_seeded) {
            ewma_alpha  = step_rate;
            ewma_seeded = true;
        } else {
            const double d = std::clamp(cfg.ewma_decay, 0.01, 1.0);
            ewma_alpha = (1.0 - d) * ewma_alpha + d * step_rate;
        }

        if (n_accepted == 0) {
            // Pre-verify fast-reject trigger: immediately shrink gamma aggressively.
            high_accept_streak = 0;
            reject_streak++;
            const int32_t step_down = std::max<int32_t>(1, (current_gamma - cfg.gamma_min + 1) / 2);
            current_gamma = std::max<int32_t>(cfg.gamma_min, current_gamma - step_down);
        } else if (n_accepted == n_drafted || step_rate >= cfg.expand_alpha_threshold) {
            reject_streak = 0;
            high_accept_streak++;
            if (high_accept_streak >= cfg.expand_streak_threshold ||
                (n_accepted == n_drafted && ewma_alpha >= cfg.expand_alpha_threshold)) {
                const int32_t step_up = (n_accepted == n_drafted && ewma_alpha > 0.85) ? 2 : 1;
                current_gamma = std::min<int32_t>(cfg.gamma_max, current_gamma + step_up);
            }
        } else if (ewma_alpha < cfg.shrink_alpha_threshold) {
            high_accept_streak = 0;
            reject_streak++;
            if (reject_streak >= 2) {
                current_gamma = std::max<int32_t>(cfg.gamma_min, current_gamma - 1);
            }
        } else {
            high_accept_streak = 0;
            reject_streak      = 0;
        }

        current_gamma = std::clamp<int32_t>(current_gamma, cfg.gamma_min, cfg.gamma_max);
        stats.current_gamma = current_gamma;
        return current_gamma;
    }

    ~llama_pearl_engine() {
        cancel_flag.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            shutdown    = true;
            job_pending = false;
            job_ready   = false;
            job_gen++;
        }
        cv_job.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
    }
};

extern "C" {

llama_pearl_config llama_pearl_config_default(int32_t n_vocab) {
    llama_pearl_config cfg{};
    cfg.n_vocab                  = n_vocab;
    cfg.gamma_min                = 2;
    cfg.gamma_max                = 12;
    cfg.gamma_init               = 4;
    cfg.ewma_decay               = 0.25;
    cfg.expand_alpha_threshold   = 0.70;
    cfg.shrink_alpha_threshold   = 0.45;
    cfg.expand_streak_threshold  = 2;
    cfg.temperature              = 0.0f;
    cfg.draft_temperature        = 0.0f;
    cfg.seed                     = 42;
    cfg.enable_overlap           = true;
    cfg.enable_pre_verify_cancel = true;
    return cfg;
}

bool llama_pearl_is_cancelled(const void * cancel_token) {
    if (!cancel_token) {
        return false;
    }
    return static_cast<const std::atomic<bool> *>(cancel_token)->load(std::memory_order_acquire);
}

llama_token llama_pearl_softmax_sample(
        const float * logits,
        int32_t       n_vocab,
        float         temperature,
        uint64_t    * rng_state,
        float       * out_probs) {
    if (!logits || n_vocab <= 0) {
        return 0;
    }
    if (temperature <= 0.0f) {
        const llama_token tok = argmax_row(logits, n_vocab);
        if (out_probs) {
            std::memset(out_probs, 0, (size_t) n_vocab * sizeof(float));
            out_probs[tok] = 1.0f;
        }
        return tok;
    }
    uint64_t local_seed = 42;
    uint64_t * rng = rng_state ? rng_state : &local_seed;
    std::vector<double> p;
    softmax_row_d(logits, n_vocab, temperature, p);
    if (out_probs) {
        for (int32_t v = 0; v < n_vocab; ++v) {
            out_probs[v] = (float) p[(size_t) v];
        }
    }
    return sample_discrete_d(p.data(), n_vocab, rng);
}

int32_t llama_pearl_verify_exact(
        const float            * target_logits,
        int32_t                  n_vocab,
        const llama_token * draft_tokens,
        const float            * draft_probs,
        int32_t                  n_draft,
        float                    temperature,
        uint64_t               * rng_state,
        const llama_token * post_verify_token,
        const float            * post_verify_probs,
        bool                   * out_post_verify_hit,
        llama_token       * out_emitted) {
    if (out_post_verify_hit) {
        *out_post_verify_hit = false;
    }
    if (!target_logits || n_vocab <= 0 || n_draft < 0 || !out_emitted) {
        return 0;
    }

    uint64_t local_seed = 42;
    uint64_t * rng = rng_state ? rng_state : &local_seed;

    // Greedy exact-match mode
    if (temperature <= 0.0f) {
        int32_t n_accepted = 0;
        for (int32_t i = 0; i < n_draft; ++i) {
            const float * row = target_logits + (size_t) i * (size_t) n_vocab;
            const llama_token t_tgt = argmax_row(row, n_vocab);
            if (draft_tokens && draft_tokens[i] == t_tgt) {
                out_emitted[n_accepted++] = t_tgt;
            } else {
                out_emitted[n_accepted] = t_tgt;
                return n_accepted;
            }
        }
        // All n_draft accepted -> exact bonus token from row n_draft
        const float * bonus_row = target_logits + (size_t) n_draft * (size_t) n_vocab;
        const llama_token t_bonus = argmax_row(bonus_row, n_vocab);
        if (post_verify_token && *post_verify_token == t_bonus && out_post_verify_hit) {
            *out_post_verify_hit = true;
        }
        out_emitted[n_accepted] = t_bonus;
        return n_accepted;
    }

    // Stochastic lossless speculative rejection sampling:
    // Accept x ~ q with prob min(1, p(x) / q(x)); on reject, sample from norm(max(0, p - q)).
    std::vector<double> p_row;
    std::vector<double> scratch_res;
    int32_t n_accepted = 0;

    for (int32_t i = 0; i < n_draft; ++i) {
        const float * row = target_logits + (size_t) i * (size_t) n_vocab;
        softmax_row_d(row, n_vocab, temperature, p_row);

        const llama_token x = draft_tokens ? draft_tokens[i] : (llama_token) -1;
        if (x < 0 || x >= n_vocab) {
            out_emitted[n_accepted] = sample_discrete_d(p_row.data(), n_vocab, rng);
            return n_accepted;
        }

        if (draft_probs) {
            const float * q_row = draft_probs + (size_t) i * (size_t) n_vocab;
            const double p_x = p_row[(size_t) x];
            const double q_x = (double) q_row[x];
            if (!(q_x > 0.0) || !std::isfinite(q_x)) {
                out_emitted[n_accepted] = sample_discrete_d(p_row.data(), n_vocab, rng);
                return n_accepted;
            }
            const double r = std::min(1.0, p_x / q_x);
            const double u = rng_next_uniform01(rng);
            if (u < r) {
                out_emitted[n_accepted++] = x;
            } else {
                out_emitted[n_accepted] = sample_residual_d(p_row.data(), q_row, n_vocab, rng, scratch_res);
                return n_accepted;
            }
        } else {
            const llama_token t_tgt = sample_discrete_d(p_row.data(), n_vocab, rng);
            if (t_tgt == x) {
                out_emitted[n_accepted++] = x;
            } else {
                out_emitted[n_accepted] = t_tgt;
                return n_accepted;
            }
        }
    }

    // All n_draft accepted -> bonus token from target row n_draft (with optional exact post-verify)
    const float * bonus_row = target_logits + (size_t) n_draft * (size_t) n_vocab;
    softmax_row_d(bonus_row, n_vocab, temperature, p_row);

    if (post_verify_token && post_verify_probs) {
        const llama_token bx = *post_verify_token;
        if (bx < 0 || bx >= n_vocab) {
            out_emitted[n_accepted] = sample_discrete_d(p_row.data(), n_vocab, rng);
            if (out_post_verify_hit) {
                *out_post_verify_hit = false;
            }
        } else {
            const double p_bx = p_row[(size_t) bx];
            const double q_bx = (double) post_verify_probs[bx];
            if (!(q_bx > 0.0) || !std::isfinite(q_bx)) {
                out_emitted[n_accepted] = sample_discrete_d(p_row.data(), n_vocab, rng);
                if (out_post_verify_hit) {
                    *out_post_verify_hit = false;
                }
            } else {
                const double r = std::min(1.0, p_bx / q_bx);
                const double u = rng_next_uniform01(rng);
                if (u < r) {
                    out_emitted[n_accepted] = bx;
                    if (out_post_verify_hit) {
                        *out_post_verify_hit = true;
                    }
                } else {
                    out_emitted[n_accepted] = sample_residual_d(p_row.data(), post_verify_probs, n_vocab, rng, scratch_res);
                    if (out_post_verify_hit) {
                        *out_post_verify_hit = false;
                    }
                }
            }
        }
    } else {
        const llama_token t_bonus = sample_discrete_d(p_row.data(), n_vocab, rng);
        out_emitted[n_accepted] = t_bonus;
        if (post_verify_token && *post_verify_token == t_bonus && out_post_verify_hit) {
            *out_post_verify_hit = true;
        }
    }
    return n_accepted;
}

struct llama_pearl_engine * llama_pearl_create(
        const llama_pearl_config * cfg,
        llama_pearl_draft_fn       draft_fn,
        llama_pearl_verify_fn      verify_fn,
        llama_pearl_commit_fn      commit_fn,
        void                          * user_data) {
    if (!cfg || cfg->n_vocab <= 0) {
        return nullptr;
    }

    auto * eng = new llama_pearl_engine();
    eng->cfg       = *cfg;
    eng->draft_fn  = draft_fn;
    eng->verify_fn = verify_fn;
    eng->commit_fn = commit_fn;
    eng->user_data = user_data;

    if (eng->cfg.gamma_min < 1) {
        eng->cfg.gamma_min = 1;
    }
    if (eng->cfg.gamma_max < eng->cfg.gamma_min) {
        eng->cfg.gamma_max = eng->cfg.gamma_min;
    }
    eng->current_gamma = std::clamp<int32_t>(eng->cfg.gamma_init, eng->cfg.gamma_min, eng->cfg.gamma_max);
    if (eng->cfg.ewma_decay <= 0.0 || eng->cfg.ewma_decay > 1.0) {
        eng->cfg.ewma_decay = 0.25;
    }
    if (eng->cfg.expand_streak_threshold < 1) {
        eng->cfg.expand_streak_threshold = 2;
    }
    eng->rng_state           = eng->cfg.seed ? eng->cfg.seed : UINT64_C(42);
    eng->stats.current_gamma = eng->current_gamma;

    // Launch persistent async draft worker thread only when overlap is enabled with a draft callback.
    if (eng->cfg.enable_overlap && eng->draft_fn) {
        eng->worker = std::thread(&llama_pearl_engine::worker_loop, eng);
    }
    return eng;
}

void llama_pearl_destroy(struct llama_pearl_engine * engine) {
    delete engine;
}

void llama_pearl_reset(struct llama_pearl_engine * engine) {
    if (!engine) {
        return;
    }
    engine->cancel_and_drain();
    std::lock_guard<std::mutex> lk(engine->mu);
    engine->current_gamma      = std::clamp<int32_t>(engine->cfg.gamma_init, engine->cfg.gamma_min, engine->cfg.gamma_max);
    engine->ewma_alpha         = 0.5;
    engine->ewma_seeded        = false;
    engine->high_accept_streak = 0;
    engine->reject_streak      = 0;
    engine->rng_state          = engine->cfg.seed ? engine->cfg.seed : UINT64_C(42);
    engine->stats              = llama_pearl_stats{};
    engine->stats.current_gamma = engine->current_gamma;
    engine->cached_ready       = false;
    engine->cached_anchor      = 0;
    engine->cached_n_past      = -1;
    engine->cached_tokens.clear();
    engine->cached_probs.clear();
}

bool llama_pearl_prefetch_async(
        struct llama_pearl_engine * engine,
        const llama_token         * predicted_prefix,
        int32_t                          n_prefix,
        int32_t                          n_past,
        int32_t                          n_draft) {
    if (!engine || !engine->cfg.enable_overlap || !engine->draft_fn ||
        !predicted_prefix || n_prefix <= 0 || n_draft <= 0) {
        return false;
    }
    const bool need_probs = (engine->cfg.temperature > 0.0f);
    return engine->submit_bg_job(predicted_prefix, n_prefix, n_past, n_draft, need_probs);
}

void llama_pearl_cancel_prefetch(struct llama_pearl_engine * engine) {
    if (!engine) {
        return;
    }
    engine->cancel_and_drain();
    std::lock_guard<std::mutex> lk(engine->mu);
    engine->cached_ready = false;
    engine->cached_tokens.clear();
    engine->cached_probs.clear();
}

void llama_pearl_wait_prefetch(struct llama_pearl_engine * engine) {
    if (!engine) {
        return;
    }
    std::unique_lock<std::mutex> lk(engine->mu);
    engine->cv_done.wait(lk, [&]() { return !engine->job_running && !engine->job_pending; });
}

int32_t llama_pearl_take_prefetch(
        struct llama_pearl_engine * engine,
        llama_token                 expected_anchor,
        int32_t                          expected_n_past,
        llama_token               * out_tokens,
        int32_t                          max_tokens) {
    if (!engine || !out_tokens || max_tokens <= 0) {
        return 0;
    }
    std::unique_lock<std::mutex> lk(engine->mu);
    if ((engine->job_running || engine->job_pending) && engine->bg_in_n_past != expected_n_past) {
        engine->cancel_flag.store(true, std::memory_order_release);
        engine->job_pending = false;
        engine->job_gen++;
    }
    engine->cv_done.wait(lk, [&]() { return !engine->job_running && !engine->job_pending; });

    // bg_out_tokens[0] is the predicted target bonus token; bg_out_tokens[1..] are the
    // continuation drafts conditioned on that bonus token.
    if (engine->job_ready && engine->bg_out_ok && engine->bg_out_tokens.size() > 1 &&
        engine->bg_out_tokens[0] == expected_anchor && engine->bg_in_n_past == expected_n_past) {
        const int32_t avail = (int32_t) engine->bg_out_tokens.size() - 1;
        const int32_t n = std::min<int32_t>(max_tokens, avail);
        std::memcpy(out_tokens, engine->bg_out_tokens.data() + 1, (size_t) n * sizeof(llama_token));
        engine->job_ready = false;
        engine->bg_out_ok = false;
        engine->bg_out_tokens.clear();
        engine->bg_out_probs.clear();
        engine->stats.overlap_hits++;
        return n;
    }

    if (engine->job_ready || engine->bg_out_ok) {
        engine->stats.overlap_cancels++;
    }
    engine->job_ready = false;
    engine->bg_out_ok = false;
    engine->bg_out_tokens.clear();
    engine->bg_out_probs.clear();
    return 0;
}

int32_t llama_pearl_observe_accept(
        struct llama_pearl_engine * engine,
        int32_t                          n_drafted,
        int32_t                          n_accepted) {
    if (!engine) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(engine->mu);
    engine->stats.total_steps++;
    engine->stats.total_drafted  += (uint64_t) std::max<int32_t>(0, n_drafted);
    engine->stats.total_accepted += (uint64_t) std::max<int32_t>(0, n_accepted);
    if (n_drafted > 0 && n_accepted == 0) {
        engine->stats.pre_verify_rejects++;
    }
    engine->stats.mean_accept_len = engine->stats.total_steps > 0
        ? (double) engine->stats.total_accepted / (double) engine->stats.total_steps
        : 0.0;
    return engine->update_gamma(n_drafted, n_accepted);
}

int32_t llama_pearl_get_gamma(const struct llama_pearl_engine * engine) {
    if (!engine) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(engine->mu);
    return engine->current_gamma;
}

void llama_pearl_get_stats(
        const struct llama_pearl_engine * engine,
        llama_pearl_stats               * out_stats) {
    if (!engine || !out_stats) {
        return;
    }
    std::lock_guard<std::mutex> lk(engine->mu);
    *out_stats = engine->stats;
}

bool llama_pearl_step(
        struct llama_pearl_engine * engine,
        const llama_token         * prefix,
        int32_t                          n_prefix,
        int32_t                          n_past,
        llama_token               * out_emitted,
        int32_t                          out_capacity,
        llama_pearl_step_result   * out_result) {
    if (!engine || !engine->verify_fn || !prefix || n_prefix <= 0 || !out_emitted || out_capacity < 1) {
        return false;
    }

    const int32_t n_vocab    = engine->cfg.n_vocab;
    const bool    stochastic = (engine->cfg.temperature > 0.0f);
    const llama_token anchor = prefix[n_prefix - 1];

    bool   used_overlap = false;
    double fg_draft_ms  = 0.0;
    int32_t n_draft     = 0;

    // Step 1: Consume cached post-verify draft if it matches (anchor, n_past); otherwise draft foreground.
    if (engine->cached_ready &&
        engine->cached_anchor == anchor &&
        engine->cached_n_past == n_past &&
        !engine->cached_tokens.empty()) {
        used_overlap = true;
        engine->cur_draft_tokens.swap(engine->cached_tokens);
        if (stochastic) {
            engine->cur_draft_probs.swap(engine->cached_probs);
        } else {
            engine->cur_draft_probs.clear();
        }
        engine->cached_ready = false;
        engine->cached_tokens.clear();
        engine->cached_probs.clear();
        n_draft = std::min<int32_t>((int32_t) engine->cur_draft_tokens.size(), out_capacity - 1);
    } else {
        engine->cached_ready = false;
        engine->cached_tokens.clear();
        engine->cached_probs.clear();
        // Ensure background worker is idle so draft_fn is strictly single-threaded.
        engine->cancel_and_drain();

        const int32_t gamma_req = std::min<int32_t>(engine->current_gamma, out_capacity - 1);
        if (gamma_req > 0 && engine->draft_fn) {
            engine->cur_draft_tokens.assign((size_t) gamma_req, 0);
            if (stochastic) {
                engine->cur_draft_probs.assign((size_t) gamma_req * (size_t) n_vocab, 0.0f);
            } else {
                engine->cur_draft_probs.clear();
            }
            engine->cancel_flag.store(false, std::memory_order_release);
            const auto t0 = steady_clock::now();
            const int32_t k = engine->draft_fn(
                    prefix,
                    n_prefix,
                    n_past,
                    gamma_req,
                    engine->cur_draft_tokens.data(),
                    stochastic ? engine->cur_draft_probs.data() : nullptr,
                    &engine->cancel_flag,
                    engine->user_data);
            const auto t1 = steady_clock::now();
            fg_draft_ms = elapsed_ms(t0, t1);
            if (k < 0) {
                return false;
            }
            n_draft = std::min<int32_t>(k, gamma_req);
            engine->cur_draft_tokens.resize((size_t) n_draft);
            if (stochastic) {
                engine->cur_draft_probs.resize((size_t) n_draft * (size_t) n_vocab);
            }
        }
    }

    // Step 2: Assemble verify batch [anchor, d_0 .. d_{n_draft-1}].
    const int32_t n_verify = 1 + n_draft;
    engine->verify_tokens.resize((size_t) n_verify);
    engine->verify_tokens[0] = anchor;
    for (int32_t i = 0; i < n_draft; ++i) {
        engine->verify_tokens[(size_t) (i + 1)] = engine->cur_draft_tokens[(size_t) i];
    }

    // Step 3: Launch concurrent Post-Verify background draft while target verifies!
    // Worker drafts `1 + next_gamma` tokens starting from predicted continuation `[prefix, d_0..d_{k-1}]`:
    //   slot 0     = predicted bonus token (post-verified against target row k if all k drafts accept)
    //   slot 1..G  = zero-bubble draft for the NEXT verify round!
    bool bg_launched = false;
    if (engine->cfg.enable_overlap && n_draft > 0 && engine->draft_fn) {
        const int32_t prefetch_gamma = std::clamp<int32_t>(engine->current_gamma, engine->cfg.gamma_min, engine->cfg.gamma_max);
        engine->predicted_prefix.resize((size_t) n_prefix + (size_t) n_draft);
        std::memcpy(engine->predicted_prefix.data(), prefix, (size_t) n_prefix * sizeof(llama_token));
        std::memcpy(engine->predicted_prefix.data() + n_prefix,
                    engine->cur_draft_tokens.data(),
                    (size_t) n_draft * sizeof(llama_token));
        bg_launched = engine->submit_bg_job(
                engine->predicted_prefix.data(),
                (int32_t) engine->predicted_prefix.size(),
                n_past + n_draft,
                1 + prefetch_gamma,
                stochastic);
    }

    // Step 4: Run target verification concurrently on the calling thread.
    engine->target_logits.resize((size_t) n_verify * (size_t) n_vocab);
    const auto tv0 = steady_clock::now();
    const bool ver_ok = engine->verify_fn(
            engine->verify_tokens.data(),
            n_verify,
            n_past,
            engine->target_logits.data(),
            engine->user_data);
    const auto tv1 = steady_clock::now();
    const double verify_ms = elapsed_ms(tv0, tv1);

    if (!ver_ok) {
        if (bg_launched) {
            engine->cancel_and_drain();
        }
        return false;
    }

    // Step 5: Exact verification of draft tokens [0 .. n_draft - 1] FIRST so any rejection
    // (especially token 0 = pre-verify fast-reject!) immediately cancels the in-flight worker.
    int32_t n_accepted = 0;
    bool    rejected   = false;

    if (!stochastic) {
        for (int32_t i = 0; i < n_draft; ++i) {
            const float * row = engine->target_logits.data() + (size_t) i * (size_t) n_vocab;
            const llama_token t_tgt = argmax_row(row, n_vocab);
            if (engine->cur_draft_tokens[(size_t) i] == t_tgt) {
                out_emitted[n_accepted++] = t_tgt;
            } else {
                out_emitted[n_accepted] = t_tgt;
                rejected = true;
                break;
            }
        }
    } else {
        const bool has_valid_probs =
                engine->cur_draft_probs.size() >= (size_t) n_draft * (size_t) n_vocab;
        for (int32_t i = 0; i < n_draft; ++i) {
            const float * row = engine->target_logits.data() + (size_t) i * (size_t) n_vocab;
            softmax_row_d(row, n_vocab, engine->cfg.temperature, engine->scratch_p);
            const llama_token x = engine->cur_draft_tokens[(size_t) i];
            if (x < 0 || x >= n_vocab || !has_valid_probs) {
                out_emitted[n_accepted] = sample_discrete_d(
                        engine->scratch_p.data(), n_vocab, &engine->rng_state);
                rejected = true;
                break;
            }
            const float * q_row = engine->cur_draft_probs.data() + (size_t) i * (size_t) n_vocab;
            const double p_x = engine->scratch_p[(size_t) x];
            const double q_x = (double) q_row[x];
            if (!(q_x > 0.0) || !std::isfinite(q_x)) {
                out_emitted[n_accepted] = sample_discrete_d(
                        engine->scratch_p.data(), n_vocab, &engine->rng_state);
                rejected = true;
                break;
            }
            const double r = std::min(1.0, p_x / q_x);
            const double u = rng_next_uniform01(&engine->rng_state);
            if (u < r) {
                out_emitted[n_accepted++] = x;
            } else {
                out_emitted[n_accepted] = sample_residual_d(
                        engine->scratch_p.data(), q_row, n_vocab, &engine->rng_state, engine->scratch_res);
                rejected = true;
                break;
            }
        }
    }

    const bool pre_verify_reject = (n_draft > 0 && n_accepted == 0);
    bool post_verify_hit = false;
    double bg_draft_ms   = 0.0;
    bool bg_cancelled    = false;

    if (rejected) {
        // Immediate cancel on rejection (especially pre-verify token-0 fast-reject).
        if (bg_launched) {
            if (engine->cfg.enable_pre_verify_cancel || !pre_verify_reject) {
                engine->cancel_flag.store(true, std::memory_order_release);
            }
            {
                std::unique_lock<std::mutex> lk(engine->mu);
                engine->job_pending = false;
                engine->job_ready   = false;
                engine->job_gen++;
                engine->cv_done.wait(lk, [&]() { return !engine->job_running; });
                bg_draft_ms = engine->bg_out_ms;
                engine->bg_out_tokens.clear();
                engine->bg_out_probs.clear();
                engine->bg_out_ok = false;
            }
            bg_cancelled = true;
        }
    } else {
        // All n_draft tokens accepted! Collect background post-verify draft (if launched)
        // and perform exact lossless post-verification of slot 0 against target row n_draft.
        std::vector<llama_token> bg_toks;
        std::vector<float>            bg_probs;
        bool                          bg_has_res = false;

        if (bg_launched) {
            std::unique_lock<std::mutex> lk(engine->mu);
            engine->cv_done.wait(lk, [&]() { return !engine->job_running && !engine->job_pending; });
            bg_draft_ms = engine->bg_out_ms;
            if (engine->job_ready && engine->bg_out_ok && !engine->bg_out_tokens.empty()) {
                bg_toks.swap(engine->bg_out_tokens);
                if (stochastic) {
                    bg_probs.swap(engine->bg_out_probs);
                }
                bg_has_res = true;
            }
            engine->job_ready = false;
            engine->bg_out_ok = false;
        }

        const float * bonus_row = engine->target_logits.data() + (size_t) n_draft * (size_t) n_vocab;

        if (bg_has_res) {
            const llama_token b_hat = bg_toks[0];
            if (!stochastic) {
                const llama_token t_bonus = argmax_row(bonus_row, n_vocab);
                out_emitted[n_accepted] = t_bonus;
                post_verify_hit = (b_hat == t_bonus);
            } else {
                softmax_row_d(bonus_row, n_vocab, engine->cfg.temperature, engine->scratch_p);
                const bool has_bg_probs = (bg_probs.size() >= (size_t) n_vocab);
                if (b_hat < 0 || b_hat >= n_vocab || !has_bg_probs) {
                    out_emitted[n_accepted] = sample_discrete_d(
                            engine->scratch_p.data(), n_vocab, &engine->rng_state);
                    post_verify_hit = false;
                } else {
                    const float * q_b = bg_probs.data();
                    const double p_bx = engine->scratch_p[(size_t) b_hat];
                    const double q_bx = (double) q_b[b_hat];
                    if (!(q_bx > 0.0) || !std::isfinite(q_bx)) {
                        out_emitted[n_accepted] = sample_discrete_d(
                                engine->scratch_p.data(), n_vocab, &engine->rng_state);
                        post_verify_hit = false;
                    } else {
                        const double r = std::min(1.0, p_bx / q_bx);
                        const double u = rng_next_uniform01(&engine->rng_state);
                        if (u < r) {
                            out_emitted[n_accepted] = b_hat;
                            post_verify_hit = true;
                        } else {
                            out_emitted[n_accepted] = sample_residual_d(
                                    engine->scratch_p.data(), q_b, n_vocab, &engine->rng_state, engine->scratch_res);
                            post_verify_hit = false;
                        }
                    }
                }
            }

            if (post_verify_hit && bg_toks.size() > 1) {
                // Zero-bubble handoff: cache slots [1..] for the next verify step.
                // In stochastic mode, only cache when matching draft probabilities are available.
                const size_t n_next = bg_toks.size() - 1;
                if (!stochastic) {
                    engine->cached_tokens.assign(bg_toks.begin() + 1, bg_toks.end());
                    engine->cached_probs.clear();
                    engine->cached_anchor = out_emitted[n_accepted];
                    engine->cached_n_past = n_past + n_draft + 1;
                    engine->cached_ready  = true;
                } else if (bg_probs.size() >= (1 + n_next) * (size_t) n_vocab) {
                    engine->cached_tokens.assign(bg_toks.begin() + 1, bg_toks.end());
                    engine->cached_probs.assign(
                            bg_probs.begin() + (ptrdiff_t) n_vocab,
                            bg_probs.begin() + (ptrdiff_t) ((1 + n_next) * (size_t) n_vocab));
                    engine->cached_anchor = out_emitted[n_accepted];
                    engine->cached_n_past = n_past + n_draft + 1;
                    engine->cached_ready  = true;
                } else {
                    engine->cached_tokens.clear();
                    engine->cached_probs.clear();
                    engine->cached_ready = false;
                }
            } else if (!post_verify_hit) {
                bg_cancelled = true;
            }
        } else {
            // No post-verify draft available -> emit exact target bonus token.
            if (!stochastic) {
                out_emitted[n_accepted] = argmax_row(bonus_row, n_vocab);
            } else {
                softmax_row_d(bonus_row, n_vocab, engine->cfg.temperature, engine->scratch_p);
                out_emitted[n_accepted] = sample_discrete_d(engine->scratch_p.data(), n_vocab, &engine->rng_state);
            }
            if (bg_launched) {
                bg_cancelled = true;
            }
        }
    }

    const int32_t n_emitted = 1 + n_accepted;

    // Step 6: Update adaptive gamma controller & telemetry under mutex.
    int32_t next_gamma = engine->current_gamma;
    {
        std::lock_guard<std::mutex> lk(engine->mu);
        engine->stats.total_steps++;
        engine->stats.total_drafted  += (uint64_t) n_draft;
        engine->stats.total_accepted += (uint64_t) n_accepted;
        engine->stats.draft_time_ms  += fg_draft_ms + bg_draft_ms;
        engine->stats.verify_time_ms += verify_ms;
        if (pre_verify_reject) {
            engine->stats.pre_verify_rejects++;
        }
        if (post_verify_hit) {
            engine->stats.overlap_hits++;
            engine->stats.overlapped_ms += std::min(verify_ms, bg_draft_ms);
        } else if (bg_cancelled) {
            engine->stats.overlap_cancels++;
        }
        engine->stats.mean_accept_len = (double) engine->stats.total_accepted / (double) engine->stats.total_steps;
        next_gamma = engine->update_gamma(n_draft, n_accepted);
    }

    // Step 7: Optional commit / rollback callback.
    if (engine->commit_fn) {
        if (!engine->commit_fn(out_emitted, n_emitted, n_accepted, n_draft, n_past, engine->user_data)) {
            return false;
        }
    }

    if (out_result) {
        out_result->n_drafted         = n_draft;
        out_result->n_accepted        = n_accepted;
        out_result->n_emitted         = n_emitted;
        out_result->next_gamma        = next_gamma;
        out_result->used_overlap      = used_overlap;
        out_result->post_verify_hit   = post_verify_hit;
        out_result->pre_verify_reject = pre_verify_reject;
        out_result->draft_ms          = fg_draft_ms;
        out_result->verify_ms         = verify_ms;
    }

    return true;
}

// =================================================================================================
// 2. P-EAGLE Single-Pass Parallel Block Drafter
// =================================================================================================

struct llama_peagle_drafter {
    llama_peagle_config           cfg{};
    llama_peagle_forward_block_fn forward_fn = nullptr;
    void                             * user_data  = nullptr;

    uint64_t                rng_state = 42;
    llama_peagle_stats stats{};

    // Learned/donor position embeddings [block_size * n_embd]
    std::vector<float> pos_emb;

    // Optional rank-R Markov bigram coupling weights ([n_vocab * R] each)
    std::vector<float> markov_w1;
    std::vector<float> markov_w2;
    int32_t            markov_rank = 0;

    // Reusable scratch buffers
    std::vector<llama_token> block_tokens;
    std::vector<float>            block_queries;
    std::vector<float>            attn_mask;
    std::vector<float>            block_logits;
    std::vector<float>            coupled_logits;

    void init_default_pos_embeddings() {
        if (cfg.n_embd <= 0 || cfg.block_size <= 0) {
            pos_emb.clear();
            return;
        }
        pos_emb.resize((size_t) cfg.block_size * (size_t) cfg.n_embd, 0.0f);
        // Deterministic sinusoidal position queries for slots 0..K-1 (overrideable via set_pos_embeddings).
        for (int32_t pos = 0; pos < cfg.block_size; ++pos) {
            float * row = pos_emb.data() + (size_t) pos * (size_t) cfg.n_embd;
            for (int32_t d = 0; d < cfg.n_embd; ++d) {
                const double freq = std::pow(10000.0, -2.0 * (double) (d / 2) / (double) std::max<int32_t>(1, cfg.n_embd));
                const double ang  = (double) pos * freq;
                row[d] = (float) ((d % 2 == 0) ? std::sin(ang) : std::cos(ang));
            }
        }
    }
};

llama_peagle_config llama_peagle_config_default(
        int32_t n_vocab,
        int32_t n_embd,
        int32_t block_size) {
    llama_peagle_config cfg{};
    cfg.n_vocab             = n_vocab;
    cfg.n_embd              = n_embd;
    cfg.block_size          = block_size > 0 ? block_size : 8;
    cfg.mask_token          = 0;
    cfg.causal_block_mask   = true;
    cfg.use_markov_coupling = false;
    cfg.markov_rank         = 0;
    cfg.p_min               = 0.0f;
    cfg.temperature         = 0.0f;
    cfg.seed                = 42;
    return cfg;
}

struct llama_peagle_drafter * llama_peagle_create(
        const llama_peagle_config     * cfg,
        llama_peagle_forward_block_fn   forward_fn,
        void                               * user_data) {
    if (!cfg || cfg->n_vocab <= 0 || cfg->block_size <= 0 || !forward_fn) {
        return nullptr;
    }
    auto * d = new llama_peagle_drafter();
    d->cfg        = *cfg;
    d->forward_fn = forward_fn;
    d->user_data  = user_data;
    d->rng_state  = cfg->seed ? cfg->seed : UINT64_C(42);
    d->init_default_pos_embeddings();
    return d;
}

void llama_peagle_destroy(struct llama_peagle_drafter * drafter) {
    delete drafter;
}

void llama_peagle_reset(struct llama_peagle_drafter * drafter) {
    if (!drafter) {
        return;
    }
    drafter->rng_state = drafter->cfg.seed ? drafter->cfg.seed : UINT64_C(42);
    drafter->stats     = llama_peagle_stats{};
}

bool llama_peagle_set_pos_embeddings(
        struct llama_peagle_drafter * drafter,
        const float                      * pos_emb,
        int32_t                            n_positions,
        int32_t                            n_embd) {
    if (!drafter || !pos_emb || n_positions <= 0 || n_embd <= 0 || n_embd != drafter->cfg.n_embd) {
        return false;
    }
    const int32_t n_copy = std::min<int32_t>(n_positions, drafter->cfg.block_size);
    drafter->pos_emb.resize((size_t) drafter->cfg.block_size * (size_t) n_embd, 0.0f);
    std::memcpy(drafter->pos_emb.data(), pos_emb, (size_t) n_copy * (size_t) n_embd * sizeof(float));
    return true;
}

bool llama_peagle_set_markov_weights(
        struct llama_peagle_drafter * drafter,
        const float                      * w1,
        const float                      * w2,
        int32_t                            n_vocab,
        int32_t                            markov_rank) {
    if (!drafter || !w1 || !w2 || n_vocab != drafter->cfg.n_vocab || markov_rank <= 0) {
        return false;
    }
    const size_t n_el = (size_t) n_vocab * (size_t) markov_rank;
    drafter->markov_w1.assign(w1, w1 + n_el);
    drafter->markov_w2.assign(w2, w2 + n_el);
    drafter->markov_rank             = markov_rank;
    drafter->cfg.markov_rank         = markov_rank;
    drafter->cfg.use_markov_coupling = true;
    return true;
}

int32_t llama_peagle_draft_block(
        struct llama_peagle_drafter * drafter,
        llama_token                   anchor_token,
        const float                      * anchor_hidden,
        const llama_token           * donor_tokens,
        int32_t                            n_past,
        int32_t                            n_draft,
        llama_token                 * out_tokens,
        float                            * out_probs,
        float                            * out_top_probs) {
    if (!drafter || !drafter->forward_fn || !out_tokens || n_draft <= 0) {
        return 0;
    }

    const int32_t n_vocab = drafter->cfg.n_vocab;
    const int32_t n_embd  = drafter->cfg.n_embd;
    const int32_t K       = std::min<int32_t>(n_draft, drafter->cfg.block_size);
    const int32_t past    = std::max<int32_t>(0, n_past);

    const auto t0 = steady_clock::now();

    // 1. Build parallel block token inputs [anchor, donor_1/mask, ..., donor_{K-1}/mask].
    drafter->block_tokens.resize((size_t) K);
    drafter->block_tokens[0] = anchor_token;
    for (int32_t j = 1; j < K; ++j) {
        drafter->block_tokens[(size_t) j] = donor_tokens ? donor_tokens[j - 1] : drafter->cfg.mask_token;
    }

    // 2. Build block query embeddings [K * n_embd]: anchor_hidden + learned/donor pos_emb[j].
    const float * queries_ptr = nullptr;
    if (n_embd > 0) {
        drafter->block_queries.resize((size_t) K * (size_t) n_embd);
        for (int32_t j = 0; j < K; ++j) {
            float * dst = drafter->block_queries.data() + (size_t) j * (size_t) n_embd;
            const float * pe = drafter->pos_emb.data() + (size_t) j * (size_t) n_embd;
            if (anchor_hidden) {
                for (int32_t d = 0; d < n_embd; ++d) {
                    dst[d] = anchor_hidden[d] + pe[d];
                }
            } else {
                std::memcpy(dst, pe, (size_t) n_embd * sizeof(float));
            }
        }
        queries_ptr = drafter->block_queries.data();
    }

    // 3. Build causal prefix + (causal or bidirectional) block attention mask [K, past + K].
    const int32_t kv_len = past + K;
    drafter->attn_mask.resize((size_t) K * (size_t) kv_len);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int32_t j = 0; j < K; ++j) {
        float * row = drafter->attn_mask.data() + (size_t) j * (size_t) kv_len;
        // Full attention to committed prefix [0 .. past - 1]
        for (int32_t c = 0; c < past; ++c) {
            row[c] = 0.0f;
        }
        // Causal or bidirectional attention within the parallel block [past .. past + K - 1]
        for (int32_t b = 0; b < K; ++b) {
            row[past + b] = (!drafter->cfg.causal_block_mask || b <= j) ? 0.0f : neg_inf;
        }
    }

    // 4. Execute ONE batched forward pass for all K slots!
    drafter->block_logits.resize((size_t) K * (size_t) n_vocab);
    const bool ok = drafter->forward_fn(
            drafter->block_tokens.data(),
            queries_ptr,
            drafter->attn_mask.data(),
            past,
            K,
            drafter->block_logits.data(),
            drafter->user_data);
    drafter->stats.total_forward_calls++;
    if (!ok) {
        return -1;
    }

    // 5. Decode K tokens with optional low-rank Markov bigram coupling and fast top-1 / stochastic selection.
    const bool use_markov = drafter->cfg.use_markov_coupling &&
                            drafter->markov_rank > 0 &&
                            !drafter->markov_w1.empty() &&
                            !drafter->markov_w2.empty();
    if (use_markov) {
        drafter->coupled_logits.resize((size_t) n_vocab);
    }

    int32_t n_out = 0;
    llama_token prev_tok = std::clamp<llama_token>(anchor_token, 0, (llama_token) (n_vocab - 1));

    for (int32_t j = 0; j < K; ++j) {
        const float * base_row = drafter->block_logits.data() + (size_t) j * (size_t) n_vocab;
        const float * active_logits = base_row;

        if (use_markov) {
            const int32_t R = drafter->markov_rank;
            const float * e = drafter->markov_w1.data() + (size_t) prev_tok * (size_t) R;
            for (int32_t v = 0; v < n_vocab; ++v) {
                const float * w2_v = drafter->markov_w2.data() + (size_t) v * (size_t) R;
                float bias = 0.0f;
                for (int32_t r = 0; r < R; ++r) {
                    bias += e[r] * w2_v[r];
                }
                drafter->coupled_logits[(size_t) v] = base_row[v] + bias;
            }
            active_logits = drafter->coupled_logits.data();
        }

        llama_token tok = 0;
        float p_sel = 1.0f;

        if (drafter->cfg.temperature <= 0.0f) {
            const float p_min_step = (j > 0) ? drafter->cfg.p_min : 0.0f;
            const bool pass = llama_zaya_fast_top1(active_logits, n_vocab, p_min_step, &tok, &p_sel, nullptr);
            if (!pass) {
                break;
            }
            if (out_probs) {
                float * dst_p = out_probs + (size_t) j * (size_t) n_vocab;
                std::memset(dst_p, 0, (size_t) n_vocab * sizeof(float));
                dst_p[tok] = 1.0f;
            }
        } else {
            float * dst_p = out_probs ? (out_probs + (size_t) j * (size_t) n_vocab) : nullptr;
            std::vector<float> tmp_p;
            if (!dst_p && (out_top_probs || (j > 0 && drafter->cfg.p_min > 0.0f))) {
                tmp_p.resize((size_t) n_vocab);
                dst_p = tmp_p.data();
            }
            tok = llama_pearl_softmax_sample(
                    active_logits, n_vocab, drafter->cfg.temperature, &drafter->rng_state, dst_p);
            p_sel = dst_p ? dst_p[tok] : 1.0f;
            if (j > 0 && drafter->cfg.p_min > 0.0f && p_sel < drafter->cfg.p_min) {
                break;
            }
        }

        out_tokens[n_out] = tok;
        if (out_top_probs) {
            out_top_probs[n_out] = p_sel;
        }
        n_out++;
        prev_tok = std::clamp<llama_token>(tok, 0, (llama_token) (n_vocab - 1));
    }

    const auto t1 = steady_clock::now();
    drafter->stats.total_blocks++;
    drafter->stats.total_tokens_drafted += (uint64_t) n_out;
    drafter->stats.mean_block_len = (double) drafter->stats.total_tokens_drafted / (double) drafter->stats.total_blocks;
    drafter->stats.total_draft_ms += elapsed_ms(t0, t1);

    return n_out;
}

int32_t llama_peagle_pearl_draft_adapter(
        const llama_token * prefix_tokens,
        int32_t                  n_prefix,
        int32_t                  n_past,
        int32_t                  n_draft,
        llama_token       * out_tokens,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data) {
    auto * drafter = static_cast<llama_peagle_drafter *>(user_data);
    if (!drafter || !prefix_tokens || n_prefix <= 0 || n_draft <= 0 || !out_tokens) {
        return 0;
    }
    if (llama_pearl_is_cancelled(cancel_token)) {
        return 0;
    }
    const llama_token anchor = prefix_tokens[n_prefix - 1];
    return llama_peagle_draft_block(
            drafter,
            anchor,
            nullptr,
            nullptr,
            n_past,
            n_draft,
            out_tokens,
            out_probs,
            nullptr);
}

void llama_peagle_get_stats(
        const struct llama_peagle_drafter * drafter,
        llama_peagle_stats                * out_stats) {
    if (!drafter || !out_stats) {
        return;
    }
    *out_stats = drafter->stats;
}

// =================================================================================================
// 3. ZAYA1.5 True Single-Forward Masked Verification Layout & Fast Top-1 Selection
// =================================================================================================

llama_zaya_sf_layout llama_zaya_sf_plan(
        int32_t          n_draft,
        int32_t          block_size,
        llama_token mask_token,
        llama_pos   n_past) {
    llama_zaya_sf_layout layout{};
    layout.mask_token   = mask_token;
    layout.pos_verify_0 = n_past;
    layout.pos_mask_0   = n_past;
    if (block_size < 3 || n_draft <= 0) {
        return layout;
    }
    const int32_t blk = block_size;
    // Clamp d <= blk - 2 so n_mask >= d + 2, ensuring llama_zaya_sf_hidden_range
    // succeeds even when all d drafts are accepted (n_accepted == d).
    const int32_t d   = std::clamp<int32_t>(n_draft, 1, std::max<int32_t>(1, blk - 2));
    const int32_t m   = std::min<int32_t>(blk, std::max<int32_t>(d + 2, 2 * d));

    layout.n_draft      = d;
    layout.n_verify     = 1 + d;
    layout.n_mask       = m;
    layout.total_tokens = layout.n_verify + layout.n_mask;
    layout.pos_mask_0   = n_past + layout.n_verify;
    return layout;
}

int32_t llama_zaya_sf_build_batch(
        const llama_zaya_sf_layout * layout,
        llama_token                  id_last,
        const llama_token          * draft_tokens,
        int32_t                           n_draft_actual,
        llama_token                * out_tokens,
        llama_pos                  * out_positions,
        int8_t                          * out_logits_mask) {
    if (!layout || layout->n_verify <= 0 || layout->total_tokens <= 0 || !out_tokens) {
        return 0;
    }

    // Row 0: anchor token (id_last)
    out_tokens[0] = id_last;
    if (out_positions) {
        out_positions[0] = layout->pos_verify_0;
    }
    if (out_logits_mask) {
        out_logits_mask[0] = 1;
    }

    // Rows 1..n_draft: candidate drafts (padded with mask_token when n_draft_actual < n_draft
    // so the batch size remains strictly constant across steps and CUDA/HIP graphs never disable).
    const int32_t n_copy = (draft_tokens && n_draft_actual > 0)
            ? std::min<int32_t>(n_draft_actual, layout->n_draft)
            : 0;
    for (int32_t i = 0; i < layout->n_draft; ++i) {
        const int32_t row = 1 + i;
        out_tokens[row] = (i < n_copy) ? draft_tokens[i] : layout->mask_token;
        if (out_positions) {
            out_positions[row] = layout->pos_verify_0 + row;
        }
        if (out_logits_mask) {
            out_logits_mask[row] = 1;
        }
    }

    // Rows n_verify..total_tokens-1: ephemeral bidirectional MASK canvas (logits=0, hidden only).
    for (int32_t m = 0; m < layout->n_mask; ++m) {
        const int32_t row = layout->n_verify + m;
        out_tokens[row] = layout->mask_token;
        if (out_positions) {
            out_positions[row] = layout->pos_mask_0 + m;
        }
        if (out_logits_mask) {
            out_logits_mask[row] = 0;
        }
    }

    return layout->total_tokens;
}

bool llama_zaya_sf_hidden_range(
        const llama_zaya_sf_layout * layout,
        int32_t                           n_accepted,
        int32_t                         * out_row_start,
        int32_t                         * out_n_avail) {
    if (!layout || n_accepted < 0 || n_accepted > layout->n_draft) {
        return false;
    }
    const int32_t row0 = layout->n_verify + n_accepted + 1;
    if (row0 >= layout->total_tokens) {
        return false;
    }
    const int32_t n_avail = std::min<int32_t>(layout->n_draft, layout->total_tokens - row0);
    if (n_avail <= 0) {
        return false;
    }
    if (out_row_start) {
        *out_row_start = row0;
    }
    if (out_n_avail) {
        *out_n_avail = n_avail;
    }
    return true;
}

int32_t llama_zaya_sf_extract_hidden(
        const llama_zaya_sf_layout * layout,
        const float                     * all_hidden,
        int32_t                           n_embd,
        int32_t                           n_accepted,
        float                           * out_hidden) {
    if (!layout || !all_hidden || !out_hidden || n_embd <= 0) {
        return 0;
    }
    int32_t row0    = 0;
    int32_t n_avail = 0;
    if (!llama_zaya_sf_hidden_range(layout, n_accepted, &row0, &n_avail)) {
        return 0;
    }
    const float * src = all_hidden + (size_t) row0 * (size_t) n_embd;
    std::memcpy(out_hidden, src, (size_t) n_avail * (size_t) n_embd * sizeof(float));
    return n_avail;
}

bool llama_zaya_fast_top1(
        const float      * logits,
        int32_t            n_vocab,
        float              p_min,
        llama_token * out_token,
        float            * out_prob,
        uint64_t         * out_exp_calls) {
    if (!logits || n_vocab <= 0 || !out_token) {
        if (out_exp_calls) {
            *out_exp_calls = 0;
        }
        return false;
    }

    int32_t best       = 0;
    float   max_l      = -std::numeric_limits<float>::infinity();
    bool    found_finite = false;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float lv = logits[v];
        if (std::isfinite(lv) && (!found_finite || lv > max_l)) {
            max_l        = lv;
            best         = v;
            found_finite = true;
        }
    }

    *out_token = (llama_token) best;

    if (!found_finite) {
        if (out_prob) {
            *out_prob = 0.0f;
        }
        if (out_exp_calls) {
            *out_exp_calls = 0;
        }
        return p_min <= 0.0f;
    }

    // Greedy fast path (p_min <= 0): zero std::exp() calls!
    if (p_min <= 0.0f) {
        if (out_prob) {
            *out_prob = 1.0f;
        }
        if (out_exp_calls) {
            *out_exp_calls = 0;
        }
        return true;
    }

    // Thresholded early-exit top-1 probability check:
    // p_top = 1 / sum_v exp(logits[v] - max_l) >= p_min  <=>  sum_exp <= 1 / p_min.
    // Logits <= max_l - 20 contribute < 2.1e-9 each and are skipped without calling std::exp.
    const double inv_p_min = 1.0 / (double) std::min<float>(p_min, 1.0f);
    const float  cutoff    = max_l - 20.0f;
    double       sum_exp   = 1.0; // exact contribution of v == best (exp(0) == 1)
    uint64_t     exp_calls = 0;

    for (int32_t v = 0; v < n_vocab; ++v) {
        if (v == best) {
            continue;
        }
        const float lv = logits[v];
        if (std::isfinite(lv) && lv > cutoff) {
            sum_exp += std::exp((double) lv - (double) max_l);
            exp_calls++;
            if (sum_exp > inv_p_min) {
                if (out_prob) {
                    *out_prob = (float) (1.0 / sum_exp);
                }
                if (out_exp_calls) {
                    *out_exp_calls = exp_calls;
                }
                return false;
            }
        }
    }

    const float p_top = (float) (1.0 / sum_exp);
    if (out_prob) {
        *out_prob = p_top;
    }
    if (out_exp_calls) {
        *out_exp_calls = exp_calls;
    }
    return p_top >= p_min;
}

} // extern "C"

// =================================================================================================
// 4. SD-HC + Mirror-SD Asynchronous Heterogeneous Draft-Verify Pipeline
// =================================================================================================

namespace {

inline int32_t sdhc_select_uncertain_pos(
        const llama_token * tokens,
        const llama_token * alt_tokens,
        const float            * confidences,
        int32_t                  n_draft,
        int32_t                  n_vocab) {
    if (!tokens || !alt_tokens || !confidences || n_draft <= 0 || n_vocab <= 0) {
        return -1;
    }
    int32_t best_pos  = -1;
    float   best_conf = 2.0f;
    for (int32_t i = 0; i < n_draft; ++i) {
        const llama_token alt = alt_tokens[i];
        if (alt < 0 || alt >= n_vocab || alt == tokens[i]) {
            continue;
        }
        const float c = std::isfinite(confidences[i]) ? confidences[i] : 1.0f;
        if (best_pos < 0 || c < best_conf) {
            best_conf = c;
            best_pos  = i;
        }
    }
    return best_pos;
}

inline void sdhc_pin_worker_thread(llama_sdhc_lane lane, int32_t cpu_pin_threads) {
#if defined(__linux__) && defined(_GNU_SOURCE)
    if (cpu_pin_threads <= 0 || lane != LLAMA_SDHC_LANE_CPU_AVX512) {
        return;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return;
    }
    std::vector<int> avail;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &allowed)) {
            avail.push_back(cpu);
        }
    }
    if (avail.size() <= 1) {
        return;
    }
    // Prefer upper cores in the allowed mask so core 0 stays free for the GPU submission thread.
    const int32_t count = std::min<int32_t>(cpu_pin_threads, (int32_t) avail.size());
    cpu_set_t pin_mask;
    CPU_ZERO(&pin_mask);
    const size_t start_idx = avail.size() - (size_t) count;
    for (size_t i = start_idx; i < avail.size(); ++i) {
        CPU_SET(avail[i], &pin_mask);
    }
    (void) pthread_setaffinity_np(pthread_self(), sizeof(pin_mask), &pin_mask);
#else
    (void) lane;
    (void) cpu_pin_threads;
#endif
}

struct sdhc_draft_branch_buf {
    bool                          valid           = false;
    llama_token              expected_anchor = -1;
    int32_t                       expected_n_past = -1;
    int32_t                       mirror_pos      = -1;
    size_t                        token_offset    = 0;
    double                        draft_ms        = 0.0;
    std::vector<llama_token> tokens;
    std::vector<llama_token> alt_tokens;
    std::vector<float>            confidences;
    std::vector<float>            probs;

    void clear_state() {
        valid           = false;
        expected_anchor = -1;
        expected_n_past = -1;
        mirror_pos      = -1;
        token_offset    = 0;
        draft_ms        = 0.0;
        tokens.clear();
        alt_tokens.clear();
        confidences.clear();
        probs.clear();
    }
};

struct sdhc_double_buf_slot {
    sdhc_draft_branch_buf primary;
    sdhc_draft_branch_buf mirror;
    std::atomic<bool>     primary_done{ true };
    std::atomic<bool>     all_done{ true };
    double                total_bg_ms = 0.0;

    void clear_state() {
        primary.clear_state();
        mirror.clear_state();
        primary_done.store(true, std::memory_order_relaxed);
        all_done.store(true, std::memory_order_relaxed);
        total_bg_ms = 0.0;
    }
};

enum sdhc_active_branch {
    SDHC_BRANCH_NONE    = 0,
    SDHC_BRANCH_PRIMARY = 1,
    SDHC_BRANCH_MIRROR  = 2,
};

} // namespace

struct llama_sdhc_pipeline {
    llama_sdhc_config    cfg{};
    llama_sdhc_draft_fn  draft_fn  = nullptr;
    llama_sdhc_verify_fn verify_fn = nullptr;
    llama_sdhc_commit_fn commit_fn = nullptr;
    void                    * user_data = nullptr;

    uint64_t              rng_state = 42;
    llama_sdhc_stats stats{};

    // Double-buffered slots: main GPU thread reads slots[active_slot] while background draft lane
    // writes slots[1 - active_slot] with zero data contention.
    sdhc_double_buf_slot slots[2];
    int                  active_slot   = 0;
    sdhc_active_branch   active_branch = SDHC_BRANCH_NONE;

    // Reusable caller-thread buffers (no per-step heap churn)
    std::vector<llama_token> verify_tokens;
    std::vector<float>            target_logits;
    std::vector<double>           scratch_p;
    std::vector<double>           scratch_res;
    std::vector<llama_token> scratch_pri_prefix;
    std::vector<llama_token> scratch_mir_prefix;

    // O(1) surgical KV-cache snapshot ring buffer (allocated once, zero realloc/scan)
    std::vector<llama_sdhc_kv_snapshot> kv_ring;
    llama_sdhc_kv_snapshot              kv_current{};
    uint64_t                                 kv_seq_gen    = 0;
    uint64_t                                 kv_ring_count = 0;

    // Background heterogeneous draft lane worker & synchronization
    std::thread             worker;
    mutable std::mutex      mu;
    std::condition_variable cv_job;
    std::condition_variable cv_done;
    std::atomic<bool>       cancel_primary_flag{ false };
    std::atomic<bool>       cancel_mirror_flag{ false };

    bool     shutdown    = false;
    bool     job_pending = false;
    bool     job_running = false;
    uint64_t job_gen     = 0;

    // Background dual-branch job descriptor (written under mu when worker is idle)
    int                           bg_target_slot        = 1;
    bool                          bg_need_probs         = false;
    std::vector<llama_token> bg_primary_prefix;
    int32_t                       bg_primary_n_past     = 0;
    int32_t                       bg_primary_n_draft    = 0;

    bool                          bg_has_mirror         = false;
    int32_t                       bg_mirror_pos         = -1;
    llama_token              bg_mirror_alt_token   = -1;
    std::vector<llama_token> bg_mirror_prefix;
    int32_t                       bg_mirror_n_past      = 0;
    int32_t                       bg_mirror_n_draft     = 0;

    void kv_push_snapshot_locked(int32_t n_past, int32_t draft_kv_pos, int32_t target_kv_pos) {
        kv_seq_gen++;
        kv_current.n_past        = n_past;
        kv_current.draft_kv_pos  = draft_kv_pos;
        kv_current.target_kv_pos = target_kv_pos;
        kv_current.seq_gen       = kv_seq_gen;
        if (!kv_ring.empty()) {
            const size_t idx = (size_t) (kv_seq_gen % (uint64_t) kv_ring.size());
            kv_ring[idx] = kv_current;
            kv_ring_count++;
        }
    }

    int32_t run_draft_into(
            sdhc_draft_branch_buf        & dst,
            const llama_token       * prefix,
            int32_t                        n_prefix,
            int32_t                        n_past,
            int32_t                        n_draft,
            bool                           is_mirror,
            bool                           need_probs,
            const std::atomic<bool>      * cancel_tok) {
        dst.valid           = false;
        dst.expected_anchor = -1;
        dst.expected_n_past = -1;
        dst.token_offset    = 0;
        dst.draft_ms        = 0.0;

        if (!draft_fn || !prefix || n_prefix <= 0 || n_draft <= 0) {
            dst.tokens.clear();
            dst.alt_tokens.clear();
            dst.confidences.clear();
            dst.probs.clear();
            return 0;
        }
        if (cancel_tok && cancel_tok->load(std::memory_order_acquire)) {
            dst.tokens.clear();
            dst.alt_tokens.clear();
            dst.confidences.clear();
            dst.probs.clear();
            return 0;
        }

        dst.tokens.assign((size_t) n_draft, 0);
        dst.alt_tokens.assign((size_t) n_draft, (llama_token) -1);
        dst.confidences.assign((size_t) n_draft, 1.0f);
        if (need_probs) {
            dst.probs.assign((size_t) n_draft * (size_t) cfg.n_vocab, 0.0f);
        } else {
            dst.probs.clear();
        }

        const auto t0 = steady_clock::now();
        const int32_t k = draft_fn(
                prefix,
                n_prefix,
                n_past,
                n_draft,
                cfg.lane,
                is_mirror,
                dst.tokens.data(),
                dst.alt_tokens.data(),
                dst.confidences.data(),
                need_probs ? dst.probs.data() : nullptr,
                cancel_tok,
                user_data);
        const auto t1 = steady_clock::now();
        dst.draft_ms = elapsed_ms(t0, t1);

        if (k <= 0 || (cancel_tok && cancel_tok->load(std::memory_order_acquire))) {
            dst.tokens.clear();
            dst.alt_tokens.clear();
            dst.confidences.clear();
            dst.probs.clear();
            return (k < 0) ? k : 0;
        }

        const int32_t clamped = std::min<int32_t>(k, n_draft);
        dst.tokens.resize((size_t) clamped);
        dst.alt_tokens.resize((size_t) clamped);
        dst.confidences.resize((size_t) clamped);
        if (need_probs) {
            dst.probs.resize((size_t) clamped * (size_t) cfg.n_vocab);
        }
        dst.valid = true;
        return clamped;
    }

    void worker_loop() {
        sdhc_pin_worker_thread(cfg.lane, cfg.cpu_pin_threads);

        for (;;) {
            int              slot_idx        = 0;
            bool             need_probs      = false;
            int32_t          pri_n_past      = 0;
            int32_t          pri_n_draft     = 0;
            bool             has_mirror      = false;
            int32_t          mir_pos         = -1;
            llama_token mir_alt         = -1;
            int32_t          mir_n_past      = 0;
            int32_t          mir_n_draft     = 0;

            {
                std::unique_lock<std::mutex> lk(mu);
                cv_job.wait(lk, [&]() { return shutdown || job_pending; });
                if (shutdown) {
                    break;
                }
                job_pending = false;
                job_running = true;
                slot_idx    = bg_target_slot;
                need_probs  = bg_need_probs;
                pri_n_past  = bg_primary_n_past;
                pri_n_draft = bg_primary_n_draft;
                has_mirror  = bg_has_mirror;
                mir_pos     = bg_mirror_pos;
                mir_alt     = bg_mirror_alt_token;
                mir_n_past  = bg_mirror_n_past;
                mir_n_draft = bg_mirror_n_draft;
            }

            sdhc_double_buf_slot & slot = slots[slot_idx];
            slot.primary.clear_state();
            slot.mirror.clear_state();

            double bg_ms = 0.0;

            // 1. Primary speculative continuation (assumes top-k prefix of step N accepts).
            if (pri_n_draft > 0 && !bg_primary_prefix.empty() &&
                !cancel_primary_flag.load(std::memory_order_acquire)) {
                (void) run_draft_into(
                        slot.primary,
                        bg_primary_prefix.data(),
                        (int32_t) bg_primary_prefix.size(),
                        pri_n_past,
                        pri_n_draft,
                        false,
                        need_probs,
                        &cancel_primary_flag);
                bg_ms += slot.primary.draft_ms;
            }
            slot.primary_done.store(true, std::memory_order_release);

            // 2. Mirror-SD fallback branch (assumes step N rejects at pos_uncertain -> alt_token).
            if (has_mirror && mir_n_draft > 0 && !bg_mirror_prefix.empty() &&
                !cancel_primary_flag.load(std::memory_order_acquire) &&
                !cancel_mirror_flag.load(std::memory_order_acquire)) {
                const int32_t km = run_draft_into(
                        slot.mirror,
                        bg_mirror_prefix.data(),
                        (int32_t) bg_mirror_prefix.size(),
                        mir_n_past,
                        mir_n_draft,
                        true,
                        need_probs,
                        &cancel_mirror_flag);
                if (km > 0) {
                    slot.mirror.mirror_pos      = mir_pos;
                    slot.mirror.expected_anchor = mir_alt;
                    slot.mirror.expected_n_past = mir_n_past;
                    slot.mirror.token_offset    = 0;
                }
                bg_ms += slot.mirror.draft_ms;
            }

            slot.total_bg_ms = bg_ms;

            {
                std::lock_guard<std::mutex> lk(mu);
                job_running = false;
                slot.all_done.store(true, std::memory_order_release);
            }
            cv_done.notify_all();
        }
    }

    void cancel_and_drain() {
        cancel_primary_flag.store(true, std::memory_order_release);
        cancel_mirror_flag.store(true, std::memory_order_release);
        std::unique_lock<std::mutex> lk(mu);
        job_pending = false;
        job_gen++;
        cv_done.wait(lk, [&]() { return !job_running; });
        slots[0].primary_done.store(true, std::memory_order_relaxed);
        slots[0].all_done.store(true, std::memory_order_relaxed);
        slots[1].primary_done.store(true, std::memory_order_relaxed);
        slots[1].all_done.store(true, std::memory_order_relaxed);
    }

    bool submit_dual_job(
            int                      target_slot,
            const llama_token * pri_prefix,
            int32_t                  pri_n_prefix,
            int32_t                  pri_n_past,
            int32_t                  pri_n_draft,
            bool                     has_mirror,
            int32_t                  mirror_pos,
            llama_token         mirror_alt_token,
            const llama_token * mir_prefix,
            int32_t                  mir_n_prefix,
            int32_t                  mir_n_past,
            int32_t                  mir_n_draft,
            bool                     need_probs) {
        if (!draft_fn || !pri_prefix || pri_n_prefix <= 0 || pri_n_draft <= 0) {
            return false;
        }
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return !job_running && !job_pending; });
        if (shutdown) {
            return false;
        }

        cancel_primary_flag.store(false, std::memory_order_release);
        cancel_mirror_flag.store(false, std::memory_order_release);

        bg_target_slot    = target_slot;
        bg_need_probs     = need_probs;
        bg_primary_prefix.assign(pri_prefix, pri_prefix + pri_n_prefix);
        bg_primary_n_past  = pri_n_past;
        bg_primary_n_draft = pri_n_draft;

        bg_has_mirror = has_mirror && mir_prefix && mir_n_prefix > 0 && mir_n_draft > 0;
        if (bg_has_mirror) {
            bg_mirror_pos       = mirror_pos;
            bg_mirror_alt_token = mirror_alt_token;
            bg_mirror_prefix.assign(mir_prefix, mir_prefix + mir_n_prefix);
            bg_mirror_n_past    = mir_n_past;
            bg_mirror_n_draft   = mir_n_draft;
        } else {
            bg_mirror_pos       = -1;
            bg_mirror_alt_token = -1;
            bg_mirror_prefix.clear();
            bg_mirror_n_past    = 0;
            bg_mirror_n_draft   = 0;
        }

        slots[target_slot].primary_done.store(false, std::memory_order_relaxed);
        slots[target_slot].all_done.store(false, std::memory_order_relaxed);
        slots[target_slot].total_bg_ms = 0.0;

        job_pending = true;
        job_gen++;
        lk.unlock();
        cv_job.notify_one();
        return true;
    }

    ~llama_sdhc_pipeline() {
        cancel_primary_flag.store(true, std::memory_order_release);
        cancel_mirror_flag.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            shutdown    = true;
            job_pending = false;
            job_gen++;
        }
        cv_job.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
    }
};

extern "C" {

llama_sdhc_config llama_sdhc_config_default(int32_t n_vocab) {
    llama_sdhc_config cfg{};
    cfg.n_vocab              = n_vocab;
    cfg.lane                 = LLAMA_SDHC_LANE_CPU_AVX512;
    cfg.enable_mirror_branch = true;
    cfg.enable_async_overlap = true;
    cfg.draft_block_size     = 8;
    cfg.max_rollback_depth   = 64;
    cfg.cpu_pin_threads      = 4;
    cfg.temperature          = 0.0f;
    cfg.seed                 = 42;
    return cfg;
}

const char * llama_sdhc_lane_name(llama_sdhc_lane lane) {
    switch (lane) {
        case LLAMA_SDHC_LANE_CPU_AVX512: return "cpu_avx512";
        case LLAMA_SDHC_LANE_XDNA_NPU:   return "xdna_npu";
        case LLAMA_SDHC_LANE_GPU_ASYNC:  return "gpu_async";
        default:                              return "unknown";
    }
}

struct llama_sdhc_pipeline * llama_sdhc_create(
        const llama_sdhc_config * cfg,
        llama_sdhc_draft_fn       draft_fn,
        llama_sdhc_verify_fn      verify_fn,
        llama_sdhc_commit_fn      commit_fn,
        void                         * user_data) {
    if (!cfg || cfg->n_vocab <= 0) {
        return nullptr;
    }

    auto * pipe = new llama_sdhc_pipeline();
    pipe->cfg       = *cfg;
    pipe->draft_fn  = draft_fn;
    pipe->verify_fn = verify_fn;
    pipe->commit_fn = commit_fn;
    pipe->user_data = user_data;

    if (pipe->cfg.draft_block_size < 1) {
        pipe->cfg.draft_block_size = 8;
    }
    if (pipe->cfg.max_rollback_depth < 1) {
        pipe->cfg.max_rollback_depth = 64;
    }
    if (pipe->cfg.cpu_pin_threads < 0) {
        pipe->cfg.cpu_pin_threads = 0;
    }
    pipe->rng_state = pipe->cfg.seed ? pipe->cfg.seed : UINT64_C(42);

    // Pre-allocate O(1) KV snapshot ring buffer once.
    pipe->kv_ring.resize((size_t) pipe->cfg.max_rollback_depth, llama_sdhc_kv_snapshot{});
    pipe->kv_current = llama_sdhc_kv_snapshot{ 0, 0, 0, 0 };

    // Pre-reserve double-buffered slot storage to eliminate steady-state allocations.
    const size_t max_blk = (size_t) pipe->cfg.draft_block_size + 2;
    for (int s = 0; s < 2; ++s) {
        pipe->slots[s].primary.tokens.reserve(max_blk);
        pipe->slots[s].primary.alt_tokens.reserve(max_blk);
        pipe->slots[s].primary.confidences.reserve(max_blk);
        pipe->slots[s].mirror.tokens.reserve(max_blk);
        pipe->slots[s].mirror.alt_tokens.reserve(max_blk);
        pipe->slots[s].mirror.confidences.reserve(max_blk);
    }

    if (pipe->cfg.enable_async_overlap && pipe->draft_fn) {
        pipe->worker = std::thread(&llama_sdhc_pipeline::worker_loop, pipe);
    }
    return pipe;
}

void llama_sdhc_destroy(struct llama_sdhc_pipeline * pipe) {
    delete pipe;
}

void llama_sdhc_reset(struct llama_sdhc_pipeline * pipe) {
    if (!pipe) {
        return;
    }
    pipe->cancel_and_drain();
    std::lock_guard<std::mutex> lk(pipe->mu);
    pipe->rng_state     = pipe->cfg.seed ? pipe->cfg.seed : UINT64_C(42);
    pipe->stats         = llama_sdhc_stats{};
    pipe->active_slot   = 0;
    pipe->active_branch = SDHC_BRANCH_NONE;
    pipe->slots[0].clear_state();
    pipe->slots[1].clear_state();
    pipe->kv_current    = llama_sdhc_kv_snapshot{ 0, 0, 0, 0 };
    pipe->kv_seq_gen    = 0;
    pipe->kv_ring_count = 0;
    std::fill(pipe->kv_ring.begin(), pipe->kv_ring.end(), llama_sdhc_kv_snapshot{});
}

bool llama_sdhc_kv_get_snapshot(
        const struct llama_sdhc_pipeline * pipe,
        llama_sdhc_kv_snapshot           * out_snap) {
    if (!pipe || !out_snap) {
        return false;
    }
    std::lock_guard<std::mutex> lk(pipe->mu);
    *out_snap = pipe->kv_current;
    return true;
}

bool llama_sdhc_kv_compute_rollback(
        const llama_sdhc_kv_snapshot * snap,
        int32_t                             new_n_past,
        llama_sdhc_kv_rollback       * out_rb) {
    if (!snap || !out_rb || new_n_past < 0) {
        return false;
    }
    const int32_t tgt_drop = (snap->target_kv_pos > new_n_past) ? (snap->target_kv_pos - new_n_past) : 0;
    const int32_t drf_drop = (snap->draft_kv_pos  > new_n_past) ? (snap->draft_kv_pos  - new_n_past) : 0;

    out_rb->new_n_past       = new_n_past;
    out_rb->cells_to_drop    = tgt_drop;
    out_rb->draft_cells_drop = drf_drop;
    out_rb->seq_gen          = snap->seq_gen + 1;
    out_rb->rolled_back      = (tgt_drop > 0 || drf_drop > 0);
    return true;
}

bool llama_sdhc_kv_rollback_to_gen(
        struct llama_sdhc_pipeline * pipe,
        uint64_t                          target_seq_gen,
        llama_sdhc_kv_rollback     * out_rb) {
    if (!pipe || !out_rb || target_seq_gen == 0 || pipe->kv_ring.empty()) {
        return false;
    }
    pipe->cancel_and_drain();
    std::lock_guard<std::mutex> lk(pipe->mu);
    if (pipe->kv_ring_count == 0 || target_seq_gen > pipe->kv_seq_gen) {
        return false;
    }
    const uint64_t cap = (uint64_t) pipe->kv_ring.size();
    const uint64_t oldest_gen = (pipe->kv_ring_count > cap) ? (pipe->kv_seq_gen - cap + 1) : 1;
    if (target_seq_gen < oldest_gen) {
        return false;
    }

    // Strict O(1) modular index lookup in fixed ring buffer (zero scan, zero allocation).
    const llama_sdhc_kv_snapshot & target_snap = pipe->kv_ring[(size_t) (target_seq_gen % cap)];
    if (target_snap.seq_gen != target_seq_gen) {
        return false;
    }

    llama_sdhc_kv_compute_rollback(&pipe->kv_current, target_snap.n_past, out_rb);
    pipe->kv_push_snapshot_locked(target_snap.n_past, target_snap.n_past, target_snap.n_past);
    out_rb->seq_gen = pipe->kv_current.seq_gen;

    // Invalidate speculative double-buffer drafts after an external historical rollback.
    pipe->active_branch = SDHC_BRANCH_NONE;
    pipe->slots[0].clear_state();
    pipe->slots[1].clear_state();

    if (out_rb->rolled_back) {
        pipe->stats.kv_rollbacks++;
        pipe->stats.kv_cells_dropped += (uint64_t) out_rb->cells_to_drop;
    }
    return true;
}

void llama_sdhc_get_stats(
        const struct llama_sdhc_pipeline * pipe,
        llama_sdhc_stats                 * out_stats) {
    if (!pipe || !out_stats) {
        return;
    }
    std::lock_guard<std::mutex> lk(pipe->mu);
    *out_stats = pipe->stats;
}

bool llama_sdhc_step(
        struct llama_sdhc_pipeline * pipe,
        const llama_token          * prefix,
        int32_t                           n_prefix,
        int32_t                           n_past,
        llama_token                * out_emitted,
        int32_t                           out_capacity,
        llama_sdhc_step_result     * out_result) {
    if (!pipe || !pipe->verify_fn || !prefix || n_prefix <= 0 || !out_emitted || out_capacity < 1) {
        return false;
    }

    const auto t_step0 = steady_clock::now();

    const int32_t          n_vocab    = pipe->cfg.n_vocab;
    const int32_t          block_k    = pipe->cfg.draft_block_size;
    const bool             stochastic = (pipe->cfg.temperature > 0.0f);
    const llama_token anchor     = prefix[n_prefix - 1];

    bool   used_overlap       = false;
    bool   used_mirror_branch = false;
    double fg_draft_ms        = 0.0;
    int32_t n_draft           = 0;

    sdhc_draft_branch_buf * cur_buf = nullptr;

    // Step 1: Consume ready draft from active double-buffer slot if (anchor, n_past) matches;
    // otherwise execute synchronous foreground draft on the configured lane.
    if (pipe->active_branch != SDHC_BRANCH_NONE) {
        sdhc_draft_branch_buf & cand = (pipe->active_branch == SDHC_BRANCH_PRIMARY)
                ? pipe->slots[pipe->active_slot].primary
                : pipe->slots[pipe->active_slot].mirror;
        if (cand.valid &&
            cand.expected_anchor == anchor &&
            cand.expected_n_past == n_past &&
            cand.tokens.size() > cand.token_offset) {
            used_overlap       = true;
            used_mirror_branch = (pipe->active_branch == SDHC_BRANCH_MIRROR);
            cur_buf            = &cand;
            const int32_t max_draft = (out_capacity > 1) ? (out_capacity - 1) : 0;
            n_draft            = std::min<int32_t>((int32_t) (cand.tokens.size() - cand.token_offset), max_draft);
        }
    }

    if (!cur_buf) {
        // Ensure background worker is idle so draft_fn is strictly single-threaded.
        pipe->cancel_and_drain();
        pipe->active_branch = SDHC_BRANCH_NONE;
        const int32_t max_draft = (out_capacity > 1) ? (out_capacity - 1) : 0;
        const int32_t req = std::min<int32_t>(block_k, max_draft);
        sdhc_draft_branch_buf & fg_buf = pipe->slots[pipe->active_slot].primary;
        fg_buf.clear_state();
        if (req > 0 && pipe->draft_fn) {
            pipe->cancel_primary_flag.store(false, std::memory_order_release);
            const int32_t k = pipe->run_draft_into(
                    fg_buf,
                    prefix,
                    n_prefix,
                    n_past,
                    req,
                    false,
                    stochastic,
                    &pipe->cancel_primary_flag);
            fg_draft_ms = fg_buf.draft_ms;
            if (k < 0) {
                return false;
            }
            n_draft = std::min<int32_t>(k, req);
            fg_buf.token_offset = 0;
        }
        cur_buf = &fg_buf;
    }

    const size_t             off        = cur_buf->token_offset;
    const llama_token * draft_toks = (n_draft > 0) ? (cur_buf->tokens.data() + off) : nullptr;
    const llama_token * draft_alts = (n_draft > 0 && cur_buf->alt_tokens.size() >= off + (size_t) n_draft)
            ? (cur_buf->alt_tokens.data() + off)
            : nullptr;
    const float            * draft_conf = (n_draft > 0 && cur_buf->confidences.size() >= off + (size_t) n_draft)
            ? (cur_buf->confidences.data() + off)
            : nullptr;
    const float            * draft_probs = (stochastic && n_draft > 0 &&
            cur_buf->probs.size() >= (off + (size_t) n_draft) * (size_t) n_vocab)
            ? (cur_buf->probs.data() + off * (size_t) n_vocab)
            : nullptr;

    // Step 2: Assemble verify batch [anchor, d_0 .. d_{n_draft-1}] for GPU main thread.
    const int32_t n_verify = 1 + n_draft;
    pipe->verify_tokens.resize((size_t) n_verify);
    pipe->verify_tokens[0] = anchor;
    for (int32_t i = 0; i < n_draft; ++i) {
        pipe->verify_tokens[(size_t) (i + 1)] = draft_toks[i];
    }

    // Step 3: Launch double-buffered async dual-branch draft for Step N+1 into inactive slot!
    //   - Primary branch: assumes top-k prefix [d_0..d_{n_draft-1}] accepts -> drafts [b_hat, next_0..next_{K-1}]
    //   - Mirror-SD branch: assumes rejection at pos_uncertain -> drafts [next_0..next_{K-1}] from alt_token
    const int write_slot          = 1 - pipe->active_slot;
    int32_t   planned_mirror_pos  = -1;
    llama_token planned_mirror_alt = -1;
    bool      bg_launched         = false;

    if (pipe->cfg.enable_async_overlap && n_draft > 0 && pipe->draft_fn) {
        pipe->scratch_pri_prefix.resize((size_t) n_prefix + (size_t) n_draft);
        std::memcpy(pipe->scratch_pri_prefix.data(), prefix, (size_t) n_prefix * sizeof(llama_token));
        std::memcpy(pipe->scratch_pri_prefix.data() + n_prefix, draft_toks, (size_t) n_draft * sizeof(llama_token));

        bool has_mirror = false;
        int32_t mir_n_past = 0;

        if (pipe->cfg.enable_mirror_branch && draft_alts && draft_conf) {
            planned_mirror_pos = sdhc_select_uncertain_pos(draft_toks, draft_alts, draft_conf, n_draft, n_vocab);
            if (planned_mirror_pos >= 0) {
                planned_mirror_alt = draft_alts[planned_mirror_pos];
                has_mirror         = true;
                pipe->scratch_mir_prefix.resize((size_t) n_prefix + (size_t) planned_mirror_pos + 1);
                std::memcpy(pipe->scratch_mir_prefix.data(), prefix, (size_t) n_prefix * sizeof(llama_token));
                if (planned_mirror_pos > 0) {
                    std::memcpy(pipe->scratch_mir_prefix.data() + n_prefix,
                                draft_toks,
                                (size_t) planned_mirror_pos * sizeof(llama_token));
                }
                pipe->scratch_mir_prefix[(size_t) n_prefix + (size_t) planned_mirror_pos] = planned_mirror_alt;
                mir_n_past = n_past + planned_mirror_pos + 1;
            }
        }

        bg_launched = pipe->submit_dual_job(
                write_slot,
                pipe->scratch_pri_prefix.data(),
                (int32_t) pipe->scratch_pri_prefix.size(),
                n_past + n_draft,
                1 + block_k,
                has_mirror,
                planned_mirror_pos,
                planned_mirror_alt,
                has_mirror ? pipe->scratch_mir_prefix.data() : nullptr,
                has_mirror ? (int32_t) pipe->scratch_mir_prefix.size() : 0,
                mir_n_past,
                block_k,
                stochastic);
    }

    // Step 4: Run GPU target verification concurrently on the main thread.
    pipe->target_logits.resize((size_t) n_verify * (size_t) n_vocab);
    const auto tv0 = steady_clock::now();
    const bool ver_ok = pipe->verify_fn(
            pipe->verify_tokens.data(),
            n_verify,
            n_past,
            pipe->target_logits.data(),
            pipe->user_data);
    const auto tv1 = steady_clock::now();
    const double verify_ms = elapsed_ms(tv0, tv1);

    if (!ver_ok) {
        if (bg_launched) {
            pipe->cancel_and_drain();
        }
        return false;
    }

    // Step 5: Exact lossless verification of draft tokens [0 .. n_draft - 1].
    int32_t n_accepted = 0;
    bool    rejected   = false;

    if (!stochastic) {
        for (int32_t i = 0; i < n_draft; ++i) {
            const float * row = pipe->target_logits.data() + (size_t) i * (size_t) n_vocab;
            const llama_token t_tgt = argmax_row(row, n_vocab);
            if (draft_toks[i] == t_tgt) {
                out_emitted[n_accepted++] = t_tgt;
            } else {
                out_emitted[n_accepted] = t_tgt;
                rejected = true;
                break;
            }
        }
    } else {
        for (int32_t i = 0; i < n_draft; ++i) {
            const float * row = pipe->target_logits.data() + (size_t) i * (size_t) n_vocab;
            softmax_row_d(row, n_vocab, pipe->cfg.temperature, pipe->scratch_p);
            const llama_token x = draft_toks[i];
            if (x < 0 || x >= n_vocab || !draft_probs) {
                out_emitted[n_accepted] = sample_discrete_d(
                        pipe->scratch_p.data(), n_vocab, &pipe->rng_state);
                rejected = true;
                break;
            }
            const float * q_row = draft_probs + (size_t) i * (size_t) n_vocab;
            const double p_x = pipe->scratch_p[(size_t) x];
            const double q_x = (double) q_row[x];
            if (!(q_x > 0.0) || !std::isfinite(q_x)) {
                out_emitted[n_accepted] = sample_discrete_d(
                        pipe->scratch_p.data(), n_vocab, &pipe->rng_state);
                rejected = true;
                break;
            }
            const double r = std::min(1.0, p_x / q_x);
            const double u = rng_next_uniform01(&pipe->rng_state);
            if (u < r) {
                out_emitted[n_accepted++] = x;
            } else {
                out_emitted[n_accepted] = sample_residual_d(
                        pipe->scratch_p.data(), q_row, n_vocab, &pipe->rng_state, pipe->scratch_res);
                rejected = true;
                break;
            }
        }
    }

    // Step 6: Resolve double-buffered async draft (Primary hit vs Mirror-SD hit vs Miss).
    bool   primary_hit        = false;
    bool   mirror_hit         = false;
    double tail_wait_ms       = 0.0;
    double step_hidden_ms     = 0.0;
    double bg_total_ms        = 0.0;

    int                next_active_slot   = pipe->active_slot;
    sdhc_active_branch next_active_branch = SDHC_BRANCH_NONE;

    if (!rejected) {
        // All n_draft tokens accepted! Check Primary continuation and post-verify slot 0 (bonus token).
        if (bg_launched) {
            // Mirror branch is no longer needed; cancel it if worker hasn't finished yet.
            pipe->cancel_mirror_flag.store(true, std::memory_order_release);
            if (!pipe->slots[write_slot].all_done.load(std::memory_order_acquire)) {
                const auto tw0 = steady_clock::now();
                std::unique_lock<std::mutex> lk(pipe->mu);
                pipe->cv_done.wait(lk, [&]() { return !pipe->job_running && !pipe->job_pending; });
                const auto tw1 = steady_clock::now();
                tail_wait_ms = elapsed_ms(tw0, tw1);
            }
            bg_total_ms = pipe->slots[write_slot].total_bg_ms;
        }

        const float * bonus_row = pipe->target_logits.data() + (size_t) n_draft * (size_t) n_vocab;
        sdhc_draft_branch_buf & pri_buf = pipe->slots[write_slot].primary;

        if (bg_launched && pri_buf.valid && !pri_buf.tokens.empty()) {
            const llama_token b_hat = pri_buf.tokens[0];
            if (!stochastic) {
                const llama_token t_bonus = argmax_row(bonus_row, n_vocab);
                out_emitted[n_accepted] = t_bonus;
                primary_hit = (b_hat == t_bonus);
            } else {
                softmax_row_d(bonus_row, n_vocab, pipe->cfg.temperature, pipe->scratch_p);
                const bool has_bg_probs = (pri_buf.probs.size() >= (size_t) n_vocab);
                if (b_hat < 0 || b_hat >= n_vocab || !has_bg_probs) {
                    out_emitted[n_accepted] = sample_discrete_d(
                            pipe->scratch_p.data(), n_vocab, &pipe->rng_state);
                    primary_hit = false;
                } else {
                    const float * q_b = pri_buf.probs.data();
                    const double p_bx = pipe->scratch_p[(size_t) b_hat];
                    const double q_bx = (double) q_b[b_hat];
                    if (!(q_bx > 0.0) || !std::isfinite(q_bx)) {
                        out_emitted[n_accepted] = sample_discrete_d(
                                pipe->scratch_p.data(), n_vocab, &pipe->rng_state);
                        primary_hit = false;
                    } else {
                        const double r = std::min(1.0, p_bx / q_bx);
                        const double u = rng_next_uniform01(&pipe->rng_state);
                        if (u < r) {
                            out_emitted[n_accepted] = b_hat;
                            primary_hit = true;
                        } else {
                            out_emitted[n_accepted] = sample_residual_d(
                                    pipe->scratch_p.data(), q_b, n_vocab, &pipe->rng_state, pipe->scratch_res);
                            primary_hit = false;
                        }
                    }
                }
            }

            if (primary_hit && pri_buf.tokens.size() > 1) {
                const bool probs_ok = !stochastic || (pri_buf.probs.size() >= pri_buf.tokens.size() * (size_t) n_vocab);
                if (probs_ok) {
                    pri_buf.expected_anchor = out_emitted[n_accepted];
                    pri_buf.expected_n_past = n_past + n_draft + 1;
                    pri_buf.token_offset    = 1;
                    next_active_slot        = write_slot;
                    next_active_branch      = SDHC_BRANCH_PRIMARY;
                    step_hidden_ms = std::min(verify_ms, std::max(0.0, pri_buf.draft_ms - tail_wait_ms));
                } else {
                    primary_hit = false;
                }
            } else {
                primary_hit = false;
            }
        } else {
            if (!stochastic) {
                out_emitted[n_accepted] = argmax_row(bonus_row, n_vocab);
            } else {
                softmax_row_d(bonus_row, n_vocab, pipe->cfg.temperature, pipe->scratch_p);
                out_emitted[n_accepted] = sample_discrete_d(
                        pipe->scratch_p.data(), n_vocab, &pipe->rng_state);
            }
        }
    } else {
        // Rejected at position `n_accepted` with target correction token `out_emitted[n_accepted]`.
        const bool mirror_candidate = bg_launched &&
                planned_mirror_pos >= 0 &&
                n_accepted == planned_mirror_pos &&
                out_emitted[n_accepted] == planned_mirror_alt;

        if (mirror_candidate) {
            if (!pipe->slots[write_slot].all_done.load(std::memory_order_acquire)) {
                const auto tw0 = steady_clock::now();
                std::unique_lock<std::mutex> lk(pipe->mu);
                pipe->cv_done.wait(lk, [&]() { return !pipe->job_running && !pipe->job_pending; });
                const auto tw1 = steady_clock::now();
                tail_wait_ms = elapsed_ms(tw0, tw1);
            }
            bg_total_ms = pipe->slots[write_slot].total_bg_ms;
            sdhc_draft_branch_buf & mir_buf = pipe->slots[write_slot].mirror;
            const bool probs_ok = !stochastic || (mir_buf.probs.size() >= mir_buf.tokens.size() * (size_t) n_vocab);
            if (mir_buf.valid && !mir_buf.tokens.empty() && probs_ok) {
                mirror_hit              = true;
                mir_buf.expected_anchor = out_emitted[n_accepted];
                mir_buf.expected_n_past = n_past + n_accepted + 1;
                mir_buf.token_offset    = 0;
                next_active_slot        = write_slot;
                next_active_branch      = SDHC_BRANCH_MIRROR;
                step_hidden_ms = std::min(verify_ms, std::max(0.0, mir_buf.draft_ms - tail_wait_ms));
            }
        } else if (bg_launched) {
            // Neither Primary nor Mirror can match -> abort worker promptly if still running.
            if (!pipe->slots[write_slot].all_done.load(std::memory_order_acquire)) {
                pipe->cancel_primary_flag.store(true, std::memory_order_release);
                pipe->cancel_mirror_flag.store(true, std::memory_order_release);
                const auto tw0 = steady_clock::now();
                std::unique_lock<std::mutex> lk(pipe->mu);
                pipe->cv_done.wait(lk, [&]() { return !pipe->job_running && !pipe->job_pending; });
                const auto tw1 = steady_clock::now();
                tail_wait_ms = elapsed_ms(tw0, tw1);
            }
            bg_total_ms = pipe->slots[write_slot].total_bg_ms;
        }
    }

    // Flip double-buffer pointer in O(1).
    pipe->active_slot   = next_active_slot;
    pipe->active_branch = next_active_branch;

    const int32_t n_emitted = 1 + n_accepted;

    // Step 7: O(1) Surgical KV-Cache Rollback Delta Computation & Ring Buffer Update.
    const int32_t target_kv_after_verify = n_past + 1 + n_draft;
    int32_t       draft_kv_before_commit = target_kv_after_verify;
    if (bg_launched) {
        draft_kv_before_commit = n_past + n_draft + 1 + block_k;
    }
    const int32_t new_n_past = n_past + n_emitted;

    llama_sdhc_kv_rollback kv_rb{};
    {
        std::lock_guard<std::mutex> lk(pipe->mu);
        llama_sdhc_kv_snapshot pre_commit_snap{};
        pre_commit_snap.n_past        = n_past;
        pre_commit_snap.draft_kv_pos  = draft_kv_before_commit;
        pre_commit_snap.target_kv_pos = target_kv_after_verify;
        pre_commit_snap.seq_gen       = pipe->kv_seq_gen;

        llama_sdhc_kv_compute_rollback(&pre_commit_snap, new_n_past, &kv_rb);
        // On Primary or Mirror hit, draft KV holds the retained lookahead continuation;
        // only on Miss does draft KV roll back to new_n_past.
        const int32_t committed_draft_kv = (primary_hit || mirror_hit)
                ? (new_n_past + block_k)
                : new_n_past;
        if (primary_hit || mirror_hit) {
            kv_rb.draft_cells_drop = 0;
            kv_rb.rolled_back      = (kv_rb.cells_to_drop > 0);
        }
        pipe->kv_push_snapshot_locked(new_n_past, committed_draft_kv, new_n_past);
        kv_rb.seq_gen = pipe->kv_current.seq_gen;
    }

    const auto t_step1 = steady_clock::now();
    const double step_wall_ms  = elapsed_ms(t_step0, t_step1);
    const double step_wait_ms  = fg_draft_ms + tail_wait_ms;

    // Step 8: Update telemetry under mutex.
    {
        std::lock_guard<std::mutex> lk(pipe->mu);
        pipe->stats.total_steps++;
        pipe->stats.total_drafted  += (uint64_t) n_draft;
        pipe->stats.total_accepted += (uint64_t) n_accepted;
        pipe->stats.total_emitted  += (uint64_t) n_emitted;
        if (primary_hit) {
            pipe->stats.overlap_hits++;
            pipe->stats.primary_overlap_hits++;
        } else if (mirror_hit) {
            pipe->stats.overlap_hits++;
            pipe->stats.mirror_branch_hits++;
        } else if (bg_launched) {
            pipe->stats.overlap_misses++;
        }
        if (kv_rb.rolled_back) {
            pipe->stats.kv_rollbacks++;
            pipe->stats.kv_cells_dropped += (uint64_t) kv_rb.cells_to_drop;
        }
        pipe->stats.draft_wait_ms   += step_wait_ms;
        pipe->stats.draft_hidden_ms += step_hidden_ms;
        pipe->stats.total_draft_ms  += fg_draft_ms + bg_total_ms;
        pipe->stats.total_verify_ms += verify_ms;
        pipe->stats.total_wall_ms   += step_wall_ms;
        pipe->stats.mean_accept_len  = (double) pipe->stats.total_accepted / (double) pipe->stats.total_steps;
        const double denom_lat       = pipe->stats.draft_hidden_ms + pipe->stats.draft_wait_ms;
        pipe->stats.hidden_latency_ratio = (denom_lat > 0.0) ? (pipe->stats.draft_hidden_ms / denom_lat) : 0.0;
        pipe->stats.effective_tok_per_sec = (pipe->stats.total_wall_ms > 0.0)
                ? ((double) pipe->stats.total_emitted / (pipe->stats.total_wall_ms * 1e-3))
                : 0.0;
    }

    // Step 9: Optional commit + surgical KV-rollback callback.
    if (pipe->commit_fn) {
        if (!pipe->commit_fn(out_emitted, n_emitted, n_accepted, n_draft, &kv_rb, pipe->user_data)) {
            return false;
        }
    }

    if (out_result) {
        out_result->n_drafted          = n_draft;
        out_result->n_accepted         = n_accepted;
        out_result->n_emitted          = n_emitted;
        out_result->pos_uncertain      = planned_mirror_pos;
        out_result->mirror_alt_token   = planned_mirror_alt;
        out_result->used_overlap       = used_overlap;
        out_result->used_mirror_branch = used_mirror_branch;
        out_result->primary_hit        = primary_hit;
        out_result->mirror_hit         = mirror_hit;
        out_result->draft_wait_ms      = step_wait_ms;
        out_result->draft_hidden_ms    = step_hidden_ms;
        out_result->verify_ms          = verify_ms;
        out_result->step_wall_ms       = step_wall_ms;
        out_result->kv_rollback        = kv_rb;
    }

    return true;
}

} // extern "C"
