#include "llama-saguaro.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

static constexpr size_t   kNumCacheShards       = 16;
static constexpr uint32_t kRollingWindowSize    = 16;
static constexpr uint32_t kBreakerCooldownSteps = 16;
static constexpr uint32_t kBreakerProbeSteps    = 4;
static constexpr size_t   kMaxPrefixWindow      = 64;

struct saguaro_key {
    uint64_t         prefix_hash;
    int32_t          verified_len;
    llama_token accepted_last_token;

    bool operator==(const saguaro_key & o) const {
        return prefix_hash == o.prefix_hash &&
               verified_len == o.verified_len &&
               accepted_last_token == o.accepted_last_token;
    }
};

struct saguaro_key_hash {
    size_t operator()(const saguaro_key & k) const noexcept {
        uint64_t h = k.prefix_hash;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.verified_len)) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.accepted_last_token)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};

struct saguaro_cancel_state {
    std::atomic<uint64_t> * active_gen = nullptr;
    uint64_t                my_gen     = 0;
};

struct saguaro_cache_shard {
    mutable std::mutex mu;
    using lru_list = std::list<std::pair<saguaro_key, llama_saguaro_tree>>;
    lru_list lru;
    std::unordered_map<saguaro_key, lru_list::iterator, saguaro_key_hash> map;
    size_t cap = 16;
};

struct saguaro_prefetch_job {
    uint64_t                                      gen = 0;
    uint64_t                                      prefix_hash = 0;
    int64_t                                       anchor_pos = -1;
    size_t                                        base_prefix_len = 0;
    int32_t                                       draft_step_horizon = 0;
    int32_t                                       max_branches_override = 0;
    std::vector<llama_token>                 prefix;
    std::vector<llama_token>                 draft;
    std::vector<llama_saguaro_candidate_alt> outcomes;
};

static bool str_contains_ci(const char * haystack, const char * needle) {
    if (!haystack || !needle || !needle[0]) {
        return false;
    }
    const size_t nlen = std::strlen(needle);
    for (const char * p = haystack; *p != '\0'; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] != '\0') {
            char a = p[i];
            char b = needle[i];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) break;
            ++i;
        }
        if (i == nlen) {
            return true;
        }
    }
    return false;
}

static inline uint32_t popcount16(uint16_t x) {
    uint32_t c = 0;
    while (x) {
        x &= static_cast<uint16_t>(x - 1u);
        ++c;
    }
    return c;
}

static inline uint64_t splitmix64(uint64_t h) {
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

} // anonymous namespace

struct llama_saguaro_engine {
    llama_saguaro_config            cfg{};
    enum llama_saguaro_overlap_mode resolved_mode = LLAMA_SAGUARO_OVERLAP_UNIFIED_BW_GUARDED;
    llama_saguaro_draft_fn          draft_fn      = nullptr;
    void                               * user_data     = nullptr;

    saguaro_cache_shard shards[kNumCacheShards];

    // Telemetry (lock-free atomics)
    std::atomic<uint64_t> lookups{0};
    std::atomic<uint64_t> cache_hits{0};
    std::atomic<uint64_t> cache_misses{0};
    std::atomic<uint64_t> host_fallbacks{0};
    std::atomic<uint64_t> prefetch_submitted{0};
    std::atomic<uint64_t> prefetch_completed{0};
    std::atomic<uint64_t> prefetch_cancelled{0};
    std::atomic<uint64_t> outcomes_populated{0};
    std::atomic<uint64_t> cache_evictions{0};
    std::atomic<uint32_t> active_entries{0};
    std::atomic<uint64_t> circuit_breaker_trips{0};
    std::atomic<uint64_t> prefetch_throttled{0};

    // Adaptive accept rate & hit-rate / latency circuit breaker state
    mutable std::mutex accept_mu;
    double   accept_rate_ema     = 0.65;
    uint16_t rolling_hits_mask   = 0u;
    uint32_t rolling_pos         = 0u;
    uint32_t rolling_count       = 0u;
    bool     breaker_open        = false;
    uint32_t breaker_cooldown    = 0u;
    uint32_t breaker_probe_rem   = 0u;
    double   ema_hit_step_us     = 0.0;
    double   ema_miss_step_us    = 0.0;
    uint64_t latency_obs_hits    = 0u;
    uint64_t latency_obs_misses  = 0u;
    double   ema_baseline_us     = 0.0;
    uint64_t baseline_obs        = 0u;
    double   hit_accept_ema      = 0.0;
    double   baseline_accept_ema = 0.0;
    uint64_t hit_accept_obs      = 0u;
    uint64_t baseline_accept_obs = 0u;

    // Async worker state
    std::atomic<uint64_t>   active_gen{1};
    std::mutex              work_mu;
    std::condition_variable work_cv;
    std::condition_variable idle_cv;
    bool                    stopping = false;
    bool                    has_pending_job = false;
    bool                    worker_busy = false;
    saguaro_prefetch_job    pending_job;
    std::thread             worker;

    int32_t base_fanout_budget() const {
        if (resolved_mode == LLAMA_SAGUARO_OVERLAP_UNIFIED_BW_GUARDED) {
            return std::max<int32_t>(2, cfg.fanout_branches / 2);
        }
        return cfg.fanout_branches;
    }

    // Record one lookup outcome into the 16-step rolling window and evaluate circuit breaker.
    void observe_lookup_outcome(bool hit) {
        std::lock_guard<std::mutex> lk(accept_mu);
        const uint16_t bit = static_cast<uint16_t>(1u << (rolling_pos & (kRollingWindowSize - 1u)));
        if (hit) {
            rolling_hits_mask = static_cast<uint16_t>(rolling_hits_mask | bit);
        } else {
            rolling_hits_mask = static_cast<uint16_t>(rolling_hits_mask & ~bit);
        }
        rolling_pos = (rolling_pos + 1u) & (kRollingWindowSize - 1u);
        if (rolling_count < kRollingWindowSize) {
            rolling_count++;
        }

        if (!cfg.enable_circuit_breaker) {
            breaker_open = false;
            return;
        }

        if (hit && breaker_open) {
            // Probe hit: recover smoothly and reopen pre-speculation.
            breaker_open      = false;
            breaker_cooldown  = 0u;
            breaker_probe_rem = 0u;
            return;
        }

        if (breaker_open) {
            if (breaker_cooldown > 0u) {
                breaker_cooldown--;
                if (breaker_cooldown == 0u) {
                    breaker_probe_rem = kBreakerProbeSteps;
                }
            } else if (breaker_probe_rem > 0u) {
                breaker_probe_rem--;
                if (breaker_probe_rem == 0u) {
                    // Probe failed to produce hits -> extend cooldown.
                    breaker_cooldown = kBreakerCooldownSteps;
                }
            }
            return;
        }

        if (rolling_count >= kRollingWindowSize) {
            const double hit_rate = static_cast<double>(popcount16(rolling_hits_mask)) /
                                    static_cast<double>(kRollingWindowSize);
            const double floor_rate = std::clamp<double>(cfg.min_hit_rate_threshold, 0.0, 0.95);

            bool latency_regressed = false;
            if (latency_obs_misses >= 8u && baseline_obs >= 4u && ema_baseline_us > 0.0) {
                // If miss/active step latency exceeds baseline by > 6% while hit rate is weak, trip.
                if (ema_miss_step_us > ema_baseline_us * 1.06 && hit_rate < 0.35) {
                    latency_regressed = true;
                }
            }

            if (hit_rate < floor_rate || latency_regressed) {
                breaker_open      = true;
                breaker_cooldown  = kBreakerCooldownSteps;
                breaker_probe_rem = 0u;
                circuit_breaker_trips.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    int32_t current_effective_fanout_locked() const {
        if (!cfg.enable_circuit_breaker || !breaker_open) {
            return base_fanout_budget();
        }
        if (breaker_cooldown == 0u && breaker_probe_rem > 0u) {
            return 1; // Lightweight single-branch probe
        }
        return 0; // Throttled: zero background work
    }

    void run_job(const saguaro_prefetch_job & job) {
        saguaro_cancel_state cstate{ &active_gen, job.gen };
        if (!draft_fn || job.outcomes.empty()) {
            return;
        }

        const int32_t max_nodes = std::clamp<int32_t>(cfg.max_tree_nodes, 2, LLAMA_SAGUARO_MAX_TREE_NODES);
        const int32_t d0        = std::clamp<int32_t>(cfg.max_draft_depth, 1, max_nodes - 1);
        const float   decay     = std::clamp<float>(cfg.fanout_decay, 0.25f, 1.0f);

        const int32_t budget = (job.max_branches_override > 0)
            ? job.max_branches_override
            : base_fanout_budget();
        const int32_t max_branches = std::min<int32_t>(static_cast<int32_t>(job.outcomes.size()), budget);
        if (max_branches <= 0) {
            return;
        }

        std::vector<llama_token> work_prefix;
        work_prefix.reserve(job.prefix.size() + job.draft.size() + 3u);

        llama_token out_toks[LLAMA_SAGUARO_MAX_TREE_NODES];
        float            out_probs[LLAMA_SAGUARO_MAX_TREE_NODES];

        const int32_t nd = static_cast<int32_t>(job.draft.size());

        for (int32_t b = 0; b < max_branches; ++b) {
            if (active_gen.load(std::memory_order_acquire) != job.gen) {
                prefetch_cancelled.fetch_add(1, std::memory_order_relaxed);
                return;
            }

            const auto & outcome = job.outcomes[static_cast<size_t>(b)];
            const int32_t vlen = std::clamp<int32_t>(outcome.verified_len, 0, nd);

            // Geometric fan-out depth allocation: D_b = max(1, floor(D_0 * decay^b))
            const int32_t depth_b = std::clamp<int32_t>(
                static_cast<int32_t>(std::floor(static_cast<float>(d0) * std::pow(decay, static_cast<float>(b)))),
                1,
                max_nodes - 1);

            work_prefix.assign(job.prefix.begin(), job.prefix.end());
            for (int32_t j = 0; j < vlen; ++j) {
                work_prefix.push_back(job.draft[static_cast<size_t>(j)]);
            }
            work_prefix.push_back(outcome.token);

            const size_t work_total_len = job.base_prefix_len + static_cast<size_t>(vlen) + 1u;

            // Detect spine-seeded outcome (e.g. full-accept seeded from draft[nd-1]):
            // Request 1 extra token so out_toks[0] acts as predicted bonus token and
            // out_toks[1..n_gen-1] populates the exact post-bonus turn T+1 cache entry!
            const bool is_spine_seed = (vlen < nd && outcome.token == job.draft[static_cast<size_t>(vlen)]);
            const int32_t req_depth  = is_spine_seed
                ? std::min<int32_t>(depth_b + 1, max_nodes - 1)
                : depth_b;

            std::memset(out_probs, 0, sizeof(float) * static_cast<size_t>(req_depth));
            const int32_t n_gen = draft_fn(
                    work_prefix.data(),
                    static_cast<int32_t>(work_prefix.size()),
                    req_depth,
                    out_toks,
                    out_probs,
                    &cstate,
                    user_data);

            if (active_gen.load(std::memory_order_acquire) != job.gen) {
                prefetch_cancelled.fetch_add(1, std::memory_order_relaxed);
                return;
            }

            if (n_gen > 0) {
                const int32_t n_use = std::min<int32_t>(n_gen, std::min<int32_t>(depth_b, max_nodes - 1));
                llama_saguaro_tree tree{};
                tree.n_nodes             = 1 + n_use;
                tree.tokens[0]           = outcome.token;
                tree.parents[0]          = -1;
                tree.depths[0]           = 0;
                tree.probs[0]            = 1.0f;
                tree.verified_len        = vlen;
                tree.accepted_last_token = outcome.token;
                tree.prefix_hash         = job.prefix_hash;

                for (int32_t i = 0; i < n_use; ++i) {
                    tree.tokens[1 + i]  = out_toks[i];
                    tree.parents[1 + i] = i;
                    tree.depths[1 + i]  = i + 1;
                    const float p = out_probs[i];
                    tree.probs[1 + i]   = (p > 0.0f && p <= 1.0f) ? p : 0.85f;
                }

                // Store under:
                //   1. Exact post-outcome prefix hash (hash_window(work_prefix, work_total_len), 0, outcome.token)
                //   2. Pre-verification (job.prefix_hash, vlen, outcome.token) for outcome-indexed callers
                //   3. Anchor-position + horizon key (when anchor_pos >= 0)
                const uint64_t post_hash = llama_saguaro_hash_prefix_window(
                        work_prefix.data(), work_prefix.size(), work_total_len);
                llama_saguaro_put(this, post_hash, 0, outcome.token, &tree);
                if (post_hash != job.prefix_hash || vlen != 0) {
                    llama_saguaro_put(this, job.prefix_hash, vlen, outcome.token, &tree);
                }
                if (job.anchor_pos >= 0) {
                    const int64_t next_anchor = job.anchor_pos + static_cast<int64_t>(vlen) + 1;
                    const uint64_t ahash = llama_saguaro_hash_anchor_outcome(
                            next_anchor, work_prefix.data(), work_prefix.size(), job.draft_step_horizon);
                    if (ahash != post_hash) {
                        llama_saguaro_put(this, ahash, 0, outcome.token, &tree);
                    }
                }
                outcomes_populated.fetch_add(1, std::memory_order_relaxed);

                // Bonus-shifted indexing for spine-seeded outcomes (e.g. full accept n_accepted == n_draft):
                // Target emits bonus token t_bonus == out_toks[0] after accepting draft[0..vlen],
                // so turn T+1 arrives with prefix = work_prefix || out_toks[0] and id_last = out_toks[0].
                const int32_t n_avail = std::min<int32_t>(n_gen, max_nodes - 1);
                if (is_spine_seed && n_avail >= 2) {
                    const llama_token bonus_tok = out_toks[0];
                    const int32_t n_shift = std::min<int32_t>(n_avail - 1, depth_b);
                    llama_saguaro_tree shifted{};
                    shifted.n_nodes             = 1 + n_shift;
                    shifted.tokens[0]           = bonus_tok;
                    shifted.parents[0]          = -1;
                    shifted.depths[0]           = 0;
                    shifted.probs[0]            = 1.0f;
                    shifted.verified_len        = vlen + 1;
                    shifted.accepted_last_token = bonus_tok;
                    shifted.prefix_hash         = job.prefix_hash;

                    for (int32_t i = 0; i < n_shift; ++i) {
                        shifted.tokens[1 + i]  = out_toks[1 + i];
                        shifted.parents[1 + i] = i;
                        shifted.depths[1 + i]  = i + 1;
                        const float p = out_probs[1 + i];
                        shifted.probs[1 + i]   = (p > 0.0f && p <= 1.0f) ? p : 0.85f;
                    }

                    work_prefix.push_back(bonus_tok);
                    const size_t shift_total_len = work_total_len + 1u;
                    const uint64_t shift_hash = llama_saguaro_hash_prefix_window(
                            work_prefix.data(), work_prefix.size(), shift_total_len);
                    llama_saguaro_put(this, shift_hash, 0, bonus_tok, &shifted);
                    llama_saguaro_put(this, job.prefix_hash, vlen + 1, bonus_tok, &shifted);
                    if (job.anchor_pos >= 0) {
                        const int64_t next_anchor = job.anchor_pos + static_cast<int64_t>(vlen) + 2;
                        const uint64_t ahash = llama_saguaro_hash_anchor_outcome(
                                next_anchor, work_prefix.data(), work_prefix.size(), job.draft_step_horizon);
                        if (ahash != shift_hash) {
                            llama_saguaro_put(this, ahash, 0, bonus_tok, &shifted);
                        }
                    }
                    outcomes_populated.fetch_add(1, std::memory_order_relaxed);
                }
            }

            if (resolved_mode == LLAMA_SAGUARO_OVERLAP_UNIFIED_BW_GUARDED &&
                cfg.bw_guard_yield_us > 0u && b + 1 < max_branches) {
                std::this_thread::sleep_for(std::chrono::microseconds(cfg.bw_guard_yield_us));
            }
        }

        prefetch_completed.fetch_add(1, std::memory_order_relaxed);
    }

    void worker_loop() {
        for (;;) {
            saguaro_prefetch_job job;
            {
                std::unique_lock<std::mutex> lk(work_mu);
                work_cv.wait(lk, [&]() { return stopping || has_pending_job; });
                if (stopping) {
                    return;
                }
                job = std::move(pending_job);
                has_pending_job = false;
                worker_busy = true;
            }

            run_job(job);

            {
                std::lock_guard<std::mutex> lk(work_mu);
                worker_busy = false;
                if (!has_pending_job) {
                    idle_cv.notify_all();
                }
            }
        }
    }
};

llama_saguaro_config llama_saguaro_config_default(void) {
    llama_saguaro_config cfg{};
    cfg.overlap_mode           = LLAMA_SAGUARO_OVERLAP_AUTO;
    cfg.fanout_branches        = 4;
    cfg.max_draft_depth        = 8;
    cfg.fanout_decay           = 0.72f;
    cfg.max_cache_entries      = 256u;
    cfg.max_tree_nodes         = 32;
    cfg.bw_guard_yield_us      = 25u;
    cfg.enable_circuit_breaker = true;
    cfg.min_hit_rate_threshold = 0.15f;
    return cfg;
}

const char * llama_saguaro_overlap_mode_name(enum llama_saguaro_overlap_mode mode) {
    switch (mode) {
        case LLAMA_SAGUARO_OVERLAP_AUTO:                  return "auto";
        case LLAMA_SAGUARO_OVERLAP_BLACKWELL_DUAL_STREAM: return "blackwell_dual_stream";
        case LLAMA_SAGUARO_OVERLAP_UNIFIED_BW_GUARDED:    return "unified_bw_guarded";
        case LLAMA_SAGUARO_OVERLAP_SYNC_ONLY:             return "sync_only";
        default:                                               return "unknown";
    }
}

enum llama_saguaro_overlap_mode llama_saguaro_resolve_overlap_mode(
        enum llama_saguaro_overlap_mode requested) {
    if (requested != LLAMA_SAGUARO_OVERLAP_AUTO) {
        return requested;
    }

    const char * env = std::getenv("LLAMA_SAGUARO_OVERLAP");
    if (!env || !env[0]) {
        env = std::getenv("LLAMA_SAGUARO_MODE");
    }
    if (env && env[0]) {
        if (std::strcmp(env, "blackwell") == 0 || std::strcmp(env, "dual_stream") == 0 ||
            std::strcmp(env, "blackwell_dual_stream") == 0) {
            return LLAMA_SAGUARO_OVERLAP_BLACKWELL_DUAL_STREAM;
        }
        if (std::strcmp(env, "unified") == 0 || std::strcmp(env, "unified_bw_guarded") == 0 ||
            std::strcmp(env, "bw_guarded") == 0) {
            return LLAMA_SAGUARO_OVERLAP_UNIFIED_BW_GUARDED;
        }
        if (std::strcmp(env, "sync") == 0 || std::strcmp(env, "sync_only") == 0) {
            return LLAMA_SAGUARO_OVERLAP_SYNC_ONLY;
        }
    }

    // Probe registered GPU backends to select discrete dual-stream vs unified-memory BW-guarded policy.
    if (ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA")) {
        const size_t n_dev = ggml_backend_reg_dev_count(cuda_reg);
        for (size_t i = 0; i < n_dev; ++i) {
            ggml_backend_dev_t dev = ggml_backend_reg_dev_get(cuda_reg, i);
            const char * desc = dev ? ggml_backend_dev_description(dev) : nullptr;
            // DGX Spark (GB10 / sm_121) has LPDDR5X unified memory -> BW-guarded!
            if (str_contains_ci(desc, "gb10") || str_contains_ci(desc, "spark")) {
                return LLAMA_SAGUARO_OVERLAP_UNIFIED_BW_GUARDED;
            }
            if (desc && desc[0] != '\0') {
                return LLAMA_SAGUARO_OVERLAP_BLACKWELL_DUAL_STREAM;
            }
        }
    }

    if (ggml_backend_reg_t amd_reg = ggml_backend_reg_by_name("KILN")) {
        const size_t n_dev = ggml_backend_reg_dev_count(amd_reg);
        for (size_t i = 0; i < n_dev; ++i) {
            ggml_backend_dev_t dev = ggml_backend_reg_dev_get(amd_reg, i);
            const char * desc = dev ? ggml_backend_dev_description(dev) : nullptr;
            // MI300X / MI325X (gfx942 / gfx950) discrete HBM -> dual-stream; Strix Halo (gfx1151) -> unified BW-guarded.
            if (str_contains_ci(desc, "gfx942") || str_contains_ci(desc, "gfx950") ||
                str_contains_ci(desc, "mi300") || str_contains_ci(desc, "mi325")) {
                return LLAMA_SAGUARO_OVERLAP_BLACKWELL_DUAL_STREAM;
            }
            return LLAMA_SAGUARO_OVERLAP_UNIFIED_BW_GUARDED;
        }
    }

    // Apple Silicon Metal / CPU hosts share unified memory -> BW-guarded by default.
    return LLAMA_SAGUARO_OVERLAP_UNIFIED_BW_GUARDED;
}

uint64_t llama_saguaro_hash_prefix_window(
        const llama_token * tail_tokens,
        size_t                   n_tail,
        size_t                   total_len) {
    uint64_t h = 14695981039346656037ULL;
    if (tail_tokens && n_tail > 0u && total_len > 0u) {
        const size_t use_n = std::min<size_t>(n_tail, kMaxPrefixWindow);
        const size_t start = n_tail - use_n;
        h ^= static_cast<uint64_t>(total_len);
        h *= 1099511628211ULL;
        for (size_t i = start; i < n_tail; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(tail_tokens[i]));
            h *= 1099511628211ULL;
        }
    }
    return splitmix64(h);
}

uint64_t llama_saguaro_hash_prefix(const llama_token * tokens, size_t n_tokens) {
    return llama_saguaro_hash_prefix_window(tokens, n_tokens, n_tokens);
}

uint64_t llama_saguaro_hash_anchor_outcome(
        int64_t                  anchor_pos,
        const llama_token * tail_tokens,
        size_t                   n_tail,
        int32_t                  draft_step_horizon) {
    // Key by (anchor_pos, local_suffix_hash[last 16 tokens], draft_step_horizon) so cache keys
    // remain invariant to leading prompt-prefix framing while preventing cross-sequence collisions.
    uint64_t h = 0x517cc1b727220a95ULL;
    h ^= static_cast<uint64_t>(anchor_pos) * 0x9e3779b97f4a7c15ULL;
    h *= 1099511628211ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(draft_step_horizon)) * 0xbf58476d1ce4e5b9ULL;
    h *= 1099511628211ULL;
    if (tail_tokens && n_tail > 0u) {
        const size_t use_n = std::min<size_t>(n_tail, 16u);
        const size_t start = n_tail - use_n;
        for (size_t i = start; i < n_tail; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(tail_tokens[i]));
            h *= 1099511628211ULL;
        }
    }
    return splitmix64(h);
}

struct llama_saguaro_engine * llama_saguaro_create(
        const llama_saguaro_config * cfg,
        llama_saguaro_draft_fn       draft_fn,
        void                            * user_data) {
    auto * eng = new llama_saguaro_engine();
    eng->cfg = cfg ? *cfg : llama_saguaro_config_default();
    eng->cfg.fanout_branches   = std::clamp<int32_t>(eng->cfg.fanout_branches, 1, LLAMA_SAGUARO_MAX_BRANCHES);
    eng->cfg.max_draft_depth   = std::clamp<int32_t>(eng->cfg.max_draft_depth, 1, LLAMA_SAGUARO_MAX_TREE_NODES - 1);
    eng->cfg.fanout_decay      = std::clamp<float>(eng->cfg.fanout_decay, 0.25f, 1.0f);
    eng->cfg.max_cache_entries = std::max<uint32_t>(eng->cfg.max_cache_entries, static_cast<uint32_t>(kNumCacheShards));
    eng->cfg.max_tree_nodes    = std::clamp<int32_t>(eng->cfg.max_tree_nodes, 2, LLAMA_SAGUARO_MAX_TREE_NODES);
    if (eng->cfg.min_hit_rate_threshold <= 0.0f && eng->cfg.enable_circuit_breaker) {
        eng->cfg.min_hit_rate_threshold = 0.15f;
    }

    if (const char * env_cb = std::getenv("LLAMA_SAGUARO_CIRCUIT_BREAKER")) {
        if (env_cb[0] == '0' || std::strcmp(env_cb, "false") == 0 || std::strcmp(env_cb, "off") == 0) {
            eng->cfg.enable_circuit_breaker = false;
        } else if (env_cb[0] == '1' || std::strcmp(env_cb, "true") == 0 || std::strcmp(env_cb, "on") == 0) {
            eng->cfg.enable_circuit_breaker = true;
        }
    }

    eng->resolved_mode = llama_saguaro_resolve_overlap_mode(eng->cfg.overlap_mode);
    eng->draft_fn      = draft_fn;
    eng->user_data     = user_data;

    const size_t base_cap = eng->cfg.max_cache_entries / kNumCacheShards;
    const size_t rem_cap  = eng->cfg.max_cache_entries % kNumCacheShards;
    for (size_t s = 0; s < kNumCacheShards; ++s) {
        eng->shards[s].cap = std::max<size_t>(1u, base_cap + (s < rem_cap ? 1u : 0u));
    }

    if (eng->resolved_mode != LLAMA_SAGUARO_OVERLAP_SYNC_ONLY && draft_fn != nullptr) {
        eng->worker = std::thread(&llama_saguaro_engine::worker_loop, eng);
    }

    return eng;
}

void llama_saguaro_destroy(struct llama_saguaro_engine * engine) {
    if (!engine) {
        return;
    }
    engine->active_gen.fetch_add(1, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lk(engine->work_mu);
        engine->stopping = true;
        engine->has_pending_job = false;
    }
    engine->work_cv.notify_all();
    if (engine->worker.joinable()) {
        engine->worker.join();
    }
    delete engine;
}

bool llama_saguaro_is_cancelled(const void * cancel_token) {
    if (!cancel_token) {
        return false;
    }
    const auto * cs = static_cast<const saguaro_cancel_state *>(cancel_token);
    if (!cs->active_gen) {
        return false;
    }
    return cs->active_gen->load(std::memory_order_acquire) != cs->my_gen;
}

void llama_saguaro_reset(struct llama_saguaro_engine * engine) {
    if (!engine) {
        return;
    }
    llama_saguaro_cancel_prefetch(engine);
    llama_saguaro_wait_idle(engine);
    for (size_t s = 0; s < kNumCacheShards; ++s) {
        std::lock_guard<std::mutex> lk(engine->shards[s].mu);
        engine->shards[s].map.clear();
        engine->shards[s].lru.clear();
    }
    engine->active_entries.store(0u, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(engine->accept_mu);
        engine->rolling_hits_mask  = 0u;
        engine->rolling_pos        = 0u;
        engine->rolling_count      = 0u;
        engine->breaker_open       = false;
        engine->breaker_cooldown   = 0u;
        engine->breaker_probe_rem  = 0u;
        engine->ema_hit_step_us    = 0.0;
        engine->ema_miss_step_us   = 0.0;
        engine->latency_obs_hits   = 0u;
        engine->latency_obs_misses = 0u;
        engine->ema_baseline_us     = 0.0;
        engine->baseline_obs        = 0u;
        engine->hit_accept_ema      = 0.0;
        engine->baseline_accept_ema = 0.0;
        engine->hit_accept_obs      = 0u;
        engine->baseline_accept_obs = 0u;
    }
}

bool llama_saguaro_put(
        struct llama_saguaro_engine * engine,
        uint64_t                           prefix_hash,
        int32_t                            verified_len,
        llama_token                   accepted_last_token,
        const llama_saguaro_tree    * tree) {
    if (!engine || !tree || tree->n_nodes < 2 || tree->n_nodes > LLAMA_SAGUARO_MAX_TREE_NODES) {
        return false;
    }
    const saguaro_key key{ prefix_hash, verified_len, accepted_last_token };
    const size_t shard_idx = saguaro_key_hash{}(key) & (kNumCacheShards - 1u);
    auto & shard = engine->shards[shard_idx];

    llama_saguaro_tree copy = *tree;
    copy.prefix_hash         = prefix_hash;
    copy.verified_len        = verified_len;
    copy.accepted_last_token = accepted_last_token;

    std::lock_guard<std::mutex> lk(shard.mu);
    auto it = shard.map.find(key);
    if (it != shard.map.end()) {
        it->second->second = copy;
        shard.lru.splice(shard.lru.begin(), shard.lru, it->second);
        return true;
    }

    if (shard.lru.size() >= shard.cap) {
        const auto & oldest = shard.lru.back();
        shard.map.erase(oldest.first);
        shard.lru.pop_back();
        engine->cache_evictions.fetch_add(1, std::memory_order_relaxed);
    } else {
        engine->active_entries.fetch_add(1u, std::memory_order_relaxed);
    }

    shard.lru.emplace_front(key, copy);
    shard.map.emplace(key, shard.lru.begin());
    return true;
}

static bool saguaro_lookup_shard_only(
        llama_saguaro_engine * engine,
        const saguaro_key         & key,
        llama_saguaro_tree   * out_tree) {
    const size_t shard_idx = saguaro_key_hash{}(key) & (kNumCacheShards - 1u);
    auto & shard = engine->shards[shard_idx];

    std::lock_guard<std::mutex> lk(shard.mu);
    auto it = shard.map.find(key);
    if (it == shard.map.end()) {
        return false;
    }

    shard.lru.splice(shard.lru.begin(), shard.lru, it->second);
    *out_tree = it->second->second;
    return true;
}

bool llama_saguaro_lookup(
        struct llama_saguaro_engine * engine,
        uint64_t                           prefix_hash,
        int32_t                            verified_len,
        llama_token                   accepted_last_token,
        llama_saguaro_tree          * out_tree) {
    if (!engine || !out_tree) {
        return false;
    }
    engine->lookups.fetch_add(1, std::memory_order_relaxed);

    const saguaro_key key{ prefix_hash, verified_len, accepted_last_token };
    if (saguaro_lookup_shard_only(engine, key, out_tree)) {
        engine->cache_hits.fetch_add(1, std::memory_order_relaxed);
        engine->observe_lookup_outcome(true);
        return true;
    }
    if (verified_len != 0) {
        const saguaro_key post_key{ prefix_hash, 0, accepted_last_token };
        if (saguaro_lookup_shard_only(engine, post_key, out_tree)) {
            engine->cache_hits.fetch_add(1, std::memory_order_relaxed);
            engine->observe_lookup_outcome(true);
            return true;
        }
    }

    engine->cache_misses.fetch_add(1, std::memory_order_relaxed);
    engine->host_fallbacks.fetch_add(1, std::memory_order_relaxed);
    engine->observe_lookup_outcome(false);
    return false;
}

bool llama_saguaro_lookup_outcome(
        struct llama_saguaro_engine * engine,
        int64_t                            anchor_pos,
        const llama_token           * tail_prefix,
        size_t                             n_tail_prefix,
        size_t                             total_prefix_len,
        uint64_t                           fallback_pre_hash,
        int32_t                            fallback_verified_len,
        llama_token                   accepted_last_token,
        int32_t                            draft_step_horizon,
        llama_saguaro_tree          * out_tree) {
    if (!engine || !out_tree) {
        return false;
    }
    engine->lookups.fetch_add(1, std::memory_order_relaxed);

    if (tail_prefix && n_tail_prefix > 0u) {
        if (anchor_pos >= 0) {
            const uint64_t ahash = llama_saguaro_hash_anchor_outcome(
                    anchor_pos, tail_prefix, n_tail_prefix, draft_step_horizon);
            const saguaro_key akey{ ahash, 0, accepted_last_token };
            if (saguaro_lookup_shard_only(engine, akey, out_tree)) {
                engine->cache_hits.fetch_add(1, std::memory_order_relaxed);
                engine->observe_lookup_outcome(true);
                return true;
            }
            if (draft_step_horizon != 0) {
                const uint64_t ahash0 = llama_saguaro_hash_anchor_outcome(
                        anchor_pos, tail_prefix, n_tail_prefix, 0);
                const saguaro_key akey0{ ahash0, 0, accepted_last_token };
                if (saguaro_lookup_shard_only(engine, akey0, out_tree)) {
                    engine->cache_hits.fetch_add(1, std::memory_order_relaxed);
                    engine->observe_lookup_outcome(true);
                    return true;
                }
            }
        }

        const size_t eff_len = (total_prefix_len > 0u) ? total_prefix_len : n_tail_prefix;
        const uint64_t post_hash = llama_saguaro_hash_prefix_window(tail_prefix, n_tail_prefix, eff_len);
        const saguaro_key post_key{ post_hash, 0, accepted_last_token };
        if (saguaro_lookup_shard_only(engine, post_key, out_tree)) {
            engine->cache_hits.fetch_add(1, std::memory_order_relaxed);
            engine->observe_lookup_outcome(true);
            return true;
        }
    }

    if (fallback_pre_hash != 0u) {
        const saguaro_key pre_key{ fallback_pre_hash, fallback_verified_len, accepted_last_token };
        if (saguaro_lookup_shard_only(engine, pre_key, out_tree)) {
            engine->cache_hits.fetch_add(1, std::memory_order_relaxed);
            engine->observe_lookup_outcome(true);
            return true;
        }
    }

    engine->cache_misses.fetch_add(1, std::memory_order_relaxed);
    engine->host_fallbacks.fetch_add(1, std::memory_order_relaxed);
    engine->observe_lookup_outcome(false);
    return false;
}

bool llama_saguaro_lookup_prefix(
        struct llama_saguaro_engine * engine,
        const llama_token           * full_prefix,
        size_t                             n_full_prefix,
        uint64_t                           fallback_pre_hash,
        int32_t                            fallback_verified_len,
        llama_token                   accepted_last_token,
        llama_saguaro_tree          * out_tree) {
    return llama_saguaro_lookup_outcome(
            engine,
            /*anchor_pos=*/ -1,
            full_prefix,
            n_full_prefix,
            n_full_prefix,
            fallback_pre_hash,
            fallback_verified_len,
            accepted_last_token,
            /*draft_step_horizon=*/ 0,
            out_tree);
}

bool llama_saguaro_prefetch_outcome_async(
        struct llama_saguaro_engine        * engine,
        int64_t                                   anchor_pos,
        const llama_token                  * tail_prefix,
        int32_t                                   n_tail_prefix,
        size_t                                    total_prefix_len,
        const llama_token                  * current_draft,
        int32_t                                   n_draft,
        int32_t                                   draft_step_horizon,
        const llama_saguaro_candidate_alt  * alts,
        int32_t                                   n_alts) {
    if (!engine || !engine->draft_fn || !tail_prefix || n_tail_prefix <= 0) {
        return false;
    }

    int32_t eff_fanout = 0;
    {
        std::lock_guard<std::mutex> lk(engine->accept_mu);
        eff_fanout = engine->current_effective_fanout_locked();
    }
    if (eff_fanout <= 0) {
        engine->prefetch_throttled.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    const int32_t nd = (current_draft && n_draft > 0) ? n_draft : 0;
    const int32_t max_b = std::min<int32_t>(engine->cfg.fanout_branches, eff_fanout);

    // Build ranked top-B verification outcomes (deduplicated by (verified_len, token)).
    // Prioritize:
    //   - Outcome 0: Full-accept (n_accepted == n_draft, either explicit bonus prediction or
    //     spine-seeded from draft[nd - 1] which populates the bonus-shifted entry)
    //   - Outcomes 1..B-1: Highest-probability partial-accept / correction-token alternatives
    std::vector<llama_saguaro_candidate_alt> ranked;
    ranked.reserve(static_cast<size_t>(std::max<int32_t>(0, n_alts)) + static_cast<size_t>(nd) + 2u);

    auto add_unique = [&](int32_t vlen, llama_token tok, float prob) {
        vlen = std::clamp<int32_t>(vlen, 0, nd);
        for (auto & existing : ranked) {
            if (existing.verified_len == vlen && existing.token == tok) {
                existing.prob = std::max(existing.prob, prob);
                return;
            }
        }
        ranked.push_back(llama_saguaro_candidate_alt{ vlen, tok, prob });
    };

    if (alts && n_alts > 0) {
        for (int32_t i = 0; i < n_alts; ++i) {
            add_unique(alts[i].verified_len, alts[i].token, alts[i].prob);
        }
        std::stable_sort(ranked.begin(), ranked.end(),
            [](const llama_saguaro_candidate_alt & a, const llama_saguaro_candidate_alt & b) {
                return a.prob > b.prob;
            });
    }

    // Ensure full-accept spine seed (vlen = nd - 1, token = draft[nd - 1]) is included so
    // bonus-shifted full-accept hits even without an explicit bonus prediction alt.
    if (nd > 0) {
        bool has_full_alt = false;
        for (const auto & r : ranked) {
            if (r.verified_len == nd) {
                has_full_alt = true;
                break;
            }
        }
        if (!has_full_alt) {
            const llama_saguaro_candidate_alt full_seed{ nd - 1, current_draft[nd - 1], 1.0f };
            bool already = false;
            for (const auto & r : ranked) {
                if (r.verified_len == full_seed.verified_len && r.token == full_seed.token) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                ranked.insert(ranked.begin(), full_seed);
            }
        }
    }

    // Fill any remaining fan-out budget with geometric partial-accept outcomes from current_draft.
    if (nd > 0 && static_cast<int32_t>(ranked.size()) < max_b) {
        for (int32_t k = nd; k >= 1; --k) {
            if (static_cast<int32_t>(ranked.size()) >= max_b) {
                break;
            }
            const float w = static_cast<float>(k) / static_cast<float>(nd);
            add_unique(k - 1, current_draft[k - 1], w);
        }
    }

    if (ranked.empty()) {
        add_unique(0, tail_prefix[n_tail_prefix - 1], 1.0f);
    }

    if (static_cast<int32_t>(ranked.size()) > max_b) {
        ranked.resize(static_cast<size_t>(max_b));
    }

    // Keep only the trailing kMaxPrefixWindow tokens for O(1) memory & copy time.
    const size_t n_in      = static_cast<size_t>(n_tail_prefix);
    const size_t keep_n    = std::min<size_t>(n_in, kMaxPrefixWindow);
    const size_t start_off = n_in - keep_n;
    const size_t eff_total = (total_prefix_len >= n_in) ? total_prefix_len : n_in;

    saguaro_prefetch_job job;
    job.gen                   = engine->active_gen.fetch_add(1, std::memory_order_acq_rel) + 1u;
    job.prefix_hash           = llama_saguaro_hash_prefix_window(tail_prefix + start_off, keep_n, eff_total);
    job.anchor_pos            = anchor_pos;
    job.base_prefix_len       = eff_total;
    job.draft_step_horizon    = draft_step_horizon;
    job.max_branches_override = max_b;
    job.prefix.assign(tail_prefix + start_off, tail_prefix + n_in);
    if (nd > 0) {
        job.draft.assign(current_draft, current_draft + nd);
    }
    job.outcomes = std::move(ranked);

    engine->prefetch_submitted.fetch_add(1, std::memory_order_relaxed);

    if (engine->resolved_mode == LLAMA_SAGUARO_OVERLAP_SYNC_ONLY || !engine->worker.joinable()) {
        engine->run_job(job);
        return true;
    }

    {
        std::lock_guard<std::mutex> lk(engine->work_mu);
        if (engine->has_pending_job) {
            engine->prefetch_cancelled.fetch_add(1, std::memory_order_relaxed);
        }
        engine->pending_job     = std::move(job);
        engine->has_pending_job = true;
    }
    engine->work_cv.notify_one();
    return true;
}

bool llama_saguaro_prefetch_async(
        struct llama_saguaro_engine        * engine,
        const llama_token                  * prefix,
        int32_t                                   n_prefix,
        const llama_token                  * current_draft,
        int32_t                                   n_draft,
        const llama_saguaro_candidate_alt  * alts,
        int32_t                                   n_alts) {
    return llama_saguaro_prefetch_outcome_async(
            engine,
            /*anchor_pos=*/ -1,
            prefix,
            n_prefix,
            (n_prefix > 0) ? static_cast<size_t>(n_prefix) : 0u,
            current_draft,
            n_draft,
            /*draft_step_horizon=*/ 0,
            alts,
            n_alts);
}

void llama_saguaro_cancel_prefetch(struct llama_saguaro_engine * engine) {
    if (!engine) {
        return;
    }
    engine->active_gen.fetch_add(1, std::memory_order_acq_rel);
    std::lock_guard<std::mutex> lk(engine->work_mu);
    if (engine->has_pending_job) {
        engine->has_pending_job = false;
        engine->prefetch_cancelled.fetch_add(1, std::memory_order_relaxed);
    }
}

void llama_saguaro_wait_idle(struct llama_saguaro_engine * engine) {
    if (!engine || !engine->worker.joinable()) {
        return;
    }
    std::unique_lock<std::mutex> lk(engine->work_mu);
    engine->idle_cv.wait(lk, [&]() { return !engine->has_pending_job && !engine->worker_busy; });
}

void llama_saguaro_observe_accept(
        struct llama_saguaro_engine * engine,
        int32_t                            n_drafted,
        int32_t                            n_accepted) {
    if (!engine || n_drafted <= 0) {
        return;
    }
    const double obs = std::clamp(static_cast<double>(n_accepted) / static_cast<double>(n_drafted), 0.0, 1.0);
    std::lock_guard<std::mutex> lk(engine->accept_mu);
    engine->accept_rate_ema = 0.75 * engine->accept_rate_ema + 0.25 * obs;
}

void llama_saguaro_observe_accept_source(
        struct llama_saguaro_engine * engine,
        int32_t                            n_drafted,
        int32_t                            n_accepted,
        bool                               was_saguaro_hit) {
    if (!engine || n_drafted <= 0) {
        return;
    }
    const double obs = std::clamp(static_cast<double>(n_accepted) / static_cast<double>(n_drafted), 0.0, 1.0);
    bool should_clear_cache = false;
    {
        std::lock_guard<std::mutex> lk(engine->accept_mu);
        engine->accept_rate_ema = 0.75 * engine->accept_rate_ema + 0.25 * obs;
        if (was_saguaro_hit) {
            engine->hit_accept_ema = (engine->hit_accept_obs == 0u)
                ? obs
                : (0.75 * engine->hit_accept_ema + 0.25 * obs);
            engine->hit_accept_obs++;
        } else {
            engine->baseline_accept_ema = (engine->baseline_accept_obs == 0u)
                ? obs
                : (0.75 * engine->baseline_accept_ema + 0.25 * obs);
            engine->baseline_accept_obs++;
        }

        // Acceptance-aware circuit breaker: if Saguaro hits degrade acceptance below 85%
        // of the fresh neural drafter's rolling acceptance, trip breaker without re-latching
        // on subsequent baseline observations during cooldown.
        if (engine->cfg.enable_circuit_breaker &&
            was_saguaro_hit &&
            !engine->breaker_open &&
            engine->hit_accept_obs >= 4u &&
            engine->baseline_accept_obs >= 4u &&
            engine->baseline_accept_ema > 0.05 &&
            engine->hit_accept_ema < 0.85 * engine->baseline_accept_ema) {
            engine->circuit_breaker_trips.fetch_add(1, std::memory_order_relaxed);
            engine->breaker_open      = true;
            engine->breaker_cooldown  = kBreakerCooldownSteps;
            engine->breaker_probe_rem = 0u;
            engine->hit_accept_obs    = 0u;
            should_clear_cache        = true;
        }
    }
    if (should_clear_cache) {
        for (size_t s = 0; s < kNumCacheShards; ++s) {
            std::lock_guard<std::mutex> lk(engine->shards[s].mu);
            engine->shards[s].map.clear();
            engine->shards[s].lru.clear();
        }
        engine->active_entries.store(0u, std::memory_order_relaxed);
    }
}

void llama_saguaro_observe_step_latency(
        struct llama_saguaro_engine * engine,
        double                             step_latency_us,
        bool                               was_hit) {
    if (!engine || !std::isfinite(step_latency_us) || step_latency_us <= 0.0) {
        return;
    }
    std::lock_guard<std::mutex> lk(engine->accept_mu);
    if (engine->breaker_open && engine->breaker_cooldown > 0u) {
        // Breaker closed to prefetch -> clean baseline step latency measurement!
        engine->ema_baseline_us = (engine->baseline_obs == 0u)
            ? step_latency_us
            : (0.80 * engine->ema_baseline_us + 0.20 * step_latency_us);
        engine->baseline_obs++;
        return;
    }
    if (was_hit) {
        engine->ema_hit_step_us = (engine->latency_obs_hits == 0u)
            ? step_latency_us
            : (0.80 * engine->ema_hit_step_us + 0.20 * step_latency_us);
        engine->latency_obs_hits++;
    } else {
        engine->ema_miss_step_us = (engine->latency_obs_misses == 0u)
            ? step_latency_us
            : (0.80 * engine->ema_miss_step_us + 0.20 * step_latency_us);
        engine->latency_obs_misses++;
        if (engine->baseline_obs < 4u) {
            // Seed initial baseline from earliest steps before overhead accumulates.
            engine->ema_baseline_us = (engine->baseline_obs == 0u)
                ? step_latency_us
                : (0.75 * engine->ema_baseline_us + 0.25 * step_latency_us);
            engine->baseline_obs++;
        }
    }
}

void llama_saguaro_get_stats(
        const struct llama_saguaro_engine * engine,
        llama_saguaro_stats               * out_stats) {
    if (!engine || !out_stats) {
        return;
    }
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->lookups              = engine->lookups.load(std::memory_order_relaxed);
    out_stats->cache_hits           = engine->cache_hits.load(std::memory_order_relaxed);
    out_stats->cache_misses         = engine->cache_misses.load(std::memory_order_relaxed);
    out_stats->host_fallbacks       = engine->host_fallbacks.load(std::memory_order_relaxed);
    out_stats->prefetch_submitted   = engine->prefetch_submitted.load(std::memory_order_relaxed);
    out_stats->prefetch_completed   = engine->prefetch_completed.load(std::memory_order_relaxed);
    out_stats->prefetch_cancelled   = engine->prefetch_cancelled.load(std::memory_order_relaxed);
    out_stats->outcomes_populated   = engine->outcomes_populated.load(std::memory_order_relaxed);
    out_stats->cache_evictions      = engine->cache_evictions.load(std::memory_order_relaxed);
    out_stats->active_cache_entries = engine->active_entries.load(std::memory_order_relaxed);
    out_stats->max_cache_entries    = engine->cfg.max_cache_entries;
    out_stats->resolved_mode        = engine->resolved_mode;
    out_stats->circuit_breaker_trips = engine->circuit_breaker_trips.load(std::memory_order_relaxed);
    out_stats->prefetch_throttled    = engine->prefetch_throttled.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(engine->accept_mu);
        out_stats->accept_rate_ema = engine->accept_rate_ema;
        out_stats->rolling_hit_rate = (engine->rolling_count > 0u)
            ? (static_cast<double>(popcount16(engine->rolling_hits_mask)) / static_cast<double>(engine->rolling_count))
            : 0.0;
        out_stats->effective_fanout_branches = engine->current_effective_fanout_locked();
        out_stats->circuit_breaker_open      = engine->breaker_open;
    }
}
