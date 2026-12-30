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

static constexpr size_t kNumCacheShards = 16;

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

    std::mutex accept_mu;
    double     accept_rate_ema = 0.65;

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

    void run_job(const saguaro_prefetch_job & job) {
        saguaro_cancel_state cstate{ &active_gen, job.gen };
        if (!draft_fn || job.outcomes.empty()) {
            return;
        }

        const int32_t max_nodes = std::clamp<int32_t>(cfg.max_tree_nodes, 2, LLAMA_SAGUARO_MAX_TREE_NODES);
        const int32_t d0        = std::clamp<int32_t>(cfg.max_draft_depth, 1, max_nodes - 1);
        const float   decay     = std::clamp<float>(cfg.fanout_decay, 0.25f, 1.0f);

        // In UNIFIED_BW_GUARDED mode (Strix Halo / DGX Spark / M5 Pro), cap effective fan-out
        // and pace iterations so target verify retains full LPDDR5X bandwidth.
        const int32_t max_branches = (resolved_mode == LLAMA_SAGUARO_OVERLAP_UNIFIED_BW_GUARDED)
            ? std::min<int32_t>(static_cast<int32_t>(job.outcomes.size()), std::max<int32_t>(2, cfg.fanout_branches / 2))
            : static_cast<int32_t>(job.outcomes.size());

        std::vector<llama_token> work_prefix;
        work_prefix.reserve(job.prefix.size() + job.draft.size() + 2u);

        llama_token out_toks[LLAMA_SAGUARO_MAX_TREE_NODES];
        float            out_probs[LLAMA_SAGUARO_MAX_TREE_NODES];

        for (int32_t b = 0; b < max_branches; ++b) {
            if (active_gen.load(std::memory_order_acquire) != job.gen) {
                prefetch_cancelled.fetch_add(1, std::memory_order_relaxed);
                return;
            }

            const auto & outcome = job.outcomes[static_cast<size_t>(b)];
            const int32_t vlen = std::clamp<int32_t>(outcome.verified_len, 0, static_cast<int32_t>(job.draft.size()));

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

            std::memset(out_probs, 0, sizeof(float) * static_cast<size_t>(depth_b));
            const int32_t n_gen = draft_fn(
                    work_prefix.data(),
                    static_cast<int32_t>(work_prefix.size()),
                    depth_b,
                    out_toks,
                    out_probs,
                    &cstate,
                    user_data);

            if (active_gen.load(std::memory_order_acquire) != job.gen) {
                prefetch_cancelled.fetch_add(1, std::memory_order_relaxed);
                return;
            }

            if (n_gen > 0) {
                const int32_t n_use = std::min<int32_t>(n_gen, max_nodes - 1);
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

                // Store under BOTH:
                //   1. Exact post-outcome full-prefix hash (hash(work_prefix), 0, outcome.token)
                //      so live turn T+1 lookups with growing prompt_{T+1} = prompt_T || accepted hit in O(1).
                //   2. Pre-verification (hash(prompt_T), vlen, outcome.token) for explicit outcome-indexed callers.
                const uint64_t post_hash = llama_saguaro_hash_prefix(
                        work_prefix.data(), work_prefix.size());
                llama_saguaro_put(this, post_hash, 0, outcome.token, &tree);
                // Avoid duplicate put when (post_hash, 0) equals (job.prefix_hash, vlen).
                if (post_hash != job.prefix_hash || vlen != 0) {
                    llama_saguaro_put(this, job.prefix_hash, vlen, outcome.token, &tree);
                }
                outcomes_populated.fetch_add(1, std::memory_order_relaxed);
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
    cfg.overlap_mode      = LLAMA_SAGUARO_OVERLAP_AUTO;
    cfg.fanout_branches   = 4;
    cfg.max_draft_depth   = 8;
    cfg.fanout_decay      = 0.72f;
    cfg.max_cache_entries = 256u;
    cfg.max_tree_nodes    = 32;
    cfg.bw_guard_yield_us = 25u;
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

    if (const char * env = std::getenv("LLAMA_SAGUARO_OVERLAP")) {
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

uint64_t llama_saguaro_hash_prefix(const llama_token * tokens, size_t n_tokens) {
    uint64_t h = 14695981039346656037ULL;
    if (tokens && n_tokens > 0u) {
        // Hash up to the last 64 tokens plus total length for O(1) bounded hashing.
        const size_t start = (n_tokens > 64u) ? (n_tokens - 64u) : 0u;
        h ^= static_cast<uint64_t>(n_tokens);
        h *= 1099511628211ULL;
        for (size_t i = start; i < n_tokens; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
            h *= 1099511628211ULL;
        }
    }
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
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
        return true;
    }
    if (verified_len != 0) {
        const saguaro_key post_key{ prefix_hash, 0, accepted_last_token };
        if (saguaro_lookup_shard_only(engine, post_key, out_tree)) {
            engine->cache_hits.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }

    engine->cache_misses.fetch_add(1, std::memory_order_relaxed);
    engine->host_fallbacks.fetch_add(1, std::memory_order_relaxed);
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
    if (!engine || !out_tree) {
        return false;
    }
    engine->lookups.fetch_add(1, std::memory_order_relaxed);

    if (full_prefix && n_full_prefix > 0u) {
        const uint64_t post_hash = llama_saguaro_hash_prefix(full_prefix, n_full_prefix);
        const saguaro_key post_key{ post_hash, 0, accepted_last_token };
        if (saguaro_lookup_shard_only(engine, post_key, out_tree)) {
            engine->cache_hits.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }

    if (fallback_pre_hash != 0u) {
        const saguaro_key pre_key{ fallback_pre_hash, fallback_verified_len, accepted_last_token };
        if (saguaro_lookup_shard_only(engine, pre_key, out_tree)) {
            engine->cache_hits.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }

    engine->cache_misses.fetch_add(1, std::memory_order_relaxed);
    engine->host_fallbacks.fetch_add(1, std::memory_order_relaxed);
    return false;
}

bool llama_saguaro_prefetch_async(
        struct llama_saguaro_engine        * engine,
        const llama_token                  * prefix,
        int32_t                                   n_prefix,
        const llama_token                  * current_draft,
        int32_t                                   n_draft,
        const llama_saguaro_candidate_alt  * alts,
        int32_t                                   n_alts) {
    if (!engine || !engine->draft_fn || !prefix || n_prefix <= 0) {
        return false;
    }
    const int32_t nd = (current_draft && n_draft > 0) ? n_draft : 0;

    // Build ranked top-B verification outcomes (deduplicated by (verified_len, token)).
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

    // Fill any remaining fan-out budget with default geometric outcomes derived from current_draft,
    // prioritizing full-draft acceptance (k = nd) down to partial acceptances (k = 1).
    if (nd > 0 && static_cast<int32_t>(ranked.size()) < engine->cfg.fanout_branches) {
        for (int32_t k = nd; k >= 1; --k) {
            if (static_cast<int32_t>(ranked.size()) >= engine->cfg.fanout_branches) {
                break;
            }
            const float w = static_cast<float>(k) / static_cast<float>(nd);
            add_unique(k - 1, current_draft[k - 1], w);
        }
    }

    if (ranked.empty()) {
        add_unique(0, prefix[n_prefix - 1], 1.0f);
    }

    if (static_cast<int32_t>(ranked.size()) > engine->cfg.fanout_branches) {
        ranked.resize(static_cast<size_t>(engine->cfg.fanout_branches));
    }

    saguaro_prefetch_job job;
    job.gen         = engine->active_gen.fetch_add(1, std::memory_order_acq_rel) + 1u;
    job.prefix_hash = llama_saguaro_hash_prefix(prefix, static_cast<size_t>(n_prefix));
    job.prefix.assign(prefix, prefix + n_prefix);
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
    {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex &>(engine->accept_mu));
        out_stats->accept_rate_ema = engine->accept_rate_ema;
    }
}
