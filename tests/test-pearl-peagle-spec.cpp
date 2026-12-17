// Comprehensive unit & concurrency stress test for PEARL, P-EAGLE, and ZAYA1.5 Single-Forward:
//   - PEARL Async Draft-Verify Overlap (Greedy & Stochastic Lossless Verification)
//   - Adaptive Gamma Controller & Pre-Verify Fast-Reject Trigger
//   - Async Wall-Time Speedup & Rapid Start/Cancel/Destroy Stress
//   - P-EAGLE Single-Pass Parallel Block Drafting + Markov Coupling + PEARL Integration
//   - ZAYA1.5 Single-Forward Fixed-Size Masked Batch Layout & Fast 262K Top-1 Selection

#include "llama-pearl-spec.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

using steady_clock = std::chrono::steady_clock;

// Deterministic hash for synthetic token generation conditioned on (anchor, n_past).
inline uint64_t mix64(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

inline llama_token target_next_greedy(llama_token anchor, int32_t pos, int32_t n_vocab) {
    const uint64_t h = mix64(((uint64_t) (uint32_t) anchor << 32) ^ (uint64_t) (uint32_t) pos ^ UINT64_C(0xA5A5A5A5));
    return (llama_token) (h % (uint64_t) n_vocab);
}

inline void fill_peaked_logits(float * row, int32_t n_vocab, llama_token winner) {
    for (int32_t v = 0; v < n_vocab; ++v) {
        row[v] = -4.0f + 0.01f * (float) (v & 7);
    }
    row[winner] = 10.0f;
}

// =================================================================================================
// Test 1: Lossless Greedy Equivalence (200 steps across 20%, 60%, 95% acceptance rates)
// =================================================================================================

struct greedy_sim_ctx {
    int32_t n_vocab        = 64;
    int32_t accept_pct     = 95;
    int32_t draft_sleep_us = 0;
    int32_t verify_sleep_us = 0;
    std::atomic<int64_t> draft_calls{ 0 };
    std::atomic<int64_t> verify_calls{ 0 };
};

static int32_t greedy_draft_cb(
        const llama_token * prefix,
        int32_t                  n_prefix,
        int32_t                  n_past,
        int32_t                  n_draft,
        llama_token       * out_tokens,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data) {
    (void) out_probs;
    auto * ctx = static_cast<greedy_sim_ctx *>(user_data);
    ctx->draft_calls.fetch_add(1, std::memory_order_relaxed);

    if (ctx->draft_sleep_us > 0) {
        // Sleep in small slices so pre-verify cancellation aborts promptly.
        const int32_t slices = 4;
        const int32_t per    = std::max<int32_t>(1, ctx->draft_sleep_us / slices);
        for (int32_t s = 0; s < slices; ++s) {
            if (llama_pearl_is_cancelled(cancel_token)) {
                return 0;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(per));
        }
    }

    llama_token cur = prefix[n_prefix - 1];
    int32_t produced = 0;
    for (int32_t i = 0; i < n_draft; ++i) {
        if (llama_pearl_is_cancelled(cancel_token)) {
            return produced;
        }
        const int32_t pos = n_past + i;
        const llama_token truth = target_next_greedy(cur, pos, ctx->n_vocab);
        const uint64_t r = mix64((uint64_t) pos * UINT64_C(0x100000001B3) + (uint64_t) cur) % 100;
        llama_token tok = truth;
        if ((int32_t) r >= ctx->accept_pct) {
            tok = (llama_token) ((truth + 1) % ctx->n_vocab);
        }
        out_tokens[produced++] = tok;
        cur = tok;
    }
    return produced;
}

static bool greedy_verify_cb(
        const llama_token * verify_tokens,
        int32_t                  n_verify,
        int32_t                  n_past,
        float                  * out_target_logits,
        void                   * user_data) {
    auto * ctx = static_cast<greedy_sim_ctx *>(user_data);
    ctx->verify_calls.fetch_add(1, std::memory_order_relaxed);

    if (ctx->verify_sleep_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(ctx->verify_sleep_us));
    }

    for (int32_t i = 0; i < n_verify; ++i) {
        const llama_token truth = target_next_greedy(verify_tokens[i], n_past + i, ctx->n_vocab);
        fill_peaked_logits(out_target_logits + (size_t) i * (size_t) ctx->n_vocab, ctx->n_vocab, truth);
    }
    return true;
}

static std::vector<llama_token> run_autoregressive_ref(llama_token start_tok, int32_t n_tokens, int32_t n_vocab) {
    std::vector<llama_token> seq;
    seq.reserve((size_t) n_tokens + 1);
    seq.push_back(start_tok);
    for (int32_t pos = 0; pos < n_tokens; ++pos) {
        seq.push_back(target_next_greedy(seq.back(), pos, n_vocab));
    }
    return seq;
}

static void test_lossless_greedy_equivalence() {
    std::printf("[Test 1] Lossless Greedy Equivalence (200 steps @ 20%%, 60%%, 95%% acceptance)...\n");
    const int32_t n_vocab = 64;
    const int32_t target_tokens = 200;
    const llama_token bos = 7;

    const auto ref = run_autoregressive_ref(bos, target_tokens + 32, n_vocab);
    const int32_t rates[] = { 20, 60, 95 };

    for (int32_t rate : rates) {
        greedy_sim_ctx sim{};
        sim.n_vocab    = n_vocab;
        sim.accept_pct = rate;

        llama_pearl_config cfg = llama_pearl_config_default(n_vocab);
        cfg.enable_overlap = true;
        cfg.temperature    = 0.0f;

        llama_pearl_engine * eng = llama_pearl_create(&cfg, greedy_draft_cb, greedy_verify_cb, nullptr, &sim);
        CHECK(eng != nullptr);

        std::vector<llama_token> seq = { bos };
        std::vector<llama_token> emitted(32);

        int32_t steps = 0;
        while ((int32_t) seq.size() - 1 < target_tokens && steps < 250) {
            llama_pearl_step_result res{};
            const int32_t n_past = (int32_t) seq.size() - 1;
            const bool ok = llama_pearl_step(
                    eng, seq.data(), (int32_t) seq.size(), n_past,
                    emitted.data(), (int32_t) emitted.size(), &res);
            CHECK(ok);
            CHECK(res.n_emitted == 1 + res.n_accepted);
            for (int32_t i = 0; i < res.n_emitted; ++i) {
                seq.push_back(emitted[(size_t) i]);
            }
            steps++;
        }

        CHECK((int32_t) seq.size() - 1 >= target_tokens);
        for (int32_t i = 0; i <= target_tokens; ++i) {
            CHECK(seq[(size_t) i] == ref[(size_t) i]);
        }

        llama_pearl_stats st{};
        llama_pearl_get_stats(eng, &st);
        CHECK(st.total_steps == (uint64_t) steps);
        if (rate == 95) {
            CHECK(st.overlap_hits > 0);
            CHECK(st.mean_accept_len > 2.0);
        }
        std::printf("  rate=%2d%%: steps=%3d, tokens=%3zu, mean_acc=%.2f, hits=%llu, cancels=%llu, pre_rej=%llu, gamma=%d -> EXACT MATCH\n",
                rate, steps, seq.size() - 1, st.mean_accept_len,
                (unsigned long long) st.overlap_hits,
                (unsigned long long) st.overlap_cancels,
                (unsigned long long) st.pre_verify_rejects,
                st.current_gamma);

        llama_pearl_destroy(eng);
    }
}

// =================================================================================================
// Test 2: Lossless Stochastic Rejection Sampling (50,000 samples, TV < 0.01 & chi-squared check)
// =================================================================================================

struct stoch_sim_ctx {
    int32_t n_vocab = 8;
    float   temperature = 1.0f;
    float   target_logits[8] = { 1.8f, 1.2f, 0.7f, 0.3f, -0.1f, -0.5f, -0.9f, -1.3f };
    // Intentionally mismatched draft logits (different peak & heavier tail) to stress rejection + residual.
    float   draft_logits[8]  = { 0.8f, 1.7f, 0.2f, 0.9f,  0.4f, -0.2f, -0.4f, -0.8f };
    uint64_t draft_rng = UINT64_C(0x123456789ABCDEF);
};

static int32_t stoch_draft_cb(
        const llama_token * prefix,
        int32_t                  n_prefix,
        int32_t                  n_past,
        int32_t                  n_draft,
        llama_token       * out_tokens,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data) {
    (void) prefix;
    (void) n_prefix;
    (void) n_past;
    auto * ctx = static_cast<stoch_sim_ctx *>(user_data);
    for (int32_t i = 0; i < n_draft; ++i) {
        if (llama_pearl_is_cancelled(cancel_token)) {
            return i;
        }
        float * q_row = out_probs ? (out_probs + (size_t) i * (size_t) ctx->n_vocab) : nullptr;
        out_tokens[i] = llama_pearl_softmax_sample(
                ctx->draft_logits, ctx->n_vocab, ctx->temperature, &ctx->draft_rng, q_row);
    }
    return n_draft;
}

static bool stoch_verify_cb(
        const llama_token * verify_tokens,
        int32_t                  n_verify,
        int32_t                  n_past,
        float                  * out_target_logits,
        void                   * user_data) {
    (void) verify_tokens;
    (void) n_past;
    auto * ctx = static_cast<stoch_sim_ctx *>(user_data);
    for (int32_t i = 0; i < n_verify; ++i) {
        std::memcpy(
                out_target_logits + (size_t) i * (size_t) ctx->n_vocab,
                ctx->target_logits,
                (size_t) ctx->n_vocab * sizeof(float));
    }
    return true;
}

static void test_lossless_stochastic_rejection_sampling() {
    std::printf("[Test 2] Lossless Stochastic Rejection Sampling (50,000 samples, TV < 0.01)...\n");

    stoch_sim_ctx sim{};
    const int32_t V = sim.n_vocab;

    // Exact analytical target probabilities p_target = softmax(target_logits / temperature).
    double p_exact[8] = {};
    double max_l = sim.target_logits[0];
    for (int32_t v = 1; v < V; ++v) {
        if (sim.target_logits[v] > max_l) {
            max_l = sim.target_logits[v];
        }
    }
    double sum_e = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        p_exact[v] = std::exp((double) sim.target_logits[v] - max_l);
        sum_e += p_exact[v];
    }
    for (int32_t v = 0; v < V; ++v) {
        p_exact[v] /= sum_e;
    }

    // Run full PEARL async overlapped engine in stochastic mode until >= 50,000 emitted tokens!
    llama_pearl_config cfg = llama_pearl_config_default(V);
    cfg.gamma_min      = 2;
    cfg.gamma_max      = 6;
    cfg.gamma_init     = 4;
    cfg.temperature    = 1.0f;
    cfg.seed           = UINT64_C(0xCAFEBABE12345678);
    cfg.enable_overlap = true;

    llama_pearl_engine * eng = llama_pearl_create(&cfg, stoch_draft_cb, stoch_verify_cb, nullptr, &sim);
    CHECK(eng != nullptr);

    std::vector<uint64_t> counts((size_t) V, 0);
    const uint64_t target_samples = 50000;
    uint64_t total_samples = 0;

    llama_token anchor = 0;
    std::vector<llama_token> emitted(16);

    while (total_samples < target_samples) {
        llama_pearl_step_result res{};
        const bool ok = llama_pearl_step(
                eng, &anchor, 1, (int32_t) total_samples,
                emitted.data(), (int32_t) emitted.size(), &res);
        CHECK(ok);
        for (int32_t i = 0; i < res.n_emitted && total_samples < target_samples; ++i) {
            const llama_token tok = emitted[(size_t) i];
            CHECK(tok >= 0 && tok < V);
            counts[(size_t) tok]++;
            total_samples++;
            anchor = tok;
        }
    }

    double tv_dist = 0.0;
    double chi2    = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        const double emp = (double) counts[(size_t) v] / (double) total_samples;
        tv_dist += 0.5 * std::fabs(emp - p_exact[v]);
        const double expected = p_exact[v] * (double) total_samples;
        const double diff     = (double) counts[(size_t) v] - expected;
        chi2 += (diff * diff) / expected;
    }

    llama_pearl_stats st{};
    llama_pearl_get_stats(eng, &st);
    std::printf("  50,000 samples: TV=%.5f (< 0.01), chi2=%.2f (df=%d), overlap_hits=%llu, cancels=%llu\n",
            tv_dist, chi2, V - 1,
            (unsigned long long) st.overlap_hits,
            (unsigned long long) st.overlap_cancels);

    // 0.01 TV tolerance; chi2 with df=7 has 99.9% critical value 24.32.
    CHECK(tv_dist < 0.01);
    CHECK(chi2 < 25.0);
    CHECK(st.overlap_hits > 0);

    llama_pearl_destroy(eng);
}

// =================================================================================================
// Test 3: Async Overlap Wall-Time Speedup (4ms verify + 2ms draft) & Rapid Start/Cancel/Destroy
// =================================================================================================

static void test_async_overlap_speedup_and_stress() {
    std::printf("[Test 3] Async Overlap Speedup (4ms verify + 2ms draft) & 50-cycle Concurrency Stress...\n");
    const int32_t n_vocab = 64;
    const int32_t n_steps = 25;

    auto run_timed = [&](bool enable_overlap, llama_pearl_stats & out_st, std::vector<llama_token> & out_seq) -> double {
        greedy_sim_ctx sim{};
        sim.n_vocab         = n_vocab;
        sim.accept_pct      = 100; // deterministic full-accept to cleanly measure pure overlap wall-time
        sim.verify_sleep_us = 4000;
        sim.draft_sleep_us  = 2000;

        llama_pearl_config cfg = llama_pearl_config_default(n_vocab);
        cfg.gamma_min      = 4;
        cfg.gamma_max      = 4;
        cfg.gamma_init     = 4;
        cfg.enable_overlap = enable_overlap;

        llama_pearl_engine * eng = llama_pearl_create(&cfg, greedy_draft_cb, greedy_verify_cb, nullptr, &sim);
        CHECK(eng != nullptr);

        out_seq = { 3 };
        std::vector<llama_token> emitted(16);

        const auto t0 = steady_clock::now();
        for (int32_t s = 0; s < n_steps; ++s) {
            llama_pearl_step_result res{};
            const int32_t n_past = (int32_t) out_seq.size() - 1;
            const bool ok = llama_pearl_step(
                    eng, out_seq.data(), (int32_t) out_seq.size(), n_past,
                    emitted.data(), (int32_t) emitted.size(), &res);
            CHECK(ok);
            for (int32_t i = 0; i < res.n_emitted; ++i) {
                out_seq.push_back(emitted[(size_t) i]);
            }
        }
        const auto t1 = steady_clock::now();
        llama_pearl_get_stats(eng, &out_st);
        llama_pearl_destroy(eng);
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    llama_pearl_stats st_serial{}, st_overlap{};
    std::vector<llama_token> seq_serial, seq_overlap;

    const double serial_ms  = run_timed(false, st_serial, seq_serial);
    const double overlap_ms = run_timed(true,  st_overlap, seq_overlap);

    CHECK(seq_serial == seq_overlap);
    CHECK(st_overlap.overlap_hits >= (uint64_t) (n_steps - 1));
    CHECK(st_overlap.overlapped_ms > 20.0);
    // Serial should be ~25 * 6ms = 150ms; overlapped should be ~25 * 4ms + 2ms = 102ms.
    CHECK(overlap_ms < serial_ms * 0.92);
    std::printf("  serial=%.1f ms vs overlap=%.1f ms (speedup=%.2fx, hits=%llu, overlapped=%.1f ms)\n",
            serial_ms, overlap_ms, serial_ms / overlap_ms,
            (unsigned long long) st_overlap.overlap_hits, st_overlap.overlapped_ms);

    // Concurrency Stress: 50 rapid start/prefetch/cancel/destroy cycles with cancellable slow draft worker.
    for (int32_t cycle = 0; cycle < 50; ++cycle) {
        greedy_sim_ctx sim{};
        sim.n_vocab         = n_vocab;
        sim.accept_pct      = 0;
        sim.draft_sleep_us  = 8000; // 8ms in 4x2ms cancellable slices
        sim.verify_sleep_us = 100;

        llama_pearl_config cfg = llama_pearl_config_default(n_vocab);
        cfg.enable_overlap           = true;
        cfg.enable_pre_verify_cancel = true;

        llama_pearl_engine * eng = llama_pearl_create(&cfg, greedy_draft_cb, greedy_verify_cb, nullptr, &sim);
        CHECK(eng != nullptr);

        llama_token pref[4] = { 1, 2, 3, (llama_token) (cycle % n_vocab) };
        CHECK(llama_pearl_prefetch_async(eng, pref, 4, 4, 6));
        if (cycle % 2 == 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            llama_pearl_cancel_prefetch(eng);
        }
        // Destroy immediately — even while a job may be in-flight — must cleanly cancel & join with zero deadlocks!
        llama_pearl_destroy(eng);
    }
    std::printf("  50 rapid start/cancel/destroy cycles completed cleanly with zero races/deadlocks.\n");
}

// =================================================================================================
// Test 4: Adaptive Gamma Controller (expansion on streaks, contraction on pre-verify rejects)
// =================================================================================================

static void test_adaptive_gamma_controller() {
    std::printf("[Test 4] Adaptive Gamma Controller (gamma_min=2 .. gamma_max=12)...\n");

    greedy_sim_ctx sim{};
    sim.n_vocab    = 64;
    sim.accept_pct = 100; // Phase 1: high-acceptance streak

    llama_pearl_config cfg = llama_pearl_config_default(sim.n_vocab);
    cfg.gamma_min  = 2;
    cfg.gamma_max  = 12;
    cfg.gamma_init = 4;

    llama_pearl_engine * eng = llama_pearl_create(&cfg, greedy_draft_cb, greedy_verify_cb, nullptr, &sim);
    CHECK(eng != nullptr);
    CHECK(llama_pearl_get_gamma(eng) == 4);

    std::vector<llama_token> seq = { 5 };
    std::vector<llama_token> emitted(32);

    // Phase 1: 12 steps of 100% acceptance -> gamma must expand all the way to gamma_max (12).
    for (int32_t s = 0; s < 12; ++s) {
        llama_pearl_step_result res{};
        CHECK(llama_pearl_step(eng, seq.data(), (int32_t) seq.size(), (int32_t) seq.size() - 1,
                emitted.data(), (int32_t) emitted.size(), &res));
        for (int32_t i = 0; i < res.n_emitted; ++i) {
            seq.push_back(emitted[(size_t) i]);
        }
    }
    const int32_t gamma_expanded = llama_pearl_get_gamma(eng);
    CHECK(gamma_expanded == 12);

    // Phase 2: Sudden 0% acceptance burst -> pre-verify fast-reject trigger must cancel & shrink to gamma_min (2).
    sim.accept_pct = 0;
    for (int32_t s = 0; s < 8; ++s) {
        llama_pearl_step_result res{};
        CHECK(llama_pearl_step(eng, seq.data(), (int32_t) seq.size(), (int32_t) seq.size() - 1,
                emitted.data(), (int32_t) emitted.size(), &res));
        for (int32_t i = 0; i < res.n_emitted; ++i) {
            seq.push_back(emitted[(size_t) i]);
        }
    }
    const int32_t gamma_contracted = llama_pearl_get_gamma(eng);
    llama_pearl_stats st{};
    llama_pearl_get_stats(eng, &st);

    CHECK(gamma_contracted == 2);
    CHECK(st.pre_verify_rejects >= 5);
    CHECK(st.overlap_cancels >= 5);
    std::printf("  gamma: init=4 -> streak=%d -> reject_burst=%d (pre_verify_rejects=%llu, cancels=%llu)\n",
            gamma_expanded, gamma_contracted,
            (unsigned long long) st.pre_verify_rejects,
            (unsigned long long) st.overlap_cancels);

    llama_pearl_destroy(eng);
}

// =================================================================================================
// Test 5: P-EAGLE Single-Pass Parallel Block Drafting + Markov Coupling + PEARL Integration
// =================================================================================================

struct peagle_sim_ctx {
    int32_t n_vocab = 64;
    int32_t n_embd  = 16;
    int32_t forward_calls = 0;
    bool    checked_mask_and_queries = false;
};

static bool peagle_forward_block_cb(
        const llama_token * block_tokens,
        const float            * block_queries,
        const float            * attn_mask,
        int32_t                  n_past,
        int32_t                  block_len,
        float                  * out_logits,
        void                   * user_data) {
    auto * ctx = static_cast<peagle_sim_ctx *>(user_data);
    ctx->forward_calls++;

    // Validate causal prefix + causal block attention mask structure [block_len, n_past + block_len]
    const int32_t kv_len = n_past + block_len;
    for (int32_t j = 0; j < block_len; ++j) {
        const float * mrow = attn_mask + (size_t) j * (size_t) kv_len;
        for (int32_t c = 0; c < n_past; ++c) {
            CHECK(mrow[c] == 0.0f);
        }
        for (int32_t b = 0; b < block_len; ++b) {
            if (b <= j) {
                CHECK(mrow[n_past + b] == 0.0f);
            } else {
                CHECK(std::isinf(mrow[n_past + b]) && mrow[n_past + b] < 0.0f);
            }
        }
    }
    if (block_queries && ctx->n_embd > 0 && block_len >= 2) {
        // Distinct position embeddings ensure slot 0 and slot 1 query vectors differ.
        bool differs = false;
        for (int32_t d = 0; d < ctx->n_embd; ++d) {
            if (std::fabs(block_queries[d] - block_queries[ctx->n_embd + d]) > 1e-5f) {
                differs = true;
                break;
            }
        }
        CHECK(differs);
    }
    ctx->checked_mask_and_queries = true;

    // Predict the ground-truth chain for all K positions in ONE single batched forward pass!
    llama_token cur = block_tokens[0];
    for (int32_t j = 0; j < block_len; ++j) {
        const llama_token pred = target_next_greedy(cur, n_past + j, ctx->n_vocab);
        fill_peaked_logits(out_logits + (size_t) j * (size_t) ctx->n_vocab, ctx->n_vocab, pred);
        cur = pred;
    }
    return true;
}

static void test_peagle_single_pass_and_pearl_integration() {
    std::printf("[Test 5] P-EAGLE Single-Pass Parallel Block Drafting + Markov Coupling + PEARL Integration...\n");

    peagle_sim_ctx pctx{};
    const int32_t K = 8;

    llama_peagle_config pcfg = llama_peagle_config_default(pctx.n_vocab, pctx.n_embd, K);
    pcfg.mask_token        = 4;
    pcfg.causal_block_mask = true;

    llama_peagle_drafter * peagle = llama_peagle_create(&pcfg, peagle_forward_block_cb, &pctx);
    CHECK(peagle != nullptr);

    // 5a. Single-pass K=8 block drafting -> must execute EXACTLY 1 forward callback invocation!
    std::vector<float> anchor_h((size_t) pctx.n_embd, 0.25f);
    std::vector<llama_token> drafted((size_t) K, -1);
    std::vector<float> top_p((size_t) K, 0.0f);

    const int32_t n_out = llama_peagle_draft_block(
            peagle, /*anchor=*/11, anchor_h.data(), nullptr, /*n_past=*/5, K,
            drafted.data(), nullptr, top_p.data());
    CHECK(n_out == K);
    CHECK(pctx.forward_calls == 1); // 1 single batched pass instead of K=8 sequential passes!
    CHECK(pctx.checked_mask_and_queries);

    llama_peagle_stats pst{};
    llama_peagle_get_stats(peagle, &pst);
    CHECK(pst.total_blocks == 1);
    CHECK(pst.total_forward_calls == 1);
    CHECK(pst.total_tokens_drafted == (uint64_t) K);

    // 5b. Test optional low-rank Markov bigram coupling shifts prediction cleanly.
    const int32_t R = 2;
    std::vector<float> w1((size_t) pctx.n_vocab * (size_t) R, 0.0f);
    std::vector<float> w2((size_t) pctx.n_vocab * (size_t) R, 0.0f);
    // Strong positive coupling: prev_tok=11 -> boosts token 42 by +30.0 (overcoming base +10.0)
    w1[(size_t) 11 * R + 0] = 5.0f;
    w2[(size_t) 42 * R + 0] = 6.0f;
    CHECK(llama_peagle_set_markov_weights(peagle, w1.data(), w2.data(), pctx.n_vocab, R));

    std::vector<llama_token> coupled_out((size_t) K, -1);
    CHECK(llama_peagle_draft_block(peagle, 11, anchor_h.data(), nullptr, 5, K, coupled_out.data(), nullptr, nullptr) == K);
    CHECK(coupled_out[0] == 42); // Markov coupling took effect!
    CHECK(pctx.forward_calls == 2); // Still 1 forward call per block!

    llama_peagle_destroy(peagle);

    // 5c. End-to-end P-EAGLE + PEARL async verification integration!
    peagle_sim_ctx pctx2{};
    llama_peagle_config pcfg2 = llama_peagle_config_default(pctx2.n_vocab, pctx2.n_embd, 12);
    llama_peagle_drafter * peagle2 = llama_peagle_create(&pcfg2, peagle_forward_block_cb, &pctx2);
    CHECK(peagle2 != nullptr);

    struct bridge_ctx {
        llama_peagle_drafter * peagle;
        greedy_sim_ctx              target;
    } bridge{ peagle2, greedy_sim_ctx{} };
    bridge.target.n_vocab = pctx2.n_vocab;

    auto bridge_draft = [](
            const llama_token * prefix, int32_t n_prefix, int32_t n_past, int32_t n_draft,
            llama_token * out_toks, float * out_probs, const void * cancel, void * ud) -> int32_t {
        auto * b = static_cast<bridge_ctx *>(ud);
        return llama_peagle_pearl_draft_adapter(prefix, n_prefix, n_past, n_draft, out_toks, out_probs, cancel, b->peagle);
    };
    auto bridge_verify = [](
            const llama_token * vtoks, int32_t n_ver, int32_t n_past, float * out_logits, void * ud) -> bool {
        auto * b = static_cast<bridge_ctx *>(ud);
        return greedy_verify_cb(vtoks, n_ver, n_past, out_logits, &b->target);
    };

    llama_pearl_config pearl_cfg = llama_pearl_config_default(pctx2.n_vocab);
    pearl_cfg.enable_overlap = true;
    llama_pearl_engine * pearl = llama_pearl_create(&pearl_cfg, bridge_draft, bridge_verify, nullptr, &bridge);
    CHECK(pearl != nullptr);

    const llama_token bos = 9;
    const auto ref = run_autoregressive_ref(bos, 120, pctx2.n_vocab);
    std::vector<llama_token> seq = { bos };
    std::vector<llama_token> emitted(32);

    while ((int32_t) seq.size() - 1 < 100) {
        llama_pearl_step_result res{};
        CHECK(llama_pearl_step(pearl, seq.data(), (int32_t) seq.size(), (int32_t) seq.size() - 1,
                emitted.data(), (int32_t) emitted.size(), &res));
        for (int32_t i = 0; i < res.n_emitted; ++i) {
            seq.push_back(emitted[(size_t) i]);
        }
    }
    for (int32_t i = 0; i <= 100; ++i) {
        CHECK(seq[(size_t) i] == ref[(size_t) i]);
    }

    llama_pearl_stats pearl_st{};
    llama_pearl_get_stats(pearl, &pearl_st);
    llama_peagle_stats peagle_st{};
    llama_peagle_get_stats(peagle2, &peagle_st);
    CHECK(peagle_st.total_forward_calls == peagle_st.total_blocks);
    CHECK(pearl_st.overlap_hits > 0);
    std::printf("  P-EAGLE+PEARL: 100 tokens exact match, blocks=%llu, fwd_calls=%llu (1:1!), overlap_hits=%llu\n",
            (unsigned long long) peagle_st.total_blocks,
            (unsigned long long) peagle_st.total_forward_calls,
            (unsigned long long) pearl_st.overlap_hits);

    llama_pearl_destroy(pearl);
    llama_peagle_destroy(peagle2);
}

// =================================================================================================
// Test 6: ZAYA1.5 Single-Forward Fixed-Size Batch Layout & Fast 262K Top-1 Selection
// =================================================================================================

static void test_zaya_single_forward_and_fast_top1() {
    std::printf("[Test 6] ZAYA1.5 Single-Forward Fixed-Size Layout & 262K Fast Top-1 Probability...\n");

    // 6a. Fixed-size [verify | MASK] batch construction (constant batch size across step 0 & step 1)
    const int32_t D          = 5;
    const int32_t block_size = 16;
    const llama_token mask_tok = 4;

    const llama_zaya_sf_layout layout0 = llama_zaya_sf_plan(D, block_size, mask_tok, /*n_past=*/100);
    CHECK(layout0.n_draft == 5);
    CHECK(layout0.n_verify == 6);
    CHECK(layout0.n_mask == 10);
    CHECK(layout0.total_tokens == 16); // V=6 + M=10 = 16 (constant <=16 MMF fast path + CUDA graphs!)
    CHECK(layout0.pos_verify_0 == 100);
    CHECK(layout0.pos_mask_0 == 106);

    // Step 0: 0 drafts available -> verify slots [1..D] padded with mask_tok, total_tokens stays 16!
    std::vector<llama_token> toks0((size_t) layout0.total_tokens);
    std::vector<llama_pos>   pos0((size_t) layout0.total_tokens);
    std::vector<int8_t>           lmask0((size_t) layout0.total_tokens);
    CHECK(llama_zaya_sf_build_batch(&layout0, /*id_last=*/77, nullptr, 0, toks0.data(), pos0.data(), lmask0.data()) == 16);
    CHECK(toks0[0] == 77);
    for (int32_t i = 1; i < layout0.n_verify; ++i) {
        CHECK(toks0[(size_t) i] == mask_tok);
        CHECK(pos0[(size_t) i] == 100 + i);
        CHECK(lmask0[(size_t) i] == 1);
    }
    for (int32_t m = 0; m < layout0.n_mask; ++m) {
        const int32_t r = layout0.n_verify + m;
        CHECK(toks0[(size_t) r] == mask_tok);
        CHECK(pos0[(size_t) r] == 106 + m);
        CHECK(lmask0[(size_t) r] == 0);
    }

    // Step 1: full D=5 drafts -> IDENTICAL total_tokens == 16!
    const llama_zaya_sf_layout layout1 = llama_zaya_sf_plan(D, block_size, mask_tok, /*n_past=*/104);
    CHECK(layout1.total_tokens == layout0.total_tokens);
    const llama_token drafts[5] = { 10, 20, 30, 40, 50 };
    std::vector<llama_token> toks1((size_t) layout1.total_tokens);
    std::vector<llama_pos>   pos1((size_t) layout1.total_tokens);
    std::vector<int8_t>           lmask1((size_t) layout1.total_tokens);
    CHECK(llama_zaya_sf_build_batch(&layout1, /*id_last=*/88, drafts, 5, toks1.data(), pos1.data(), lmask1.data()) == 16);
    CHECK(toks1[0] == 88);
    for (int32_t i = 0; i < 5; ++i) {
        CHECK(toks1[(size_t) (1 + i)] == drafts[i]);
        CHECK(lmask1[(size_t) (1 + i)] == 1);
    }

    // 6b. Verify exact MASK hidden-state offset extraction across all n_accepted in [0..D]
    const int32_t n_embd = 8;
    std::vector<float> all_hidden((size_t) layout1.total_tokens * (size_t) n_embd);
    for (int32_t r = 0; r < layout1.total_tokens; ++r) {
        for (int32_t d = 0; d < n_embd; ++d) {
            all_hidden[(size_t) r * (size_t) n_embd + (size_t) d] = (float) (r * 100 + d);
        }
    }
    for (int32_t n_acc = 0; n_acc <= D; ++n_acc) {
        int32_t row0 = -1, n_avail = -1;
        CHECK(llama_zaya_sf_hidden_range(&layout1, n_acc, &row0, &n_avail));
        CHECK(row0 == layout1.n_verify + n_acc + 1);
        const int32_t expected_avail = std::min<int32_t>(D, layout1.total_tokens - row0);
        CHECK(n_avail == expected_avail);

        std::vector<float> extracted((size_t) n_avail * (size_t) n_embd, -1.0f);
        CHECK(llama_zaya_sf_extract_hidden(&layout1, all_hidden.data(), n_embd, n_acc, extracted.data()) == n_avail);
        for (int32_t i = 0; i < n_avail; ++i) {
            const float expected_tag = (float) ((row0 + i) * 100);
            CHECK(extracted[(size_t) i * (size_t) n_embd] == expected_tag);
        }
    }

    // 6c. Fast top-1 selection over full 262,272-entry ZAYA1.5 vocabulary
    const int32_t n_vocab_zaya = 262272;
    std::vector<float> zlogits((size_t) n_vocab_zaya, -25.0f);
    zlogits[131071] = 12.0f; // dominant top-1 token
    zlogits[131072] = 10.5f; // runner-up (~18% prob)
    zlogits[131073] =  9.0f; // third (~4% prob)

    // Greedy path (p_min == 0): MUST perform ZERO std::exp calls!
    llama_token tok = -1;
    float prob = 0.0f;
    uint64_t exp_calls = 999;
    CHECK(llama_zaya_fast_top1(zlogits.data(), n_vocab_zaya, 0.0f, &tok, &prob, &exp_calls));
    CHECK(tok == 131071);
    CHECK(exp_calls == 0);

    // Thresholded peaked path (p_min = 0.5): exact match to full softmax with tiny exp count!
    const double exact_denom = 1.0 + std::exp(10.5 - 12.0) + std::exp(9.0 - 12.0);
    const double exact_p_top = 1.0 / exact_denom; // ~0.7856
    CHECK(llama_zaya_fast_top1(zlogits.data(), n_vocab_zaya, 0.5f, &tok, &prob, &exp_calls));
    CHECK(tok == 131071);
    CHECK(std::fabs((double) prob - exact_p_top) < 1e-4);
    CHECK(exp_calls <= 16); // 2 exp() calls instead of 262,272!

    // Flat/uncertain logits (p_min = 0.5): early-exit rejects after only a handful of exp() calls!
    std::vector<float> flat_logits((size_t) n_vocab_zaya, 1.0f);
    flat_logits[42] = 1.05f;
    const bool pass_flat = llama_zaya_fast_top1(flat_logits.data(), n_vocab_zaya, 0.5f, &tok, &prob, &exp_calls);
    CHECK(!pass_flat);
    CHECK(tok == 42);
    CHECK(exp_calls <= 5); // Breaks as soon as sum_exp > 2.0!

    std::printf("  ZAYA SF layout (V=%d + M=%d = %d const) & 262K fast_top1 (greedy_exp=0, peaked_exp<=16, flat_early_exit_exp=%llu) PASSED.\n",
            layout1.n_verify, layout1.n_mask, layout1.total_tokens, (unsigned long long) exp_calls);
}

// =================================================================================================
// Test 7: Edge-Case & Validation Regressions
// =================================================================================================

static void test_edge_case_regressions() {
    std::printf("[Test 7] Edge-Case Regressions (q_x==0/missing probs, NaN@0, ZAYA SF blk=4, prefetch bonus check)...\n");

    // 7a. q_x == 0 / NaN / OOB x rejection in llama_pearl_verify_exact
    {
        const int32_t V = 8;
        // Two target rows: row 0 peaked at token 5 (with non-zero prob at token 2), row 1 peaked at token 6
        std::vector<float> tgt_logits((size_t) 2 * (size_t) V, -2.0f);
        tgt_logits[2] = 0.0f;
        tgt_logits[5] = 12.0f;
        tgt_logits[V + 6] = 12.0f;

        // Case 1: q_x == 0.0f for draft token x=2 (must REJECT and sample directly from p, never r=1.0!)
        llama_token draft_toks[1] = { 2 };
        std::vector<float> q_zero((size_t) V, 0.0f);
        q_zero[3] = 1.0f; // q(2) == 0.0f
        uint64_t rng = UINT64_C(0x1111222233334444);
        llama_token emitted[2] = { -1, -1 };
        int32_t n_acc = llama_pearl_verify_exact(
                tgt_logits.data(), V, draft_toks, q_zero.data(), 1, 1.0f, &rng,
                nullptr, nullptr, nullptr, emitted);
        CHECK(n_acc == 0);
        CHECK(emitted[0] == 5);

        // Even when target strongly peaks at x=2, q(2) == 0.0f MUST still reject (n_accepted == 0)!
        std::vector<float> tgt_peak2((size_t) 2 * (size_t) V, -20.0f);
        tgt_peak2[2] = 20.0f;
        tgt_peak2[V + 6] = 20.0f;
        n_acc = llama_pearl_verify_exact(
                tgt_peak2.data(), V, draft_toks, q_zero.data(), 1, 1.0f, &rng,
                nullptr, nullptr, nullptr, emitted);
        CHECK(n_acc == 0);
        CHECK(emitted[0] == 2);

        // Case 2: q_x == NaN must reject cleanly and sample from p
        std::vector<float> q_nan((size_t) V, 0.1f);
        q_nan[2] = std::numeric_limits<float>::quiet_NaN();
        n_acc = llama_pearl_verify_exact(
                tgt_logits.data(), V, draft_toks, q_nan.data(), 1, 1.0f, &rng,
                nullptr, nullptr, nullptr, emitted);
        CHECK(n_acc == 0);
        CHECK(emitted[0] >= 0 && emitted[0] < V);

        // Case 3: OOB draft token (-1 and V) with draft_probs != nullptr must reject with zero OOB read
        llama_token oob_lo[1] = { -1 };
        llama_token oob_hi[1] = { V };
        std::vector<float> q_valid((size_t) V, 1.0f / (float) V);
        n_acc = llama_pearl_verify_exact(
                tgt_logits.data(), V, oob_lo, q_valid.data(), 1, 1.0f, &rng,
                nullptr, nullptr, nullptr, emitted);
        CHECK(n_acc == 0);
        CHECK(emitted[0] == 5);
        n_acc = llama_pearl_verify_exact(
                tgt_logits.data(), V, oob_hi, q_valid.data(), 1, 1.0f, &rng,
                nullptr, nullptr, nullptr, emitted);
        CHECK(n_acc == 0);
        CHECK(emitted[0] == 5);

        // Case 4: Post-verify token with q_bx == 0.0f must reject (post_verify_hit == false)
        std::vector<float> q_accept((size_t) V, 0.0f);
        q_accept[5] = 1.0f;
        llama_token d_hit[1] = { 5 };
        llama_token pv_tok = 6;
        std::vector<float> pv_probs_zero((size_t) V, 0.0f); // q(6) == 0.0f
        bool pv_hit = true;
        n_acc = llama_pearl_verify_exact(
                tgt_logits.data(), V, d_hit, q_accept.data(), 1, 1.0f, &rng,
                &pv_tok, pv_probs_zero.data(), &pv_hit, emitted);
        CHECK(n_acc == 1);
        CHECK(!pv_hit);
        CHECK(emitted[1] == 6);
    }

    // 7b. llama_pearl_step rejects zeroed q_x & PearlEngine trampoline errors on missing probs
    {
        const int32_t V = 8;
        struct zero_prob_ctx { int32_t n_vocab = 8; } zctx;
        auto zero_prob_draft = [](
                const llama_token *, int32_t, int32_t, int32_t n_draft,
                llama_token * out_toks, float * out_probs, const void *, void *) -> int32_t {
            (void) out_probs; // intentionally leave out_probs zeroed -> q_x == 0
            for (int32_t i = 0; i < n_draft; ++i) {
                out_toks[i] = 2;
            }
            return n_draft;
        };
        auto peak5_verify = [](
                const llama_token *, int32_t n_verify, int32_t,
                float * out_logits, void * ud) -> bool {
            auto * c = static_cast<zero_prob_ctx *>(ud);
            for (int32_t r = 0; r < n_verify; ++r) {
                float * row = out_logits + (size_t) r * (size_t) c->n_vocab;
                for (int32_t v = 0; v < c->n_vocab; ++v) {
                    row[v] = -10.0f;
                }
                row[2] = 0.0f;
                row[5] = 15.0f;
            }
            return true;
        };

        llama_pearl_config cfg = llama_pearl_config_default(V);
        cfg.temperature    = 1.0f;
        cfg.enable_overlap = false;
        llama_pearl_engine * eng = llama_pearl_create(&cfg, zero_prob_draft, peak5_verify, nullptr, &zctx);
        CHECK(eng != nullptr);
        llama_token anchor = 0;
        llama_token emitted[16] = {};
        llama_pearl_step_result res{};
        CHECK(llama_pearl_step(eng, &anchor, 1, 0, emitted, 16, &res));
        CHECK(res.n_accepted == 0);
        CHECK(res.n_emitted == 1);
        CHECK(emitted[0] == 5);
        llama_pearl_destroy(eng);

        // C++ PearlEngine wrapper: stochastic mode draft_cb returning tokens without filling *out_probs must fail (-1)
        newt::PearlEngine cpp_eng(
                cfg,
                [](const std::vector<llama_token> &, int32_t, int32_t n_draft,
                   std::vector<llama_token> & out_tokens,
                   std::vector<float> * out_probs, const void *) -> int32_t {
                    out_tokens.assign((size_t) n_draft, 2);
                    if (out_probs) {
                        out_probs->clear(); // missing probs in stochastic mode!
                    }
                    return n_draft;
                },
                [](const std::vector<llama_token> & vtoks, int32_t, std::vector<float> & logits) -> bool {
                    logits.assign(vtoks.size() * (size_t) V, 0.0f);
                    return true;
                });
        CHECK(cpp_eng.valid());
        std::vector<llama_token> cpp_emitted;
        CHECK(!cpp_eng.step({ 0 }, 0, cpp_emitted));
    }

    // 7c. NaN at logits[0] must NOT silently select token 0 in argmax_row & llama_zaya_fast_top1
    {
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        const float logits_nan0[6] = { nan_f, -5.0f, -2.0f, 3.5f, nan_f, 1.0f };
        const float logits_all_neg_nan0[4] = { nan_f, -100.0f, -50.0f, -75.0f };

        // argmax_row via greedy llama_pearl_softmax_sample
        CHECK(llama_pearl_softmax_sample(logits_nan0, 6, 0.0f, nullptr, nullptr) == 3);
        CHECK(llama_pearl_softmax_sample(logits_all_neg_nan0, 4, 0.0f, nullptr, nullptr) == 2);

        // argmax_row via greedy llama_pearl_verify_exact
        float verify_nan[12];
        std::memcpy(verify_nan,     logits_nan0, 6 * sizeof(float));
        std::memcpy(verify_nan + 6, logits_nan0, 6 * sizeof(float));
        llama_token d_tok = 3;
        llama_token emitted[2] = { -1, -1 };
        const int32_t n_acc = llama_pearl_verify_exact(
                verify_nan, 6, &d_tok, nullptr, 1, 0.0f, nullptr, nullptr, nullptr, nullptr, emitted);
        CHECK(n_acc == 1);
        CHECK(emitted[0] == 3);
        CHECK(emitted[1] == 3);

        // llama_zaya_fast_top1 with p_min == 0 and p_min > 0
        llama_token tok = -1;
        float prob = 0.0f;
        uint64_t exp_calls = 999;
        CHECK(llama_zaya_fast_top1(logits_nan0, 6, 0.0f, &tok, &prob, &exp_calls));
        CHECK(tok == 3);
        CHECK(exp_calls == 0);

        CHECK(llama_zaya_fast_top1(logits_nan0, 6, 0.5f, &tok, &prob, &exp_calls));
        CHECK(tok == 3);
        CHECK(std::isfinite(prob) && prob > 0.85f);

        CHECK(llama_zaya_fast_top1(logits_all_neg_nan0, 4, 0.0f, &tok, &prob, &exp_calls));
        CHECK(tok == 2);
    }

    // 7d. llama_zaya_sf_plan(n_draft=3, block_size=4) with all drafts accepted (n_accepted == d)
    {
        const llama_zaya_sf_layout lay4 = llama_zaya_sf_plan(/*n_draft=*/3, /*block_size=*/4, /*mask_token=*/4, /*n_past=*/10);
        CHECK(lay4.n_draft == 2); // clamped to blk - 2
        CHECK(lay4.n_verify == 3);
        CHECK(lay4.n_mask == 4);
        CHECK(lay4.total_tokens == 7);

        const int32_t n_embd = 4;
        std::vector<float> hidden((size_t) lay4.total_tokens * (size_t) n_embd, 1.0f);
        for (int32_t n_acc = 0; n_acc <= lay4.n_draft; ++n_acc) {
            int32_t row0 = -1, n_avail = -1;
            CHECK(llama_zaya_sf_hidden_range(&lay4, n_acc, &row0, &n_avail));
            CHECK(row0 >= lay4.n_verify && row0 < lay4.total_tokens);
            CHECK(n_avail >= 1);
            std::vector<float> out_h((size_t) n_avail * (size_t) n_embd, 0.0f);
            CHECK(llama_zaya_sf_extract_hidden(&lay4, hidden.data(), n_embd, n_acc, out_h.data()) == n_avail);
        }

        // block_size=3 -> d=1, n_accepted=1 still succeeds
        const llama_zaya_sf_layout lay3 = llama_zaya_sf_plan(3, 3, 4, 0);
        CHECK(lay3.n_draft == 1);
        int32_t r0 = -1, na = -1;
        CHECK(llama_zaya_sf_hidden_range(&lay3, lay3.n_draft, &r0, &na));
        CHECK(na == 1);

        // block_size < 3 -> d=0, disabled cleanly
        const llama_zaya_sf_layout lay2 = llama_zaya_sf_plan(1, 2, 4, 0);
        CHECK(lay2.n_draft == 0);
        CHECK(lay2.total_tokens == 0);
    }

    // 7e. llama_pearl_take_prefetch validates bg_out_tokens[0] == expected_anchor and returns [1..]
    {
        const int32_t V = 64;
        auto fixed_prefetch_draft = [](
                const llama_token *, int32_t, int32_t, int32_t n_draft,
                llama_token * out_toks, float *, const void *, void *) -> int32_t {
            // Slot 0 = predicted bonus token (42), slots 1.. = continuation drafts (10, 11, 12, ...)
            if (n_draft <= 0) {
                return 0;
            }
            out_toks[0] = 42;
            for (int32_t i = 1; i < n_draft; ++i) {
                out_toks[i] = (llama_token) (9 + i);
            }
            return n_draft;
        };

        llama_pearl_config cfg = llama_pearl_config_default(V);
        llama_pearl_engine * eng = llama_pearl_create(&cfg, fixed_prefetch_draft, nullptr, nullptr, nullptr);
        CHECK(eng != nullptr);

        // Hit when expected_anchor matches bg_out_tokens[0] (42)
        const llama_token pref[3] = { 1, 2, 3 };
        CHECK(llama_pearl_prefetch_async(eng, pref, 3, /*n_past=*/3, /*n_draft=*/1 + 4));
        llama_pearl_wait_prefetch(eng);
        llama_token out_hit[4] = {};
        const int32_t n_hit = llama_pearl_take_prefetch(eng, /*expected_anchor=*/42, /*expected_n_past=*/3, out_hit, 4);
        CHECK(n_hit == 4);
        CHECK(out_hit[0] == 10 && out_hit[1] == 11 && out_hit[2] == 12 && out_hit[3] == 13);

        // Miss when expected_anchor != bg_out_tokens[0] (e.g. 99 != 42)
        CHECK(llama_pearl_prefetch_async(eng, pref, 3, /*n_past=*/3, /*n_draft=*/1 + 4));
        llama_token out_miss[4] = {};
        const int32_t n_miss = llama_pearl_take_prefetch(eng, /*expected_anchor=*/99, /*expected_n_past=*/3, out_miss, 4);
        CHECK(n_miss == 0);

        llama_pearl_destroy(eng);
    }

    std::printf("  ALL EDGE-CASE REGRESSION CHECKS PASSED.\n");
}

} // namespace

int main() {
    test_lossless_greedy_equivalence();
    test_lossless_stochastic_rejection_sampling();
    test_async_overlap_speedup_and_stress();
    test_adaptive_gamma_controller();
    test_peagle_single_pass_and_pearl_integration();
    test_zaya_single_forward_and_fast_top1();
    test_edge_case_regressions();

    std::printf("\nALL PEARL + P-EAGLE + ZAYA SINGLE-FORWARD TESTS PASSED!\n");
    return 0;
}
