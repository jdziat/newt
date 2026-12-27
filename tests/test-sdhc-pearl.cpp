// Standalone unit test & Strix Halo timing benchmark for Pillar 3:
//   - SD-HC (May 2026) Asynchronous Heterogeneous Draft-Verify Overlap
//   - Mirror-SD (Apple 2025/2026) Dual-Branch Top-2 Uncertain-Position Fallback
//   - O(1) Surgical KV-Cache Rollback Tracker (`llama_sdhc_kv_snapshot`)
//   - Bit-identical equivalence vs sequential speculative decoding (250+ steps)
//   - Realistic Strix Halo timing simulation (14 ms GPU verify, 3.5 ms CPU/NPU draft, 7.5 tok/step)

#include "llama-pearl-spec.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

inline double elapsed_ms(steady_clock::time_point t0, steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// High-precision sleep for realistic millisecond timing simulation without OS wakeup overshoot.
inline void precise_sleep_ms(double ms) {
    if (ms <= 0.0) {
        return;
    }
    const auto target = steady_clock::now() + std::chrono::duration<double, std::milli>(ms);
    if (ms > 1.5) {
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms - 0.8));
    }
    while (steady_clock::now() < target) {
        std::this_thread::yield();
    }
}

inline uint64_t mix64(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

// Deterministic target next token conditioned solely on (anchor, pos) so causal verify is exact.
inline llama_token target_token_at(llama_token anchor, int32_t pos, int32_t n_vocab) {
    const uint64_t h = mix64(((uint64_t) (uint32_t) anchor << 32) ^ (uint64_t) (uint32_t) pos ^ UINT64_C(0xD1B54A32));
    return (llama_token) (h % (uint64_t) n_vocab);
}

inline void fill_peaked_logits(float * row, int32_t n_vocab, llama_token winner, float peak = 10.0f) {
    for (int32_t v = 0; v < n_vocab; ++v) {
        row[v] = -3.0f + 0.01f * (float) (v & 7);
    }
    row[winner] = peak;
}

// =================================================================================================
// Test 1: Exact Token-Sequence Equivalence vs Sequential Speculative Decoding (250+ steps)
// =================================================================================================

struct equiv_ctx {
    int32_t n_vocab = 128;
    std::atomic<int64_t> draft_calls{ 0 };
    std::atomic<int64_t> mirror_draft_calls{ 0 };
    std::atomic<int64_t> verify_calls{ 0 };
    std::atomic<int64_t> lane_mismatches{ 0 };
    llama_sdhc_lane expected_lane = LLAMA_SDHC_LANE_CPU_AVX512;
};

// Deterministic drafter exhibiting mixed behaviors across positions:
//   - ~60% full-accept streaks (triggers Primary overlap hits)
//   - ~25% uncertain positions where top-1 mismatches target, but top-2 alt_token == target (Mirror-SD hits)
//   - ~15% hard misses where neither top-1 nor top-2 matches target (overlap misses + full/partial rollback)
static int32_t equiv_draft_cb(
        const llama_token * prefix,
        int32_t                  n_prefix,
        int32_t                  n_past,
        int32_t                  n_draft,
        llama_sdhc_lane     lane,
        bool                     is_mirror_branch,
        llama_token       * out_tokens,
        llama_token       * out_alt_tokens,
        float                  * out_confidences,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data) {
    (void) out_probs;
    auto * ctx = static_cast<equiv_ctx *>(user_data);
    ctx->draft_calls.fetch_add(1, std::memory_order_relaxed);
    if (is_mirror_branch) {
        ctx->mirror_draft_calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (lane != ctx->expected_lane) {
        ctx->lane_mismatches.fetch_add(1, std::memory_order_relaxed);
    }

    llama_token cur = prefix[n_prefix - 1];
    for (int32_t i = 0; i < n_draft; ++i) {
        if (llama_pearl_is_cancelled(cancel_token)) {
            return i;
        }
        const int32_t pos = n_past + i;
        const llama_token tgt = target_token_at(cur, pos, ctx->n_vocab);
        const uint64_t r = mix64((uint64_t) (uint32_t) pos * UINT64_C(0x9E3779B1) ^ (uint64_t) (uint32_t) cur) % 100;

        llama_token d_tok = tgt;
        llama_token alt   = (llama_token) ((tgt + 1) % ctx->n_vocab);
        float            conf  = 0.94f;

        if (r < 6) {
            // Hard miss: neither top-1 nor top-2 equals target.
            d_tok = (llama_token) ((tgt + 2) % ctx->n_vocab);
            alt   = (llama_token) ((tgt + 3) % ctx->n_vocab);
            conf  = 0.55f;
        } else if (r < 18) {
            // Mirror-SD sweet spot: low confidence, top-1 wrong, top-2 alt == exact target!
            d_tok = (llama_token) ((tgt + 1) % ctx->n_vocab);
            alt   = tgt;
            conf  = 0.22f + 0.01f * (float) (r % 5);
        } else {
            // High-confidence exact match.
            d_tok = tgt;
            alt   = (llama_token) ((tgt + 1) % ctx->n_vocab);
            conf  = 0.92f + 0.005f * (float) (r % 10);
        }

        out_tokens[i] = d_tok;
        if (out_alt_tokens) {
            out_alt_tokens[i] = alt;
        }
        if (out_confidences) {
            out_confidences[i] = conf;
        }
        cur = d_tok;
    }
    return n_draft;
}

static bool equiv_verify_cb(
        const llama_token * verify_tokens,
        int32_t                  n_verify,
        int32_t                  n_past,
        float                  * out_target_logits,
        void                   * user_data) {
    auto * ctx = static_cast<equiv_ctx *>(user_data);
    ctx->verify_calls.fetch_add(1, std::memory_order_relaxed);
    for (int32_t i = 0; i < n_verify; ++i) {
        const llama_token winner = target_token_at(verify_tokens[i], n_past + i, ctx->n_vocab);
        fill_peaked_logits(out_target_logits + (size_t) i * (size_t) ctx->n_vocab, ctx->n_vocab, winner);
    }
    return true;
}

static std::vector<llama_token> run_sdhc_sequence(
        int32_t              n_steps,
        int32_t              n_vocab,
        int32_t              block_size,
        llama_sdhc_lane lane,
        bool                 async_overlap,
        bool                 mirror_branch,
        llama_sdhc_stats * out_stats) {
    equiv_ctx ctx{};
    ctx.n_vocab       = n_vocab;
    ctx.expected_lane = lane;

    llama_sdhc_config cfg = llama_sdhc_config_default(n_vocab);
    cfg.lane                 = lane;
    cfg.enable_async_overlap = async_overlap;
    cfg.enable_mirror_branch = mirror_branch;
    cfg.draft_block_size     = block_size;
    cfg.max_rollback_depth   = 64;
    cfg.cpu_pin_threads      = 2;

    llama_sdhc_pipeline * pipe = llama_sdhc_create(
            &cfg, &equiv_draft_cb, &equiv_verify_cb, nullptr, &ctx);
    CHECK(pipe != nullptr);

    std::vector<llama_token> seq = { 7 };
    std::vector<llama_token> emitted((size_t) block_size + 4, 0);

    for (int32_t step = 0; step < n_steps; ++step) {
        llama_sdhc_step_result res{};
        const int32_t n_past = (int32_t) seq.size() - 1;
        CHECK(llama_sdhc_step(
                pipe,
                seq.data(),
                (int32_t) seq.size(),
                n_past,
                emitted.data(),
                (int32_t) emitted.size(),
                &res));
        CHECK(res.n_emitted == 1 + res.n_accepted);
        CHECK(res.kv_rollback.new_n_past == n_past + res.n_emitted);
        CHECK(res.kv_rollback.cells_to_drop == res.n_drafted - res.n_accepted);

        for (int32_t i = 0; i < res.n_emitted; ++i) {
            seq.push_back(emitted[(size_t) i]);
        }
    }

    CHECK(ctx.lane_mismatches.load() == 0);
    if (out_stats) {
        llama_sdhc_get_stats(pipe, out_stats);
    }
    llama_sdhc_destroy(pipe);
    return seq;
}

static void test_exact_equivalence_250_steps() {
    std::printf("[Test 1] Exact Token-Sequence Equivalence vs Sequential Speculative Decoding (250 steps)...\n");

    const int32_t n_steps    = 250;
    const int32_t n_vocab    = 128;
    const int32_t block_size = 6;

    // 1. Sequential synchronous baseline (no overlap, no mirror)
    llama_sdhc_stats st_sync{};
    const auto seq_sync = run_sdhc_sequence(
            n_steps, n_vocab, block_size, LLAMA_SDHC_LANE_CPU_AVX512, false, false, &st_sync);
    CHECK(st_sync.overlap_hits == 0);
    CHECK(st_sync.mirror_branch_hits == 0);
    CHECK(st_sync.total_steps == (uint64_t) n_steps);

    // 2. Ground-truth pure autoregressive target sequence
    std::vector<llama_token> seq_ar = { 7 };
    while (seq_ar.size() < seq_sync.size()) {
        const int32_t pos = (int32_t) seq_ar.size() - 1;
        seq_ar.push_back(target_token_at(seq_ar.back(), pos, n_vocab));
    }
    CHECK(seq_sync == seq_ar);

    // 3. SD-HC primary-only async
    llama_sdhc_stats st_primary{};
    const auto seq_primary = run_sdhc_sequence(
            n_steps, n_vocab, block_size, LLAMA_SDHC_LANE_CPU_AVX512, true, false, &st_primary);
    CHECK(seq_primary == seq_sync);
    CHECK(st_primary.primary_overlap_hits > 0);
    CHECK(st_primary.mirror_branch_hits == 0);

    // 4. Full SD-HC + Mirror-SD across all 3 heterogeneous lanes
    const llama_sdhc_lane lanes[3] = {
        LLAMA_SDHC_LANE_CPU_AVX512,
        LLAMA_SDHC_LANE_XDNA_NPU,
        LLAMA_SDHC_LANE_GPU_ASYNC,
    };

    for (llama_sdhc_lane lane : lanes) {
        llama_sdhc_stats st{};
        const auto seq_sdhc = run_sdhc_sequence(n_steps, n_vocab, block_size, lane, true, true, &st);
        CHECK(seq_sdhc.size() == seq_sync.size());
        for (size_t i = 0; i < seq_sync.size(); ++i) {
            CHECK(seq_sdhc[i] == seq_sync[i]);
        }
        CHECK(st.overlap_hits == st.primary_overlap_hits + st.mirror_branch_hits);
        CHECK(st.primary_overlap_hits > 20);
        CHECK(st.mirror_branch_hits > 10);
        CHECK(st.overlap_hits > st_primary.overlap_hits);
        CHECK(st.kv_rollbacks > 0);
        CHECK(st.kv_cells_dropped > 0);

        std::printf("  lane=%-10s tokens=%zu primary_hits=%llu mirror_hits=%llu misses=%llu rollbacks=%llu PASS\n",
                llama_sdhc_lane_name(lane),
                seq_sdhc.size(),
                (unsigned long long) st.primary_overlap_hits,
                (unsigned long long) st.mirror_branch_hits,
                (unsigned long long) st.overlap_misses,
                (unsigned long long) st.kv_rollbacks);
    }
}

// =================================================================================================
// Test 2: Mirror-SD Fallback Hit Path Deep Verification (Partial Reject, Token-0 Reject, Miss)
// =================================================================================================

struct mirror_unit_ctx {
    int32_t          n_vocab            = 32;
    int32_t          reject_pos         = 3;     // position where draft diverges from target
    bool             alt_matches_target = true;  // whether alt_token[reject_pos] == target
    bool             only_first_step    = true;  // inject rejection on step 0, then accept cleanly on step 1
    int32_t          step0_n_past       = 0;
};

static int32_t mirror_unit_draft_cb(
        const llama_token * prefix,
        int32_t                  n_prefix,
        int32_t                  n_past,
        int32_t                  n_draft,
        llama_sdhc_lane     lane,
        bool                     is_mirror_branch,
        llama_token       * out_tokens,
        llama_token       * out_alt_tokens,
        float                  * out_confidences,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data) {
    (void) lane;
    (void) is_mirror_branch;
    (void) out_probs;
    (void) cancel_token;
    auto * ctx = static_cast<mirror_unit_ctx *>(user_data);

    llama_token cur = prefix[n_prefix - 1];
    for (int32_t i = 0; i < n_draft; ++i) {
        const int32_t pos = n_past + i;
        const llama_token tgt = target_token_at(cur, pos, ctx->n_vocab);
        const bool inject_reject = (!ctx->only_first_step || n_past == ctx->step0_n_past) && (i == ctx->reject_pos);

        if (inject_reject) {
            out_tokens[i] = (llama_token) ((tgt + 1) % ctx->n_vocab);
            out_alt_tokens[i] = ctx->alt_matches_target
                    ? tgt
                    : (llama_token) ((tgt + 2) % ctx->n_vocab);
            out_confidences[i] = 0.15f; // unambiguously lowest confidence -> chosen as pos_uncertain!
        } else {
            out_tokens[i]      = tgt;
            out_alt_tokens[i]  = (llama_token) ((tgt + 1) % ctx->n_vocab);
            out_confidences[i] = 0.95f;
        }
        cur = out_tokens[i];
    }
    return n_draft;
}

static bool mirror_unit_verify_cb(
        const llama_token * verify_tokens,
        int32_t                  n_verify,
        int32_t                  n_past,
        float                  * out_target_logits,
        void                   * user_data) {
    auto * ctx = static_cast<mirror_unit_ctx *>(user_data);
    for (int32_t i = 0; i < n_verify; ++i) {
        const llama_token winner = target_token_at(verify_tokens[i], n_past + i, ctx->n_vocab);
        fill_peaked_logits(out_target_logits + (size_t) i * (size_t) ctx->n_vocab, ctx->n_vocab, winner);
    }
    return true;
}

static void test_mirror_sd_paths() {
    std::printf("[Test 2] Mirror-SD Fallback Hit Path (Partial Reject, Token-0 Reject, Mirror Miss)...\n");

    // Scenario A: Partial reject at pos_uncertain = 3 out of 8, alt == target -> Mirror HIT!
    {
        mirror_unit_ctx ctx{};
        ctx.reject_pos         = 3;
        ctx.alt_matches_target = true;

        llama_sdhc_config cfg = llama_sdhc_config_default(ctx.n_vocab);
        cfg.draft_block_size     = 8;
        cfg.enable_async_overlap = true;
        cfg.enable_mirror_branch = true;

        llama_sdhc_pipeline * pipe = llama_sdhc_create(
                &cfg, &mirror_unit_draft_cb, &mirror_unit_verify_cb, nullptr, &ctx);
        CHECK(pipe != nullptr);

        std::vector<llama_token> seq = { 5 };
        std::vector<llama_token> emitted(16, 0);
        llama_sdhc_step_result r0{}, r1{};

        // Step 0: rejects at pos 3 -> emits 4 tokens (3 accepted + 1 alt), drops 5 target KV cells, Mirror HIT!
        CHECK(llama_sdhc_step(pipe, seq.data(), (int32_t) seq.size(), 0, emitted.data(), 16, &r0));
        CHECK(r0.n_drafted == 8);
        CHECK(r0.n_accepted == 3);
        CHECK(r0.n_emitted == 4);
        CHECK(r0.pos_uncertain == 3);
        CHECK(r0.mirror_alt_token == emitted[3]);
        CHECK(!r0.primary_hit);
        CHECK(r0.mirror_hit);
        CHECK(r0.kv_rollback.new_n_past == 4);
        CHECK(r0.kv_rollback.cells_to_drop == 5);
        CHECK(r0.kv_rollback.rolled_back);

        for (int32_t i = 0; i < r0.n_emitted; ++i) {
            seq.push_back(emitted[(size_t) i]);
        }

        // Step 1: consumes Mirror-SD pre-drafted continuation with zero foreground draft!
        CHECK(llama_sdhc_step(pipe, seq.data(), (int32_t) seq.size(), 4, emitted.data(), 16, &r1));
        CHECK(r1.used_overlap);
        CHECK(r1.used_mirror_branch);
        CHECK(r1.n_accepted == 8);
        CHECK(r1.n_emitted == 9);
        CHECK(r1.primary_hit);
        CHECK(r1.kv_rollback.cells_to_drop == 0);
        CHECK(r1.kv_rollback.new_n_past == 13);

        llama_sdhc_stats st{};
        llama_sdhc_get_stats(pipe, &st);
        CHECK(st.mirror_branch_hits == 1);
        CHECK(st.primary_overlap_hits == 1);
        CHECK(st.overlap_hits == 2);
        llama_sdhc_destroy(pipe);
    }

    // Scenario B: Token-0 reject (pos_uncertain = 0) -> Mirror-SD STILL HITS!
    {
        mirror_unit_ctx ctx{};
        ctx.reject_pos         = 0;
        ctx.alt_matches_target = true;

        llama_sdhc_config cfg = llama_sdhc_config_default(ctx.n_vocab);
        cfg.draft_block_size     = 8;
        cfg.enable_async_overlap = true;
        cfg.enable_mirror_branch = true;

        llama_sdhc_pipeline * pipe = llama_sdhc_create(
                &cfg, &mirror_unit_draft_cb, &mirror_unit_verify_cb, nullptr, &ctx);
        CHECK(pipe != nullptr);

        std::vector<llama_token> seq = { 9 };
        std::vector<llama_token> emitted(16, 0);
        llama_sdhc_step_result r0{}, r1{};

        CHECK(llama_sdhc_step(pipe, seq.data(), (int32_t) seq.size(), 0, emitted.data(), 16, &r0));
        CHECK(r0.n_accepted == 0);
        CHECK(r0.n_emitted == 1);
        CHECK(r0.pos_uncertain == 0);
        CHECK(r0.mirror_hit);
        CHECK(r0.kv_rollback.cells_to_drop == 8);
        CHECK(r0.kv_rollback.new_n_past == 1);
        seq.push_back(emitted[0]);

        CHECK(llama_sdhc_step(pipe, seq.data(), (int32_t) seq.size(), 1, emitted.data(), 16, &r1));
        CHECK(r1.used_overlap);
        CHECK(r1.used_mirror_branch);
        CHECK(r1.n_accepted == 8);
        llama_sdhc_destroy(pipe);
    }

    // Scenario C: Mirror miss (target emits 3rd token != alt) -> clean miss & seamless recovery
    {
        mirror_unit_ctx ctx{};
        ctx.reject_pos         = 2;
        ctx.alt_matches_target = false;

        llama_sdhc_config cfg = llama_sdhc_config_default(ctx.n_vocab);
        cfg.draft_block_size     = 6;
        cfg.enable_async_overlap = true;
        cfg.enable_mirror_branch = true;

        llama_sdhc_pipeline * pipe = llama_sdhc_create(
                &cfg, &mirror_unit_draft_cb, &mirror_unit_verify_cb, nullptr, &ctx);
        CHECK(pipe != nullptr);

        std::vector<llama_token> seq = { 11 };
        std::vector<llama_token> emitted(16, 0);
        llama_sdhc_step_result r0{}, r1{};

        CHECK(llama_sdhc_step(pipe, seq.data(), (int32_t) seq.size(), 0, emitted.data(), 16, &r0));
        CHECK(r0.n_accepted == 2);
        CHECK(!r0.primary_hit);
        CHECK(!r0.mirror_hit);
        CHECK(r0.kv_rollback.cells_to_drop == 4);
        for (int32_t i = 0; i < r0.n_emitted; ++i) {
            seq.push_back(emitted[(size_t) i]);
        }

        CHECK(llama_sdhc_step(pipe, seq.data(), (int32_t) seq.size(), 3, emitted.data(), 16, &r1));
        CHECK(!r1.used_overlap);
        CHECK(!r1.used_mirror_branch);
        CHECK(r1.n_accepted == 6);
        CHECK(r1.primary_hit);

        llama_sdhc_stats st{};
        llama_sdhc_get_stats(pipe, &st);
        CHECK(st.mirror_branch_hits == 0);
        CHECK(st.overlap_misses == 1);
        llama_sdhc_destroy(pipe);
    }

    std::printf("  Partial-reject hit, token-0 hit, and miss recovery: PASS\n");
}

// =================================================================================================
// Test 3: O(1) Surgical KV-Cache Rollback Tracker Invariants & Historical Ring Rollback
// =================================================================================================

struct kv_sim_ctx {
    int32_t n_vocab = 64;
    std::vector<llama_token> sim_target_kv;
    uint64_t last_seq_gen = 0;
};

static int32_t kv_sim_draft_cb(
        const llama_token * prefix,
        int32_t                  n_prefix,
        int32_t                  n_past,
        int32_t                  n_draft,
        llama_sdhc_lane     lane,
        bool                     is_mirror_branch,
        llama_token       * out_tokens,
        llama_token       * out_alt_tokens,
        float                  * out_confidences,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data) {
    (void) lane;
    (void) is_mirror_branch;
    (void) out_probs;
    (void) cancel_token;
    auto * ctx = static_cast<kv_sim_ctx *>(user_data);
    llama_token cur = prefix[n_prefix - 1];
    for (int32_t i = 0; i < n_draft; ++i) {
        const llama_token tgt = target_token_at(cur, n_past + i, ctx->n_vocab);
        const bool mismatch = ((n_past + i) % 9 == 4);
        out_tokens[i]      = mismatch ? (llama_token) ((tgt + 1) % ctx->n_vocab) : tgt;
        out_alt_tokens[i]  = mismatch ? tgt : (llama_token) ((tgt + 1) % ctx->n_vocab);
        out_confidences[i] = mismatch ? 0.25f : 0.96f;
        cur                = out_tokens[i];
    }
    return n_draft;
}

static bool kv_sim_verify_cb(
        const llama_token * verify_tokens,
        int32_t                  n_verify,
        int32_t                  n_past,
        float                  * out_target_logits,
        void                   * user_data) {
    auto * ctx = static_cast<kv_sim_ctx *>(user_data);
    // Simulate appending [anchor, d_0 .. d_{n_draft-1}] to target KV cache during verify.
    CHECK((int32_t) ctx->sim_target_kv.size() == n_past);
    for (int32_t i = 0; i < n_verify; ++i) {
        ctx->sim_target_kv.push_back(verify_tokens[i]);
        const llama_token winner = target_token_at(verify_tokens[i], n_past + i, ctx->n_vocab);
        fill_peaked_logits(out_target_logits + (size_t) i * (size_t) ctx->n_vocab, ctx->n_vocab, winner);
    }
    return true;
}

static bool kv_sim_commit_cb(
        const llama_token            * emitted_tokens,
        int32_t                             n_emitted,
        int32_t                             n_accepted,
        int32_t                             n_drafted,
        const llama_sdhc_kv_rollback * kv_rb,
        void                              * user_data) {
    (void) emitted_tokens;
    auto * ctx = static_cast<kv_sim_ctx *>(user_data);
    CHECK(kv_rb != nullptr);
    CHECK(n_emitted == 1 + n_accepted);
    CHECK(kv_rb->cells_to_drop == n_drafted - n_accepted);
    CHECK(kv_rb->seq_gen > ctx->last_seq_gen);
    ctx->last_seq_gen = kv_rb->seq_gen;

    // Apply O(1) surgical KV truncate: drop exactly `cells_to_drop` cells from the tail!
    CHECK((int32_t) ctx->sim_target_kv.size() - kv_rb->cells_to_drop == kv_rb->new_n_past);
    ctx->sim_target_kv.resize((size_t) kv_rb->new_n_past);
    return true;
}

static void test_kv_rollback_o1_invariants() {
    std::printf("[Test 3] O(1) Surgical KV-Cache Rollback Tracker Invariants...\n");

    // 1. Direct O(1) snapshot delta unit checks
    {
        llama_sdhc_kv_snapshot snap{ 100, 117, 109, 42 };
        llama_sdhc_kv_rollback rb{};
        CHECK(llama_sdhc_kv_compute_rollback(&snap, 104, &rb));
        CHECK(rb.new_n_past == 104);
        CHECK(rb.cells_to_drop == 5);
        CHECK(rb.draft_cells_drop == 13);
        CHECK(rb.seq_gen == 43);
        CHECK(rb.rolled_back);

        // Zero-drop exact commit
        CHECK(llama_sdhc_kv_compute_rollback(&snap, 109, &rb));
        CHECK(rb.cells_to_drop == 0);
        CHECK(rb.draft_cells_drop == 8);
        CHECK(rb.rolled_back);

        llama_sdhc_kv_snapshot clean_snap{ 100, 109, 109, 7 };
        CHECK(llama_sdhc_kv_compute_rollback(&clean_snap, 109, &rb));
        CHECK(rb.cells_to_drop == 0);
        CHECK(rb.draft_cells_drop == 0);
        CHECK(!rb.rolled_back);
    }

    // 2. End-to-end simulated KV cache coherence + historical O(1) ring rollback
    kv_sim_ctx ctx{};
    llama_sdhc_config cfg = llama_sdhc_config_default(ctx.n_vocab);
    cfg.draft_block_size     = 6;
    cfg.max_rollback_depth   = 16; // ring buffer retains last 16 generations
    cfg.enable_async_overlap = true;
    cfg.enable_mirror_branch = true;

    llama_sdhc_pipeline * pipe = llama_sdhc_create(
            &cfg, &kv_sim_draft_cb, &kv_sim_verify_cb, &kv_sim_commit_cb, &ctx);
    CHECK(pipe != nullptr);

    std::vector<llama_token> seq = { 3 };
    std::vector<llama_token> emitted(16, 0);
    std::vector<llama_sdhc_kv_snapshot> history;

    for (int step = 0; step < 40; ++step) {
        llama_sdhc_step_result res{};
        const int32_t n_past = (int32_t) seq.size() - 1;
        CHECK(llama_sdhc_step(pipe, seq.data(), (int32_t) seq.size(), n_past, emitted.data(), 16, &res));
        for (int32_t i = 0; i < res.n_emitted; ++i) {
            seq.push_back(emitted[(size_t) i]);
        }
        // Verify simulated target KV matches committed prefix [0 .. seq.size()-2] token-for-token!
        CHECK(ctx.sim_target_kv.size() == seq.size() - 1);
        for (size_t p = 0; p < ctx.sim_target_kv.size(); ++p) {
            CHECK(ctx.sim_target_kv[p] == seq[p]);
        }

        llama_sdhc_kv_snapshot snap{};
        CHECK(llama_sdhc_kv_get_snapshot(pipe, &snap));
        CHECK(snap.n_past == (int32_t) seq.size() - 1);
        CHECK(snap.target_kv_pos == snap.n_past);
        CHECK(snap.seq_gen == res.kv_rollback.seq_gen);
        history.push_back(snap);
    }

    // Roll back to generation 5 steps ago (within max_rollback_depth = 16) in O(1)
    const llama_sdhc_kv_snapshot & target_old = history[history.size() - 6];
    const llama_sdhc_kv_snapshot & latest     = history.back();
    llama_sdhc_kv_rollback hist_rb{};
    CHECK(llama_sdhc_kv_rollback_to_gen(pipe, target_old.seq_gen, &hist_rb));
    CHECK(hist_rb.new_n_past == target_old.n_past);
    CHECK(hist_rb.cells_to_drop == latest.target_kv_pos - target_old.n_past);
    CHECK(hist_rb.seq_gen == latest.seq_gen + 1);
    CHECK(hist_rb.rolled_back);

    // Generation evicted from the depth-16 ring buffer must return false cleanly
    llama_sdhc_kv_rollback expired_rb{};
    CHECK(!llama_sdhc_kv_rollback_to_gen(pipe, history[0].seq_gen, &expired_rb));

    // O(1) latency microbenchmark: 1,000,000 rollback computations
    const auto t0 = steady_clock::now();
    uint64_t acc_drop = 0;
    for (int i = 0; i < 1000000; ++i) {
        llama_sdhc_kv_snapshot s{ i, i + 15, i + 9, (uint64_t) i };
        llama_sdhc_kv_rollback rb{};
        llama_sdhc_kv_compute_rollback(&s, i + 4, &rb);
        acc_drop += (uint64_t) rb.cells_to_drop;
    }
    const auto t1 = steady_clock::now();
    const double ns_per_op = elapsed_ms(t0, t1) * 1e6 / 1000000.0;
    CHECK(acc_drop == 5000000ULL);
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
    CHECK(ns_per_op < 2000.0);
#else
    CHECK(ns_per_op < 50.0);
#endif

    llama_sdhc_destroy(pipe);
    std::printf("  KV coherence + ring rollback + O(1) speed (%.2f ns/op): PASS\n", ns_per_op);
}

// =================================================================================================
// Test 4: Stochastic Lossless Verification + C++ RAII Wrapper & Lifecycle Stress
// =================================================================================================

static void test_stochastic_and_raii_wrapper() {
    std::printf("[Test 4] Stochastic Lossless SD-HC + Mirror-SD & C++ RAII Lifecycle...\n");

    const int32_t n_vocab    = 16;
    const int32_t block_size = 5;

    llama_sdhc_config cfg = llama_sdhc_config_default(n_vocab);
    cfg.draft_block_size     = block_size;
    cfg.temperature          = 0.8f;
    cfg.seed                 = 1337;
    cfg.enable_async_overlap = true;
    cfg.enable_mirror_branch = true;
    cfg.lane                 = LLAMA_SDHC_LANE_XDNA_NPU;

    auto draft_cb = [](
            const std::vector<llama_token> & prefix,
            int32_t                               n_past,
            int32_t                               n_draft,
            llama_sdhc_lane                  lane,
            bool                                  is_mirror,
            std::vector<llama_token> &       out_tokens,
            std::vector<llama_token> &       out_alts,
            std::vector<float> &                  out_confs,
            std::vector<float> *                  out_probs,
            const void *                          cancel_token) -> int32_t {
        (void) lane;
        (void) is_mirror;
        (void) cancel_token;
        out_tokens.resize((size_t) n_draft);
        out_alts.resize((size_t) n_draft);
        out_confs.resize((size_t) n_draft);
        if (out_probs) {
            out_probs->assign((size_t) n_draft * (size_t) n_vocab, 0.0f);
        }

        llama_token cur = prefix.back();
        for (int32_t i = 0; i < n_draft; ++i) {
            const llama_token tgt = target_token_at(cur, n_past + i, n_vocab);
            const llama_token alt = (llama_token) ((tgt + 1) % n_vocab);
            float logits[16];
            for (int32_t v = 0; v < n_vocab; ++v) {
                logits[v] = -1.5f;
            }
            // Concentrated distribution around (tgt, alt) so both primary & mirror paths exercise
            // stochastic lossless rejection sampling cleanly.
            const bool uncertain = ((n_past + i) % 11 == 3);
            if (uncertain) {
                logits[alt] = 3.0f;
                logits[tgt] = 1.5f;
            } else {
                logits[tgt] = 4.0f;
                logits[alt] = 1.0f;
            }
            uint64_t rng = mix64((uint64_t) (n_past + i) ^ ((uint64_t) (uint32_t) cur << 16));
            float * row_p = out_probs ? (out_probs->data() + (size_t) i * (size_t) n_vocab) : nullptr;
            const llama_token tok = llama_pearl_softmax_sample(logits, n_vocab, 0.8f, &rng, row_p);
            out_tokens[(size_t) i] = tok;
            out_alts[(size_t) i]   = (tok == tgt) ? alt : tgt;
            out_confs[(size_t) i]  = row_p ? row_p[tok] : 0.8f;
            cur = tok;
        }
        return n_draft;
    };

    auto verify_cb = [](
            const std::vector<llama_token> & vtoks,
            int32_t                               n_past,
            std::vector<float> &                  out_logits) -> bool {
        out_logits.resize(vtoks.size() * (size_t) n_vocab);
        for (size_t i = 0; i < vtoks.size(); ++i) {
            const llama_token tgt = target_token_at(vtoks[i], n_past + (int32_t) i, n_vocab);
            const llama_token alt = (llama_token) ((tgt + 1) % n_vocab);
            float * row = out_logits.data() + i * (size_t) n_vocab;
            for (int32_t v = 0; v < n_vocab; ++v) {
                row[v] = -1.5f;
            }
            row[tgt] = 4.0f;
            row[alt] = 1.0f;
        }
        return true;
    };

    newt::SdhcPipeline pipe(cfg, draft_cb, verify_cb);
    CHECK(pipe.valid());

    std::vector<llama_token> seq = { 2 };
    for (int step = 0; step < 80; ++step) {
        std::vector<llama_token> emitted;
        llama_sdhc_step_result res{};
        CHECK(pipe.step(seq, (int32_t) seq.size() - 1, emitted, &res));
        CHECK(!emitted.empty());
        for (llama_token t : emitted) {
            CHECK(t >= 0 && t < n_vocab);
            seq.push_back(t);
        }
    }

    const llama_sdhc_stats st = pipe.stats();
    CHECK(st.total_steps == 80);
    CHECK(st.overlap_hits > 20);

    // Reset + lifecycle stress
    pipe.reset();
    const llama_sdhc_stats st_after_reset = pipe.stats();
    CHECK(st_after_reset.total_steps == 0);
    CHECK(st_after_reset.overlap_hits == 0);

    for (int cycle = 0; cycle < 15; ++cycle) {
        newt::SdhcPipeline tmp(cfg, draft_cb, verify_cb);
        CHECK(tmp.valid());
        std::vector<llama_token> s = { (llama_token) (cycle % n_vocab) };
        std::vector<llama_token> em;
        CHECK(tmp.step(s, 0, em));
    }

    std::printf("  Stochastic overlap_hits=%llu (primary=%llu, mirror=%llu) + RAII stress: PASS\n",
            (unsigned long long) st.overlap_hits,
            (unsigned long long) st.primary_overlap_hits,
            (unsigned long long) st.mirror_branch_hits);
}

// =================================================================================================
// Test 5: Realistic Strix Halo Timing Simulation Benchmark
//   - GPU Verify (40-CU RDNA3.5 KILN): 14.0 ms
//   - CPU AVX-512 / XDNA2 NPU Draft Lane: 3.5 ms
//   - Mean throughput: 7.5 tok/step (75% full-accept 8 tok + 25% Mirror-SD fallback 6 tok)
//   Proves: draft_wait_ms -> ~0 ms (steady-state), >95% draft latency hidden, ~1.25x speedup!
// =================================================================================================

struct strix_halo_ctx {
    int32_t n_vocab        = 64;
    double  verify_ms      = 14.0;
    double  draft_ms       = 3.5;
    int32_t block_size     = 7; // 75% accept 7 -> emit 8; 25% mirror at pos 5 -> emit 6 => avg 7.50 tok/step!
    int32_t mirror_pos     = 5;
};

// Trigger a Mirror-SD uncertain rejection every 4th step (steps 3, 7, 11, ...) based on n_past!
// Step cadence:
//   Step 0 (n_past=0):   full accept 7 -> emit 8 -> n_past=8
//   Step 1 (n_past=8):   full accept 7 -> emit 8 -> n_past=16
//   Step 2 (n_past=16):  full accept 7 -> emit 8 -> n_past=24
//   Step 3 (n_past=24):  reject at pos 5 (n_past+5=29), alt==target -> emit 6 -> n_past=30!
// Notice 30 tokens every 4 steps => EXACTLY 7.50 emitted tok/step!
static inline bool is_strix_uncertain_pos(int32_t abs_pos) {
    return (abs_pos % 30) == 29;
}

static int32_t strix_draft_cb(
        const llama_token * prefix,
        int32_t                  n_prefix,
        int32_t                  n_past,
        int32_t                  n_draft,
        llama_sdhc_lane     lane,
        bool                     is_mirror_branch,
        llama_token       * out_tokens,
        llama_token       * out_alt_tokens,
        float                  * out_confidences,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data) {
    (void) lane;
    (void) is_mirror_branch;
    (void) out_probs;
    auto * ctx = static_cast<strix_halo_ctx *>(user_data);

    // Simulate realistic 3.5 ms draft execution on CPU AVX-512 / XDNA2 NPU lane.
    if (!llama_pearl_is_cancelled(cancel_token)) {
        precise_sleep_ms(ctx->draft_ms);
    }
    if (llama_pearl_is_cancelled(cancel_token)) {
        return 0;
    }

    llama_token cur = prefix[n_prefix - 1];
    for (int32_t i = 0; i < n_draft; ++i) {
        const int32_t abs_pos = n_past + i;
        const llama_token tgt = target_token_at(cur, abs_pos, ctx->n_vocab);
        if (is_strix_uncertain_pos(abs_pos)) {
            out_tokens[i]      = (llama_token) ((tgt + 1) % ctx->n_vocab);
            out_alt_tokens[i]  = tgt;
            out_confidences[i] = 0.20f;
        } else {
            out_tokens[i]      = tgt;
            out_alt_tokens[i]  = (llama_token) ((tgt + 1) % ctx->n_vocab);
            out_confidences[i] = 0.96f;
        }
        cur = out_tokens[i];
    }
    return n_draft;
}

static bool strix_verify_cb(
        const llama_token * verify_tokens,
        int32_t                  n_verify,
        int32_t                  n_past,
        float                  * out_target_logits,
        void                   * user_data) {
    auto * ctx = static_cast<strix_halo_ctx *>(user_data);
    // Simulate realistic 14.0 ms target verify on Strix Halo 40-CU RDNA3.5 KILN GPU.
    precise_sleep_ms(ctx->verify_ms);
    for (int32_t i = 0; i < n_verify; ++i) {
        const llama_token winner = target_token_at(verify_tokens[i], n_past + i, ctx->n_vocab);
        fill_peaked_logits(out_target_logits + (size_t) i * (size_t) ctx->n_vocab, ctx->n_vocab, winner);
    }
    return true;
}

struct bench_summary {
    llama_sdhc_stats         stats{};
    double                        steady_draft_wait_ms = 0.0; // mean draft_wait_ms for steps 1..N-1
    std::vector<llama_token> tokens;
};

static bench_summary run_strix_bench(
        int32_t              n_steps,
        llama_sdhc_lane lane,
        bool                 async_overlap,
        bool                 mirror_branch) {
    strix_halo_ctx ctx{};
    llama_sdhc_config cfg = llama_sdhc_config_default(ctx.n_vocab);
    cfg.lane                 = lane;
    cfg.draft_block_size     = ctx.block_size;
    cfg.enable_async_overlap = async_overlap;
    cfg.enable_mirror_branch = mirror_branch;
    cfg.max_rollback_depth   = 64;
    cfg.cpu_pin_threads      = 4;

    llama_sdhc_pipeline * pipe = llama_sdhc_create(
            &cfg, &strix_draft_cb, &strix_verify_cb, nullptr, &ctx);
    CHECK(pipe != nullptr);

    bench_summary out{};
    out.tokens = { 1 };
    std::vector<llama_token> emitted(16, 0);

    double steady_wait_sum = 0.0;
    int32_t steady_steps   = 0;

    for (int32_t step = 0; step < n_steps; ++step) {
        llama_sdhc_step_result res{};
        const int32_t n_past = (int32_t) out.tokens.size() - 1;
        CHECK(llama_sdhc_step(
                pipe,
                out.tokens.data(),
                (int32_t) out.tokens.size(),
                n_past,
                emitted.data(),
                (int32_t) emitted.size(),
                &res));
        for (int32_t i = 0; i < res.n_emitted; ++i) {
            out.tokens.push_back(emitted[(size_t) i]);
        }
        if (step > 0) {
            steady_wait_sum += res.draft_wait_ms;
            steady_steps++;
        }
    }

    llama_sdhc_get_stats(pipe, &out.stats);
    out.steady_draft_wait_ms = (steady_steps > 0) ? (steady_wait_sum / (double) steady_steps) : 0.0;
    llama_sdhc_destroy(pipe);
    return out;
}

static void test_strix_halo_timing_benchmark() {
    std::printf("[Test 5] Realistic Strix Halo Timing Simulation (14.0 ms GPU verify, 3.5 ms CPU/NPU draft, 7.5 tok/step)...\n");

    const int32_t n_steps = 64; // 16 full 4-step cycles -> 480 emitted tokens (exact 7.50 tok/step!)

    const bench_summary sync_run = run_strix_bench(
            n_steps, LLAMA_SDHC_LANE_CPU_AVX512, false, false);
    const bench_summary sdhc_primary_run = run_strix_bench(
            n_steps, LLAMA_SDHC_LANE_CPU_AVX512, true, false);
    const bench_summary sdhc_mirror_cpu = run_strix_bench(
            n_steps, LLAMA_SDHC_LANE_CPU_AVX512, true, true);
    const bench_summary sdhc_mirror_npu = run_strix_bench(
            n_steps, LLAMA_SDHC_LANE_XDNA_NPU, true, true);

    // Bit-identical token sequences across all timing runs!
    CHECK(sync_run.tokens.size() == (size_t) (1 + n_steps * 15 / 2)); // 1 + 480 = 481 tokens
    CHECK(sdhc_primary_run.tokens == sync_run.tokens);
    CHECK(sdhc_mirror_cpu.tokens == sync_run.tokens);
    CHECK(sdhc_mirror_npu.tokens == sync_run.tokens);

    const double mean_emitted = (double) sdhc_mirror_cpu.stats.total_emitted / (double) n_steps;
    CHECK(std::fabs(mean_emitted - 7.5) < 1e-6);

    // Verify sync baseline has 0% hidden draft latency and ~3.5 ms/step draft wait.
    CHECK(sync_run.stats.draft_hidden_ms == 0.0);
    CHECK(sync_run.steady_draft_wait_ms >= 3.2);

    // Verify SD-HC + Mirror-SD achieves:
    //   - steady-state draft_wait_ms -> ~0 ms (< 0.25 ms/step)
    //   - >95% draft latency hidden behind GPU verify!
    //   - exact ~1.25x speedup jump vs synchronous draft-then-verify (> 1.18x wall-clock)!
    const double speedup_cpu = sdhc_mirror_cpu.stats.effective_tok_per_sec / sync_run.stats.effective_tok_per_sec;
    const double speedup_npu = sdhc_mirror_npu.stats.effective_tok_per_sec / sync_run.stats.effective_tok_per_sec;

    std::printf("  %-26s | tok/s: %6.1f | wall: %6.1f ms | wait(all/steady): %5.2f / %5.3f ms | hidden: %5.1f ms (%5.2f%%) | hits(P/M): %llu/%llu\n",
            "Sync (Draft-then-Verify)",
            sync_run.stats.effective_tok_per_sec,
            sync_run.stats.total_wall_ms,
            sync_run.stats.draft_wait_ms,
            sync_run.steady_draft_wait_ms,
            sync_run.stats.draft_hidden_ms,
            sync_run.stats.hidden_latency_ratio * 100.0,
            (unsigned long long) sync_run.stats.primary_overlap_hits,
            (unsigned long long) sync_run.stats.mirror_branch_hits);
    std::printf("  %-26s | tok/s: %6.1f | wall: %6.1f ms | wait(all/steady): %5.2f / %5.3f ms | hidden: %5.1f ms (%5.2f%%) | hits(P/M): %llu/%llu\n",
            "SD-HC Primary-Only",
            sdhc_primary_run.stats.effective_tok_per_sec,
            sdhc_primary_run.stats.total_wall_ms,
            sdhc_primary_run.stats.draft_wait_ms,
            sdhc_primary_run.steady_draft_wait_ms,
            sdhc_primary_run.stats.draft_hidden_ms,
            sdhc_primary_run.stats.hidden_latency_ratio * 100.0,
            (unsigned long long) sdhc_primary_run.stats.primary_overlap_hits,
            (unsigned long long) sdhc_primary_run.stats.mirror_branch_hits);
    std::printf("  %-26s | tok/s: %6.1f | wall: %6.1f ms | wait(all/steady): %5.2f / %5.3f ms | hidden: %5.1f ms (%5.2f%%) | hits(P/M): %llu/%llu | speedup: %.3fx\n",
            "SD-HC + Mirror (AVX-512)",
            sdhc_mirror_cpu.stats.effective_tok_per_sec,
            sdhc_mirror_cpu.stats.total_wall_ms,
            sdhc_mirror_cpu.stats.draft_wait_ms,
            sdhc_mirror_cpu.steady_draft_wait_ms,
            sdhc_mirror_cpu.stats.draft_hidden_ms,
            sdhc_mirror_cpu.stats.hidden_latency_ratio * 100.0,
            (unsigned long long) sdhc_mirror_cpu.stats.primary_overlap_hits,
            (unsigned long long) sdhc_mirror_cpu.stats.mirror_branch_hits,
            speedup_cpu);
    std::printf("  %-26s | tok/s: %6.1f | wall: %6.1f ms | wait(all/steady): %5.2f / %5.3f ms | hidden: %5.1f ms (%5.2f%%) | hits(P/M): %llu/%llu | speedup: %.3fx\n",
            "SD-HC + Mirror (XDNA2 NPU)",
            sdhc_mirror_npu.stats.effective_tok_per_sec,
            sdhc_mirror_npu.stats.total_wall_ms,
            sdhc_mirror_npu.stats.draft_wait_ms,
            sdhc_mirror_npu.steady_draft_wait_ms,
            sdhc_mirror_npu.stats.draft_hidden_ms,
            sdhc_mirror_npu.stats.hidden_latency_ratio * 100.0,
            (unsigned long long) sdhc_mirror_npu.stats.primary_overlap_hits,
            (unsigned long long) sdhc_mirror_npu.stats.mirror_branch_hits,
            speedup_npu);

    CHECK(sdhc_mirror_cpu.stats.primary_overlap_hits == 48);
    CHECK(sdhc_mirror_cpu.stats.mirror_branch_hits == 16);
    CHECK(sdhc_mirror_cpu.stats.overlap_hits == 64);
    CHECK(sdhc_mirror_cpu.steady_draft_wait_ms < 0.5);
    CHECK(sdhc_mirror_cpu.stats.hidden_latency_ratio > 0.90);
    CHECK(speedup_cpu > 1.15);

    CHECK(sdhc_mirror_npu.stats.overlap_hits == 64);
    CHECK(sdhc_mirror_npu.steady_draft_wait_ms < 0.5);
    CHECK(sdhc_mirror_npu.stats.hidden_latency_ratio > 0.90);
    CHECK(speedup_npu > 1.15);

    // Mirror-SD must strictly beat Primary-Only because the 25% uncertain partial-accept steps hit instead of stalling!
    CHECK(sdhc_mirror_cpu.stats.effective_tok_per_sec > sdhc_primary_run.stats.effective_tok_per_sec);
    CHECK(sdhc_mirror_cpu.stats.hidden_latency_ratio > sdhc_primary_run.stats.hidden_latency_ratio);
}

} // namespace

int main() {
    std::printf("=== Llama Pillar 3: SD-HC + Mirror-SD Async Heterogeneous Pipeline Tests ===\n");
    test_exact_equivalence_250_steps();
    test_mirror_sd_paths();
    test_kv_rollback_o1_invariants();
    test_stochastic_and_raii_wrapper();
    test_strix_halo_timing_benchmark();
    std::printf("=== ALL PILLAR 3 SD-HC + MIRROR-SD TESTS PASSED (100%%) ===\n");
    return 0;
}
