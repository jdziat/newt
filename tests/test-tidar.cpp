#include "llama-tidar.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

#define TIDAR_CHECK(cond, ...)                                                           \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                  \
            std::fprintf(stderr, __VA_ARGS__);                                           \
            std::fprintf(stderr, "\n");                                                  \
            ++g_failed;                                                                  \
            return false;                                                                \
        }                                                                                \
    } while (0)

static bool is_neg_inf_f32(float v) {
    return std::isinf(v) && v < 0.0f;
}

// =================================================================================================
// Test 1: Exhaustive TiDAR Hybrid Attention Mask Verification (F32 & F16)
// =================================================================================================

static bool verify_mask_case(int32_t n_past, int32_t V, int32_t D, int32_t verify_anchor_len) {
    const int32_t Q          = V + D;
    const int32_t N_KV       = n_past + Q;
    const int32_t eff_anchor = (verify_anchor_len < 0) ? V : verify_anchor_len;

    std::vector<float>       mask_f32(static_cast<size_t>(Q) * static_cast<size_t>(N_KV), 123.0f);
    std::vector<ggml_fp16_t> mask_f16(static_cast<size_t>(Q) * static_cast<size_t>(N_KV), 0x1234u);

    TIDAR_CHECK(
            llama_tidar_build_mask_f32(n_past, V, D, verify_anchor_len, mask_f32.data()),
            "build_mask_f32 failed for n_past=%d V=%d D=%d anchor=%d",
            n_past, V, D, verify_anchor_len);
    TIDAR_CHECK(
            llama_tidar_build_mask_f16(n_past, V, D, verify_anchor_len, mask_f16.data()),
            "build_mask_f16 failed for n_past=%d V=%d D=%d anchor=%d",
            n_past, V, D, verify_anchor_len);

    // Exhaustively check EVERY cell (q, k) in [0..Q-1] x [0..N_KV-1]
    for (int32_t q = 0; q < Q; ++q) {
        for (int32_t k = 0; k < N_KV; ++k) {
            bool expect_visible = false;
            if (k < n_past) {
                // Prefix [0 .. n_past-1]: visible to ALL V + D query tokens
                expect_visible = true;
            } else if (q < V) {
                // Verify block rows: causal within verify, NEVER sees draft block
                if (k < n_past + V) {
                    const int32_t j = k - n_past;
                    expect_visible  = (j <= q);
                } else {
                    expect_visible  = false; // verify-no-draft-leak
                }
            } else {
                // Draft block rows: sees prefix + verify anchor prefix + bidirectional draft block
                if (k < n_past + V) {
                    const int32_t j = k - n_past;
                    expect_visible  = (j < eff_anchor);
                } else {
                    expect_visible  = true; // draft-bidirectional
                }
            }

            const size_t      idx = static_cast<size_t>(q) * static_cast<size_t>(N_KV) + static_cast<size_t>(k);
            const float       v32 = mask_f32[idx];
            const ggml_fp16_t v16 = mask_f16[idx];
            const float       rt  = llama_tidar_fp16_to_fp32(v16);

            if (expect_visible) {
                TIDAR_CHECK(
                        v32 == 0.0f,
                        "F32 visible cell mismatch at (q=%d,k=%d) n_past=%d V=%d D=%d anchor=%d: got %f",
                        q, k, n_past, V, D, verify_anchor_len, v32);
                TIDAR_CHECK(
                        v16 == 0x0000u && rt == 0.0f,
                        "F16 visible cell mismatch at (q=%d,k=%d): bits=0x%04x rt=%f",
                        q, k, static_cast<unsigned>(v16), rt);
            } else {
                TIDAR_CHECK(
                        is_neg_inf_f32(v32),
                        "F32 masked cell mismatch at (q=%d,k=%d) n_past=%d V=%d D=%d anchor=%d: got %f",
                        q, k, n_past, V, D, verify_anchor_len, v32);
                TIDAR_CHECK(
                        v16 == 0xFC00u && is_neg_inf_f32(rt),
                        "F16 masked cell mismatch at (q=%d,k=%d): bits=0x%04x rt=%f",
                        q, k, static_cast<unsigned>(v16), rt);
            }
        }
    }

    // Also verify RoPE position IDs
    std::vector<llama_pos> pos(static_cast<size_t>(Q), -1);
    TIDAR_CHECK(
            llama_tidar_build_positions(n_past, V, D, verify_anchor_len, pos.data()),
            "build_positions failed");
    for (int32_t i = 0; i < V; ++i) {
        TIDAR_CHECK(pos[static_cast<size_t>(i)] == n_past + i, "verify pos mismatch at %d", i);
    }
    for (int32_t d = 0; d < D; ++d) {
        TIDAR_CHECK(
                pos[static_cast<size_t>(V + d)] == n_past + eff_anchor + d,
                "draft pos mismatch at %d", d);
    }

    return true;
}

static bool test_mask_exhaustive() {
    const int32_t pasts[] = {0, 128};
    const int32_t vs[]    = {4, 8};
    const int32_t ds[]    = {8, 16};

    for (int32_t n_past : pasts) {
        for (int32_t V : vs) {
            for (int32_t D : ds) {
                // Full verify anchor (-1 and V) plus speculative prefix anchors (0, 1, V/2)
                const int32_t anchors[] = {-1, V, 0, 1, V / 2};
                for (int32_t a : anchors) {
                    if (!verify_mask_case(n_past, V, D, a)) {
                        return false;
                    }
                }
            }
        }
    }

    // Invalid argument rejection checks
    float dummy = 0.0f;
    ggml_fp16_t dummy16 = 0;
    TIDAR_CHECK(!llama_tidar_build_mask_f32(-1, 4, 8, -1, &dummy), "negative n_past must fail");
    TIDAR_CHECK(!llama_tidar_build_mask_f32(0, 0, 0, -1, &dummy), "Q==0 must fail");
    TIDAR_CHECK(!llama_tidar_build_mask_f32(0, 4, 8, 5, &dummy), "anchor > V must fail");
    TIDAR_CHECK(!llama_tidar_build_mask_f32(0, 4, 8, -1, nullptr), "null out_mask must fail");
    TIDAR_CHECK(!llama_tidar_build_mask_f16(0, 4, 8, 5, &dummy16), "f16 anchor > V must fail");

    // Verify F32 <-> F16 helper round-trip on representative values
    const float samples[] = {0.0f, -0.0f, 1.0f, -2.5f, 65504.0f, -std::numeric_limits<float>::infinity()};
    for (float s : samples) {
        const ggml_fp16_t h = llama_tidar_fp32_to_fp16(s);
        const float rt = llama_tidar_fp16_to_fp32(h);
        if (std::isinf(s)) {
            TIDAR_CHECK(std::isinf(rt) && (rt < 0) == (s < 0), "fp16 inf roundtrip failed");
        } else {
            TIDAR_CHECK(std::fabs(rt - s) < 1e-3f, "fp16 roundtrip mismatch for %f -> %f", s, rt);
        }
    }

    return true;
}

// =================================================================================================
// Synthetic Stateful Deterministic Target LM for Exact AR vs TiDAR Equivalence & KV Invariants
// =================================================================================================

struct SyntheticTargetLM {
    int32_t n_vocab;

    // Deterministic next-token rule depending strictly on (pos, prev_token, rolling_hash).
    // Because it depends only on prefix [0..pos], verify logits are strictly causal and identical
    // between pure AR and TiDAR.
    llama_token next_token(const std::vector<llama_token> & prefix, int32_t pos) const {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int32_t i = 0; i <= pos; ++i) {
            h ^= static_cast<uint64_t>(prefix[static_cast<size_t>(i)] + 17 * (i + 1));
            h *= 0x100000001B3ULL;
        }
        return static_cast<llama_token>(h % static_cast<uint64_t>(n_vocab));
    }

    void fill_verify_logits_row(
            const std::vector<llama_token> & full_seq,
            int32_t                               pos,
            float                               * out_row) const {
        const llama_token target = next_token(full_seq, pos);
        for (int32_t v = 0; v < n_vocab; ++v) {
            out_row[v] = -2.0f + 0.01f * static_cast<float>((v * 7 + pos) % 13);
        }
        out_row[target] = 8.0f;
    }
};

// =================================================================================================
// Test 2: Exact Lossless Greedy Equivalence + Multi-Step O(1) KV Commit/Rollback Invariants
// =================================================================================================

static bool test_multistep_lossless_and_kv_invariants() {
    constexpr int32_t kVocab       = 64;
    constexpr int32_t kMaskToken   = 63;
    constexpr int32_t kGenTokens   = 64;

    SyntheticTargetLM lm{kVocab};
    const std::vector<llama_token> prompt = {5, 11, 23, 7, 19};

    // 1. Reference pure AR rollout
    std::vector<llama_token> ar_seq = prompt;
    for (int32_t step = 0; step < kGenTokens; ++step) {
        const int32_t pos = static_cast<int32_t>(ar_seq.size()) - 1;
        ar_seq.push_back(lm.next_token(ar_seq, pos));
    }

    // 2. Multi-step TiDAR single-pass rollout with explicit simulated KV cache
    llama_tidar_config cfg = llama_tidar_default_config(kVocab, kMaskToken, false);
    cfg.temperature       = 0.0f; // strict lossless greedy
    cfg.verify_mode       = LLAMA_TIDAR_VERIFY_STRICT;
    cfg.s2d2.enabled      = true;
    cfg.s2d2.d_min        = 1;
    cfg.s2d2.d_max        = 8;
    cfg.s2d2.d_init       = 4;

    llama_tidar_state * st = llama_tidar_create(&cfg);
    TIDAR_CHECK(st != nullptr, "llama_tidar_create failed");

    // Prefill prompt[0 .. P-2] into KV cache; anchor is prompt[P-1]
    std::vector<llama_token> kv_cache(prompt.begin(), prompt.end() - 1);
    llama_token              anchor = prompt.back();
    std::vector<llama_token> pending_candidates; // empty on step 0 (V = 1)
    std::vector<llama_token> tidar_generated;

    int32_t step_idx = 0;
    while (static_cast<int32_t>(tidar_generated.size()) < kGenTokens) {
        const int32_t n_past = static_cast<int32_t>(kv_cache.size());
        const int32_t V      = 1 + static_cast<int32_t>(pending_candidates.size());
        const int32_t D      = llama_tidar_get_block_size(st);
        const int32_t Q      = V + D;
        const int32_t N_KV   = n_past + Q;

        std::vector<llama_token> batch_tokens(static_cast<size_t>(Q));
        std::vector<llama_pos>   batch_pos(static_cast<size_t>(Q));
        std::vector<float>            batch_mask(static_cast<size_t>(Q) * static_cast<size_t>(N_KV));

        TIDAR_CHECK(
                llama_tidar_prepare_batch(
                        n_past,
                        anchor,
                        pending_candidates.empty() ? nullptr : pending_candidates.data(),
                        static_cast<int32_t>(pending_candidates.size()),
                        D,
                        kMaskToken,
                        -1,
                        batch_tokens.data(),
                        batch_pos.data(),
                        batch_mask.data(),
                        nullptr),
                "prepare_batch failed at step %d", step_idx);

        // Append [verify | draft] temporarily to simulated KV cache (just like single forward pass)
        kv_cache.insert(kv_cache.end(), batch_tokens.begin(), batch_tokens.end());
        TIDAR_CHECK(static_cast<int32_t>(kv_cache.size()) == N_KV, "KV length mismatch pre-step");

        // Build forward pass logits [ (V + D) * kVocab ]
        std::vector<float> logits(static_cast<size_t>(Q) * static_cast<size_t>(kVocab), 0.0f);

        // Causal verify rows: depend ONLY on prefix + verify[0..i] (never draft!)
        for (int32_t i = 0; i < V; ++i) {
            lm.fill_verify_logits_row(
                    kv_cache,
                    n_past + i,
                    logits.data() + static_cast<size_t>(i) * static_cast<size_t>(kVocab));
        }

        // Draft rows: deliberately mix exact matches, partial matches, and mismatches across steps
        // to stress-test full accept, partial accept, and 0-accept rollback paths!
        std::vector<llama_token> spec_prefix(kv_cache.begin(), kv_cache.begin() + n_past + V);
        // Predict the bonus token at end of verify block so draft[d] predicts the subsequent tokens
        const llama_token optimistic_bonus = lm.next_token(spec_prefix, n_past + V - 1);
        spec_prefix.push_back(optimistic_bonus);
        for (int32_t d = 0; d < D; ++d) {
            const llama_token true_tok = lm.next_token(spec_prefix, static_cast<int32_t>(spec_prefix.size()) - 1);
            spec_prefix.push_back(true_tok);

            llama_token draft_pred = true_tok;
            if (step_idx % 3 == 1 && d >= D / 2) {
                // Inject partial mismatch halfway through block
                draft_pred = (true_tok + 1) % (kVocab - 1);
            } else if (step_idx % 3 == 2) {
                // Inject total mismatch on token 0
                draft_pred = (true_tok + 7) % (kVocab - 1);
            }

            float * d_row = logits.data() + static_cast<size_t>(V + d) * static_cast<size_t>(kVocab);
            for (int32_t v = 0; v < kVocab; ++v) {
                d_row[v] = 0.0f;
            }
            d_row[draft_pred] = (step_idx % 3 == 2) ? 0.5f : 6.0f;
        }

        std::vector<llama_token> emitted(static_cast<size_t>(V), -1);
        std::vector<llama_token> next_draft(static_cast<size_t>(D), -1);
        llama_tidar_step_result  res{};

        TIDAR_CHECK(
                llama_tidar_step(
                        st,
                        n_past,
                        batch_tokens.data(),
                        V,
                        D,
                        -1,
                        logits.data(),
                        nullptr,
                        emitted.data(),
                        V,
                        next_draft.data(),
                        D,
                        nullptr,
                        &res),
                "llama_tidar_step failed at step %d", step_idx);

        // Verify exact KV commit/rollback invariants
        TIDAR_CHECK(res.n_accepted >= 1 && res.n_accepted <= V, "n_accepted out of [1, V]");
        TIDAR_CHECK(res.n_emitted == res.n_accepted, "n_emitted != n_accepted");
        TIDAR_CHECK(res.kv_keep_start == 0, "kv_keep_start must be 0");
        TIDAR_CHECK(res.kv_keep_len == n_past + res.n_accepted, "kv_keep_len mismatch");
        TIDAR_CHECK(res.kv_drop_start == res.kv_keep_len, "kv_drop_start mismatch");
        TIDAR_CHECK(res.kv_drop_verify == V - res.n_accepted, "kv_drop_verify mismatch");
        TIDAR_CHECK(res.kv_drop_draft == D, "kv_drop_draft mismatch");
        TIDAR_CHECK(res.kv_drop_total == (V - res.n_accepted) + D, "kv_drop_total mismatch");
        TIDAR_CHECK(res.kv_keep_len + res.kv_drop_total == N_KV, "KV cell conservation violated");
        TIDAR_CHECK(
                res.draft_conditioning_exact == (res.n_accepted == V),
                "draft_conditioning_exact mismatch for full anchor");

        // O(1) KV rollback: truncate KV cache to exact commit range [0, kv_keep_len)
        kv_cache.resize(static_cast<size_t>(res.kv_keep_len));

        // Append emitted tokens and advance anchor + next candidates
        for (int32_t e = 0; e < res.n_emitted; ++e) {
            tidar_generated.push_back(emitted[static_cast<size_t>(e)]);
        }
        anchor = res.bonus_token;
        pending_candidates.assign(next_draft.begin(), next_draft.begin() + res.n_next_draft);

        // Verify KV cache matches exact prefix of reference AR sequence at every single step!
        const size_t check_len = std::min(kv_cache.size(), ar_seq.size());
        for (size_t idx = 0; idx < check_len; ++idx) {
            TIDAR_CHECK(
                    kv_cache[idx] == ar_seq[idx],
                    "KV cache diverged from AR at step=%d pos=%zu (got %d expected %d)",
                    step_idx, idx, kv_cache[idx], ar_seq[idx]);
        }

        ++step_idx;
    }

    // Verify 100% bit-exact token equivalence between TiDAR and pure AR!
    for (int32_t i = 0; i < kGenTokens; ++i) {
        const llama_token got = tidar_generated[static_cast<size_t>(i)];
        const llama_token ref = ar_seq[prompt.size() + static_cast<size_t>(i)];
        TIDAR_CHECK(
                got == ref,
                "Lossless token mismatch at generated index %d: got %d expected %d",
                i, got, ref);
    }

    llama_tidar_stats stats{};
    TIDAR_CHECK(llama_tidar_get_stats(st, &stats), "get_stats failed");
    TIDAR_CHECK(stats.total_steps == static_cast<uint64_t>(step_idx), "stats.total_steps mismatch");
    TIDAR_CHECK(stats.total_emitted >= static_cast<uint64_t>(kGenTokens), "stats.total_emitted mismatch");
    TIDAR_CHECK(stats.mean_emitted_per_step > 1.0, "expected >1.0 mean emitted tokens/step");

    llama_tidar_destroy(st);
    return true;
}

// =================================================================================================
// Test 3: JuDi KL-Relaxed Verification & Stochastic Lossless Verification
// =================================================================================================

static bool test_judi_kl_and_stochastic_verify() {
    constexpr int32_t kVocab = 8;

    // Case A: JuDi KL-relaxed greedy verification
    llama_tidar_config cfg = llama_tidar_default_config(kVocab, 7, false);
    cfg.verify_mode          = LLAMA_TIDAR_VERIFY_JUDI_KL;
    cfg.temperature          = 0.0f;
    cfg.judi_kl_threshold    = 0.15f; // allow near-tie within 0.15 nats
    cfg.judi_min_target_prob = 0.25f;

    llama_tidar_state * st = llama_tidar_create(&cfg);
    TIDAR_CHECK(st != nullptr, "create JuDi state failed");

    // Verify tokens: [anchor=0, cand0=1 (near-tie with argmax=2), cand1=5 (very unlikely -> must reject)]
    const llama_token vtoks[3] = {0, 1, 5};
    std::vector<float> logits(5 * kVocab, -5.0f);

    // Row 0: argmax is 2 (logit 2.0), cand0=1 has logit 1.95 -> delta_nll = 0.05 <= 0.15 -> ACCEPT via JuDi!
    logits[0 * kVocab + 2] = 2.00f;
    logits[0 * kVocab + 1] = 1.95f;

    // Row 1: argmax is 3 (logit 4.0), cand1=5 has logit -5.0 -> delta_nll = 9.0 > 0.15 -> REJECT!
    logits[1 * kVocab + 3] = 4.00f;
    logits[1 * kVocab + 5] = -5.00f;

    // Row 2 (unused because cand1 rejects) + draft rows 3, 4
    logits[3 * kVocab + 4] = 5.0f;
    logits[4 * kVocab + 6] = 5.0f;

    llama_token emitted[3]    = {};
    llama_token next_draft[2] = {};
    llama_tidar_step_result res{};

    TIDAR_CHECK(
            llama_tidar_step(st, 10, vtoks, 3, 2, -1, logits.data(), nullptr,
                                  emitted, 3, next_draft, 2, nullptr, &res),
            "JuDi step failed");
    TIDAR_CHECK(res.n_draft_accepted == 1, "expected cand0 accepted via JuDi and cand1 rejected, got %d", res.n_draft_accepted);
    TIDAR_CHECK(res.judi_relaxed_accepts == 1, "expected 1 judi_relaxed_accept, got %d", res.judi_relaxed_accepts);
    TIDAR_CHECK(emitted[0] == 1 && emitted[1] == 3, "expected emitted [1, 3], got [%d, %d]", emitted[0], emitted[1]);
    TIDAR_CHECK(res.kv_keep_len == 12, "expected kv_keep_len=12, got %d", res.kv_keep_len);
    TIDAR_CHECK(next_draft[0] == 4 && next_draft[1] == 6, "expected draft [4, 6]");
    llama_tidar_destroy(st);

    // Case B: Stochastic strict lossless verification with prev_draft_probs
    llama_tidar_config scfg = llama_tidar_default_config(kVocab, 7, false);
    scfg.verify_mode       = LLAMA_TIDAR_VERIFY_STRICT;
    scfg.temperature       = 1.0f;
    scfg.draft_temperature = 1.0f;
    scfg.seed              = 12345ULL;

    llama_tidar_state * sst = llama_tidar_create(&scfg);
    TIDAR_CHECK(sst != nullptr, "create stochastic state failed");

    // Target distribution: p = [0.5, 0.3, 0.2, 0, ...]; Draft distribution: q = [0.25, 0.5, 0.25, 0, ...]
    // Run 8000 independent trials verifying a candidate sampled from q; empirical emitted distribution
    // of token 0 must match target p[0..2] within Monte Carlo tolerance!
    std::vector<float> slogits(2 * kVocab, -30.0f);
    slogits[0] = std::log(0.5f);
    slogits[1] = std::log(0.3f);
    slogits[2] = std::log(0.2f);
    slogits[kVocab + 0] = 0.0f;

    std::vector<float> q_probs(kVocab, 0.0f);
    q_probs[0] = 0.25f;
    q_probs[1] = 0.50f;
    q_probs[2] = 0.25f;

    int32_t counts[3] = {0, 0, 0};
    constexpr int32_t kTrials = 8000;
    uint64_t draw_rng = 99991ULL;
    for (int32_t t = 0; t < kTrials; ++t) {
        draw_rng = draw_rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const double u = static_cast<double>(draw_rng >> 11) * (1.0 / 9007199254740992.0);
        const llama_token cand = (u < 0.25) ? 0 : ((u < 0.75) ? 1 : 2);
        const llama_token sv[2] = {0, cand};
        llama_token sem[2] = {};
        llama_tidar_step_result sres{};

        TIDAR_CHECK(
                llama_tidar_step(sst, 0, sv, 2, 0, -1, slogits.data(), q_probs.data(),
                                      sem, 2, nullptr, 0, nullptr, &sres),
                "stochastic step failed");
        const llama_token first_tok = sem[0];
        TIDAR_CHECK(first_tok >= 0 && first_tok < 3, "unexpected sampled token %d", first_tok);
        counts[first_tok] += 1;
    }

    const double p0 = static_cast<double>(counts[0]) / kTrials;
    const double p1 = static_cast<double>(counts[1]) / kTrials;
    const double p2 = static_cast<double>(counts[2]) / kTrials;
    TIDAR_CHECK(std::fabs(p0 - 0.50) < 0.025, "stochastic p0=%.4f deviates from 0.50", p0);
    TIDAR_CHECK(std::fabs(p1 - 0.30) < 0.025, "stochastic p1=%.4f deviates from 0.30", p1);
    TIDAR_CHECK(std::fabs(p2 - 0.20) < 0.025, "stochastic p2=%.4f deviates from 0.20", p2);

    llama_tidar_destroy(sst);
    return true;
}

// =================================================================================================
// Test 4: S2D2 Training-Free Adaptive Block-Size Scaling & Confidence Gating
// =================================================================================================

static bool test_s2d2_adaptive_block_scaling() {
    // Part A: S2D2 controller shrinks to D=1 on low acceptance/confidence, expands to D_max on high
    llama_tidar_s2d2_config cfg = llama_tidar_s2d2_default_config(true);
    cfg.d_min             = 1;
    cfg.d_max             = 12;
    cfg.d_init            = 6;
    cfg.expand_step       = 2;
    cfg.expand_streak_req = 2;

    llama_tidar_s2d2_state s2d2{};
    TIDAR_CHECK(llama_tidar_s2d2_init(&s2d2, &cfg), "s2d2_init failed");
    TIDAR_CHECK(s2d2.current_d == 6, "initial D should be 6");

    // Feed low acceptance (0.0) & low confidence (0.2) -> must shrink all the way to d_min = 1
    int32_t d_now = s2d2.current_d;
    for (int i = 0; i < 4; ++i) {
        d_now = llama_tidar_s2d2_update(&s2d2, 0.0f, 0.20f);
    }
    TIDAR_CHECK(d_now == 1, "expected S2D2 to shrink to d_min=1 on low acceptance, got %d", d_now);

    // Feed sustained high acceptance (0.95) & high confidence (0.92) -> must expand all the way to d_max = 12
    for (int i = 0; i < 30; ++i) {
        d_now = llama_tidar_s2d2_update(&s2d2, 0.95f, 0.92f);
    }
    TIDAR_CHECK(d_now == 12, "expected S2D2 to expand to d_max=12 on high confidence, got %d", d_now);

    // Drop confidence alone (even if acceptance was temporarily high) -> must shrink again
    const int32_t before_drop = d_now;
    d_now = llama_tidar_s2d2_update(&s2d2, 0.80f, 0.15f);
    TIDAR_CHECK(d_now < before_drop, "expected S2D2 to shrink on low confidence drop (%d -> %d)", before_drop, d_now);

    // Part B: End-to-end training-free per-token confidence gating inside llama_tidar_step
    constexpr int32_t kVocab = 16;
    llama_tidar_config tcfg = llama_tidar_default_config(kVocab, 15, true);
    tcfg.s2d2.d_init          = 6;
    tcfg.s2d2.d_max           = 8;
    tcfg.s2d2.token_conf_gate = 0.50f;

    llama_tidar_state * st = llama_tidar_create(&tcfg);
    TIDAR_CHECK(st != nullptr, "create training-free state failed");

    // V=1 (anchor=2), D=6; first 2 draft slots have high confidence (~0.95), slot 2+ is uniform (~0.0625)
    const llama_token vtok[1] = {2};
    std::vector<float> logits(7 * kVocab, 0.0f);
    logits[0 * kVocab + 3] = 8.0f; // bonus token = 3
    logits[1 * kVocab + 4] = 8.0f; // draft[0] high conf
    logits[2 * kVocab + 5] = 8.0f; // draft[1] high conf
    // draft[2..5] remain all 0.0f -> uniform prob 1/16 = 0.0625 < 0.50 gate

    llama_token emitted[1]    = {};
    llama_token next_draft[6] = {};
    llama_tidar_step_result res{};

    TIDAR_CHECK(
            llama_tidar_step(st, 4, vtok, 1, 6, -1, logits.data(), nullptr,
                                  emitted, 1, next_draft, 6, nullptr, &res),
            "training-free step failed");
    TIDAR_CHECK(res.n_next_draft == 2, "expected confidence gate to truncate next_draft to 2, got %d", res.n_next_draft);
    TIDAR_CHECK(next_draft[0] == 4 && next_draft[1] == 5, "expected gated draft tokens [4, 5]");
    TIDAR_CHECK(res.next_draft_block_size < 6, "expected low mean confidence to shrink next D_next");

    llama_tidar_destroy(st);
    return true;
}

static void run_test(const char * name, bool (*fn)()) {
    if (fn()) {
        std::printf("[PASS] %s\n", name);
        ++g_passed;
    } else {
        std::printf("[FAIL] %s\n", name);
    }
}

} // namespace

int main() {
    run_test("test_mask_exhaustive (F32 & F16, n_past={0,128}, V={4,8}, D={8,16})", test_mask_exhaustive);
    run_test("test_multistep_lossless_and_kv_invariants", test_multistep_lossless_and_kv_invariants);
    run_test("test_judi_kl_and_stochastic_verify", test_judi_kl_and_stochastic_verify);
    run_test("test_s2d2_adaptive_block_scaling", test_s2d2_adaptive_block_scaling);

    std::printf("\nSummary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
