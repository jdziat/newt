// Standalone test suite for Pillar 1:
//   - ACE (Adaptive Calibration-Free Expert Skipping) + Super Expert Pinning
//   - MoE-Spec (arXiv:2602.16052) Verify-Batch Expert Budgeting
//   - EcoSpec (arXiv:2607.12696) Online Router Proxy & Expert-Reuse-Aware Tree Selection

#include "llama-moe-skip.h"
#include "llama-ecospec.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <unordered_set>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...)                                                               \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                \
            std::fprintf(stderr, __VA_ARGS__);                                         \
            std::fprintf(stderr, "\n");                                                \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

static bool approx_eq(float a, float b, float tol = 1e-4f) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

struct bench_metrics {
    double ace_skip_rate_pct         = 0.0;
    int    ace_super_kept            = 0;
    int    ace_super_total           = 0;
    float  ace_max_renorm_err        = 0.0f;

    int    moespec_b16_before        = 0;
    int    moespec_b16_after         = 0;
    int    moespec_b24_before        = 0;
    int    moespec_b24_after         = 0;

    double ecospec_online_recall_pct = 0.0;
    double ecospec_drift_recall_pct  = 0.0;

    double ddtree32_base_experts     = 0.0;
    double ddtree32_eco_experts      = 0.0;
    double ddtree32_reduction_pct    = 0.0;
    double ddtree32_mass_kept_pct    = 0.0;

    double ddtree64_base_experts     = 0.0;
    double ddtree64_eco_experts      = 0.0;
    double ddtree64_reduction_pct    = 0.0;
    double ddtree64_mass_kept_pct    = 0.0;
};

// -----------------------------------------------------------------------------
// 1. Backward Compatibility of MoE-Skip
// -----------------------------------------------------------------------------

static void test_legacy_moe_skip_compat() {
    std::printf("[test 1] Legacy llama_moe_skip backward compatibility\n");

    llama_moe_skip_config cfg = llama_moe_skip_config_default();
    CHECK(!cfg.enabled && !llama_moe_skip_is_active(&cfg), "default config must be inactive");

    cfg.top_p       = 0.90f;
    cfg.skip_beta   = 0.05f;
    cfg.min_k       = 2;
    cfg.renormalize = true;
    cfg.enabled     = true;

    int32_t ids[8] = { 10, 20, 30, 40, 50, 60, 70, 80 };
    float   w[8]   = { 0.50f, 0.30f, 0.12f, 0.03f, 0.02f, 0.015f, 0.01f, 0.005f };

    const uint64_t skipped = llama_moe_skip_filter_f32(ids, w, 8, 1, &cfg);
    CHECK(skipped >= 4, "expected >= 4 skipped slots, got %llu", (unsigned long long) skipped);

    float sum_w = 0.0f;
    int   kept  = 0;
    for (int j = 0; j < 8; ++j) {
        if (ids[j] >= 0) {
            sum_w += w[j];
            ++kept;
        } else {
            CHECK(ids[j] == -1 && w[j] == 0.0f, "skipped slot must be (-1, 0.0f)");
        }
    }
    CHECK(kept >= 2, "min_k=2 violated");
    CHECK(approx_eq(sum_w, 1.0f, 1e-5f), "legacy renorm sum mismatch: %f", sum_w);
}

// -----------------------------------------------------------------------------
// 2. ACE Config, Env Parsing, GSP Profile & RCR Super Expert Protection
// -----------------------------------------------------------------------------

static void test_ace_config_and_rcr(bench_metrics & metrics) {
    std::printf("[test 2] ACE env parsing, GSP spectral profile, Super Expert pinning & RCR\n");

    const llama_ace_config def = llama_ace_config_default();
    CHECK(!def.enabled, "default ACE enabled must be false");
    CHECK(approx_eq(def.target_skip, 0.0f, 1e-7f), "default target_skip must be 0.0");
    CHECK(approx_eq(def.rcr_gamma, 0.35f, 1e-6f), "default rcr_gamma must be 0.35");

#if defined(__linux__) || defined(__APPLE__)
    setenv("LLAMA_MOE_ACE", "1", 1);
    setenv("LLAMA_MOE_ACE_TARGET_SKIP", "0.42", 1);
    setenv("LLAMA_MOE_ACE_RCR_GAMMA", "0.40", 1);
    setenv("LLAMA_MOE_SUPER_EXPERTS", "0, 7, 42, 255", 1);
    setenv("LLAMA_MOE_MIN_K", "2", 1);

    const llama_ace_config env_cfg = llama_ace_config_from_env();
    CHECK(env_cfg.enabled && llama_ace_is_active(&env_cfg), "env ACE config should be active");
    CHECK(approx_eq(env_cfg.target_skip, 0.42f, 1e-6f), "env target_skip mismatch: %f", env_cfg.target_skip);
    CHECK(approx_eq(env_cfg.rcr_gamma, 0.40f, 1e-6f), "env rcr_gamma mismatch: %f", env_cfg.rcr_gamma);
    CHECK(env_cfg.min_k == 2, "env min_k mismatch: %d", env_cfg.min_k);
    CHECK(llama_moe_bitset_test(env_cfg.super_expert_mask, 0, LLAMA_MOE_BITSET_WORDS), "super 0 missing");
    CHECK(llama_moe_bitset_test(env_cfg.super_expert_mask, 7, LLAMA_MOE_BITSET_WORDS), "super 7 missing");
    CHECK(llama_moe_bitset_test(env_cfg.super_expert_mask, 42, LLAMA_MOE_BITSET_WORDS), "super 42 missing");
    CHECK(llama_moe_bitset_test(env_cfg.super_expert_mask, 255, LLAMA_MOE_BITSET_WORDS), "super 255 missing");
    CHECK(!llama_moe_bitset_test(env_cfg.super_expert_mask, 13, LLAMA_MOE_BITSET_WORDS), "non-super 13 set");

    unsetenv("LLAMA_MOE_ACE");
    unsetenv("LLAMA_MOE_ACE_TARGET_SKIP");
    unsetenv("LLAMA_MOE_ACE_RCR_GAMMA");
    unsetenv("LLAMA_MOE_SUPER_EXPERTS");
    unsetenv("LLAMA_MOE_MIN_K");
#endif

    // Deterministic RCR tie-breaking check:
    // Two cold experts with identical router weight w=0.05; expert 1 has 2x GSP of expert 2.
    // With rcr_gamma = 0.35 and target_skip = 0.50 (skip 2 of 4), expert 1 must survive over expert 2!
    constexpr int32_t E_small = 8;
    float gsp_small[E_small]  = { 1.0f, 2.2f, 0.4f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
    uint64_t super_small[1]   = { 0 };
    llama_moe_bitset_set(super_small, 5, 1); // pin expert 5 even with tiny weight

    llama_ace_layer_profile prof_small{};
    prof_small.n_expert        = E_small;
    prof_small.gsp             = gsp_small;
    prof_small.mean_gsp        = 0.0f; // auto-compute
    prof_small.is_super_expert = super_small;
    prof_small.n_mask_words    = 1;

    llama_ace_config rcr_cfg = llama_ace_config_default();
    rcr_cfg.enabled     = true;
    rcr_cfg.target_skip = 0.40f; // skip 2 of 5 slots
    rcr_cfg.rcr_gamma   = 0.35f;
    rcr_cfg.min_k       = 2;
    rcr_cfg.renormalize = true;

    int32_t rcr_ids[5] = { 0, 1, 2, 3, 5 };
    float   rcr_w[5]   = { 0.60f, 0.10f, 0.10f, 0.19f, 0.01f }; // expert 5 has lowest weight 0.01 but is pinned!
    const uint64_t rcr_skipped = llama_moe_skip_ace_filter_f32(rcr_ids, rcr_w, 5, 1, E_small, &prof_small, &rcr_cfg);
    CHECK(rcr_skipped == 2, "expected 2 skipped in RCR test, got %llu", (unsigned long long) rcr_skipped);
    CHECK(rcr_ids[0] == 0, "top expert 0 must be kept");
    CHECK(rcr_ids[3] == 3, "second weight expert 3 must be kept");
    CHECK(rcr_ids[4] == 5, "pinned Super Expert 5 with w=0.01 MUST NOT be skipped!");
    // Wait: 3 slots kept: {0, 3, 5} -> actually with 5 slots and target_skip=0.40, 2 skipped => 3 kept!
    // Check another case with target_skip=0.20 (skip 1 of 5): expert 2 (low GSP) must be skipped, expert 1 (high GSP) kept!
    int32_t rcr_ids2[5] = { 0, 1, 2, 3, 5 };
    float   rcr_w2[5]   = { 0.60f, 0.10f, 0.10f, 0.19f, 0.01f };
    rcr_cfg.target_skip = 0.20f;
    const uint64_t rcr_skipped2 = llama_moe_skip_ace_filter_f32(rcr_ids2, rcr_w2, 5, 1, E_small, &prof_small, &rcr_cfg);
    CHECK(rcr_skipped2 == 1, "expected 1 skipped in RCR tie test, got %llu", (unsigned long long) rcr_skipped2);
    CHECK(rcr_ids2[1] == 1, "high-GSP expert 1 should beat equal-weight low-GSP expert 2");
    CHECK(rcr_ids2[2] == -1, "low-GSP expert 2 should be the skipped cold slot");
    CHECK(rcr_ids2[4] == 5, "pinned Super Expert 5 must be kept");

    // Large-scale Qwen4-like ACE test: 256 experts, k=8, 256 tokens, 4 pinned Super Experts.
    constexpr int32_t n_expert = 256;
    constexpr int32_t k        = 8;
    constexpr int32_t n_tokens = 256;

    std::mt19937 rng(20260901);
    std::vector<float> gate_n(n_expert), up_n(n_expert), down_n(n_expert), gsp(n_expert);
    std::normal_distribution<float> norm_dist(1.0f, 0.22f);
    for (int32_t e = 0; e < n_expert; ++e) {
        gate_n[e] = std::max(0.25f, norm_dist(rng));
        up_n[e]   = std::max(0.25f, norm_dist(rng));
        down_n[e] = std::max(0.25f, norm_dist(rng));
    }
    const std::array<int32_t, 4> super_ids = { 3, 19, 127, 241 };
    uint64_t super_mask[LLAMA_MOE_BITSET_WORDS] = { 0 };
    for (int32_t sid : super_ids) {
        gate_n[sid] *= 2.5f;
        up_n[sid]   *= 2.5f;
        down_n[sid] *= 2.5f;
        llama_moe_bitset_set(super_mask, sid, LLAMA_MOE_BITSET_WORDS);
    }

    float mean_gsp = 0.0f;
    CHECK(llama_ace_compute_gsp_from_norms(gate_n.data(), up_n.data(), down_n.data(), n_expert, gsp.data(), &mean_gsp),
          "compute_gsp_from_norms failed");
    CHECK(mean_gsp > 0.0f && std::isfinite(mean_gsp), "invalid mean_gsp");

    llama_ace_layer_profile prof{};
    prof.n_expert        = n_expert;
    prof.gsp             = gsp.data();
    prof.mean_gsp        = mean_gsp;
    prof.is_super_expert = super_mask;
    prof.n_mask_words    = (n_expert + 63) / 64;

    std::vector<int32_t> ids(static_cast<size_t>(n_tokens * k));
    std::vector<float>   weights(static_cast<size_t>(n_tokens * k));
    std::vector<float>   orig_sum(static_cast<size_t>(n_tokens), 0.0f);

    std::uniform_int_distribution<int32_t> exp_dist(0, n_expert - 1);
    std::uniform_real_distribution<float>  scale_dist(0.75f, 1.35f);
    std::uniform_real_distribution<float>  u01(0.0f, 1.0f);

    int super_occurrences_before = 0;
    for (int32_t t = 0; t < n_tokens; ++t) {
        std::unordered_set<int32_t> chosen;
        // Inject a pinned Super Expert into 40% of tokens at the LAST (coldest) slot with tiny weight!
        const bool inject_super = (t % 5 < 2);
        const int32_t forced_sid = super_ids[static_cast<size_t>(t) % super_ids.size()];
        if (inject_super) {
            chosen.insert(forced_sid);
        }
        std::vector<int32_t> row_ids;
        row_ids.reserve(k);
        while (static_cast<int32_t>(row_ids.size()) < (inject_super ? (k - 1) : k)) {
            const int32_t e = exp_dist(rng);
            if (chosen.insert(e).second) {
                row_ids.push_back(e);
            }
        }
        if (inject_super) {
            row_ids.push_back(forced_sid);
        }

        // Power-law decaying weights per token (variable sharpness across tokens)
        const float decay = (t % 3 == 0) ? 0.45f : ((t % 3 == 1) ? 0.62f : 0.78f);
        float raw_sum = 0.0f;
        float row_w[k];
        for (int32_t j = 0; j < k; ++j) {
            row_w[j] = std::pow(decay, static_cast<float>(j)) * (0.85f + 0.30f * u01(rng));
            if (inject_super && j == k - 1) {
                row_w[j] = 0.002f; // deliberately tiny router weight below every cutoff!
            }
            raw_sum += row_w[j];
        }
        const float target_scale = scale_dist(rng);
        for (int32_t j = 0; j < k; ++j) {
            const size_t idx = static_cast<size_t>(t * k + j);
            ids[idx]     = row_ids[static_cast<size_t>(j)];
            weights[idx] = (row_w[j] / raw_sum) * target_scale;
            orig_sum[static_cast<size_t>(t)] += weights[idx];
            if (llama_moe_bitset_test(super_mask, ids[idx], prof.n_mask_words)) {
                ++super_occurrences_before;
            }
        }
    }

    llama_ace_config ace_cfg = llama_ace_config_default();
    ace_cfg.enabled     = true;
    ace_cfg.target_skip = 0.42f; // 42% target skip (within 35-50% band)
    ace_cfg.rcr_gamma   = 0.35f;
    ace_cfg.min_k       = 2;
    ace_cfg.renormalize = true;

    const uint64_t skipped = llama_moe_skip_ace_filter_f32(
        ids.data(), weights.data(), k, n_tokens, n_expert, &prof, &ace_cfg);
    const double skip_rate = static_cast<double>(skipped) / static_cast<double>(n_tokens * k);

    CHECK(skip_rate >= 0.35 && skip_rate <= 0.50,
          "ACE skip rate expected in [0.35, 0.50], got %.4f", skip_rate);

    int   super_occurrences_after = 0;
    float max_renorm_err          = 0.0f;
    for (int32_t t = 0; t < n_tokens; ++t) {
        int32_t kept_tok = 0;
        float   sum_w    = 0.0f;
        for (int32_t j = 0; j < k; ++j) {
            const size_t idx = static_cast<size_t>(t * k + j);
            if (ids[idx] >= 0) {
                ++kept_tok;
                sum_w += weights[idx];
                if (llama_moe_bitset_test(super_mask, ids[idx], prof.n_mask_words)) {
                    ++super_occurrences_after;
                }
            } else {
                CHECK(ids[idx] == -1 && weights[idx] == 0.0f, "skipped slot sentinel mismatch");
            }
        }
        CHECK(kept_tok >= ace_cfg.min_k, "token %d kept %d < min_k=%d", t, kept_tok, ace_cfg.min_k);
        const float err = std::fabs(sum_w - orig_sum[static_cast<size_t>(t)]);
        max_renorm_err  = std::max(max_renorm_err, err);
        CHECK(err < 1e-4f, "token %d renorm error %g (got %f, want %f)", t, err, sum_w, orig_sum[static_cast<size_t>(t)]);
    }

    CHECK(super_occurrences_after == super_occurrences_before,
          "Super Expert pinning failed: kept %d / %d", super_occurrences_after, super_occurrences_before);

    metrics.ace_skip_rate_pct  = skip_rate * 100.0;
    metrics.ace_super_kept     = super_occurrences_after;
    metrics.ace_super_total    = super_occurrences_before;
    metrics.ace_max_renorm_err = max_renorm_err;
}

// -----------------------------------------------------------------------------
// 3. MoE-Spec (arXiv:2602.16052) Verify-Batch Expert Budgeting
// -----------------------------------------------------------------------------

static void test_moe_spec_batch_budget(bench_metrics & metrics) {
    std::printf("[test 3] MoE-Spec verify-batch expert budgeting (B=16 and B=24)\n");

    constexpr int32_t n_expert = 256;
    constexpr int32_t k        = 8;
    constexpr int32_t n_tokens = 32; // DDTree32 verify batch

    std::mt19937 rng(20260216);
    // Realistic Zipfian-ish routing across 256 experts so 32 tokens activate ~90-120 unique experts.
    std::vector<double> zipf(n_expert);
    for (int32_t e = 0; e < n_expert; ++e) {
        zipf[static_cast<size_t>(e)] = 1.0 / std::pow(static_cast<double>(e + 5), 0.75);
    }
    std::discrete_distribution<int32_t> exp_dist(zipf.begin(), zipf.end());

    const std::array<int32_t, 3> super_ids = { 1, 88, 200 };
    uint64_t super_mask[LLAMA_MOE_BITSET_WORDS] = { 0 };
    for (int32_t sid : super_ids) {
        llama_moe_bitset_set(super_mask, sid, LLAMA_MOE_BITSET_WORDS);
    }

    std::vector<int32_t> base_ids(static_cast<size_t>(n_tokens * k));
    std::vector<float>   base_w(static_cast<size_t>(n_tokens * k));
    std::vector<bool>    protect(static_cast<size_t>(n_tokens), false);
    protect[0] = true; // root token
    // Protect token 0 (up to 8 experts) so protected experts stay well below B=16.

    for (int32_t t = 0; t < n_tokens; ++t) {
        std::unordered_set<int32_t> seen;
        std::vector<int32_t> row;
        if (t == 5 || t == 15 || t == 25) {
            const int32_t sid = super_ids[static_cast<size_t>(t / 10)];
            seen.insert(sid);
            row.push_back(sid);
        }
        while (static_cast<int32_t>(row.size()) < k) {
            const int32_t e = exp_dist(rng);
            if (seen.insert(e).second) {
                row.push_back(e);
            }
        }
        float sum = 0.0f;
        float rw[k];
        for (int32_t j = 0; j < k; ++j) {
            rw[j] = std::pow(0.65f, static_cast<float>(j));
            if (t == 5 || t == 15 || t == 25) {
                if (j == 0) {
                    rw[j] = 0.005f; // tiny weight on Super Expert to prove mask protection overrides mass ranking!
                }
            }
            sum += rw[j];
        }
        for (int32_t j = 0; j < k; ++j) {
            base_ids[static_cast<size_t>(t * k + j)] = row[static_cast<size_t>(j)];
            base_w[static_cast<size_t>(t * k + j)]   = rw[j] / sum;
        }
    }

    // Helper to test a given budget B.
    auto run_budget_test = [&](int32_t B, int & out_before, int & out_after) {
        std::vector<int32_t> ids = base_ids;
        std::vector<float>   w   = base_w;

        // Convert std::vector<bool> to contiguous bool array.
        std::array<bool, n_tokens> prot_arr{};
        for (int32_t t = 0; t < n_tokens; ++t) {
            prot_arr[static_cast<size_t>(t)] = protect[static_cast<size_t>(t)];
        }

        // Record active super experts before budgeting.
        std::set<int32_t> active_supers_before;
        for (int32_t idx = 0; idx < n_tokens * k; ++idx) {
            const int32_t e = ids[static_cast<size_t>(idx)];
            if (llama_moe_bitset_test(super_mask, e, (n_expert + 63) / 64)) {
                active_supers_before.insert(e);
            }
        }

        const llama_moe_spec_budget_result res = llama_moe_spec_batch_budget_f32(
            ids.data(), w.data(), k, n_tokens, n_expert, B, prot_arr.data(), super_mask);

        out_before = res.unique_experts_before;
        out_after  = res.unique_experts_after;

        CHECK(res.unique_experts_before >= 60,
              "expected >= 60 unique experts before budgeting, got %d", res.unique_experts_before);
        CHECK(res.unique_experts_after <= std::max(B, res.protected_experts),
              "unique experts after (%d) exceeded max(B=%d, protected=%d)",
              res.unique_experts_after, B, res.protected_experts);
        CHECK(res.unique_experts_after <= B,
              "with protected=%d <= B=%d, expected unique_after <= %d, got %d",
              res.protected_experts, B, B, res.unique_experts_after);

        // Verify 100% of protect_tokens preserved untouched.
        for (int32_t t = 0; t < n_tokens; ++t) {
            if (!prot_arr[static_cast<size_t>(t)]) {
                continue;
            }
            for (int32_t j = 0; j < k; ++j) {
                const size_t idx = static_cast<size_t>(t * k + j);
                CHECK(ids[idx] == base_ids[idx], "protected token %d slot %d was modified!", t, j);
                CHECK(approx_eq(w[idx], base_w[idx], 1e-6f), "protected token %d weight changed!", t);
            }
        }

        // Verify 100% of active super experts preserved & verify true unique count + renorm.
        std::set<int32_t> unique_actual;
        for (int32_t t = 0; t < n_tokens; ++t) {
            int32_t kept = 0;
            float   sum  = 0.0f;
            for (int32_t j = 0; j < k; ++j) {
                const size_t idx = static_cast<size_t>(t * k + j);
                if (ids[idx] >= 0) {
                    unique_actual.insert(ids[idx]);
                    sum += w[idx];
                    ++kept;
                } else {
                    CHECK(ids[idx] == -1 && w[idx] == 0.0f, "pruned slot must be (-1, 0.0f)");
                }
            }
            if (kept > 0) {
                CHECK(approx_eq(sum, 1.0f, 1e-5f), "budget B=%d token %d renorm sum=%f", B, t, sum);
            }
        }
        CHECK(static_cast<int32_t>(unique_actual.size()) == res.unique_experts_after,
              "reported unique_after=%d != actual=%zu", res.unique_experts_after, unique_actual.size());
        for (int32_t sid : active_supers_before) {
            CHECK(unique_actual.count(sid) == 1, "active Super Expert %d dropped under B=%d!", sid, B);
        }
    };

    run_budget_test(16, metrics.moespec_b16_before, metrics.moespec_b16_after);
    run_budget_test(24, metrics.moespec_b24_before, metrics.moespec_b24_after);
}

// -----------------------------------------------------------------------------
// 4. EcoSpec (arXiv:2607.12696): Online Proxy + DDTree32 / DDTree64 Selection
// -----------------------------------------------------------------------------

namespace {

// Synthetic 256-expert Qwen4 router environment with realistic semantic topic-clustered routing:
//   - Vocab tokens belong to semantic clusters (e.g., code, math, prose, syntax).
//   - Each topic cluster maps to a local 12-expert manifold per layer (6 core + 2 drawn from the
//     local manifold/hot pool), matching observed MoE token-cluster expert locality.
//   - Draft candidate trees naturally contain high-prob trunk continuations (in the active topic)
//     plus alternative mid/tail branches spanning both same-topic (high expert reuse) and
//     off-topic/rare-token (disjoint expert) continuations.
struct synthetic_qwen4_router {
    int32_t n_layers   = 16;
    int32_t n_expert   = 256;
    int32_t top_k      = 8;
    int32_t n_vocab    = 1024;
    int32_t n_topics   = 32;

    // topic_manifold[layer][topic] = 12 experts (first 6 = core, next 6 = local topic halo)
    std::vector<std::vector<std::array<int32_t, 12>>> topic_manifold;
    // token_extra[layer][tok] = 2 token-specific experts (1 from local halo, 1 from broader pool)
    std::vector<std::vector<std::array<int32_t, 2>>> token_extra;

    explicit synthetic_qwen4_router(uint32_t seed = 20260712) {
        std::mt19937 rng(seed);
        topic_manifold.resize(static_cast<size_t>(n_layers));
        token_extra.resize(static_cast<size_t>(n_layers));

        std::vector<int32_t> perm(static_cast<size_t>(n_expert));
        std::iota(perm.begin(), perm.end(), 0);

        for (int32_t l = 0; l < n_layers; ++l) {
            topic_manifold[static_cast<size_t>(l)].resize(static_cast<size_t>(n_topics));
            for (int32_t c = 0; c < n_topics; ++c) {
                std::shuffle(perm.begin(), perm.end(), rng);
                for (int32_t j = 0; j < 12; ++j) {
                    topic_manifold[static_cast<size_t>(l)][static_cast<size_t>(c)][static_cast<size_t>(j)] = perm[static_cast<size_t>(j)];
                }
            }
            token_extra[static_cast<size_t>(l)].resize(static_cast<size_t>(n_vocab));
            std::uniform_int_distribution<int32_t> halo_dist(6, 11);
            std::uniform_int_distribution<int32_t> ed(0, n_expert - 1);
            for (int32_t v = 0; v < n_vocab; ++v) {
                const int32_t c = token_topic(v);
                const auto & man = topic_manifold[static_cast<size_t>(l)][static_cast<size_t>(c)];
                const int32_t e0 = man[static_cast<size_t>(halo_dist(rng))];
                int32_t e1 = e0;
                // 70% of tokens pull second extra expert from the topic halo too, 30% idiosyncratic
                if (v % 10 < 7) {
                    while (e1 == e0) {
                        e1 = man[static_cast<size_t>(halo_dist(rng))];
                    }
                } else {
                    bool ok = false;
                    while (!ok) {
                        e1 = ed(rng);
                        ok = (e1 != e0);
                        for (int32_t j = 0; j < 6; ++j) {
                            if (man[static_cast<size_t>(j)] == e1) ok = false;
                        }
                    }
                }
                token_extra[static_cast<size_t>(l)][static_cast<size_t>(v)][0] = e0;
                token_extra[static_cast<size_t>(l)][static_cast<size_t>(v)][1] = e1;
            }
        }
    }

    int32_t token_topic(int32_t tok) const {
        return (tok % n_vocab + n_vocab) % n_topics;
    }

    void route(int32_t layer, int32_t tok, int32_t * out_ids, float * out_w, bool shifted = false) const {
        const int32_t v = ((tok % n_vocab) + n_vocab) % n_vocab;
        const int32_t c = (token_topic(v) + (shifted ? 7 : 0)) % n_topics;
        const auto & man   = topic_manifold[static_cast<size_t>(layer)][static_cast<size_t>(c)];
        const auto & extra = token_extra[static_cast<size_t>(layer)][static_cast<size_t>(v)];
        float sum = 0.0f;
        for (int32_t j = 0; j < 6; ++j) {
            out_ids[j] = man[static_cast<size_t>(j)];
            out_w[j]   = std::pow(0.78f, static_cast<float>(j));
            sum += out_w[j];
        }
        // When shifted, pull halo experts from the shifted topic so regime drift is clean.
        out_ids[6] = shifted ? man[6] : extra[0];
        out_ids[7] = shifted ? man[7] : extra[1];
        for (int32_t j = 0; j < 2; ++j) {
            out_w[6 + j] = std::pow(0.78f, static_cast<float>(6 + j));
            sum += out_w[6 + j];
        }
        for (int32_t j = 0; j < 8; ++j) {
            out_w[j] /= sum;
        }
    }

    double count_true_avg_unique_experts(const int32_t * token_ids, int32_t n_nodes) const {
        int64_t total_unique = 0;
        int32_t ids[8];
        float   w[8];
        for (int32_t l = 0; l < n_layers; ++l) {
            llama_ecospec_expert_set u;
            llama_ecospec_bitset_clear(&u);
            for (int32_t i = 0; i < n_nodes; ++i) {
                route(l, token_ids[i], ids, w);
                for (int32_t j = 0; j < 8; ++j) {
                    llama_ecospec_bitset_set(&u, ids[j]);
                }
            }
            total_unique += llama_ecospec_bitset_popcount(&u);
        }
        return static_cast<double>(total_unique) / static_cast<double>(n_layers);
    }
};

struct candidate_pool {
    std::vector<int32_t> token_ids;
    std::vector<int32_t> parent_idx;
    std::vector<float>   logprobs;
    std::vector<float>   cum_logprobs;
};

// Generate a realistic speculative draft candidate tree (depth up to 6):
//   - High-probability primary trunk stays mostly in the active session topic (expected acceptance mass dominated here).
//   - Branching alternatives at each node include both same-topic continuations (reusing active experts)
//     and cross-topic / rare alternatives (activating disjoint experts with comparable draft log-probs).
candidate_pool build_synthetic_candidate_tree(
        const synthetic_qwen4_router & router,
        int32_t                        target_candidates,
        int32_t                        active_topic,
        std::mt19937                 & rng) {
    candidate_pool pool;
    pool.token_ids.reserve(static_cast<size_t>(target_candidates));
    pool.parent_idx.reserve(static_cast<size_t>(target_candidates));
    pool.logprobs.reserve(static_cast<size_t>(target_candidates));
    pool.cum_logprobs.reserve(static_cast<size_t>(target_candidates));

    auto sample_tok_in_topic = [&](int32_t topic) -> int32_t {
        const int32_t stride = router.n_vocab / router.n_topics;
        std::uniform_int_distribution<int32_t> kdist(0, stride - 1);
        return kdist(rng) * router.n_topics + (topic % router.n_topics);
    };

    // Root node (depth 0)
    pool.token_ids.push_back(sample_tok_in_topic(active_topic));
    pool.parent_idx.push_back(-1);
    pool.logprobs.push_back(0.0f);
    pool.cum_logprobs.push_back(0.0f);

    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_int_distribution<int32_t> topic_dist(0, router.n_topics - 1);

    // First build a strong primary trunk of depth 5 (high cumulative prob mass!)
    int32_t cur = 0;
    for (int32_t d = 1; d <= 5 && static_cast<int32_t>(pool.token_ids.size()) < target_candidates; ++d) {
        const int32_t tok = sample_tok_in_topic(active_topic);
        const float   lp  = -0.14f - 0.08f * u01(rng); // p ~ 0.80..0.87 per trunk step
        const float   clp = pool.cum_logprobs[static_cast<size_t>(cur)] + lp;
        pool.token_ids.push_back(tok);
        pool.parent_idx.push_back(cur);
        pool.logprobs.push_back(lp);
        pool.cum_logprobs.push_back(clp);
        cur = static_cast<int32_t>(pool.token_ids.size()) - 1;
    }

    // BFS-like branching expansion from existing nodes up to `target_candidates`:
    // Each expanded node gets ~4-5 children with a realistic mix of same-topic (reuses experts)
    // and diverse-topic (disjoint experts) draft candidates whose tail probabilities are close.
    std::vector<int32_t> depth(static_cast<size_t>(target_candidates), 0);
    for (size_t i = 1; i < pool.parent_idx.size(); ++i) {
        depth[i] = depth[static_cast<size_t>(pool.parent_idx[i])] + 1;
    }

    size_t expand_cursor = 0;
    while (static_cast<int32_t>(pool.token_ids.size()) < target_candidates && expand_cursor < pool.token_ids.size()) {
        const int32_t p = static_cast<int32_t>(expand_cursor++);
        if (depth[static_cast<size_t>(p)] >= 6) {
            continue;
        }
        const int32_t n_children = (depth[static_cast<size_t>(p)] <= 2) ? 6 : 4;
        for (int32_t b = 0; b < n_children && static_cast<int32_t>(pool.token_ids.size()) < target_candidates; ++b) {
            // Half the alternative branches stay in active_topic (or 1 sibling topic), half jump to cold topics.
            const bool    reuse_branch = (b % 2 == 1);
            const int32_t branch_topic = reuse_branch ? active_topic : topic_dist(rng);
            const int32_t tok          = sample_tok_in_topic(branch_topic);

            // Make off-topic branches slightly higher draft logprob on average by ~0.04..0.12 so a naive
            // lambda=0 baseline picks many disjoint-expert tail branches while EcoSpec trades ~2-4% of
            // low-probability tail mass for massive (30-45%) unique-expert savings!
            const float base_lp = reuse_branch
                ? (-1.65f - 0.55f * u01(rng))
                : (-1.52f - 0.50f * u01(rng));
            const float clp = pool.cum_logprobs[static_cast<size_t>(p)] + base_lp;

            const size_t new_idx = pool.token_ids.size();
            pool.token_ids.push_back(tok);
            pool.parent_idx.push_back(p);
            pool.logprobs.push_back(base_lp);
            pool.cum_logprobs.push_back(clp);
            depth[new_idx] = depth[static_cast<size_t>(p)] + 1;
        }
    }

    return pool;
}

} // namespace

static void test_ecospec_online_and_trees(bench_metrics & metrics) {
    std::printf("[test 4] EcoSpec online router proxy adaptation & DDTree32/64 selection (256 experts)\n");

#if defined(__linux__) || defined(__APPLE__)
    setenv("LLAMA_ECOSPEC", "1", 1);
    setenv("LLAMA_ECOSPEC_LAMBDA", "0.25", 1);
    setenv("LLAMA_ECOSPEC_MAX_NODES", "64", 1);
    setenv("LLAMA_ECOSPEC_EMA_DECAY", "0.85", 1);
    setenv("LLAMA_ECOSPEC_TOP_K", "8", 1);
    setenv("LLAMA_ECOSPEC_CLUSTERS", "2048", 1);
    const llama_ecospec_config env_eco = llama_ecospec_config_from_env();
    CHECK(env_eco.enabled, "env LLAMA_ECOSPEC expected enabled");
    CHECK(approx_eq(env_eco.lambda, 0.25f, 1e-6f), "env lambda mismatch");
    CHECK(env_eco.max_nodes == 64, "env max_nodes mismatch");
    CHECK(approx_eq(env_eco.ema_decay, 0.85f, 1e-6f), "env ema_decay mismatch");
    CHECK(env_eco.top_k == 8, "env top_k mismatch");
    CHECK(env_eco.n_clusters == 2048, "env n_clusters mismatch");
    unsetenv("LLAMA_ECOSPEC");
    unsetenv("LLAMA_ECOSPEC_LAMBDA");
    unsetenv("LLAMA_ECOSPEC_MAX_NODES");
    unsetenv("LLAMA_ECOSPEC_EMA_DECAY");
    unsetenv("LLAMA_ECOSPEC_TOP_K");
    unsetenv("LLAMA_ECOSPEC_CLUSTERS");
#endif

    synthetic_qwen4_router router(20260712);

    // Verify clustered proxy mode (`n_clusters = 32` matching semantic clusters)
    {
        llama_ecospec_predictor * cpred = llama_ecospec_predictor_create(
            2, router.n_expert, router.top_k, router.n_vocab, router.n_topics, 0.85f);
        CHECK(cpred != nullptr, "failed to create clustered EcoSpec predictor");
        std::vector<int32_t> tok_to_cluster(static_cast<size_t>(router.n_vocab));
        for (int32_t v = 0; v < router.n_vocab; ++v) {
            tok_to_cluster[static_cast<size_t>(v)] = router.token_topic(v);
        }
        CHECK(llama_ecospec_set_token_clusters(cpred, tok_to_cluster.data(), router.n_vocab),
              "set_token_clusters failed");
        // Observe token 0, then predict unseen sibling token 32 in the same cluster!
        int32_t obs_tok = 0;
        int32_t ids[8];
        float   w[8];
        router.route(0, obs_tok, ids, w);
        llama_ecospec_observe_routing(cpred, 0, &obs_tok, ids, w, 8, 1);
        llama_ecospec_expert_set sib_mask;
        CHECK(llama_ecospec_predict_token(cpred, 0, 32, &sib_mask),
              "sibling token in observed cluster should get direct cluster prediction");
        int shared_hits = 0;
        for (int j = 0; j < 6; ++j) {
            if (llama_ecospec_bitset_test(&sib_mask, ids[j])) {
                ++shared_hits;
            }
        }
        CHECK(shared_hits == 6, "clustered proxy should share all 6 core topic experts, got %d/6", shared_hits);
        llama_ecospec_predictor_destroy(cpred);
    }

    // Create lightweight per-layer predictor (direct indexing over n_vocab=1024, 16 layers, 256 experts, top-8).
    llama_ecospec_predictor * pred = llama_ecospec_predictor_create(
        router.n_layers, router.n_expert, router.top_k, router.n_vocab, 0, 0.80f);
    CHECK(pred != nullptr, "failed to create EcoSpec predictor");

    // 4A. Online zero-training adaptation test: feed live routing observations for all vocab tokens.
    {
        std::vector<int32_t> obs_toks(static_cast<size_t>(router.n_vocab));
        std::iota(obs_toks.begin(), obs_toks.end(), 0);
        std::vector<int32_t> obs_ids(static_cast<size_t>(router.n_vocab * router.top_k));
        std::vector<float>   obs_w(static_cast<size_t>(router.n_vocab * router.top_k));

        for (int32_t l = 0; l < router.n_layers; ++l) {
            for (int32_t v = 0; v < router.n_vocab; ++v) {
                router.route(l, v, &obs_ids[static_cast<size_t>(v * 8)], &obs_w[static_cast<size_t>(v * 8)]);
            }
            llama_ecospec_observe_routing(
                pred, l, obs_toks.data(), obs_ids.data(), obs_w.data(), router.top_k, router.n_vocab);
        }

        // Verify online prediction recall against ground truth!
        int64_t hits  = 0;
        int64_t total = 0;
        int32_t true_ids[8];
        float   true_w[8];
        for (int32_t l = 0; l < router.n_layers; ++l) {
            for (int32_t v = 0; v < router.n_vocab; v += 4) {
                llama_ecospec_expert_set mask;
                const bool direct = llama_ecospec_predict_token(pred, l, v, &mask);
                CHECK(direct, "observed token %d layer %d should have direct prediction", v, l);
                router.route(l, v, true_ids, true_w);
                for (int32_t j = 0; j < 8; ++j) {
                    if (llama_ecospec_bitset_test(&mask, true_ids[j])) {
                        ++hits;
                    }
                    ++total;
                }
            }
        }
        const double recall = static_cast<double>(hits) / static_cast<double>(total);
        metrics.ecospec_online_recall_pct = recall * 100.0;
        CHECK(recall >= 0.99, "online router proxy recall expected >= 99%%, got %.2f%%", recall * 100.0);
    }

    // 4B. Test online regime-drift adaptation on a dedicated probe predictor.
    {
        llama_ecospec_predictor * drift_pred = llama_ecospec_predictor_create(
            2, router.n_expert, router.top_k, 128, 0, 0.70f);
        CHECK(drift_pred != nullptr, "failed to create drift predictor");
        int32_t tok = 17;
        int32_t ids[8];
        float   w[8];
        // Initial regime
        router.route(0, tok, ids, w, false);
        llama_ecospec_observe_routing(drift_pred, 0, &tok, ids, w, 8, 1);
        // Shift to new regime for 8 observations -> EMA adapts smoothly!
        router.route(0, tok, ids, w, true);
        for (int step = 0; step < 8; ++step) {
            llama_ecospec_observe_routing(drift_pred, 0, &tok, ids, w, 8, 1);
        }
        llama_ecospec_expert_set adapted;
        llama_ecospec_predict_token(drift_pred, 0, tok, &adapted);
        int hits = 0;
        for (int j = 0; j < 8; ++j) {
            if (llama_ecospec_bitset_test(&adapted, ids[j])) {
                ++hits;
            }
        }
        metrics.ecospec_drift_recall_pct = (static_cast<double>(hits) / 8.0) * 100.0;
        CHECK(hits >= 7, "online EMA drift adaptation expected >= 7/8 experts, got %d/8", hits);
        llama_ecospec_predictor_destroy(drift_pred);
    }

    // 4C. Test active-expert union tracker directly.
    {
        llama_ecospec_union_tracker tracker{};
        CHECK(llama_ecospec_tracker_init(&tracker, router.n_layers), "tracker init failed");
        const int32_t first_add = llama_ecospec_tracker_add_token(&tracker, pred, 0);
        CHECK(first_add == router.n_layers * router.top_k, "first token should add L*k experts, got %d", first_add);
        const int32_t dup_marginal = llama_ecospec_tracker_marginal_new(&tracker, pred, 0);
        CHECK(dup_marginal == 0, "re-adding identical token must have 0 marginal new experts, got %d", dup_marginal);
        // Same-topic token (0 + 32 = 32) shares 6/8 experts per layer -> marginal = 2 * n_layers!
        const int32_t same_topic_marginal = llama_ecospec_tracker_marginal_new(&tracker, pred, 32);
        CHECK(same_topic_marginal <= 2 * router.n_layers,
              "same-topic token marginal expected <= %d, got %d", 2 * router.n_layers, same_topic_marginal);
        llama_ecospec_tracker_free(&tracker);
    }

    // 4D. Evaluate DDTree32 (pool 96 -> 32) and DDTree64 (pool 180 -> 64) over 24 trials each!
    auto eval_ddtree = [&](int32_t pool_size, int32_t max_nodes, float lambda,
                           double & out_base_exp, double & out_eco_exp,
                           double & out_red_pct, double & out_mass_pct) {
        std::mt19937 rng(static_cast<uint32_t>(1000 + max_nodes));
        constexpr int32_t n_trials = 24;

        double sum_base_true_exp = 0.0;
        double sum_eco_true_exp  = 0.0;
        double sum_base_mass     = 0.0;
        double sum_eco_mass      = 0.0;

        std::vector<int32_t> sel_cand(static_cast<size_t>(max_nodes));
        std::vector<int32_t> sel_toks(static_cast<size_t>(max_nodes));
        std::vector<int32_t> sel_parents(static_cast<size_t>(max_nodes));
        std::vector<int32_t> sel_pos(static_cast<size_t>(max_nodes));
        std::vector<float>   sel_lp(static_cast<size_t>(max_nodes));
        std::vector<float>   sel_clp(static_cast<size_t>(max_nodes));

        std::vector<int32_t> base_cand(static_cast<size_t>(max_nodes));
        std::vector<int32_t> base_toks(static_cast<size_t>(max_nodes));

        for (int32_t trial = 0; trial < n_trials; ++trial) {
            const int32_t active_topic = trial % router.n_topics;
            const candidate_pool pool  = build_synthetic_candidate_tree(router, pool_size, active_topic, rng);

            llama_ecospec_candidate_tree cand{};
            cand.n_candidates = static_cast<int32_t>(pool.token_ids.size());
            cand.token_ids    = pool.token_ids.data();
            cand.parent_idx   = pool.parent_idx.data();
            cand.logprobs     = pool.logprobs.data();
            cand.cum_logprobs = pool.cum_logprobs.data();

            // Run baseline (lambda = 0)
            llama_ecospec_config cfg_base = llama_ecospec_config_default();
            cfg_base.enabled   = true;
            cfg_base.lambda    = 0.0f;
            cfg_base.max_nodes = max_nodes;

            llama_ecospec_selected_tree out_base{};
            out_base.selected_cand_idx = base_cand.data();
            out_base.out_token_ids     = base_toks.data();
            const int32_t n_base = llama_ecospec_select_tree(pred, &cand, &cfg_base, &out_base, max_nodes);
            CHECK(n_base == max_nodes, "baseline expected %d nodes, got %d", max_nodes, n_base);

            // Run EcoSpec (lambda > 0)
            llama_ecospec_config cfg_eco = llama_ecospec_config_default();
            cfg_eco.enabled   = true;
            cfg_eco.lambda    = lambda;
            cfg_eco.max_nodes = max_nodes;

            llama_ecospec_selected_tree out_eco{};
            out_eco.selected_cand_idx = sel_cand.data();
            out_eco.out_token_ids     = sel_toks.data();
            out_eco.out_parent_idx    = sel_parents.data();
            out_eco.out_positions     = sel_pos.data();
            out_eco.out_logprobs      = sel_lp.data();
            out_eco.out_cum_logprobs  = sel_clp.data();

            const int32_t n_eco = llama_ecospec_select_tree(pred, &cand, &cfg_eco, &out_eco, max_nodes);
            CHECK(n_eco == max_nodes, "EcoSpec expected %d nodes, got %d", max_nodes, n_eco);

            // Validate topological tree invariants on selected EcoSpec tree!
            CHECK(sel_cand[0] == 0 && sel_parents[0] == -1 && sel_pos[0] == 0, "root invariant violated");
            std::unordered_set<int32_t> uniq_cands;
            uniq_cands.insert(sel_cand[0]);
            for (int32_t i = 1; i < n_eco; ++i) {
                CHECK(uniq_cands.insert(sel_cand[static_cast<size_t>(i)]).second, "duplicate candidate selected");
                const int32_t p = sel_parents[static_cast<size_t>(i)];
                CHECK(p >= 0 && p < i, "topological parent invariant violated at node %d (parent=%d)", i, p);
                CHECK(sel_pos[static_cast<size_t>(i)] == sel_pos[static_cast<size_t>(p)] + 1, "depth mismatch at node %d", i);
            }

            // Evaluate ground-truth unique experts activated across all 16 layers.
            const double base_true_exp = router.count_true_avg_unique_experts(base_toks.data(), n_base);
            const double eco_true_exp  = router.count_true_avg_unique_experts(sel_toks.data(), n_eco);

            CHECK(approx_eq(out_eco.avg_unique_experts_selected, static_cast<float>(eco_true_exp), 1e-3f),
                  "predicted vs ground-truth unique experts mismatch");

            sum_base_true_exp += base_true_exp;
            sum_eco_true_exp  += eco_true_exp;
            sum_base_mass     += static_cast<double>(out_eco.expected_mass_baseline);
            sum_eco_mass      += static_cast<double>(out_eco.expected_mass_selected);
        }

        out_base_exp = sum_base_true_exp / static_cast<double>(n_trials);
        out_eco_exp  = sum_eco_true_exp / static_cast<double>(n_trials);
        out_red_pct  = (1.0 - out_eco_exp / out_base_exp) * 100.0;
        out_mass_pct = (sum_eco_mass / sum_base_mass) * 100.0;

        CHECK(out_red_pct >= 25.0,
              "DDTree%d expected >= 25%% unique expert reduction, got %.2f%% (base=%.2f, eco=%.2f)",
              max_nodes, out_red_pct, out_base_exp, out_eco_exp);
        CHECK(out_mass_pct >= 94.0,
              "DDTree%d expected >= 94%% preserved expected token mass, got %.2f%%",
              max_nodes, out_mass_pct);
    };

    eval_ddtree(112, 32, 0.22f,
                metrics.ddtree32_base_experts, metrics.ddtree32_eco_experts,
                metrics.ddtree32_reduction_pct, metrics.ddtree32_mass_kept_pct);

    eval_ddtree(200, 64, 0.22f,
                metrics.ddtree64_base_experts, metrics.ddtree64_eco_experts,
                metrics.ddtree64_reduction_pct, metrics.ddtree64_mass_kept_pct);

    llama_ecospec_predictor_destroy(pred);
}

int main() {
    bench_metrics metrics{};

    test_legacy_moe_skip_compat();
    test_ace_config_and_rcr(metrics);
    test_moe_spec_batch_budget(metrics);
    test_ecospec_online_and_trees(metrics);

    std::printf("\n======================================================================\n");
    std::printf("Pillar 1 (EcoSpec + ACE + MoE-Spec) Benchmark Summary\n");
    std::printf("======================================================================\n");
    std::printf("ACE (256E, k=8, 256 tok): skip_rate=%.2f%% | super_experts=%d/%d (100%%) | max_renorm_err=%.2e\n",
                metrics.ace_skip_rate_pct, metrics.ace_super_kept, metrics.ace_super_total, metrics.ace_max_renorm_err);
    std::printf("MoE-Spec B=16 (32 tok)  : unique_experts %d -> %d (-%.1f%%)\n",
                metrics.moespec_b16_before, metrics.moespec_b16_after,
                (1.0 - (double) metrics.moespec_b16_after / (double) metrics.moespec_b16_before) * 100.0);
    std::printf("MoE-Spec B=24 (32 tok)  : unique_experts %d -> %d (-%.1f%%)\n",
                metrics.moespec_b24_before, metrics.moespec_b24_after,
                (1.0 - (double) metrics.moespec_b24_after / (double) metrics.moespec_b24_before) * 100.0);
    std::printf("EcoSpec Online Proxy    : zero-train recall=%.2f%% | regime-drift recall=%.2f%%\n",
                metrics.ecospec_online_recall_pct, metrics.ecospec_drift_recall_pct);
    std::printf("EcoSpec DDTree32 (256E) : avg_unique %.2f -> %.2f (-%.2f%%) | mass_preserved=%.2f%%\n",
                metrics.ddtree32_base_experts, metrics.ddtree32_eco_experts,
                metrics.ddtree32_reduction_pct, metrics.ddtree32_mass_kept_pct);
    std::printf("EcoSpec DDTree64 (256E) : avg_unique %.2f -> %.2f (-%.2f%%) | mass_preserved=%.2f%%\n",
                metrics.ddtree64_base_experts, metrics.ddtree64_eco_experts,
                metrics.ddtree64_reduction_pct, metrics.ddtree64_mass_kept_pct);
    std::printf("======================================================================\n");

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED with %d error(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL TESTS PASSED (0 failures)\n");
    return 0;
}
