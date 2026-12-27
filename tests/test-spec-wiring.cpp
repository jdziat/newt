// Integration & unit tests for live Llama speculative decoding wiring:
//   1. Pillar 1 (EcoSpec): common_speculative_ecospec_prune_tree + CLI/env resolution
//   2. Pillar 2 (JuDi/FSD): CLI/env config resolution + linear & DDTree verification
//   3. Pillar 3 (SD-HC + Mirror-SD): COMMON_SPECULATIVE_TYPE_SDHC parsing, CLI/env, stats & KV rollback
//   4. Pillar 2 (EAGLE-4 SLRH): save -> common_speculative_load_lowrank_head -> top-K projection

#include "arg.h"
#include "common.h"
#include "speculative.h"
#include "llama-ecospec.h"
#include "llama-judi-verify.h"
#include "llama-lowrank-head.h"
#include "llama-pearl-spec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d] (%s): ", __FILE__, __LINE__, #cond);             \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

struct scoped_env_guard {
    std::vector<std::string> keys;
    explicit scoped_env_guard(std::vector<std::string> ks) : keys(std::move(ks)) {
        clear();
    }
    ~scoped_env_guard() {
        clear();
    }
    void clear() const {
        for (const auto & k : keys) {
#if defined(_WIN32)
            _putenv_s(k.c_str(), "");
#else
            unsetenv(k.c_str());
#endif
        }
    }
    static void set(const char * k, const char * v) {
#if defined(_WIN32)
        _putenv_s(k, v);
#else
        setenv(k, v, 1);
#endif
    }
};

static bool parse_args_vec(const std::vector<std::string> & args, common_params & params) {
    std::vector<char *> argv;
    argv.reserve(args.size());
    for (const auto & s : args) {
        argv.push_back(const_cast<char *>(s.c_str()));
    }
    return common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER);
}

// -----------------------------------------------------------------------------
// Test 1: Pillar 1 (EcoSpec) tree pruning invariants + unique-expert reduction + CLI/env
// -----------------------------------------------------------------------------
static void test_ecospec_wiring() {
    std::printf("[test 1] EcoSpec DDTree pruning invariants, expert reduction, and CLI/env\n");

    const int32_t n_layers  = 4;
    const int32_t n_experts = 64;
    const int32_t top_k     = 4;
    const int32_t n_vocab   = 256;

    llama_ecospec_predictor * pred = llama_ecospec_predictor_create(
            n_layers, n_experts, top_k, n_vocab, /*n_clusters=*/ 0, /*ema_decay=*/ 0.90f);
    CHECK(pred != nullptr, "predictor creation failed");
    if (!pred) {
        return;
    }

    // Root token 10 and "reusable" branch A tokens (20..29) all share experts {0, 1, 2, 3}.
    // "Disjoint" branch B tokens (40..51) each activate completely disjoint 4-expert blocks.
    const std::vector<int32_t> shared_exp = { 0, 1, 2, 3 };
    for (int32_t l = 0; l < n_layers; ++l) {
        int32_t tok = 10;
        llama_ecospec_observe_routing(pred, l, &tok, shared_exp.data(), nullptr, top_k, 1);
        for (int32_t t = 20; t <= 29; ++t) {
            llama_ecospec_observe_routing(pred, l, &t, shared_exp.data(), nullptr, top_k, 1);
        }
        for (int32_t i = 0; i < 12; ++i) {
            int32_t t = 40 + i;
            int32_t exps[4];
            for (int32_t k = 0; k < top_k; ++k) {
                exps[k] = (4 + i * 4 + k) % n_experts;
            }
            llama_ecospec_observe_routing(pred, l, &t, exps, nullptr, top_k, 1);
        }
    }

    // Build a 23-node candidate DDTree (root + 10 shared-expert nodes + 12 disjoint-expert nodes).
    // Give disjoint branch B slightly higher raw cum_prob so lambda=0 baseline picks B,
    // while lambda=0.25 EcoSpec strongly prefers expert-reusing branch A.
    common_speculative_verify_tree tree;
    std::vector<float> cum_prob;

    auto add_node = [&](llama_token tok, int32_t parent, float cp) {
        const int32_t depth = (parent < 0) ? 0 : (tree.depths[(size_t) parent] + 1);
        tree.tokens.push_back(tok);
        tree.parents.push_back(parent);
        tree.depths.push_back(depth);
        cum_prob.push_back(cp);
        return (int32_t) tree.tokens.size() - 1;
    };

    const int32_t r = add_node(10, -1, 1.0f);
    // Branch B (disjoint experts, slightly higher raw probability)
    int32_t b1 = add_node(40, r, 0.72f);
    int32_t b2 = add_node(41, b1, 0.58f);
    int32_t b3 = add_node(42, b2, 0.46f);
    add_node(43, b3, 0.36f);
    int32_t b4 = add_node(44, r, 0.68f);
    int32_t b5 = add_node(45, b4, 0.54f);
    add_node(46, b5, 0.42f);
    add_node(47, b1, 0.50f);
    add_node(48, b2, 0.40f);
    add_node(49, b4, 0.48f);
    add_node(50, b5, 0.38f);
    add_node(51, r, 0.60f);

    // Branch A (shared experts with root, slightly lower raw probability)
    int32_t a1 = add_node(20, r, 0.66f);
    int32_t a2 = add_node(21, a1, 0.52f);
    int32_t a3 = add_node(22, a2, 0.41f);
    add_node(23, a3, 0.33f);
    int32_t a4 = add_node(24, r, 0.64f);
    int32_t a5 = add_node(25, a4, 0.50f);
    add_node(26, a5, 0.39f);
    add_node(27, a1, 0.48f);
    add_node(28, a2, 0.38f);
    add_node(29, a4, 0.45f);

    common_params_speculative_ecospec eco_p;
    eco_p.enabled        = true;
    eco_p.lambda         = 0.25f;
    eco_p.budget_experts = 0;
    eco_p.n_experts      = n_experts;
    eco_p.top_k          = top_k;

    common_speculative_ecospec_prune_stats stats{};
    const int32_t budget_nodes = 10;
    const bool ok = common_speculative_ecospec_prune_tree(pred, tree, cum_prob, eco_p, budget_nodes, &stats);
    CHECK(ok, "common_speculative_ecospec_prune_tree returned false");
    CHECK((int32_t) tree.tokens.size() == budget_nodes,
          "expected %d selected nodes, got %zu", budget_nodes, tree.tokens.size());
    CHECK(tree.tokens.size() == tree.parents.size() && tree.tokens.size() == tree.depths.size(),
          "tree array sizes mismatched");
    CHECK(tree.tokens[0] == 10 && tree.parents[0] == -1 && tree.depths[0] == 0,
          "root invariant violated: tok=%d par=%d dep=%d",
          (int) tree.tokens[0], tree.parents[0], tree.depths[0]);

    for (size_t u = 1; u < tree.tokens.size(); ++u) {
        const int32_t p = tree.parents[u];
        CHECK(p >= 0 && p < (int32_t) u, "topological parent invariant violated at u=%zu: parent=%d", u, p);
        CHECK(tree.depths[u] == tree.depths[(size_t) p] + 1,
              "depth invariant violated at u=%zu: dep=%d parent_dep=%d", u, tree.depths[u], tree.depths[(size_t) p]);
        CHECK(tree.depths[u] >= tree.depths[u - 1],
              "BFS monotonic depth order violated at u=%zu: dep[u]=%d < dep[u-1]=%d",
              u, tree.depths[u], tree.depths[u - 1]);
    }

    CHECK(stats.total_unique_experts_selected < stats.total_unique_experts_baseline,
          "EcoSpec did not reduce unique experts: selected=%d vs baseline=%d",
          stats.total_unique_experts_selected, stats.total_unique_experts_baseline);
    CHECK(stats.avg_unique_experts_selected < stats.avg_unique_experts_baseline,
          "EcoSpec avg unique experts not reduced: %.2f vs %.2f",
          (double) stats.avg_unique_experts_selected, (double) stats.avg_unique_experts_baseline);

    std::printf("  EcoSpec pruned 23 -> %d nodes, avg unique experts %.2f -> %.2f (total %d -> %d)\n",
                stats.n_selected,
                (double) stats.avg_unique_experts_baseline,
                (double) stats.avg_unique_experts_selected,
                stats.total_unique_experts_baseline,
                stats.total_unique_experts_selected);

    llama_ecospec_predictor_destroy(pred);

    // CLI + env resolution check
    scoped_env_guard env({ "LLAMA_ECOSPEC", "LLAMA_ECOSPEC_LAMBDA", "LLAMA_ECOSPEC_BUDGET" });
    scoped_env_guard::set("LLAMA_ECOSPEC", "1");
    scoped_env_guard::set("LLAMA_ECOSPEC_LAMBDA", "0.15");
    scoped_env_guard::set("LLAMA_ECOSPEC_BUDGET", "32");
    {
        common_params p;
        CHECK(parse_args_vec({ "test" }, p), "parse env-only ecospec failed");
        CHECK(p.speculative.ecospec.enabled, "LLAMA_ECOSPEC=1 should enable ecospec");
        CHECK(std::fabs(p.speculative.ecospec.lambda - 0.15f) < 1e-5f, "env lambda mismatch: %f", p.speculative.ecospec.lambda);
        CHECK(p.speculative.ecospec.budget_experts == 32, "env budget mismatch: %d", p.speculative.ecospec.budget_experts);
    }
    {
        common_params p;
        CHECK(parse_args_vec({ "test", "--no-spec-ecospec", "--spec-ecospec-lambda", "0.05", "--spec-ecospec-budget", "16" }, p),
              "parse CLI override ecospec failed");
        CHECK(!p.speculative.ecospec.enabled, "--no-spec-ecospec must override env");
        CHECK(std::fabs(p.speculative.ecospec.lambda - 0.05f) < 1e-5f, "CLI lambda mismatch");
        CHECK(p.speculative.ecospec.budget_experts == 16, "CLI budget mismatch");
    }
}

// -----------------------------------------------------------------------------
// Test 2: Pillar 2 (JuDi/FSD) config resolution + linear & tree verification
// -----------------------------------------------------------------------------
static void test_judi_wiring() {
    std::printf("[test 2] JuDi/FSD CLI+env config resolution and linear/DDTree verification\n");

    scoped_env_guard env({
        "LLAMA_JUDI_RELAXED_KL",
        "LLAMA_SPEC_RELAXED_KL",
        "LLAMA_SPEC_JUDI_ENTROPY_MIN",
        "LLAMA_SPEC_JUDI_P_FLOOR",
        "LLAMA_SPEC_JUDI_SEQ_KL_BUDGET",
        "LLAMA_SPEC_JUDI_MAX_STREAK",
        "LLAMA_SPEC_JUDI_TV_MAX"
    });

    // Default config must be strictly lossless
    {
        common_params p;
        CHECK(parse_args_vec({ "test" }, p), "parse default failed");
        CHECK(!p.speculative.judi.enabled && p.speculative.judi.relaxed_kl == 0.0f, "default judi must be disabled");
        const llama_judi_config cfg = common_speculative_judi_resolve_config(p.speculative.judi, 1.0f);
        CHECK(!llama_judi_is_active(&cfg), "resolved default judi must be inactive");
    }

    // Env resolution via LLAMA_JUDI_RELAXED_KL
    scoped_env_guard::set("LLAMA_JUDI_RELAXED_KL", "0.35");
    {
        common_params p;
        CHECK(parse_args_vec({ "test" }, p), "parse LLAMA_JUDI_RELAXED_KL failed");
        CHECK(p.speculative.judi.enabled, "LLAMA_JUDI_RELAXED_KL > 0 must enable judi");
        CHECK(std::fabs(p.speculative.judi.relaxed_kl - 0.35f) < 1e-5f, "env judi kl mismatch");
        const llama_judi_config cfg = common_speculative_judi_resolve_config(p.speculative.judi, 1.0f);
        CHECK(llama_judi_is_active(&cfg), "resolved env judi must be active");
        CHECK(cfg.seq_kl_budget < 0.0f, "default seq_kl_budget=0 must resolve to unlimited (< 0)");
    }

    // CLI override check
    {
        common_params p;
        CHECK(parse_args_vec({
            "test",
            "--spec-judi-kl", "0.40",
            "--spec-judi-min-entropy", "0.80",
            "--spec-judi-p-floor", "0.08",
            "--spec-judi-budget", "2.5",
            "--spec-judi-max-streak", "3",
            "--spec-judi-tv-max", "0.60"
        }, p), "parse CLI judi flags failed");
        CHECK(p.speculative.judi.enabled, "CLI --spec-judi-kl > 0 must enable judi");
        CHECK(std::fabs(p.speculative.judi.relaxed_kl - 0.40f) < 1e-5f, "CLI kl mismatch");
        CHECK(std::fabs(p.speculative.judi.min_entropy - 0.80f) < 1e-5f, "CLI min_entropy mismatch");
        CHECK(std::fabs(p.speculative.judi.p_floor - 0.08f) < 1e-5f, "CLI p_floor mismatch");
        CHECK(std::fabs(p.speculative.judi.seq_kl_budget - 2.5f) < 1e-5f, "CLI budget mismatch");
        CHECK(p.speculative.judi.max_streak == 3, "CLI max_streak mismatch");
        CHECK(std::fabs(p.speculative.judi.tv_max - 0.60f) < 1e-5f, "CLI tv_max mismatch");
    }

    env.clear();

    // Synthetic logits for verification tests
    const int32_t V = 32;

    // (A) High-entropy distribution (top tokens close: 2.0, 1.85, 1.70, rest ~0.6 -> H > 2.5 nats)
    std::vector<float> high_h_logits((size_t) V, 0.6f);
    high_h_logits[5] = 2.00f; // argmax x* = 5
    high_h_logits[7] = 1.85f; // close runner-up: delta_kl = 0.15 <= 0.35
    high_h_logits[9] = 1.75f; // third candidate: delta_kl = 0.25 <= 0.35

    // (B) Low-entropy peaked distribution (deterministic code/math: x*=5 at 12.0, runner-up 7 at 11.9 -> wait: still H~0.69;
    // make truly deterministic low-entropy H < 0.25 nats: x*=5 at 12.0, x_d=7 at 9.2 -> p(5)~0.94, p(7)~0.057, H~0.22)
    std::vector<float> low_h_logits((size_t) V, -5.0f);
    low_h_logits[5] = 12.0f;
    low_h_logits[7] = 9.2f; // p_target ~ 0.057, H ~ 0.22 < 0.75

    // 2a. Lossless at kl=0
    {
        common_params_speculative_judi jp;
        jp.enabled    = false;
        jp.relaxed_kl = 0.0f;
        const llama_judi_config cfg0 = common_speculative_judi_resolve_config(jp, 1.0f);
        llama_judi_state st{};
        llama_judi_state_reset(&st);

        CHECK(common_speculative_judi_verify_token(high_h_logits.data(), V, 5, 5, cfg0, st),
              "lossless must accept exact match");
        CHECK(!common_speculative_judi_verify_token(high_h_logits.data(), V, 5, 7, cfg0, st),
              "lossless kl=0 must reject mismatch");
        CHECK(st.n_exact_accepted == 1 && st.n_relaxed_accepted == 0 && st.n_rejected == 1,
              "lossless counters mismatch");
    }

    // 2b. Relaxed lift at kl=0.35 on high-entropy linear logits + zero low-entropy relaxations
    {
        common_params_speculative_judi jp;
        jp.enabled       = true;
        jp.relaxed_kl    = 0.35f;
        jp.min_entropy   = 0.75f;
        jp.p_floor       = 0.05f;
        jp.seq_kl_budget = 0.0f; // unlimited
        jp.max_streak    = 2;
        const llama_judi_config cfg = common_speculative_judi_resolve_config(jp, 1.0f);
        llama_judi_state st{};
        llama_judi_state_reset(&st);

        llama_judi_token_eval ev{};
        // Relaxed accept #1 (streak 0 -> 1)
        CHECK(common_speculative_judi_verify_token(high_h_logits.data(), V, 5, 7, cfg, st, &ev),
              "expected relaxed accept on high-entropy logits (decision=%s)", llama_judi_decision_name(ev.decision));
        CHECK(ev.decision == LLAMA_JUDI_RELAXED_ACCEPT, "expected RELAXED_ACCEPT");
        // Relaxed accept #2 (streak 1 -> 2)
        CHECK(common_speculative_judi_verify_token(high_h_logits.data(), V, 5, 9, cfg, st, &ev),
              "expected 2nd relaxed accept within max_streak=2");
        // Relaxed #3 blocked by max_streak=2
        CHECK(!common_speculative_judi_verify_token(high_h_logits.data(), V, 5, 7, cfg, st, &ev),
              "expected streak block at max_streak=2");
        CHECK(ev.decision == LLAMA_JUDI_REJECT_STREAK && st.n_blocked_streak == 1,
              "expected REJECT_STREAK, got %s", llama_judi_decision_name(ev.decision));

        // Low-entropy guard: zero relaxations allowed!
        const uint64_t rel_before = st.n_relaxed_accepted;
        for (int iter = 0; iter < 5; ++iter) {
            CHECK(!common_speculative_judi_verify_token(low_h_logits.data(), V, 5, 7, cfg, st, &ev),
                  "low-entropy logits must NEVER be relaxed");
            CHECK(ev.decision == LLAMA_JUDI_REJECT_ENTROPY,
                  "expected REJECT_ENTROPY, got %s (H=%.3f)", llama_judi_decision_name(ev.decision), ev.entropy);
        }
        CHECK(st.n_relaxed_accepted == rel_before && st.n_blocked_entropy == 5,
              "low-entropy guard counter mismatch");
    }

    // 2c. DDTree child selection picks highest-target-prob accepted child and guards low-entropy
    {
        common_speculative_verify_tree tree;
        tree.tokens  = { 1, 9, 7, 12 }; // root=0, children 1 (tok 9), 2 (tok 7), 3 (tok 12, low prob)
        tree.parents = { -1, 0, 0, 0 };
        tree.depths  = { 0, 1, 1, 1 };

        common_params_speculative_judi jp;
        jp.enabled     = true;
        jp.relaxed_kl  = 0.35f;
        jp.min_entropy = 0.75f;
        jp.p_floor     = 0.05f;
        jp.max_streak  = 4;
        const llama_judi_config cfg = common_speculative_judi_resolve_config(jp, 1.0f);
        llama_judi_state st{};
        llama_judi_state_reset(&st);

        llama_judi_token_eval ev{};
        const int32_t chosen = common_speculative_judi_select_tree_child(tree, 0, high_h_logits.data(), V, cfg, st, &ev);
        CHECK(chosen == 2, "expected highest-prob child idx=2 (tok=7), got %d", chosen);
        CHECK(st.n_relaxed_accepted == 1 && st.cum_kl > 0.0, "DDTree JuDi state did not record relaxed accept");

        // On low-entropy logits, DDTree must reject cleanly (-1)
        const int32_t low_chosen = common_speculative_judi_select_tree_child(tree, 0, low_h_logits.data(), V, cfg, st, &ev);
        CHECK(low_chosen == -1, "DDTree low-entropy must reject (-1), got %d", low_chosen);
        CHECK(st.n_blocked_entropy >= 1, "DDTree low-entropy block not recorded");
    }
}

// -----------------------------------------------------------------------------
// Test 3: Pillar 3 (SD-HC + Mirror-SD) type parsing, CLI/env, config & KV rollback
// -----------------------------------------------------------------------------
static void test_sdhc_wiring() {
    std::printf("[test 3] SD-HC + Mirror-SD type parsing, CLI/env defaults, stats & O(1) KV rollback\n");

    CHECK(common_speculative_type_from_name("sdhc")      == COMMON_SPECULATIVE_TYPE_SDHC, "sdhc parse failed");
    CHECK(common_speculative_type_from_name("sd-hc")     == COMMON_SPECULATIVE_TYPE_SDHC, "sd-hc parse failed");
    CHECK(common_speculative_type_from_name("mirror-sd") == COMMON_SPECULATIVE_TYPE_SDHC, "mirror-sd parse failed");
    CHECK(common_speculative_type_to_str(COMMON_SPECULATIVE_TYPE_SDHC) == "sdhc", "sdhc to_str mismatch");

    const auto parsed_types = common_speculative_types_from_names({ "sdhc", "sd-hc", "mirror-sd" });
    CHECK(parsed_types.size() == 3 &&
          parsed_types[0] == COMMON_SPECULATIVE_TYPE_SDHC &&
          parsed_types[1] == COMMON_SPECULATIVE_TYPE_SDHC &&
          parsed_types[2] == COMMON_SPECULATIVE_TYPE_SDHC,
          "common_speculative_types_from_names mismatch for SDHC aliases");

    common_params_speculative sp;
    sp.types       = { COMMON_SPECULATIVE_TYPE_SDHC };
    sp.draft.n_max = 8;
    CHECK(common_speculative_n_max(&sp) == 8, "common_speculative_n_max(SDHC) mismatch: %d", common_speculative_n_max(&sp));

    // Null-safety of inspection helpers
    llama_sdhc_stats st{};
    CHECK(!common_speculative_is_sdhc(nullptr), "is_sdhc(nullptr) must be false");
    CHECK(!common_speculative_sdhc_stats(nullptr, &st), "sdhc_stats(nullptr) must be false");

    // SD-HC default config + O(1) KV rollback delta check
    const llama_sdhc_config def_cfg = llama_sdhc_config_default(32000);
    CHECK(def_cfg.n_vocab == 32000 &&
          def_cfg.lane == LLAMA_SDHC_LANE_CPU_AVX512 &&
          def_cfg.enable_mirror_branch &&
          def_cfg.enable_async_overlap &&
          def_cfg.draft_block_size == 8,
          "llama_sdhc_config_default mismatch");

    const llama_sdhc_kv_snapshot snap{ /*n_past=*/ 100, /*draft_kv_pos=*/ 109, /*target_kv_pos=*/ 109, /*seq_gen=*/ 7 };
    llama_sdhc_kv_rollback rb{};
    CHECK(llama_sdhc_kv_compute_rollback(&snap, 104, &rb), "kv_compute_rollback failed");
    CHECK(rb.rolled_back && rb.cells_to_drop == 5 && rb.draft_cells_drop == 5 && rb.seq_gen == 8,
          "kv_rollback delta mismatch: drop=%d gen=%llu", rb.cells_to_drop, (unsigned long long) rb.seq_gen);

    // CLI + env checks
    scoped_env_guard env({ "LLAMA_SDHC_ENABLE", "LLAMA_SDHC_MIRROR", "LLAMA_SDHC_LANE" });
    {
        common_params p;
        CHECK(parse_args_vec({ "test" }, p), "parse default sdhc failed");
        CHECK(!p.speculative.sdhc.enabled, "default sdhc must be disabled");
        CHECK(p.speculative.sdhc.enable_mirror, "default sdhc mirror must be enabled");
        CHECK(p.speculative.sdhc.lane == (int32_t) LLAMA_SDHC_LANE_CPU_AVX512, "default sdhc lane mismatch");
    }
    scoped_env_guard::set("LLAMA_SDHC_ENABLE", "1");
    scoped_env_guard::set("LLAMA_SDHC_MIRROR", "0");
    scoped_env_guard::set("LLAMA_SDHC_LANE", "xdna_npu");
    {
        common_params p;
        CHECK(parse_args_vec({ "test" }, p), "parse env sdhc failed");
        CHECK(p.speculative.sdhc.enabled, "LLAMA_SDHC_ENABLE=1 must enable sdhc");
        CHECK(!p.speculative.sdhc.enable_mirror, "LLAMA_SDHC_MIRROR=0 must disable mirror");
        CHECK(p.speculative.sdhc.lane == (int32_t) LLAMA_SDHC_LANE_XDNA_NPU, "env sdhc lane mismatch");
    }
    {
        common_params p;
        CHECK(parse_args_vec({ "test", "--no-spec-sdhc", "--spec-sdhc-mirror", "--spec-sdhc-lane", "gpu_async" }, p),
              "parse CLI override sdhc failed");
        CHECK(!p.speculative.sdhc.enabled, "--no-spec-sdhc must override env");
        CHECK(p.speculative.sdhc.enable_mirror, "--spec-sdhc-mirror must override env");
        CHECK(p.speculative.sdhc.lane == (int32_t) LLAMA_SDHC_LANE_GPU_ASYNC, "CLI sdhc lane mismatch");
    }
}

// -----------------------------------------------------------------------------
// Test 4: Pillar 2 (EAGLE-4 SLRH) round-trip save -> load -> top-K projection + CLI/env
// -----------------------------------------------------------------------------
static void test_lowrank_head_wiring() {
    std::printf("[test 4] EAGLE-4 SLRH save -> common_speculative_load_lowrank_head -> top-K projection\n");

    const int32_t n_vocab = 256;
    const int32_t d_model = 64;
    const int32_t rank    = 16;

    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // Construct an exact rank-16 dense LM head W = A * B so rank-16 SVD recovers it accurately.
    std::vector<float> A((size_t) n_vocab * (size_t) rank);
    std::vector<float> B((size_t) rank * (size_t) d_model);
    for (float & v : A) v = dist(rng) * 0.25f;
    for (float & v : B) v = dist(rng) * 0.25f;

    std::vector<float> W((size_t) n_vocab * (size_t) d_model, 0.0f);
    for (int32_t v = 0; v < n_vocab; ++v) {
        for (int32_t d = 0; d < d_model; ++d) {
            float acc = 0.0f;
            for (int32_t r = 0; r < rank; ++r) {
                acc += A[(size_t) v * (size_t) rank + (size_t) r] *
                       B[(size_t) r * (size_t) d_model + (size_t) d];
            }
            W[(size_t) v * (size_t) d_model + (size_t) d] = acc;
        }
    }

    llama_lowrank_fit_params fp = llama_lowrank_fit_params_default(rank);
    fp.u_dtype = LLAMA_LOWRANK_F32;
    fp.v_dtype = LLAMA_LOWRANK_F32;
    fp.n_threads = 2;

    llama_lowrank_head * fitted = llama_lowrank_head_fit_f32(W.data(), n_vocab, d_model, &fp);
    CHECK(fitted != nullptr, "llama_lowrank_head_fit_f32 failed");
    if (!fitted) {
        return;
    }

    const std::filesystem::path tmp_path =
            std::filesystem::temp_directory_path() /
            ("llama_test_spec_wiring_head_" + std::to_string((unsigned long long) std::random_device{}()) + ".slrh");
    CHECK(llama_lowrank_head_save(fitted, tmp_path.string().c_str()),
          "llama_lowrank_head_save failed");
    llama_lowrank_head_free(fitted);

    llama_lowrank_head * loaded = common_speculative_load_lowrank_head(tmp_path.string().c_str());
    CHECK(loaded != nullptr, "common_speculative_load_lowrank_head failed");
    if (loaded) {
        const llama_lowrank_head_info info = llama_lowrank_head_get_info(loaded);
        CHECK(info.n_vocab == n_vocab && info.d_model == d_model && info.rank == rank,
              "loaded SLRH info mismatch: (%d, %d, %d)", info.n_vocab, info.d_model, info.rank);

        size_t u_bytes = 0;
        size_t v_bytes = 0;
        const void * u_ptr = llama_lowrank_head_u_data(loaded, &u_bytes);
        const void * v_ptr = llama_lowrank_head_v_data(loaded, &v_bytes);
        CHECK(u_ptr != nullptr && u_bytes == (size_t) rank * (size_t) d_model * sizeof(float),
              "u_data raw pointer/size mismatch (%zu)", u_bytes);
        CHECK(v_ptr != nullptr && v_bytes == (size_t) n_vocab * (size_t) rank * sizeof(float),
              "v_data raw pointer/size mismatch (%zu)", v_bytes);

        const int32_t n_tok = 4;
        const int32_t top_k = 5;
        std::vector<float> hidden((size_t) n_tok * (size_t) d_model);
        for (float & v : hidden) v = dist(rng);

        std::vector<int32_t> out_ids((size_t) n_tok * (size_t) top_k, -1);
        std::vector<float>   out_vals((size_t) n_tok * (size_t) top_k, 0.0f);
        std::vector<float>   out_logits((size_t) n_tok * (size_t) n_vocab, 0.0f);

        const bool ok = common_speculative_lowrank_head_project(
                loaded, hidden.data(), n_tok, top_k,
                out_ids.data(), out_vals.data(), out_logits.data(), /*n_threads=*/ 2);
        CHECK(ok, "common_speculative_lowrank_head_project failed");

        for (int32_t t = 0; t < n_tok; ++t) {
            std::vector<float> ref((size_t) n_vocab, 0.0f);
            for (int32_t v = 0; v < n_vocab; ++v) {
                float acc = 0.0f;
                for (int32_t d = 0; d < d_model; ++d) {
                    acc += W[(size_t) v * (size_t) d_model + (size_t) d] *
                           hidden[(size_t) t * (size_t) d_model + (size_t) d];
                }
                ref[(size_t) v] = acc;
            }
            const int32_t ref_top1 = (int32_t) (std::max_element(ref.begin(), ref.end()) - ref.begin());
            const int32_t got_top1 = out_ids[(size_t) t * (size_t) top_k];
            CHECK(got_top1 == ref_top1, "token %d top-1 mismatch: got %d expected %d", t, got_top1, ref_top1);
            CHECK(std::fabs(out_vals[(size_t) t * (size_t) top_k] - ref[(size_t) ref_top1]) < 1e-3f,
                  "token %d top-1 logit error too large: got %f expected %f",
                  t, out_vals[(size_t) t * (size_t) top_k], ref[(size_t) ref_top1]);
            for (int32_t k = 1; k < top_k; ++k) {
                CHECK(out_vals[(size_t) t * (size_t) top_k + (size_t) (k - 1)] >=
                      out_vals[(size_t) t * (size_t) top_k + (size_t) k] - 1e-6f,
                      "top-K values not descending at t=%d k=%d", t, k);
            }
        }
        llama_lowrank_head_free(loaded);
    }

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    // CLI + env checks
    scoped_env_guard env({ "LLAMA_LOWRANK_HEAD_PATH" });
    scoped_env_guard::set("LLAMA_LOWRANK_HEAD_PATH", "/tmp/env_head.slrh");
    {
        common_params p;
        CHECK(parse_args_vec({ "test" }, p), "parse env lowrank-head failed");
        CHECK(p.speculative.lowrank_head_path == "/tmp/env_head.slrh",
              "env lowrank_head_path mismatch: '%s'", p.speculative.lowrank_head_path.c_str());
    }
    {
        common_params p;
        CHECK(parse_args_vec({ "test", "--spec-lowrank-head", "/tmp/cli_head.slrh" }, p),
              "parse CLI lowrank-head failed");
        CHECK(p.speculative.lowrank_head_path == "/tmp/cli_head.slrh",
              "CLI lowrank_head_path mismatch: '%s'", p.speculative.lowrank_head_path.c_str());
    }
}

// -----------------------------------------------------------------------------
// Test 5: TiDAR single-forward type parsing, n_max reservation, and null-safety
// -----------------------------------------------------------------------------
static void test_tidar_wiring() {
    std::printf("[test 5] TiDAR single-forward type parsing, n_max, and null-safety\n");

    CHECK(common_speculative_type_from_name("tidar") == COMMON_SPECULATIVE_TYPE_TIDAR, "tidar parse failed");
    CHECK(common_speculative_type_to_str(COMMON_SPECULATIVE_TYPE_TIDAR) == "tidar", "tidar to_str mismatch");

    common_params_speculative sp;
    sp.types       = { COMMON_SPECULATIVE_TYPE_TIDAR };
    sp.draft.n_max = 12;
    CHECK(common_speculative_n_max(&sp) == 64, "common_speculative_n_max(TIDAR) mismatch: %d", common_speculative_n_max(&sp));

    CHECK(!common_speculative_is_tidar(nullptr), "is_tidar(nullptr) must be false");
    CHECK(common_speculative_tidar_mask_token(nullptr) == -1, "mask_token(nullptr) must be -1");
    CHECK(!common_speculative_tidar_uses_slrh(nullptr), "uses_slrh(nullptr) must be false");
    CHECK(common_speculative_tidar_draft_max(nullptr, sp, 16) == 0, "draft_max(nullptr) must be 0");

    std::vector<common_speculative_tidar_block> blocks;
    CHECK(common_speculative_tidar_plan_blocks(nullptr, sp, 5, 128, blocks) == 0, "plan_blocks(nullptr) must be 0");
    CHECK(common_speculative_tidar_extract_draft(nullptr, sp, 5, 2, 0, blocks, 0).empty(), "extract_draft(nullptr) must be empty");
}

} // namespace

int main() {
    test_ecospec_wiring();
    test_judi_wiring();
    test_sdhc_wiring();
    test_lowrank_head_wiring();
    test_tidar_wiring();

    if (g_failures > 0) {
        std::fprintf(stderr, "test-spec-wiring FAILED with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-spec-wiring PASSED (all 4 pillar wiring suites green)\n");
    return 0;
}
