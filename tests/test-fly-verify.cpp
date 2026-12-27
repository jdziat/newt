#include "fly-verify.h"
#include "speculative.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        g_failures++; \
    } \
} while (0)

// Build a synthetic vocabulary covering prose, control, <think>, </think>, digits, code, fences, indentation.
static common_fly_verifier make_test_verifier(const common_params_speculative_fly & cfg) {
    // Token IDs:
    //  0: "<eos>" (ctrl)
    //  1: "<think>"
    //  2: "</think>"
    //  3: " the"       (prose)
    //  4: " quick"     (prose)
    //  5: " brown"     (prose)
    //  6: " fox"       (prose)
    //  7: " jumps"     (prose)
    //  8: " over"      (prose)
    //  9: "42"         (digit -> strict)
    // 10: " + "        (code/math -> strict)
    // 11: "    "       (indentation -> strict)
    // 12: "```"        (fence -> strict + toggles in_code_fence)
    // 13: "`"          (single backtick)
    // 14: "``"         (double backtick)
    // 15: "<"          (multi-token think part 1)
    // 16: "think"      (multi-token think part 2)
    // 17: ">"          (multi-token think part 3)
    // 18: "</"         (multi-token close part 1)
    // 19: " lazy"      (prose)
    // 20: " dog"       (prose)
    // 21: "{"          (code delimiter -> strict)
    std::vector<std::string> pieces = {
        "<eos>", "<think>", "</think>",
        " the", " quick", " brown", " fox", " jumps", " over",
        "42", " + ", "    ", "```", "`", "``",
        "<", "think", ">", "</",
        " lazy", " dog", "{"
    };
    std::vector<bool> is_ctrl(pieces.size(), false);
    is_ctrl[0] = true;

    common_fly_verifier v;
    v.init_from_pieces(pieces, is_ctrl, cfg);
    return v;
}

static void test_strict_bitmap_and_region_trackers() {
    common_params_speculative_fly cfg;
    cfg.enabled      = true;
    cfg.strict_code  = true;
    cfg.strict_think = true;

    auto v = make_test_verifier(cfg);

    // Strict tokens
    CHECK(v.is_strict_token(0),  "EOG/ctrl must be strict");
    CHECK(v.is_strict_token(1),  "<think> must be strict");
    CHECK(v.is_strict_token(2),  "</think> must be strict");
    CHECK(v.is_strict_token(9),  "digit token '42' must be strict");
    CHECK(v.is_strict_token(10), "math operator ' + ' must be strict");
    CHECK(v.is_strict_token(11), "indentation '    ' must be strict");
    CHECK(v.is_strict_token(12), "code fence '```' must be strict");
    CHECK(v.is_strict_token(21), "brace '{' must be strict");

    // Prose tokens (non-strict)
    CHECK(!v.is_strict_token(3),  "' the' must be non-strict prose");
    CHECK(!v.is_strict_token(4),  "' quick' must be non-strict prose");
    CHECK(!v.is_strict_token(5),  "' brown' must be non-strict prose");
    CHECK(!v.is_strict_token(19), "' lazy' must be non-strict prose");

    // Single-token <think>...</think> tracker
    CHECK(!v.in_think && !v.is_strict_region(), "initially outside think/code");
    v.observe_committed(1); // <think>
    CHECK(v.in_think && v.is_strict_region(), "inside <think> must be strict region");
    v.observe_committed(3);
    CHECK(v.in_think, "still inside <think>");
    v.observe_committed(2); // </think>
    CHECK(!v.in_think && !v.is_strict_region(), "exited </think>");

    // Multi-token < + think + > tracker
    v.observe_committed(15); // "<"
    v.observe_committed(16); // "think"
    v.observe_committed(17); // ">"
    CHECK(v.in_think, "multi-token <think> must enter in_think");
    v.observe_committed(18); // "</"
    v.observe_committed(16); // "think"
    v.observe_committed(17); // ">"
    CHECK(!v.in_think, "multi-token </think> must exit in_think");

    // Single-token ``` fence tracker
    CHECK(!v.in_code_fence, "initially outside code fence");
    v.observe_committed(12); // ```
    CHECK(v.in_code_fence && v.is_strict_region(), "inside ``` fence must be strict region");
    v.observe_committed(3);
    CHECK(v.in_code_fence, "still inside ``` fence");
    v.observe_committed(12); // ```
    CHECK(!v.in_code_fence, "exited ``` fence");

    // Multi-token ` + `` fence tracker
    v.observe_committed(13); // `
    CHECK(!v.in_code_fence, "single backtick must not open fence");
    v.observe_committed(14); // `` -> total 3 backticks
    CHECK(v.in_code_fence, "split ` + `` must open code fence");
    v.observe_committed(12); // ```
    CHECK(!v.in_code_fence, "closing ``` exits code fence");
}

static void test_top64_entropy_and_gates() {
    common_params_speculative_fly cfg;
    cfg.enabled      = true;
    cfg.entropy_min  = 1.2f;
    cfg.tau          = 0.25f;
    cfg.p_floor      = 0.05f;
    cfg.defer_window = 2;
    cfg.kl_budget    = 2.0f;

    auto v = make_test_verifier(cfg);
    common_fly_round_state rs;

    // 1. Sharp peaked distribution (H << 1.2): FLy must reject even at temp=0.0
    std::vector<float> sharp(128, -10.0f);
    sharp[3] = 10.0f; // argmax
    sharp[4] = 9.5f;  // close runner-up, but total entropy is tiny (~0.66 nats < 1.2)
    const auto d_sharp = common_fly_verifier::compute_top64_dist(sharp.data(), (int32_t) sharp.size(), /*eval_temp=*/0.0f);
    CHECK(d_sharp.argmax == 3, "sharp argmax == 3");
    CHECK(d_sharp.entropy < 1.0f, "sharp entropy should be < 1.0 nat");
    CHECK(!v.can_accept_relaxed(d_sharp, sharp.data(), (int32_t) sharp.size(), 3, 4, rs),
            "FLy must reject low-entropy distribution");

    // 2. High-entropy multi-modal distribution (6 prose tokens competitive -> H ~= 1.75 >= 1.2)
    std::vector<float> flat(128, -10.0f);
    flat[3]  = 2.2f; // argmax (exact)
    flat[4]  = 1.9f; // strong alternative (ratio ~= 0.74, p ~= 0.19)
    flat[5]  = 1.8f;
    flat[6]  = 1.7f;
    flat[7]  = 1.6f;
    flat[8]  = 1.5f;
    flat[19] = 0.0f; // weak alternative (ratio ~= 0.11 < tau=0.25)
    flat[9]  = 2.1f; // digit token '42' (high prob, but strict!)

    // Must work identically even when eval_temp == 0.0f (greedy sampling mode!)
    const auto d_flat = common_fly_verifier::compute_top64_dist(flat.data(), (int32_t) flat.size(), /*eval_temp=*/0.0f);
    CHECK(d_flat.argmax == 3, "flat argmax == 3");
    CHECK(d_flat.entropy >= 1.5f, "flat entropy should be >= 1.5 nats even at temp=0");

    float dkl = 0.0f, pd = 0.0f;
    CHECK(v.can_accept_relaxed(d_flat, flat.data(), (int32_t) flat.size(), 3, 4, rs, &dkl, &pd),
            "FLy should accept high-entropy strong prose alternative");
    CHECK(dkl > 0.0f && dkl < 0.5f, "delta_kl should be positive and small");
    CHECK(pd >= cfg.p_floor, "p_d >= p_floor");

    // Rejects weak ratio (< tau)
    CHECK(!v.can_accept_relaxed(d_flat, flat.data(), (int32_t) flat.size(), 3, 19, rs),
            "FLy must reject candidate below tau ratio");

    // Rejects strict draft token (digit '42') even with high probability!
    CHECK(!v.can_accept_relaxed(d_flat, flat.data(), (int32_t) flat.size(), 3, 9, rs),
            "FLy must reject strict digit draft token");

    // Rejects when exact target token is strict (e.g. target wanted digit '42')
    CHECK(!v.can_accept_relaxed(d_flat, flat.data(), (int32_t) flat.size(), 9, 4, rs),
            "FLy must reject when target exact token is strict");

    // Rejects when defer_streak >= defer_window
    rs.defer_streak = 2;
    CHECK(!v.can_accept_relaxed(d_flat, flat.data(), (int32_t) flat.size(), 3, 4, rs),
            "FLy must respect defer_window");

    // Rejects when defer_kl + delta_kl > kl_budget
    rs.defer_streak = 1;
    rs.defer_kl     = 1.95f;
    CHECK(!v.can_accept_relaxed(d_flat, flat.data(), (int32_t) flat.size(), 3, 4, rs),
            "FLy must respect kl_budget");

    // 3. Full-vocab partition function prevents probability inflation for rank > 64 tokens
    {
        std::vector<float> uniform(128, 1.0f);
        const auto d_uni = common_fly_verifier::compute_top64_dist(uniform.data(), (int32_t) uniform.size(), 1.0f);
        const float p_rank70 = d_uni.prob_of(70, uniform.data(), (int32_t) uniform.size());
        CHECK(std::fabs(p_rank70 - (1.0f / 128.0f)) < 1e-4f, "prob_of for rank > 64 must use full-vocab partition function");
        CHECK(std::fabs(d_uni.p_max - (1.0f / 128.0f)) < 1e-4f, "p_max must use full-vocab partition function");
        CHECK(std::fabs(d_uni.entropy - std::log(128.0f)) < 1e-3f, "entropy must reflect full vocabulary");
    }
}

static void test_deferred_confirmation_and_ddtree_scan() {
    // Test confirm_next=1: [FLy, Exact] confirms; [FLy, Miss] rolls back!
    {
        common_params_speculative_fly cfg;
        cfg.enabled      = true;
        cfg.confirm_next = true;
        cfg.defer_window = 2;
        cfg.max_ratio    = 0.50f;
        auto v = make_test_verifier(cfg);

        // Round 1: FLy -> Exact -> Miss (FLy must be confirmed!)
        common_fly_round_state rs;
        v.on_tentative_fly(rs, 0.30f, /*exact_tok=*/3);
        v.on_exact_match(rs, 2);
        const bool rb1 = v.finalize_round(rs);
        CHECK(!rb1, "Confirmed FLy followed by Exact must NOT roll back");
        CHECK(v.stats.n_fly_acc == 1, "n_fly_acc == 1 after confirmation");
        CHECK(v.stats.n_exact_acc == 1, "n_exact_acc == 1");
        CHECK(v.stats.n_fly_rolled_back == 0, "n_fly_rolled_back == 0");
        CHECK(std::fabs(v.stats.sum_delta_kl - 0.30) < 1e-5, "sum_delta_kl tracks confirmed KL");

        // Round 2: Exact -> FLy -> Miss (trailing unconfirmed FLy MUST roll back!)
        rs.reset();
        v.on_exact_match(rs, 1);
        v.on_tentative_fly(rs, 0.45f, /*exact_tok=*/6);
        const llama_token rb_tok = rs.rollback_tok;
        const int32_t last_ex = rs.last_exact_len;
        const bool rb2 = v.finalize_round(rs);
        CHECK(rb2, "Unconfirmed trailing FLy with confirm_next=1 MUST roll back");
        CHECK(last_ex == 1 && rb_tok == 6, "Rollback restores exact length=1 and rollback_tok=6");
        CHECK(v.stats.n_fly_acc == 1, "Rolled-back FLy must NOT increment n_fly_acc");
        CHECK(v.stats.n_fly_rolled_back == 1, "n_fly_rolled_back == 1");
        CHECK(std::fabs(v.stats.sum_delta_kl - 0.30) < 1e-5, "Rolled-back KL must NOT pollute sum_delta_kl");
    }

    // Test confirm_next=0: [FLy, Miss] keeps trailing FLy!
    {
        common_params_speculative_fly cfg;
        cfg.enabled      = true;
        cfg.confirm_next = false;
        cfg.max_ratio    = 0.50f;
        auto v = make_test_verifier(cfg);

        common_fly_round_state rs;
        v.on_tentative_fly(rs, 0.25f, 3);
        const bool rb = v.finalize_round(rs);
        CHECK(!rb, "confirm_next=0 must not roll back trailing FLy");
        CHECK(v.stats.n_fly_acc == 1, "confirm_next=0 commits trailing FLy");
        CHECK(v.stats.n_fly_rolled_back == 0, "confirm_next=0 zero rollbacks");
    }

    // Test DDTree child-branch scan picks highest-probability non-strict eligible child
    {
        common_params_speculative_fly cfg;
        cfg.enabled = true;
        auto v = make_test_verifier(cfg);
        common_fly_round_state rs;

        std::vector<float> logits(32, -10.0f);
        logits[3] = 2.2f; // exact (not in tree)
        logits[9] = 2.1f; // digit '42' (in tree, higher prob, MUST be skipped because strict!)
        logits[5] = 1.6f; // prose ' brown' (in tree, lower prob)
        logits[4] = 2.0f; // prose ' quick' (in tree, highest non-strict prob -> MUST WIN!)
        logits[6] = 1.5f;
        logits[7] = 1.4f;
        logits[8] = 1.3f;

        common_speculative_verify_tree tree;
        tree.tokens  = { 20, 9, 5, 4 };
        tree.parents = { -1, 0, 0, 0 };
        tree.depths  = {  0, 1, 1, 1 };

        const auto dist = common_fly_verifier::compute_top64_dist(logits.data(), (int32_t) logits.size(), 1.0f);
        int32_t best_c = -1;
        float   best_p = -1.0f;
        for (size_t c = 1; c < tree.tokens.size(); ++c) {
            if (tree.parents[c] != 0) continue;
            float dkl = 0.0f, pd = 0.0f;
            if (v.can_accept_relaxed(dist, logits.data(), (int32_t) logits.size(), 3, tree.tokens[c], rs, &dkl, &pd)) {
                if (pd > best_p) {
                    best_p = pd;
                    best_c = (int32_t) c;
                }
            }
        }
        CHECK(best_c == 3 && tree.tokens[(size_t) best_c] == 4,
                "DDTree FLy scan must skip strict digit child and pick highest-prob prose child");
    }
}

static void test_length_inflation_guard_aimd_and_loop_fallback() {
    common_params_speculative_fly cfg;
    cfg.enabled      = true;
    cfg.entropy_min  = 1.2f;
    cfg.tau          = 0.25f;
    cfg.max_ratio    = 0.15f;
    cfg.confirm_next = false;

    auto v = make_test_verifier(cfg);
    const float base_h   = v.eff_entropy_min;
    const float base_tau = v.eff_tau;

    // Feed 20 rounds of 50% FLy / 50% Exact -> window_fly_ratio ~= 0.50 >> max_ratio=0.15
    for (int i = 0; i < 20; ++i) {
        common_fly_round_state rs;
        v.on_tentative_fly(rs, 0.2f, 3);
        v.on_exact_match(rs, 2);
        v.finalize_round(rs);
    }
    CHECK(v.window_fly_ratio() > 0.15, "window_fly_ratio exceeds max_ratio");
    CHECK(v.eff_entropy_min > base_h, "AIMD must tighten eff_entropy_min when fly_ratio > max_ratio");
    CHECK(v.eff_tau > base_tau, "AIMD must tighten eff_tau when fly_ratio > max_ratio");
    CHECK(v.is_strict_region(), "Hard ceiling (> 1.35 * max_ratio) must gate off FLy");
    CHECK(std::fabs(v.stats.fly_ratio() - 0.5) < 0.05, "stats.fly_ratio() telemetry accurate");

    // Feed 240 exact tokens -> sliding window drains FLy ratio to 0 -> AIMD relaxes back toward base
    for (int i = 0; i < 240; ++i) {
        common_fly_round_state rs;
        v.on_exact_match(rs, 1);
        v.finalize_round(rs);
    }
    CHECK(v.window_fly_ratio() < 0.01, "sliding window drained after exact streak");
    CHECK(std::fabs(v.eff_entropy_min - base_h) < 1e-4f, "AIMD relaxes eff_entropy_min back to base");
    CHECK(std::fabs(v.eff_tau - base_tau) < 1e-4f, "AIMD relaxes eff_tau back to base");
    CHECK(!v.is_strict_region(), "FLy re-opens once fly_ratio is healthy");

    // Repetition / loop strict fallback (arXiv:2610.23818)
    auto v_rep = make_test_verifier(cfg);
    CHECK(!v_rep.is_repeating(), "no loop initially");
    // Feed repeating 3-token prose loop: [3, 4, 5, 3, 4, 5, 3, 4, 5]
    const std::vector<llama_token> loop_seq = { 3, 4, 5, 3, 4, 5, 3, 4, 5 };
    for (llama_token t : loop_seq) {
        v_rep.observe_committed(t);
    }
    CHECK(v_rep.is_repeating(), "3-token prose cycle must trigger repetition detector");
    CHECK(v_rep.is_strict_region(), "repetition loop must force strict exact fallback");
}

int main() {
    test_strict_bitmap_and_region_trackers();
    test_top64_entropy_and_gates();
    test_deferred_confirmation_and_ddtree_scan();
    test_length_inflation_guard_aimd_and_loop_fallback();

    if (g_failures == 0) {
        std::printf("test-fly-verify: ALL TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "test-fly-verify: %d FAILURE(S)\n", g_failures);
    return 1;
}
