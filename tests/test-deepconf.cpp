#include "llama-deepconf.h"
#include "sampling.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#define DC_CHECK(cond)                                                               \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                            \
        }                                                                            \
    } while (0)

namespace {

// Feed synthetic logits with controllable confidence peak into the real
// `llama_sampler_init_confidence` observer from `common/sampling.h`.
llama_confidence_stats observe_logits(llama_sampler * conf_smpl, float peak_logit, int32_t vocab_size = 64) {
    std::vector<llama_token_data> data(static_cast<size_t>(vocab_size));
    for (int32_t i = 0; i < vocab_size; ++i) {
        data[static_cast<size_t>(i)] = llama_token_data{ i, (i == 0) ? peak_logit : 0.0f, 0.0f };
    }
    llama_token_data_array cur_p = { data.data(), data.size(), -1, false };
    llama_sampler_apply(conf_smpl, &cur_p);
    return llama_sampler_confidence_get_stats(conf_smpl);
}

} // namespace

int main() {
    //
    // 1. Single-Stream <think> Confidence Brake: Convergence Trigger + min_think_tokens Guard
    //
    {
        llama_sampler * conf_smpl = llama_sampler_init_confidence(/*topk=*/20, /*window=*/32, /*prune_threshold=*/0.0f);
        DC_CHECK(conf_smpl != nullptr);

        llama_deepconf_brake_config cfg;
        cfg.brake_threshold    = 0.85f;
        cfg.min_think_tokens   = 128;
        cfg.convergence_window = 32;
        cfg.max_think_budget   = 512;

        llama_deepconf_think_brake brake(cfg);

        // Tokens BEFORE <think> must NEVER trigger even at maximal confidence
        for (int32_t t = 0; t < 60; ++t) {
            const auto cs = observe_logits(conf_smpl, 12.0f);
            const auto st = brake.observe(t + 1000, "pref", cs.last_token_conf, cs.group_conf, cs.active);
            DC_CHECK(!st.inject_close_think && !st.brake_triggered);
        }

        // Enter <think> block
        {
            const auto cs = observe_logits(conf_smpl, 12.0f);
            const auto st = brake.observe(9999, "<think>", cs.last_token_conf, cs.group_conf, cs.active);
            DC_CHECK(st.in_think && !st.brake_triggered);
        }

        // High-confidence converged tokens BEFORE min_think_tokens (128) MUST NEVER trigger!
        for (int32_t t = 1; t < cfg.min_think_tokens; ++t) {
            const auto cs = observe_logits(conf_smpl, 12.0f);
            const auto st = brake.observe(t + 2000, " step", cs.last_token_conf, cs.group_conf, cs.active);
            DC_CHECK(!st.inject_close_think);
            DC_CHECK(!st.brake_triggered);
        }

        // Token #128 (now >= min_think_tokens with converged high-confidence window) MUST trigger </think> injection!
        {
            const auto cs = observe_logits(conf_smpl, 12.0f);
            const auto st = brake.observe(2500, " done", cs.last_token_conf, cs.group_conf, cs.active);
            DC_CHECK(st.inject_close_think);
            DC_CHECK(st.brake_triggered);
            DC_CHECK(st.brake_reason == "confidence_converged");
            DC_CHECK(st.think_tokens_at_brake == cfg.min_think_tokens);
            DC_CHECK(st.tokens_saved == cfg.max_think_budget - cfg.min_think_tokens);
        }

        // After </think> is emitted, brake transitions cleanly out of think mode and stays quiet
        {
            const auto cs = observe_logits(conf_smpl, 12.0f);
            const auto st = brake.observe(9998, "</think>", cs.last_token_conf, cs.group_conf, cs.active);
            DC_CHECK(!st.in_think && !st.inject_close_think);
        }

        llama_sampler_free(conf_smpl);
        std::printf("[PASS] 1. DeepConf Mode 1: <think> confidence convergence brake + min_think_tokens guard verified\n");
    }

    //
    // 2. Single-Stream <think> Overthinking Loop Detection (>= 40% token reduction)
    //
    {
        llama_sampler * conf_smpl = llama_sampler_init_confidence(/*topk=*/20, /*window=*/32, /*prune_threshold=*/0.0f);
        DC_CHECK(conf_smpl != nullptr);

        llama_deepconf_brake_config cfg;
        cfg.brake_threshold    = 0.99f; // high threshold so convergence alone won't trigger - test loop detector!
        cfg.min_think_tokens   = 128;
        cfg.convergence_window = 32;
        cfg.max_think_budget   = 600;
        cfg.loop_ngram_len     = 6;
        cfg.loop_repeat_limit  = 3;

        llama_deepconf_think_brake brake(cfg);
        brake.observe(9999, "<think>", 2.0f, 2.0f, true);

        constexpr int32_t kBaselineLoopTokens = 600;
        int32_t emitted_before_brake = 0;
        bool triggered = false;

        // First 110 tokens: unique exploratory reasoning at moderate uncertain confidence (peak=1.5)
        // Remaining 490 tokens: synthetic overthinking reflection loop of period 10
        for (int32_t t = 0; t < kBaselineLoopTokens; ++t) {
            const auto cs = observe_logits(conf_smpl, 1.5f);
            const int32_t tok = (t < 110) ? (5000 + t) : (8000 + (t % 10));
            const auto st = brake.observe(tok, " wait", cs.last_token_conf, cs.group_conf, cs.active);
            ++emitted_before_brake;
            if (st.inject_close_think) {
                DC_CHECK(st.brake_reason == "think_loop_detected");
                DC_CHECK(st.think_tokens >= cfg.min_think_tokens);
                triggered = true;
                break;
            }
        }

        DC_CHECK(triggered);
        const double reduction = static_cast<double>(kBaselineLoopTokens - emitted_before_brake) / static_cast<double>(kBaselineLoopTokens);
        DC_CHECK(reduction >= 0.40);
        DC_CHECK(brake.status().tokens_saved >= 240);

        llama_sampler_free(conf_smpl);
        std::printf("[PASS] 2. DeepConf Mode 1: overthinking loop detected at %d/%d tokens (%.1f%% reduction >= 40%%)\n",
                    emitted_before_brake, kBaselineLoopTokens, reduction * 100.0);
    }

    //
    // 3. Parallel Best-of-N (n=8, deepconf_eta=0.25) Online Calibration + Mid-Flight Branch Pruning
    //
    {
        constexpr int32_t kBranches = 8;
        const float eta_raw = 0.25f; // fractional eta (keep top 25%)
        DC_CHECK(std::fabs(llama_deepconf_normalize_eta_pct(eta_raw) - 25.0f) < 1e-5f);
        DC_CHECK(std::fabs(llama_deepconf_normalize_eta_pct(25.0f) - 25.0f) < 1e-5f);

        llama_deepconf_branch_coordinator coord(kBranches, eta_raw, /*warmup_branches=*/4, /*min_tokens_before_prune=*/16);

        // Create 8 real DeepConf confidence observer samplers from common/sampling.h:
        // Branches 0, 1: high-confidence reasoning (peak logit = 11.0, 10.5)
        // Branches 2..7: low-confidence confused reasoning (peak logit = 0.8..2.0)
        std::vector<llama_sampler *> samplers(kBranches, nullptr);
        const float peaks[kBranches] = { 11.0f, 10.5f, 1.8f, 1.5f, 1.2f, 1.0f, 0.9f, 0.8f };
        for (int b = 0; b < kBranches; ++b) {
            samplers[static_cast<size_t>(b)] = llama_sampler_init_confidence(/*topk=*/20, /*window=*/16, /*prune_threshold=*/0.0f);
            coord.register_branch(b);
        }

        std::vector<bool> alive(kBranches, true);
        std::vector<int32_t> tokens_done(kBranches, 0);

        // Simulate 120 decode steps in parallel across all 8 branches;
        // at step 24, calibrate online via `llama_deepconf_calibrate_threshold` from common/sampling.h!
        for (int32_t step = 1; step <= 120; ++step) {
            for (int b = 0; b < kBranches; ++b) {
                if (!alive[static_cast<size_t>(b)]) continue;
                const auto cs = observe_logits(samplers[static_cast<size_t>(b)], peaks[b]);
                tokens_done[static_cast<size_t>(b)] = step;
                const bool prune_now = coord.update_branch(b, cs.n_tokens, cs.group_conf, cs.min_group_conf);
                if (prune_now || cs.should_prune) {
                    alive[static_cast<size_t>(b)] = false;
                }
            }

            if (!coord.is_calibrated() && step == 24) {
                std::vector<int> newly_pruned;
                const bool ok = coord.try_calibrate_online(24, newly_pruned, &llama_deepconf_calibrate_threshold);
                DC_CHECK(ok && coord.is_calibrated());
                const float thresh = coord.calibrated_threshold();
                DC_CHECK(thresh > 0.0f);
                // Push calibrated threshold onto all live samplers just like server-context.cpp does!
                for (int b = 0; b < kBranches; ++b) {
                    llama_sampler_confidence_set_threshold(samplers[static_cast<size_t>(b)], thresh);
                }
                for (int pid : newly_pruned) {
                    alive[static_cast<size_t>(pid)] = false;
                }
            }
        }

        // High-confidence branches (0 & 1) MUST survive to step 120; low-confidence branches pruned mid-flight!
        DC_CHECK(alive[0] && tokens_done[0] == 120);
        DC_CHECK(alive[1] && tokens_done[1] == 120);

        int pruned_count = 0;
        for (int b = 2; b < kBranches; ++b) {
            if (!alive[static_cast<size_t>(b)] && tokens_done[static_cast<size_t>(b)] < 120) {
                ++pruned_count;
            }
        }
        DC_CHECK(pruned_count >= 4);

        const auto sum = coord.summary();
        DC_CHECK(sum.calibrated);
        DC_CHECK(sum.pruned_branches >= 4);
        DC_CHECK(sum.tokens_saved_est > 0);

        for (llama_sampler * s : samplers) {
            llama_sampler_free(s);
        }
        std::printf("[PASS] 3. DeepConf Mode 2: Best-of-%d (eta=0.25) calibrated=%.3f, pruned=%d/%d mid-flight, saved=%d tok\n",
                    kBranches, sum.calibrated_threshold, sum.pruned_branches, kBranches, sum.tokens_saved_est);
    }

    std::printf("[PASS] ALL test-deepconf TESTS PASSED!\n");
    return 0;
}
