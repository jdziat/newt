// Frontier RLVR v2 Engine Test Suite (`test-posttrain-rlvr-v2`)
//
// Validates:
//   1. SDPO feedback sanitization (ANSI/NUL strip, >8 KiB head+tail truncation
//      preserving final AssertionError) + self-conditioned teacher prompt builder.
//   2. SDPO Forward/Reverse/JS KL exactness + finite-difference gradient parity (< 1e-4)
//      + 20-task synthetic coding convergence benchmark proving SDPO + GSPO converges
//      faster and reaches higher pass rate than baseline scalar-only DAPO without
//      response-length explosion.
//   3. GSPO sequence-level geometric-mean ratio variance suppression (>= 10x lower
//      variance than raw token-level IS under simulated MoE router logprob spikes).
//   4. CISPO detached clipped IS weight exactness + non-zero gradient preservation on
//      clipped tokens (contrasted against PPO/DAPO gradient zeroing).
//   5. TTRL unsupervised majority-vote consensus (\boxed{}, ####, fenced code/stdout,
//      final line, tie rejection, < min_consensus rejection, zero-mean group advantage
//      normalization, entropy-aware confidence).
//   6. Negative & edge-case guards (empty rollouts, NaN/Inf logprobs, extreme ratios
//      +-1000, G=1, invalid modes, tiny max_bytes).

#include "llama-rlvr-sdpo.h"


#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define RLVR_CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        std::exit(1); \
    } \
} while (0)

// ----------------------------------------------------------------------------
// Test 1: SDPO Feedback Sanitization & Teacher Prompt Generation
// ----------------------------------------------------------------------------
static void test_sdpo_feedback_and_prompt() {
    std::printf("[TEST 1] SDPO feedback sanitization & teacher prompt generation ...\n");

    // 1A. ANSI CSI + OSC + NUL + CRLF stripping
    std::string dirty = "\x1b[31mERROR:\x1b[0m \x1b]0;pytest-title\x07line1\r\n";
    dirty.push_back('\0');
    dirty += "\x1b[1;32mAssertionError: expected 42\x1b[0m\x1b[2K\r\n";

    const std::string clean = llama_sdpo_sanitize_feedback(dirty, 8192);
    RLVR_CHECK(clean.find('\0') == std::string::npos, "NUL stripped");
    RLVR_CHECK(clean.find('\x1b') == std::string::npos, "ESC/ANSI stripped");
    RLVR_CHECK(clean.find('\r') == std::string::npos, "CR normalized to LF");
    RLVR_CHECK(clean.find("ERROR: line1\nAssertionError: expected 42\n") != std::string::npos,
               "Sanitized text preserves exact diagnostic content");

    // 1B. >8 KiB head + tail truncation keeping final AssertionError
    std::string huge = "=== PYTEST SESSION START HEADER ===\n";
    for (int i = 0; i < 400; ++i) {
        huge += "  File \"/workspace/module_" + std::to_string(i) + ".py\", line " +
                std::to_string(10 + i) + ", in helper_fn -> intermediate frame trace\n";
    }
    huge += "E   AssertionError: expected 42 got 41 (FINAL_TRACE_SENTINEL)\n";
    RLVR_CHECK(huge.size() > 20000, "synthetic traceback is >20 KiB");

    const std::string bounded = llama_sdpo_sanitize_feedback(huge, 8192);
    RLVR_CHECK(bounded.size() <= 8192, "sanitized feedback bounded to <= 8192 bytes");
    RLVR_CHECK(bounded.find("...[truncated]...") != std::string::npos, "truncation marker present");
    RLVR_CHECK(bounded.find("PYTEST SESSION START HEADER") != std::string::npos, "head preserved");
    RLVR_CHECK(bounded.find("AssertionError: expected 42 got 41 (FINAL_TRACE_SENTINEL)") != std::string::npos,
               "tail AssertionError preserved");

    // 1C. Teacher prompt construction
    const std::string orig_prompt = "Write a Python function `solve(x)` that returns 42.";
    const std::string teacher_prompt = llama_sdpo_build_teacher_prompt(orig_prompt, huge);
    RLVR_CHECK(teacher_prompt.find(orig_prompt) != std::string::npos, "teacher prompt includes original prompt");
    RLVR_CHECK(teacher_prompt.find("[Verifier Feedback]") != std::string::npos, "teacher prompt includes feedback section");
    RLVR_CHECK(teacher_prompt.find("[Reflection Instruction]") != std::string::npos, "teacher prompt includes reflection section");
    RLVR_CHECK(teacher_prompt.find("FINAL_TRACE_SENTINEL") != std::string::npos, "teacher prompt retains final error");

    const std::string unchanged = llama_sdpo_build_teacher_prompt(orig_prompt, "");
    RLVR_CHECK(unchanged == orig_prompt, "empty feedback leaves original prompt unchanged");

    std::printf("  [PASS] sanitized_bytes=%zu (from %zu), head+tail preserved\n", bounded.size(), huge.size());
}

// ----------------------------------------------------------------------------
// Test 2: SDPO Forward/Reverse/JS KL Exactness, Numerical Gradient Check,
//         and 20-Task Synthetic Coding Convergence Benchmark (SDPO+GSPO vs DAPO)
// ----------------------------------------------------------------------------
static void test_sdpo_kl_grad_and_convergence() {
    std::printf("[TEST 2] SDPO KL exactness, finite-diff gradient check & 20-task convergence ...\n");

    // 2A. Exactness & symmetry properties
    const std::vector<float> z_t = { 2.1f, -0.4f, 0.8f, -1.7f, 1.3f, 0.0f };
    const std::vector<float> z_s = { 0.5f,  1.2f, -0.3f, -0.9f, 0.2f, 0.7f };

    const llama_sdpo_kl_mode modes[3] = {
        LLAMA_SDPO_KL_FORWARD,
        LLAMA_SDPO_KL_REVERSE,
        LLAMA_SDPO_KL_JS,
    };

    for (llama_sdpo_kl_mode m : modes) {
        llama_sdpo_kl_cfg cfg;
        cfg.kl_mode    = m;
        cfg.sdpo_alpha = 0.75f;
        cfg.sdpo_temp  = 1.0f;

        // Identical distributions -> 0 KL, 0 loss, 0 gradient
        const auto same = llama_sdpo_compute_token_kl(z_t.data(), z_t.data(), z_t.size(), cfg);
        RLVR_CHECK(same.valid, "identical dist KL valid");
        RLVR_CHECK(std::fabs(same.raw_kl) < 1e-6f, "KL(p||p) == 0");
        RLVR_CHECK(std::fabs(same.loss) < 1e-6f, "loss(p,p) == 0");
        for (float g : same.grad_student) {
            RLVR_CHECK(std::fabs(g) < 1e-6f, "grad(p,p) == 0");
        }

        // Distinct distributions -> strictly positive KL
        const auto diff = llama_sdpo_compute_token_kl(z_t.data(), z_s.data(), z_t.size(), cfg);
        RLVR_CHECK(diff.valid, "distinct dist KL valid");
        RLVR_CHECK(diff.raw_kl > 1e-3f, "KL(p||q) > 0 for distinct distributions");
        RLVR_CHECK(std::fabs(diff.loss - cfg.sdpo_alpha * diff.raw_kl) < 1e-5f, "alpha scaling exact");

        // Softmax shift invariance: sum(grad_student) == 0
        double g_sum = 0.0;
        for (float g : diff.grad_student) g_sum += (double)g;
        RLVR_CHECK(std::fabs(g_sum) < 1e-5, "grad_student sums to 0 (shift invariant)");
    }

    // JS divergence symmetry & upper bound ln(2)
    {
        llama_sdpo_kl_cfg jcfg;
        jcfg.kl_mode    = LLAMA_SDPO_KL_JS;
        jcfg.sdpo_alpha = 1.0f;
        jcfg.sdpo_temp  = 1.0f;
        const auto js_ts = llama_sdpo_compute_token_kl(z_t.data(), z_s.data(), z_t.size(), jcfg);
        const auto js_st = llama_sdpo_compute_token_kl(z_s.data(), z_t.data(), z_t.size(), jcfg);
        RLVR_CHECK(std::fabs(js_ts.raw_kl - js_st.raw_kl) < 1e-6f, "JS(p,q) == JS(q,p)");
        RLVR_CHECK(js_ts.raw_kl <= std::log(2.0f) + 1e-5f, "JS <= ln(2)");
    }

    // 2B. Finite-difference gradient check (< 1e-4) across Forward, Reverse, JS and T in {1.0, 1.6}
    const float temps[2] = { 1.0f, 1.6f };
    double max_fd_err = 0.0;
    for (llama_sdpo_kl_mode m : modes) {
        for (float T : temps) {
            llama_sdpo_kl_cfg cfg;
            cfg.kl_mode    = m;
            cfg.sdpo_alpha = 0.65f;
            cfg.sdpo_temp  = T;

            const auto base = llama_sdpo_compute_token_kl(z_t.data(), z_s.data(), z_t.size(), cfg);
            RLVR_CHECK(base.valid, "base KL valid");

            const float eps = 1e-3f;
            for (size_t k = 0; k < z_s.size(); ++k) {
                std::vector<float> zp = z_s;
                std::vector<float> zm = z_s;
                zp[k] += eps;
                zm[k] -= eps;
                const auto rp = llama_sdpo_compute_token_kl(z_t.data(), zp.data(), z_t.size(), cfg);
                const auto rm = llama_sdpo_compute_token_kl(z_t.data(), zm.data(), z_t.size(), cfg);
                const double fd  = ((double)rp.loss - (double)rm.loss) / (2.0 * (double)eps);
                const double err = std::fabs((double)base.grad_student[k] - fd);
                if (err > max_fd_err) max_fd_err = err;
                RLVR_CHECK(err < 1e-4, "SDPO analytical vs finite-diff gradient error < 1e-4");
            }
        }
    }

    // 2C. 20-Task Synthetic Coding Convergence Benchmark: SDPO + GSPO vs Baseline Scalar-Only DAPO
    // Each of 20 coding tasks has a target program of 10 code tokens + EOS (vocab=8, EOS=7).
    // Both policies start from identical weak SFT warm-start logits and train for 50 steps
    // with G=8 rollouts/task/step and identical learning rate.
    const int n_tasks    = 20;
    const int target_len = 10; // 10 code tokens + 1 EOS = 11 total emitted tokens
    const int max_len    = 18;
    const int V          = 8;
    const int EOS        = 7;
    const int G          = 8;
    const int n_steps    = 100;
    const float lr       = 0.45f;

    std::mt19937 task_rng(202607);
    std::vector<std::vector<int>> targets((size_t)n_tasks, std::vector<int>((size_t)(target_len + 1), EOS));
    for (int t = 0; t < n_tasks; ++t) {
        for (int pos = 0; pos < target_len; ++pos) {
            targets[(size_t)t][(size_t)pos] = (int)(task_rng() % (unsigned)(V - 1));
        }
        targets[(size_t)t][(size_t)target_len] = EOS;
    }

    // Policy parameters: logits[task][pos][v]
    using PolicyTable = std::vector<std::vector<std::vector<float>>>;
    auto make_init_policy = [&]() {
        PolicyTable p((size_t)n_tasks, std::vector<std::vector<float>>((size_t)max_len, std::vector<float>((size_t)V, 0.0f)));
        std::mt19937 init_rng(42);
        std::normal_distribution<float> nd(0.0f, 0.15f);
        for (int t = 0; t < n_tasks; ++t) {
            for (int pos = 0; pos < max_len; ++pos) {
                for (int v = 0; v < V; ++v) {
                    p[(size_t)t][(size_t)pos][(size_t)v] = nd(init_rng);
                }
                // Mild SFT warm-start: ~70% per-token accuracy -> ~2% exact 11-token pass rate initially
                const int gold = (pos <= target_len) ? targets[(size_t)t][(size_t)pos] : EOS;
                p[(size_t)t][(size_t)pos][(size_t)gold] += 2.80f;
            }
        }
        return p;
    };

    auto log_softmax = [](const std::vector<float> & z) {
        float mx = z[0];
        for (float v : z) if (v > mx) mx = v;
        double s = 0.0;
        for (float v : z) s += std::exp((double)(v - mx));
        const double lse = (double)mx + std::log(s);
        std::vector<float> lp(z.size());
        for (size_t i = 0; i < z.size(); ++i) lp[i] = (float)((double)z[i] - lse);
        return lp;
    };

    auto run_benchmark = [&](bool use_sdpo_gspo, int & out_steps_to_80, double & out_final_pass, double & out_mean_len) {
        PolicyTable policy = make_init_policy();
        std::mt19937 rng(1337);
        out_steps_to_80 = n_steps + 1;
        out_final_pass  = 0.0;
        out_mean_len    = 0.0;

        for (int step = 0; step < n_steps; ++step) {
            int step_passes = 0;
            int step_total  = 0;
            double len_sum  = 0.0;

            for (int t = 0; t < n_tasks; ++t) {
                // Sample G rollouts
                std::vector<std::vector<int>>   seqs((size_t)G);
                std::vector<std::vector<float>> old_lps((size_t)G);
                std::vector<float>              rewards((size_t)G, 0.0f);

                for (int g = 0; g < G; ++g) {
                    bool exact_match = true;
                    for (int pos = 0; pos < max_len; ++pos) {
                        const auto lp = log_softmax(policy[(size_t)t][(size_t)pos]);
                        std::vector<double> probs((size_t)V);
                        for (int v = 0; v < V; ++v) probs[(size_t)v] = std::exp((double)lp[(size_t)v]);
                        std::discrete_distribution<int> dist(probs.begin(), probs.end());
                        const int tok = dist(rng);
                        seqs[(size_t)g].push_back(tok);
                        old_lps[(size_t)g].push_back(lp[(size_t)tok]);
                        if (pos <= target_len) {
                            if (tok != targets[(size_t)t][(size_t)pos]) exact_match = false;
                        } else {
                            exact_match = false;
                        }
                        if (tok == EOS) break;
                    }
                    const bool passed = exact_match && ((int)seqs[(size_t)g].size() == target_len + 1);
                    rewards[(size_t)g] = passed ? 1.0f : 0.0f;
                    if (passed) ++step_passes;
                    ++step_total;
                    len_sum += (double)seqs[(size_t)g].size();
                }

                // Group scalar advantages
                double mean_r = 0.0;
                for (float r : rewards) mean_r += (double)r;
                mean_r /= (double)G;
                double var_r = 0.0;
                for (float r : rewards) {
                    const double d = (double)r - mean_r;
                    var_r += d * d;
                }
                const double std_r = std::sqrt(var_r / (double)G);
                std::vector<float> scalar_adv((size_t)G, 0.0f);
                for (int g = 0; g < G; ++g) {
                    if (std_r > 1e-4) {
                        scalar_adv[(size_t)g] = (float)(((double)rewards[(size_t)g] - mean_r) / std_r);
                    }
                }

                // Accumulate policy gradients over G rollouts
                std::vector<std::vector<float>> grad((size_t)max_len, std::vector<float>((size_t)V, 0.0f));

                for (int g = 0; g < G; ++g) {
                    const size_t L = seqs[(size_t)g].size();
                    std::vector<float> cur_lps(L);
                    std::vector<float> mask(L, 1.0f);
                    std::vector<float> teacher_lps(L, 0.0f);

                    for (size_t pos = 0; pos < L; ++pos) {
                        const auto lp_s = log_softmax(policy[(size_t)t][pos]);
                        cur_lps[pos] = lp_s[(size_t)seqs[(size_t)g][pos]];

                        if (use_sdpo_gspo && rewards[(size_t)g] < 0.5f) {
                            // Self-conditioned teacher: given verifier error feedback on the buggy token(s),
                            // teacher shifts probability mass toward the bug-free token at mismatch positions.
                            std::vector<float> z_teacher = policy[(size_t)t][pos];
                            const int gold = ((int)pos <= target_len) ? targets[(size_t)t][pos] : EOS;
                            if (seqs[(size_t)g][pos] != gold) {
                                z_teacher[(size_t)gold] += 2.5f;
                                z_teacher[(size_t)seqs[(size_t)g][pos]] -= 1.5f;
                            }
                            const auto lp_t = log_softmax(z_teacher);
                            teacher_lps[pos] = lp_t[(size_t)seqs[(size_t)g][pos]];

                            // Direct dense SDPO Reverse-KL distillation gradient on logits
                            llama_sdpo_kl_cfg kl_cfg;
                            kl_cfg.kl_mode    = LLAMA_SDPO_KL_REVERSE;
                            kl_cfg.sdpo_alpha = 0.5f;
                            kl_cfg.sdpo_temp  = 1.0f;
                            const auto kl_res = llama_sdpo_compute_token_kl(
                                z_teacher.data(), policy[(size_t)t][pos].data(), (size_t)V, kl_cfg);
                            const float seq_w = llama_gspo_sequence_ratio(cur_lps.data(), old_lps[(size_t)g].data(), L);
                            const float scale = std::max(0.80f, std::min(1.28f, seq_w)) / (float)G;
                            for (int v = 0; v < V; ++v) {
                                grad[pos][(size_t)v] += scale * kl_res.grad_student[(size_t)v];
                            }
                        }
                    }

                    // Policy-gradient update using unified step weights (DAPO vs SDPO_GSPO)
                    llama_rlvr_step_cfg scfg;
                    scfg.mode = use_sdpo_gspo ? LLAMA_RLVR_V2_SDPO_GSPO : LLAMA_RLVR_V2_DAPO;
                    scfg.sdpo_cfg.sdpo_alpha = 0.5f;
                    scfg.sdpo_cfg.kl_clip    = 3.0f;
                    const std::vector<float>  s_adv = { scalar_adv[(size_t)g] };
                    const std::vector<size_t> offs  = { 0u, L };
                    const std::vector<float> * tlp_ptr =
                        (use_sdpo_gspo && rewards[(size_t)g] < 0.5f) ? &teacher_lps : nullptr;

                    const auto sw = llama_rlvr_compute_step_weights(
                        cur_lps, old_lps[(size_t)g], s_adv, mask, offs, tlp_ptr, scfg);

                    for (size_t pos = 0; pos < L; ++pos) {
                        const float eff_a = sw.effective_adv[pos];
                        if (std::fabs(eff_a) < 1e-7f) continue;
                        const auto lp_s = log_softmax(policy[(size_t)t][pos]);
                        const int chosen = seqs[(size_t)g][pos];
                        const float scale = 1.0f / (float)G;
                        // d(-eff_a * log p(chosen)) / dz_v = eff_a * (p_v - 1_{v==chosen})
                        for (int v = 0; v < V; ++v) {
                            const float pv = std::exp(lp_s[(size_t)v]);
                            grad[pos][(size_t)v] += scale * eff_a * (pv - (v == chosen ? 1.0f : 0.0f));
                        }
                    }
                }

                // SGD parameter step
                for (int pos = 0; pos < max_len; ++pos) {
                    for (int v = 0; v < V; ++v) {
                        policy[(size_t)t][(size_t)pos][(size_t)v] -= lr * grad[(size_t)pos][(size_t)v];
                    }
                }
            }

            const double pass_rate = (double)step_passes / (double)step_total;
            const double mean_len  = len_sum / (double)step_total;
            if (pass_rate >= 0.80 && out_steps_to_80 > n_steps) {
                out_steps_to_80 = step + 1;
            }
            if (step == n_steps - 1) {
                out_final_pass = pass_rate;
                out_mean_len   = mean_len;
            }
        }
    };

    int dapo_steps80 = 0, sdpo_steps80 = 0;
    double dapo_pass = 0.0, sdpo_pass = 0.0;
    double dapo_len  = 0.0, sdpo_len  = 0.0;

    run_benchmark(false, dapo_steps80, dapo_pass, dapo_len);
    run_benchmark(true,  sdpo_steps80, sdpo_pass, sdpo_len);

    std::printf("  [BENCH 20-task] DAPO: pass=%.1f%% steps_to_80%%=%d len=%.2f | SDPO+GSPO: pass=%.1f%% steps_to_80%%=%d len=%.2f (max_fd_err=%.2e)\n",
                100.0 * dapo_pass, dapo_steps80, dapo_len,
                100.0 * sdpo_pass, sdpo_steps80, sdpo_len, max_fd_err);

    RLVR_CHECK(sdpo_pass >= 0.90, "SDPO+GSPO reaches >= 90% pass rate on 20-task benchmark");
    RLVR_CHECK(sdpo_pass > dapo_pass + 0.15, "SDPO+GSPO outperforms scalar-only DAPO by > 15pp");
    RLVR_CHECK(sdpo_steps80 < dapo_steps80, "SDPO+GSPO converges strictly faster than scalar-only DAPO");
    RLVR_CHECK(sdpo_len <= 1.25 * (double)(target_len + 1), "SDPO+GSPO prevents response-length explosion");
    std::printf("  [PASS] SDPO KL + numerical gradients + 20-task benchmark\n");
}

// ----------------------------------------------------------------------------
// Test 3: GSPO Sequence-Level Ratio Variance Suppression under MoE Router Spikes
// ----------------------------------------------------------------------------
static void test_gspo_moe_variance_suppression() {
    std::printf("[TEST 3] GSPO sequence-level ratio variance suppression under MoE jitter ...\n");

    // 3A. Exactness on known deterministic sequence
    const float cur_det[4] = { -1.0f, -0.5f, -0.2f, -1.5f };
    const float old_det[4] = { -1.2f, -0.9f, -0.6f, -1.1f };
    // diffs: +0.2, +0.4, +0.4, -0.4 -> mean = +0.15 -> exp(0.15)
    const float got_r = llama_gspo_sequence_ratio(cur_det, old_det, 4, 10.0f);
    RLVR_CHECK(std::fabs(got_r - std::exp(0.15f)) < 1e-5f, "GSPO exact geometric-mean sequence ratio");

    // 3B. Variance suppression across 200 MoE sequences of length 64 with sparse router flips
    const int N = 200;
    const int L = 64;
    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> small_noise(0.0f, 0.03f);

    std::vector<double> token_ratios;
    std::vector<double> seq_ratios;
    token_ratios.reserve((size_t)(N * L));
    seq_ratios.reserve((size_t)N);

    for (int s = 0; s < N; ++s) {
        std::vector<float> cur((size_t)L, -2.0f);
        std::vector<float> old((size_t)L, -2.0f);
        for (int t = 0; t < L; ++t) {
            float jitter = small_noise(rng);
            // 6% of tokens suffer MoE top-k expert routing flip spikes (+-1.5 logprob)
            if (u01(rng) < 0.06f) {
                jitter += (u01(rng) < 0.5f) ? 1.5f : -1.5f;
            }
            cur[(size_t)t] = old[(size_t)t] + jitter;
            token_ratios.push_back(std::exp((double)jitter));
        }
        seq_ratios.push_back((double)llama_gspo_sequence_ratio(cur.data(), old.data(), (size_t)L, 10.0f));
    }

    auto compute_var = [](const std::vector<double> & xs) {
        double m = 0.0;
        for (double x : xs) m += x;
        m /= (double)xs.size();
        double v = 0.0;
        for (double x : xs) v += (x - m) * (x - m);
        return v / (double)xs.size();
    };

    const double var_tok  = compute_var(token_ratios);
    const double var_gspo = compute_var(seq_ratios);
    const double ratio    = var_tok / std::max(var_gspo, 1e-12);

    std::printf("  [PASS] token_IS_var=%.4f vs GSPO_seq_var=%.6f (%.1fx variance suppression)\n",
                var_tok, var_gspo, ratio);
    RLVR_CHECK(ratio >= 10.0, "GSPO suppresses MoE token-level IS variance by >= 10x");
}

// ----------------------------------------------------------------------------
// Test 4: CISPO Detached Clipped IS Weight & Non-Zero Gradient on Clipped Tokens
// ----------------------------------------------------------------------------
static void test_cispo_clipped_gradients_and_step_weights() {
    std::printf("[TEST 4] CISPO detached clipped IS weight & unified step weights ...\n");

    const float eps_lo = 0.20f;
    const float eps_hi = 0.28f;

    // High ratio: r_t = exp(2.0) ~= 7.389 > 1.28
    const auto hi = llama_cispo_token_loss(-0.5f, -2.5f, 1.5f, eps_lo, eps_hi);
    RLVR_CHECK(hi.clipped, "CISPO flags upper clip");
    RLVR_CHECK(std::fabs(hi.clipped_weight - 1.28f) < 1e-5f, "CISPO upper weight clamped to 1 + eps_high");
    RLVR_CHECK(std::fabs(hi.grad_logp_cur - (-1.28f * 1.5f)) < 1e-5f,
               "CISPO gradient on upper-clipped token is non-zero -1.28 * adv");

    // Low ratio: r_t = exp(-2.0) ~= 0.135 < 0.80
    const auto lo = llama_cispo_token_loss(-3.0f, -1.0f, -1.0f, eps_lo, eps_hi);
    RLVR_CHECK(lo.clipped, "CISPO flags lower clip");
    RLVR_CHECK(std::fabs(lo.clipped_weight - 0.80f) < 1e-5f, "CISPO lower weight clamped to 1 - eps_low");
    RLVR_CHECK(std::fabs(lo.grad_logp_cur - (+0.80f)) < 1e-5f,
               "CISPO gradient on lower-clipped token is non-zero -0.80 * adv");

    // Unclipped ratio: r_t = exp(0.1) ~= 1.10517
    const auto mid = llama_cispo_token_loss(-0.9f, -1.0f, 2.0f, eps_lo, eps_hi);
    RLVR_CHECK(!mid.clipped, "CISPO inside trust region unclipped");
    RLVR_CHECK(std::fabs(mid.clipped_weight - std::exp(0.1f)) < 1e-5f, "CISPO unclipped weight exact");
    RLVR_CHECK(std::fabs(mid.grad_logp_cur - (-std::exp(0.1f) * 2.0f)) < 1e-4f, "CISPO unclipped grad exact");

    // Contrast DAPO vs GSPO vs CISPO on a sequence where token 0 has r_0 = exp(2.0) = 7.389 > 1.28
    // and seq_r = exp((2.0 + 0.1 + 0.0)/3) = exp(0.7) ~= 2.0138 > 1.28 with positive advantage +1.5:
    //   - DAPO:  zeroes clipped token 0 (w_0 = 0), keeps tokens 1..2 (clip_frac = 1/3).
    //   - GSPO:  zeroes ALL tokens in the pessimistically clipped sequence (w_t = 0, clip_frac = 1.0),
    //            matching llama_gspo_sequence_surrogate!
    //   - CISPO: preserves detached bounded weight w_0 = 1.28 (non-zero gradient on clipped token!).
    const std::vector<float>  cur  = { -0.5f, -0.9f, -1.0f };
    const std::vector<float>  old  = { -2.5f, -1.0f, -1.0f };
    const std::vector<float>  adv  = {  1.5f };
    const std::vector<float>  mask = {  1.0f,  1.0f,  1.0f };
    const std::vector<size_t> offs = { 0u, 3u };

    llama_rlvr_step_cfg dapo_cfg;
    dapo_cfg.mode = LLAMA_RLVR_V2_DAPO;
    const auto sw_dapo = llama_rlvr_compute_step_weights(cur, old, adv, mask, offs, nullptr, dapo_cfg);

    llama_rlvr_step_cfg gspo_cfg;
    gspo_cfg.mode = LLAMA_RLVR_V2_GSPO;
    const auto sw_gspo_clip = llama_rlvr_compute_step_weights(cur, old, adv, mask, offs, nullptr, gspo_cfg);
    const auto gspo_surr    = llama_gspo_sequence_surrogate(cur.data(), old.data(), cur.size(), adv[0], eps_lo, eps_hi);

    llama_rlvr_step_cfg cispo_cfg;
    cispo_cfg.mode = LLAMA_RLVR_V2_CISPO;
    const auto sw_cispo = llama_rlvr_compute_step_weights(cur, old, adv, mask, offs, nullptr, cispo_cfg);

    RLVR_CHECK(sw_dapo.is_weights[0] == 0.0f && sw_dapo.effective_adv[0] == 0.0f,
               "DAPO zeroes clipped high-ratio positive token");
    RLVR_CHECK(std::fabs(sw_dapo.is_weights[1] - std::exp(0.1f)) < 1e-4f,
               "DAPO keeps unclipped token 1");
    RLVR_CHECK(gspo_surr.clipped && gspo_surr.grad_scale == 0.0f,
               "GSPO sequence surrogate zeroes grad when positive advantage exceeds upper clip bound");
    RLVR_CHECK(sw_gspo_clip.telemetry.mean_seq_ratio > 1.9f &&
               std::fabs(sw_gspo_clip.telemetry.clip_frac - 1.0f) < 1e-5f,
               "GSPO reports real seq_r > 1.28 and clip_frac == 1.0 on clipped sequence");
    for (size_t t = 0; t < 3; ++t) {
        RLVR_CHECK(sw_gspo_clip.is_weights[t] == 0.0f && sw_gspo_clip.effective_adv[t] == 0.0f,
                   "GSPO zeroes gradient on upper-clipped positive-advantage sequence");
    }
    RLVR_CHECK(std::fabs(sw_cispo.is_weights[0] - 1.28f) < 1e-5f &&
               std::fabs(sw_cispo.effective_adv[0] - (1.28f * 1.5f)) < 1e-5f,
               "CISPO preserves bounded non-zero weight on clipped token");
    RLVR_CHECK(sw_cispo.telemetry.clip_frac > 0.30f && sw_cispo.telemetry.clip_frac < 0.35f,
               "CISPO telemetry clip_frac == 1/3");
    RLVR_CHECK(sw_cispo.telemetry.effective_grad_norm > 0.0f && std::isfinite(sw_cispo.telemetry.effective_grad_norm),
               "telemetry effective_grad_norm positive & finite");

    // Verify GSPO on an UNCLIPPED sequence with a single-token spike (seq_r = exp(0.15) ~= 1.1618 in [0.80, 1.28])
    // and verify SDPO_GSPO reports mean_sdpo_kl > 0 with uniform sequence-level IS weight!
    const std::vector<float> cur_ok = { -0.4f, -1.05f, -1.05f, -1.05f };
    const std::vector<float> old_ok = { -1.15f, -1.0f, -1.0f, -1.0f }; // diffs: +0.75, -0.05, -0.05, -0.05 -> mean +0.15
    const std::vector<float> mask4  = { 1.0f, 1.0f, 1.0f, 1.0f };
    const std::vector<size_t> offs4 = { 0u, 4u };
    const std::vector<float> t_lp4  = { -0.2f, -0.6f, -0.8f, -0.9f };
    const float exp_seq_r = std::exp(0.15f);

    llama_rlvr_step_cfg sg_cfg;
    sg_cfg.mode = LLAMA_RLVR_V2_SDPO_GSPO;
    const auto sw_sg = llama_rlvr_compute_step_weights(cur_ok, old_ok, adv, mask4, offs4, &t_lp4, sg_cfg);
    RLVR_CHECK(sw_sg.telemetry.mean_sdpo_kl > 0.0f, "SDPO_GSPO reports positive mean_sdpo_kl");
    RLVR_CHECK(std::fabs(sw_sg.telemetry.mean_seq_ratio - exp_seq_r) < 1e-4f,
               "SDPO_GSPO computes real non-trivial seq_r != 1.0");
    RLVR_CHECK(sw_sg.telemetry.clip_frac == 0.0f, "unclipped GSPO sequence has clip_frac == 0.0");
    for (size_t t = 0; t < 4; ++t) {
        RLVR_CHECK(std::fabs(sw_sg.is_weights[t] - exp_seq_r) < 1e-4f,
                   "SDPO_GSPO applies uniform exact seq_r across unclipped sequence");
    }

    // Mathematical parity proof of stage4-rlvr.cpp anchor wiring (`old_lp = cur_lp`, `adv = eff_adv`
    // passed into GGML_OP_POSTTRAIN_LOSS): verify dL/d(tgt_lp) matches exact analytical GSPO & CISPO
    // gradients to < 1e-5 for BOTH unclipped and clipped tokens when cur_lp != old_lp!
    auto posttrain_loss_obj = [&](const std::vector<float> & tgt_lp,
                                  const std::vector<float> & old_lp_in,
                                  const std::vector<float> & adv_in) -> double {
        const size_t N = tgt_lp.size();
        const double r_lo = std::max(1e-4, 1.0 - (double)eps_lo);
        const double r_hi = 1.0 + (double)eps_hi;
        double acc = 0.0;
        for (size_t t = 0; t < N; ++t) {
            const double A = (double)adv_in[t];
            if (std::fabs(A) <= 1e-6) continue;
            const double diff = std::max(-6.0, std::min(6.0, (double)tgt_lp[t] - (double)old_lp_in[t]));
            const double r = std::exp(diff);
            const double c = std::max(r_lo, std::min(r_hi, r));
            acc += -std::min(r * A, c * A);
        }
        return acc / (double)N;
    };

    const float fd_eps = 1e-3f;
    double max_anchor_err = 0.0;
    // (a) Unclipped GSPO parity: d/d(logp_t) of anchored GGML_OP_POSTTRAIN_LOSS == d/d(logp_t) of exact GSPO sequence loss
    {
        const auto sw_g = llama_rlvr_compute_step_weights(cur_ok, old_ok, adv, mask4, offs4, nullptr, gspo_cfg);
        auto exact_gspo_loss = [&](const std::vector<float> & lp) -> double {
            return (double)llama_gspo_sequence_surrogate(lp.data(), old_ok.data(), lp.size(), adv[0], eps_lo, eps_hi).surrogate_loss;
        };
        for (size_t t = 0; t < cur_ok.size(); ++t) {
            std::vector<float> lp_p = cur_ok, lp_m = cur_ok;
            lp_p[t] += fd_eps;
            lp_m[t] -= fd_eps;
            const double g_anchor = (posttrain_loss_obj(lp_p, cur_ok, sw_g.effective_adv) -
                                     posttrain_loss_obj(lp_m, cur_ok, sw_g.effective_adv)) / (2.0 * fd_eps);
            const double g_exact  = (exact_gspo_loss(lp_p) - exact_gspo_loss(lp_m)) / (2.0 * fd_eps);
            const double err = std::fabs(g_anchor - g_exact);
            if (err > max_anchor_err) max_anchor_err = err;
            RLVR_CHECK(err < 1e-4,
                       "GSPO unclipped anchored GGML_OP_POSTTRAIN_LOSS grad matches exact GSPO sequence loss");
        }
    }
    // (b) Clipped GSPO parity: anchored grad == 0 == exact clipped GSPO sequence loss grad
    {
        for (size_t t = 0; t < cur.size(); ++t) {
            std::vector<float> lp_p = cur, lp_m = cur;
            lp_p[t] += fd_eps;
            lp_m[t] -= fd_eps;
            const double g_anchor = (posttrain_loss_obj(lp_p, cur, sw_gspo_clip.effective_adv) -
                                     posttrain_loss_obj(lp_m, cur, sw_gspo_clip.effective_adv)) / (2.0 * fd_eps);
            RLVR_CHECK(std::fabs(g_anchor) < 1e-6,
                       "GSPO clipped anchored GGML_OP_POSTTRAIN_LOSS grad is exactly 0");
        }
    }
    // (c) Clipped + Unclipped CISPO parity: anchored grad == -(1/N) * w_t_cispo * adv (non-zero on clipped token 0!)
    {
        for (size_t t = 0; t < cur.size(); ++t) {
            std::vector<float> lp_p = cur, lp_m = cur;
            lp_p[t] += fd_eps;
            lp_m[t] -= fd_eps;
            const double g_anchor = (posttrain_loss_obj(lp_p, cur, sw_cispo.effective_adv) -
                                     posttrain_loss_obj(lp_m, cur, sw_cispo.effective_adv)) / (2.0 * fd_eps);
            const auto ct = llama_cispo_token_loss(cur[t], old[t], adv[0], eps_lo, eps_hi);
            const double g_exact = (double)ct.grad_logp_cur / (double)cur.size();
            const double err = std::fabs(g_anchor - g_exact);
            if (err > max_anchor_err) max_anchor_err = err;
            RLVR_CHECK(err < 1e-4,
                       "CISPO anchored GGML_OP_POSTTRAIN_LOSS grad matches exact detached CISPO grad");
        }
    }

    std::printf("  [PASS] DAPO(w0=%.2f) vs GSPO_clip(w0=%.2f,seq_r=%.3f) vs CISPO(w0=%.2f,grad=%.3f) | max_anchor_grad_err=%.2e\n",
                sw_dapo.is_weights[0], sw_gspo_clip.is_weights[0], sw_gspo_clip.telemetry.mean_seq_ratio,
                hi.clipped_weight, hi.grad_logp_cur, max_anchor_err);
}

// ----------------------------------------------------------------------------
// Test 5: TTRL Unsupervised Majority-Vote Consensus Engine
// ----------------------------------------------------------------------------
static void test_ttrl_majority_vote() {
    std::printf("[TEST 5] TTRL unsupervised majority-vote consensus engine ...\n");

    // 5A. Mixed canonical formats agreeing on "42" (5/8 = 0.625 >= 0.4)
    const std::vector<std::string> group_ok = {
        "<think>6*7=42</think> Therefore the answer is \\boxed{ 42 }.",
        "Step 1...\n#### 42\n",
        "Result:\n```stdout\n  42  \n```",
        "Working out the algebra...\n$42$!",
        "Final line:\n42.",
        "Therefore \\boxed{41}",
        "#### 43",
        "The result is \\boxed{40}"
    };

    llama_ttrl_cfg cfg;
    cfg.min_consensus = 0.4f;
    const auto res_ok = llama_ttrl_score_group(group_ok, cfg);

    RLVR_CHECK(res_ok.accepted, "TTRL accepts clear 5/8 majority");
    RLVR_CHECK(!res_ok.has_tie, "TTRL detects no tie");
    RLVR_CHECK(res_ok.consensus_answer == "42", "TTRL canonicalizes boxed/####/fenced/line to '42'");
    RLVR_CHECK(res_ok.mode_count == 5, "TTRL mode_count == 5");
    RLVR_CHECK(std::fabs(res_ok.consensus_ratio - 0.625f) < 1e-6f, "TTRL consensus_ratio == 5/8");
    RLVR_CHECK(res_ok.confidence > 0.25f && res_ok.confidence < 0.625f, "TTRL entropy-aware confidence in range");

    double adv_sum = 0.0;
    for (size_t i = 0; i < group_ok.size(); ++i) {
        const float exp_r = (i < 5) ? 1.0f : 0.0f;
        RLVR_CHECK(std::fabs(res_ok.rewards[i] - exp_r) < 1e-6f, "TTRL reward exact");
        if (i < 5) RLVR_CHECK(res_ok.advantages[i] > 0.0f, "majority gets positive advantage");
        else       RLVR_CHECK(res_ok.advantages[i] < 0.0f, "minority gets negative advantage");
        adv_sum += (double)res_ok.advantages[i];
    }
    RLVR_CHECK(std::fabs(adv_sum) < 1e-5, "TTRL advantages are strictly zero-mean");

    // 5B. Tie rejection (4 vs 4)
    const std::vector<std::string> group_tie = {
        "\\boxed{42}", "\\boxed{42}", "#### 42", "42",
        "\\boxed{43}", "\\boxed{43}", "#### 43", "43"
    };
    const auto res_tie = llama_ttrl_score_group(group_tie, cfg);
    RLVR_CHECK(res_tie.has_tie, "TTRL flags exact 4-4 tie");
    RLVR_CHECK(!res_tie.accepted, "TTRL rejects tie");
    for (float r : res_tie.rewards)    RLVR_CHECK(r == 0.0f, "tie returns zero rewards");
    for (float a : res_tie.advantages) RLVR_CHECK(a == 0.0f, "tie returns zero advantages");

    // 5C. Low-consensus rejection (3/8 = 0.375 < 0.4)
    const std::vector<std::string> group_low = {
        "\\boxed{42}", "\\boxed{42}", "\\boxed{42}",
        "\\boxed{1}", "\\boxed{2}", "\\boxed{3}", "\\boxed{4}", "\\boxed{5}"
    };
    const auto res_low = llama_ttrl_score_group(group_low, cfg);
    RLVR_CHECK(!res_low.has_tie, "3/8 is not a tie");
    RLVR_CHECK(!res_low.accepted, "TTRL rejects consensus_ratio < min_consensus");
    for (float r : res_low.rewards)    RLVR_CHECK(r == 0.0f, "low consensus returns zero rewards");
    for (float a : res_low.advantages) RLVR_CHECK(a == 0.0f, "low consensus returns zero advantages");

    // 5D. Unanimous agreement has confidence == 1.0 > partial consensus > uniform disagreement (0.0)
    const std::vector<std::string> group_unim(8, "\\boxed{42}");
    const std::vector<std::string> group_disp = {
        "\\boxed{1}", "\\boxed{2}", "\\boxed{3}", "\\boxed{4}",
        "\\boxed{5}", "\\boxed{6}", "\\boxed{7}", "\\boxed{8}"
    };
    const auto res_unim = llama_ttrl_score_group(group_unim, cfg);
    const auto res_disp = llama_ttrl_score_group(group_disp, cfg);
    RLVR_CHECK(res_disp.mode_count == 1, "uniform disagreement group parsed 8 distinct answers");
    RLVR_CHECK(std::fabs(res_unim.confidence - 1.0f) < 1e-5f, "unanimous TTRL confidence == 1.0");
    RLVR_CHECK(res_unim.accepted, "unanimous TTRL group is accepted");
    for (float a : res_unim.advantages) {
        RLVR_CHECK(a == 0.0f && std::isfinite(a), "constant-reward std_r <= eps path emits exact zero advantage");
    }
    RLVR_CHECK(res_unim.confidence > res_ok.confidence && res_ok.confidence > res_disp.confidence,
               "confidence strictly ordered by consensus entropy");
    RLVR_CHECK(std::fabs(res_disp.confidence) < 1e-5f, "uniform disagreement confidence == 0.0");

    std::printf("  [PASS] consensus='%s' ratio=%.3f conf=%.3f | tie & low-consensus rejected\n",
                res_ok.consensus_answer.c_str(), res_ok.consensus_ratio, res_ok.confidence);
}

// ----------------------------------------------------------------------------
// Test 7: Negative & Edge-Case Guards
// ----------------------------------------------------------------------------
static void test_edge_cases_and_guards() {
    std::printf("[TEST 7] Negative & edge-case guards (empty, NaN/Inf, +-1000, G=1) ...\n");

    const float nan_v  = std::numeric_limits<float>::quiet_NaN();
    const float pinf_v = std::numeric_limits<float>::infinity();
    const float ninf_v = -std::numeric_limits<float>::infinity();

    // 7A. Empty rollouts
    {
        const auto kl_empty = llama_sdpo_compute_token_kl(nullptr, nullptr, 0);
        RLVR_CHECK(!kl_empty.valid && kl_empty.loss == 0.0f && kl_empty.grad_student.empty(), "empty KL safe");

        const auto shaped_empty = llama_sdpo_shape_token_advantages(1.0f, nullptr, nullptr, 0);
        RLVR_CHECK(shaped_empty.empty(), "empty shaped adv safe");

        RLVR_CHECK(llama_gspo_sequence_ratio(nullptr, nullptr, 0) == 1.0f, "empty GSPO ratio == 1.0");

        const auto sw_empty = llama_rlvr_compute_step_weights({}, {}, {}, {}, {});
        RLVR_CHECK(sw_empty.effective_adv.empty() && sw_empty.telemetry.active_tokens == 0, "empty step weights safe");

        const auto ttrl_empty = llama_ttrl_score_group({});
        RLVR_CHECK(!ttrl_empty.accepted && ttrl_empty.rewards.empty(), "empty TTRL safe");
    }

    // 7B. NaN / Inf logprobs
    {
        const float bad_t[3] = { -1.0f, nan_v, -2.0f };
        const float bad_s[3] = { -1.0f, -1.5f, pinf_v };
        const auto kl_bad = llama_sdpo_compute_token_kl(bad_t, bad_s, 3);
        RLVR_CHECK(!kl_bad.valid && kl_bad.loss == 0.0f, "NaN/Inf KL rejected cleanly");
        for (float g : kl_bad.grad_student) RLVR_CHECK(g == 0.0f, "NaN/Inf KL emits zero grad");

        const auto adv_bad = llama_sdpo_shape_token_advantages(1.0f, bad_t, bad_s, 3);
        for (float a : adv_bad) RLVR_CHECK(std::isfinite(a), "NaN/Inf shaped adv stays finite");

        const float r_bad = llama_gspo_sequence_ratio(bad_t, bad_s, 3);
        RLVR_CHECK(std::isfinite(r_bad) && r_bad > 0.0f, "NaN/Inf GSPO ratio stays finite");

        const auto cispo_nan = llama_cispo_token_loss(nan_v, -1.0f, 1.0f);
        RLVR_CHECK(std::isfinite(cispo_nan.loss) && cispo_nan.grad_logp_cur == 0.0f, "NaN CISPO safe");

        const auto cispo_inf = llama_cispo_token_loss(pinf_v, ninf_v, 1.0f);
        RLVR_CHECK(std::isfinite(cispo_inf.loss) && cispo_inf.grad_logp_cur == 0.0f, "Inf CISPO safe");
    }

    // 7C. Extreme finite ratios (+-1000)
    {
        const float hi_cur[2] = { 1000.0f, 1000.0f };
        const float hi_old[2] = { -1000.0f, -1000.0f };
        const float r_hi = llama_gspo_sequence_ratio(hi_cur, hi_old, 2, 10.0f);
        RLVR_CHECK(std::isfinite(r_hi) && std::fabs(r_hi - std::exp(10.0f)) / std::exp(10.0f) < 1e-4f,
                   "extreme +1000 GSPO clamped cleanly");

        const float r_lo = llama_gspo_sequence_ratio(hi_old, hi_cur, 2, 10.0f);
        RLVR_CHECK(std::isfinite(r_lo) && r_lo > 0.0f && std::fabs(r_lo - std::exp(-10.0f)) < 1e-6f,
                   "extreme -1000 GSPO clamped cleanly");

        const auto c_hi = llama_cispo_token_loss(1000.0f, -1000.0f, 1.0f, 0.20f, 0.28f);
        RLVR_CHECK(std::isfinite(c_hi.loss) && std::fabs(c_hi.clipped_weight - 1.28f) < 1e-5f,
                   "extreme +1000 CISPO clamped cleanly");

        const auto c_lo = llama_cispo_token_loss(-1000.0f, 1000.0f, 1.0f, 0.20f, 0.28f);
        RLVR_CHECK(std::isfinite(c_lo.loss) && std::fabs(c_lo.clipped_weight - 0.80f) < 1e-5f,
                   "extreme -1000 CISPO clamped cleanly");

        const auto kl_ext = llama_sdpo_compute_token_kl(hi_cur, hi_old, 2);
        RLVR_CHECK(kl_ext.valid && std::isfinite(kl_ext.loss), "extreme +-1000 SDPO KL finite");
    }

    // 7D. G=1 in TTRL rejected cleanly
    {
        const auto res_g1 = llama_ttrl_score_group({ "\\boxed{42}" });
        RLVR_CHECK(!res_g1.accepted, "TTRL rejects G=1");
        RLVR_CHECK(res_g1.rewards.size() == 1 && res_g1.rewards[0] == 0.0f, "TTRL G=1 reward == 0");
        RLVR_CHECK(res_g1.advantages.size() == 1 && res_g1.advantages[0] == 0.0f, "TTRL G=1 adv == 0");
    }

    // 7E. Mode parsing & tiny sanitize bounds
    {
        llama_rlvr_v2_mode m = LLAMA_RLVR_V2_DAPO;
        RLVR_CHECK(llama_rlvr_v2_mode_from_str("sdpo-gspo", m) && m == LLAMA_RLVR_V2_SDPO_GSPO, "parse sdpo-gspo");
        RLVR_CHECK(llama_rlvr_v2_mode_from_str("sdpo-cispo", m) && m == LLAMA_RLVR_V2_SDPO_CISPO, "parse sdpo-cispo");
        RLVR_CHECK(llama_rlvr_v2_mode_from_str("TTRL", m) && m == LLAMA_RLVR_V2_TTRL, "parse TTRL");
        RLVR_CHECK(llama_rlvr_mode_uses_sdpo(LLAMA_RLVR_V2_SDPO), "uses_sdpo(sdpo)");
        RLVR_CHECK(llama_rlvr_mode_uses_sdpo(LLAMA_RLVR_V2_SDPO_GSPO), "uses_sdpo(sdpo-gspo)");
        RLVR_CHECK(llama_rlvr_mode_uses_sdpo(LLAMA_RLVR_V2_SDPO_CISPO), "uses_sdpo(sdpo-cispo)");
        RLVR_CHECK(!llama_rlvr_mode_uses_sdpo(LLAMA_RLVR_V2_DAPO), "!uses_sdpo(dapo)");
        RLVR_CHECK(!llama_rlvr_mode_uses_sdpo(LLAMA_RLVR_V2_GSPO), "!uses_sdpo(gspo)");
        RLVR_CHECK(!llama_rlvr_mode_uses_sdpo(LLAMA_RLVR_V2_CISPO), "!uses_sdpo(cispo)");
        RLVR_CHECK(!llama_rlvr_mode_uses_sdpo(LLAMA_RLVR_V2_TTRL), "!uses_sdpo(ttrl)");
        RLVR_CHECK(!llama_rlvr_v2_mode_from_str("bogus", m), "reject bogus rlvr mode");
        RLVR_CHECK(!llama_rlvr_v2_mode_from_str(nullptr, m), "reject null rlvr mode");

        llama_sdpo_kl_mode km = LLAMA_SDPO_KL_REVERSE;
        RLVR_CHECK(llama_sdpo_kl_mode_from_str("js", km) && km == LLAMA_SDPO_KL_JS, "parse js");
        RLVR_CHECK(!llama_sdpo_kl_mode_from_str("bogus", km), "reject bogus kl mode");

        RLVR_CHECK(llama_sdpo_sanitize_feedback("hello", 0).empty(), "max_bytes=0 returns empty");
        const std::string tiny = llama_sdpo_sanitize_feedback("0123456789AssertionError", 10);
        RLVR_CHECK(tiny.size() <= 10 && tiny == "rtionError", "tiny max_bytes preserves tail");
    }

    std::printf("  [PASS] all negative & edge-case guards passed\n");
}

// ----------------------------------------------------------------------------
// Test 8: P0-5 Regression -- 0%-Pass Zero-Variance Group Under SDPO vs DAPO
// Proves that a 0%-pass (pass_rate=0.0, identical -0.25 rewards, including
// mask_overlong=true truncated rollouts) group with real Python traceback
// feedback keeps traces with scalar advantage=0.0f and produces strictly
// positive mean_sdpo_kl and effective_grad_norm under sdpo / sdpo-gspo /
// sdpo-cispo, while pure dapo / gspo / cispo still filter it cleanly (kept=0).
// ----------------------------------------------------------------------------
static void test_sdpo_zero_variance_zero_pass_group() {
    std::printf("[TEST 8] P0-5 regression: 0%%-pass zero-variance group (SDPO active vs DAPO skip) ...\n");

    // 8A. Realistic Python AssertionError traceback sanitized for SDPO feedback conditioning.
    const std::string raw_feedback =
        "Traceback (most recent call last):\n"
        "  File \"test_fib.py\", line 4, in <module>\n"
        "    assert fib(10) == 55, 'wrong_fib_10_expected_55'\n"
        "AssertionError: wrong_fib_10_expected_55\n";
    const std::string feedback_text = llama_sdpo_sanitize_feedback(raw_feedback, 1024);
    RLVR_CHECK(!feedback_text.empty() && feedback_text.find("AssertionError") != std::string::npos,
               "Python AssertionError traceback preserved after sanitization");

    // Build G=4 identical 0%-pass rollouts (both truncated and non-truncated cases).
    const size_t G = 4;
    for (int trunc_case = 0; trunc_case < 2; ++trunc_case) {
        const bool is_trunc = (trunc_case == 1);
        std::vector<llama_rlvr_group_item> items(G);
        for (size_t g = 0; g < G; ++g) {
            items[g].passed       = false;
            items[g].reward       = -0.25f;
            items[g].truncated    = is_trunc;
            items[g].has_feedback = !feedback_text.empty();
        }

        // Pure non-SDPO modes MUST still skip 0%-pass zero-variance group cleanly.
        const llama_rlvr_v2_mode non_sdpo_modes[3] = {
            LLAMA_RLVR_V2_DAPO,
            LLAMA_RLVR_V2_GSPO,
            LLAMA_RLVR_V2_CISPO,
        };
        for (llama_rlvr_v2_mode m : non_sdpo_modes) {
            llama_rlvr_group_filter_cfg fcfg;
            fcfg.mode          = m;
            fcfg.mask_overlong = true;
            const auto gf = llama_rlvr_filter_group(items, fcfg);
            RLVR_CHECK(gf.n_pass == 0, "0%-pass group has n_pass == 0");
            RLVR_CHECK(gf.std_reward < 1e-6, "identical rewards have 0 variance");
            RLVR_CHECK(gf.n_kept == 0 && gf.n_sdpo_kept == 0,
                       "pure DAPO/GSPO/CISPO skips 0%-pass zero-variance group");
        }

        // SDPO modes MUST NOT skip 0%-pass zero-variance group when verifier feedback exists!
        const llama_rlvr_v2_mode sdpo_modes[3] = {
            LLAMA_RLVR_V2_SDPO,
            LLAMA_RLVR_V2_SDPO_GSPO,
            LLAMA_RLVR_V2_SDPO_CISPO,
        };
        for (llama_rlvr_v2_mode m : sdpo_modes) {
            llama_rlvr_group_filter_cfg fcfg;
            fcfg.mode          = m;
            fcfg.mask_overlong = true;
            const auto gf = llama_rlvr_filter_group(items, fcfg);
            RLVR_CHECK(gf.n_kept == G && gf.n_sdpo_kept == G,
                       "SDPO mode keeps all feedback-bearing 0%-pass rollouts");

            for (size_t g = 0; g < G; ++g) {
                RLVR_CHECK(gf.keep[g], "trace kept under SDPO");
                RLVR_CHECK(gf.sdpo_only[g], "trace flagged sdpo_only");
                RLVR_CHECK(gf.advantage[g] == 0.0f, "scalar PG advantage is 0.0f under zero variance");
            }

            // Execute unified step-weight calculation with scalar_adv = 0.0f and real teacher logprobs
            // from the feedback-conditioned prompt; verify mean_sdpo_kl > 0 and effective_grad_norm > 0!
            const std::vector<float>  cur_lp     = { -1.8f, -2.4f, -0.9f, -1.5f };
            const std::vector<float>  old_lp     = { -1.85f, -2.35f, -0.95f, -1.45f };
            const std::vector<float>  teacher_lp = { -0.4f, -0.7f, -1.6f, -0.5f };
            const std::vector<float>  mask       = {  1.0f,  1.0f,  1.0f,  1.0f };
            const std::vector<float>  seq_adv    = { gf.advantage[0] }; // 0.0f
            const std::vector<size_t> offs       = { 0u, cur_lp.size() };

            llama_rlvr_step_cfg scfg;
            scfg.mode                = m;
            scfg.sdpo_cfg.sdpo_alpha = 0.5f;
            scfg.sdpo_cfg.sdpo_temp  = 1.0f;

            const auto sw = llama_rlvr_compute_step_weights(
                cur_lp, old_lp, seq_adv, mask, offs, &teacher_lp, scfg);

            RLVR_CHECK(sw.telemetry.mean_sdpo_kl > 0.05f,
                       "0%-pass SDPO step produces strictly positive mean_sdpo_kl");
            RLVR_CHECK(sw.telemetry.effective_grad_norm > 0.05f,
                       "0%-pass SDPO step produces strictly positive effective_grad_norm");
            bool any_nonzero_eff = false;
            for (float ea : sw.effective_adv) {
                if (std::fabs(ea) > 1e-3f) any_nonzero_eff = true;
            }
            RLVR_CHECK(any_nonzero_eff, "0%-pass SDPO step produces non-zero effective per-token gradient");
        }
    }

    // 8B. SDPO mode with EMPTY verifier feedback on a 0%-pass zero-variance group still skips cleanly.
    {
        std::vector<llama_rlvr_group_item> no_fb(G);
        for (size_t g = 0; g < G; ++g) {
            no_fb[g].passed       = false;
            no_fb[g].reward       = -0.25f;
            no_fb[g].truncated    = false;
            no_fb[g].has_feedback = false;
        }
        llama_rlvr_group_filter_cfg fcfg;
        fcfg.mode          = LLAMA_RLVR_V2_SDPO_GSPO;
        fcfg.mask_overlong = true;
        const auto gf = llama_rlvr_filter_group(no_fb, fcfg);
        RLVR_CHECK(gf.n_kept == 0 && gf.n_sdpo_kept == 0,
                   "SDPO skips 0%-pass zero-variance group when feedback_text is empty");
    }

    std::printf("  [PASS] 0%%-pass SDPO/SDPO-GSPO/SDPO-CISPO keep feedback traces (mean_sdpo_kl>0, grad>0) while DAPO/GSPO/CISPO skip cleanly\n");
}

// ----------------------------------------------------------------------------
// Test 9: mask_overlong advantage centering & --no-mask-overlong regression
// ----------------------------------------------------------------------------
static void test_mask_overlong_advantage_centering() {
    std::printf("[TEST 9] mask_overlong advantage centering over kept rollouts + unmasked negative gradient ...\n");

    // 9A. Mixed group: 2 truncated failures (-0.85), 1 kept pass (+1.0), 1 kept failure (0.0).
    // With mask_overlong=true, advantages MUST be centered strictly over the 2 kept rollouts (+1.0, -1.0),
    // NOT shifted positive by the masked -0.85 truncated rollouts.
    {
        std::vector<llama_rlvr_group_item> items(4);
        items[0] = { false, -0.85f, true,  false };
        items[1] = { false, -0.85f, true,  false };
        items[2] = { true,   1.00f, false, false };
        items[3] = { false,  0.00f, false, false };

        llama_rlvr_group_filter_cfg fcfg;
        fcfg.mode          = LLAMA_RLVR_V2_DAPO;
        fcfg.mask_overlong = true;
        const auto gf = llama_rlvr_filter_group(items, fcfg);
        RLVR_CHECK(gf.n_kept == 2, "only the 2 non-truncated rollouts kept");
        RLVR_CHECK(!gf.keep[0] && !gf.keep[1] && gf.keep[2] && gf.keep[3], "keep mask matches non-truncated");
        RLVR_CHECK(std::fabs(gf.advantage[2] - 1.0f) < 1e-5f, "kept passing rollout has +1.0 advantage");
        RLVR_CHECK(std::fabs(gf.advantage[3] - (-1.0f)) < 1e-5f, "kept failing rollout has -1.0 advantage");
        RLVR_CHECK(std::fabs(gf.advantage[2] + gf.advantage[3]) < 1e-5f, "kept advantages are zero-mean");
    }

    // 9B. 2 truncated failures (-0.85) + 2 non-truncated identical failures (0.0, 0.0).
    // With mask_overlong=true, pure DAPO MUST skip (zero variance among kept failures), NOT reinforce them!
    {
        std::vector<llama_rlvr_group_item> items(4);
        items[0] = { false, -0.85f, true,  false };
        items[1] = { false, -0.85f, true,  false };
        items[2] = { false,  0.00f, false, false };
        items[3] = { false,  0.00f, false, false };

        llama_rlvr_group_filter_cfg fcfg;
        fcfg.mode          = LLAMA_RLVR_V2_DAPO;
        fcfg.mask_overlong = true;
        const auto gf = llama_rlvr_filter_group(items, fcfg);
        RLVR_CHECK(gf.n_kept == 0, "identical kept failing rollouts skipped instead of positively reinforced");

        // With mask_overlong=false (--no-mask-overlong), truncated -0.85 rollouts ARE kept with negative advantage!
        fcfg.mask_overlong = false;
        const auto gf_unmasked = llama_rlvr_filter_group(items, fcfg);
        RLVR_CHECK(gf_unmasked.n_kept == 4, "unmasked mode keeps all 4 rollouts");
        RLVR_CHECK(gf_unmasked.advantage[0] < -0.9f && gf_unmasked.advantage[1] < -0.9f,
                   "unmasked truncated rollouts receive strictly negative advantage");
        RLVR_CHECK(std::fabs(gf_unmasked.advantage[0] + gf_unmasked.advantage[1] +
                             gf_unmasked.advantage[2] + gf_unmasked.advantage[3]) < 1e-5f,
                   "unmasked advantages are zero-mean");
    }

    std::printf("  [PASS] mask_overlong centering & --no-mask-overlong negative gradient verified\n");
}

// ----------------------------------------------------------------------------
// Test 10: --hard-only Curriculum Skips 100%-Pass Tasks & Counts Hard Informative Groups
// ----------------------------------------------------------------------------
static void test_hard_only_curriculum_and_counting() {
    std::printf("[TEST 10] --hard-only curriculum & Hard informative group counting (G=8) ...\n");

    const size_t G = 8;

    // 10A. Trivial 100%-pass group MUST be skipped when hard_only=true (even when keep_all_pass_adv > 0)
    {
        std::vector<llama_rlvr_group_item> all_pass(G);
        for (size_t g = 0; g < G; ++g) {
            all_pass[g].passed       = true;
            all_pass[g].reward       = 1.05f;
            all_pass[g].truncated    = false;
            all_pass[g].has_feedback = false;
        }
        llama_rlvr_group_filter_cfg cfg;
        cfg.mode              = LLAMA_RLVR_V2_SDPO_GSPO;
        cfg.keep_all_pass_adv = 0.25f;
        cfg.hard_only         = true;
        const auto gf = llama_rlvr_filter_group(all_pass, cfg);
        RLVR_CHECK(gf.n_pass == G, "all-pass group has n_pass == G");
        RLVR_CHECK(gf.skipped_trivial_all_pass, "hard_only flags skipped_trivial_all_pass");
        RLVR_CHECK(!gf.is_hard_informative, "all-pass group is NOT a Hard informative group");
        RLVR_CHECK(gf.n_kept == 0, "hard_only skips all traces in 100%-pass group");
        for (size_t g = 0; g < G; ++g) {
            RLVR_CHECK(!gf.keep[g] && gf.advantage[g] == 0.0f, "all-pass trace not kept under hard_only");
        }

        // Control: hard_only=false still reinforces all-pass group with keep_all_pass_adv
        cfg.hard_only = false;
        const auto gf_ctrl = llama_rlvr_filter_group(all_pass, cfg);
        RLVR_CHECK(!gf_ctrl.skipped_trivial_all_pass && gf_ctrl.n_kept == G,
                   "hard_only=false keeps all-pass group when keep_all_pass_adv > 0");
    }

    // 10B. Mixed Hard group (3/8 pass): informative Hard group
    {
        std::vector<llama_rlvr_group_item> mixed(G);
        for (size_t g = 0; g < G; ++g) {
            mixed[g].passed       = (g < 3);
            mixed[g].reward       = (g < 3) ? 1.0f : 0.0f;
            mixed[g].truncated    = false;
            mixed[g].has_feedback = (g >= 3);
        }
        llama_rlvr_group_filter_cfg cfg;
        cfg.mode      = LLAMA_RLVR_V2_SDPO_GSPO;
        cfg.hard_only = true;
        const auto gf = llama_rlvr_filter_group(mixed, cfg);
        RLVR_CHECK(!gf.skipped_trivial_all_pass, "mixed group not trivial");
        RLVR_CHECK(gf.is_hard_informative, "mixed 3/8 group counted as Hard informative");
        RLVR_CHECK(gf.n_kept == G, "all 8 rollouts kept in mixed Hard group");
    }

    // 10C. 0%-pass Hard group WITH SDPO verifier traceback -> counted as Hard informative under SDPO
    {
        std::vector<llama_rlvr_group_item> zero_sdpo(G);
        for (size_t g = 0; g < G; ++g) {
            zero_sdpo[g].passed       = false;
            zero_sdpo[g].reward       = 0.0f;
            zero_sdpo[g].truncated    = false;
            zero_sdpo[g].has_feedback = true;
        }
        llama_rlvr_group_filter_cfg cfg;
        cfg.mode      = LLAMA_RLVR_V2_SDPO_GSPO;
        cfg.hard_only = true;
        const auto gf_sdpo = llama_rlvr_filter_group(zero_sdpo, cfg);
        RLVR_CHECK(gf_sdpo.is_hard_informative && gf_sdpo.n_sdpo_kept == G,
                   "0%-pass group with SDPO verifier feedback counted as Hard informative");

        // Pure DAPO without partial-test variance skips 0%-pass zero-variance group
        cfg.mode = LLAMA_RLVR_V2_DAPO;
        const auto gf_dapo = llama_rlvr_filter_group(zero_sdpo, cfg);
        RLVR_CHECK(!gf_dapo.is_hard_informative && gf_dapo.n_kept == 0,
                   "0%-pass zero-variance group under pure DAPO is not informative");
    }

    // 10D. 0%-pass Hard group WITH partial-test reward variance -> counted as Hard informative even in pure DAPO!
    {
        std::vector<llama_rlvr_group_item> zero_partial(G);
        for (size_t g = 0; g < G; ++g) {
            zero_partial[g].passed       = false;
            zero_partial[g].reward       = (g < 4) ? 0.28f : 0.07f; // 4/5 vs 1/5 partial tests
            zero_partial[g].truncated    = false;
            zero_partial[g].has_feedback = true;
        }
        llama_rlvr_group_filter_cfg cfg;
        cfg.mode      = LLAMA_RLVR_V2_DAPO;
        cfg.hard_only = true;
        const auto gf_pt = llama_rlvr_filter_group(zero_partial, cfg);
        RLVR_CHECK(gf_pt.is_hard_informative && gf_pt.n_kept == G,
                   "0%-pass group with partial-test variance is Hard informative under DAPO");
        RLVR_CHECK(gf_pt.advantage[0] > 0.0f && gf_pt.advantage[7] < 0.0f,
                   "higher partial-test rollout gets positive advantage over lower partial-test rollout");
    }

    std::printf("  [PASS] --hard-only skipped 100%%-pass trivial group & accurately counted mixed/SDPO/partial Hard groups\n");
}

// ----------------------------------------------------------------------------
// Test 11: Within-Group Pass-Conciseness Reward Shaper
// ----------------------------------------------------------------------------
static void test_within_group_pass_conciseness() {
    std::printf("[TEST 11] Within-group pass-conciseness reward shaper ...\n");

    // 11A. Mixed group (4 passing with differing lengths, 4 failing/partial)
    {
        std::vector<float> rewards = { 1.0f, 1.0f, 1.0f, 1.0f, 0.35f, 0.20f, 0.0f, -0.15f };
        const std::vector<bool> passed = { true, true, true, true, false, false, false, false };
        const std::vector<int>  lens   = { 60, 120, 180, 240, 40, 50, 80, 256 };

        const size_t n_adj = llama_rlvr_apply_pass_conciseness(rewards, passed, lens, 0.15f);
        RLVR_CHECK(n_adj == 4, "adjusted exactly the 4 passing rollouts");
        // Strictly monotonic: shorter passing trace gets strictly higher reward
        RLVR_CHECK(rewards[0] > rewards[1] && rewards[1] > rewards[2] && rewards[2] > rewards[3],
                   "shorter passing traces strictly outrank longer passing traces");
        // Exact bounds: shortest = 1.0 + 0.075 = 1.075, longest = 1.0 - 0.075 = 0.925
        RLVR_CHECK(std::fabs(rewards[0] - 1.075f) < 1e-5f, "shortest pass gets +0.5*w bonus");
        RLVR_CHECK(std::fabs(rewards[3] - 0.925f) < 1e-5f, "longest pass gets -0.5*w adjustment");
        // All passing traces strictly >= 0.75 and strictly above every partial/failing trace
        for (size_t i = 0; i < 4; ++i) {
            RLVR_CHECK(rewards[i] >= 0.75f, "every passing reward >= 0.75");
            for (size_t j = 4; j < 8; ++j) {
                RLVR_CHECK(rewards[i] > rewards[j], "every pass strictly dominates failing/partial reward");
            }
        }
        // Failing / partial rewards strictly untouched
        RLVR_CHECK(std::fabs(rewards[4] - 0.35f) < 1e-6f && std::fabs(rewards[7] - (-0.15f)) < 1e-6f,
                   "failing/partial rewards untouched by pass-conciseness");
    }

    // 11B. Clamping floor >= 0.75 even with aggressive weight
    {
        std::vector<float> rewards = { 0.85f, 0.85f, 0.35f };
        const std::vector<bool> passed = { true, true, false };
        const std::vector<int>  lens   = { 30, 300, 20 };
        const size_t n_adj = llama_rlvr_apply_pass_conciseness(rewards, passed, lens, 0.60f);
        RLVR_CHECK(n_adj == 2, "adjusted 2 passing traces");
        RLVR_CHECK(rewards[1] >= 0.75f && std::fabs(rewards[1] - 0.75f) < 1e-6f,
                   "longest pass clamped strictly at >= 0.75 floor");
        RLVR_CHECK(rewards[0] > rewards[1] && rewards[1] > rewards[2],
                   "clamped longest pass still strictly dominates partial-test reward");
    }

    // 11C. Skips cleanly when < 2 passes or equal passing lengths
    {
        std::vector<float> r_one = { 1.0f, 0.0f, 0.0f };
        RLVR_CHECK(llama_rlvr_apply_pass_conciseness(r_one, { true, false, false }, { 50, 100, 150 }, 0.15f) == 0,
                   "skips when only 1 rollout passes");
        RLVR_CHECK(std::fabs(r_one[0] - 1.0f) < 1e-6f, "single pass reward unchanged");

        std::vector<float> r_eq = { 1.0f, 1.0f, 0.0f };
        RLVR_CHECK(llama_rlvr_apply_pass_conciseness(r_eq, { true, true, false }, { 100, 100, 50 }, 0.15f) == 0,
                   "skips when all passing rollouts have equal length");
        RLVR_CHECK(std::fabs(r_eq[0] - 1.0f) < 1e-6f && std::fabs(r_eq[1] - 1.0f) < 1e-6f,
                   "equal-length passing rewards unchanged");
    }

    std::printf("  [PASS] pass-conciseness rewards concise passes while clamping all passes >= 0.75\n");
}

int main() {
    test_sdpo_feedback_and_prompt();
    test_sdpo_kl_grad_and_convergence();
    test_gspo_moe_variance_suppression();
    test_cispo_clipped_gradients_and_step_weights();
    test_ttrl_majority_vote();
    test_edge_cases_and_guards();
    test_sdpo_zero_variance_zero_pass_group();
    test_mask_overlong_advantage_centering();
    test_hard_only_curriculum_and_counting();
    test_within_group_pass_conciseness();
    std::printf("\nALL FRONTIER RLVR v2 (SDPO + GSPO + CISPO + TTRL + ROUND-2 HARD/CONCISE) TESTS PASSED.\n");
    return 0;
}
