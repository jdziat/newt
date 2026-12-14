// Unit & integration tests for Swing 7: Hardware-Native Cross-Precision Speculative Escalation
//   1. Exact greedy equivalence: 1-bit noisy draft vs exact high-precision verifier over 64 tokens
//      (both linear chain and branching tree) — 100% bit-identical to standalone verifier decode,
//      exact KV commit/rollback parity, valid causal ancestor mask, multi-token acceptance.
//   2. Lossless stochastic distribution recovery (temperature = 0.8, 50,000 trials):
//      TV distance < 0.01 against exact verifier softmax under severely quantized 1-bit draft
//      for BOTH EAGLE-3 deterministic-tree mode and SpecInfer i.i.d. residual mode.
//   3. Branching tree drafting (beam width 2, depth 3) vs linear chain on uncertain positions:
//      strictly higher mean accepted tokens per verify pass and fewer verify calls with identical output.
//   4. Adaptive draft-depth controller (AIMD / EWMA + latency ratio alpha) & exact divergence_events
//      accounting (live Silver Bullet / OPDVR data collector).

#include "llama-spec-escalate.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL %s:%d (%s): ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__); \
            fprintf(stderr, "\n"); \
            g_failures++; \
        } \
    } while (0)

// Deterministic 64-bit mixer for synthetic context-dependent logits.
static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t hash_prefix(const std::vector<int32_t> & prefix) {
    uint64_t h = 0x123456789abcdef0ULL ^ (uint64_t) prefix.size();
    const size_t start = (prefix.size() > 6) ? (prefix.size() - 6) : 0;
    for (size_t i = start; i < prefix.size(); ++i) {
        h = splitmix64(h ^ ((uint64_t) (uint32_t) prefix[i] + 0x9e3779b9ULL * (i + 1)));
    }
    return h;
}

static int32_t argmax_vec(const std::vector<float> & logits) {
    int32_t best = 0;
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[(size_t) best]) {
            best = (int32_t) i;
        }
    }
    return best;
}

static std::vector<float> build_verifier_logits(const std::vector<int32_t> & prefix, int32_t n_vocab) {
    const uint64_t h = hash_prefix(prefix);
    std::vector<float> logits((size_t) n_vocab, 0.0f);
    for (int32_t v = 0; v < n_vocab; ++v) {
        const uint64_t hv = splitmix64(h ^ ((uint64_t) v * 0x517cc1b727220a95ULL));
        const float u = (float) (hv & 0xFFFFULL) / 65535.0f; // [0, 1]
        logits[(size_t) v] = -1.5f + 2.5f * u;
    }
    const int32_t top1 = (int32_t) (h % (uint64_t) n_vocab);
    const int32_t top2 = (top1 + 1 + (int32_t) ((h >> 8) % (uint64_t) (n_vocab - 1))) % n_vocab;
    logits[(size_t) top1] = 4.2f;
    logits[(size_t) top2] = 2.6f;
    return logits;
}

// Simulate an ultra-compressed 1-bit quantized draft model:
// preserves verifier argmax on most positions, but injects quantization noise and swaps top-1
// on ~20% of positions (`pos % 5 == 3`).
static std::vector<float> build_noisy_1bit_draft_logits(const std::vector<int32_t> & prefix, int32_t n_vocab) {
    std::vector<float> v = build_verifier_logits(prefix, n_vocab);
    const int32_t v_top1 = argmax_vec(v);

    // Harsh 1-bit sign-style quantization with small jitter
    const uint64_t h = hash_prefix(prefix);
    std::vector<float> d((size_t) n_vocab, 0.0f);
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float q = (v[(size_t) i] >= 0.5f) ? 1.0f : -1.0f;
        const float j = 0.15f * ((float) ((splitmix64(h + (uint64_t) i) & 0xFFULL)) / 255.0f);
        d[(size_t) i] = q + j;
    }

    const int32_t pos = (int32_t) prefix.size();
    const int32_t alt = (v_top1 + 1 + (int32_t) ((h >> 16) % (uint64_t) (n_vocab - 1))) % n_vocab;
    if (pos % 7 == 3) {
        // 1-bit quantization flips top-1 to `alt`, demoting true `v_top1` to runner-up.
        d[(size_t) alt]    = 3.0f;
        d[(size_t) v_top1] = 2.2f;
    } else {
        d[(size_t) v_top1] = 3.1f;
        d[(size_t) alt]    = 1.8f;
    }
    return d;
}

// ---------------------------------------------------------------------------------------------------------------------
// Test 1: Exact Greedy Equivalence (64 tokens, 1-bit noisy draft vs high-precision verifier)
// ---------------------------------------------------------------------------------------------------------------------

static void test_exact_greedy_equivalence() {
    printf("[1] Testing exact greedy equivalence (64 tokens, 1-bit noisy draft vs exact verifier)...\n");

    constexpr int32_t V          = 32;
    constexpr int32_t N_GEN      = 64;
    const std::vector<int32_t> prompt = { 3, 11, 19, 27 };
    const std::vector<int32_t> init_kv(prompt.begin(), prompt.end() - 1);
    const int32_t init_anchor = prompt.back();

    // 1. Standalone high-precision verifier decode (ground truth)
    std::vector<int32_t> ref_kv = init_kv;
    std::vector<int32_t> ref_tokens;
    ref_tokens.reserve((size_t) N_GEN);
    int32_t cur_tok = init_anchor;
    for (int32_t t = 0; t < N_GEN; ++t) {
        ref_kv.push_back(cur_tok);
        const auto logits = build_verifier_logits(ref_kv, V);
        const int32_t next_tok = argmax_vec(logits);
        ref_tokens.push_back(next_tok);
        cur_tok = next_tok;
    }

    // Helper to run speculative escalation and verify bit-identical output + KV parity
    auto run_greedy_check = [&](int32_t beam_width, int32_t depth, int32_t max_nodes, const char * label) {
        std::vector<int32_t> draft_kv    = init_kv;
        std::vector<int32_t> verifier_kv = init_kv;
        bool mask_ok = true;

        llama_spec_escalate_config cfg;
        cfg.n_vocab             = V;
        cfg.beam_width          = beam_width;
        cfg.max_tree_nodes      = max_nodes;
        cfg.temperature         = 0.0f;
        cfg.depth_cfg.k_min     = 1;
        cfg.depth_cfg.k_max     = 8;
        cfg.depth_cfg.k_init    = depth;
        cfg.depth_cfg.enabled   = false;
        cfg.depth_cfg.latency_ratio_alpha = 10.0;

        llama_spec_escalate_callbacks cbs;
        cbs.draft_step_fn = [&](const llama_spec_tree & tree,
                                int32_t                      node_idx,
                                int32_t                      n_past,
                                std::vector<float> &         out_logits) -> bool {
            if ((int32_t) draft_kv.size() != n_past) {
                return false;
            }
            std::vector<int32_t> seq = draft_kv;
            for (int32_t p : tree.path_to_node(node_idx)) {
                seq.push_back(tree.token_ids[(size_t) p]);
            }
            out_logits = build_noisy_1bit_draft_logits(seq, V);
            return true;
        };

        cbs.verify_batch_fn = [&](const llama_spec_tree & tree,
                                  const std::vector<float> &   mask_f32,
                                  int32_t                      n_past,
                                  std::vector<float> &         out_logits) -> bool {
            if ((int32_t) verifier_kv.size() != n_past) {
                return false;
            }
            const int32_t N    = tree.n_nodes();
            const int32_t n_kv = n_past + N;
            if ((int32_t) mask_f32.size() != N * n_kv) {
                mask_ok = false;
                return false;
            }
            for (int32_t i = 0; i < N; ++i) {
                for (int32_t j = 0; j < N; ++j) {
                    const float mv = mask_f32[(size_t) i * (size_t) n_kv + (size_t) (n_past + j)];
                    const bool anc = tree.is_ancestor(j, i);
                    if (anc && mv != 0.0f) {
                        mask_ok = false;
                    }
                    if (!anc && !(std::isinf(mv) && mv < 0.0f)) {
                        mask_ok = false;
                    }
                }
            }

            out_logits.resize((size_t) N * (size_t) V);
            for (int32_t u = 0; u < N; ++u) {
                std::vector<int32_t> seq = verifier_kv;
                for (int32_t p : tree.path_to_node(u)) {
                    seq.push_back(tree.token_ids[(size_t) p]);
                }
                const auto row = build_verifier_logits(seq, V);
                std::copy(row.begin(), row.end(), out_logits.begin() + static_cast<std::ptrdiff_t>((size_t) u * (size_t) V));
            }
            return true;
        };

        cbs.commit_nodes_fn = [&](const llama_spec_tree & tree,
                                  const std::vector<int32_t> & accepted_nodes,
                                  const std::vector<int32_t> & /*accepted_tokens*/,
                                  int32_t                      n_past) -> bool {
            if ((int32_t) verifier_kv.size() != n_past || (int32_t) draft_kv.size() != n_past) {
                return false;
            }
            for (int32_t u : accepted_nodes) {
                const int32_t tok = tree.token_ids[(size_t) u];
                verifier_kv.push_back(tok);
                draft_kv.push_back(tok);
            }
            return true;
        };

        llama_spec_escalate_engine engine(cfg, cbs);
        engine.reset((int32_t) init_kv.size());

        std::vector<int32_t> spec_tokens;
        const bool ok = engine.generate(init_anchor, N_GEN, spec_tokens);
        CHECK(ok, "%s: generate() failed", label);
        CHECK(mask_ok, "%s: causal ancestor attention mask validation failed", label);
        CHECK(spec_tokens.size() == ref_tokens.size(), "%s: expected %zu tokens, got %zu",
              label, ref_tokens.size(), spec_tokens.size());
        CHECK(spec_tokens == ref_tokens, "%s: speculative tokens diverged from exact greedy verifier", label);
        CHECK(verifier_kv == ref_kv, "%s: committed verifier KV cache diverged from standalone verifier", label);
        CHECK(draft_kv == ref_kv, "%s: committed draft KV cache diverged from standalone verifier", label);

        const auto & st = engine.stats();
        CHECK(st.total_tokens == (uint64_t) N_GEN, "%s: stats.total_tokens mismatch (%llu)",
              label, (unsigned long long) st.total_tokens);
        CHECK(st.verify_calls < (uint64_t) N_GEN, "%s: expected multi-token verify calls < %d, got %llu",
              label, N_GEN, (unsigned long long) st.verify_calls);
        CHECK(st.mean_accepted_per_verify > 2.0, "%s: expected mean_accepted_per_verify > 2.0, got %.3f",
              label, st.mean_accepted_per_verify);
        CHECK(st.effective_speedup_est > 1.0, "%s: expected effective_speedup_est > 1.0, got %.3f",
              label, st.effective_speedup_est);
        CHECK(st.divergence_events > 0, "%s: expected noisy 1-bit draft to trigger >0 divergence events", label);

        printf("    %s: %llu tokens in %llu verify calls (mean=%.2f tok/verify, acc=%.3f, div=%llu, speedup=%.2fx)\n",
               label,
               (unsigned long long) st.total_tokens,
               (unsigned long long) st.verify_calls,
               st.mean_accepted_per_verify,
               st.acceptance_rate,
               (unsigned long long) st.divergence_events,
               st.effective_speedup_est);
    };

    run_greedy_check(/*beam=*/1, /*depth=*/4, /*max_nodes=*/16, "linear-K4");
    run_greedy_check(/*beam=*/2, /*depth=*/3, /*max_nodes=*/16, "tree-W2D3");
}

// ---------------------------------------------------------------------------------------------------------------------
// Test 2: Lossless Stochastic Distribution Recovery (temperature = 0.8, 50,000 trials, TV < 0.01)
// ---------------------------------------------------------------------------------------------------------------------

static void test_lossless_stochastic_recovery() {
    printf("[2] Testing lossless stochastic distribution recovery (T=0.8, 50,000 trials, TV < 0.01)...\n");

    constexpr int32_t V        = 12;
    constexpr float   TEMP     = 0.8f;
    constexpr int32_t N_TRIALS = 50000;

    // Exact verifier logits (non-uniform distribution across all 12 tokens)
    const std::vector<float> ver_logits = {
        2.3f, 1.85f, 1.45f, 1.10f, 0.75f, 0.45f,
        0.15f, -0.15f, -0.45f, -0.80f, -1.20f, -1.75f
    };

    // Severely quantized & misaligned 1-bit draft logits (values strictly in {-1.0f, +1.0f},
    // heavily favoring the verifier's tail tokens instead of its head tokens!).
    const std::vector<float> draft_logits_1bit = {
        -1.0f, -1.0f,  1.0f, -1.0f,  1.0f, -1.0f,
         1.0f,  1.0f, -1.0f,  1.0f,  1.0f,  1.0f
    };

    std::vector<double> p_exact;
    std::vector<double> q_draft;
    llama_spec_detail::compute_softmax_f64(ver_logits.data(), V, TEMP, p_exact);
    llama_spec_detail::compute_softmax_f64(draft_logits_1bit.data(), V, TEMP, q_draft);

    double tv_draft_vs_exact = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        tv_draft_vs_exact += 0.5 * std::abs(q_draft[(size_t) v] - p_exact[(size_t) v]);
    }
    CHECK(tv_draft_vs_exact > 0.25, "test setup sanity: 1-bit draft must be severely perturbed (TV=%.4f)",
          tv_draft_vs_exact);

    auto run_stochastic_mode = [&](llama_spec_verify_mode mode, int32_t beam_width, uint64_t seed, const char * label) {
        llama_spec_escalate_config cfg;
        cfg.n_vocab             = V;
        cfg.beam_width          = beam_width;
        cfg.max_tree_nodes      = 16;
        cfg.temperature         = TEMP;
        cfg.draft_temperature   = TEMP;
        cfg.seed                = seed;
        cfg.verify_mode         = mode;
        cfg.depth_cfg.k_min     = 2;
        cfg.depth_cfg.k_max     = 2;
        cfg.depth_cfg.k_init    = 2;
        cfg.depth_cfg.enabled   = false;

        llama_spec_escalate_callbacks cbs;
        cbs.draft_step_fn = [&](const llama_spec_tree & /*tree*/,
                                int32_t                      /*node_idx*/,
                                int32_t                      /*n_past*/,
                                std::vector<float> &         out_logits) -> bool {
            out_logits = draft_logits_1bit;
            return true;
        };
        cbs.verify_batch_fn = [&](const llama_spec_tree & tree,
                                  const std::vector<float> &   /*mask_f32*/,
                                  int32_t                      /*n_past*/,
                                  std::vector<float> &         out_logits) -> bool {
            const int32_t N = tree.n_nodes();
            out_logits.resize((size_t) N * (size_t) V);
            for (int32_t u = 0; u < N; ++u) {
                std::copy(ver_logits.begin(), ver_logits.end(),
                          out_logits.begin() + static_cast<std::ptrdiff_t>((size_t) u * (size_t) V));
            }
            return true;
        };

        llama_spec_escalate_engine engine(cfg, cbs);
        std::vector<uint64_t> counts((size_t) V, 0);

        for (int32_t t = 0; t < N_TRIALS; ++t) {
            // Keep KV position at 0 so attention mask stays tiny across 50,000 independent trials
            // while continuously advancing the engine's RNG stream.
            engine.set_n_past(0);
            const auto r = engine.step(/*anchor_token=*/0);
            if (!r.ok || r.verify.accepted_tokens.empty()) {
                CHECK(false, "%s: step failed at trial %d", label, t);
                return;
            }
            const int32_t tok = r.verify.accepted_tokens[0];
            if (tok >= 0 && tok < V) {
                counts[(size_t) tok]++;
            }
        }

        double tv = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            const double emp = (double) counts[(size_t) v] / (double) N_TRIALS;
            tv += 0.5 * std::abs(emp - p_exact[(size_t) v]);
        }

        printf("    %s: draft TV=%.4f -> verified TV=%.5f (< 0.01 required)\n",
               label, tv_draft_vs_exact, tv);
        CHECK(tv < 0.01, "%s: TV distance %.5f >= 0.01 (lossless distribution recovery violated)", label, tv);
    };

    run_stochastic_mode(LLAMA_SPEC_VERIFY_EXACT_TREE,   /*beam=*/3, /*seed=*/202601ULL, "EAGLE3-exact-tree");
    run_stochastic_mode(LLAMA_SPEC_VERIFY_RESIDUAL_IID, /*beam=*/1, /*seed=*/202602ULL, "SpecInfer-residual-iid");
}

// ---------------------------------------------------------------------------------------------------------------------
// Test 3: Branching Tree Drafting (beam width 2, depth 3) vs Linear Chain on Uncertain Positions
// ---------------------------------------------------------------------------------------------------------------------

static void test_branching_tree_vs_linear_chain() {
    printf("[3] Testing branching tree drafting (beam=2, depth=3) vs linear chain on uncertain positions...\n");

    constexpr int32_t V     = 24;
    constexpr int32_t N_GEN = 128;

    // Uncertain-position oracle:
    //   - 50% of positions (pos % 10 in {0,2,4,6,8}): 1-bit draft top-1 == verifier top-1
    //   - 40% of positions (pos % 10 in {1,3,5,7}):   1-bit draft swapped top-1 and top-2 (so verifier top-1 is draft top-2!)
    //   - 10% of positions (pos % 10 == 9):           1-bit draft missed completely (outside top-2)
    auto oracle_tokens = [&](const std::vector<int32_t> & prefix, int32_t & ver_best, int32_t & d_first, int32_t & d_second) {
        const uint64_t h = hash_prefix(prefix);
        const int32_t a  = (int32_t) (h % (uint64_t) V);
        const int32_t b  = (a + 1 + (int32_t) ((h >> 8)  % (uint64_t) (V - 1))) % V;
        int32_t       c  = (b + 1 + (int32_t) ((h >> 16) % (uint64_t) (V - 1))) % V;
        while (c == a || c == b) {
            c = (c + 1) % V;
        }
        const int32_t m  = (int32_t) (prefix.size() % 10);
        ver_best = a;
        if (m % 2 == 0) {
            d_first  = a;
            d_second = b;
        } else if (m != 9) {
            d_first  = b;
            d_second = a; // rescued by beam width 2!
        } else {
            d_first  = b;
            d_second = c;
        }
    };

    auto run_config = [&](int32_t beam_width, std::vector<int32_t> & out_tokens) -> llama_spec_escalate_stats {
        std::vector<int32_t> kv = { 1, 2, 3 };
        const int32_t anchor    = 4;

        llama_spec_escalate_config cfg;
        cfg.n_vocab             = V;
        cfg.beam_width          = beam_width;
        cfg.max_tree_nodes      = 16; // full binary tree of depth 3 has 1+2+4+8 = 15 nodes
        cfg.temperature         = 0.0f;
        cfg.depth_cfg.k_min     = 3;
        cfg.depth_cfg.k_max     = 3;
        cfg.depth_cfg.k_init    = 3;
        cfg.depth_cfg.enabled   = false;
        cfg.depth_cfg.latency_ratio_alpha = 16.0;

        llama_spec_escalate_callbacks cbs;
        cbs.draft_step_fn = [&](const llama_spec_tree & tree,
                                int32_t                      node_idx,
                                int32_t                      /*n_past*/,
                                std::vector<float> &         out_logits) -> bool {
            std::vector<int32_t> seq = kv;
            for (int32_t p : tree.path_to_node(node_idx)) {
                seq.push_back(tree.token_ids[(size_t) p]);
            }
            int32_t vb = 0, d1 = 0, d2 = 0;
            oracle_tokens(seq, vb, d1, d2);
            out_logits.assign((size_t) V, -2.0f);
            out_logits[(size_t) d1] = 2.4f;
            out_logits[(size_t) d2] = 2.1f;
            return true;
        };

        cbs.verify_batch_fn = [&](const llama_spec_tree & tree,
                                  const std::vector<float> &   /*mask_f32*/,
                                  int32_t                      /*n_past*/,
                                  std::vector<float> &         out_logits) -> bool {
            const int32_t N = tree.n_nodes();
            out_logits.assign((size_t) N * (size_t) V, -2.0f);
            for (int32_t u = 0; u < N; ++u) {
                std::vector<int32_t> seq = kv;
                for (int32_t p : tree.path_to_node(u)) {
                    seq.push_back(tree.token_ids[(size_t) p]);
                }
                int32_t vb = 0, d1 = 0, d2 = 0;
                oracle_tokens(seq, vb, d1, d2);
                out_logits[(size_t) u * (size_t) V + (size_t) vb] = 4.0f;
            }
            return true;
        };

        cbs.commit_nodes_fn = [&](const llama_spec_tree & tree,
                                  const std::vector<int32_t> & accepted_nodes,
                                  const std::vector<int32_t> & /*accepted_tokens*/,
                                  int32_t                      /*n_past*/) -> bool {
            for (int32_t u : accepted_nodes) {
                kv.push_back(tree.token_ids[(size_t) u]);
            }
            return true;
        };

        llama_spec_escalate_engine engine(cfg, cbs);
        engine.reset((int32_t) kv.size());
        const bool ok = engine.generate(anchor, N_GEN, out_tokens);
        CHECK(ok, "generate() failed for beam_width=%d", beam_width);
        return engine.stats();
    };

    std::vector<int32_t> tok_linear;
    std::vector<int32_t> tok_tree;
    const auto st_linear = run_config(/*beam_width=*/1, tok_linear);
    const auto st_tree   = run_config(/*beam_width=*/2, tok_tree);

    printf("    linear (W=1,D=3): mean=%.3f tok/verify (%llu verify calls)\n",
           st_linear.mean_accepted_per_verify, (unsigned long long) st_linear.verify_calls);
    printf("    tree   (W=2,D=3): mean=%.3f tok/verify (%llu verify calls, tree_rescued=%llu)\n",
           st_tree.mean_accepted_per_verify,
           (unsigned long long) st_tree.verify_calls,
           (unsigned long long) st_tree.tree_rescued_divergences);

    CHECK(tok_linear.size() == (size_t) N_GEN && tok_tree == tok_linear,
          "branching tree and linear chain must generate bit-identical greedy sequences");
    CHECK(st_tree.mean_accepted_per_verify > st_linear.mean_accepted_per_verify + 0.5,
          "expected branching tree mean_accepted_per_verify (%.3f) strictly higher than linear chain (%.3f)",
          st_tree.mean_accepted_per_verify, st_linear.mean_accepted_per_verify);
    CHECK(st_tree.verify_calls < st_linear.verify_calls,
          "expected branching tree to require strictly fewer verify calls (%llu vs %llu)",
          (unsigned long long) st_tree.verify_calls, (unsigned long long) st_linear.verify_calls);
    CHECK(st_tree.tree_rescued_divergences > 0,
          "expected beam-2 tree to rescue top-1 1-bit draft disagreements");
}

// ---------------------------------------------------------------------------------------------------------------------
// Test 4: Adaptive Draft-Depth Controller & Exact divergence_events Telemetry
// ---------------------------------------------------------------------------------------------------------------------

static void test_adaptive_depth_and_divergence_telemetry() {
    printf("[4] Testing adaptive draft-depth controller (high ~0.9 -> low ~0.2) & divergence_events...\n");

    constexpr int32_t V = 16;

    // 4A. Direct optimal_k monotonicity checks (acceptance rate & latency ratio alpha)
    {
        llama_spec_depth_config dcfg;
        dcfg.k_min               = 1;
        dcfg.k_max               = 16;
        dcfg.k_init              = 4;
        dcfg.latency_ratio_alpha = 10.0;
        llama_spec_depth_controller ctrl(dcfg);

        const int32_t k_high = ctrl.optimal_k(0.90, 10.0);
        const int32_t k_low  = ctrl.optimal_k(0.20, 10.0);
        const int32_t k_a20  = ctrl.optimal_k(0.85, 20.0);
        const int32_t k_a2   = ctrl.optimal_k(0.85,  2.0);
        CHECK(k_high > k_low, "optimal_k(0.90)=%d must exceed optimal_k(0.20)=%d", k_high, k_low);
        CHECK(k_a20 > k_a2,   "optimal_k(alpha=20)=%d must exceed optimal_k(alpha=2)=%d", k_a20, k_a2);
    }

    // 4B. End-to-end engine regime shift: Phase 1 (~0.90 acceptance) -> Phase 2 (~0.20 acceptance)
    bool     high_accept_regime = true;
    uint64_t callback_div_count = 0;
    uint64_t oracle_div_count   = 0;

    auto position_agrees = [&](int32_t abs_pos) -> bool {
        if (high_accept_regime) {
            return (abs_pos % 10) != 9; // 90% exact match
        }
        return (abs_pos % 5) == 0;      // 20% exact match
    };

    auto verifier_token_at = [&](int32_t abs_pos) -> int32_t {
        return (int32_t) (splitmix64((uint64_t) abs_pos + 777ULL) % (uint64_t) V);
    };

    llama_spec_escalate_config cfg;
    cfg.n_vocab                       = V;
    cfg.beam_width                    = 1;
    cfg.max_tree_nodes                = 24;
    cfg.temperature                   = 0.0f;
    cfg.record_divergence_log         = true;
    cfg.max_divergence_log_size       = 4096;
    cfg.depth_cfg.k_min               = 1;
    cfg.depth_cfg.k_max               = 12;
    cfg.depth_cfg.k_init              = 4;
    cfg.depth_cfg.ewma_beta           = 0.30;
    cfg.depth_cfg.aimd_inc            = 1.0;
    cfg.depth_cfg.aimd_dec            = 0.5;
    cfg.depth_cfg.latency_ratio_alpha = 10.0;
    cfg.depth_cfg.enabled             = true;

    llama_spec_escalate_callbacks cbs;
    cbs.draft_step_fn = [&](const llama_spec_tree & tree,
                            int32_t                      node_idx,
                            int32_t                      n_past,
                            std::vector<float> &         out_logits) -> bool {
        const int32_t abs_pos = n_past + tree.positions[(size_t) node_idx];
        const int32_t v_tok   = verifier_token_at(abs_pos);
        const int32_t d_tok   = position_agrees(abs_pos) ? v_tok : ((v_tok + 1) % V);
        out_logits.assign((size_t) V, -1.5f);
        out_logits[(size_t) d_tok] = 3.0f;
        return true;
    };

    cbs.verify_batch_fn = [&](const llama_spec_tree & tree,
                              const std::vector<float> &   /*mask_f32*/,
                              int32_t                      n_past,
                              std::vector<float> &         out_logits) -> bool {
        const int32_t N = tree.n_nodes();
        out_logits.assign((size_t) N * (size_t) V, -1.5f);
        for (int32_t u = 0; u < N; ++u) {
            const int32_t abs_pos = n_past + tree.positions[(size_t) u];
            const int32_t v_tok   = verifier_token_at(abs_pos);
            out_logits[(size_t) u * (size_t) V + (size_t) v_tok] = 4.0f;
        }
        return true;
    };

    cbs.on_divergence_fn = [&](const llama_spec_divergence_event & ev) {
        callback_div_count++;
        CHECK(ev.draft_token != ev.verifier_token,
              "divergence event must record differing draft/verifier tokens (%d vs %d)",
              ev.draft_token, ev.verifier_token);
        CHECK(ev.verifier_token == ev.verifier_argmax,
              "greedy divergence event verifier_token must match verifier_argmax");
        CHECK(!position_agrees(ev.position),
              "divergence reported at pos %d where oracle draft agreed with verifier!", ev.position);
    };

    llama_spec_escalate_engine engine(cfg, cbs);
    engine.reset(/*n_past=*/0);

    int32_t anchor = 0;

    // Phase 1: High acceptance (~0.90) — depth K should ramp up above k_init=4
    high_accept_regime = true;
    int32_t phase1_tokens = 0;
    while (phase1_tokens < 140) {
        const int32_t start_pos = engine.n_past();
        const auto r = engine.step(anchor);
        CHECK(r.ok, "Phase 1 step failed");
        if (r.draft_depth_used > 0 && r.verify.n_draft_accepted < r.draft_depth_used) {
            oracle_div_count++;
            const int32_t div_pos = start_pos + r.verify.n_draft_accepted;
            CHECK(!position_agrees(div_pos), "Phase 1 rejection at non-divergent pos %d", div_pos);
        }
        phase1_tokens += (int32_t) r.verify.accepted_tokens.size();
        anchor = r.next_anchor;
    }

    const int32_t k_after_high = engine.depth_controller().current_k();
    const double  ewma_high    = engine.depth_controller().ewma_acceptance();
    printf("    Phase 1 (high ~0.90): K %d -> %d (ewma=%.3f, div=%llu)\n",
           cfg.depth_cfg.k_init, k_after_high, ewma_high,
           (unsigned long long) engine.stats().divergence_events);

    CHECK(k_after_high > cfg.depth_cfg.k_init,
          "expected K to increase under ~0.90 acceptance (k_init=%d, k_after_high=%d)",
          cfg.depth_cfg.k_init, k_after_high);
    CHECK(k_after_high >= 7, "expected K >= 7 under ~0.90 acceptance with alpha=10, got %d", k_after_high);
    CHECK(engine.stats().divergence_events == oracle_div_count,
          "Phase 1 divergence_events (%llu) != oracle count (%llu)",
          (unsigned long long) engine.stats().divergence_events,
          (unsigned long long) oracle_div_count);

    // Phase 2: Low acceptance (~0.20) — depth K should shrink sharply down toward k_min=1
    high_accept_regime = false;
    int32_t phase2_tokens = 0;
    while (phase2_tokens < 60) {
        const int32_t start_pos = engine.n_past();
        const auto r = engine.step(anchor);
        CHECK(r.ok, "Phase 2 step failed");
        if (r.draft_depth_used > 0 && r.verify.n_draft_accepted < r.draft_depth_used) {
            oracle_div_count++;
            const int32_t div_pos = start_pos + r.verify.n_draft_accepted;
            CHECK(!position_agrees(div_pos), "Phase 2 rejection at non-divergent pos %d", div_pos);
        }
        phase2_tokens += (int32_t) r.verify.accepted_tokens.size();
        anchor = r.next_anchor;
    }

    const int32_t k_after_low = engine.depth_controller().current_k();
    const double  ewma_low    = engine.depth_controller().ewma_acceptance();
    const auto &  st          = engine.stats();
    printf("    Phase 2 (low  ~0.20): K %d -> %d (ewma=%.3f, div=%llu)\n",
           k_after_high, k_after_low, ewma_low,
           (unsigned long long) st.divergence_events);

    CHECK(k_after_low < cfg.depth_cfg.k_init,
          "expected K to shrink below k_init=%d under ~0.20 acceptance, got %d",
          cfg.depth_cfg.k_init, k_after_low);
    CHECK(k_after_low <= 2,
          "expected K <= 2 under ~0.20 acceptance, got %d", k_after_low);
    CHECK(st.divergence_events == oracle_div_count,
          "total divergence_events (%llu) != exact oracle count (%llu)",
          (unsigned long long) st.divergence_events,
          (unsigned long long) oracle_div_count);
    CHECK(callback_div_count == oracle_div_count,
          "on_divergence_fn callback count (%llu) != exact oracle count (%llu)",
          (unsigned long long) callback_div_count,
          (unsigned long long) oracle_div_count);
    CHECK(st.divergence_log.size() == (size_t) oracle_div_count,
          "divergence_log size (%zu) != exact oracle count (%llu)",
          st.divergence_log.size(), (unsigned long long) oracle_div_count);
}

int main() {
    printf("=== test-spec-escalate (Swing 7: Cross-Precision Speculative Escalation) ===\n");

    test_exact_greedy_equivalence();
    test_lossless_stochastic_recovery();
    test_branching_tree_vs_linear_chain();
    test_adaptive_depth_and_divergence_telemetry();

    if (g_failures > 0) {
        fprintf(stderr, "FAILED: %d assertion(s) failed.\n", g_failures);
        return 1;
    }

    printf("ALL TESTS PASSED.\n");
    return 0;
}
