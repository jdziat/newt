// Unit & integration tests for Recommendation #9:
//   1. Dynamic Speculative Tree Builder (llama_spec_tree) & causal ancestor tree-attention mask
//   2. Exact Tree Rejection Sampler & Greedy / Lossless Stochastic Verifier (llama_spec_tree_verify)
//   3. Joint Draft-Head QAT Alignment Loss (llama_draft_head_kl_loss: forward, backward grad check, convergence)
//   4. 100% GPU-Resident MTP Backend selection, LLAMA_MTP_FORCE_CPU=1 escape hatch, and multi-step draft_chain parity.

#include "llama.h"
#include "llama-model.h"
#include "llama-mtp.h"
#include "llama-spec-tree.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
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

static std::vector<float> get_tensor_f32(const ggml_tensor * t) {
    std::vector<float> out((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
    return out;
}

static std::vector<float> make_random_f32(size_t n, std::mt19937 & rng, float scale = 0.5f) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = dist(rng);
    }
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// Test 1: Dynamic Speculative Tree Construction, Pruning & Causal Ancestor Tree-Attention Mask
// ---------------------------------------------------------------------------------------------------------------------

static void test_spec_tree_construction_and_mask() {
    printf("[1] Testing llama_spec_tree construction, dynamic pruning & tree-attention mask...\n");

    constexpr int32_t V = 16;
    std::mt19937 rng(12345);

    // Dynamic best-first expansion with path-dependent logits
    llama_spec_tree_config cfg;
    cfg.max_nodes  = 24;
    cfg.max_depth  = 4;
    cfg.top_k      = 3;
    cfg.draft_temp = 1.0f;

    llama_spec_tree tree;
    tree.expand(/*root_token=*/5, cfg, [&](const llama_spec_tree & t, int32_t node_idx, std::vector<float> & out) {
        out.assign((size_t) V, -2.0f);
        const int32_t tok = t.token_ids[(size_t) node_idx];
        const int32_t d   = t.positions[(size_t) node_idx];
        // Give distinct high-probability top-3 tokens depending on (tok, depth)
        const int32_t b0 = (tok * 3 + d + 1) % V;
        const int32_t b1 = (b0 + 1) % V;
        const int32_t b2 = (b0 + 2) % V;
        out[(size_t) b0] = 3.0f - 0.3f * (float) d;
        out[(size_t) b1] = 2.1f - 0.3f * (float) d;
        out[(size_t) b2] = 1.0f - 0.2f * (float) d;
    });

    CHECK(tree.is_valid(), "expanded tree must satisfy rooted DAG, topological order & unique siblings");
    CHECK(tree.n_nodes() == 24, "expected 24 nodes, got %d", tree.n_nodes());
    CHECK(tree.max_node_depth() <= 4, "depth exceeded max_depth: %d", tree.max_node_depth());
    CHECK(tree.token_ids[0] == 5 && tree.parent_idx[0] == -1 && tree.positions[0] == 0, "invalid root node");

    // Verify dynamic best-first top-probability ordering: non-root nodes added in non-increasing cum_logprob order
    for (int32_t i = 2; i < tree.n_nodes(); ++i) {
        CHECK(tree.cum_logprobs[(size_t) i] <= tree.cum_logprobs[(size_t) (i - 1)] + 1e-5f,
              "best-first order violated at node %d: %.6f > %.6f",
              i, tree.cum_logprobs[(size_t) i], tree.cum_logprobs[(size_t) (i - 1)]);
        CHECK(tree.cum_logprobs[(size_t) i] <= tree.cum_logprobs[(size_t) tree.parent_idx[(size_t) i]] + 1e-6f,
              "cum_logprob must not increase from parent %d to child %d",
              tree.parent_idx[(size_t) i], i);
    }

    // Verify min_cum_logprob pruning stops expansion early
    {
        llama_spec_tree_config pcfg = cfg;
        pcfg.min_cum_logprob = -0.75f;
        llama_spec_tree pruned;
        pruned.expand(5, pcfg, [&](const llama_spec_tree & t, int32_t node_idx, std::vector<float> & out) {
            out.assign((size_t) V, -2.0f);
            const int32_t b0 = (t.token_ids[(size_t) node_idx] + 1) % V;
            out[(size_t) b0] = 2.0f;
            out[(size_t) ((b0 + 1) % V)] = 1.5f;
        });
        CHECK(pruned.is_valid(), "pruned tree must be valid");
        CHECK(pruned.n_nodes() < cfg.max_nodes, "min_cum_logprob should prune tree below max_nodes (got %d)", pruned.n_nodes());
        for (int32_t i = 1; i < pruned.n_nodes(); ++i) {
            CHECK(pruned.cum_logprobs[(size_t) i] >= pcfg.min_cum_logprob - 1e-5f,
                  "pruned node %d below floor: %.4f", i, pruned.cum_logprobs[(size_t) i]);
        }
    }

    // Verify level-logits parallel builder (DFlash / Medusa style)
    {
        std::vector<std::vector<float>> lvl(3, std::vector<float>((size_t) V, -3.0f));
        lvl[0][1] = 2.5f; lvl[0][2] = 2.0f; lvl[0][3] = 1.0f;
        lvl[1][4] = 2.4f; lvl[1][5] = 1.8f;
        lvl[2][6] = 2.2f; lvl[2][7] = 1.7f;
        llama_spec_tree_config lcfg;
        lcfg.max_nodes = 12;
        lcfg.max_depth = 3;
        lcfg.top_k     = 2;
        llama_spec_tree ltree;
        ltree.build_from_level_logits(0, lvl, lcfg);
        CHECK(ltree.is_valid(), "level-logits tree must be valid");
        CHECK(ltree.n_nodes() == 12, "expected 12 nodes in level-logits tree, got %d", ltree.n_nodes());
    }

    // Verify exact causal ancestor tree-attention mask (both n_past = 0 and n_past = 7)
    const int32_t N = tree.n_nodes();
    for (int32_t n_past : { 0, 7 }) {
        std::vector<float> mask_f32;
        tree.build_attention_mask_f32(mask_f32, n_past);
        const int32_t n_kv = n_past + N;
        CHECK((int32_t) mask_f32.size() == N * n_kv, "unexpected mask size");

        for (int32_t i = 0; i < N; ++i) {
            for (int32_t k = 0; k < n_past; ++k) {
                CHECK(mask_f32[(size_t) i * (size_t) n_kv + (size_t) k] == 0.0f,
                      "prefix KV column %d for query %d must be 0.0f", k, i);
            }
            for (int32_t j = 0; j < N; ++j) {
                const float v   = mask_f32[(size_t) i * (size_t) n_kv + (size_t) (n_past + j)];
                const bool  anc = tree.is_ancestor(j, i);
                if (anc) {
                    CHECK(v == 0.0f, "ancestor (%d -> %d) must have mask 0.0f, got %f", j, i, v);
                } else {
                    CHECK(std::isinf(v) && v < 0.0f, "non-ancestor (%d -> %d) must be -inf, got %f", j, i, v);
                }
            }
        }

        // Verify sibling isolation: depth-1 siblings must mutually mask each other out
        const auto root_kids = tree.children_of(0);
        CHECK(root_kids.size() >= 2, "root should have >= 2 children for sibling isolation check");
        if (root_kids.size() >= 2) {
            const int32_t c0 = root_kids[0];
            const int32_t c1 = root_kids[1];
            const float m01 = mask_f32[(size_t) c0 * (size_t) n_kv + (size_t) (n_past + c1)];
            const float m10 = mask_f32[(size_t) c1 * (size_t) n_kv + (size_t) (n_past + c0)];
            CHECK(std::isinf(m01) && m01 < 0.0f && std::isinf(m10) && m10 < 0.0f,
                  "siblings c0=%d and c1=%d must not attend to each other", c0, c1);
        }
    }

    // Verify ggml_tensor * mask builder (F32 & F16) and real ggml_soft_max_ext execution on CPU
    {
        const int32_t n_past = 3;
        const int32_t n_kv   = n_past + N;
        ggml_init_params ip = { 8u * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        CHECK(ctx != nullptr, "ggml_init failed");

        ggml_tensor * mask_f32_t = tree.build_attention_mask_tensor(ctx, n_past, GGML_TYPE_F32);
        ggml_tensor * mask_f16_t = tree.build_attention_mask_tensor(ctx, n_past, GGML_TYPE_F16);
        CHECK(mask_f32_t->ne[0] == n_kv && mask_f32_t->ne[1] == N, "F32 mask tensor shape mismatch");
        CHECK(mask_f16_t->ne[0] == n_kv && mask_f16_t->ne[1] == N, "F16 mask tensor shape mismatch");

        const float *       f32_ptr = (const float *)       mask_f32_t->data;
        const ggml_fp16_t * f16_ptr = (const ggml_fp16_t *) mask_f16_t->data;
        for (int32_t idx = 0; idx < N * n_kv; ++idx) {
            const float v32 = f32_ptr[idx];
            const float v16 = ggml_fp16_to_fp32(f16_ptr[idx]);
            if (v32 == 0.0f) {
                CHECK(v16 == 0.0f, "F16 mask mismatch at %d (expected 0.0)", idx);
            } else {
                CHECK(std::isinf(v16) && v16 < 0.0f, "F16 mask mismatch at %d (expected -inf)", idx);
            }
        }

        // Run ggml_soft_max_ext(scores, mask_f32_t, 1.0f, 0.0f) and verify exact zero weight on non-ancestors
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        CHECK(cpu != nullptr, "CPU backend init failed");

        ggml_init_params gp = { 8u * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * scores = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_kv, N);
        ggml_set_input(scores);
        ggml_tensor * gmask  = tree.build_attention_mask_tensor(gctx, n_past, GGML_TYPE_F32);
        ggml_tensor * attn   = ggml_soft_max_ext(gctx, scores, gmask, 1.0f, 0.0f);
        ggml_set_output(attn);

        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, attn);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf), "gallocr alloc failed");

        std::vector<float> sc = make_random_f32((size_t) n_kv * (size_t) N, rng, 1.0f);
        ggml_backend_tensor_set(scores, sc.data(), 0, sc.size() * sizeof(float));
        tree.fill_attention_mask_tensor(gmask, n_past);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "soft_max_ext compute failed");

        std::vector<float> probs = get_tensor_f32(attn);
        for (int32_t i = 0; i < N; ++i) {
            float row_sum = 0.0f;
            for (int32_t k = 0; k < n_kv; ++k) {
                const float p = probs[(size_t) i * (size_t) n_kv + (size_t) k];
                row_sum += p;
                if (k >= n_past) {
                    const int32_t j = k - n_past;
                    if (!tree.is_ancestor(j, i)) {
                        CHECK(p == 0.0f, "non-ancestor attention weight (%d -> %d) must be 0, got %g", j, i, p);
                    } else {
                        CHECK(p > 0.0f, "ancestor attention weight (%d -> %d) must be > 0, got %g", j, i, p);
                    }
                }
            }
            CHECK(std::fabs(row_sum - 1.0f) < 1e-5f, "attention row %d sum != 1.0 (got %f)", i, row_sum);
        }

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_free(cpu);
        ggml_free(ctx);
    }

    printf("    PASS: tree construction, pruning & ancestor mask verified.\n");
}

// ---------------------------------------------------------------------------------------------------------------------
// Test 2: Exact Greedy Longest-Path Recovery & Lossless Stochastic Verification
// ---------------------------------------------------------------------------------------------------------------------

static void test_spec_tree_verify_greedy_and_stochastic() {
    printf("[2] Testing llama_spec_tree_verify (greedy longest-match + lossless stochastic)...\n");

    constexpr int32_t V = 8;

    // --- 2A. Greedy longest-path recovery ---
    {
        llama_spec_tree tree;
        tree.reset(/*root_token=*/0);
        // Branch A: 0 -> 1(tok=2) -> 3(tok=4) -> 5(tok=6)
        // Branch B: 0 -> 2(tok=3) -> 4(tok=5)
        const int32_t n1 = tree.add_node(0, 2, -0.3f);
        const int32_t n2 = tree.add_node(0, 3, -0.5f);
        const int32_t n3 = tree.add_node(n1, 4, -0.2f);
        const int32_t n4 = tree.add_node(n2, 5, -0.2f);
        const int32_t n5 = tree.add_node(n3, 6, -0.1f);
        (void) n4;
        CHECK(tree.is_valid(), "manual branching tree must be valid");

        // Craft target logits so greedy follows 0 -> n1(tok=2) -> n3(tok=4) -> n5(tok=6), then bonus tok=7
        const int32_t N = tree.n_nodes();
        std::vector<float> tgt((size_t) N * (size_t) V, -5.0f);
        tgt[(size_t) 0  * V + 2] = 5.0f; // from root -> tok 2 (matches n1)
        tgt[(size_t) n1 * V + 4] = 5.0f; // from n1   -> tok 4 (matches n3)
        tgt[(size_t) n3 * V + 6] = 5.0f; // from n3   -> tok 6 (matches n5)
        tgt[(size_t) n5 * V + 7] = 5.0f; // from n5   -> bonus tok 7

        llama_spec_verify_params vp;
        vp.temperature = 0.0f;
        const auto res = llama_spec_tree_verify(tree, tgt.data(), V, vp);

        CHECK(res.n_draft_accepted == 3, "expected 3 accepted drafts, got %d", res.n_draft_accepted);
        CHECK(res.bonus_token == 7, "expected bonus token 7, got %d", res.bonus_token);
        CHECK(res.last_node_idx == n5, "expected last_node_idx %d, got %d", n5, res.last_node_idx);
        CHECK(res.accepted_tokens == std::vector<int32_t>({ 2, 4, 6, 7 }), "greedy accepted_tokens mismatch");
        CHECK(res.accepted_nodes  == std::vector<int32_t>({ 0, n1, n3, n5 }), "greedy accepted_nodes mismatch");

        // Immediate divergence at root -> 0 draft accepted, 1 bonus token
        tgt[0 * V + 2] = -5.0f;
        tgt[0 * V + 1] = 6.0f;
        const auto res0 = llama_spec_tree_verify(tree, tgt.data(), V, vp);
        CHECK(res0.n_draft_accepted == 0, "expected 0 accepted drafts on mismatch, got %d", res0.n_draft_accepted);
        CHECK(res0.bonus_token == 1, "expected bonus token 1, got %d", res0.bonus_token);
        CHECK(res0.accepted_tokens == std::vector<int32_t>({ 1 }), "mismatch accepted_tokens");
        CHECK(res0.accepted_nodes  == std::vector<int32_t>({ 0 }), "mismatch accepted_nodes");
    }

    // --- 2B. Lossless stochastic verification: EAGLE-3 deterministic top-k tree mode ---
    {
        llama_spec_tree tree;
        tree.reset(0);
        tree.add_node(0, 1, -0.6f);
        tree.add_node(0, 3, -0.9f);
        tree.add_node(0, 5, -1.2f);
        const int32_t N = tree.n_nodes();

        const float temp = 0.8f;
        std::vector<float> tgt((size_t) N * (size_t) V, 0.0f);
        const float root_logits[V] = { 0.4f, 1.3f, -0.5f, 0.9f, -1.0f, 0.6f, 0.2f, -0.3f };
        for (int32_t v = 0; v < V; ++v) {
            tgt[(size_t) v] = root_logits[v];
        }

        std::vector<double> exact_p;
        llama_spec_detail::compute_softmax_f64(root_logits, V, temp, exact_p);

        constexpr int N_TRIALS = 80000;
        std::vector<int64_t> counts(V, 0);
        int64_t total_accepted = 0;
        std::mt19937_64 rng(202601);
        llama_spec_verify_params vp;
        vp.temperature = temp;
        vp.draft_probs = nullptr;

        for (int t = 0; t < N_TRIALS; ++t) {
            const auto r = llama_spec_tree_verify(tree, tgt.data(), V, vp, rng);
            CHECK(!r.accepted_tokens.empty(), "must always emit >= 1 token");
            counts[(size_t) r.accepted_tokens[0]]++;
            total_accepted += r.n_draft_accepted;
        }

        double tv = 0.0;
        double max_err = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            const double emp = (double) counts[(size_t) v] / (double) N_TRIALS;
            const double err = std::fabs(emp - exact_p[(size_t) v]);
            tv += 0.5 * err;
            max_err = std::max(max_err, err);
        }
        const double emp_acc = (double) total_accepted / (double) N_TRIALS;
        const double exp_acc = exact_p[1] + exact_p[3] + exact_p[5];
        CHECK(tv < 0.01 && max_err < 0.01,
              "EAGLE-3 stochastic tree verifier distribution mismatch: TV=%.5f max_err=%.5f", tv, max_err);
        CHECK(std::fabs(emp_acc - exp_acc) < 0.01,
              "EAGLE-3 acceptance rate mismatch: emp=%.4f expected=%.4f", emp_acc, exp_acc);
    }

    // --- 2C. Lossless stochastic verification: Leviathan / SpecInfer residual resampling ---
    {
        const float temp = 1.0f;
        const float p_logits[V] = { 1.1f, -0.4f, 0.8f, 0.2f, -0.9f, 1.5f, -0.2f, 0.0f };
        const float q_logits[V] = { -0.5f, 1.4f, 0.6f, -0.3f, 0.7f, 0.3f, 0.8f, -0.8f };

        std::vector<double> exact_p, exact_q;
        llama_spec_detail::compute_softmax_f64(p_logits, V, temp, exact_p);
        llama_spec_detail::compute_softmax_f64(q_logits, V, temp, exact_q);

        // Test both single-draft (Leviathan et al. 2023) and 2-branch i.i.d. draft (SpecInfer)
        for (int n_branches : { 1, 2 }) {
            constexpr int N_TRIALS = 80000;
            std::vector<int64_t> counts(V, 0);
            std::mt19937_64 rng(99000 + (uint64_t) n_branches);

            std::vector<float> tgt((size_t) (1 + n_branches) * (size_t) V, 0.0f);
            std::vector<float> dft((size_t) (1 + n_branches) * (size_t) V, 0.0f);
            for (int32_t v = 0; v < V; ++v) {
                tgt[(size_t) v] = p_logits[v];
                dft[(size_t) v] = (float) exact_q[(size_t) v];
            }

            llama_spec_verify_params vp;
            vp.temperature = temp;
            vp.draft_probs = dft.data();

            for (int t = 0; t < N_TRIALS; ++t) {
                llama_spec_tree tree;
                tree.reset(0);
                for (int b = 0; b < n_branches; ++b) {
                    const int32_t cand = llama_spec_detail::sample_categorical(exact_q, rng);
                    tree.add_node(0, cand, (float) std::log(std::max(exact_q[(size_t) cand], 1e-12)));
                }
                const auto r = llama_spec_tree_verify(tree, tgt.data(), V, vp, rng);
                counts[(size_t) r.accepted_tokens[0]]++;
            }

            double tv = 0.0;
            double max_err = 0.0;
            for (int32_t v = 0; v < V; ++v) {
                const double emp = (double) counts[(size_t) v] / (double) N_TRIALS;
                const double err = std::fabs(emp - exact_p[(size_t) v]);
                tv += 0.5 * err;
                max_err = std::max(max_err, err);
            }
            CHECK(tv < 0.01 && max_err < 0.01,
                  "Residual verifier (branches=%d) not lossless: TV=%.5f max_err=%.5f",
                  n_branches, tv, max_err);
        }
    }

    printf("    PASS: greedy longest-path & lossless stochastic verifiers verified.\n");
}

// ---------------------------------------------------------------------------------------------------------------------
// Test 3: Joint Draft-Head QAT Alignment Loss (Forward, Backward Finite-Diff Grad Check & Convergence)
// ---------------------------------------------------------------------------------------------------------------------

static void test_draft_head_kl_loss_grad_and_convergence() {
    printf("[3] Testing llama_draft_head_kl_loss (KL/JSD forward, backward grad check & QAT convergence)...\n");

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu != nullptr, "CPU backend init failed");

    constexpr int64_t E = 16;
    constexpr int64_t V = 12;
    constexpr int64_t T = 6;

    std::mt19937 rng(4242);

    // Helper: evaluate forward loss + gradients of an MTP draft head for arbitrary (h_student, eh_proj, lm_head)
    auto eval_mtp_loss_and_grad = [&](
            const std::vector<float> & h_val,
            const std::vector<float> & e_val,
            const std::vector<float> & eh_w_val,
            const std::vector<float> & lm_w_val,
            const std::vector<float> & t_logits_val,
            const llama_draft_head_loss_params & lp,
            bool compute_grads,
            std::vector<float> * out_grad_h,
            std::vector<float> * out_grad_eh,
            std::vector<float> * out_draft_logits) -> float {
        ggml_init_params ip = { 32u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * h_student = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
        ggml_tensor * tok_embd  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
        ggml_tensor * e_norm    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
        ggml_tensor * h_norm    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
        ggml_tensor * eh_proj   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * E, E);
        ggml_tensor * out_norm  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
        ggml_tensor * lm_head   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, V);
        ggml_tensor * t_logits  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, T);

        ggml_set_input(h_student);
        ggml_set_input(eh_proj);
        if (compute_grads) {
            ggml_set_param(h_student);
            ggml_set_param(eh_proj);
        }
        ggml_set_input(tok_embd);
        ggml_set_input(e_norm);
        ggml_set_input(h_norm);
        ggml_set_input(out_norm);
        ggml_set_input(lm_head);
        ggml_set_input(t_logits);

        llama_draft_head_weights hw;
        hw.next_tok_embd = tok_embd;
        hw.e_norm_w      = e_norm;
        hw.h_norm_w      = h_norm;
        hw.eh_proj_w     = eh_proj;
        hw.out_norm_w    = out_norm;
        hw.lm_head_w     = lm_head;

        ggml_tensor * d_logits = nullptr;
        ggml_tensor * loss = llama_draft_head_kl_loss(ctx, h_student, hw, t_logits, lp, &d_logits);
        ggml_set_output(d_logits);
        ggml_set_output(loss);
        if (compute_grads) {
            ggml_set_loss(loss);
        }

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, compute_grads);
        ggml_build_forward_expand(gf, loss);
        ggml_build_forward_expand(gf, d_logits);
        if (compute_grads) {
            ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);
            if (ggml_tensor * gh = ggml_graph_get_grad(gf, h_student)) {
                ggml_set_output(gh);
                if (gh->view_src) ggml_set_output(gh->view_src);
            }
            if (ggml_tensor * ge = ggml_graph_get_grad(gf, eh_proj)) {
                ggml_set_output(ge);
                if (ge->view_src) ggml_set_output(ge->view_src);
            }
        }

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(ga, gf), "gallocr alloc failed for draft head loss");
        if (compute_grads) {
            ggml_graph_reset(gf);
        }

        std::vector<float> ones((size_t) E, 1.0f);
        ggml_backend_tensor_set(h_student, h_val.data(),        0, h_val.size()        * sizeof(float));
        ggml_backend_tensor_set(tok_embd,  e_val.data(),        0, e_val.size()        * sizeof(float));
        ggml_backend_tensor_set(e_norm,    ones.data(),         0, ones.size()         * sizeof(float));
        ggml_backend_tensor_set(h_norm,    ones.data(),         0, ones.size()         * sizeof(float));
        ggml_backend_tensor_set(eh_proj,   eh_w_val.data(),     0, eh_w_val.size()     * sizeof(float));
        ggml_backend_tensor_set(out_norm,  ones.data(),         0, ones.size()         * sizeof(float));
        ggml_backend_tensor_set(lm_head,   lm_w_val.data(),     0, lm_w_val.size()     * sizeof(float));
        ggml_backend_tensor_set(t_logits,  t_logits_val.data(), 0, t_logits_val.size() * sizeof(float));

        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "draft head loss compute failed");

        const float loss_val = get_tensor_f32(loss)[0];
        if (out_draft_logits) {
            *out_draft_logits = get_tensor_f32(d_logits);
        }
        if (compute_grads && out_grad_h) {
            ggml_tensor * gh = ggml_graph_get_grad(gf, h_student);
            CHECK(gh != nullptr, "missing gradient for h_student");
            if (gh) {
                *out_grad_h = get_tensor_f32(gh);
            }
        }
        if (compute_grads && out_grad_eh) {
            ggml_tensor * ge = ggml_graph_get_grad(gf, eh_proj);
            CHECK(ge != nullptr, "missing gradient for eh_proj");
            if (ge) {
                *out_grad_eh = get_tensor_f32(ge);
            }
        }

        ggml_gallocr_free(ga);
        ggml_free(ctx);
        return loss_val;
    };

    std::vector<float> h_init   = make_random_f32((size_t) (E * T), rng, 0.6f);
    std::vector<float> e_fixed  = make_random_f32((size_t) (E * T), rng, 0.6f);
    std::vector<float> eh_init  = make_random_f32((size_t) (2 * E * E), rng, 0.3f);
    std::vector<float> lm_fixed = make_random_f32((size_t) (E * V), rng, 0.4f);
    std::vector<float> t_logits = make_random_f32((size_t) (V * T), rng, 1.5f);

    // 3A. Test KL, JSD, and RKL: zero-loss identity & non-negativity + finite-difference gradient check on KL and JSD
    for (llama_draft_head_div_type dt : { LLAMA_DRAFT_LOSS_KL, LLAMA_DRAFT_LOSS_JSD, LLAMA_DRAFT_LOSS_RKL }) {
        llama_draft_head_loss_params lp;
        lp.div_type    = dt;
        lp.temperature = (dt == LLAMA_DRAFT_LOSS_KL) ? 1.5f : 1.0f;
        lp.jsd_beta    = 0.5f;
        lp.weight      = 1.0f;

        std::vector<float> grad_h, grad_eh, d_logits;
        const float l0 = eval_mtp_loss_and_grad(h_init, e_fixed, eh_init, lm_fixed, t_logits, lp, true, &grad_h, &grad_eh, &d_logits);
        CHECK(std::isfinite(l0) && l0 > 0.0f, "loss (div=%d) must be finite and > 0, got %g", (int) dt, l0);

        // Identity check: teacher == draft -> loss ~= 0
        const float l_zero = eval_mtp_loss_and_grad(h_init, e_fixed, eh_init, lm_fixed, d_logits, lp, false, nullptr, nullptr, nullptr);
        CHECK(std::isfinite(l_zero) && std::fabs(l_zero) < 1e-4f,
              "identity loss (div=%d) should be ~0, got %g", (int) dt, l_zero);

        // Non-zero finite gradient check
        double gnorm_h = 0.0, gnorm_eh = 0.0;
        for (float g : grad_h)  { CHECK(std::isfinite(g), "non-finite grad_h");  gnorm_h  += (double) g * g; }
        for (float g : grad_eh) { CHECK(std::isfinite(g), "non-finite grad_eh"); gnorm_eh += (double) g * g; }
        CHECK(gnorm_h > 1e-8 && gnorm_eh > 1e-8,
              "gradients vanished (div=%d): ||gh||^2=%g ||geh||^2=%g", (int) dt, gnorm_h, gnorm_eh);

        // Central finite-difference check on 8 entries of h_student for KL and JSD
        // Use eps = 5e-3 (near optimal FP32 central-diff step cbrt(3 * eps_f32) ~= 7e-3) to avoid cancellation noise.
        if (dt != LLAMA_DRAFT_LOSS_RKL) {
            constexpr float eps = 5e-3f;
            for (int idx = 0; idx < 8; ++idx) {
                const size_t k = (size_t) (idx * 11) % h_init.size();
                std::vector<float> hp = h_init, hm = h_init;
                hp[k] += eps;
                hm[k] -= eps;
                const float lp_v = eval_mtp_loss_and_grad(hp, e_fixed, eh_init, lm_fixed, t_logits, lp, false, nullptr, nullptr, nullptr);
                const float lm_v = eval_mtp_loss_and_grad(hm, e_fixed, eh_init, lm_fixed, t_logits, lp, false, nullptr, nullptr, nullptr);
                const float num_g   = (lp_v - lm_v) / (2.0f * eps);
                const float ana_g   = grad_h[k];
                const float abs_err = std::fabs(num_g - ana_g);
                const float rel_err = abs_err / std::max(1e-3f, std::fabs(num_g) + std::fabs(ana_g));
                CHECK(abs_err < 2e-4f || rel_err < 0.03f,
                      "grad mismatch (div=%d, idx=%zu): analytic=%.6f numeric=%.6f abs=%.6f rel=%.4f",
                      (int) dt, k, ana_g, num_g, abs_err, rel_err);
            }
        }
    }

    // 3B. Joint QAT gradient descent convergence on synthetic MTP draft head (KL & JSD)
    for (llama_draft_head_div_type dt : { LLAMA_DRAFT_LOSS_KL, LLAMA_DRAFT_LOSS_JSD }) {
        llama_draft_head_loss_params lp;
        lp.div_type = dt;
        lp.weight   = 1.0f;

        std::vector<float> h_cur  = h_init;
        std::vector<float> eh_cur = eh_init;
        std::vector<float> grad_h, grad_eh, d_logits;

        const float lr = (dt == LLAMA_DRAFT_LOSS_JSD) ? 1.5f : 0.4f;
        float loss_start = 0.0f;
        float loss_end   = 0.0f;

        for (int step = 0; step < 50; ++step) {
            const float l = eval_mtp_loss_and_grad(h_cur, e_fixed, eh_cur, lm_fixed, t_logits, lp, true, &grad_h, &grad_eh, &d_logits);
            if (step == 0) loss_start = l;
            loss_end = l;
            for (size_t i = 0; i < h_cur.size(); ++i)  h_cur[i]  -= lr * grad_h[i];
            for (size_t i = 0; i < eh_cur.size(); ++i) eh_cur[i] -= lr * grad_eh[i];
        }

        CHECK(loss_end < loss_start * 0.25f,
              "draft-head alignment loss (div=%d) did not converge: start=%.5f end=%.5f",
              (int) dt, loss_start, loss_end);

        // Verify top-1 draft token agreement with teacher improved to 100%
        int top1_matches = 0;
        for (int64_t t = 0; t < T; ++t) {
            int64_t best_t = 0, best_d = 0;
            for (int64_t v = 1; v < V; ++v) {
                if (t_logits[(size_t) (t * V + v)] > t_logits[(size_t) (t * V + best_t)]) best_t = v;
                if (d_logits[(size_t) (t * V + v)] > d_logits[(size_t) (t * V + best_d)]) best_d = v;
            }
            if (best_t == best_d) top1_matches++;
        }
        CHECK(top1_matches == (int) T,
              "expected 100%% top-1 teacher/draft agreement after QAT alignment (div=%d), got %d/%lld",
              (int) dt, top1_matches, (long long) T);
    }

    // 3C. Shorthand linear draft head overload check (dspark_markov / EAGLE-3 lm_head)
    {
        ggml_init_params ip = { 8u * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * h_s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
        ggml_tensor * w_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, V);
        ggml_tensor * t_l = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, T);
        ggml_set_param(h_s);
        ggml_set_input(w_h);
        ggml_set_input(t_l);

        ggml_tensor * loss = llama_draft_head_kl_loss(ctx, h_s, w_h, t_l);
        ggml_set_loss(loss);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1024, true);
        ggml_build_forward_expand(gf, loss);
        ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(ga, gf), "alloc shorthand linear draft head failed");
        ggml_graph_reset(gf);
        ggml_backend_tensor_set(h_s, h_init.data(),   0, h_init.size()   * sizeof(float));
        ggml_backend_tensor_set(w_h, lm_fixed.data(), 0, lm_fixed.size() * sizeof(float));
        ggml_backend_tensor_set(t_l, t_logits.data(), 0, t_logits.size() * sizeof(float));
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "compute shorthand linear draft head failed");

        const float lv = get_tensor_f32(loss)[0];
        const auto  gh = get_tensor_f32(ggml_graph_get_grad(gf, h_s));
        double gn = 0.0;
        for (float v : gh) gn += (double) v * v;
        CHECK(std::isfinite(lv) && lv > 0.0f && gn > 1e-8, "shorthand linear draft head loss/grad invalid");

        ggml_gallocr_free(ga);
        ggml_free(ctx);
    }

    ggml_backend_free(cpu);
    printf("    PASS: draft-head KL/JSD/RKL gradients & QAT convergence verified.\n");
}

// ---------------------------------------------------------------------------------------------------------------------
// Test 4: GPU-Resident MTP Backend Selection, LLAMA_MTP_FORCE_CPU=1 & Multi-Step draft_chain Parity
// ---------------------------------------------------------------------------------------------------------------------

static void test_gpu_mtp_backend_and_draft_chain() {
    printf("[4] Testing llama_mtp GPU/CPU backend selection, FORCE_CPU escape hatch & multi-step draft_chain...\n");

    constexpr int32_t E = 32;
    constexpr int32_t V = 64;

    // Detect if a GPU backend is available on this machine
    ggml_backend_t probe_gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!probe_gpu) {
        probe_gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
    }
    const bool has_gpu = (probe_gpu != nullptr);
    ggml_backend_t weight_be = has_gpu ? probe_gpu : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(weight_be != nullptr, "failed to init weight backend");

    // Build synthetic weight tensors on weight_be (GPU when available, else CPU)
    ggml_init_params wip = { ggml_tensor_overhead() * 16 + 1024, nullptr, true };
    ggml_context * wctx = ggml_init(wip);
    ggml_tensor * tok_embd         = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, V);
    ggml_tensor * output_w         = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, V);
    ggml_tensor * eh_proj          = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 2 * E, E);
    ggml_tensor * enorm            = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, E);
    ggml_tensor * hnorm            = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, E);
    ggml_tensor * shared_head_norm = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, E);
    ggml_tensor * h_dev_input      = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, 1);

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, weight_be);
    CHECK(wbuf != nullptr, "failed to allocate synthetic MTP weights");

    std::mt19937 rng(7777);
    auto set_rand = [&](ggml_tensor * t, float scale) {
        auto v = make_random_f32((size_t) ggml_nelements(t), rng, scale);
        ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
        return v;
    };
    set_rand(tok_embd, 0.5f);
    set_rand(output_w, 0.5f);
    set_rand(eh_proj,  0.3f);
    std::vector<float> norm_ones((size_t) E, 1.0f);
    ggml_backend_tensor_set(enorm,            norm_ones.data(), 0, norm_ones.size() * sizeof(float));
    ggml_backend_tensor_set(hnorm,            norm_ones.data(), 0, norm_ones.size() * sizeof(float));
    ggml_backend_tensor_set(shared_head_norm, norm_ones.data(), 0, norm_ones.size() * sizeof(float));
    const std::vector<float> h0 = set_rand(h_dev_input, 0.8f);

    // Wire up synthetic llama_model with 1 trunk layer + 1 NextN MTP layer
    std::unique_ptr<llama_model> model_ptr(llama_model_create(LLM_ARCH_GLM_DSA, llama_model_default_params()));
    llama_model & model = *model_ptr;
    model.hparams.n_layer_all   = 2;
    model.hparams.n_layer_nextn = 1;
    model.hparams.n_embd               = E;
    model.hparams.f_norm_rms_eps       = 1e-5f;
    model.tok_embd                     = tok_embd;
    model.output                       = output_w;
    model.layers.resize(2);
    model.layers[1].nextn.eh_proj          = eh_proj;
    model.layers[1].nextn.enorm            = enorm;
    model.layers[1].nextn.hnorm            = hnorm;
    model.layers[1].nextn.shared_head_norm = shared_head_norm;

    CHECK(llama_model_has_mtp(&model), "synthetic model must report has_mtp == true");

    // Preserve any pre-existing LLAMA_MTP_FORCE_CPU value
    const char * prev_env_c = std::getenv("LLAMA_MTP_FORCE_CPU");
    std::string prev_env    = prev_env_c ? std::string(prev_env_c) : std::string();
    const bool  had_prev    = (prev_env_c != nullptr);

    constexpr int N_STEPS = 4;
    const llama_token seed_tok = 7;

    // 4A. Test LLAMA_MTP_FORCE_CPU=1 escape hatch (also exercises GPU->CPU weight shadow mirroring!)
    std::vector<llama_token> forced_cpu_toks(N_STEPS, -1);
    std::vector<float>            forced_cpu_probs(N_STEPS, 0.0f);
    setenv("LLAMA_MTP_FORCE_CPU", "1", 1);
    {
        llama_mtp * mtp_forced = llama_mtp_init(&model);
        CHECK(mtp_forced != nullptr, "llama_mtp_init failed under LLAMA_MTP_FORCE_CPU=1");
        if (mtp_forced) {
            CHECK(!llama_mtp_is_gpu(mtp_forced),
                  "LLAMA_MTP_FORCE_CPU=1 must force CPU backend");
            const int n_fc = llama_mtp_draft_chain(
                    mtp_forced, h0.data(), seed_tok, N_STEPS, forced_cpu_toks.data(), forced_cpu_probs.data());
            CHECK(n_fc == N_STEPS, "FORCE_CPU draft_chain returned %d, expected %d", n_fc, N_STEPS);
            llama_mtp_free(mtp_forced);
        }
    }

    // 4B. Test explicit prefer_gpu = false without env var
    unsetenv("LLAMA_MTP_FORCE_CPU");
    {
        llama_mtp * mtp_cpu = llama_mtp_init_ex(&model, /*prefer_gpu=*/false);
        CHECK(mtp_cpu != nullptr, "llama_mtp_init_ex(prefer_gpu=false) failed");
        if (mtp_cpu) {
            CHECK(!llama_mtp_is_gpu(mtp_cpu), "prefer_gpu=false must select CPU backend");
            llama_mtp_free(mtp_cpu);
        }
    }

    // 4C. Test default llama_mtp_init (prefer_gpu = true) + multi-step draft_chain parity
    {
        llama_mtp * mtp = llama_mtp_init(&model);
        CHECK(mtp != nullptr, "llama_mtp_init failed");
        if (mtp) {
            if (has_gpu) {
                CHECK(llama_mtp_is_gpu(mtp),
                      "GPU backend is available so llama_mtp_init should run on GPU");
            } else {
                CHECK(!llama_mtp_is_gpu(mtp),
                      "CPU-only environment should cleanly fall back to CPU backend");
            }
            printf("    Active MTP backend: %s\n", llama_mtp_is_gpu(mtp) ? "GPU" : "CPU (fallback)");

            // Reference: sequential llama_mtp_eval + host argmax + host softmax prob
            std::vector<llama_token> seq_toks(N_STEPS, -1);
            std::vector<float>            seq_probs(N_STEPS, 0.0f);
            std::vector<float>            cur_h = h0;
            llama_token              cur_t = seed_tok;

            for (int s = 0; s < N_STEPS; ++s) {
                float * logits = llama_mtp_eval(mtp, cur_h.data(), cur_t);
                CHECK(logits != nullptr, "llama_mtp_eval returned nullptr at step %d", s);
                if (!logits) break;

                std::vector<double> p;
                llama_spec_detail::compute_softmax_f64(logits, V, 1.0f, p);
                llama_token best_t = 0;
                float best_l = logits[0];
                for (int32_t v = 1; v < V; ++v) {
                    if (logits[v] > best_l) {
                        best_l = logits[v];
                        best_t = v;
                    }
                }
                seq_toks[(size_t) s]  = best_t;
                seq_probs[(size_t) s] = (float) p[(size_t) best_t];

                const float * h_next = llama_mtp_get_hidden(mtp);
                CHECK(h_next != nullptr, "llama_mtp_get_hidden returned nullptr");
                cur_h.assign(h_next, h_next + E);
                cur_t = best_t;
            }
            const std::vector<float> seq_final_h = cur_h;

            // Unrolled device-resident draft_chain
            std::vector<llama_token> chain_toks(N_STEPS, -1);
            std::vector<float>            chain_probs(N_STEPS, 0.0f);
            const int n_out = llama_mtp_draft_chain(
                    mtp, h0.data(), seed_tok, N_STEPS, chain_toks.data(), chain_probs.data());
            CHECK(n_out == N_STEPS, "draft_chain returned %d, expected %d", n_out, N_STEPS);

            for (int s = 0; s < N_STEPS; ++s) {
                CHECK(chain_toks[(size_t) s] == seq_toks[(size_t) s],
                      "draft_chain token mismatch at step %d: got %d, expected %d",
                      s, chain_toks[(size_t) s], seq_toks[(size_t) s]);
                CHECK(std::fabs(chain_probs[(size_t) s] - seq_probs[(size_t) s]) < 1e-4f,
                      "draft_chain prob mismatch at step %d: got %.6f, expected %.6f",
                      s, chain_probs[(size_t) s], seq_probs[(size_t) s]);
                CHECK(chain_toks[(size_t) s] == forced_cpu_toks[(size_t) s],
                      "GPU vs FORCE_CPU draft_chain token mismatch at step %d: gpu=%d cpu=%d",
                      s, chain_toks[(size_t) s], forced_cpu_toks[(size_t) s]);
                CHECK(std::fabs(chain_probs[(size_t) s] - forced_cpu_probs[(size_t) s]) < 1e-4f,
                      "GPU vs FORCE_CPU draft_chain prob mismatch at step %d: gpu=%.6f cpu=%.6f",
                      s, chain_probs[(size_t) s], forced_cpu_probs[(size_t) s]);
            }

            // Final hidden state parity
            CHECK(llama_mtp_get_hidden_tensor(mtp) != nullptr, "hidden tensor must be non-null after draft_chain");
            const float * chain_final_h = llama_mtp_get_hidden(mtp);
            float max_h_diff = 0.0f;
            for (int32_t i = 0; i < E; ++i) {
                max_h_diff = std::max(max_h_diff, std::fabs(chain_final_h[i] - seq_final_h[(size_t) i]));
            }
            CHECK(max_h_diff < 1e-4f, "draft_chain final hidden mismatch: max_diff=%g", max_h_diff);

            // Device-resident continuation with h_last == nullptr
            llama_token cont_null_toks[2] = { -1, -1 };
            llama_token cont_host_toks[2] = { -1, -1 };
            const int n_cont1 = llama_mtp_draft_chain(
                    mtp, nullptr, chain_toks[N_STEPS - 1], 2, cont_null_toks, nullptr);
            const int n_cont2 = llama_mtp_draft_chain(
                    mtp, seq_final_h.data(), chain_toks[N_STEPS - 1], 2, cont_host_toks, nullptr);
            CHECK(n_cont1 == 2 && n_cont2 == 2, "continuation draft_chain failed");
            CHECK(cont_null_toks[0] == cont_host_toks[0] && cont_null_toks[1] == cont_host_toks[1],
                  "h_last=nullptr device-resident continuation mismatch");

            // Device tensor entry point (llama_mtp_draft_chain_tensor)
            std::vector<llama_token> tensor_toks(N_STEPS, -1);
            const int n_t = llama_mtp_draft_chain_tensor(
                    mtp, h_dev_input, seed_tok, N_STEPS, tensor_toks.data(), nullptr);
            CHECK(n_t == N_STEPS, "draft_chain_tensor returned %d, expected %d", n_t, N_STEPS);
            for (int s = 0; s < N_STEPS; ++s) {
                CHECK(tensor_toks[(size_t) s] == seq_toks[(size_t) s],
                      "draft_chain_tensor token mismatch at step %d: got %d, expected %d",
                      s, tensor_toks[(size_t) s], seq_toks[(size_t) s]);
            }

            llama_mtp_free(mtp);
        }
    }

    // Restore original LLAMA_MTP_FORCE_CPU env var
    if (had_prev) {
        setenv("LLAMA_MTP_FORCE_CPU", prev_env.c_str(), 1);
    } else {
        unsetenv("LLAMA_MTP_FORCE_CPU");
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(weight_be);

    printf("    PASS: MTP backend selection & multi-step draft_chain verified.\n");
}

int main() {
    llama_backend_init();

    test_spec_tree_construction_and_mask();
    test_spec_tree_verify_greedy_and_stochastic();
    test_draft_head_kl_loss_grad_and_convergence();
    test_gpu_mtp_backend_and_draft_chain();

    llama_backend_free();

    if (g_failures > 0) {
        fprintf(stderr, "\ntest-gpu-mtp-tree: FAILED (%d check(s) failed)\n", g_failures);
        return 1;
    }

    printf("\ntest-gpu-mtp-tree: ALL TESTS PASSED\n");
    return 0;
}
