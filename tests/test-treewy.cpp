#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "speculative.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void fill_rand(std::vector<float> & v, std::mt19937 & rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float & x : v) {
        x = dist(rng);
    }
}

static std::vector<int32_t> make_test_tree(int32_t n_nodes, int mode) {
    std::vector<int32_t> parents((size_t) n_nodes, -1);
    if (n_nodes <= 1) {
        return parents;
    }
    if (mode == 0) {
        // Balanced binary tree
        for (int32_t u = 1; u < n_nodes; ++u) {
            parents[u] = (u - 1) / 2;
        }
    } else if (mode == 1) {
        // Mixed depth: 12-deep spine + wide speculative fanout
        for (int32_t u = 1; u < n_nodes; ++u) {
            if (u < 12) {
                parents[u] = u - 1;
            } else {
                parents[u] = (u * 7 + 3) % u;
            }
        }
    } else {
        // Pure chain (worst-case ancestor depth)
        for (int32_t u = 1; u < n_nodes; ++u) {
            parents[u] = u - 1;
        }
    }
    return parents;
}

static void naive_gdn_step(
        std::vector<float> & S,
        int64_t              S_v,
        const float *        k,
        const float *        v,
        float                g,
        float                beta) {
    const float decay = std::exp(g);
    for (float & x : S) {
        x *= decay;
    }
    std::vector<float> delta((size_t) S_v, 0.0f);
    for (int64_t j = 0; j < S_v; ++j) {
        float sum = 0.0f;
        for (int64_t i = 0; i < S_v; ++i) {
            sum += S[(size_t) j * (size_t) S_v + (size_t) i] * k[i];
        }
        delta[j] = (v[j] - sum) * beta;
    }
    for (int64_t j = 0; j < S_v; ++j) {
        for (int64_t i = 0; i < S_v; ++i) {
            S[(size_t) j * (size_t) S_v + (size_t) i] += k[i] * delta[j];
        }
    }
}

static bool test_gdn_treewy_case(int32_t n_tree, int tree_mode, bool with_rep_idx) {
    constexpr int64_t S_v    = 128;
    constexpr int64_t H      = 2;
    constexpr int64_t H_k    = 1;
    constexpr int64_t n_seqs = 1;
    constexpr int64_t n_pend = 64;
    const std::vector<int32_t> rep_idx = { 0, 3, 7, 15, 22, 41, 63 };
    const int32_t n_rep = with_rep_idx ? (int32_t) rep_idx.size() : 0;

    std::mt19937 rng((uint32_t) (1337 + n_tree * 17 + tree_mode * 5 + (with_rep_idx ? 99 : 0)));
    const auto parents = make_test_tree(n_tree, tree_mode);

    std::vector<float> h_q((size_t) (S_v * H_k * n_tree * n_seqs));
    std::vector<float> h_k((size_t) (S_v * H_k * n_tree * n_seqs));
    std::vector<float> h_v((size_t) (S_v * H   * n_tree * n_seqs));
    std::vector<float> h_g((size_t) (1   * H   * n_tree * n_seqs));
    std::vector<float> h_b((size_t) (1   * H   * n_tree * n_seqs));
    std::vector<float> h_s((size_t) (S_v * S_v * H * n_seqs));

    fill_rand(h_q, rng, -0.25f, 0.25f);
    fill_rand(h_k, rng, -0.20f, 0.20f);
    fill_rand(h_v, rng, -0.50f, 0.50f);
    fill_rand(h_g, rng, -0.35f, -0.02f);
    fill_rand(h_b, rng,  0.05f,  0.40f);
    fill_rand(h_s, rng, -0.15f,  0.15f);

    std::vector<float>   h_pk((size_t) (S_v * H_k * n_pend * n_seqs));
    std::vector<float>   h_pv((size_t) (S_v * H   * n_pend * n_seqs));
    std::vector<float>   h_pgb((size_t) (1  * H   * (2 * n_pend) * n_seqs));
    std::vector<int32_t> h_nrep((size_t) n_seqs, n_rep);
    if (with_rep_idx) {
        fill_rand(h_pk,  rng, -0.20f,  0.20f);
        fill_rand(h_pv,  rng, -0.40f,  0.40f);
        fill_rand(h_pgb, rng, -0.20f, -0.01f);
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t p = 0; p < n_pend; ++p) {
                // second half of dim2 holds beta in (0.05, 0.4)
                h_pgb[(size_t) ((n_pend + p) * H + h)] = 0.15f + 0.002f * (float) p;
            }
        }
    }

    const size_t ctx_size = 64u * 1024u * 1024u;
    struct ggml_init_params ip = { ctx_size, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    GGML_ASSERT(ctx != nullptr);

    struct ggml_tensor * t_q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, n_tree, n_seqs);
    struct ggml_tensor * t_k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, n_tree, n_seqs);
    struct ggml_tensor * t_v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H,   n_tree, n_seqs);
    struct ggml_tensor * t_g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H,   n_tree, n_seqs);
    struct ggml_tensor * t_b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H,   n_tree, n_seqs);
    struct ggml_tensor * t_s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H,      n_seqs);

    std::memcpy(t_q->data, h_q.data(), h_q.size() * sizeof(float));
    std::memcpy(t_k->data, h_k.data(), h_k.size() * sizeof(float));
    std::memcpy(t_v->data, h_v.data(), h_v.size() * sizeof(float));
    std::memcpy(t_g->data, h_g.data(), h_g.size() * sizeof(float));
    std::memcpy(t_b->data, h_b.data(), h_b.size() * sizeof(float));
    std::memcpy(t_s->data, h_s.data(), h_s.size() * sizeof(float));

    struct ggml_tensor * out = nullptr;
    if (with_rep_idx) {
        struct ggml_tensor * t_pk   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, n_pend,     n_seqs);
        struct ggml_tensor * t_pv   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H,   n_pend,     n_seqs);
        struct ggml_tensor * t_pgb  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H,   2 * n_pend, n_seqs);
        struct ggml_tensor * t_nrep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        std::memcpy(t_pk->data,   h_pk.data(),   h_pk.size()   * sizeof(float));
        std::memcpy(t_pv->data,   h_pv.data(),   h_pv.size()   * sizeof(float));
        std::memcpy(t_pgb->data,  h_pgb.data(),  h_pgb.size()  * sizeof(float));
        std::memcpy(t_nrep->data, h_nrep.data(), h_nrep.size() * sizeof(int32_t));
        out = ggml_gated_delta_net_ext(ctx, t_q, t_k, t_v, t_g, t_b, t_s, t_pk, t_pv, t_pgb, t_nrep, /*keep=*/true);
        ggml_set_gdn_rep_indices(out, rep_idx.data(), n_rep);
    } else {
        out = ggml_gated_delta_net_ext(ctx, t_q, t_k, t_v, t_g, t_b, t_s, nullptr, nullptr, nullptr, nullptr, /*keep=*/false);
    }
    ggml_set_tree_parents(out, parents.data(), n_tree);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    GGML_ASSERT(cpu != nullptr);
    ggml_backend_cpu_set_n_threads(cpu, 2);
    const enum ggml_status st = ggml_backend_graph_compute(cpu, gf);
    GGML_ASSERT(st == GGML_STATUS_SUCCESS);

    // Independent naive reference: explicitly materialize S_u per node
    const float * out_data   = (const float *) out->data;
    const float * out_states = out_data + (size_t) (S_v * H * n_tree * n_seqs);
    const float   scale      = 1.0f / std::sqrt((float) S_v);

    float max_attn_diff  = 0.0f;
    float max_state_diff = 0.0f;

    for (int64_t h = 0; h < H; ++h) {
        const int64_t hk = h % H_k;
        std::vector<float> s0((size_t) (S_v * S_v));
        std::memcpy(s0.data(), h_s.data() + (size_t) h * (size_t) (S_v * S_v), s0.size() * sizeof(float));

        if (with_rep_idx) {
            for (int32_t r = 0; r < n_rep; ++r) {
                const int32_t pt = rep_idx[(size_t) r];
                const float * pk_t = h_pk.data() + ((size_t) pt * (size_t) H_k + (size_t) hk) * (size_t) S_v;
                const float * pv_t = h_pv.data() + ((size_t) pt * (size_t) H   + (size_t) h)  * (size_t) S_v;
                const float   g_t  = h_pgb[(size_t) pt * (size_t) H + (size_t) h];
                const float   b_t  = h_pgb[(size_t) (n_pend + pt) * (size_t) H + (size_t) h];
                naive_gdn_step(s0, S_v, pk_t, pv_t, g_t, b_t);
            }
        }

        const float * got_s0 = out_states + (size_t) h * (size_t) (S_v * S_v);
        for (size_t idx = 0; idx < s0.size(); ++idx) {
            max_state_diff = std::max(max_state_diff, std::fabs(got_s0[idx] - s0[idx]));
        }

        std::vector<std::vector<float>> node_S((size_t) n_tree);
        for (int32_t u = 0; u < n_tree; ++u) {
            const int32_t par = parents[(size_t) u];
            node_S[(size_t) u] = (par < 0) ? s0 : node_S[(size_t) par];

            const float * q_u = h_q.data() + ((size_t) u * (size_t) H_k + (size_t) hk) * (size_t) S_v;
            const float * k_u = h_k.data() + ((size_t) u * (size_t) H_k + (size_t) hk) * (size_t) S_v;
            const float * v_u = h_v.data() + ((size_t) u * (size_t) H   + (size_t) h)  * (size_t) S_v;
            const float   g_u = h_g[(size_t) u * (size_t) H + (size_t) h];
            const float   b_u = h_b[(size_t) u * (size_t) H + (size_t) h];

            naive_gdn_step(node_S[(size_t) u], S_v, k_u, v_u, g_u, b_u);

            const float * got_attn = out_data + ((size_t) u * (size_t) H + (size_t) h) * (size_t) S_v;
            for (int64_t j = 0; j < S_v; ++j) {
                float ref = 0.0f;
                for (int64_t i = 0; i < S_v; ++i) {
                    ref += node_S[(size_t) u][(size_t) j * (size_t) S_v + (size_t) i] * q_u[i];
                }
                ref *= scale;
                max_attn_diff = std::max(max_attn_diff, std::fabs(got_attn[j] - ref));
            }
        }
    }

    ggml_backend_free(cpu);
    ggml_free(ctx);

    const bool ok = (max_attn_diff < 1e-4f) && (max_state_diff < 1e-5f);
    std::printf("  [GDN TreeWY] n=%3d mode=%d rep=%d: max_attn_diff=%.3e max_state_diff=%.3e [%s]\n",
                n_tree, tree_mode, with_rep_idx ? 1 : 0, max_attn_diff, max_state_diff, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_ssm_conv_tree_case(int32_t n_tree, int32_t nc, int32_t dil) {
    constexpr int64_t nr  = 128;
    constexpr int64_t n_s = 1;
    const int64_t n_hist  = (int64_t) (nc - 1) * dil;
    const int64_t ncs     = n_hist + n_tree;

    std::mt19937 rng((uint32_t) (9001 + n_tree * 13 + dil * 3));
    const auto parents = make_test_tree(n_tree, 1);

    std::vector<float> h_x((size_t) (ncs * nr * n_s));
    std::vector<float> h_w((size_t) (nc  * nr));
    fill_rand(h_x, rng, -1.0f, 1.0f);
    fill_rand(h_w, rng, -0.5f, 0.5f);

    const size_t ctx_size = 16u * 1024u * 1024u;
    struct ggml_init_params ip = { ctx_size, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    GGML_ASSERT(ctx != nullptr);

    struct ggml_tensor * t_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncs, nr, n_s);
    struct ggml_tensor * t_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc,  nr);
    std::memcpy(t_x->data, h_x.data(), h_x.size() * sizeof(float));
    std::memcpy(t_w->data, h_w.data(), h_w.size() * sizeof(float));

    struct ggml_tensor * out = ggml_ssm_conv(ctx, t_x, t_w);
    ggml_set_tree_parents_dilated(out, parents.data(), n_tree, dil);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    GGML_ASSERT(cpu != nullptr);
    ggml_backend_cpu_set_n_threads(cpu, 2);
    const enum ggml_status st = ggml_backend_graph_compute(cpu, gf);
    GGML_ASSERT(st == GGML_STATUS_SUCCESS);

    const float * got = (const float *) out->data;
    float max_diff = 0.0f;

    for (int32_t u = 0; u < n_tree; ++u) {
        std::vector<int32_t> cols((size_t) nc, 0);
        int32_t cur = u;
        int32_t hist_step = 0;
        for (int32_t tap = nc - 1; tap >= 0; --tap) {
            if (cur >= 0) {
                cols[(size_t) tap] = (int32_t) n_hist + cur;
            } else {
                const int32_t hidx = (int32_t) n_hist - 1 - hist_step;
                cols[(size_t) tap] = hidx >= 0 ? hidx : 0;
            }
            if (tap > 0) {
                for (int32_t h = 0; h < dil; ++h) {
                    if (cur >= 0) {
                        cur = parents[(size_t) cur];
                    } else {
                        hist_step++;
                    }
                }
            }
        }

        for (int64_t r = 0; r < nr; ++r) {
            float ref = 0.0f;
            for (int32_t tap = 0; tap < nc; ++tap) {
                ref += h_x[(size_t) r * (size_t) ncs + (size_t) cols[(size_t) tap]] *
                       h_w[(size_t) r * (size_t) nc  + (size_t) tap];
            }
            const float val = got[(size_t) u * (size_t) nr + (size_t) r];
            max_diff = std::max(max_diff, std::fabs(val - ref));
        }
    }

    ggml_backend_free(cpu);
    ggml_free(ctx);

    const bool ok = (max_diff < 1e-5f);
    std::printf("  [SSM_CONV Tree] n=%3d nc=%d dil=%d: max_diff=%.3e [%s]\n",
                n_tree, nc, dil, max_diff, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_eagle_harness() {
    // Realistic descending candidate cumulative probabilities for 64 tree nodes
    std::vector<float> probs(64, 0.0f);
    probs[0] = 1.0f;
    for (int i = 1; i < 64; ++i) {
        probs[(size_t) i] = 0.55f * std::pow(0.92f, (float) (i - 1));
    }

    // 1. Flat-verify high-compute GPU (Blackwell CUDA profile): should pick wide tree (>= 32)
    common_speculative_eagle_harness bw;
    bw.explore_interval = 0;
    bw.observe_draft_ms(1.5);
    bw.observe_verify_ms(8,   4.0);
    bw.observe_verify_ms(16,  4.3);
    bw.observe_verify_ms(32,  4.8);
    bw.observe_verify_ms(64,  5.6);
    bw.observe_verify_ms(128, 7.2);
    const int32_t k_bw = bw.select_tree_size(probs, 64, /*n_active_seqs=*/1);

    // 2. Bandwidth/MoE-steep GPU (Strix Halo profile): should prune tightly (<= 16)
    common_speculative_eagle_harness strix;
    strix.explore_interval = 0;
    strix.observe_draft_ms(4.5);
    strix.observe_verify_ms(8,  28.8);
    strix.observe_verify_ms(16, 48.0);
    strix.observe_verify_ms(32, 82.0);
    strix.observe_verify_ms(64, 150.0);
    const int32_t k_strix = strix.select_tree_size(probs, 64, /*n_active_seqs=*/1);

    // 3. Concurrency scaling: 4 active sequences cap budget to 64/4 = 16
    const int32_t k_conc = bw.select_tree_size(probs, 64, /*n_active_seqs=*/4);

    // 4. Monotonicity enforcement even under noisy inverted measurements
    common_speculative_eagle_harness noisy;
    noisy.observe_verify_ms(8,  12.0);
    noisy.observe_verify_ms(16, 10.0); // inverted noise
    noisy.observe_verify_ms(32, 14.0);
    bool mono_ok = true;
    double prev = noisy.predict_verify_ms(8);
    for (int32_t k = 9; k <= 128; ++k) {
        const double cur = noisy.predict_verify_ms(k);
        if (cur + 1e-9 < prev) {
            mono_ok = false;
            break;
        }
        prev = cur;
    }

    // 5. Periodic exploration probes unmeasured bucket 1 (k=16) on explore_interval boundary
    common_speculative_eagle_harness exp_h;
    exp_h.explore_interval = 4;
    exp_h.observe_draft_ms(2.0);
    exp_h.observe_verify_ms(8, 10.0);
    exp_h.observe_verify_ms(8, 10.0);
    int32_t probed = 0;
    for (int step = 0; step < 4; ++step) {
        probed = exp_h.select_tree_size(probs, 64, 1);
    }

    const bool ok = (k_bw >= 32) && (k_strix <= 16) && (k_conc <= 16) && mono_ok && (probed == 16);
    std::printf("  [EAGLE-Harness] k_bw=%d k_strix=%d k_conc=%d mono=%d probed=%d [%s]\n",
                k_bw, k_strix, k_conc, mono_ok ? 1 : 0, probed, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    std::printf("Running Phase 3 TreeWY / TreeConv / EAGLE-Harness tests (GGML_TREE_MAX_NODES=%d, GGML_MAX_OP_PARAMS=%d)...\n",
                GGML_TREE_MAX_NODES, GGML_MAX_OP_PARAMS);

    bool all_ok = true;
    all_ok &= test_gdn_treewy_case(1,   0, false);
    all_ok &= test_gdn_treewy_case(8,   0, false);
    all_ok &= test_gdn_treewy_case(32,  1, false);
    all_ok &= test_gdn_treewy_case(64,  1, false);
    all_ok &= test_gdn_treewy_case(96,  0, false);
    all_ok &= test_gdn_treewy_case(128, 1, false);
    all_ok &= test_gdn_treewy_case(32,  2, false);
    all_ok &= test_gdn_treewy_case(64,  1, true);

    all_ok &= test_ssm_conv_tree_case(64,  4, 1);
    all_ok &= test_ssm_conv_tree_case(128, 4, 1);
    all_ok &= test_ssm_conv_tree_case(128, 4, 2);
    all_ok &= test_ssm_conv_tree_case(128, 4, 3);

    all_ok &= test_eagle_harness();

    if (!all_ok) {
        std::fprintf(stderr, "FAIL: one or more TreeWY / TreeConv / EAGLE-Harness checks failed\n");
        return 1;
    }
    std::printf("ALL PHASE 3 TESTS PASSED!\n");
    return 0;
}
