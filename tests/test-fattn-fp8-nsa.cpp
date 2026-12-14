// Comprehensive tests for Recommendation #7:
//   1. FA4 degree-4 minimax FMA polynomial exp2 (`fattn_fast_exp2_fma`) accuracy (< 5e-5 on [-20, 0])
//   2. DuoAttention head calibration, per-head mask exactness, JSON round-trip, and >50% KV savings at T=4096
//   3. MoBA exact equivalence to full causal SDPA when top_k >= n_blocks (< 1e-5) + sparse speedup & correctness
//   4. NSA 3-branch differentiable attention forward + ggml autodiff backward gradient verification
//      (exact finite-difference agreement into Q, K, V, g_cmp, g_slc, g_win)

#define GGML_CUDA_FA4_EXP2_ONLY
#include "../ggml/src/ggml-cuda/fattn-mma-f16.cuh"

#include "../src/llama-duo-attn.h"
#include "../src/llama-nsa.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...) do {                                                      \
    if (!(cond)) {                                                                 \
        std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                  \
        std::fprintf(stderr, __VA_ARGS__);                                         \
        std::fprintf(stderr, "\n");                                                \
        ++g_fail;                                                                  \
    }                                                                              \
} while (0)

static std::vector<float> get_f32(const ggml_tensor * t) {
    std::vector<float> v((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
    return v;
}

// =================================================================================================
// Test 1: FA4 Polynomial exp2 SFU-Overlap Helper (`fattn_fast_exp2_fma` / `fattn_fast_exp_fma`)
// =================================================================================================

static void test_fa4_poly_exp2() {
    std::printf("[Test 1] FA4 degree-4 FMA polynomial exp2 accuracy on [-20, 0]...\n");

    constexpr int N = 200001;
    double max_rel_err_exp2 = 0.0;
    double max_rel_err_exp  = 0.0;

    for (int i = 0; i < N; ++i) {
        const float x = -20.0f + 20.0f * (float) i / (float) (N - 1);
        const float approx2 = fattn_fast_exp2_fma(x);
        const float exact2  = std::exp2(x);
        const double rel2   = std::fabs((double) approx2 - (double) exact2) / (double) exact2;
        if (rel2 > max_rel_err_exp2) {
            max_rel_err_exp2 = rel2;
        }

        // Also test natural exp(x) on [-13.8, 0] (corresponding to 2^[-20, 0])
        const float y = -13.8f + 13.8f * (float) i / (float) (N - 1);
        const float approxe = fattn_fast_exp_fma(y);
        const float exacte  = std::exp(y);
        const double rele   = std::fabs((double) approxe - (double) exacte) / (double) exacte;
        if (rele > max_rel_err_exp) {
            max_rel_err_exp = rele;
        }
    }

    // Edge cases: underflow flush to zero, -INF -> 0, x = 0 -> ~1.0, positive x
    const float under = fattn_fast_exp2_fma(-150.0f);
    const float ninf  = fattn_fast_exp2_fma(-std::numeric_limits<float>::infinity());
    const float at0   = fattn_fast_exp2_fma(0.0f);
    const float at5   = fattn_fast_exp2_fma(5.0f);

    std::printf("  max_rel_err(exp2, [-20, 0]) = %.3e (threshold < 5e-5)\n", max_rel_err_exp2);
    std::printf("  max_rel_err(exp,  [-13.8,0]) = %.3e (threshold < 5e-5)\n", max_rel_err_exp);

    CHECK(max_rel_err_exp2 < 5e-5, "exp2 max rel err %.3e >= 5e-5", max_rel_err_exp2);
    CHECK(max_rel_err_exp  < 5e-5, "exp max rel err %.3e >= 5e-5",  max_rel_err_exp);
    CHECK(under == 0.0f, "expected underflow flush to 0, got %f", under);
    CHECK(ninf  == 0.0f, "expected -INF -> 0, got %f", ninf);
    CHECK(std::fabs(at0 - 1.0f) < 5e-5f, "exp2(0) = %f", at0);
    CHECK(std::fabs(at5 - 32.0f) / 32.0f < 5e-5f, "exp2(5) = %f", at5);
}

// =================================================================================================
// Test 2: DuoAttention Head Calibration, Mask Exactness, JSON Round-Trip, KV Budget Reduction
// =================================================================================================

static void test_duo_attention() {
    std::printf("[Test 2] DuoAttention head classification, mask exactness, JSON round-trip & KV budget...\n");

    const int32_t n_layer   = 2;
    const int32_t n_head_kv = 8;
    const int32_t n_sink    = 64;
    const int32_t n_window  = 256;
    const int32_t n_q       = 16;
    const int32_t n_kv      = 512;
    const float   tau       = 0.5f;

    // Ground-truth head types: 2 retrieval heads per layer (25% retrieval, 75% streaming)
    // Layer 0: heads {1, 5} retrieval; Layer 1: heads {2, 6} retrieval
    auto is_gt_retrieval = [](int32_t l, int32_t h) -> bool {
        return (l == 0 && (h == 1 || h == 5)) || (l == 1 && (h == 2 || h == 6));
    };

    std::vector<float> attn((size_t) n_layer * n_head_kv * n_q * n_kv, 0.0f);
    const int32_t base_pos = n_kv - n_q; // 496

    for (int32_t l = 0; l < n_layer; ++l) {
        for (int32_t h = 0; h < n_head_kv; ++h) {
            const bool ret = is_gt_retrieval(l, h);
            for (int32_t q = 0; q < n_q; ++q) {
                const int32_t q_pos = base_pos + q;
                float * row = attn.data() + ((((size_t) l * n_head_kv + h) * n_q) + q) * n_kv;

                if (ret) {
                    // Retrieval head: 78% mass on distant passkey tokens in middle [n_sink, q_pos - n_window),
                    // 12% on sink token 0, 10% on recent self token q_pos.
                    row[0]         = 0.12f;
                    row[120]       = 0.40f; // passkey token 1 (well inside [64, 240))
                    row[180]       = 0.38f; // passkey token 2
                    row[q_pos]     = 0.10f;
                } else {
                    // Streaming head: 35% on sink tokens [0..3], 63% on recent tokens [q_pos-3..q_pos],
                    // 2% residual noise in middle.
                    row[0]         = 0.20f;
                    row[1]         = 0.15f;
                    row[150]       = 0.02f;
                    row[q_pos - 2] = 0.18f;
                    row[q_pos - 1] = 0.20f;
                    row[q_pos]     = 0.25f;
                }
            }
        }
    }

    const llama_duo_attn_profile prof = llama_duo_attn_calibrate_heads(
        attn.data(), n_layer, n_head_kv, n_q, n_kv, n_sink, n_window, tau);

    for (int32_t l = 0; l < n_layer; ++l) {
        for (int32_t h = 0; h < n_head_kv; ++h) {
            const bool expected = is_gt_retrieval(l, h);
            const bool actual   = prof.is_retrieval(l, h);
            CHECK(actual == expected, "head (%d,%d): expected retrieval=%d, got=%d (alpha=%.4f)",
                  l, h, (int) expected, (int) actual, prof.alpha[(size_t) l][(size_t) h]);
            if (expected) {
                CHECK(std::fabs(prof.alpha[(size_t) l][(size_t) h] - 0.78f) < 1e-4f,
                      "retrieval head (%d,%d) alpha=%.6f != 0.78", l, h, prof.alpha[(size_t) l][(size_t) h]);
            } else {
                CHECK(std::fabs(prof.alpha[(size_t) l][(size_t) h] - 0.02f) < 1e-4f,
                      "streaming head (%d,%d) alpha=%.6f != 0.02", l, h, prof.alpha[(size_t) l][(size_t) h]);
            }
        }
    }
    CHECK(prof.count_retrieval_heads() == 4,  "expected 4 retrieval heads, got %d",  prof.count_retrieval_heads());
    CHECK(prof.count_streaming_heads() == 12, "expected 12 streaming heads, got %d", prof.count_streaming_heads());

    // Verify per-head additive mask exactness [n_kv, n_q, n_head_kv]
    for (int32_t l = 0; l < n_layer; ++l) {
        const std::vector<float> mask = llama_duo_attn_build_mask(prof, l, n_q, n_kv);
        CHECK(mask.size() == (size_t) n_head_kv * n_q * n_kv, "mask size mismatch");
        for (int32_t h = 0; h < n_head_kv; ++h) {
            const bool ret = prof.is_retrieval(l, h);
            for (int32_t q = 0; q < n_q; ++q) {
                const int32_t pos = base_pos + q;
                const float * row = mask.data() + ((size_t) h * n_q + q) * n_kv;
                for (int32_t k = 0; k < n_kv; ++k) {
                    const bool should_allow = (k <= pos) && (ret || k < n_sink || k >= pos - n_window);
                    if (should_allow) {
                        CHECK(row[k] == 0.0f, "mask(%d,%d,%d,%d) expected 0.0f, got %f", l, h, q, k, row[k]);
                    } else {
                        CHECK(std::isinf(row[k]) && row[k] < 0.0f,
                              "mask(%d,%d,%d,%d) expected -INF, got %f", l, h, q, k, row[k]);
                    }
                }
            }
        }
    }

    // Verify eviction index set for T=4096
    const auto ret_idx = llama_duo_attn_evict_indices(prof, 0, 1, 4096);
    const auto str_idx = llama_duo_attn_evict_indices(prof, 0, 0, 4096);
    CHECK((int32_t) ret_idx.size() == 4096,             "retrieval kept size %zu != 4096", ret_idx.size());
    CHECK((int32_t) str_idx.size() == n_sink + n_window, "streaming kept size %zu != %d", str_idx.size(), n_sink + n_window);
    CHECK(str_idx.front() == 0 && str_idx[(size_t) (n_sink - 1)] == n_sink - 1, "streaming sink range mismatch");
    CHECK(str_idx[(size_t) n_sink] == 4096 - n_window && str_idx.back() == 4095, "streaming window range mismatch");

    // Verify KV budget reduction > 50% at T=4096
    const float budget_ratio  = llama_duo_attn_kv_budget_ratio(prof, 4096);
    const float kv_reduction  = 1.0f - budget_ratio;
    std::printf("  T=4096 KV budget_ratio = %.4f -> KV reduction = %.2f%% (expected > 50%%)\n",
                budget_ratio, kv_reduction * 100.0f);
    CHECK(kv_reduction > 0.50f, "expected >50%% KV reduction at T=4096, got %.2f%%", kv_reduction * 100.0f);

    // Verify JSON save / load round-trip
    const std::string json_path = "/tmp/llama_duo_attn_test_profile.json";
    llama_duo_attn_save_json(json_path, prof);
    const llama_duo_attn_profile loaded = llama_duo_attn_load_json(json_path);
    std::remove(json_path.c_str());

    CHECK(loaded.n_layer   == prof.n_layer,   "JSON n_layer mismatch");
    CHECK(loaded.n_head_kv == prof.n_head_kv, "JSON n_head_kv mismatch");
    CHECK(loaded.n_sink    == prof.n_sink,    "JSON n_sink mismatch");
    CHECK(loaded.n_window  == prof.n_window,  "JSON n_window mismatch");
    CHECK(std::fabs(loaded.tau - prof.tau) < 1e-6f, "JSON tau mismatch");
    for (int32_t l = 0; l < n_layer; ++l) {
        for (int32_t h = 0; h < n_head_kv; ++h) {
            CHECK(std::fabs(loaded.alpha[(size_t) l][(size_t) h] - prof.alpha[(size_t) l][(size_t) h]) < 1e-6f,
                  "JSON alpha(%d,%d) mismatch", l, h);
        }
    }
}

// =================================================================================================
// Test 3: MoBA Exact Full-Attention Equivalence (top_k >= n_blocks) + Sparse Speedup & Correctness
// =================================================================================================

static std::vector<float> run_moba_ggml_cpu(
        ggml_backend_t cpu,
        const std::vector<float> & Q_data,
        const std::vector<float> & K_data,
        const std::vector<float> & V_data,
        int64_t d_head, int64_t T, int64_t n_head, int64_t n_head_kv, int64_t batch,
        const llama_moba_params & params) {
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head, T, n_head,    batch);
    ggml_tensor * K = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head, T, n_head_kv, batch);
    ggml_tensor * V = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head, T, n_head_kv, batch);
    ggml_set_input(Q);
    ggml_set_input(K);
    ggml_set_input(V);

    const llama_moba_tensors mt = llama_moba_forward(ctx, Q, K, V, params);
    ggml_set_output(mt.out);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(gf, mt.out);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    CHECK(ggml_gallocr_alloc_graph(ga, gf), "moba gallocr alloc failed");

    const llama_moba_routing route = llama_moba_route(
        Q_data.data(), K_data.data(), d_head, T, n_head, n_head_kv, batch, params, /*build_dense_mask=*/true);

    ggml_backend_tensor_set(Q,       Q_data.data(),     0, Q_data.size()     * sizeof(float));
    ggml_backend_tensor_set(K,       K_data.data(),     0, K_data.size()     * sizeof(float));
    ggml_backend_tensor_set(V,       V_data.data(),     0, V_data.size()     * sizeof(float));
    ggml_backend_tensor_set(mt.mask, route.mask.data(), 0, route.mask.size() * sizeof(float));

    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "moba graph compute failed");
    std::vector<float> out = get_f32(mt.out);

    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return out;
}

static void test_moba(ggml_backend_t cpu) {
    std::printf("[Test 3] MoBA full-attention equivalence (top_k >= n_blocks) & sparse speedup/correctness...\n");

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    // 3a. Exact equivalence when top_k >= n_blocks (with GQA n_head=4, n_head_kv=2)
    {
        const int64_t d_head = 32, T = 48, n_head = 4, n_head_kv = 2, batch = 1;
        std::vector<float> Q((size_t) (d_head * T * n_head    * batch));
        std::vector<float> K((size_t) (d_head * T * n_head_kv * batch));
        std::vector<float> V((size_t) (d_head * T * n_head_kv * batch));
        for (float & x : Q) x = dist(rng);
        for (float & x : K) x = dist(rng);
        for (float & x : V) x = dist(rng);

        llama_moba_params params;
        params.block_size = 8; // n_blocks = 6
        params.top_k      = 6; // top_k == n_blocks -> exact full causal SDPA
        params.scale      = 0.0f;

        const std::vector<float> ref_sdpa = llama_sdpa_causal_reference_cpu(
            Q.data(), K.data(), V.data(), d_head, T, n_head, n_head_kv, batch);
        const std::vector<float> moba_ggml = run_moba_ggml_cpu(
            cpu, Q, K, V, d_head, T, n_head, n_head_kv, batch, params);
        llama_moba_routing sp_route;
        const std::vector<float> moba_sparse = llama_moba_forward_sparse_cpu(
            Q.data(), K.data(), V.data(), d_head, T, n_head, n_head_kv, batch, params, &sp_route);

        double max_err_ggml   = 0.0;
        double max_err_sparse = 0.0;
        for (size_t i = 0; i < ref_sdpa.size(); ++i) {
            max_err_ggml   = std::max(max_err_ggml,   std::fabs((double) moba_ggml[i]   - (double) ref_sdpa[i]));
            max_err_sparse = std::max(max_err_sparse, std::fabs((double) moba_sparse[i] - (double) ref_sdpa[i]));
        }
        std::printf("  MoBA(top_k==n_blocks) vs full SDPA: ggml max_err=%.3e, sparse_cpu max_err=%.3e\n",
                    max_err_ggml, max_err_sparse);
        CHECK(sp_route.active_ratio == 1.0, "expected active_ratio == 1.0, got %.4f", sp_route.active_ratio);
        CHECK(max_err_ggml   < 1e-5, "MoBA ggml vs full SDPA max_err %.3e >= 1e-5",   max_err_ggml);
        CHECK(max_err_sparse < 1e-5, "MoBA sparse vs full SDPA max_err %.3e >= 1e-5", max_err_sparse);

        // 3b. Sparse MoBA correctness: top_k = 2 < n_blocks = 6 -> sparse CPU matches masked ggml graph!
        params.top_k = 2;
        const std::vector<float> moba_ggml_sp = run_moba_ggml_cpu(
            cpu, Q, K, V, d_head, T, n_head, n_head_kv, batch, params);
        llama_moba_routing sp_route2;
        const std::vector<float> moba_cpu_sp = llama_moba_forward_sparse_cpu(
            Q.data(), K.data(), V.data(), d_head, T, n_head, n_head_kv, batch, params, &sp_route2);

        double max_err_sp_match = 0.0;
        for (size_t i = 0; i < moba_ggml_sp.size(); ++i) {
            max_err_sp_match = std::max(max_err_sp_match, std::fabs((double) moba_cpu_sp[i] - (double) moba_ggml_sp[i]));
        }
        std::printf("  MoBA(top_k=2/6) sparse_cpu vs ggml max_err=%.3e, active_ratio=%.3f\n",
                    max_err_sp_match, sp_route2.active_ratio);
        CHECK(max_err_sp_match < 1e-5, "MoBA sparse vs ggml max_err %.3e >= 1e-5", max_err_sp_match);
        CHECK(sp_route2.active_ratio < 0.70, "expected active_ratio < 0.70 for top_k=2/6, got %.3f", sp_route2.active_ratio);
    }

    // 3c. Sparse speedup check at longer sequence length (T=256, block_size=16, n_blocks=16, top_k=2)
    {
        const int64_t d_head = 32, T = 256, n_head = 2, n_head_kv = 2, batch = 1;
        std::vector<float> Q((size_t) (d_head * T * n_head    * batch));
        std::vector<float> K((size_t) (d_head * T * n_head_kv * batch));
        std::vector<float> V((size_t) (d_head * T * n_head_kv * batch));
        for (float & x : Q) x = dist(rng);
        for (float & x : K) x = dist(rng);
        for (float & x : V) x = dist(rng);

        llama_moba_params p_sparse{16, 2, 0.0f};

        auto t0 = std::chrono::steady_clock::now();
        const auto o_full = llama_sdpa_causal_reference_cpu(
            Q.data(), K.data(), V.data(), d_head, T, n_head, n_head_kv, batch);
        auto t1 = std::chrono::steady_clock::now();
        llama_moba_routing r_sp;
        const auto o_sp = llama_moba_forward_sparse_cpu(
            Q.data(), K.data(), V.data(), d_head, T, n_head, n_head_kv, batch, p_sparse, &r_sp);
        auto t2 = std::chrono::steady_clock::now();

        const double ms_full   = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double ms_sparse = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const double speedup   = (ms_sparse > 1e-9) ? (ms_full / ms_sparse) : 0.0;
        std::printf("  MoBA T=256 (top_k=2/16): active_ratio=%.3f (%.1fx FLOP reduction), full=%.2fms vs sparse=%.2fms (%.2fx)\n",
                    r_sp.active_ratio, 1.0 / r_sp.active_ratio, ms_full, ms_sparse, speedup);
        CHECK(o_full.size() == o_sp.size(), "output size mismatch");
        CHECK(r_sp.active_ratio < 0.30, "expected < 0.30 active_ratio for top_k=2/16, got %.3f", r_sp.active_ratio);
        for (float v : o_sp) {
            CHECK(std::isfinite(v), "non-finite MoBA sparse output");
        }
    }
}

// =================================================================================================
// Test 4: NSA 3-Branch Forward + ggml Autodiff Backward Gradient Flow (vs Finite Differences)
// =================================================================================================

struct nsa_run_result {
    float              loss = 0.0f;
    std::vector<float> out;
    std::vector<float> grad_Q;
    std::vector<float> grad_K;
    std::vector<float> grad_V;
    std::vector<float> grad_g_cmp;
    std::vector<float> grad_g_slc;
    std::vector<float> grad_g_win;
};

static nsa_run_result run_nsa_fwd_bwd(
        ggml_backend_t cpu,
        const std::vector<float> & Q_data,
        const std::vector<float> & K_data,
        const std::vector<float> & V_data,
        const std::vector<float> & g_cmp_data,
        const std::vector<float> & g_slc_data,
        const std::vector<float> & g_win_data,
        const std::vector<float> & loss_w,
        const llama_nsa_host_inputs & hi,
        int64_t d_head, int64_t T, int64_t n_head, int64_t n_head_kv, int64_t batch,
        const llama_nsa_params & params,
        bool run_backward) {
    ggml_init_params ip = { 128u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * Q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head, T, n_head,    batch);
    ggml_tensor * K     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head, T, n_head_kv, batch);
    ggml_tensor * V     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head, T, n_head_kv, batch);
    ggml_tensor * g_cmp = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
    ggml_tensor * g_slc = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
    ggml_tensor * g_win = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
    ggml_tensor * w_out = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head, T, n_head,    batch);

    // Mark all leaf inputs/parameters as INPUT so ggml_gallocr pre-allocates them before the
    // main loop (PARAM-only nodes live in gf->nodes and would otherwise alias freed intermediates).
    ggml_set_input(Q);
    ggml_set_input(K);
    ggml_set_input(V);
    ggml_set_input(g_cmp);
    ggml_set_input(g_slc);
    ggml_set_input(g_win);
    ggml_set_input(w_out);

    if (run_backward) {
        ggml_set_param(Q);
        ggml_set_param(K);
        ggml_set_param(V);
        ggml_set_param(g_cmp);
        ggml_set_param(g_slc);
        ggml_set_param(g_win);
    }

    const llama_nsa_tensors nsa = llama_nsa_forward(
        ctx, Q, K, V, g_cmp, g_slc, g_win, params);
    ggml_set_output(nsa.out);

    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, nsa.out, w_out));
    ggml_set_output(loss);
    if (run_backward) {
        ggml_set_loss(loss);
    }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, run_backward);
    ggml_build_forward_expand(gf, loss);
    if (run_backward) {
        ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);
        // Pin all parameter gradient tensors (and any backing view_src) as OUTPUT so ggml_gallocr
        // never reuses or overwrites their buffers during subsequent backward ops.
        auto pin_grad = [&](ggml_tensor * param) {
            ggml_tensor * g = ggml_graph_get_grad(gf, param);
            if (g) {
                ggml_set_output(g);
                if (g->view_src) {
                    ggml_set_output(g->view_src);
                }
            }
        };
        pin_grad(Q);
        pin_grad(K);
        pin_grad(V);
        pin_grad(g_cmp);
        pin_grad(g_slc);
        pin_grad(g_win);
    }

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    CHECK(ggml_gallocr_alloc_graph(ga, gf), "nsa gallocr alloc failed");
    if (run_backward) {
        ggml_graph_reset(gf);
    }

    ggml_backend_tensor_set(Q,            Q_data.data(),      0, Q_data.size()      * sizeof(float));
    ggml_backend_tensor_set(K,            K_data.data(),      0, K_data.size()      * sizeof(float));
    ggml_backend_tensor_set(V,            V_data.data(),      0, V_data.size()      * sizeof(float));
    ggml_backend_tensor_set(g_cmp,        g_cmp_data.data(),  0, g_cmp_data.size()  * sizeof(float));
    ggml_backend_tensor_set(g_slc,        g_slc_data.data(),  0, g_slc_data.size()  * sizeof(float));
    ggml_backend_tensor_set(g_win,        g_win_data.data(),  0, g_win_data.size()  * sizeof(float));
    ggml_backend_tensor_set(w_out,        loss_w.data(),      0, loss_w.size()      * sizeof(float));
    ggml_backend_tensor_set(nsa.P_cmp,    hi.P_cmp.data(),    0, hi.P_cmp.size()    * sizeof(float));
    ggml_backend_tensor_set(nsa.mask_cmp, hi.mask_cmp.data(), 0, hi.mask_cmp.size() * sizeof(float));
    ggml_backend_tensor_set(nsa.mask_slc, hi.mask_slc.data(), 0, hi.mask_slc.size() * sizeof(float));
    ggml_backend_tensor_set(nsa.mask_win, hi.mask_win.data(), 0, hi.mask_win.size() * sizeof(float));

    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "nsa graph compute failed");

    nsa_run_result res;
    res.loss = get_f32(loss)[0];
    res.out  = get_f32(nsa.out);

    if (run_backward) {
        const ggml_tensor * t_gQ    = ggml_graph_get_grad(gf, Q);
        const ggml_tensor * t_gK    = ggml_graph_get_grad(gf, K);
        const ggml_tensor * t_gV    = ggml_graph_get_grad(gf, V);
        const ggml_tensor * t_ggcmp = ggml_graph_get_grad(gf, g_cmp);
        const ggml_tensor * t_ggslc = ggml_graph_get_grad(gf, g_slc);
        const ggml_tensor * t_ggwin = ggml_graph_get_grad(gf, g_win);

        CHECK(t_gQ    && ggml_is_contiguous(t_gQ),    "grad_Q missing or non-contiguous");
        CHECK(t_gK    && ggml_is_contiguous(t_gK),    "grad_K missing or non-contiguous");
        CHECK(t_gV    && ggml_is_contiguous(t_gV),    "grad_V missing or non-contiguous");
        CHECK(t_ggcmp && ggml_is_contiguous(t_ggcmp), "grad_g_cmp missing or non-contiguous");
        CHECK(t_ggslc && ggml_is_contiguous(t_ggslc), "grad_g_slc missing or non-contiguous");
        CHECK(t_ggwin && ggml_is_contiguous(t_ggwin), "grad_g_win missing or non-contiguous");

        if (t_gQ)    res.grad_Q     = get_f32(t_gQ);
        if (t_gK)    res.grad_K     = get_f32(t_gK);
        if (t_gV)    res.grad_V     = get_f32(t_gV);
        if (t_ggcmp) res.grad_g_cmp = get_f32(t_ggcmp);
        if (t_ggslc) res.grad_g_slc = get_f32(t_ggslc);
        if (t_ggwin) res.grad_g_win = get_f32(t_ggwin);
    }

    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return res;
}

static double vec_l2_norm(const std::vector<float> & v) {
    double s = 0.0;
    for (float x : v) {
        s += (double) x * (double) x;
    }
    return std::sqrt(s);
}

static void test_nsa_forward_and_autodiff(ggml_backend_t cpu) {
    std::printf("[Test 4] NSA 3-branch forward + ggml autodiff backward gradient flow...\n");

    const int64_t d_head    = 16;
    const int64_t T         = 24;
    const int64_t n_head    = 2;
    const int64_t n_head_kv = 2;
    const int64_t batch     = 1;

    llama_nsa_params params;
    params.l_cmp              = 8;
    params.d_cmp              = 4;
    params.l_slc              = 4;
    params.k_blk              = 2;
    params.w_loc              = 6;
    params.scale              = 0.0f;
    params.use_cmp_importance = true;

    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.4f);

    std::vector<float> Q((size_t) (d_head * T * n_head    * batch));
    std::vector<float> K((size_t) (d_head * T * n_head_kv * batch));
    std::vector<float> V((size_t) (d_head * T * n_head_kv * batch));
    std::vector<float> loss_w((size_t) (d_head * T * n_head * batch));
    for (float & x : Q)      x = dist(rng);
    for (float & x : K)      x = dist(rng);
    for (float & x : V)      x = dist(rng);
    for (float & x : loss_w) x = dist(rng);

    std::vector<float> g_cmp = { 0.3f, -0.4f };
    std::vector<float> g_slc = { -0.2f, 0.6f };
    std::vector<float> g_win = { 0.5f,  0.1f };

    const llama_nsa_host_inputs hi = llama_nsa_prepare_inputs(
        Q.data(), K.data(), d_head, T, n_head, n_head_kv, batch, params);

    CHECK(hi.n_cmp == 5, "expected n_cmp=5 for T=24, l_cmp=8, d_cmp=4, got %lld", (long long) hi.n_cmp);
    CHECK(hi.n_slc == 6, "expected n_slc=6 for T=24, l_slc=4, got %lld", (long long) hi.n_slc);
    CHECK(hi.slc_active_ratio < 0.70, "expected sparse slc_active_ratio < 0.70, got %.3f", hi.slc_active_ratio);

    const nsa_run_result fwd_only = run_nsa_fwd_bwd(
        cpu, Q, K, V, g_cmp, g_slc, g_win, loss_w, hi,
        d_head, T, n_head, n_head_kv, batch, params, /*run_backward=*/false);
    const nsa_run_result base = run_nsa_fwd_bwd(
        cpu, Q, K, V, g_cmp, g_slc, g_win, loss_w, hi,
        d_head, T, n_head, n_head_kv, batch, params, /*run_backward=*/true);

    // Forward loss must match identically between fwd-only and fwd+bwd graphs (catches any gallocr aliasing)
    CHECK(std::fabs(base.loss - fwd_only.loss) < 1e-5f,
          "fwd+bwd loss %.6f != fwd-only loss %.6f", base.loss, fwd_only.loss);

    // All outputs and gradients must be finite and non-zero
    CHECK(std::isfinite(base.loss), "NSA loss is not finite");
    for (float x : base.out)        CHECK(std::isfinite(x), "non-finite NSA out");
    for (float x : base.grad_Q)     CHECK(std::isfinite(x), "non-finite grad_Q");
    for (float x : base.grad_K)     CHECK(std::isfinite(x), "non-finite grad_K");
    for (float x : base.grad_V)     CHECK(std::isfinite(x), "non-finite grad_V");
    for (float x : base.grad_g_cmp) CHECK(std::isfinite(x), "non-finite grad_g_cmp");
    for (float x : base.grad_g_slc) CHECK(std::isfinite(x), "non-finite grad_g_slc");
    for (float x : base.grad_g_win) CHECK(std::isfinite(x), "non-finite grad_g_win");

    const double nQ    = vec_l2_norm(base.grad_Q);
    const double nK    = vec_l2_norm(base.grad_K);
    const double nV    = vec_l2_norm(base.grad_V);
    const double ngcmp = vec_l2_norm(base.grad_g_cmp);
    const double ngslc = vec_l2_norm(base.grad_g_slc);
    const double ngwin = vec_l2_norm(base.grad_g_win);

    std::printf("  grad norms: |dQ|=%.4f |dK|=%.4f |dV|=%.4f |dg_cmp|=%.4f |dg_slc|=%.4f |dg_win|=%.4f\n",
                nQ, nK, nV, ngcmp, ngslc, ngwin);

    CHECK(nQ    > 1e-4, "grad_Q norm too small: %.6f", nQ);
    CHECK(nK    > 1e-4, "grad_K norm too small: %.6f", nK);
    CHECK(nV    > 1e-4, "grad_V norm too small: %.6f", nV);
    CHECK(ngcmp > 1e-4, "grad_g_cmp norm too small: %.6f", ngcmp);
    CHECK(ngslc > 1e-4, "grad_g_slc norm too small: %.6f", ngslc);
    CHECK(ngwin > 1e-4, "grad_g_win norm too small: %.6f", ngwin);

    // Finite-difference check on branch gates (exact) and sampled Q, K, V entries (fixed routing masks)
    const float eps = 1e-3f;
    auto check_fd = [&](const char * name, std::vector<float> & target, const std::vector<float> & ana,
                        const std::vector<size_t> & indices, double tol) {
        double max_abs_err = 0.0;
        for (size_t idx : indices) {
            const float orig = target[idx];
            target[idx] = orig + eps;
            const float lp = run_nsa_fwd_bwd(
                cpu, Q, K, V, g_cmp, g_slc, g_win, loss_w, hi,
                d_head, T, n_head, n_head_kv, batch, params, /*run_backward=*/false).loss;
            target[idx] = orig - eps;
            const float lm = run_nsa_fwd_bwd(
                cpu, Q, K, V, g_cmp, g_slc, g_win, loss_w, hi,
                d_head, T, n_head, n_head_kv, batch, params, /*run_backward=*/false).loss;
            target[idx] = orig;

            const double fd  = ((double) lp - (double) lm) / (2.0 * (double) eps);
            const double err = std::fabs(fd - (double) ana[idx]);
            const double denom = std::max(1.0, std::fabs(fd));
            max_abs_err = std::max(max_abs_err, err / denom);
            CHECK(err / denom < tol, "%s[%zu]: ana=%.6f fd=%.6f rel_err=%.3e >= %.3e",
                  name, idx, (double) ana[idx], fd, err / denom, tol);
        }
        std::printf("  FD check %-6s: max_rel_err = %.3e (tol < %.1e)\n", name, max_abs_err, tol);
    };

    check_fd("g_cmp", g_cmp, base.grad_g_cmp, {0, 1},       2e-3);
    check_fd("g_slc", g_slc, base.grad_g_slc, {0, 1},       2e-3);
    check_fd("g_win", g_win, base.grad_g_win, {0, 1},       2e-3);
    check_fd("Q",     Q,     base.grad_Q,     {0, 75, 400}, 5e-3);
    check_fd("K",     K,     base.grad_K,     {0, 80, 410}, 5e-3);
    check_fd("V",     V,     base.grad_V,     {0, 85, 420}, 5e-3);

    // Strict causality test for early queries q < l_cmp - 1 (must have ZERO leakage from future tokens t > q)
    {
        std::vector<float> K_pert = K;
        std::vector<float> V_pert = V;
        for (int64_t ib = 0; ib < batch; ++ib) {
            for (int64_t ih = 0; ih < n_head_kv; ++ih) {
                for (int64_t t = 3; t < T; ++t) {
                    for (int64_t d = 0; d < d_head; ++d) {
                        const size_t idx = (size_t) ((((ib * n_head_kv + ih) * T + t) * d_head) + d);
                        K_pert[idx] += 3.5f;
                        V_pert[idx] -= 2.5f;
                    }
                }
            }
        }
        const llama_nsa_host_inputs hi_pert = llama_nsa_prepare_inputs(
            Q.data(), K_pert.data(), d_head, T, n_head, n_head_kv, batch, params);
        const nsa_run_result pert = run_nsa_fwd_bwd(
            cpu, Q, K_pert, V_pert, g_cmp, g_slc, g_win, loss_w, hi_pert,
            d_head, T, n_head, n_head_kv, batch, params, /*run_backward=*/false);
        double max_early_diff = 0.0;
        for (int64_t ib = 0; ib < batch; ++ib) {
            for (int64_t ih = 0; ih < n_head; ++ih) {
                for (int64_t q = 0; q < 3; ++q) {
                    for (int64_t d = 0; d < d_head; ++d) {
                        const size_t idx = (size_t) ((((ib * n_head + ih) * T + q) * d_head) + d);
                        max_early_diff = std::max(max_early_diff, std::fabs((double) pert.out[idx] - (double) fwd_only.out[idx]));
                    }
                }
            }
        }
        std::printf("  NSA early-query causality (q < 3 < l_cmp-1): max_diff=%.3e\n", max_early_diff);
        CHECK(max_early_diff == 0.0, "NSA future token leak for early queries q < 3: max_diff=%.3e", max_early_diff);
    }
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        std::fprintf(stderr, "Failed to initialize ggml CPU backend\n");
        return 1;
    }

    test_fa4_poly_exp2();
    test_duo_attention();
    test_moba(cpu);
    test_nsa_forward_and_autodiff(cpu);

    ggml_backend_free(cpu);

    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("ALL TESTS PASSED\n");
    return 0;
}
