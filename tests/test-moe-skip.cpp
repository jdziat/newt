// Unit & integration tests for Training-Free Dynamic MoE-Skip (Top-P / Beta Expert Skipping).
//
// Covers:
//   1. CPU reference `llama_moe_skip_filter_f32`:
//      - top_p cutoff, skip_beta cutoff, min_k floor, exact renormalization
//        (both normalized softmax and unnormalized sigmoid weights),
//      - unsorted input robustness, disabled pass-through, env parsing, runtime config, atomic telemetry.
//   2. CPU + GPU `GGML_OP_MUL_MAT_ID` sentinel `exp_id = -1` safety across
//      `GGML_TYPE_Q4_K` and `GGML_TYPE_Q8_0` for `n_tok = 1` (MMVQ) and `n_tok = 4` (MMQ):
//      - exact 0.0f output for skipped slots (pre-poisoned dst buffer),
//      - bit-exact match for active slots vs baseline.
//   3. GPU fused `topk_moe` with MoE-Skip enabled vs CPU reference:
//      - top_p=0.90, skip_beta=0.08, min_k=2 across n_expert=64/256, k=8, n_tok=1/4,
//      - softmax+norm, unnormalized sigmoid, sigmoid+prob_bias+norm+scale, renormalize=true/false.

#include "llama-moe-skip.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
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

using set_cuda_moe_skip_fn    = void (*)(float top_p, float skip_beta, int32_t min_k, bool renormalize);
using get_cuda_moe_skip_gen_fn = uint64_t (*)(void);
using is_cuda_moe_skip_act_fn  = bool (*)(void);

template <typename Fn>
static Fn resolve_cuda_symbol(const char * name) {
    const size_t n_regs = ggml_backend_reg_count();
    for (size_t i = 0; i < n_regs; ++i) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        void * sym = ggml_backend_reg_get_proc_address(reg, name);
        if (sym != nullptr) {
            Fn fn = nullptr;
            std::memcpy(&fn, &sym, sizeof(fn));
            return fn;
        }
    }
    return nullptr;
}

static set_cuda_moe_skip_fn resolve_cuda_moe_skip_setter() {
    return resolve_cuda_symbol<set_cuda_moe_skip_fn>("ggml_cuda_moe_skip_set_runtime");
}

static get_cuda_moe_skip_gen_fn resolve_cuda_moe_skip_gen() {
    return resolve_cuda_symbol<get_cuda_moe_skip_gen_fn>("ggml_cuda_moe_skip_get_generation");
}

static is_cuda_moe_skip_act_fn resolve_cuda_moe_skip_is_active() {
    return resolve_cuda_symbol<is_cuda_moe_skip_act_fn>("ggml_cuda_moe_skip_is_active");
}

static bool approx_eq(float a, float b, float tol = 1e-5f) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

// -----------------------------------------------------------------------------
// 1. CPU reference tests for llama_moe_skip_filter_f32 & config/telemetry
// -----------------------------------------------------------------------------

static void test_config_and_telemetry() {
    std::printf("[test] config defaults, runtime setter/getter, env parsing, telemetry\n");

    const llama_moe_skip_config def = llama_moe_skip_config_default();
    CHECK(def.top_p == 0.0f, "default top_p expected 0, got %f", def.top_p);
    CHECK(def.skip_beta == 0.0f, "default skip_beta expected 0, got %f", def.skip_beta);
    CHECK(def.min_k == 1, "default min_k expected 1, got %d", def.min_k);
    CHECK(def.renormalize, "default renormalize expected true");
    CHECK(!def.enabled, "default enabled expected false");
    CHECK(!llama_moe_skip_is_active(&def), "default config must be inactive");

    llama_moe_skip_config custom{ 0.92f, 0.05f, 2, true, true };
    llama_moe_skip_set_config(&custom);
    const llama_moe_skip_config got = llama_moe_skip_get_config();
    CHECK(approx_eq(got.top_p, 0.92f, 1e-7f), "runtime top_p mismatch");
    CHECK(approx_eq(got.skip_beta, 0.05f, 1e-7f), "runtime skip_beta mismatch");
    CHECK(got.min_k == 2, "runtime min_k mismatch");
    CHECK(got.renormalize, "runtime renormalize mismatch");
    CHECK(got.enabled && llama_moe_skip_is_active(&got), "runtime config expected active");

#if defined(__linux__) || defined(__APPLE__)
    setenv("LLAMA_MOE_TOP_P", "0.88", 1);
    setenv("LLAMA_MOE_SKIP_BETA", "0.07", 1);
    setenv("LLAMA_MOE_MIN_K", "3", 1);
    setenv("LLAMA_MOE_SKIP_RENORM", "0", 1);
    const llama_moe_skip_config env_cfg = llama_moe_skip_config_from_env();
    CHECK(approx_eq(env_cfg.top_p, 0.88f, 1e-6f), "env top_p mismatch: %f", env_cfg.top_p);
    CHECK(approx_eq(env_cfg.skip_beta, 0.07f, 1e-6f), "env skip_beta mismatch: %f", env_cfg.skip_beta);
    CHECK(env_cfg.min_k == 3, "env min_k mismatch: %d", env_cfg.min_k);
    CHECK(!env_cfg.renormalize, "env renormalize expected false");
    CHECK(env_cfg.enabled, "env config expected enabled");
    unsetenv("LLAMA_MOE_TOP_P");
    unsetenv("LLAMA_MOE_SKIP_BETA");
    unsetenv("LLAMA_MOE_MIN_K");
    unsetenv("LLAMA_MOE_SKIP_RENORM");
#endif

    llama_moe_skip_set_config(nullptr);
    CHECK(!llama_moe_skip_is_active(&def), "reset config should be inactive");
    const llama_moe_skip_config reset_cfg = llama_moe_skip_get_config();
    CHECK(!reset_cfg.enabled, "set_config(nullptr) must disable");

    llama_moe_skip_reset_stats();
    llama_moe_skip_record_stats(100, 35);
    llama_moe_skip_record_stats(20, 5);
    const llama_moe_skip_stats st = llama_moe_skip_get_stats();
    CHECK(st.total_slots == 120, "stats total_slots expected 120, got %llu", (unsigned long long) st.total_slots);
    CHECK(st.skipped_slots == 40, "stats skipped_slots expected 40, got %llu", (unsigned long long) st.skipped_slots);
    CHECK(std::fabs(llama_moe_skip_skip_rate(st) - (40.0 / 120.0)) < 1e-12, "skip_rate mismatch");
    llama_moe_skip_reset_stats();
}

static void test_cpu_filter_reference() {
    std::printf("[test] CPU reference llama_moe_skip_filter_f32\n");

    // (a) Disabled pass-through
    {
        std::vector<int32_t> ids = { 3, 7, 1, 9, 2, 5 };
        std::vector<float>   w   = { 0.50f, 0.30f, 0.12f, 0.05f, 0.02f, 0.01f };
        const auto           ids_orig = ids;
        const auto           w_orig   = w;

        llama_moe_skip_config cfg = llama_moe_skip_config_default();
        cfg.top_p   = 0.90f;
        cfg.enabled = false;
        const uint64_t skipped = llama_moe_skip_filter_f32(ids.data(), w.data(), 6, 1, &cfg);
        CHECK(skipped == 0, "disabled filter skipped %llu slots", (unsigned long long) skipped);
        CHECK(ids == ids_orig && w == w_orig, "disabled filter modified inputs");
    }

    // (b) Top-P cutoff + exact renormalization (normalized softmax)
    {
        std::vector<int32_t> ids = { 10, 20, 30, 40, 50, 60 };
        std::vector<float>   w   = { 0.50f, 0.30f, 0.12f, 0.05f, 0.02f, 0.01f };
        // cum: 0.50 (<0.90), 0.80 (<0.90), 0.92 (>=0.90) -> keep 3, skip 3
        llama_moe_skip_config cfg{ 0.90f, 0.0f, 1, true, true };
        const uint64_t skipped = llama_moe_skip_filter_f32(ids.data(), w.data(), 6, 1, &cfg);
        CHECK(skipped == 3, "top_p expected 3 skipped, got %llu", (unsigned long long) skipped);
        CHECK(ids[0] == 10 && ids[1] == 20 && ids[2] == 30, "top_p kept wrong ids");
        CHECK(ids[3] == -1 && ids[4] == -1 && ids[5] == -1, "top_p skipped ids must be -1");
        CHECK(w[3] == 0.0f && w[4] == 0.0f && w[5] == 0.0f, "top_p skipped weights must be 0.0f");
        const float sum = w[0] + w[1] + w[2];
        CHECK(approx_eq(sum, 1.0f, 1e-6f), "top_p renorm sum expected 1.0, got %f", sum);
        CHECK(approx_eq(w[0], 0.50f / 0.92f, 1e-6f), "top_p renorm w[0] mismatch");
        CHECK(approx_eq(w[1], 0.30f / 0.92f, 1e-6f), "top_p renorm w[1] mismatch");
        CHECK(approx_eq(w[2], 0.12f / 0.92f, 1e-6f), "top_p renorm w[2] mismatch");
    }

    // (c) Skip-Beta cutoff
    {
        std::vector<int32_t> ids = { 0, 1, 2, 3, 4, 5 };
        std::vector<float>   w   = { 0.60f, 0.25f, 0.08f, 0.04f, 0.02f, 0.01f };
        // beta=0.10 => thresh = 0.06 => keep 0.60, 0.25, 0.08 (sum 0.93); skip 0.04, 0.02, 0.01
        llama_moe_skip_config cfg{ 0.0f, 0.10f, 1, true, true };
        const uint64_t skipped = llama_moe_skip_filter_f32(ids.data(), w.data(), 6, 1, &cfg);
        CHECK(skipped == 3, "skip_beta expected 3 skipped, got %llu", (unsigned long long) skipped);
        CHECK(ids[0] == 0 && ids[1] == 1 && ids[2] == 2, "skip_beta kept wrong ids");
        CHECK(ids[3] == -1 && ids[4] == -1 && ids[5] == -1, "skip_beta skipped ids must be -1");
        CHECK(w[3] == 0.0f && w[4] == 0.0f && w[5] == 0.0f, "skip_beta skipped weights must be 0");
        CHECK(approx_eq(w[0] + w[1] + w[2], 1.0f, 1e-6f), "skip_beta renorm sum expected 1.0");
    }

    // (d) min_k floor enforcement & clamp min_k > k
    {
        std::vector<int32_t> ids = { 4, 5, 6, 7, 8 };
        std::vector<float>   w   = { 0.96f, 0.01f, 0.01f, 0.01f, 0.01f };
        llama_moe_skip_config cfg{ 0.50f, 0.50f, 3, true, true };
        const uint64_t skipped = llama_moe_skip_filter_f32(ids.data(), w.data(), 5, 1, &cfg);
        CHECK(skipped == 2, "min_k=3 expected 2 skipped, got %llu", (unsigned long long) skipped);
        CHECK(ids[0] == 4 && ids[1] == 5 && ids[2] == 6, "min_k=3 must keep top 3");
        CHECK(ids[3] == -1 && ids[4] == -1, "min_k=3 must skip remaining 2");
        CHECK(approx_eq(w[0] + w[1] + w[2], 1.0f, 1e-6f), "min_k=3 renorm sum mismatch");

        // min_k > k keeps all slots untouched
        std::vector<int32_t> ids2 = { 1, 2, 3 };
        std::vector<float>   w2   = { 0.98f, 0.01f, 0.01f };
        llama_moe_skip_config cfg2{ 0.50f, 0.50f, 10, true, true };
        const uint64_t skipped2 = llama_moe_skip_filter_f32(ids2.data(), w2.data(), 3, 1, &cfg2);
        CHECK(skipped2 == 0, "min_k > k must skip 0, got %llu", (unsigned long long) skipped2);
        CHECK(w2[0] == 0.98f && w2[1] == 0.01f && w2[2] == 0.01f, "no-skip path must not alter weights");
    }

    // (e) Unnormalized sigmoid weights preserve original total scale (renorm=true vs renorm=false)
    {
        std::vector<int32_t> ids = { 2, 9, 14, 21, 33, 44 };
        std::vector<float>   w   = { 0.82f, 0.64f, 0.41f, 0.05f, 0.02f, 0.01f };
        const float orig_sum     = 0.82f + 0.64f + 0.41f + 0.05f + 0.02f + 0.01f; // 1.95
        const float kept_sum_raw = 0.82f + 0.64f + 0.41f;                         // 1.87

        auto ids_no_renorm = ids;
        auto w_no_renorm   = w;

        llama_moe_skip_config cfg_renorm{ 0.0f, 0.10f, 1, true, true };
        const uint64_t s1 = llama_moe_skip_filter_f32(ids.data(), w.data(), 6, 1, &cfg_renorm);
        CHECK(s1 == 3, "sigmoid renorm expected 3 skipped, got %llu", (unsigned long long) s1);
        const float new_sum = w[0] + w[1] + w[2];
        CHECK(approx_eq(new_sum, orig_sum, 1e-5f), "sigmoid renorm must preserve orig_sum=%f, got %f", orig_sum, new_sum);
        CHECK(approx_eq(w[0], 0.82f * (orig_sum / kept_sum_raw), 1e-6f), "sigmoid renorm w[0] mismatch");
        CHECK(w[3] == 0.0f && w[4] == 0.0f && w[5] == 0.0f, "sigmoid skipped weights must be 0");

        llama_moe_skip_config cfg_noren{ 0.0f, 0.10f, 1, false, true };
        const uint64_t s2 = llama_moe_skip_filter_f32(ids_no_renorm.data(), w_no_renorm.data(), 6, 1, &cfg_noren);
        CHECK(s2 == 3, "sigmoid no-renorm expected 3 skipped");
        CHECK(w_no_renorm[0] == 0.82f && w_no_renorm[1] == 0.64f && w_no_renorm[2] == 0.41f,
              "renormalize=false must keep weights unscaled");
        CHECK(w_no_renorm[3] == 0.0f && w_no_renorm[4] == 0.0f && w_no_renorm[5] == 0.0f,
              "renormalize=false skipped weights must be 0");
    }

    // (f) Unsorted input robustness across multiple tokens
    {
        const int32_t k      = 8;
        const int32_t n_tok  = 4;
        std::mt19937  rng(12345);

        std::vector<int32_t> ids_sorted(k * n_tok);
        std::vector<float>   w_sorted(k * n_tok);
        std::vector<int32_t> ids_unsorted(k * n_tok);
        std::vector<float>   w_unsorted(k * n_tok);
        std::vector<std::vector<int32_t>> perms(n_tok, std::vector<int32_t>(k));

        for (int32_t t = 0; t < n_tok; ++t) {
            std::vector<float> vals = { 0.48f, 0.24f, 0.13f, 0.07f, 0.035f, 0.025f, 0.012f, 0.008f };
            for (int32_t j = 0; j < k; ++j) {
                ids_sorted[t * k + j] = t * 16 + j;
                w_sorted[t * k + j]   = vals[j] * (1.0f + 0.1f * (float) t);
                perms[t][j]           = j;
            }
            std::shuffle(perms[t].begin(), perms[t].end(), rng);
            for (int32_t j = 0; j < k; ++j) {
                const int32_t src = perms[t][j];
                ids_unsorted[t * k + j] = ids_sorted[t * k + src];
                w_unsorted[t * k + j]   = w_sorted[t * k + src];
            }
        }

        llama_moe_skip_config cfg{ 0.90f, 0.08f, 2, true, true };
        const uint64_t skip_s = llama_moe_skip_filter_f32(ids_sorted.data(), w_sorted.data(), k, n_tok, &cfg);
        const uint64_t skip_u = llama_moe_skip_filter_f32(ids_unsorted.data(), w_unsorted.data(), k, n_tok, &cfg);
        CHECK(skip_s > 0 && skip_s == skip_u, "unsorted skip count mismatch: sorted=%llu unsorted=%llu",
              (unsigned long long) skip_s, (unsigned long long) skip_u);

        for (int32_t t = 0; t < n_tok; ++t) {
            for (int32_t j = 0; j < k; ++j) {
                const int32_t src = perms[t][j];
                CHECK(ids_unsorted[t * k + j] == ids_sorted[t * k + src],
                      "unsorted id mismatch at tok=%d slot=%d", t, j);
                CHECK(approx_eq(w_unsorted[t * k + j], w_sorted[t * k + src], 1e-6f),
                      "unsorted weight mismatch at tok=%d slot=%d (%f vs %f)",
                      t, j, w_unsorted[t * k + j], w_sorted[t * k + src]);
            }
        }
    }

    // (g) NaN and non-finite router weight robustness (strict weak ordering + clean skipping)
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();

        // Mixed finite + NaN + +/-Inf in unsorted order
        std::vector<int32_t> ids = { 10, 20, 30, 40, 50, 60, 70 };
        std::vector<float>   w   = { qnan, 0.30f, pinf, 0.55f, 0.04f, ninf, 0.11f };
        // Finite weights sorted descending: 0.55 (slot 3), 0.30 (slot 1), 0.11 (slot 6), 0.04 (slot 4)
        // finite total_w = 1.00; top_p=0.90 -> keep 0.55, 0.30, 0.11 (cum 0.96 >= 0.90), skip 0.04 + 3 non-finite
        llama_moe_skip_config cfg{ 0.90f, 0.10f, 2, true, true };
        const uint64_t skipped = llama_moe_skip_filter_f32(ids.data(), w.data(), 7, 1, &cfg);
        CHECK(skipped == 4, "NaN/Inf mixed case expected 4 skipped, got %llu", (unsigned long long) skipped);
        CHECK(ids[0] == -1 && w[0] == 0.0f, "leading NaN slot must be skipped with 0.0f");
        CHECK(ids[2] == -1 && w[2] == 0.0f, "+Inf slot must be skipped with 0.0f");
        CHECK(ids[5] == -1 && w[5] == 0.0f, "-Inf slot must be skipped with 0.0f");
        CHECK(ids[4] == -1 && w[4] == 0.0f, "low finite weight slot must be skipped");
        CHECK(ids[3] == 40 && ids[1] == 20 && ids[6] == 70, "finite top-3 slots must be preserved");
        const float finite_sum = w[3] + w[1] + w[6];
        CHECK(approx_eq(finite_sum, 1.0f, 1e-6f), "NaN/Inf renorm sum expected 1.0, got %f", finite_sum);
        for (size_t i = 0; i < w.size(); ++i) {
            CHECK(std::isfinite(w[i]), "output weight[%zu] must be finite, got %f", i, w[i]);
        }

        // All-NaN weights: zero crash/UB, all cleanly skipped to -1 / 0.0f
        std::vector<int32_t> all_nan_ids = { 1, 2, 3, 4 };
        std::vector<float>   all_nan_w   = { qnan, qnan, qnan, qnan };
        const uint64_t nan_skipped = llama_moe_skip_filter_f32(all_nan_ids.data(), all_nan_w.data(), 4, 1, &cfg);
        CHECK(nan_skipped == 4, "all-NaN case expected 4 skipped, got %llu", (unsigned long long) nan_skipped);
        for (size_t i = 0; i < 4; ++i) {
            CHECK(all_nan_ids[i] == -1 && all_nan_w[i] == 0.0f, "all-NaN slot %zu must be (-1, 0.0f)", i);
        }

        // Large k=32 with interleaved NaNs to exercise std::sort introsort partitioning
        std::vector<int32_t> big_ids(32);
        std::vector<float>   big_w(32);
        for (int32_t i = 0; i < 32; ++i) {
            big_ids[i] = i + 100;
            big_w[i]   = (i % 3 == 0) ? qnan : (0.01f * (float) (32 - i));
        }
        const uint64_t big_skipped = llama_moe_skip_filter_f32(big_ids.data(), big_w.data(), 32, 1, &cfg);
        CHECK(big_skipped >= 11, "k=32 NaN stress case must skip at least all 11 NaNs, got %llu",
              (unsigned long long) big_skipped);
        for (int32_t i = 0; i < 32; ++i) {
            CHECK(std::isfinite(big_w[i]), "k=32 NaN stress output[%d] must be finite", i);
            if (i % 3 == 0) {
                CHECK(big_ids[i] == -1 && big_w[i] == 0.0f, "k=32 NaN slot %d must be skipped", i);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2. CPU + GPU MUL_MAT_ID sentinel (exp_id = -1) safety test
// -----------------------------------------------------------------------------

static void run_mul_mat_id_sentinel_case(
        ggml_backend_t backend,
        const char *   backend_name,
        ggml_type      weight_type,
        int64_t        n_tok) {
    const int64_t n_embd   = 256;
    const int64_t n_ff     = 128;
    const int64_t n_expert = 16;
    const int64_t k        = 8;

    std::mt19937                          rng(42 + (unsigned) n_tok + (unsigned) weight_type);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // Prepare quantized expert weights [n_embd, n_ff, n_expert]
    const int64_t n_rows_total = n_ff * n_expert;
    std::vector<float> w_f32((size_t) (n_embd * n_rows_total));
    for (float & v : w_f32) {
        v = dist(rng);
    }
    const size_t       row_bytes = ggml_row_size(weight_type, n_embd);
    std::vector<uint8_t> w_q((size_t) n_rows_total * row_bytes);
    ggml_quantize_chunk(weight_type, w_f32.data(), w_q.data(), 0, n_rows_total, n_embd, nullptr);

    // Prepare activations [n_embd, 1, n_tok]
    std::vector<float> x_f32((size_t) (n_embd * n_tok));
    for (float & v : x_f32) {
        v = dist(rng);
    }

    // Baseline valid IDs [k, n_tok] and masked IDs with -1 sentinels
    std::vector<int32_t> ids_base((size_t) (k * n_tok));
    std::vector<int32_t> ids_skip((size_t) (k * n_tok));
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < k; ++s) {
            const int32_t eid = (int32_t) ((t * 5 + s * 3) % n_expert);
            ids_base[t * k + s] = eid;
            // Token 0: keep 2, skip 6; Token 1: keep 4, skip 4; Token 2: keep 1, skip 7; Token 3: skip ALL (stress test)
            bool skip = false;
            if (t == 0) {
                skip = (s >= 2);
            } else if (t == 1) {
                skip = (s % 2 == 1);
            } else if (t == 2) {
                skip = (s != 0);
            } else {
                skip = true;
            }
            ids_skip[t * k + s] = skip ? -1 : eid;
        }
    }

    auto eval_mmid = [&](const std::vector<int32_t> & ids_host) -> std::vector<float> {
        const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        ggml_init_params params = { ctx_size, nullptr, /*no_alloc=*/true };
        ggml_context * ctx = ggml_init(params);
        GGML_ASSERT(ctx != nullptr);

        ggml_tensor * w   = ggml_new_tensor_3d(ctx, weight_type, n_embd, n_ff, n_expert);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, n_tok);
        ggml_tensor * dst = ggml_mul_mat_id(ctx, w, x, ids);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf != nullptr);

        ggml_backend_tensor_set(w, w_q.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_set(x, x_f32.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(ids, ids_host.data(), 0, ggml_nbytes(ids));

        // Poison dst with NaN before compute to guarantee skipped slots are actively zeroed!
        std::vector<float> poison((size_t) ggml_nelements(dst), std::numeric_limits<float>::quiet_NaN());
        ggml_backend_tensor_set(dst, poison.data(), 0, ggml_nbytes(dst));

        const ggml_status status = ggml_backend_graph_compute(backend, gf);
        CHECK(status == GGML_STATUS_SUCCESS, "%s MUL_MAT_ID (%s, n_tok=%lld) compute failed",
              backend_name, ggml_type_name(weight_type), (long long) n_tok);

        std::vector<float> out((size_t) ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, ggml_nbytes(dst));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return out;
    };

    const std::vector<float> out_base = eval_mmid(ids_base);
    const std::vector<float> out_skip = eval_mmid(ids_skip);

    int skipped_checked = 0;
    int active_checked  = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < k; ++s) {
            const size_t offset = (size_t) ((t * k + s) * n_ff);
            if (ids_skip[t * k + s] < 0) {
                for (int64_t r = 0; r < n_ff; ++r) {
                    const float v = out_skip[offset + (size_t) r];
                    if (v != 0.0f || std::isnan(v)) {
                        CHECK(false, "%s MUL_MAT_ID (%s, n_tok=%lld) skipped slot (t=%lld,s=%lld,r=%lld) expected 0.0f, got %f",
                              backend_name, ggml_type_name(weight_type), (long long) n_tok,
                              (long long) t, (long long) s, (long long) r, v);
                        break;
                    }
                }
                ++skipped_checked;
            } else {
                for (int64_t r = 0; r < n_ff; ++r) {
                    const float v_skip = out_skip[offset + (size_t) r];
                    const float v_base = out_base[offset + (size_t) r];
                    uint32_t b_skip = 0, b_base = 0;
                    std::memcpy(&b_skip, &v_skip, sizeof(float));
                    std::memcpy(&b_base, &v_base, sizeof(float));
                    if (b_skip != b_base) {
                        CHECK(false, "%s MUL_MAT_ID (%s, n_tok=%lld) active slot (t=%lld,s=%lld,r=%lld) bit mismatch: skip=%g (0x%08x) vs base=%g (0x%08x)",
                              backend_name, ggml_type_name(weight_type), (long long) n_tok,
                              (long long) t, (long long) s, (long long) r, v_skip, b_skip, v_base, b_base);
                        break;
                    }
                }
                ++active_checked;
            }
        }
    }
    std::printf("  [ok] %s MUL_MAT_ID type=%s n_tok=%lld (active_slots=%d, skipped_slots=%d)\n",
                backend_name, ggml_type_name(weight_type), (long long) n_tok, active_checked, skipped_checked);
}

static void test_mul_mat_id_sentinels(ggml_backend_t cpu_backend, ggml_backend_t gpu_backend) {
    std::printf("[test] MUL_MAT_ID sentinel exp_id=-1 safety (Q4_K & Q8_0, n_tok=1 & n_tok=4)\n");
    const ggml_type types[2]  = { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 };
    const int64_t   ntoks[2]  = { 1, 4 };

    for (ggml_type tp : types) {
        for (int64_t nt : ntoks) {
            run_mul_mat_id_sentinel_case(cpu_backend, "CPU", tp, nt);
            if (gpu_backend != nullptr) {
                run_mul_mat_id_sentinel_case(gpu_backend, "GPU", tp, nt);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. GPU fused topk_moe with MoE-Skip vs CPU reference
// -----------------------------------------------------------------------------

enum router_mode {
    ROUTER_SOFTMAX_NORM = 0,
    ROUTER_SIGMOID_RAW  = 1,
    ROUTER_SIGMOID_BIAS_NORM_SCALE = 2,
};

static const char * router_mode_name(router_mode m) {
    switch (m) {
        case ROUTER_SOFTMAX_NORM:            return "softmax+norm";
        case ROUTER_SIGMOID_RAW:             return "sigmoid(unnorm)";
        case ROUTER_SIGMOID_BIAS_NORM_SCALE: return "sigmoid+bias+norm+scale";
    }
    return "?";
}

static void run_gpu_topk_moe_case(
        ggml_backend_t       gpu_backend,
        set_cuda_moe_skip_fn set_gpu_skip,
        int64_t              n_expert,
        int64_t              k,
        int64_t              n_tok,
        float                top_p,
        float                skip_beta,
        int32_t              min_k,
        bool                 renormalize,
        router_mode          mode) {
    // Generate peaked logits so MoE-Skip exercises real dynamic skipping on every token.
    std::mt19937 rng(1000u + (unsigned) n_expert + (unsigned) n_tok * 17u + (unsigned) mode * 131u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> logits_host((size_t) (n_expert * n_tok));
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t e = 0; e < n_expert; ++e) {
            logits_host[(size_t) (t * n_expert + e)] = -4.0f + 0.35f * nd(rng);
        }
        // Inject 2-4 peaked experts per token with steep decay so both top_p and skip_beta fire cleanly.
        const int64_t e0 = (t * 13 + 3) % n_expert;
        const int64_t e1 = (t * 13 + 11) % n_expert;
        const int64_t e2 = (t * 13 + 27) % n_expert;
        const int64_t e3 = (t * 13 + 41) % n_expert;
        logits_host[(size_t) (t * n_expert + e0)] =  4.5f;
        logits_host[(size_t) (t * n_expert + e1)] =  3.4f - 0.3f * (float) t;
        logits_host[(size_t) (t * n_expert + e2)] =  2.1f - 0.2f * (float) t;
        logits_host[(size_t) (t * n_expert + e3)] =  0.2f;
    }

    std::vector<float> bias_host((size_t) n_expert, 0.0f);
    if (mode == ROUTER_SIGMOID_BIAS_NORM_SCALE) {
        for (int64_t e = 0; e < n_expert; ++e) {
            bias_host[(size_t) e] = 0.25f * std::sin((float) e * 0.7f);
        }
    }

    auto run_gpu_router = [&](std::vector<int32_t> & out_ids, std::vector<float> & out_weights) {
        const size_t     ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
        ggml_init_params params   = { ctx_size, nullptr, /*no_alloc=*/true };
        ggml_context *   ctx      = ggml_init(params);
        GGML_ASSERT(ctx != nullptr);

        ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_tok);
        ggml_tensor * bias   = nullptr;
        if (mode == ROUTER_SIGMOID_BIAS_NORM_SCALE) {
            bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);
        }

        // Exact subgraph pattern matched by ggml_cuda_topk_moe_fusion:
        ggml_tensor * probs = (mode == ROUTER_SOFTMAX_NORM)
            ? ggml_soft_max(ctx, logits)
            : ggml_sigmoid(ctx, logits);
        ggml_tensor * probs_r = ggml_reshape_3d(ctx, probs, 1, n_expert, n_tok);
        ggml_tensor * sel_in  = bias != nullptr ? ggml_add(ctx, probs, bias) : probs;
        ggml_tensor * sorted  = ggml_argsort(ctx, sel_in, GGML_SORT_ORDER_DESC);
        ggml_tensor * ids     = ggml_view_2d(ctx, sorted, k, n_tok, sorted->nb[1], 0);
        ggml_tensor * weights = ggml_get_rows(ctx, probs_r, ids); // [1, k, n_tok]

        if (mode == ROUTER_SOFTMAX_NORM || mode == ROUTER_SIGMOID_BIAS_NORM_SCALE) {
            weights                  = ggml_reshape_2d(ctx, weights, k, n_tok);
            ggml_tensor * sum_w      = ggml_sum_rows(ctx, weights);
            ggml_tensor * clamped    = ggml_clamp(ctx, sum_w, 6.103515625e-5f, INFINITY);
            weights                  = ggml_div(ctx, weights, clamped);
            weights                  = ggml_reshape_3d(ctx, weights, 1, k, n_tok);
        }
        if (mode == ROUTER_SIGMOID_BIAS_NORM_SCALE) {
            weights = ggml_scale(ctx, weights, 2.5f);
        }

        // Add a trailing DUP node after `weights` (just as a real MoE block consumes `weights` downstream)
        // so `cgraph->nodes` has a valid successor node past the fused `topk_moe` subgraph.
        ggml_tensor * weights_out = ggml_dup(ctx, weights);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        // Expanding `weights_out` visits `probs -> probs_r -> [add] -> argsort -> ids -> get_rows -> ... -> dup`,
        // matching the exact topological order required by `ggml_cuda_topk_moe_fusion`.
        ggml_build_forward_expand(gf, weights_out);
        ggml_set_output(ids);
        ggml_set_output(weights_out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu_backend);
        GGML_ASSERT(buf != nullptr);

        ggml_backend_tensor_set(logits, logits_host.data(), 0, ggml_nbytes(logits));
        if (bias != nullptr) {
            ggml_backend_tensor_set(bias, bias_host.data(), 0, ggml_nbytes(bias));
        }

        const ggml_status status = ggml_backend_graph_compute(gpu_backend, gf);
        CHECK(status == GGML_STATUS_SUCCESS, "GPU topk_moe graph compute failed");

        // `ids` is a strided view into `sorted` [n_expert, n_tok]; read full `sorted` and slice first `k` per token.
        std::vector<int32_t> sorted_host((size_t) (n_expert * n_tok));
        ggml_backend_tensor_get(sorted, sorted_host.data(), 0, ggml_nbytes(sorted));

        out_ids.resize((size_t) (k * n_tok));
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < k; ++s) {
                out_ids[(size_t) (t * k + s)] = sorted_host[(size_t) (t * n_expert + s)];
            }
        }

        out_weights.resize((size_t) (k * n_tok));
        ggml_backend_tensor_get(weights_out, out_weights.data(), 0, ggml_nbytes(weights_out));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    // 1. Baseline with GPU MoE-Skip disabled
    set_gpu_skip(0.0f, 0.0f, 1, true);
    std::vector<int32_t> base_ids;
    std::vector<float>   base_weights;
    run_gpu_router(base_ids, base_weights);

    // 2. Apply CPU reference llama_moe_skip_filter_f32 to baseline output
    std::vector<int32_t>       ref_ids     = base_ids;
    std::vector<float>         ref_weights = base_weights;
    llama_moe_skip_config cfg{ top_p, skip_beta, min_k, renormalize, true };
    const uint64_t ref_skipped = llama_moe_skip_filter_f32(
        ref_ids.data(), ref_weights.data(), (int32_t) k, (int32_t) n_tok, &cfg);
    CHECK(ref_skipped > 0, "test case (%s, E=%lld, T=%lld) did not skip any experts",
          router_mode_name(mode), (long long) n_expert, (long long) n_tok);

    // 3. Run fused GPU topk_moe with MoE-Skip enabled
    set_gpu_skip(top_p, skip_beta, min_k, renormalize);
    std::vector<int32_t> gpu_ids;
    std::vector<float>   gpu_weights;
    run_gpu_router(gpu_ids, gpu_weights);

    // Reset immediately
    set_gpu_skip(0.0f, 0.0f, 1, true);

    uint64_t gpu_skipped = 0;
    float    max_abs_err = 0.0f;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < k; ++s) {
            const size_t idx = (size_t) (t * k + s);
            if (gpu_ids[idx] == -1) {
                ++gpu_skipped;
            }
            CHECK(gpu_ids[idx] == ref_ids[idx],
                  "GPU topk_moe (%s, E=%lld, T=%lld, renorm=%d) id mismatch at (t=%lld,s=%lld): gpu=%d ref=%d",
                  router_mode_name(mode), (long long) n_expert, (long long) n_tok, (int) renormalize,
                  (long long) t, (long long) s, gpu_ids[idx], ref_ids[idx]);
            if (ref_ids[idx] == -1) {
                CHECK(gpu_weights[idx] == 0.0f,
                      "GPU topk_moe skipped weight must be exact 0.0f, got %g", gpu_weights[idx]);
            } else {
                const float err = std::fabs(gpu_weights[idx] - ref_weights[idx]);
                max_abs_err = std::max(max_abs_err, err);
                CHECK(err <= 1e-5f,
                      "GPU topk_moe (%s, E=%lld, T=%lld, renorm=%d) weight mismatch at (t=%lld,s=%lld): gpu=%g ref=%g (err=%g)",
                      router_mode_name(mode), (long long) n_expert, (long long) n_tok, (int) renormalize,
                      (long long) t, (long long) s, gpu_weights[idx], ref_weights[idx], err);
            }
        }
    }
    CHECK(gpu_skipped == ref_skipped, "GPU skipped count %llu != CPU ref %llu",
          (unsigned long long) gpu_skipped, (unsigned long long) ref_skipped);

    std::printf("  [ok] GPU topk_moe (%s, E=%lld, k=%lld, T=%lld, renorm=%d): skipped=%llu/%lld, max_err=%.2e\n",
                router_mode_name(mode), (long long) n_expert, (long long) k, (long long) n_tok, (int) renormalize,
                (unsigned long long) gpu_skipped, (long long) (k * n_tok), max_abs_err);
}

static void test_gpu_fused_topk_moe(ggml_backend_t gpu_backend) {
    if (gpu_backend == nullptr) {
        std::printf("[skip] GPU fused topk_moe tests (no GPU backend available)\n");
        return;
    }

    set_cuda_moe_skip_fn set_gpu_skip = resolve_cuda_moe_skip_setter();
    if (set_gpu_skip == nullptr) {
        std::printf("[skip] GPU fused topk_moe tests (ggml_cuda_moe_skip_set_runtime not exported by active GPU backend)\n");
        return;
    }

    std::printf("[test] GPU fused topk_moe with MoE-Skip vs CPU reference\n");

    const int64_t experts[2] = { 64, 256 };
    const int64_t ntoks[2]   = { 1, 4 };
    for (int64_t ne : experts) {
        for (int64_t nt : ntoks) {
            run_gpu_topk_moe_case(gpu_backend, set_gpu_skip, ne, 8, nt, 0.90f, 0.08f, 2, true,  ROUTER_SOFTMAX_NORM);
            run_gpu_topk_moe_case(gpu_backend, set_gpu_skip, ne, 8, nt, 0.90f, 0.08f, 2, false, ROUTER_SOFTMAX_NORM);
            run_gpu_topk_moe_case(gpu_backend, set_gpu_skip, ne, 8, nt, 0.90f, 0.08f, 2, true,  ROUTER_SIGMOID_RAW);
            run_gpu_topk_moe_case(gpu_backend, set_gpu_skip, ne, 8, nt, 0.90f, 0.08f, 2, true,  ROUTER_SIGMOID_BIAS_NORM_SCALE);
        }
    }

    // Verify calling the public C API `llama_moe_skip_set_config(...)` directly
    // propagates to the GPU `topk_moe` kernel, updates `ggml_cuda_moe_skip_is_active()`,
    // and bumps `ggml_cuda_moe_skip_get_generation()`.
    {
        std::printf("[test] C API llama_moe_skip_set_config -> GPU topk_moe propagation\n");
        get_cuda_moe_skip_gen_fn get_gpu_gen    = resolve_cuda_moe_skip_gen();
        is_cuda_moe_skip_act_fn  is_gpu_active  = resolve_cuda_moe_skip_is_active();
        CHECK(get_gpu_gen != nullptr, "ggml_cuda_moe_skip_get_generation must be exported");
        CHECK(is_gpu_active != nullptr, "ggml_cuda_moe_skip_is_active must be exported");

        llama_moe_skip_set_config(nullptr);
        if (is_gpu_active != nullptr) {
            CHECK(!is_gpu_active(), "GPU MoE-Skip must be inactive after llama_moe_skip_set_config(nullptr)");
        }
        const uint64_t gen0 = get_gpu_gen != nullptr ? get_gpu_gen() : 0;

        // Disabled config with non-zero top_p must keep GPU inactive while bumping generation
        llama_moe_skip_config disabled_cfg{ 0.90f, 0.08f, 2, true, false };
        llama_moe_skip_set_config(&disabled_cfg);
        const uint64_t gen1 = get_gpu_gen != nullptr ? get_gpu_gen() : 0;
        CHECK(gen1 > gen0, "llama_moe_skip_set_config must bump GPU generation (%llu -> %llu)",
              (unsigned long long) gen0, (unsigned long long) gen1);
        if (is_gpu_active != nullptr) {
            CHECK(!is_gpu_active(), "GPU MoE-Skip must stay inactive when cfg.enabled == false");
        }

        // Route via C API setter wrapper instead of calling ggml_cuda_moe_skip_set_runtime directly
        auto set_via_c_api = [](float top_p, float skip_beta, int32_t min_k, bool renormalize) {
            if (top_p <= 0.0f && skip_beta <= 0.0f) {
                llama_moe_skip_set_config(nullptr);
            } else {
                llama_moe_skip_config cfg{ top_p, skip_beta, min_k, renormalize, true };
                llama_moe_skip_set_config(&cfg);
            }
        };

        llama_moe_skip_config active_cfg{ 0.90f, 0.08f, 2, true, true };
        llama_moe_skip_set_config(&active_cfg);
        const uint64_t gen2 = get_gpu_gen != nullptr ? get_gpu_gen() : 0;
        CHECK(gen2 > gen1, "enabling via llama_moe_skip_set_config must bump GPU generation");
        if (is_gpu_active != nullptr) {
            CHECK(is_gpu_active(), "GPU MoE-Skip must report active after llama_moe_skip_set_config(&active_cfg)");
        }

        run_gpu_topk_moe_case(gpu_backend, set_via_c_api, 64, 8, 4, 0.90f, 0.08f, 2, true, ROUTER_SOFTMAX_NORM);
        run_gpu_topk_moe_case(gpu_backend, set_via_c_api, 64, 8, 2, 0.90f, 0.08f, 2, true, ROUTER_SIGMOID_BIAS_NORM_SCALE);

        llama_moe_skip_set_config(nullptr);
        if (is_gpu_active != nullptr) {
            CHECK(!is_gpu_active(), "GPU MoE-Skip must be inactive after final reset");
        }
    }
}

int main() {
    ggml_backend_load_all();

    ggml_backend_t cpu_backend = ggml_backend_cpu_init();
    GGML_ASSERT(cpu_backend != nullptr);
    ggml_backend_cpu_set_n_threads(cpu_backend, 4);

    ggml_backend_t     gpu_backend = nullptr;
    ggml_backend_dev_t gpu_dev     = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu_dev != nullptr) {
        gpu_backend = ggml_backend_dev_init(gpu_dev, nullptr);
        if (gpu_backend != nullptr) {
            std::printf("Using GPU backend: %s (%s)\n",
                        ggml_backend_dev_name(gpu_dev),
                        ggml_backend_dev_description(gpu_dev));
        }
    } else {
        std::printf("No GPU backend found; running CPU tests only.\n");
    }

    test_config_and_telemetry();
    test_cpu_filter_reference();
    test_mul_mat_id_sentinels(cpu_backend, gpu_backend);
    test_gpu_fused_topk_moe(gpu_backend);

    if (gpu_backend != nullptr) {
        ggml_backend_free(gpu_backend);
    }
    ggml_backend_free(cpu_backend);

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d assertion(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL MoE-Skip TESTS PASSED!\n");
    return 0;
}
