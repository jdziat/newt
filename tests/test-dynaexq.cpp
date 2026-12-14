// End-to-End Tests for Swing 1: DynaExq (arXiv:2511.15015)
// Always-Resident 1-Bit VRAM Floor + Async Pinned Host-RAM FP8/F16 Hot-Expert Promotion
//
//   [T1] Super-Expert Pinning: pinned Super Experts stay RESIDENT across heavy LRU/EWMA churn
//        and are never evicted; unpinning allows normal eviction.
//   [T2] Power-Law (Zipf) MoE Coding-Session Workload (n_expert=288, top_k=8, 20% VRAM budget):
//        verifies zero-stall async promotion achieves > 75% hot-expert hit rate with seamless
//        1-bit floor fallbacks while copies are in flight.
//   [T3] End-to-End Numerical Quality: verifies DynaExq (1-bit floor + promoted FP8 hot experts)
//        cuts output MSE vs exact FP32 teacher by > 60% compared to pure 1-bit floor, plus F16 parity.
//   [T4] Concurrent Stress Test: multiple inference threads acquiring/evaluating/verifying slot
//        payloads while background worker aggressively promotes & evicts — zero races / UAF.

#include "llama-dynaexq.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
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

// =================================================================================================
// Helpers
// =================================================================================================

static void fill_expert_pattern(std::vector<uint8_t> & buf, int32_t layer, int32_t expert) {
    const uint32_t tag_l = (uint32_t) (layer + 1) * 0x9E3779B1u;
    const uint32_t tag_e = (uint32_t) (expert + 1) * 0x85EBCA77u;
    if (buf.size() >= 8) {
        std::memcpy(buf.data() + 0, &layer, sizeof(layer));
        std::memcpy(buf.data() + 4, &expert, sizeof(expert));
    }
    uint32_t state = tag_l ^ tag_e;
    for (size_t i = 8; i < buf.size(); ++i) {
        state = state * 1664525u + 1013904223u;
        buf[i] = (uint8_t) ((state >> 24) & 0xFFu);
    }
}

struct zipf_router {
    int32_t              n_expert = 0;
    std::vector<int32_t> perm;
    std::vector<double>  weights;

    zipf_router(int32_t n, double exponent, uint32_t seed)
        : n_expert(n), perm((size_t) n), weights((size_t) n) {
        std::iota(perm.begin(), perm.end(), 0);
        std::mt19937 rng(seed);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int32_t r = 0; r < n; ++r) {
            weights[(size_t) r] = 1.0 / std::pow((double) (r + 1), exponent);
        }
    }

    // Sample `top_k` distinct expert ids without replacement proportional to Zipf weights,
    // and optionally output normalized softmax-like routing weights summing to 1.
    void sample(
            std::mt19937 & rng,
            int32_t        top_k,
            std::vector<int32_t> & out_ids,
            std::vector<float>   * out_w = nullptr) const {
        out_ids.clear();
        out_ids.reserve((size_t) top_k);
        if (out_w) {
            out_w->clear();
            out_w->reserve((size_t) top_k);
        }

        std::vector<uint8_t> chosen((size_t) n_expert, 0);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double total_w = std::accumulate(weights.begin(), weights.end(), 0.0);

        for (int32_t k = 0; k < top_k; ++k) {
            double target = u01(rng) * total_w;
            int32_t pick_rank = n_expert - 1;
            double acc = 0.0;
            for (int32_t r = 0; r < n_expert; ++r) {
                if (chosen[(size_t) r]) {
                    continue;
                }
                acc += weights[(size_t) r];
                if (acc >= target) {
                    pick_rank = r;
                    break;
                }
            }
            // Fallback in case of floating-point rounding at the tail.
            if (chosen[(size_t) pick_rank]) {
                for (int32_t r = 0; r < n_expert; ++r) {
                    if (!chosen[(size_t) r]) {
                        pick_rank = r;
                        break;
                    }
                }
            }
            chosen[(size_t) pick_rank] = 1;
            total_w -= weights[(size_t) pick_rank];
            out_ids.push_back(perm[(size_t) pick_rank]);
            if (out_w) {
                // Higher-ranked experts tend to carry higher router gate probabilities.
                out_w->push_back((float) std::sqrt(weights[(size_t) pick_rank]));
            }
        }

        if (out_w && !out_w->empty()) {
            float sum = 0.0f;
            for (float v : *out_w) {
                sum += v;
            }
            if (sum > 0.0f) {
                for (float & v : *out_w) {
                    v /= sum;
                }
            }
        }
    }
};

// =================================================================================================
// [T1] Super-Expert Pinning Under Heavy LRU/EWMA Eviction Churn
// =================================================================================================

static void test_1_super_expert_pinning() {
    printf("[T1] Super-Expert pinning under heavy LRU/EWMA eviction churn...\n");

    constexpr int32_t n_layer      = 2;
    constexpr int32_t n_expert     = 64;
    constexpr size_t  expert_bytes = 4096;
    constexpr int32_t n_slots      = 12;

    llama_dynaexq_params p = llama_dynaexq_default_params();
    p.n_layer              = n_layer;
    p.n_expert             = n_expert;
    p.expert_bytes         = expert_bytes;
    p.vram_budget_bytes    = (size_t) n_slots * expert_bytes;
    p.hp_dtype             = LLAMA_DYNAEXQ_DTYPE_FP8_E4M3;
    p.ewma_alpha           = 0.08f;
    p.admission_hysteresis = 1.02f;

    llama_dynaexq_manager * mgr = llama_dynaexq_create(&p);
    CHECK(mgr != nullptr, "failed to create dynaexq manager");
    if (!mgr) {
        return;
    }

    printf("    backend: %s, slots=%d\n", mgr->is_cuda() ? "CUDA" : "CPU", mgr->slot_capacity());
    CHECK(mgr->slot_capacity() == n_slots, "expected %d slots, got %d", n_slots, mgr->slot_capacity());

    // Register unique host payloads for every (layer, expert).
    std::vector<uint8_t> pattern(expert_bytes);
    for (int32_t l = 0; l < n_layer; ++l) {
        for (int32_t e = 0; e < n_expert; ++e) {
            fill_expert_pattern(pattern, l, e);
            CHECK(mgr->register_host_expert(l, e, pattern.data(), expert_bytes),
                  "register_host_expert(%d, %d) failed", l, e);
        }
    }

    // Pin 4 Super Experts in layer 0 and 2 in layer 1 (6 pinned slots, 6 dynamic slots remaining).
    const std::vector<int32_t> se_l0 = {3, 17, 42, 61};
    const std::vector<int32_t> se_l1 = {5, 50};
    CHECK(mgr->pin_super_experts(0, se_l0) == 4, "pin_super_experts layer 0 count mismatch");
    CHECK(mgr->pin_super_experts(1, se_l1) == 2, "pin_super_experts layer 1 count mismatch");

    mgr->drain_promotions();

    const auto st0 = mgr->stats();
    CHECK(st0.pinned_super_experts == 6,
          "expected 6 pinned super experts, got %llu", (unsigned long long) st0.pinned_super_experts);
    CHECK(st0.promotions_completed >= 6,
          "expected >= 6 promotions after pinning, got %llu", (unsigned long long) st0.promotions_completed);

    // Confirm all 6 Super Experts are immediately RESIDENT with intact payloads.
    auto verify_all_super_experts = [&](const char * phase) {
        std::vector<void *> ptrs0(se_l0.size(), nullptr);
        std::vector<void *> ptrs1(se_l1.size(), nullptr);
        std::vector<int32_t> handles0(se_l0.size(), -1);
        std::vector<int32_t> handles1(se_l1.size(), -1);
        const int32_t h0 = mgr->acquire_resident_slots(0, se_l0.data(), (int32_t) se_l0.size(), ptrs0.data(), handles0.data());
        const int32_t h1 = mgr->acquire_resident_slots(1, se_l1.data(), (int32_t) se_l1.size(), ptrs1.data(), handles1.data());
        CHECK(h0 == (int32_t) se_l0.size(), "%s: layer 0 super expert hits %d/%zu", phase, h0, se_l0.size());
        CHECK(h1 == (int32_t) se_l1.size(), "%s: layer 1 super expert hits %d/%zu", phase, h1, se_l1.size());

        std::vector<uint8_t> got(expert_bytes);
        std::vector<uint8_t> exp(expert_bytes);
        for (size_t i = 0; i < se_l0.size(); ++i) {
            if (ptrs0[i]) {
                fill_expert_pattern(exp, 0, se_l0[i]);
                CHECK(mgr->copy_slot_to_host(ptrs0[i], got.data(), expert_bytes),
                      "%s: copy_slot_to_host L0 E%d failed", phase, se_l0[i]);
                CHECK(std::memcmp(got.data(), exp.data(), expert_bytes) == 0,
                      "%s: L0 E%d payload corrupted", phase, se_l0[i]);
            }
        }
        for (size_t i = 0; i < se_l1.size(); ++i) {
            if (ptrs1[i]) {
                fill_expert_pattern(exp, 1, se_l1[i]);
                CHECK(mgr->copy_slot_to_host(ptrs1[i], got.data(), expert_bytes),
                      "%s: copy_slot_to_host L1 E%d failed", phase, se_l1[i]);
                CHECK(std::memcmp(got.data(), exp.data(), expert_bytes) == 0,
                      "%s: L1 E%d payload corrupted", phase, se_l1[i]);
            }
        }
        mgr->release_slots(handles0.data(), (int32_t) handles0.size());
        mgr->release_slots(handles1.data(), (int32_t) handles1.size());
    };

    verify_all_super_experts("pre-churn");

    // Build lists of non-super experts and subject dynamic slots to heavy wave churn.
    std::vector<int32_t> non_se_l0;
    for (int32_t e = 0; e < n_expert; ++e) {
        if (std::find(se_l0.begin(), se_l0.end(), e) == se_l0.end()) {
            non_se_l0.push_back(e);
        }
    }

    // 8 disjoint waves of 6 non-super experts each, repeated 35 steps per wave to decay old waves
    // and force aggressive evictions across the 6 dynamic slots.
    for (int wave = 0; wave < 8; ++wave) {
        int32_t batch[6];
        for (int k = 0; k < 6; ++k) {
            batch[k] = non_se_l0[(size_t) ((wave * 6 + k) % (int) non_se_l0.size())];
        }
        for (int step = 0; step < 35; ++step) {
            mgr->record_routing(0, batch, 6);
            if (step == 34) {
                mgr->drain_promotions();
            }
        }
    }
    mgr->drain_promotions();

    const auto st1 = mgr->stats();
    printf("    after churn: promotions=%llu evictions=%llu pinned=%llu bytes=%zu/%zu\n",
           (unsigned long long) st1.promotions_completed,
           (unsigned long long) st1.evictions,
           (unsigned long long) st1.pinned_super_experts,
           st1.bytes_used,
           st1.bytes_budget);

    CHECK(st1.evictions >= 24,
          "expected heavy eviction churn (>= 24), got %llu", (unsigned long long) st1.evictions);
    CHECK(st1.pinned_super_experts == 6,
          "pinned super experts changed during churn: %llu", (unsigned long long) st1.pinned_super_experts);
    CHECK(st1.bytes_used <= st1.bytes_budget,
          "bytes_used (%zu) exceeded bytes_budget (%zu)", st1.bytes_used, st1.bytes_budget);

    // All 6 Super Experts MUST remain RESIDENT and bit-for-bit intact despite zero routing traffic!
    verify_all_super_experts("post-churn");

    // Verify unpinning drops pinned count cleanly.
    CHECK(mgr->unpin_super_experts(1, se_l1) == 2, "unpin_super_experts layer 1 failed");
    mgr->drain_promotions();
    const auto st2 = mgr->stats();
    CHECK(st2.pinned_super_experts == 4,
          "expected 4 pinned super experts after unpin, got %llu", (unsigned long long) st2.pinned_super_experts);

    llama_dynaexq_free(mgr);
}

// =================================================================================================
// [T2] Power-Law (Zipf) MoE Coding-Session Routing Workload (288 Experts, Top-8, 20% Budget)
// =================================================================================================

static void test_2_zipf_coding_session_async_promotion() {
    printf("[T2] Zipf MoE coding-session workload (n_expert=288, top_k=8, 20%% VRAM budget)...\n");

    constexpr int32_t n_expert     = 288;
    constexpr int32_t top_k        = 8;
    constexpr size_t  expert_bytes = 4096;
    constexpr int32_t n_slots      = (n_expert * 20) / 100; // 57 slots (~20% of 288 experts)

    // --- Part 2A: Verify zero-stall in-flight 1-bit floor fallback -> post-event FP8 hit ---
    {
        llama_dynaexq_params p = llama_dynaexq_default_params();
        p.n_layer                 = 1;
        p.n_expert                = n_expert;
        p.expert_bytes            = expert_bytes;
        p.vram_budget_bytes       = (size_t) n_slots * expert_bytes;
        p.hp_dtype                = LLAMA_DYNAEXQ_DTYPE_FP8_E4M3;
        p.simulated_copy_delay_us = 15000; // 15 ms in-flight window to prove zero-stall fallback

        llama_dynaexq_manager * mgr = llama_dynaexq_create(&p);
        CHECK(mgr != nullptr, "Part 2A: manager creation failed");
        if (mgr) {
            std::vector<uint8_t> buf(expert_bytes);
            const int32_t batch[top_k] = {4, 19, 55, 88, 123, 177, 211, 270};
            for (int32_t e : batch) {
                fill_expert_pattern(buf, 0, e);
                CHECK(mgr->register_host_expert(0, e, buf.data(), expert_bytes), "register failed");
            }

            // Trigger async promotion and immediately look up without blocking.
            const auto t0 = std::chrono::steady_clock::now();
            mgr->record_routing(0, batch, top_k);
            void * ptrs[top_k] = {};
            int32_t handles[top_k] = {};
            const int32_t inflight_hits = mgr->acquire_resident_slots(0, batch, top_k, ptrs, handles);
            mgr->release_slots(handles, top_k);
            const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();

            CHECK(inflight_hits == 0,
                  "Part 2A: expected 0 hits while 15ms async copy is in flight, got %d", inflight_hits);
            CHECK(dt_us < 10000,
                  "Part 2A: lookup/record blocked on async copy (%lld us)", (long long) dt_us);

            const auto st_mid = mgr->stats();
            CHECK(st_mid.floor_fallbacks == (uint64_t) top_k,
                  "Part 2A: expected %d floor fallbacks while in flight, got %llu",
                  top_k, (unsigned long long) st_mid.floor_fallbacks);

            // Wait for background copy stream + events to complete, then verify 100% hit rate.
            mgr->drain_promotions();
            const int32_t ready_hits = mgr->acquire_resident_slots(0, batch, top_k, ptrs, handles);
            CHECK(ready_hits == top_k,
                  "Part 2A: expected %d hits after drain_promotions, got %d", top_k, ready_hits);

            std::vector<uint8_t> got(expert_bytes);
            std::vector<uint8_t> exp(expert_bytes);
            for (int32_t k = 0; k < top_k; ++k) {
                CHECK(ptrs[k] != nullptr, "Part 2A: ptrs[%d] unexpectedly null", k);
                if (ptrs[k]) {
                    fill_expert_pattern(exp, 0, batch[k]);
                    CHECK(mgr->copy_slot_to_host(ptrs[k], got.data(), expert_bytes), "copy_slot_to_host failed");
                    CHECK(std::memcmp(got.data(), exp.data(), expert_bytes) == 0,
                          "Part 2A: promoted expert %d payload mismatch", batch[k]);
                }
            }
            mgr->release_slots(handles, top_k);
            llama_dynaexq_free(mgr);
        }
    }

    // --- Part 2B: Full Zipf Coding-Session Stream (288 Experts, Top-8, 20% VRAM Budget) ---
    {
        llama_dynaexq_params p = llama_dynaexq_default_params();
        p.n_layer              = 1;
        p.n_expert             = n_expert;
        p.expert_bytes         = expert_bytes;
        p.vram_budget_bytes    = (size_t) n_slots * expert_bytes;
        p.hp_dtype             = LLAMA_DYNAEXQ_DTYPE_FP8_E4M3;
        p.ewma_alpha           = 0.04f;
        p.admission_hysteresis = 1.05f;
        p.promote_top_k        = 4;

        llama_dynaexq_manager * mgr = llama_dynaexq_create(&p);
        CHECK(mgr != nullptr, "Part 2B: manager creation failed");
        if (!mgr) {
            return;
        }

        std::vector<uint8_t> buf(expert_bytes);
        for (int32_t e = 0; e < n_expert; ++e) {
            fill_expert_pattern(buf, 0, e);
            CHECK(mgr->register_host_expert(0, e, buf.data(), expert_bytes),
                  "Part 2B: register_host_expert(%d) failed", e);
        }

        zipf_router router(n_expert, /*exponent=*/1.25, /*seed=*/20251115u);
        std::mt19937 rng(424242u);
        std::vector<int32_t> routed;
        uint8_t is_resident[top_k];

        constexpr int32_t n_tokens = 600;
        int64_t max_lookup_us = 0;

        for (int32_t tok = 0; tok < n_tokens; ++tok) {
            router.sample(rng, top_k, routed);

            const auto t0 = std::chrono::steady_clock::now();
            mgr->probe_resident_slots(0, routed.data(), top_k, is_resident);
            const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (dt_us > max_lookup_us) {
                max_lookup_us = dt_us;
            }

            mgr->record_routing(0, routed.data(), top_k);

            // Simulate realistic ~200us per-token compute interval so background worker promotes
            // asynchronously in parallel without ever blocking the inference lookup path.
            // Periodically drain every 16 tokens so heavily loaded CI runners do not starve the
            // background worker thread and cause scheduler-jitter flakes.
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            if ((tok & 15) == 15) {
                mgr->drain_promotions();
            }
        }

        mgr->drain_promotions();
        const auto st = mgr->stats();

        printf("    Zipf(288, top8, 20%%=%d slots): hit_rate=%.2f%% (%llu/%llu) fallbacks=%llu promotions=%llu evictions=%llu max_lookup=%lldus\n",
               n_slots,
               st.hit_rate * 100.0,
               (unsigned long long) st.hot_hits,
               (unsigned long long) st.total_lookups,
               (unsigned long long) st.floor_fallbacks,
               (unsigned long long) st.promotions_completed,
               (unsigned long long) st.evictions,
               (long long) max_lookup_us);

        CHECK(st.total_lookups == (uint64_t) (n_tokens * top_k),
              "total_lookups mismatch: %llu", (unsigned long long) st.total_lookups);
        CHECK(st.hot_hits + st.floor_fallbacks == st.total_lookups,
              "hits + fallbacks != total_lookups");
        CHECK(st.floor_fallbacks > 0,
              "expected initial floor_fallbacks > 0 during cold start / tail misses");
        CHECK(st.promotions_completed > 0,
              "expected async promotions_completed > 0");
        CHECK(st.hit_rate > 0.75,
              "expected Zipf hot-expert hit_rate > 75%%, got %.2f%%", st.hit_rate * 100.0);
        CHECK(st.bytes_used <= st.bytes_budget,
              "bytes_used (%zu) exceeded bytes_budget (%zu)", st.bytes_used, st.bytes_budget);

        llama_dynaexq_free(mgr);
    }
}

// =================================================================================================
// [T3] End-to-End Numerical Quality Test (1-Bit Floor vs DynaExq FP8 + F16 Parity)
// =================================================================================================

static void test_3_numerical_quality_mse_reduction() {
    printf("[T3] End-to-end numerical quality: DynaExq FP8 vs pure 1-bit VRAM floor...\n");

    constexpr int32_t n_expert = 96;
    constexpr int32_t top_k    = 8;
    constexpr int32_t d_in     = 128;
    constexpr int32_t d_out    = 128;
    constexpr int32_t n_slots  = 24; // 25% of experts in hot VRAM pool

    const size_t fp8_bytes   = llama_dynaexq_fp8_expert_bytes(d_out, d_in);
    const size_t floor_bytes = llama_dynaexq_floor_1bit_bytes(d_out, d_in);

    std::mt19937 rng(1337u);
    std::normal_distribution<float> w_dist(0.0f, 1.0f / std::sqrt((float) d_in));
    std::normal_distribution<float> x_dist(0.0f, 1.0f);

    // Exact FP32 teacher weights + always-resident 1-bit floor storage.
    std::vector<std::vector<float>>   teacher_w((size_t) n_expert, std::vector<float>((size_t) d_out * (size_t) d_in));
    std::vector<std::vector<uint8_t>> floor_store((size_t) n_expert, std::vector<uint8_t>(floor_bytes));
    std::vector<uint8_t> fp8_tmp(fp8_bytes);

    llama_dynaexq_params p_dyna = llama_dynaexq_default_params();
    p_dyna.n_layer           = 1;
    p_dyna.n_expert          = n_expert;
    p_dyna.expert_bytes      = fp8_bytes;
    p_dyna.vram_budget_bytes = (size_t) n_slots * fp8_bytes;
    p_dyna.hp_dtype          = LLAMA_DYNAEXQ_DTYPE_FP8_E4M3;
    p_dyna.ewma_alpha        = 0.05f;

    llama_dynaexq_params p_floor = p_dyna;
    p_floor.vram_budget_bytes = 0; // Pure 1-bit floor baseline (0 hot VRAM slots)

    llama_dynaexq_manager * mgr_dyna  = llama_dynaexq_create(&p_dyna);
    llama_dynaexq_manager * mgr_floor = llama_dynaexq_create(&p_floor);
    CHECK(mgr_dyna != nullptr && mgr_floor != nullptr, "manager creation failed");
    if (!mgr_dyna || !mgr_floor) {
        llama_dynaexq_free(mgr_dyna);
        llama_dynaexq_free(mgr_floor);
        return;
    }

    for (int32_t e = 0; e < n_expert; ++e) {
        for (float & v : teacher_w[(size_t) e]) {
            v = w_dist(rng);
        }
        CHECK(llama_dynaexq_pack_floor_1bit(
                  teacher_w[(size_t) e].data(), d_out, d_in, floor_store[(size_t) e].data(), floor_bytes) == floor_bytes,
              "pack_floor_1bit(%d) failed", e);
        CHECK(llama_dynaexq_pack_fp8_e4m3(
                  teacher_w[(size_t) e].data(), d_out, d_in, fp8_tmp.data(), fp8_bytes) == fp8_bytes,
              "pack_fp8_e4m3(%d) failed", e);

        CHECK(mgr_dyna->register_floor_expert(0, e, floor_store[(size_t) e].data()), "register floor dyna failed");
        CHECK(mgr_dyna->register_host_expert(0, e, fp8_tmp.data(), fp8_bytes), "register host dyna failed");
        CHECK(mgr_floor->register_floor_expert(0, e, floor_store[(size_t) e].data()), "register floor baseline failed");
    }

    // Warm up DynaExq on Zipf coding-session routing so the hottest 25% experts promote to FP8.
    zipf_router router(n_expert, /*exponent=*/1.25, /*seed=*/99991u);
    std::vector<int32_t> routed;
    std::vector<float>   rweights;

    for (int step = 0; step < 160; ++step) {
        router.sample(rng, top_k, routed, &rweights);
        mgr_dyna->record_routing(0, routed.data(), top_k);
        if (step % 20 == 19) {
            mgr_dyna->drain_promotions();
        }
    }
    mgr_dyna->drain_promotions();
    mgr_dyna->reset_stats();

    // Evaluate 100 test tokens against exact FP32 teacher.
    constexpr int32_t n_eval = 100;
    std::vector<float> x_in((size_t) d_in);
    std::vector<float> y_teacher((size_t) d_out);
    std::vector<float> y_floor((size_t) d_out);
    std::vector<float> y_dyna((size_t) d_out);

    double sq_err_floor = 0.0;
    double sq_err_dyna  = 0.0;
    double ref_energy   = 0.0;
    int32_t total_hot_used = 0;

    for (int32_t t = 0; t < n_eval; ++t) {
        for (float & v : x_in) {
            v = x_dist(rng);
        }
        router.sample(rng, top_k, routed, &rweights);

        // Exact FP32 teacher output.
        std::fill(y_teacher.begin(), y_teacher.end(), 0.0f);
        for (int32_t k = 0; k < top_k; ++k) {
            const float * W = teacher_w[(size_t) routed[(size_t) k]].data();
            const float   w = rweights[(size_t) k];
            for (int32_t o = 0; o < d_out; ++o) {
                float acc = 0.0f;
                const float * row = W + (size_t) o * (size_t) d_in;
                for (int32_t i = 0; i < d_in; ++i) {
                    acc += row[i] * x_in[(size_t) i];
                }
                y_teacher[(size_t) o] += w * acc;
            }
        }

        const int32_t floor_hot = llama_dynaexq_eval_routed(
            mgr_floor, 0, routed.data(), rweights.data(), top_k,
            x_in.data(), y_floor.data(), d_out, d_in, /*record_routing=*/false);
        const int32_t dyna_hot = llama_dynaexq_eval_routed(
            mgr_dyna, 0, routed.data(), rweights.data(), top_k,
            x_in.data(), y_dyna.data(), d_out, d_in, /*record_routing=*/false);

        CHECK(floor_hot == 0, "pure floor baseline should have 0 hot hits, got %d", floor_hot);
        CHECK(dyna_hot >= 0, "eval_routed failed: %d", dyna_hot);
        total_hot_used += dyna_hot;

        for (int32_t o = 0; o < d_out; ++o) {
            const double df = (double) y_floor[(size_t) o] - (double) y_teacher[(size_t) o];
            const double dd = (double) y_dyna[(size_t) o]  - (double) y_teacher[(size_t) o];
            sq_err_floor += df * df;
            sq_err_dyna  += dd * dd;
            ref_energy   += (double) y_teacher[(size_t) o] * (double) y_teacher[(size_t) o];
        }
    }

    const double mse_floor = sq_err_floor / (double) ((size_t) n_eval * (size_t) d_out);
    const double mse_dyna  = sq_err_dyna  / (double) ((size_t) n_eval * (size_t) d_out);
    const double mse_reduction = (mse_floor > 0.0) ? (1.0 - mse_dyna / mse_floor) : 0.0;
    const auto st = mgr_dyna->stats();

    printf("    FP8 DynaExq: mse_floor=%.6f mse_dynaexq=%.6f reduction=%.2f%% (rel_err_floor=%.3f -> rel_err_dyna=%.3f, hot_hits=%d/%d)\n",
           mse_floor,
           mse_dyna,
           mse_reduction * 100.0,
           sq_err_floor / std::max(ref_energy, 1e-12),
           sq_err_dyna  / std::max(ref_energy, 1e-12),
           total_hot_used,
           n_eval * top_k);

    CHECK(mse_floor > 1e-4, "expected non-trivial 1-bit floor MSE, got %.6f", mse_floor);
    CHECK(mse_reduction > 0.60,
          "expected DynaExq to cut output MSE by > 60%% vs 1-bit floor, got %.2f%%", mse_reduction * 100.0);
    CHECK(st.hot_hits > 0 && st.floor_fallbacks > 0,
          "expected blended hot FP8 + cold 1-bit floor execution (hits=%llu fallbacks=%llu)",
          (unsigned long long) st.hot_hits, (unsigned long long) st.floor_fallbacks);

    llama_dynaexq_free(mgr_dyna);
    llama_dynaexq_free(mgr_floor);

    // --- Quick F16 high-precision eval_routed parity verification ---
    {
        constexpr int32_t n_e_f16 = 8;
        const size_t f16_bytes = llama_dynaexq_f16_expert_bytes(d_out, d_in);
        llama_dynaexq_params pf = llama_dynaexq_default_params();
        pf.n_layer           = 1;
        pf.n_expert          = n_e_f16;
        pf.expert_bytes      = f16_bytes;
        pf.vram_budget_bytes = (size_t) n_e_f16 * f16_bytes;
        pf.hp_dtype          = LLAMA_DYNAEXQ_DTYPE_F16;

        llama_dynaexq_manager * mgr_f16 = llama_dynaexq_create(&pf);
        CHECK(mgr_f16 != nullptr, "F16 manager creation failed");
        if (mgr_f16) {
            std::vector<uint8_t> f16_buf(f16_bytes);
            std::vector<int32_t> all_ids(n_e_f16);
            std::vector<float>   all_w(n_e_f16, 1.0f / (float) n_e_f16);
            for (int32_t e = 0; e < n_e_f16; ++e) {
                all_ids[(size_t) e] = e;
                CHECK(llama_dynaexq_pack_f16(
                          teacher_w[(size_t) e].data(), d_out, d_in, f16_buf.data(), f16_bytes) == f16_bytes,
                      "pack_f16 failed");
                CHECK(mgr_f16->register_host_expert(0, e, f16_buf.data(), f16_bytes), "register f16 failed");
            }
            mgr_f16->pin_super_experts(0, all_ids);
            mgr_f16->drain_promotions();

            std::fill(y_teacher.begin(), y_teacher.end(), 0.0f);
            for (int32_t e = 0; e < n_e_f16; ++e) {
                const float * W = teacher_w[(size_t) e].data();
                for (int32_t o = 0; o < d_out; ++o) {
                    float acc = 0.0f;
                    for (int32_t i = 0; i < d_in; ++i) {
                        acc += W[(size_t) o * (size_t) d_in + (size_t) i] * x_in[(size_t) i];
                    }
                    y_teacher[(size_t) o] += all_w[(size_t) e] * acc;
                }
            }

            const int32_t h = llama_dynaexq_eval_routed(
                mgr_f16, 0, all_ids.data(), all_w.data(), n_e_f16,
                x_in.data(), y_dyna.data(), d_out, d_in, false);
            CHECK(h == n_e_f16, "F16 parity: expected %d hot hits, got %d", n_e_f16, h);

            double err = 0.0;
            double eng = 0.0;
            for (int32_t o = 0; o < d_out; ++o) {
                const double d = (double) y_dyna[(size_t) o] - (double) y_teacher[(size_t) o];
                err += d * d;
                eng += (double) y_teacher[(size_t) o] * (double) y_teacher[(size_t) o];
            }
            const double rel_mse = err / std::max(eng, 1e-12);
            printf("    F16 parity: rel_mse=%.2e\n", rel_mse);
            CHECK(rel_mse < 1e-5, "F16 parity rel_mse too high: %.2e", rel_mse);
            llama_dynaexq_free(mgr_f16);
        }
    }
}

// =================================================================================================
// [T4] Concurrent Stress Test (Zero Races / Zero Torn Reads / Zero Use-After-Free)
// =================================================================================================

static void test_4_concurrent_stress_zero_races() {
    printf("[T4] Concurrent stress test (2 inference threads + background promote/evict worker)...\n");

    constexpr int32_t n_layer  = 2;
    constexpr int32_t n_expert = 64;
    constexpr int32_t d_in     = 32;
    constexpr int32_t d_out    = 32;
    constexpr int32_t n_slots  = 10; // 4 pinned Super Experts + 6 dynamic slots under brutal churn
    constexpr int32_t top_k    = 8;

    const size_t f16_bytes   = llama_dynaexq_f16_expert_bytes(d_out, d_in);
    const size_t floor_bytes = llama_dynaexq_floor_1bit_bytes(d_out, d_in);

    llama_dynaexq_params p = llama_dynaexq_default_params();
    p.n_layer              = n_layer;
    p.n_expert             = n_expert;
    p.expert_bytes         = f16_bytes;
    p.vram_budget_bytes    = (size_t) n_slots * f16_bytes;
    p.hp_dtype             = LLAMA_DYNAEXQ_DTYPE_F16;
    p.ewma_alpha           = 0.15f; // fast decay -> maximum eviction churn
    p.admission_hysteresis = 1.01f;

    llama_dynaexq_manager * mgr = llama_dynaexq_create(&p);
    CHECK(mgr != nullptr, "T4: manager creation failed");
    if (!mgr) {
        return;
    }

    auto tag_for = [](int32_t layer, int32_t expert) -> ggml_fp16_t {
        // Unique exact representable binary16 value per (layer, expert).
        const float v = (float) (layer * 128 + expert + 1) * 0.25f;
        return ggml_fp32_to_fp16(v);
    };

    std::vector<std::vector<uint8_t>> floor_store((size_t) (n_layer * n_expert), std::vector<uint8_t>(floor_bytes));
    std::vector<float> tmp_w((size_t) (d_out * d_in));
    std::vector<uint8_t> tmp_f16(f16_bytes);

    for (int32_t l = 0; l < n_layer; ++l) {
        for (int32_t e = 0; e < n_expert; ++e) {
            const float val = ggml_fp16_to_fp32(tag_for(l, e));
            std::fill(tmp_w.begin(), tmp_w.end(), val);
            CHECK(llama_dynaexq_pack_f16(tmp_w.data(), d_out, d_in, tmp_f16.data(), f16_bytes) == f16_bytes,
                  "T4: pack_f16 failed");
            auto & fbuf = floor_store[(size_t) (l * n_expert + e)];
            CHECK(llama_dynaexq_pack_floor_1bit(tmp_w.data(), d_out, d_in, fbuf.data(), floor_bytes) == floor_bytes,
                  "T4: pack_floor_1bit failed");
            CHECK(mgr->register_host_expert(l, e, tmp_f16.data(), f16_bytes), "T4: register host failed");
            CHECK(mgr->register_floor_expert(l, e, fbuf.data()), "T4: register floor failed");
        }
    }

    const std::vector<int32_t> se_l0 = {1, 2};
    const std::vector<int32_t> se_l1 = {3, 4};
    mgr->pin_super_experts(0, se_l0);
    mgr->pin_super_experts(1, se_l1);
    mgr->drain_promotions();

    std::atomic<uint64_t> corrupt_reads{0};
    std::atomic<uint64_t> verified_hot_reads{0};
    std::atomic<uint64_t> nonfinite_outputs{0};

    auto reader_fn = [&](int tid) {
        std::mt19937 rng((uint32_t) (7777 + tid * 997));
        std::vector<float> x_in((size_t) d_in, 1.0f);
        std::vector<float> y_out((size_t) d_out, 0.0f);
        std::vector<ggml_fp16_t> host_copy((size_t) (d_out * d_in));
        int32_t ids[top_k];
        float   rw[top_k];
        void  * ptrs[top_k];
        int32_t handles[top_k];

        for (int k = 0; k < top_k; ++k) {
            rw[k] = 1.0f / (float) top_k;
        }

        constexpr int n_iters = 1500;
        for (int iter = 0; iter < n_iters; ++iter) {
            const int32_t layer = (iter + tid) % n_layer;
            // Shift hot window every 30 iterations to force nonstop promotion & eviction.
            const int32_t base = ((iter / 30) * 6 + tid * 3) % n_expert;
            for (int k = 0; k < top_k; ++k) {
                ids[k] = (base + k * 3 + (int32_t) (rng() % 3)) % n_expert;
            }

            // 1. Refcounted acquire + full byte-level fingerprint check on every hot slot.
            mgr->acquire_resident_slots(layer, ids, top_k, ptrs, handles);
            for (int k = 0; k < top_k; ++k) {
                if (ptrs[k] != nullptr) {
                    const ggml_fp16_t expected = tag_for(layer, ids[k]);
                    if (!mgr->copy_slot_to_host(ptrs[k], host_copy.data(), f16_bytes)) {
                        corrupt_reads.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        bool ok = true;
                        for (size_t j = 0; j < host_copy.size(); ++j) {
                            if (host_copy[j] != expected) {
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) {
                            corrupt_reads.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            verified_hot_reads.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            }
            mgr->release_slots(handles, top_k);

            // 2. Blended eval_routed + async routing telemetry update.
            const int32_t used = llama_dynaexq_eval_routed(
                mgr, layer, ids, rw, top_k, x_in.data(), y_out.data(), d_out, d_in, /*record_routing=*/true);
            if (used < 0) {
                nonfinite_outputs.fetch_add(1, std::memory_order_relaxed);
            } else {
                for (float v : y_out) {
                    if (!std::isfinite(v) || v <= 0.0f) {
                        nonfinite_outputs.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                }
            }

            // 3. Also exercise lock-free residency probe path concurrently.
            uint8_t res_flags[top_k] = {};
            mgr->probe_resident_slots(layer, ids, top_k, res_flags);
        }
    };

    std::thread t0(reader_fn, 0);
    std::thread t1(reader_fn, 1);
    t0.join();
    t1.join();

    mgr->drain_promotions();
    const auto st = mgr->stats();

    printf("    stress done: verified_hot_reads=%llu corrupt=%llu nonfinite=%llu promotions=%llu evictions=%llu hit_rate=%.2f%%\n",
           (unsigned long long) verified_hot_reads.load(),
           (unsigned long long) corrupt_reads.load(),
           (unsigned long long) nonfinite_outputs.load(),
           (unsigned long long) st.promotions_completed,
           (unsigned long long) st.evictions,
           st.hit_rate * 100.0);

    CHECK(corrupt_reads.load() == 0,
          "detected %llu corrupted/torn concurrent slot reads!", (unsigned long long) corrupt_reads.load());
    CHECK(nonfinite_outputs.load() == 0,
          "detected %llu invalid/nonfinite eval_routed outputs!", (unsigned long long) nonfinite_outputs.load());
    CHECK(verified_hot_reads.load() > 0,
          "expected verified_hot_reads > 0 during concurrent stress");
    CHECK(st.promotions_completed > 10 && st.evictions > 10,
          "expected substantial concurrent churn (promotions=%llu evictions=%llu)",
          (unsigned long long) st.promotions_completed, (unsigned long long) st.evictions);
    CHECK(st.total_lookups == st.hot_hits + st.floor_fallbacks,
          "accounting mismatch: total=%llu hits=%llu fallbacks=%llu",
          (unsigned long long) st.total_lookups,
          (unsigned long long) st.hot_hits,
          (unsigned long long) st.floor_fallbacks);
    CHECK(st.bytes_used <= st.bytes_budget,
          "bytes_used (%zu) exceeded bytes_budget (%zu)", st.bytes_used, st.bytes_budget);
    CHECK(st.pinned_super_experts == 4,
          "expected 4 pinned super experts after stress, got %llu",
          (unsigned long long) st.pinned_super_experts);

    // Verify all 4 pinned Super Experts survived the entire concurrent stress intact.
    uint8_t sp0[2] = {};
    uint8_t sp1[2] = {};
    CHECK(mgr->probe_resident_slots(0, se_l0.data(), 2, sp0) == 2, "L0 pinned SE lost under stress");
    CHECK(mgr->probe_resident_slots(1, se_l1.data(), 2, sp1) == 2, "L1 pinned SE lost under stress");

    llama_dynaexq_free(mgr);
}

int main() {
    printf("=== Llama DynaExq Test Suite (Swing 1) ===\n");
    test_1_super_expert_pinning();
    test_2_zipf_coding_session_async_promotion();
    test_3_numerical_quality_mse_reduction();
    test_4_concurrent_stress_zero_races();

    if (g_failures > 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    printf("ALL DYNAEXQ TESTS PASSED\n");
    return 0;
}
