#include "llama-cls-v2.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

#define CLS_CHECK(cond)                                                              \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                            \
        }                                                                            \
    } while (0)

int main() {
    const fs::path root = fs::temp_directory_path() /
        ("llama_test_cls_v2_" + std::to_string((unsigned long long) std::hash<std::thread::id>{}(std::this_thread::get_id())));
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    // 1. Adaptive QSAIndexer top-k widening ladder (64 -> 128 -> 256 -> 512)
    {
        CLS_CHECK(llama_adaptive_qsa_top_k_pools(32, 200)   == 64);
        CLS_CHECK(llama_adaptive_qsa_top_k_pools(32, 512)   == 128);
        CLS_CHECK(llama_adaptive_qsa_top_k_pools(32, 2048)  == 256);
        CLS_CHECK(llama_adaptive_qsa_top_k_pools(32, 16384) == 512);
        CLS_CHECK(llama_adaptive_qsa_top_k_pools(32, 40)    == 40); // capped to active_pools
        std::printf("[PASS] Adaptive QSAIndexer ladder: 64 -> 128 -> 256 -> 512\n");
    }

    // 2. AmbientNoiseCompactor + 64-tok DeltaNet static-prefix priming
    {
        std::string noisy =
            "Building CXX object foo.cpp.o\n"
            "Building CXX object bar.cpp.o\n"
            "[==========>        ] 52%\n"
            "2026-12-28T10:00:01Z INFO Heartbeat OK\n"
            "2026-12-28T10:00:02Z INFO Heartbeat OK\n"
            "2026-12-28T10:00:03Z INFO Heartbeat OK\n"
            "2026-12-28T10:00:04Z INFO Heartbeat OK\n"
            "2026-12-28T10:00:05Z INFO Heartbeat OK\n"
            "int critical_bug_fix(int x) { return x * 42; }\n";
        auto c = llama_ambient_noise_compact(noisy, 2);
        CLS_CHECK(c.lines_dropped >= 6);
        CLS_CHECK(c.compression_ratio > 1.3);
        CLS_CHECK(c.compacted.find("critical_bug_fix") != std::string::npos);
        CLS_CHECK(c.compacted.find("Building CXX object") == std::string::npos);

        const std::string primed1 = llama_deltanet_apply_static_prefix("hello repo");
        const std::string primed2 = llama_deltanet_apply_static_prefix(primed1); // idempotent!
        CLS_CHECK(primed1 == primed2);
        CLS_CHECK(primed1.rfind("<|llama_ctx_v2|>", 0) == 0);
        std::printf("[PASS] AmbientNoiseCompactor (ratio=%.2fx, dropped=%zu) & DeltaNet 64-tok primer\n",
                    c.compression_ratio, c.lines_dropped);
    }

    // 3. Context Manager: prefill_files -> update_diff (immutable child + 0% ghosting) -> 0 B idle VRAM
    {
        llama_hkv_l4_config cfg;
        cfg.l4_dir               = (root / "ctx_l4").string();
        cfg.l2_vram_budget_bytes = 256 * 1024;
        cfg.l3_host_budget_bytes = 256 * 1024;

        llama_cls_context_manager mgr(cfg);
        llama_cls_context_info c0;
        std::string err;
        CLS_CHECK(mgr.prefill_files({
            {"src/main.cpp", "int main() { return 1; }\n" + std::string(600, 'a')},
            {"src/util.cpp", "int util() { return 2; }\n" + std::string(600, 'b')},
        }, /* compact_noise = */ true, /* prime_deltanet = */ true, c0, err));
        CLS_CHECK(c0.tombstoned_pools == 0);
        CLS_CHECK(c0.live_pools == c0.total_pools);
        CLS_CHECK(c0.files.size() == 2);

        // Update only src/util.cpp -> must tombstone ONLY src/util.cpp's old pools, parent untouched!
        llama_cls_context_info c1;
        CLS_CHECK(mgr.update_diff(c0.context_id, {
            {"src/util.cpp", "int util() { return 999; }\n" + std::string(600, 'z')},
        }, {}, true, c1, err));
        CLS_CHECK(c1.parent_context_id == c0.context_id);
        CLS_CHECK(c1.tombstoned_pools == c0.files[1].pool_count);
        CLS_CHECK(c1.tombstone_list.size() == c0.files[1].pool_count);

        // Verify parent context remained 100% immutable
        llama_cls_context_info c0_check;
        CLS_CHECK(mgr.get_context(c0.context_id, c0_check));
        CLS_CHECK(c0_check.tombstoned_pools == 0);

        // Evict to 0 B idle VRAM
        CLS_CHECK(mgr.evict_vram(c1.context_id, err));
        CLS_CHECK(mgr.store_stats().l2_active_vram_bytes == 0);
        std::printf("[PASS] CLS ContextManager prefill_files -> update_diff (0%% ghosting, %u tombstoned) -> 0 B idle VRAM\n",
                    c1.tombstoned_pools);
    }

    // 4. 3-Layer-Ahead Lookahead Prefetcher sidecar save/load + async coalesced L4 prefetch
    {
        constexpr uint32_t kDIn = 64, kRank = 16, kDQ = 64;
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 0.25f);

        llama_lookahead_layer_proj lp;
        lp.src_layer = 0;
        lp.dst_layer = 3;
        lp.d_in      = kDIn;
        lp.rank      = kRank;
        lp.d_q       = kDQ;
        lp.w1.resize((size_t) kRank * kDIn);
        lp.w2.resize((size_t) kDQ * kRank);
        for (float & v : lp.w1) v = nd(rng);
        for (float & v : lp.w2) v = nd(rng);

        const fs::path sidecar = root / "lookahead.slkp";
        std::string err;
        CLS_CHECK(llama_lookahead_prefetcher::save_sidecar(sidecar.string(), { lp }, 3, err));

        llama_lookahead_prefetcher pref;
        CLS_CHECK(pref.load_sidecar(sidecar.string(), err));

        llama_hkv_l4_config cfg;
        cfg.l4_dir               = (root / "pref_l4").string();
        cfg.l2_vram_budget_bytes = 32 * 1024;
        cfg.l3_host_budget_bytes = 32 * 1024;
        llama_hkv_l4_store store(cfg);
        const uint64_t seg = store.create_segment(0);

        std::vector<uint8_t> page(8192, 0x42);
        std::vector<float> key(kDQ, 0.1f);
        for (uint32_t p = 0; p < 32; ++p) {
            key[p % kDQ] = 1.0f;
            store.update_dc_box(seg, 3, p, key.data(), kDQ);
            CLS_CHECK(store.put_page({ seg, 3, p }, page.data(), page.size()));
            key[p % kDQ] = 0.1f;
        }
        store.release_idle_vram(); // push pages cold to L3/L4

        std::vector<float> h(kDIn, 0.5f);
        CLS_CHECK(pref.predict_and_prefetch_async(&store, seg, 0, h.data(), kDIn, 8));
        pref.flush();
        const auto pst = pref.get_stats();
        CLS_CHECK(pst.loaded && pst.predictions == 1 && pst.prefetches_enqueued == 1 && pst.pages_prefetched > 0);
        const auto specs = pref.get_layer_specs();
        CLS_CHECK(specs.size() == 1 && specs[0].src_layer == 0 && specs[0].dst_layer == 3 && specs[0].d_in == kDIn && specs[0].d_q == kDQ);
        std::printf("[PASS] Lookahead Prefetcher 3-layer-ahead SLKP sidecar + async prefetch (%llu pages prefetched)\n",
                    (unsigned long long) pst.pages_prefetched);

        // 5. GPU-backed ContextManager: register_gpu_context -> register_gpu_diff -> evict -> L4 hot_state restore + SLKP trigger
        llama_hkv_l4_config gcfg;
        gcfg.l4_dir               = (root / "gpu_ctx_l4").string();
        gcfg.l2_vram_budget_bytes = 256 * 1024;
        gcfg.l3_host_budget_bytes = 256 * 1024;
        llama_cls_context_manager gmgr(gcfg);
        CLS_CHECK(gmgr.load_lookahead_sidecar(sidecar.string(), err));

        std::vector<llama_cls_file_span> spans(2);
        spans[0].path = "a.py"; spans[0].pool_start = 0; spans[0].pool_count = 1; spans[0].token_start = 0;  spans[0].token_count = 64; spans[0].tokens.assign(64, 101);
        spans[1].path = "b.py"; spans[1].pool_start = 1; spans[1].pool_count = 1; spans[1].token_start = 64; spans[1].token_count = 64; spans[1].tokens.assign(64, 202);
        std::vector<int32_t> toks(128, 101);
        std::fill(toks.begin() + 64, toks.end(), 202);
        std::vector<uint8_t> fake_state(4096, 0x5A);

        llama_cls_context_info g0;
        CLS_CHECK(gmgr.register_gpu_context(spans, toks, fake_state, 64, true, false, true, 12.5, g0, err));
        CLS_CHECK(g0.prefilled_on_gpu && g0.native_kpool && g0.total_tokens == 128 && g0.total_pools == 2 && g0.hot_state_bytes == 4096);

        std::vector<int32_t> child_toks = toks;
        child_toks.resize(192, 303);
        std::vector<uint8_t> child_state(6144, 0x7C);
        llama_cls_context_info g1;
        CLS_CHECK(gmgr.register_gpu_diff(g0.context_id, spans, { 1u }, child_toks, child_state, 64, true, false, 1.4, g1, err));
        CLS_CHECK(g1.tombstoned_pools == 1 && g1.total_tokens == 192 && g1.parent_context_id == g0.context_id);

        // Evict to 0 B active VRAM, then verify hot_state.bin still restores byte-identically from L4!
        CLS_CHECK(gmgr.evict_vram(g1.context_id, err));
        llama_cls_context_info g1_ev;
        CLS_CHECK(gmgr.get_context(g1.context_id, g1_ev) && g1_ev.active_vram_bytes == 0);
        llama_hkv_l4_hot_state restored;
        CLS_CHECK(gmgr.load_gpu_hot_state(g1.segment_id, restored, err));
        CLS_CHECK(restored.deltanet_ssm == child_state && restored.tombstoned_pools.size() == 1 && restored.tombstoned_pools[0] == 1u);

        // Trigger SLKP lookahead prefetch against registered context segment (async in prod, flushed here for determinism)
        gmgr.trigger_lookahead_prefetch(g1.segment_id, 4);
        gmgr.flush_lookahead();
        const auto mlst = gmgr.lookahead_stats();
        CLS_CHECK(mlst.loaded && mlst.predictions >= 1 && mlst.pages_prefetched >= 1);
        std::printf("[PASS] GPU ContextManager register/diff/evict/L4-restore + SLKP lookahead (%llu pages)\n",
                    (unsigned long long) mlst.pages_prefetched);
    }

    fs::remove_all(root, ec);
    std::printf("[PASS] ALL test-cls-v2 TESTS PASSED!\n");
    return 0;
}
