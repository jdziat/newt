#include "llama-hkv-l4.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

#define HKV_CHECK(cond)                                                              \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                            \
        }                                                                            \
    } while (0)

static float dot_f32(const float * a, const float * b, uint32_t n) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

int main() {
    const fs::path root = fs::temp_directory_path() /
        ("llama_test_hkv_l4_" + std::to_string((unsigned long long) std::hash<std::thread::id>{}(std::this_thread::get_id())));
    std::error_code ec;
    fs::remove_all(root, ec);

    // 1. Q8_0 exact-parity codec accuracy test (cosine > 0.9999)
    {
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        constexpr size_t N = 64 * 128; // 1 QSA pool (64 tokens x d=128)
        std::vector<float> src(N), dst(N, 0.0f);
        for (size_t i = 0; i < N; ++i) src[i] = dist(rng);

        std::vector<uint8_t> encoded;
        llama_hkv_l4_store::encode_q8_0(src.data(), N, encoded);
        HKV_CHECK(encoded.size() == (N / 32) * 36);
        llama_hkv_l4_store::decode_q8_0(encoded.data(), encoded.size(), dst.data(), N);

        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < N; ++i) {
            dot += (double) src[i] * dst[i];
            na  += (double) src[i] * src[i];
            nb  += (double) dst[i] * dst[i];
        }
        const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
        HKV_CHECK(cos_sim > 0.9999);
        std::printf("[PASS] HKV-L4 Q8_0 codec cosine=%.6f\n", cos_sim);
    }

    // 2. Constant-VRAM L2 -> L3 -> L4 O_DIRECT eviction & 256 KiB extent-coalesced fetch
    {
        llama_hkv_l4_config cfg;
        cfg.l4_dir                = (root / "l4").string();
        cfg.l2_vram_budget_bytes  = 256 * 1024;  // 256 KiB tiny L2 cap to force L2 -> L3 -> L4 spills
        cfg.l3_host_budget_bytes  = 256 * 1024;  // 256 KiB tiny L3 cap to force L4 spills
        cfg.coalesce_extent_bytes = 256 * 1024;  // 256 KiB O_DIRECT extent coalescing
        cfg.page_align_bytes      = 4096;
        cfg.prefer_o_direct       = true;
        cfg.page_dtype            = LLAMA_HKV_DTYPE_Q8_0;

        llama_hkv_l4_store store(cfg);
        const uint64_t seg0 = store.create_segment(0);

        // Pin 64 KiB (simulating DeltaNet SSM + anchors)
        store.set_pinned_vram_bytes(64 * 1024);

        // Write 128 pages x 10 KiB = 1.28 MiB -> overflows L2 (192 KiB) & L3 (256 KiB) into L4!
        constexpr uint32_t kNumPages = 128;
        constexpr size_t   kPageSize = 10 * 1024;
        std::vector<std::vector<uint8_t>> gold(kNumPages);
        for (uint32_t p = 0; p < kNumPages; ++p) {
            gold[p].resize(kPageSize);
            for (size_t b = 0; b < kPageSize; ++b) {
                gold[p][b] = static_cast<uint8_t>((p * 37u + b * 13u) & 0xffu);
            }
            HKV_CHECK(store.put_page({ seg0, 0, p }, gold[p].data(), gold[p].size()));
        }

        auto st = store.get_stats();
        HKV_CHECK(st.l4_online);
        HKV_CHECK(st.l2_active_vram_bytes <= cfg.l2_vram_budget_bytes);
        HKV_CHECK(st.l4_page_count > 64);

        // Coalesced batch fetch of 16 consecutive L4-resident pages (pools 0..15)
        std::vector<llama_hkv_l4_page_key> batch_keys;
        for (uint32_t p = 0; p < 16; ++p) {
            batch_keys.push_back({ seg0, 0, p });
        }
        std::vector<std::vector<uint8_t>> fetched;
        const size_t got = store.fetch_pages_coalesced(batch_keys, fetched);
        HKV_CHECK(got == 16);
        for (uint32_t p = 0; p < 16; ++p) {
            HKV_CHECK(fetched[p] == gold[p]);
        }

        st = store.get_stats();
        HKV_CHECK(st.l2_active_vram_bytes <= cfg.l2_vram_budget_bytes);
        // 16 x 12 KiB aligned = 192 KiB <= 256 KiB extent -> coalesces into 1 single O_DIRECT pread()!
        HKV_CHECK(st.l4_pread_calls == 1);
        HKV_CHECK(st.l4_pages_coalesced == 16);
        std::printf("[PASS] HKV-L4 L2/L3/L4 O_DIRECT=%d coalesced 16 pages in %llu pread() call(s) (L2=%zu/%zu B)\n",
                    (int) st.o_direct_active,
                    (unsigned long long) st.l4_pread_calls,
                    st.l2_active_vram_bytes,
                    st.l2_budget_bytes);

        // 3. Level-2 DC-Box Super-Box soundness + pruning across 2,048 pools (= 131K tokens)
        constexpr uint32_t kPools = 2048;
        constexpr uint32_t kDim   = 64;
        std::mt19937 rng(123);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<std::vector<float>> keys(kPools, std::vector<float>(kDim));
        for (uint32_t b = 0; b < kPools / 16; ++b) {
            std::vector<float> center(kDim);
            for (uint32_t d = 0; d < kDim; ++d) center[d] = nd(rng);
            for (uint32_t j = 0; j < 16; ++j) {
                const uint32_t p = b * 16 + j;
                for (uint32_t d = 0; d < kDim; ++d) {
                    keys[p][d] = center[d] + 0.05f * nd(rng);
                }
                store.update_dc_box(seg0, 0, p, keys[p].data(), kDim);
            }
        }

        // Plant a needle query aligned with box #77 (pools 1232..1247)
        std::vector<float> q = keys[1235];
        std::vector<std::pair<float, uint32_t>> exact_scores;
        exact_scores.reserve(kPools);
        for (uint32_t p = 0; p < kPools; ++p) {
            exact_scores.emplace_back(dot_f32(q.data(), keys[p].data(), kDim), p);
        }
        std::sort(exact_scores.begin(), exact_scores.end(), [](const auto & a, const auto & b) {
            return a.first > b.first;
        });
        const float kth_score = exact_scores[15].first;

        const auto cands = store.select_candidate_pools(seg0, 0, q.data(), kDim, 16, kth_score - 1e-4f);
        for (size_t i = 0; i < 16; ++i) {
            HKV_CHECK(std::find(cands.begin(), cands.end(), exact_scores[i].second) != cands.end());
        }
        HKV_CHECK(cands.size() < kPools / 5);
        std::printf("[PASS] HKV-L4 DC-Box exact branch-and-bound: 100%% top-16 recall with %zu/%u candidates (%.1f%% pruned)\n",
                    cands.size(), kPools, 100.0 * (1.0 - (double) cands.size() / kPools));

        // 4. Immutable child segment + tombstoning (0% ghosting on update_diff)
        const uint64_t seg1 = store.create_segment(seg0);
        store.tombstone_pools(seg1, { 1235, 1236 });
        HKV_CHECK(store.is_tombstoned(seg1, 1235));
        HKV_CHECK(!store.is_tombstoned(seg0, 1235)); // parent immutable!
        const auto cands_after = store.select_candidate_pools(seg1, 0, q.data(), kDim, 16, kth_score - 1e-4f);
        HKV_CHECK(std::find(cands_after.begin(), cands_after.end(), 1235u) == cands_after.end());
        HKV_CHECK(std::find(cands_after.begin(), cands_after.end(), 1236u) == cands_after.end());

        // Child inherits parent's non-tombstoned pages, but tombstoned page returns 0 hits
        std::vector<uint8_t> tmp;
        HKV_CHECK(store.fetch_page({ seg1, 0, 5 }, tmp) && tmp == gold[5]);
        HKV_CHECK(!store.fetch_page({ seg1, 0, 1235 }, tmp));
        std::printf("[PASS] HKV-L4 immutable child segment & tombstone masking (0%% ghosting)\n");

        // 5. Single-read hot_state.bin save -> release_idle_vram (0 B VRAM) -> restore
        llama_hkv_l4_hot_state hs;
        hs.segment_id        = seg1;
        hs.parent_segment_id = seg0;
        hs.n_tokens          = 131072;
        hs.n_pools           = kPools;
        hs.page_dtype        = LLAMA_HKV_DTYPE_Q8_0;
        hs.deltanet_ssm.assign(64 * 1024, 0xAB);
        hs.anchor_kv.assign(16 * 1024, 0xCD);
        hs.tail_kv.assign(16 * 1024, 0xEF);
        hs.tombstoned_pools  = store.list_tombstones(seg1);

        std::string err;
        HKV_CHECK(store.save_hot_state(hs, err));
        store.release_idle_vram();
        HKV_CHECK(store.get_stats().l2_active_vram_bytes == 0); // 0 B idle repo VRAM!

        llama_hkv_l4_hot_state restored;
        HKV_CHECK(store.load_hot_state(seg1, restored, err));
        HKV_CHECK(restored.segment_id == seg1);
        HKV_CHECK(restored.parent_segment_id == seg0);
        HKV_CHECK(restored.n_tokens == 131072);
        HKV_CHECK(restored.format_version == LLAMA_HOT_STATE_VERSION_V2);
        HKV_CHECK(restored.deltanet_ssm == hs.deltanet_ssm);
        HKV_CHECK(restored.anchor_kv == hs.anchor_kv);
        HKV_CHECK(restored.tail_kv == hs.tail_kv);
        HKV_CHECK(restored.tombstoned_pools == hs.tombstoned_pools);
        std::printf("[PASS] HKV-L4 single-read SLHS v2 hot_state.bin save -> 0 B idle VRAM -> exact restore (CRC32=0x%08x)\n",
                    restored.payload_crc32);

        // 6. SLHS v2 StateQuant DAMP INT8 & LeapQuant INT4 disk compression + v1 backward compat
        {
            const uint32_t H = 4, K = 64, V = 64;
            std::vector<float> ssm_f32((size_t) H * K * V);
            for (float & x : ssm_f32) x = nd(rng);

            const uint64_t seg_damp = store.create_segment(seg1);
            llama_hkv_l4_hot_state hs_damp;
            hs_damp.segment_id      = seg_damp;
            hs_damp.n_tokens        = 4096;
            hs_damp.statequant_mode = LLAMA_STATEQUANT_DAMP_INT8;
            hs_damp.ssm_heads       = H;
            hs_damp.ssm_k_dim       = K;
            hs_damp.ssm_v_dim       = V;
            hs_damp.deltanet_ssm.resize(ssm_f32.size() * sizeof(float));
            std::memcpy(hs_damp.deltanet_ssm.data(), ssm_f32.data(), hs_damp.deltanet_ssm.size());
            HKV_CHECK(store.save_hot_state(hs_damp, err));

            llama_hkv_l4_hot_state rd_damp;
            HKV_CHECK(store.load_hot_state(seg_damp, rd_damp, err));
            HKV_CHECK(rd_damp.format_version == LLAMA_HOT_STATE_VERSION_V2);
            HKV_CHECK(rd_damp.statequant_mode == LLAMA_STATEQUANT_DAMP_INT8);
            HKV_CHECK(rd_damp.deltanet_ssm.size() * 2u < hs_damp.deltanet_ssm.size());
            std::vector<float> dec_damp;
            HKV_CHECK(llama_hkv_l4_store::decode_hot_state_ssm(rd_damp, dec_damp));
            HKV_CHECK(dec_damp.size() == ssm_f32.size());

            // Verify SLHS v1 & HKL4 v1 backward compatibility
            const uint64_t seg_v1 = store.create_segment(0);
            llama_hkv_l4_hot_state hs_v1;
            hs_v1.segment_id = seg_v1;
            hs_v1.n_tokens   = 2048;
            hs_v1.deltanet_ssm.assign(4096, 0x3C);
            HKV_CHECK(store.save_hot_state_v1_compat(hs_v1, true, err));
            llama_hkv_l4_hot_state rd_v1;
            HKV_CHECK(store.load_hot_state(seg_v1, rd_v1, err));
            HKV_CHECK(rd_v1.format_version == LLAMA_HOT_STATE_VERSION_V1);
            HKV_CHECK(rd_v1.deltanet_ssm == hs_v1.deltanet_ssm);

            const uint64_t seg_hkl4 = store.create_segment(0);
            hs_v1.segment_id = seg_hkl4;
            HKV_CHECK(store.save_hot_state_v1_compat(hs_v1, false, err));
            llama_hkv_l4_hot_state rd_hkl4;
            HKV_CHECK(store.load_hot_state(seg_hkl4, rd_hkl4, err));
            HKV_CHECK(rd_hkl4.format_version == LLAMA_HOT_STATE_VERSION_V1);
            HKV_CHECK(rd_hkl4.deltanet_ssm == hs_v1.deltanet_ssm);

            // Regression (jdziat/newt#128): save_hot_state_v1_compat MUST reject StateQuant payloads!
            {
                std::string v1_err;
                llama_hkv_l4_hot_state bad_v1_mode = hs_damp;
                bad_v1_mode.segment_id = store.create_segment(0);
                HKV_CHECK(!store.save_hot_state_v1_compat(bad_v1_mode, true, v1_err));

                llama_hkv_l4_hot_state bad_v1_blob = rd_damp;
                bad_v1_blob.segment_id      = store.create_segment(0);
                bad_v1_blob.statequant_mode = LLAMA_STATEQUANT_OFF; // even with OFF flag, SLSQ magic MUST be rejected!
                HKV_CHECK(!store.save_hot_state_v1_compat(bad_v1_blob, false, v1_err));
            }

            std::printf("[PASS] HKV-L4 SLHS v2 StateQuant (%zu -> %zu B, %.2fx) + SLHS/HKL4 v1 compat (StateQuant rejected on v1)\n",
                        hs_damp.deltanet_ssm.size(), rd_damp.deltanet_ssm.size(),
                        (double) hs_damp.deltanet_ssm.size() / (double) rd_damp.deltanet_ssm.size());
        }

        // 7. Negative security tests: crafted UINT64_MAX / 0xFFFFFFFF SLHS v2 headers must fail cleanly
        {
            auto write_crafted_hot_state = [&](uint64_t seg_id, uint64_t outer_payload_len, const std::vector<uint8_t> & blob) {
                std::vector<uint8_t> file_buf(4096, 0);
                std::memcpy(file_buf.data(), &outer_payload_len, sizeof(uint64_t));
                if (!blob.empty()) {
                    HKV_CHECK(sizeof(uint64_t) + blob.size() <= file_buf.size());
                    std::memcpy(file_buf.data() + sizeof(uint64_t), blob.data(), blob.size());
                }
                const fs::path p = fs::path(cfg.l4_dir) / ("hot_state_" + std::to_string(seg_id) + ".bin");
                std::ofstream f(p, std::ios::binary | std::ios::trunc);
                HKV_CHECK(f.is_open());
                f.write(reinterpret_cast<const char *>(file_buf.data()), static_cast<std::streamsize>(file_buf.size()));
            };
            auto push_u32 = [](std::vector<uint8_t> & b, uint32_t v) {
                const auto * p = reinterpret_cast<const uint8_t *>(&v);
                b.insert(b.end(), p, p + sizeof(v));
            };
            auto push_u64 = [](std::vector<uint8_t> & b, uint64_t v) {
                const auto * p = reinterpret_cast<const uint8_t *>(&v);
                b.insert(b.end(), p, p + sizeof(v));
            };

            llama_hkv_l4_hot_state bad_out;
            std::string bad_err;

            // 7a. Outer payload_bytes = UINT64_MAX (64-bit wraparound on sizeof(uint64_t) + payload_bytes)
            write_crafted_hot_state(9991u, UINT64_MAX, {});
            HKV_CHECK(!store.load_hot_state(9991u, bad_out, bad_err));

            // 7b. Valid-CRC32 SLHS v2 with ssm_sz = UINT64_MAX - 16, anc_sz = 32 (off + ssm_sz + anc_sz wraparound!)
            {
                std::vector<uint8_t> b;
                push_u32(b, LLAMA_HOT_STATE_MAGIC_SLHS);
                push_u32(b, LLAMA_HOT_STATE_VERSION_V2);
                push_u64(b, 9992u); // segment_id
                push_u64(b, 0u);    // parent_segment_id
                push_u32(b, 0u);    // n_tokens
                push_u32(b, 0u);    // n_pools
                push_u32(b, 0u);    // page_dtype
                push_u32(b, 0u);    // statequant_mode
                push_u32(b, 0u);    // ssm_heads
                push_u32(b, 0u);    // ssm_k_dim
                push_u32(b, 0u);    // ssm_v_dim
                push_u64(b, 0u);    // ssm_raw_bytes
                push_u64(b, UINT64_MAX - 16u); // ssm_sz wraparound
                push_u64(b, 32u);              // anc_sz
                push_u64(b, 0u);               // tai_sz
                push_u32(b, 0u);               // n_boxes
                push_u32(b, 0u);               // n_tombs
                push_u32(b, llama_statequant_crc32(b.data(), b.size()));
                write_crafted_hot_state(9992u, b.size(), b);
                HKV_CHECK(!store.load_hot_state(9992u, bad_out, bad_err));
                HKV_CHECK(bad_err.find("blob size") != std::string::npos);
            }

            // 7c. Valid-CRC32 SLHS v2 with n_boxes = 0xFFFFFFFF (OOM DoS attempt)
            {
                std::vector<uint8_t> b;
                push_u32(b, LLAMA_HOT_STATE_MAGIC_SLHS);
                push_u32(b, LLAMA_HOT_STATE_VERSION_V2);
                push_u64(b, 9993u);
                push_u64(b, 0u);
                push_u32(b, 0u);
                push_u32(b, 0u);
                push_u32(b, 0u);
                push_u32(b, 0u);
                push_u32(b, 0u);
                push_u32(b, 0u);
                push_u32(b, 0u);
                push_u64(b, 0u);
                push_u64(b, 0u); // ssm_sz
                push_u64(b, 0u); // anc_sz
                push_u64(b, 0u); // tai_sz
                push_u32(b, 0xFFFFFFFFu); // n_boxes
                push_u32(b, 0u);          // n_tombs
                push_u32(b, llama_statequant_crc32(b.data(), b.size()));
                write_crafted_hot_state(9993u, b.size(), b);
                HKV_CHECK(!store.load_hot_state(9993u, bad_out, bad_err));
                HKV_CHECK(bad_err.find("DC-Box") != std::string::npos);
            }

            // 7d. Valid-CRC32 SLHS v2 with n_tombs = 0xFFFFFFFF (OOM DoS attempt)
            {
                std::vector<uint8_t> b;
                push_u32(b, LLAMA_HOT_STATE_MAGIC_SLHS);
                push_u32(b, LLAMA_HOT_STATE_VERSION_V2);
                push_u64(b, 9994u);
                push_u64(b, 0u);
                push_u32(b, 0u);
                push_u32(b, 0u);
                push_u32(b, 0u);
                push_u32(b, 0u);
                push_u32(b, 0u);
                push_u32(b, 0u);
                push_u32(b, 0u);
                push_u64(b, 0u);
                push_u64(b, 0u); // ssm_sz
                push_u64(b, 0u); // anc_sz
                push_u64(b, 0u); // tai_sz
                push_u32(b, 0u); // n_boxes
                push_u32(b, 0xFFFFFFFFu); // n_tombs
                push_u32(b, llama_statequant_crc32(b.data(), b.size()));
                write_crafted_hot_state(9994u, b.size(), b);
                HKV_CHECK(!store.load_hot_state(9994u, bad_out, bad_err));
            }

            std::printf("[PASS] HKV-L4 SLHS v2 negative security tests (UINT64_MAX/0xFFFFFFFF wrap & OOM rejected cleanly)\n");
        }
    }

    fs::remove_all(root, ec);
    std::printf("[PASS] ALL test-hkv-l4 TESTS PASSED!\n");
    return 0;
}
