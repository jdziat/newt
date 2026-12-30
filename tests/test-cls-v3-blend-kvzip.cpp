#include "llama-cacheblend.h"
#include "llama-cls-v2.h"
#include "llama-hkv-l4.h"
#include "llama-kvzip.h"
#include "llama-statequant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

#define V3_CHECK(cond)                                                               \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                            \
        }                                                                            \
    } while (0)

int main() {
    const fs::path root = fs::temp_directory_path() /
        ("llama_test_cls_v3_" + std::to_string((unsigned long long) std::hash<std::thread::id>{}(std::this_thread::get_id())));
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    //
    // 1. CacheBlend + EPIC LegoLink: Out-of-order 10-file stitching + Hybrid DeltaNet tail plan
    //
    {
        constexpr uint32_t kChunks   = 10;
        constexpr uint32_t kTokChunk = 512;
        // Out-of-order permutation where chunks 0 and 1 remain an exact prefix match,
        // while chunks [7, 3, 9, 2, 8, 4, 6, 5] are reordered.
        const uint32_t order[kChunks] = { 0, 1, 7, 3, 9, 2, 8, 4, 6, 5 };

        std::vector<llama_cacheblend_chunk_input> inputs;
        inputs.reserve(kChunks);
        for (uint32_t pos_idx = 0; pos_idx < kChunks; ++pos_idx) {
            const uint32_t orig_idx = order[pos_idx];
            llama_cacheblend_chunk_input ci;
            ci.context_id    = "file_ctx_" + std::to_string(orig_idx);
            ci.label         = "src/mod_" + std::to_string(orig_idx) + ".cpp";
            ci.old_start_pos = orig_idx * kTokChunk;
            ci.n_tokens      = kTokChunk;
            ci.tokens.resize(kTokChunk);
            ci.hkv_divergence_scores.resize(kTokChunk);
            for (uint32_t t = 0; t < kTokChunk; ++t) {
                ci.tokens[t] = static_cast<int32_t>(orig_idx * 1000 + t + 1);
                // Higher HKV divergence near stitched seams
                ci.hkv_divergence_scores[t] = (t < 64) ? (2.0f - 0.02f * static_cast<float>(t)) : 0.1f;
            }
            // Simulate spurious BOS/boundary attention sink spike at token 0 of each independently prefilled file
            ci.boundary_attn_norms = { 12.5f, 1.1f, 1.0f, 0.95f };
            inputs.push_back(std::move(ci));
        }

        llama_cacheblend_config cfg;
        cfg.blend_ratio        = 0.15f;
        cfg.is_hybrid_deltanet = true;
        cfg.kpool_size         = 64;

        llama_cacheblend_compose_result res;
        std::string err;
        V3_CHECK(llama_cacheblend_compose(inputs, cfg, res, err));
        V3_CHECK(res.plan.chunks_stitched == kChunks);
        V3_CHECK(res.plan.total_tokens == kChunks * kTokChunk);
        V3_CHECK(res.composed_tokens.size() == res.plan.total_tokens);

        // Verify RoPE deltas: delta_pos = new_start - old_start
        V3_CHECK(res.plan.chunks[0].rope_delta_pos == 0 && res.plan.chunks[0].exact_prefix_match);
        V3_CHECK(res.plan.chunks[1].rope_delta_pos == 0 && res.plan.chunks[1].exact_prefix_match);
        V3_CHECK(res.plan.chunks[2].old_start_pos == 7u * kTokChunk);
        V3_CHECK(res.plan.chunks[2].new_start_pos == 2u * kTokChunk);
        V3_CHECK(res.plan.chunks[2].rope_delta_pos == -5LL * static_cast<int64_t>(kTokChunk));
        V3_CHECK(!res.plan.chunks[2].exact_prefix_match);

        // Verify EPIC LegoLink boundary sink suppression (chunk 0 BOS preserved; chunks 1..9 suppressed!)
        V3_CHECK(res.plan.chunks[0].epic_suppressed_positions.empty());
        V3_CHECK(res.plan.epic_sinks_suppressed >= 9u);
        V3_CHECK(res.epic_sink_mask[0] == 0u);
        V3_CHECK(res.epic_sink_mask[kTokChunk] == 1u);

        // Verify ~15% selective recomputation & >= 4x TTFT speedup
        V3_CHECK(res.plan.recompute_ratio >= 0.14f && res.plan.recompute_ratio <= 0.16f);
        V3_CHECK(res.plan.estimated_ttft_speedup >= 4.0);

        // Verify Hybrid DeltaNet prefix reuse + O(N) chunkwise tail refresh plan
        V3_CHECK(res.plan.deltanet_prefix_reuse_tokens == 2u * kTokChunk);
        V3_CHECK(res.plan.deltanet_tail_tokens == 8u * kTokChunk);
        V3_CHECK(res.plan.deltanet_chunkwise_refresh);
        V3_CHECK(res.plan.deltanet_refresh_chunk_indices.size() == 8u);

        // Verify exact in-place RoPE rotation (analytical angle check + round-trip)
        {
            std::vector<float> k_unit(64, 0.0f);
            for (uint32_t pair = 0; pair < 32u; ++pair) {
                k_unit[2u * pair] = 1.0f;
            }
            const int64_t delta = 5;
            const float   base  = 10000.0f;
            llama_cacheblend_apply_rope_delta(k_unit.data(), 1, 64, delta, base);
            for (uint32_t pair = 0; pair < 32u; ++pair) {
                const double inv_freq = std::pow(static_cast<double>(base), -2.0 * static_cast<double>(pair) / 64.0);
                const double angle    = static_cast<double>(delta) * inv_freq;
                V3_CHECK(std::fabs(k_unit[2u * pair]      - static_cast<float>(std::cos(angle))) < 1e-5f);
                V3_CHECK(std::fabs(k_unit[2u * pair + 1u] - static_cast<float>(std::sin(angle))) < 1e-5f);
            }
        }
        std::vector<float> k_orig(128), k_rot(128);
        for (size_t i = 0; i < 128; ++i) k_orig[i] = std::sin(0.13f * static_cast<float>(i + 1));
        k_rot = k_orig;
        llama_cacheblend_apply_rope_delta(k_rot.data(), 2, 64, -2560);
        llama_cacheblend_apply_rope_delta(k_rot.data(), 2, 64, +2560);
        for (size_t i = 0; i < 128; ++i) {
            V3_CHECK(std::fabs(k_orig[i] - k_rot[i]) < 1e-4f);
        }

        // Verify EPIC sink damping actually attenuates boundary spike rows while leaving others intact
        std::vector<float> rows(res.plan.total_tokens * 4u, 10.0f);
        llama_cacheblend_suppress_epic_sinks(rows.data(), res.plan.total_tokens, 4u, res.epic_sink_mask, 0.05f);
        V3_CHECK(std::fabs(rows[0] - 10.0f) < 1e-5f); // chunk 0 BOS untouched
        V3_CHECK(std::fabs(rows[kTokChunk * 4u] - 0.5f) < 1e-5f); // chunk 1 boundary suppressed to 5%

        std::printf("[PASS] 1a. CacheBlend+EPIC 10-file out-of-order stitching (recompute=%.1f%%, sinks=%u, deltanet_tail=%u, speedup=%.2fx)\n",
                    res.plan.recompute_ratio * 100.0f, res.plan.epic_sinks_suppressed,
                    res.plan.deltanet_tail_tokens, res.plan.estimated_ttft_speedup);

        // End-to-end ContextManager::compose_contexts() over 10 prefilled file contexts
        llama_hkv_l4_config l4_cfg;
        l4_cfg.l4_dir               = (root / "compose_l4").string();
        l4_cfg.l2_vram_budget_bytes = 512 * 1024;
        l4_cfg.l3_host_budget_bytes = 512 * 1024;
        llama_cls_context_manager mgr(l4_cfg);

        std::vector<std::string> file_cids;
        for (uint32_t i = 0; i < kChunks; ++i) {
            llama_cls_context_info ci;
            std::string body = "int fn_" + std::to_string(i) + "() { return " + std::to_string(i) + "; }\n" + std::string(1024, 'a' + static_cast<char>(i));
            V3_CHECK(mgr.prefill_files({{ "src/f" + std::to_string(i) + ".cpp", body }}, false, false, ci, err));
            file_cids.push_back(ci.context_id);
        }
        // Compose in reversed order!
        std::reverse(file_cids.begin(), file_cids.end());
        llama_cls_context_info composed;
        V3_CHECK(mgr.compose_contexts(file_cids, 0.15f, /*is_hybrid_deltanet=*/true, composed, err));
        V3_CHECK(composed.is_composed);
        V3_CHECK(composed.compose_telemetry.chunks_stitched == kChunks);
        V3_CHECK(composed.compose_telemetry.epic_sinks_suppressed >= 9u);
        V3_CHECK(composed.compose_telemetry.estimated_ttft_speedup >= 4.0);
        V3_CHECK(composed.files.size() == kChunks);
        std::printf("[PASS] 1b. ContextManager::compose_contexts() immutable stitched context '%s' (speedup=%.2fx)\n",
                    composed.context_id.c_str(), composed.compose_telemetry.estimated_ttft_speedup);

        // 1c. P1-5 Regression: Primer deduplication + selective recompute_ratio <= 0.25 + DeltaNet-only refresh
        {
            llama_hkv_l4_config p_cfg;
            p_cfg.l4_dir = (root / "primer_dedup_l4").string();
            llama_cls_context_manager pmgr(p_cfg);

            constexpr uint32_t kPrimerFiles = 5;
            constexpr uint32_t kPrimerToks  = 88;
            constexpr uint32_t kBodyToks    = 800;
            std::vector<int32_t> primer_tokens(kPrimerToks);
            for (uint32_t t = 0; t < kPrimerToks; ++t) {
                primer_tokens[t] = 50000 + static_cast<int32_t>(t);
            }

            std::vector<std::string> primed_cids;
            for (uint32_t fi = 0; fi < kPrimerFiles; ++fi) {
                std::vector<llama_cls_file_span> spans(2);
                spans[0].path        = "__deltanet_primer_64__";
                spans[0].pool_start  = 0;
                spans[0].pool_count  = 2;
                spans[0].token_start = 0;
                spans[0].token_count = kPrimerToks;
                spans[0].token_est   = kPrimerToks;
                spans[0].tokens      = primer_tokens;

                spans[1].path        = "src/mod_" + std::to_string(fi) + ".py";
                spans[1].pool_start  = 2;
                spans[1].pool_count  = 13;
                spans[1].token_start = kPrimerToks;
                spans[1].token_count = kBodyToks;
                spans[1].token_est   = kBodyToks;
                spans[1].tokens.resize(kBodyToks);
                for (uint32_t t = 0; t < kBodyToks; ++t) {
                    spans[1].tokens[t] = static_cast<int32_t>(1000 * (fi + 1) + t);
                }

                std::vector<int32_t> all_toks = primer_tokens;
                all_toks.insert(all_toks.end(), spans[1].tokens.begin(), spans[1].tokens.end());
                std::vector<uint8_t> dummy_state(1024, static_cast<uint8_t>(fi + 1));

                llama_cls_context_info ci;
                V3_CHECK(pmgr.register_gpu_context(spans, all_toks, dummy_state, 64, true, false, true, 12.0, ci, err));
                primed_cids.push_back(ci.context_id);
            }

            // Reorder files [0, 3, 1, 4, 2] and compose with blend_ratio=0.15
            const std::vector<std::string> reordered = {
                primed_cids[0], primed_cids[3], primed_cids[1], primed_cids[4], primed_cids[2]
            };
            llama_cls_context_info pcomp;
            V3_CHECK(pmgr.compose_contexts_auto(reordered, 0.15f, /*is_hybrid_deltanet=*/false, pcomp, err));
            V3_CHECK(pcomp.is_composed);

            // (a) __deltanet_primer_64__ must appear AT MOST ONCE (at index 0!)
            uint32_t primer_span_count = 0;
            for (size_t si = 0; si < pcomp.files.size(); ++si) {
                if (llama_cacheblend_is_primer_span(pcomp.files[si].path)) {
                    V3_CHECK(si == 0u);
                    ++primer_span_count;
                }
            }
            V3_CHECK(primer_span_count == 1u);
            V3_CHECK(pcomp.files.size() == kPrimerFiles + 1u);
            V3_CHECK(pcomp.compose_telemetry.primer_tokens_stripped == (kPrimerFiles - 1u) * kPrimerToks);
            V3_CHECK(pcomp.total_tokens == kPrimerToks + kPrimerFiles * kBodyToks);

            // (b) recompute_ratio <= 0.25 when blend_ratio = 0.15, with DeltaNet-only refresh accounted
            V3_CHECK(pcomp.compose_telemetry.recompute_ratio <= 0.25f);
            V3_CHECK(pcomp.compose_telemetry.recompute_ratio >= 0.14f);
            V3_CHECK(pcomp.compose_telemetry.deltanet_chunkwise_refresh);
            V3_CHECK(pcomp.compose_telemetry.deltanet_only_refresh_tokens > 0u);
            V3_CHECK(pcomp.compose_telemetry.estimated_ttft_speedup >= 4.0);

            std::printf("[PASS] 1c. Primer dedup (primers=%u, stripped=%u tok) + selective compose (recompute=%.2f%%, dn_only=%u, speedup=%.2fx)\n",
                        primer_span_count, pcomp.compose_telemetry.primer_tokens_stripped,
                        pcomp.compose_telemetry.recompute_ratio * 100.0f,
                        pcomp.compose_telemetry.deltanet_only_refresh_tokens,
                        pcomp.compose_telemetry.estimated_ttft_speedup);

            // 1d. Regression: 10-file (~15.5K tok) GPU-prefilled compose with large hot_state uses zero-copy
            //     hot_state alias (< 100 ms wall!) and preserves load_gpu_hot_state() + bundle export/import!
            llama_hkv_l4_config fast_cfg;
            fast_cfg.l4_dir = (root / "fast_compose_l4").string();
            llama_cls_context_manager fmgr(fast_cfg);

            constexpr uint32_t kFastFiles  = 10;
            constexpr uint32_t kFastPrimer = 64;
            constexpr uint32_t kFastBody   = 1540; // 64 + 10 * 1540 = 15,464 tokens
            std::vector<int32_t> fprimer(kFastPrimer);
            for (uint32_t t = 0; t < kFastPrimer; ++t) fprimer[t] = 60000 + static_cast<int32_t>(t);
            // Simulate a multi-MiB GPU sequence state blob per file
            std::vector<uint8_t> big_gpu_state(4u << 20, 0x5Au);

            std::vector<std::string> fast_cids;
            fast_cids.reserve(kFastFiles);
            for (uint32_t fi = 0; fi < kFastFiles; ++fi) {
                std::vector<llama_cls_file_span> spans(2);
                spans[0].path        = "__deltanet_primer_64__";
                spans[0].pool_start  = 0;
                spans[0].pool_count  = 16;
                spans[0].token_start = 0;
                spans[0].token_count = kFastPrimer;
                spans[0].token_est   = kFastPrimer;
                spans[0].tokens      = fprimer;

                spans[1].path        = "src/fast_" + std::to_string(fi) + ".cpp";
                spans[1].pool_start  = 16;
                spans[1].pool_count  = kFastBody / 4u;
                spans[1].token_start = kFastPrimer;
                spans[1].token_count = kFastBody;
                spans[1].token_est   = kFastBody;
                spans[1].tokens.resize(kFastBody);
                for (uint32_t t = 0; t < kFastBody; ++t) {
                    spans[1].tokens[t] = static_cast<int32_t>(10000 * (fi + 1) + t);
                }

                std::vector<int32_t> all_toks = fprimer;
                all_toks.insert(all_toks.end(), spans[1].tokens.begin(), spans[1].tokens.end());
                big_gpu_state[0] = static_cast<uint8_t>(fi + 1u);

                llama_cls_context_info ci;
                V3_CHECK(fmgr.register_gpu_context(spans, all_toks, big_gpu_state, 4, true, false, true, 10.0, ci, err));
                fast_cids.push_back(ci.context_id);
            }

            std::vector<std::string> fast_order = {
                fast_cids[0], fast_cids[7], fast_cids[2], fast_cids[9], fast_cids[4],
                fast_cids[1], fast_cids[8], fast_cids[3], fast_cids[6], fast_cids[5]
            };
            llama_cls_context_info fcomp;
            const auto t_cb0 = std::chrono::steady_clock::now();
            V3_CHECK(fmgr.compose_contexts_auto(fast_order, 0.15f, /*is_hybrid_deltanet=*/true, fcomp, err));
            const double cb_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cb0).count();
            V3_CHECK(fcomp.is_composed);
            V3_CHECK(fcomp.total_tokens == kFastPrimer + kFastFiles * kFastBody);
            V3_CHECK(fcomp.compose_telemetry.estimated_ttft_speedup >= 4.5);
            V3_CHECK(fcomp.hot_state_bytes == big_gpu_state.size());

            // Verify zero-copy aliased load_gpu_hot_state returns chunk 0's exact state bytes
            llama_hkv_l4_hot_state fhs;
            V3_CHECK(fmgr.load_gpu_hot_state(fcomp.segment_id, fhs, err));
            V3_CHECK(fhs.deltanet_ssm.size() == big_gpu_state.size());
            V3_CHECK(fhs.deltanet_ssm[0] == 1u); // chunk 0's tag
            V3_CHECK(fhs.n_tokens == fcomp.total_tokens);

            // Verify bundle export on zero-copy composed context includes hot_state seamlessly
            std::vector<uint8_t> fbundle;
            V3_CHECK(fmgr.export_context_bundle(fcomp.context_id, fbundle, err));
            V3_CHECK(fbundle.size() > big_gpu_state.size());

            std::printf("[PASS] 1d. Fast 10-file (15.5K tok) CacheBlend compose in %.2f ms (zero-copy hot_state alias + export verified, speedup=%.2fx)\n",
                        cb_ms, fcomp.compose_telemetry.estimated_ttft_speedup);

            // 1e. Regression: 10-file out-of-order CacheBlend composition preserves reordered file-7
            //     BUILD_MANIFEST_ID token span cleanly with primers == 1, recompute_ratio <= 0.20,
            //     and non-empty token recovery via get_context_tokens().
            {
                llama_hkv_l4_config manifest_cfg;
                manifest_cfg.l4_dir = (root / "manifest_canary_l4").string();
                llama_cls_context_manager mmgr(manifest_cfg);

                constexpr uint32_t kManifestFiles  = 10;
                constexpr uint32_t kManifestPrimer = 64;
                constexpr uint32_t kManifestBody   = 1540; // 64 + 10 * 1540 = 15,464 tokens
                constexpr uint32_t kManifestOffset = kManifestBody / 2u;
                // Distinct token sequence representing BUILD_MANIFEST_ID="NEWT_BUILD_49281"
                // and RELEASE_REGION="US-WEST-7" embedded in file #7
                const std::vector<int32_t> manifest_tokens = {
                    849281, 849282, 849283, 849284, 849285, 849286, 849287, 849288,
                    870001, 870002, 870003, 870004, 870005, 870006, 870007, 870008
                };

                std::vector<int32_t> mprimer(kManifestPrimer);
                for (uint32_t t = 0; t < kManifestPrimer; ++t) {
                    mprimer[t] = 61000 + static_cast<int32_t>(t);
                }
                std::vector<uint8_t> mstate(64u << 10, 0x4Du);

                std::vector<std::string> manifest_cids;
                manifest_cids.reserve(kManifestFiles);
                for (uint32_t fi = 0; fi < kManifestFiles; ++fi) {
                    std::vector<llama_cls_file_span> spans(2);
                    spans[0].path        = "__deltanet_primer_64__";
                    spans[0].pool_start  = 0;
                    spans[0].pool_count  = 16;
                    spans[0].token_start = 0;
                    spans[0].token_count = kManifestPrimer;
                    spans[0].token_est   = kManifestPrimer;
                    spans[0].tokens      = mprimer;

                    spans[1].path        = "src/service_mod_" + std::to_string(fi) + ".py";
                    spans[1].pool_start  = 16;
                    spans[1].pool_count  = kManifestBody / 4u;
                    spans[1].token_start = kManifestPrimer;
                    spans[1].token_count = kManifestBody;
                    spans[1].token_est   = kManifestBody;
                    spans[1].tokens.resize(kManifestBody);
                    for (uint32_t t = 0; t < kManifestBody; ++t) {
                        spans[1].tokens[t] = static_cast<int32_t>(20000 * (fi + 1) + t);
                    }
                    if (fi == 7u) {
                        for (size_t k = 0; k < manifest_tokens.size(); ++k) {
                            spans[1].tokens[kManifestOffset + k] = manifest_tokens[k];
                        }
                    }

                    std::vector<int32_t> all_toks = mprimer;
                    all_toks.insert(all_toks.end(), spans[1].tokens.begin(), spans[1].tokens.end());
                    mstate[0] = static_cast<uint8_t>(fi + 1u);

                    llama_cls_context_info ci;
                    V3_CHECK(mmgr.register_gpu_context(spans, all_toks, mstate, 4, true, false, true, 8.0, ci, err));
                    manifest_cids.push_back(ci.context_id);
                }

                // Out-of-order permutation moving file #7 from index 7 -> reordered position 1
                const std::vector<std::string> reorder = {
                    manifest_cids[0], manifest_cids[7], manifest_cids[2], manifest_cids[9], manifest_cids[4],
                    manifest_cids[1], manifest_cids[8], manifest_cids[3], manifest_cids[6], manifest_cids[5]
                };
                llama_cls_context_info mcomp;
                V3_CHECK(mmgr.compose_contexts_auto(reorder, 0.15f, /*is_hybrid_deltanet=*/true, mcomp, err));
                V3_CHECK(mcomp.is_composed);

                // Verify exactly 1 leading primer remains and 9 redundant primers were stripped
                uint32_t primers = 0;
                const llama_cls_file_span * file7_span = nullptr;
                for (size_t si = 0; si < mcomp.files.size(); ++si) {
                    if (llama_cacheblend_is_primer_span(mcomp.files[si].path)) {
                        V3_CHECK(si == 0u);
                        ++primers;
                    }
                    if (mcomp.files[si].path == "src/service_mod_7.py") {
                        V3_CHECK(si == 2u); // index 0 = primer, index 1 = file 0, index 2 = reordered file 7
                        file7_span = &mcomp.files[si];
                    }
                }
                V3_CHECK(primers == 1u);
                V3_CHECK(mcomp.files.size() == kManifestFiles + 1u);
                V3_CHECK(mcomp.compose_telemetry.primer_tokens_stripped == (kManifestFiles - 1u) * kManifestPrimer);
                V3_CHECK(mcomp.compose_telemetry.recompute_ratio <= 0.20f);
                V3_CHECK(mcomp.compose_telemetry.recompute_ratio >= 0.14f);
                V3_CHECK(file7_span != nullptr);
                V3_CHECK(file7_span->token_start == kManifestPrimer + kManifestBody);
                V3_CHECK(file7_span->token_count == kManifestBody);
                V3_CHECK(file7_span->tokens.size() == kManifestBody);

                // Verify non-empty composed token recovery preserves file-7's BUILD_MANIFEST_ID span bit-for-bit
                std::vector<int32_t> recovered_tokens;
                V3_CHECK(mmgr.get_context_tokens(mcomp.context_id, recovered_tokens));
                V3_CHECK(!recovered_tokens.empty());
                V3_CHECK(recovered_tokens.size() == mcomp.total_tokens);
                V3_CHECK(recovered_tokens.size() == kManifestPrimer + kManifestFiles * kManifestBody);
                for (size_t k = 0; k < manifest_tokens.size(); ++k) {
                    V3_CHECK(file7_span->tokens[kManifestOffset + k] == manifest_tokens[k]);
                    V3_CHECK(recovered_tokens[file7_span->token_start + kManifestOffset + k] == manifest_tokens[k]);
                }

                std::printf("[PASS] 1e. 10-file out-of-order CacheBlend preserves file-7 BUILD_MANIFEST_ID span (primers=%u, stripped=%u tok, recompute=%.2f%%, recovered=%zu tok)\n",
                            primers, mcomp.compose_telemetry.primer_tokens_stripped,
                            mcomp.compose_telemetry.recompute_ratio * 100.0f, recovered_tokens.size());
            }
        }
    }

    //
    // 2. KVzip Query-Agnostic Compression: auto-engage >= 16K tokens, 0.35 ratio, BOS/recent preservation, RULER drift guard
    //
    {
        constexpr uint32_t kPools = 300; // 300 * 64 = 19,200 tokens >= 16,384
        constexpr uint32_t kDim   = 64;
        std::mt19937 rng(42);
        std::normal_distribution<float> noise(0.0f, 0.02f);

        // Build 8 semantic cluster prototypes + low-energy redundant copies (typical 16K+ repo context)
        std::vector<std::vector<float>> clusters(8, std::vector<float>(kDim, 0.0f));
        for (size_t c = 0; c < clusters.size(); ++c) {
            for (uint32_t d = 0; d < kDim; ++d) {
                clusters[c][d] = std::sin(static_cast<float>((c + 1u) * (d + 3u)) * 0.37f);
            }
        }

        std::vector<llama_kvzip_pool_descriptor> pools(kPools);
        for (uint32_t p = 0; p < kPools; ++p) {
            pools[p].pool_id = p;
            pools[p].key_signature = clusters[p % clusters.size()];
            for (float & v : pools[p].key_signature) v += noise(rng);
            pools[p].attn_norm = (p < 2 || p >= kPools - 4 || (p % 3 == 0)) ? 3.0f : 0.25f;
        }

        llama_kvzip_config kcfg;
        kcfg.min_tokens       = 16384;
        kcfg.keep_ratio       = 0.35f;
        kcfg.sink_pools       = 2;
        kcfg.recent_pools     = 4;
        kcfg.min_recon_cosine = 0.995f;

        // Below 16K tokens -> must NOT engage
        const auto res_short = llama_kvzip_compress(pools, 8192, kcfg);
        V3_CHECK(!res_short.applied && res_short.kept_pools == kPools && res_short.pruned_pools == 0);

        // At 19,200 tokens -> MUST engage cleanly near 0.35 keep_ratio with cosine >= 0.995
        const auto res_long = llama_kvzip_compress(pools, 19200, kcfg);
        V3_CHECK(res_long.applied);
        V3_CHECK(res_long.pruned_pools > 0);
        V3_CHECK(res_long.effective_keep_ratio >= 0.34f && res_long.effective_keep_ratio <= 0.42f);
        V3_CHECK(res_long.reconstruction_cosine >= 0.995f);

        // Verify BOS sinks (0, 1) and recent window (296..299) are ALWAYS preserved
        auto has_id = [](const std::vector<uint32_t> & v, uint32_t id) {
            return std::find(v.begin(), v.end(), id) != v.end();
        };
        V3_CHECK(has_id(res_long.kept_pool_ids, 0u));
        V3_CHECK(has_id(res_long.kept_pool_ids, 1u));
        for (uint32_t p = kPools - 4; p < kPools; ++p) {
            V3_CHECK(has_id(res_long.kept_pool_ids, p));
        }

        // RULER Drift Guard: 64 orthogonal equal-energy unique needles -> pruning to 0.35 drops cosine < 0.995,
        // so KVzip MUST automatically widen keep_ratio until reconstruction_cosine >= 0.995!
        std::vector<llama_kvzip_pool_descriptor> ruler_pools(64);
        for (uint32_t p = 0; p < 64; ++p) {
            ruler_pools[p].pool_id = p;
            ruler_pools[p].key_signature.assign(64, 0.0f);
            ruler_pools[p].key_signature[p] = 1.0f; // mutually orthogonal unique needles!
            ruler_pools[p].attn_norm = 1.0f;
        }
        const auto res_ruler = llama_kvzip_compress(ruler_pools, 20000, kcfg);
        V3_CHECK(res_ruler.applied);
        V3_CHECK(res_ruler.widen_iterations > 0);
        V3_CHECK(res_ruler.effective_keep_ratio > 0.35f);
        V3_CHECK(res_ruler.reconstruction_cosine >= 0.995f);

        // Verify KVzip auto-engages inside llama_cls_context_manager stacked with OSCAR2 + StateQuant!
        llama_hkv_l4_config sq_cfg;
        sq_cfg.l4_dir          = (root / "kvzip_l4").string();
        sq_cfg.page_dtype      = LLAMA_HKV_DTYPE_OSCAR2;
        sq_cfg.statequant_mode = LLAMA_STATEQUANT_LEAP_INT4;
        llama_cls_context_manager kmgr(sq_cfg);
        kmgr.set_kvzip_config(kcfg);

        // Build a >= 16K token file (~81 KiB of structured repeated code blocks -> ~20K tokens)
        std::string big_repo;
        big_repo.reserve(85000);
        for (int i = 0; i < 900; ++i) {
            big_repo += "int handler_block_" + std::to_string(i % 6) + "(int x) { return x * 3 + 7; } // repeated boilerplate line\n";
        }
        llama_cls_context_info kinfo;
        std::string kerr;
        V3_CHECK(kmgr.prefill_files({{ "src/big_repo.cpp", big_repo }}, false, true, kinfo, kerr));
        V3_CHECK(kinfo.total_tokens_est >= 16384u);
        V3_CHECK(kinfo.kvzip_applied);
        V3_CHECK(kinfo.kvzip_pruned_pools > 0);
        V3_CHECK(kinfo.kvzip_kept_pools == kinfo.live_pools);
        V3_CHECK(kinfo.kvzip_recon_cosine >= 0.995f);

        std::printf("[PASS] 2. KVzip auto-engage >=16K (ratio=%.2f, kept=%u, pruned=%u, cos=%.4f; RULER widened in %u iters to %.2f)\n",
                    kinfo.kvzip_ratio, kinfo.kvzip_kept_pools, kinfo.kvzip_pruned_pools, kinfo.kvzip_recon_cosine,
                    res_ruler.widen_iterations, res_ruler.effective_keep_ratio);

        // 2d. Regression: 24K-token (6,000-pool, kpool=4) needle-in-a-haystack with 3 unique embedded needles!
        //     Verifies BOTH direct llama_kvzip_compress() AND end-to-end register_gpu_context()
        //     genuinely prune >= 50% of pools (>= 3,000 pruned, ratio <= 0.50), retain 100% (3/3) needles,
        //     and cut actual L2/KV pool memory >= 2x!
        {
            constexpr uint32_t kHaystackPools = 6000;
            constexpr uint32_t kKpool         = 4;
            constexpr uint32_t kTotalTokens   = kHaystackPools * kKpool; // 24,000 tokens
            const uint32_t needle_pools[3]    = { 900u, 3000u, 5100u };

            // Build 24,000 synthetic tokens: repetitive structured telemetry haystack across 8 shards
            // with 3 unique rare-token needles at 15%, 50%, and 85% depth!
            std::vector<int32_t> hay_tokens(kTotalTokens);
            for (uint32_t p = 0; p < kHaystackPools; ++p) {
                const uint32_t shard   = p / (kHaystackPools / 8u);
                const uint32_t pattern = p % 16u;
                for (uint32_t k = 0; k < kKpool; ++k) {
                    hay_tokens[p * kKpool + k] = static_cast<int32_t>(100 + (shard % 8u) * 32 + (pattern * 4u + k) % 48u);
                }
            }
            // Embed 3 unique needle spans (unique rare token IDs that appear nowhere else in the haystack)
            for (uint32_t ni = 0; ni < 3u; ++ni) {
                const uint32_t np = needle_pools[ni];
                for (uint32_t k = 0; k < kKpool; ++k) {
                    hay_tokens[np * kKpool + k] = static_cast<int32_t>(900000 + ni * 100 + k);
                }
            }

            // (i) Direct llama_kvzip_compress() with default calibrated config (min_recon_cosine = 0.85)
            //     using 64-dim hashed signatures (even with uniform attn_norm = 1.0 and token_rarity = 0!)
            std::vector<llama_kvzip_pool_descriptor> direct_pools(kHaystackPools);
            for (uint32_t p = 0; p < kHaystackPools; ++p) {
                direct_pools[p].pool_id = p;
                direct_pools[p].key_signature.assign(64u, 0.0f);
                for (uint32_t k = 0; k < kKpool; ++k) {
                    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(hay_tokens[p * kKpool + k])) * 0x9e3779b97f4a7c15ULL;
                    h ^= h >> 30;
                    h *= 0xbf58476d1ce4e5b9ULL;
                    h ^= h >> 27;
                    direct_pools[p].key_signature[h % 64u] += ((h >> 63) & 1u) ? -1.0f : 1.0f;
                }
                float n2 = 0.0f;
                for (float v : direct_pools[p].key_signature) n2 += v * v;
                if (n2 > 1e-12f) {
                    const float inv = 1.0f / std::sqrt(n2);
                    for (float & v : direct_pools[p].key_signature) v *= inv;
                }
                direct_pools[p].attn_norm = 1.0f;
            }

            llama_kvzip_config def_cfg; // default min_recon_cosine = 0.85, keep_ratio = 0.35
            V3_CHECK(std::fabs(def_cfg.min_recon_cosine - 0.85f) < 1e-5f);
            const auto direct_res = llama_kvzip_compress(direct_pools, kTotalTokens, def_cfg);
            V3_CHECK(direct_res.applied);
            V3_CHECK(direct_res.pruned_pools >= 3000u);
            V3_CHECK(direct_res.effective_keep_ratio <= 0.50f);
            V3_CHECK(direct_res.reconstruction_cosine >= def_cfg.min_recon_cosine);
            for (uint32_t np : needle_pools) {
                V3_CHECK(has_id(direct_res.kept_pool_ids, np));
            }

            // (ii) End-to-end register_gpu_context() A/B: KVzip OFF vs KVzip ON (0.35)
            std::vector<llama_cls_file_span> spans(8);
            for (uint32_t fi = 0; fi < 8u; ++fi) {
                spans[fi].path        = "shard_" + std::to_string(fi) + ".py";
                spans[fi].pool_start  = fi * (kHaystackPools / 8u);
                spans[fi].pool_count  = kHaystackPools / 8u;
                spans[fi].token_start = spans[fi].pool_start * kKpool;
                spans[fi].token_count = spans[fi].pool_count * kKpool;
                spans[fi].token_est   = spans[fi].token_count;
            }
            std::vector<uint8_t> gpu_state(2u << 20, 0x3Cu);

            llama_hkv_l4_config off_l4;
            off_l4.l4_dir = (root / "kvzip_24k_off").string();
            llama_cls_context_manager mgr_off(off_l4);
            llama_kvzip_config cfg_off;
            cfg_off.enabled = false;
            mgr_off.set_kvzip_config(cfg_off);

            llama_cls_context_info info_off;
            std::string err24;
            V3_CHECK(mgr_off.register_gpu_context(spans, hay_tokens, gpu_state, kKpool, true, false, true, 50.0, info_off, err24));
            V3_CHECK(!info_off.kvzip_applied);
            V3_CHECK(info_off.kvzip_pruned_pools == 0u);

            llama_hkv_l4_config on_l4;
            on_l4.l4_dir = (root / "kvzip_24k_on").string();
            llama_cls_context_manager mgr_on(on_l4);
            llama_kvzip_config cfg_on; // defaults: enabled=true, keep_ratio=0.35, min_recon_cosine=0.85
            mgr_on.set_kvzip_config(cfg_on);

            llama_cls_context_info info_on;
            V3_CHECK(mgr_on.register_gpu_context(spans, hay_tokens, gpu_state, kKpool, true, false, true, 50.0, info_on, err24));
            V3_CHECK(info_on.kvzip_applied);
            V3_CHECK(info_on.kvzip_pruned_pools >= 3000u);
            V3_CHECK(info_on.kvzip_ratio <= 0.50f);
            V3_CHECK(info_on.kvzip_kept_pools == info_on.live_pools);
            V3_CHECK(info_on.tombstone_list.size() == info_on.kvzip_pruned_pools);

            // ALL 3 unique needles MUST NOT be in tombstone_list!
            for (uint32_t np : needle_pools) {
                V3_CHECK(!has_id(info_on.tombstone_list, np));
            }
            // Actual L2 page count & active VRAM must drop >= 2x!
            const auto st_off = mgr_off.store_stats();
            const auto st_on  = mgr_on.store_stats();
            V3_CHECK(st_on.l2_page_count * 2u <= st_off.l2_page_count);
            V3_CHECK(info_on.active_vram_bytes * 2u <= info_off.active_vram_bytes);

            std::printf("[PASS] 2d. 24K (6000-pool) KVzip needle haystack: pruned=%u/%u (ratio=%.3f, cos=%.4f, needles=3/3 kept, L2 pages %zu -> %zu)\n",
                        info_on.kvzip_pruned_pools, info_on.total_pools, info_on.kvzip_ratio,
                        info_on.kvzip_recon_cosine, st_off.l2_page_count, st_on.l2_page_count);

            // (iii) Noisy / phase-shifted 30K (7,519-pool, kpool=4) needle haystack where boilerplate
            //       pools vary by line/index (non-identical signatures!) and one needle value uses
            //       common digit tokens adjacent to its unique key (testing bigram IDF + +/-2 halo!).
            constexpr uint32_t kPools30k = 7519;
            constexpr uint32_t kToks30k  = kPools30k * kKpool; // 30,076 tokens
            std::vector<int32_t> noisy_toks(kToks30k);
            for (uint32_t p = 0; p < kPools30k; ++p) {
                const uint32_t pat = p % 12u;
                // 3 boilerplate tokens + 1 varying index token (0..199) so pools are NOT exact duplicates
                noisy_toks[p * kKpool + 0] = static_cast<int32_t>(200 + pat * 3u);
                noisy_toks[p * kKpool + 1] = static_cast<int32_t>(201 + pat * 3u);
                noisy_toks[p * kKpool + 2] = static_cast<int32_t>(202 + pat * 3u);
                noisy_toks[p * kKpool + 3] = static_cast<int32_t>(10 + (p % 200u));
            }
            // Needle 0 at pool 1100 (unique key+value)
            const uint32_t n30_0 = 1100u;
            noisy_toks[n30_0 * kKpool + 0] = 950001;
            noisy_toks[n30_0 * kKpool + 1] = 950002;
            noisy_toks[n30_0 * kKpool + 2] = 950003;
            noisy_toks[n30_0 * kKpool + 3] = 950004;
            // Needle 1 at pool 3750 (unique key) + pool 3751 (ONLY common digit tokens from 10..209!)
            const uint32_t n30_1_key = 3750u;
            const uint32_t n30_1_val = 3751u;
            noisy_toks[n30_1_key * kKpool + 0] = 960001;
            noisy_toks[n30_1_key * kKpool + 1] = 960002;
            noisy_toks[n30_1_key * kKpool + 2] = 960003;
            noisy_toks[n30_1_key * kKpool + 3] = 14;
            noisy_toks[n30_1_val * kKpool + 0] = 18;
            noisy_toks[n30_1_val * kKpool + 1] = 19;
            noisy_toks[n30_1_val * kKpool + 2] = 11;
            noisy_toks[n30_1_val * kKpool + 3] = 13;
            // Needle 2 at pool 6400 (unique key+value)
            const uint32_t n30_2 = 6400u;
            noisy_toks[n30_2 * kKpool + 0] = 970001;
            noisy_toks[n30_2 * kKpool + 1] = 970002;
            noisy_toks[n30_2 * kKpool + 2] = 970003;
            noisy_toks[n30_2 * kKpool + 3] = 970004;

            std::vector<llama_cls_file_span> spans30(1);
            spans30[0].path        = "noisy_30k.py";
            spans30[0].pool_start  = 0;
            spans30[0].pool_count  = kPools30k;
            spans30[0].token_start = 0;
            spans30[0].token_count = kToks30k;
            spans30[0].token_est   = kToks30k;

            llama_hkv_l4_config n30_l4;
            n30_l4.l4_dir = (root / "kvzip_30k_noisy").string();
            llama_cls_context_manager mgr30(n30_l4);
            // Verify LLAMA_KVZIP_MIN_RECON_COSINE env parsing too
            setenv("LLAMA_KVZIP_MIN_RECON_COSINE", "0.85", 1);
            const auto env_cfg = llama_kvzip_config_from_env();
            unsetenv("LLAMA_KVZIP_MIN_RECON_COSINE");
            V3_CHECK(std::fabs(env_cfg.min_recon_cosine - 0.85f) < 1e-5f);
            mgr30.set_kvzip_config(env_cfg);

            llama_cls_context_info info30;
            V3_CHECK(mgr30.register_gpu_context(spans30, noisy_toks, gpu_state, kKpool, true, false, true, 60.0, info30, err24));
            V3_CHECK(info30.kvzip_applied);
            V3_CHECK(info30.kvzip_pruned_pools >= 4000u);
            V3_CHECK(info30.kvzip_ratio >= 0.34f && info30.kvzip_ratio <= 0.46f);
            V3_CHECK(!has_id(info30.tombstone_list, n30_0));
            V3_CHECK(!has_id(info30.tombstone_list, n30_1_key));
            V3_CHECK(!has_id(info30.tombstone_list, n30_1_val));
            V3_CHECK(!has_id(info30.tombstone_list, n30_2));

            std::printf("[PASS] 2e. Noisy 30K (7519-pool) KVzip split-needle haystack: pruned=%u/%u (ratio=%.3f, cos=%.4f, all 3 needles + split digit pool kept)\n",
                        info30.kvzip_pruned_pools, info30.total_pools, info30.kvzip_ratio, info30.kvzip_recon_cosine);
        }
    }

    //
    // 3. io_uring L4 Batched Read/Write Round-Trip + CRC32 Bundle Export/Import + Negative Security Tests
    //
    {
        llama_hkv_l4_config cfg;
        cfg.l4_dir               = (root / "uring_l4").string();
        cfg.l2_vram_budget_bytes = 16 * 1024;
        cfg.l3_host_budget_bytes = 16 * 1024;
        cfg.prefer_o_direct      = false; // exercise clean buffered/io_uring batch path on tmpfs/ext4
        cfg.prefer_io_uring      = true;

        llama_hkv_l4_store store(cfg);
        const uint64_t seg = store.create_segment(0);

        constexpr uint32_t kNumPages = 32;
        std::vector<llama_hkv_l4_page_key> keys;
        std::vector<std::vector<uint8_t>>       pages;
        keys.reserve(kNumPages);
        pages.reserve(kNumPages);
        for (uint32_t p = 0; p < kNumPages; ++p) {
            keys.push_back({ seg, 0, p });
            std::vector<uint8_t> payload(4096);
            for (size_t b = 0; b < payload.size(); ++b) {
                payload[b] = static_cast<uint8_t>((p * 37u + b * 13u) & 0xFFu);
            }
            pages.push_back(std::move(payload));
        }

        const size_t written = store.put_pages_batch(keys, pages, /*spill_directly_to_l4=*/true);
        V3_CHECK(written == kNumPages);

        std::vector<std::vector<uint8_t>> fetched;
        const size_t got = store.fetch_pages_coalesced(keys, fetched);
        V3_CHECK(got == kNumPages);
        for (uint32_t p = 0; p < kNumPages; ++p) {
            V3_CHECK(fetched[p] == pages[p]);
        }
        const auto st = store.get_stats();
        if (st.io_uring_active) {
            V3_CHECK(st.io_uring_batches >= 2u);
            V3_CHECK(st.io_uring_ops >= kNumPages);
        }
        std::printf("[PASS] 3a. HKV-L4 batched round-trip (%u pages, io_uring_active=%s, batches=%llu, ops=%llu)\n",
                    kNumPages, st.io_uring_active ? "true" : "false",
                    (unsigned long long) st.io_uring_batches, (unsigned long long) st.io_uring_ops);

        // CRC32 Context Bundle export -> import across two independent context managers (P2P migration!)
        llama_hkv_l4_config src_cfg;
        src_cfg.l4_dir = (root / "bundle_src").string();
        llama_cls_context_manager mgr_src(src_cfg);

        std::vector<llama_cls_file_span> spans(2);
        spans[0].path = "alpha.rs"; spans[0].pool_start = 0; spans[0].pool_count = 1; spans[0].token_start = 0;  spans[0].token_count = 64; spans[0].tokens.assign(64, 11);
        spans[1].path = "beta.rs";  spans[1].pool_start = 1; spans[1].pool_count = 1; spans[1].token_start = 64; spans[1].token_count = 64; spans[1].tokens.assign(64, 22);
        std::vector<int32_t> toks(128, 11);
        std::fill(toks.begin() + 64, toks.end(), 22);
        std::vector<uint8_t> gpu_state(8192);
        for (size_t i = 0; i < gpu_state.size(); ++i) gpu_state[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);

        llama_cls_context_info src_info;
        std::string err;
        V3_CHECK(mgr_src.register_gpu_context(spans, toks, gpu_state, 64, true, false, true, 5.2, src_info, err));

        std::vector<uint8_t> bundle;
        V3_CHECK(mgr_src.export_context_bundle(src_info.context_id, bundle, err));
        V3_CHECK(!bundle.empty() && bundle.size() < llama_cls_context_manager::kMaxContextBundleBytes);

        llama_hkv_l4_config dst_cfg;
        dst_cfg.l4_dir = (root / "bundle_dst").string();
        llama_cls_context_manager mgr_dst(dst_cfg);

        llama_cls_context_info dst_info;
        V3_CHECK(mgr_dst.import_context_bundle(bundle.data(), bundle.size(), "", dst_info, err));
        V3_CHECK(dst_info.context_id == src_info.context_id);
        V3_CHECK(dst_info.total_tokens == 128u);
        V3_CHECK(dst_info.files.size() == 2u);

        std::vector<int32_t> imported_toks;
        V3_CHECK(mgr_dst.get_context_tokens(dst_info.context_id, imported_toks));
        V3_CHECK(imported_toks == toks);

        llama_hkv_l4_hot_state imported_hs;
        V3_CHECK(mgr_dst.load_gpu_hot_state(dst_info.segment_id, imported_hs, err));
        V3_CHECK(imported_hs.deltanet_ssm == gpu_state);

        // Negative Test 1: Bit-flip CRC32 corruption MUST be rejected!
        std::vector<uint8_t> corrupt = bundle;
        corrupt[corrupt.size() / 2u] ^= 0xFFu;
        llama_cls_context_info bad_info;
        V3_CHECK(!mgr_dst.import_context_bundle(corrupt.data(), corrupt.size(), "corrupt_ctx", bad_info, err));

        // Negative Test 2: Truncated bundle MUST be rejected!
        V3_CHECK(!mgr_dst.import_context_bundle(bundle.data(), bundle.size() / 2u, "trunc_ctx", bad_info, err));

        // Negative Test 3: Forged valid-CRC32 OOM / integer-wrap header (huge string size 0xFFFFFFFF) MUST be rejected!
        std::vector<uint8_t> forged(32, 0u);
        const uint32_t magic = 0x42434C53u;
        const uint32_t ver   = 1u;
        const uint32_t huge  = 0xFFFFFFFFu;
        std::memcpy(forged.data() + 0, &magic, 4);
        std::memcpy(forged.data() + 4, &ver,   4);
        std::memcpy(forged.data() + 8, &huge,  4);
        const uint32_t forged_crc = llama_statequant_crc32(forged.data(), forged.size() - 4u);
        std::memcpy(forged.data() + forged.size() - 4u, &forged_crc, 4);
        V3_CHECK(!mgr_dst.import_context_bundle(forged.data(), forged.size(), "oom_ctx", bad_info, err));

        // (c) Verify >128 MiB bundle cap: default cap is 1024 MiB (>= 140 MiB uncompressed StateQuant=off)
        // and configurable via LLAMA_MAX_BUNDLE_MB.
        unsetenv("LLAMA_MAX_BUNDLE_MB");
        V3_CHECK(llama_cls_context_manager::max_bundle_bytes() == (1024ULL << 20));
        V3_CHECK(llama_cls_context_manager::max_bundle_bytes() > (140ULL << 20));
        setenv("LLAMA_MAX_BUNDLE_MB", "512", 1);
        V3_CHECK(llama_cls_context_manager::max_bundle_bytes() == (512ULL << 20));
        unsetenv("LLAMA_MAX_BUNDLE_MB");

        // Negative Test 4: Oversized (> 1024 MiB) nbytes cap MUST be rejected immediately!
        V3_CHECK(!mgr_dst.import_context_bundle(bundle.data(), llama_cls_context_manager::max_bundle_bytes() + 1u, "big_ctx", bad_info, err));

        // Negative Test 5: Valid-CRC32 SLCB bundles with malicious embedded context_id
        // ("../evil", ".hidden", "a/b", "bad id", embedded NUL) MUST be rejected!
        auto make_bundle_with_embedded_cid = [](const std::string & evil_cid) {
            std::vector<uint8_t> b;
            auto put_u32 = [&](uint32_t v) {
                const auto * p = reinterpret_cast<const uint8_t *>(&v);
                b.insert(b.end(), p, p + sizeof(v));
            };
            auto put_f32 = [&](float v) {
                const auto * p = reinterpret_cast<const uint8_t *>(&v);
                b.insert(b.end(), p, p + sizeof(v));
            };
            auto put_str = [&](const std::string & s) {
                put_u32(static_cast<uint32_t>(s.size()));
                b.insert(b.end(), s.begin(), s.end());
            };
            put_u32(0x42434C53u); // "SLCB"
            put_u32(1u);          // version
            put_str(evil_cid);    // embedded context_id
            put_str("");          // parent_context_id
            put_str("metadata_only");
            put_u32(64u); put_u32(1u); put_u32(1u); put_u32(0u); put_u32(64u); put_u32(64u);
            put_u32(0u);          // flags
            put_u32(0u); put_u32(0u); put_f32(1.0f); put_f32(1.0f);
            put_u32(0u);          // n_files
            put_u32(0u);          // n_tombs
            put_u32(0u);          // n_toks
            b.push_back(0u);      // hs_present = 0
            put_u32(0u);          // n_pages
            const uint32_t crc = llama_statequant_crc32(b.data(), b.size());
            put_u32(crc);
            return b;
        };

        const std::vector<std::string> evil_cids = {
            "../evil",
            ".hidden",
            "dir/traversal",
            "win\\slash",
            "has space",
            std::string("null\0byte", 9),
        };
        for (const auto & ecid : evil_cids) {
            const auto evil_bundle = make_bundle_with_embedded_cid(ecid);
            V3_CHECK(!mgr_dst.import_context_bundle(evil_bundle.data(), evil_bundle.size(), "", bad_info, err));
            // Also rejected even if caller supplies a safe override_context_id (embedded header is malicious)
            V3_CHECK(!mgr_dst.import_context_bundle(evil_bundle.data(), evil_bundle.size(), "safe_override", bad_info, err));
        }
        // Invalid override_context_id on a valid bundle MUST also be rejected
        V3_CHECK(!mgr_dst.import_context_bundle(bundle.data(), bundle.size(), "../override_evil", bad_info, err));

        std::printf("[PASS] 3b. CRC32 context bundle export/import (%zu bytes) + negative corrupt/OOM/oversize/evil-cid rejection verified\n",
                    bundle.size());
    }

    fs::remove_all(root, ec);
    std::printf("[PASS] ALL test-cls-v3-blend-kvzip TESTS PASSED!\n");
    return 0;
}
