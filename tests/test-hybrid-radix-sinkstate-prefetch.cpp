// Unit tests for:
//   [1] SinkState Online Low-Rank Recurrent State Compression
//   [2] Hybrid RadixGraph + SuffixReplay Prefix Cache
//   [3] ST-MoE Cross-Layer Predictor + MoE-SpeQ/SPICE Speculative Prefetch for DynaExq

#include "llama-sinkstate.h"
#include "llama-dynaexq.h"
#include "server-task.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

namespace {

// Generate a synthetic GDN / KDA recurrent state [n_heads, d_k, d_v]:
//   - Half the heads have a strong "linear attention sink" (true rank 4 + small noise)
//   - Half the heads have moderate rank (true rank 14 + small noise)
//   - Optionally rescales heads across wide dynamic range to test FP16 scale normalization.
std::vector<float> make_synthetic_gdn_state(
        int32_t  n_heads,
        int32_t  d_k,
        int32_t  d_v,
        uint32_t seed,
        float    noise_std = 0.008f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    const size_t head_elems = (size_t) d_k * (size_t) d_v;
    std::vector<float> state((size_t) n_heads * head_elems, 0.0f);

    for (int32_t h = 0; h < n_heads; ++h) {
        const int32_t true_rank = (h < n_heads / 2) ? 4 : 14;
        const float head_gain   = (h % 4 == 0) ? 50.0f : ((h % 4 == 1) ? 0.02f : 1.0f);

        std::vector<float> U((size_t) d_k * (size_t) true_rank);
        std::vector<float> V((size_t) d_v * (size_t) true_rank);
        for (float & x : U) {
            x = norm(rng) / std::sqrt((float) d_k);
        }
        for (float & x : V) {
            x = norm(rng) / std::sqrt((float) d_v);
        }

        float * S_h = state.data() + (size_t) h * head_elems;
        for (int32_t r = 0; r < true_rank; ++r) {
            // Decaying spectrum mimicking linear-attention sink dominance.
            const float sigma = head_gain * (12.0f / std::pow((float) (r + 1), 1.35f));
            for (int32_t i = 0; i < d_k; ++i) {
                const float ui = sigma * U[(size_t) i * (size_t) true_rank + (size_t) r];
                float * row = S_h + (size_t) i * (size_t) d_v;
                for (int32_t j = 0; j < d_v; ++j) {
                    row[j] += ui * V[(size_t) j * (size_t) true_rank + (size_t) r];
                }
            }
        }

        if (noise_std > 0.0f) {
            const float scaled_noise = head_gain * noise_std / std::sqrt((float) d_v);
            for (size_t idx = 0; idx < head_elems; ++idx) {
                S_h[idx] += scaled_noise * norm(rng);
            }
        }
    }
    return state;
}

std::vector<llama_token> make_token_seq(size_t len, llama_token base = 100) {
    std::vector<llama_token> toks(len);
    for (size_t i = 0; i < len; ++i) {
        toks[i] = base + (llama_token) (i * 7 + (i % 13));
    }
    return toks;
}

// =================================================================================================
// Test 1: SinkState Online Low-Rank Recurrent State Compression
// =================================================================================================

void test_sinkstate_compression() {
    printf("[T1] SinkState fixed-rank, adaptive-energy, projection, and validation...\n");

    // Qwen4-like GDN recurrent state: 32 x 128 x 128 FP32 (2 MiB)
    constexpr int32_t n_heads = 32;
    constexpr int32_t d_k     = 128;
    constexpr int32_t d_v     = 128;
    const std::vector<float> state = make_synthetic_gdn_state(n_heads, d_k, d_v, 42u, 0.008f);

    // 1A. Fixed-rank compression (rank = 16 -> ~8x compression)
    {
        llama_sinkstate_params p = llama_sinkstate_default_params();
        p.target_rank      = 16;
        p.energy_threshold = 0.0f; // fixed rank
        p.n_power_iters    = 2;
        p.oversample       = 4;

        std::vector<uint8_t> blob;
        llama_sinkstate_stats st{};
        const bool ok = llama_sinkstate_compress_vec(state.data(), n_heads, d_k, d_v, p, blob, &st);
        CHECK(ok, "fixed-rank compress_vec failed");
        CHECK(!blob.empty(), "fixed-rank blob must not be empty");
        CHECK(st.min_rank_used <= 16 && st.max_rank_used == 16,
              "unexpected ranks: min=%d max=%d", st.min_rank_used, st.max_rank_used);
        CHECK(st.compression_ratio > 6.0,
              "expected >6x compression at r=16, got %.2fx", st.compression_ratio);
        CHECK(st.cosine_sim > 0.995,
              "expected fixed-rank cosine > 0.995, got %.6f", st.cosine_sim);
        CHECK(st.frobenius_rel_err < 0.10,
              "expected low Frobenius rel err, got %.6f", st.frobenius_rel_err);

        // Validate + round-trip decompress
        llama_sinkstate_header_info info{};
        CHECK(llama_sinkstate_validate(blob.data(), blob.size(), &info),
              "valid fixed-rank blob failed validation");
        CHECK(info.n_heads == n_heads && info.d_k == d_k && info.d_v == d_v,
              "header dims mismatch: %dx%dx%d", info.n_heads, info.d_k, info.d_v);

        std::vector<float> recon;
        CHECK(llama_sinkstate_decompress_vec(blob, recon, nullptr),
              "fixed-rank decompress_vec failed");
        CHECK(recon.size() == state.size(), "reconstructed size mismatch");

        llama_sinkstate_stats eval_st{};
        CHECK(llama_sinkstate_eval_stats(
                  state.data(), recon.data(), n_heads, d_k, d_v, blob.size(), &eval_st),
              "eval_stats failed");
        CHECK(std::fabs(eval_st.cosine_sim - st.cosine_sim) < 1e-6,
              "compress stats cosine (%.6f) != decompress eval cosine (%.6f)",
              st.cosine_sim, eval_st.cosine_sim);
        CHECK(std::fabs(eval_st.frobenius_rel_err - st.frobenius_rel_err) < 1e-6,
              "compress stats rel_err (%.6f) != decompress eval rel_err (%.6f)",
              st.frobenius_rel_err, eval_st.frobenius_rel_err);

        // Determinism check: identical inputs + seed produce byte-identical blob
        std::vector<uint8_t> blob2;
        CHECK(llama_sinkstate_compress_vec(state.data(), n_heads, d_k, d_v, p, blob2, nullptr),
              "second compress failed");
        CHECK(blob == blob2, "SinkState compression must be deterministic");

        // Corrupt-header / corrupt-CRC / truncated / forged-rank rejection
        {
            std::vector<uint8_t> bad_magic = blob;
            bad_magic[0] ^= 0xFFu;
            CHECK(!llama_sinkstate_validate(bad_magic.data(), bad_magic.size(), nullptr),
                  "bad magic must be rejected");
            CHECK(!llama_sinkstate_decompress(bad_magic.data(), bad_magic.size(), recon.data(), recon.size()),
                  "decompress must reject bad magic");

            std::vector<uint8_t> bad_ver = blob;
            bad_ver[4] = 99u;
            CHECK(!llama_sinkstate_validate(bad_ver.data(), bad_ver.size(), nullptr),
                  "bad version must be rejected");

            std::vector<uint8_t> bad_payload = blob;
            bad_payload[blob.size() / 2] ^= 0x01u;
            CHECK(!llama_sinkstate_validate(bad_payload.data(), bad_payload.size(), nullptr),
                  "single-bit payload flip must fail CRC validation");

            CHECK(!llama_sinkstate_validate(blob.data(), blob.size() - 1, nullptr),
                  "truncated blob must be rejected");
            CHECK(!llama_sinkstate_validate(blob.data(), 16, nullptr),
                  "short header must be rejected");
        }
    }

    // 1B. Adaptive energy-threshold compression (0.995 energy, [4, 24] rank bounds)
    {
        llama_sinkstate_params p = llama_sinkstate_default_params();
        p.energy_threshold = 0.995f;
        p.min_rank         = 4;
        p.max_rank         = 24;
        p.n_power_iters    = 3;
        p.oversample       = 6;

        std::vector<uint8_t> blob;
        llama_sinkstate_stats st{};
        CHECK(llama_sinkstate_compress_vec(state.data(), n_heads, d_k, d_v, p, blob, &st),
              "adaptive compress_vec failed");
        CHECK(st.min_rank_used == 4,
              "sink heads should compress down to min_rank=4, got min=%d", st.min_rank_used);
        CHECK(st.max_rank_used > st.min_rank_used && st.max_rank_used <= 24,
              "adaptive ranks should vary across heads: min=%d max=%d", st.min_rank_used, st.max_rank_used);
        CHECK(st.compression_ratio > 6.0,
              "expected >6x adaptive compression, got %.2fx (avg_rank=%.2f)",
              st.compression_ratio, st.avg_rank_used);
        CHECK(st.cosine_sim > 0.995,
              "expected adaptive cosine > 0.995, got %.6f", st.cosine_sim);
    }

    // 1C. In-place projection + rectangular & zero-head edge cases
    {
        std::vector<float> live = make_synthetic_gdn_state(8, 64, 96, 777u, 0.005f);
        // Zero out head 3 completely to exercise zero-energy handling.
        std::fill(live.begin() + 3 * 64 * 96, live.begin() + 4 * 64 * 96, 0.0f);
        const std::vector<float> ref = live;

        llama_sinkstate_params p = llama_sinkstate_default_params();
        p.energy_threshold = 0.995f;
        p.min_rank         = 2;
        p.max_rank         = 20;

        llama_sinkstate_stats st{};
        CHECK(llama_sinkstate_project_inplace(live.data(), 8, 64, 96, &p, &st),
              "project_inplace failed on rectangular + zero head state");
        CHECK(st.min_rank_used == 0, "zero head should report rank 0, got %d", st.min_rank_used);
        CHECK(st.cosine_sim > 0.995, "in-place projection cosine %.6f < 0.995", st.cosine_sim);

        // Verify NaN rejection without partial corruption
        std::vector<float> bad = ref;
        bad[bad.size() - 1] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!llama_sinkstate_project_inplace(bad.data(), 8, 64, 96, &p, nullptr),
              "project_inplace must reject NaN");
        CHECK(bad[0] == ref[0], "project_inplace must not partially mutate state on NaN");
    }
}

// =================================================================================================
// Test 2: Hybrid RadixGraph + SuffixReplay
// =================================================================================================

void test_hybrid_radix_suffix_replay() {
    printf("[T2] Hybrid RadixGraph + SuffixReplay multi-turn, eviction, and fallback...\n");

    // Create small SinkState blobs for 3 checkpoints (system prompt, turn 1, turn 2).
    const std::vector<float> state_sys = make_synthetic_gdn_state(4, 32, 32, 101u, 0.005f);
    const std::vector<float> state_t1  = make_synthetic_gdn_state(4, 32, 32, 202u, 0.005f);
    const std::vector<float> state_t2  = make_synthetic_gdn_state(4, 32, 32, 303u, 0.005f);

    llama_sinkstate_params ss_p = llama_sinkstate_default_params();
    ss_p.target_rank = 8;

    std::vector<uint8_t> blob_sys, blob_t1, blob_t2;
    CHECK(llama_sinkstate_compress_vec(state_sys.data(), 4, 32, 32, ss_p, blob_sys), "compress sys");
    CHECK(llama_sinkstate_compress_vec(state_t1.data(),  4, 32, 32, ss_p, blob_t1),  "compress t1");
    CHECK(llama_sinkstate_compress_vec(state_t2.data(),  4, 32, 32, ss_p, blob_t2),  "compress t2");

    // 2A. Snapshot policy helper
    CHECK(!server_radix_prefix_cache::should_snapshot_hybrid_turn(0, 0, true, 512), "pos=0 must not snapshot");
    CHECK(!server_radix_prefix_cache::should_snapshot_hybrid_turn(512, 512, true, 512), "no advance must not snapshot");
    CHECK(server_radix_prefix_cache::should_snapshot_hybrid_turn(0, 128, true, 512), "turn boundary must snapshot");
    CHECK(!server_radix_prefix_cache::should_snapshot_hybrid_turn(0, 256, false, 512), "below stride must not snapshot");
    CHECK(server_radix_prefix_cache::should_snapshot_hybrid_turn(0, 512, false, 512), "at stride must snapshot");

    // 2B. Multi-turn agentic prompt insertion & SuffixReplay matching
    const std::vector<llama_token> full_conv = make_token_seq(900, 10);
    const std::vector<llama_token> tok_sys(full_conv.begin(), full_conv.begin() + 256);
    const std::vector<llama_token> tok_t1(full_conv.begin(),  full_conv.begin() + 512);
    const std::vector<llama_token> tok_t2(full_conv.begin(),  full_conv.begin() + 768);

    server_radix_prefix_cache cache(0);
    server_radix_kv_meta meta{};
    meta.kv_bytes = 65536;

    CHECK(cache.insert_hybrid_prefix(tok_sys, meta, blob_sys, /*is_turn_boundary=*/true), "insert sys");
    CHECK(cache.insert_hybrid_prefix(tok_t1,  meta, blob_t1,  /*is_turn_boundary=*/true), "insert t1");
    CHECK(cache.insert_hybrid_prefix(tok_t2,  meta, blob_t2,  /*is_turn_boundary=*/true), "insert t2");
    // KV-only extension past turn 2 (no recurrent snapshot at 900)
    CHECK(cache.insert_hybrid_prefix(full_conv, meta, {}, /*is_turn_boundary=*/false), "insert kv-only tail");
    CHECK(cache.num_checkpoints() == 3, "expected 3 recurrent checkpoints, got %zu", cache.num_checkpoints());
    CHECK(cache.total_bytes() == blob_sys.size() + blob_t1.size() + blob_t2.size(),
          "total_bytes accounting mismatch: %zu", cache.total_bytes());

    // Query matching turn 1 + 96 tokens into turn 2, then diverging for 32 new tokens
    std::vector<llama_token> query_partial(full_conv.begin(), full_conv.begin() + 608);
    for (int i = 0; i < 32; ++i) {
        query_partial.push_back(90000 + i);
    }
    {
        auto m = cache.match_hybrid_with_suffix_replay(query_partial, /*max_replay_tokens=*/256);
        CHECK(m.found, "partial match must find turn 1 checkpoint");
        CHECK(m.ckpt_pos == 512, "expected ckpt_pos=512, got %zu", m.ckpt_pos);
        CHECK(m.kv_matched_pos == 608, "expected kv_matched_pos=608, got %zu", m.kv_matched_pos);
        CHECK(m.suffix_replay_start == 512, "expected suffix_replay_start=512, got %zu", m.suffix_replay_start);
        CHECK(m.suffix_replay_len == query_partial.size() - 512,
              "expected suffix_replay_len=%zu, got %zu", query_partial.size() - 512, m.suffix_replay_len);
        CHECK(m.can_suffix_replay, "replay len %zu <= 256 should allow suffix replay", m.suffix_replay_len);
        CHECK(m.recurrent_blob == blob_t1, "matched recurrent blob must equal turn 1 SinkState blob");
    }

    // Query matching all the way through KV-only tail (900 tokens) -> restores turn 2 (768) + replays 132 tokens
    {
        auto m = cache.match_hybrid_with_suffix_replay(full_conv, /*max_replay_tokens=*/256);
        CHECK(m.found && m.ckpt_pos == 768 && m.kv_matched_pos == 900,
              "expected ckpt_pos=768 kv_matched_pos=900, got %zu/%zu", m.ckpt_pos, m.kv_matched_pos);
        CHECK(m.suffix_replay_len == 132 && m.can_suffix_replay,
              "expected suffix_replay_len=132 can_replay=true");

        // Oversized replay fallback when max_replay_tokens is smaller than suffix_replay_len
        auto m_over = cache.match_hybrid_with_suffix_replay(full_conv, /*max_replay_tokens=*/64);
        CHECK(m_over.found && m_over.ckpt_pos == 768 && !m_over.can_suffix_replay,
              "oversized replay (132 > 64) must set can_suffix_replay=false");
    }

    // Corrupted SinkState blob rejection
    {
        std::vector<uint8_t> corrupt = blob_t1;
        corrupt[corrupt.size() - 1] ^= 0xAAu;
        const size_t before_bytes = cache.total_bytes();
        CHECK(!cache.insert_hybrid_prefix(make_token_seq(300, 5000), meta, corrupt, true),
              "corrupted SinkState blob must be rejected by insert_hybrid_prefix");
        CHECK(cache.total_bytes() == before_bytes, "rejected insert must not change total_bytes");
    }

    // Lifetime safety: clear cache AFTER match, then validate & decompress copied blob
    {
        auto m = cache.match_hybrid_with_suffix_replay(tok_t2, 256);
        CHECK(m.found && m.ckpt_pos == 768 && m.suffix_replay_len == 0 && m.can_suffix_replay,
              "exact match on turn 2 failed");
        cache.clear();
        std::vector<float> recon_t2;
        CHECK(llama_sinkstate_decompress_vec(m.recurrent_blob, recon_t2),
              "copied recurrent_blob must remain valid after cache.clear()");
        llama_sinkstate_stats st{};
        CHECK(llama_sinkstate_eval_stats(
                  state_t2.data(), recon_t2.data(), 4, 32, 32, m.recurrent_blob.size(), &st),
              "eval_stats after cache clear failed");
        CHECK(st.cosine_sim > 0.995, "restored turn 2 state cosine %.6f < 0.995", st.cosine_sim);
    }

    // 2C. Turn-boundary eviction priority: turn boundaries survive over non-boundary checkpoints
    {
        const size_t blob_sz = blob_sys.size();
        // Budget fits exactly 2 blobs; insert 1 turn-boundary blob + 2 non-boundary blobs ->
        // the turn-boundary node must survive eviction!
        server_radix_prefix_cache tight_cache(blob_sz * 2);

        const auto p_turn  = make_token_seq(256, 1000);
        const auto p_mid_a = make_token_seq(256, 2000);
        const auto p_mid_b = make_token_seq(256, 3000);

        CHECK(tight_cache.insert_hybrid_prefix(p_turn,  meta, blob_sys, /*is_turn_boundary=*/true),  "insert turn");
        CHECK(tight_cache.insert_hybrid_prefix(p_mid_a, meta, blob_t1,  /*is_turn_boundary=*/false), "insert mid A");
        // Now cache is full (2 blobs). Inserting mid B must evict non-boundary mid A, keeping p_turn!
        CHECK(tight_cache.insert_hybrid_prefix(p_mid_b, meta, blob_t2,  /*is_turn_boundary=*/false), "insert mid B");

        CHECK(tight_cache.total_bytes() <= blob_sz * 2,
              "budget exceeded: %zu > %zu", tight_cache.total_bytes(), blob_sz * 2);
        CHECK(tight_cache.evictions() >= 1, "expected at least 1 eviction");

        const auto m_turn  = tight_cache.match_hybrid_with_suffix_replay(p_turn, 64);
        const auto m_mid_a = tight_cache.match_hybrid_with_suffix_replay(p_mid_a, 64);
        const auto m_mid_b = tight_cache.match_hybrid_with_suffix_replay(p_mid_b, 64);

        CHECK(m_turn.found && m_turn.ckpt_pos == 256, "turn-boundary node must survive eviction");
        CHECK(!m_mid_a.found, "older non-boundary node must be evicted before turn-boundary node");
        CHECK(m_mid_b.found && m_mid_b.ckpt_pos == 256, "newly inserted protected node must be retained");
    }
}

// =================================================================================================
// Test 3: ST-MoE Cross-Layer Predictor + MoE-SpeQ/SPICE Speculative Prefetch for DynaExq
// =================================================================================================

void test_dynaexq_stmoe_and_speculative_prefetch() {
    printf("[T3] DynaExq ST-MoE transition predictor & MoE-SpeQ speculative prefetch...\n");

    llama_dynaexq_params p = llama_dynaexq_default_params();
    p.n_layer           = 4;
    p.n_expert          = 32;
    p.expert_bytes      = 256;
    p.vram_budget_bytes = 256 * 16; // 16 hot VRAM slots
    p.device_id         = -1;       // portable CPU mode
    p.promote_top_k     = 4;

    llama_dynaexq_manager * mgr = llama_dynaexq_create(&p);
    CHECK(mgr != nullptr, "llama_dynaexq_create failed");
    if (!mgr) {
        return;
    }

    // Register host high-precision payloads for all (layer, expert) pairs.
    std::vector<uint8_t> payload(p.expert_bytes, 0x5Au);
    for (int32_t l = 0; l < p.n_layer; ++l) {
        for (int32_t e = 0; e < p.n_expert; ++e) {
            payload[0] = (uint8_t) l;
            payload[1] = (uint8_t) e;
            CHECK(mgr->register_host_expert(l, e, payload.data(), payload.size()),
                  "register_host_expert failed for (%d, %d)", l, e);
        }
    }

    // 3A. Train cross-layer correlations:
    //     L0: e3 -> L1: e7, e12
    //     L0: e5 -> L1: e19, e21
    //     L1: e7, e12 -> L2: e2, e9
    const int32_t l0_a[1] = {3};
    const int32_t l1_a[2] = {7, 12};
    const int32_t l2_a[2] = {2, 9};
    const int32_t l0_b[1] = {5};
    const int32_t l1_b[2] = {19, 21};

    for (int step = 0; step < 6; ++step) {
        llama_dynaexq_record_layer_routing(mgr, 0, l0_a, 1);
        llama_dynaexq_record_layer_routing(mgr, 1, l1_a, 2);
        llama_dynaexq_record_layer_routing(mgr, 2, l2_a, 2);

        llama_dynaexq_record_layer_routing(mgr, 0, l0_b, 1);
        llama_dynaexq_record_layer_routing(mgr, 1, l1_b, 2);
    }
    mgr->drain_promotions();

    // Verify predict_next_layer recovers exact correlated experts with 100% precision.
    int32_t pred[4] = {-1, -1, -1, -1};
    int32_t n_pred = llama_dynaexq_predict_next_layer(mgr, 0, l0_a, 1, pred, 4);
    CHECK(n_pred == 2, "expected 2 predicted experts for L0:e3, got %d", n_pred);
    CHECK((pred[0] == 7 && pred[1] == 12) || (pred[0] == 12 && pred[1] == 7),
          "L0:e3 must predict {7, 12}, got {%d, %d}", pred[0], pred[1]);

    n_pred = mgr->predict_next_layer(0, l0_b, 1, pred, 4);
    CHECK(n_pred == 2, "expected 2 predicted experts for L0:e5, got %d", n_pred);
    CHECK((pred[0] == 19 && pred[1] == 21) || (pred[0] == 21 && pred[1] == 19),
          "L0:e5 must predict {19, 21}, got {%d, %d}", pred[0], pred[1]);

    n_pred = mgr->predict_next_layer(1, l1_a, 2, pred, 4);
    CHECK(n_pred == 2, "expected 2 predicted experts for L1:{7,12}, got %d", n_pred);
    CHECK((pred[0] == 2 && pred[1] == 9) || (pred[0] == 9 && pred[1] == 2),
          "L1:{7,12} must predict {2, 9}, got {%d, %d}", pred[0], pred[1]);

    // Verify ST-MoE autonomous lookahead incremented counters and promoted L1:{7,12} to RESIDENT.
    CHECK(llama_dynaexq_stmoe_predictions_count(mgr) >= 4,
          "expected stmoe_predictions_count >= 4, got %llu",
          (unsigned long long) llama_dynaexq_stmoe_predictions_count(mgr));
    CHECK(llama_dynaexq_lookahead_enqueued_count(mgr) >= 4,
          "expected lookahead_enqueued_count >= 4, got %llu",
          (unsigned long long) llama_dynaexq_lookahead_enqueued_count(mgr));

    uint8_t res_l1[2] = {0, 0};
    const int32_t hits_l1 = mgr->probe_resident_slots(1, l1_a, 2, res_l1);
    CHECK(hits_l1 == 2 && res_l1[0] == 1 && res_l1[1] == 1,
          "ST-MoE lookahead must promote L1:{7,12} to RESIDENT (hits=%d)", hits_l1);

    // 3B. MoE-SpeQ / SPICE Speculative Draft Prefetch (deduplication + multi-layer enqueue)
    // Use a fresh manager so target draft experts start uncached.
    llama_dynaexq_free(mgr);
    mgr = llama_dynaexq_create(&p);
    CHECK(mgr != nullptr, "second llama_dynaexq_create failed");
    if (!mgr) {
        return;
    }
    for (int32_t l = 0; l < p.n_layer; ++l) {
        for (int32_t e = 0; e < p.n_expert; ++e) {
            CHECK(mgr->register_host_expert(l, e, payload.data(), payload.size()),
                  "register_host_expert failed");
        }
    }

    // 3 draft tokens x 2 layers (L1, L2) x 2 experts per layer with intentional duplicates:
    //   L1 unique experts: {4, 11, 25} (4 appears in all 3 tokens, 11 in 2, 25 in 1)
    //   L2 unique experts: {6, 15, 29} (6 appears in 3 tokens, 15 in 2, 29 in 1)
    const int32_t draft_ids[3 * 2 * 2] = {
        // token 0: L1={4, 11}, L2={6, 15}
        4, 11,   6, 15,
        // token 1: L1={4, 11}, L2={6, 15}
        4, 11,   6, 15,
        // token 2: L1={4, 25}, L2={6, 29}
        4, 25,   6, 29,
    };

    const uint64_t la_before   = mgr->lookahead_enqueued_count();
    const uint64_t spec_before = mgr->spec_prefetch_count();

    const int32_t pushed = llama_dynaexq_prefetch_speculative(
        mgr, /*start_layer=*/1, /*n_layers=*/2, draft_ids, /*n_experts_per_layer=*/2, /*n_draft_tokens=*/3);

    CHECK(pushed == 6, "expected 6 deduplicated experts enqueued (3 per layer), got %d", pushed);
    CHECK(mgr->spec_prefetch_count() == spec_before + 6,
          "spec_prefetch_count mismatch: %llu", (unsigned long long) mgr->spec_prefetch_count());
    CHECK(mgr->lookahead_enqueued_count() == la_before + 6,
          "lookahead_enqueued_count mismatch: %llu", (unsigned long long) mgr->lookahead_enqueued_count());

    mgr->drain_promotions();

    const int32_t expect_l1[3] = {4, 11, 25};
    const int32_t expect_l2[3] = {6, 15, 29};
    CHECK(mgr->probe_resident_slots(1, expect_l1, 3) == 3,
          "all 3 deduplicated speculative L1 experts must be RESIDENT after drain");
    CHECK(mgr->probe_resident_slots(2, expect_l2, 3) == 3,
          "all 3 deduplicated speculative L2 experts must be RESIDENT after drain");

    // 3C. Concurrent stress check on ST-MoE record + predict (zero data races)
    {
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([mgr, t]() {
                int32_t out[4];
                for (int it = 0; it < 50; ++it) {
                    const int32_t e0[2] = {(t * 3 + it) % 32, (t * 5 + 1) % 32};
                    const int32_t e1[2] = {(t * 7 + it) % 32, (t * 11 + 2) % 32};
                    mgr->record_layer_routing(0, e0, 2);
                    mgr->record_layer_routing(1, e1, 2);
                    mgr->predict_next_layer(0, e0, 2, out, 4);
                }
            });
        }
        for (auto & th : threads) {
            th.join();
        }
        mgr->drain_promotions();
    }

    llama_dynaexq_free(mgr);
}

} // namespace

int main() {
    test_sinkstate_compression();
    test_hybrid_radix_suffix_replay();
    test_dynaexq_stmoe_and_speculative_prefetch();

    if (g_failures == 0) {
        printf("ALL TESTS PASSED (SinkState + Hybrid RadixGraph/SuffixReplay + ST-MoE/MoE-SpeQ)\n");
        return 0;
    }
    fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
    return 1;
}
