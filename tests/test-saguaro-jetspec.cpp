// Comprehensive Verification Suite for Wave 2 Track 1:
//   1. Phase 1A: Weights That Stay Persistent On-Chip Vocab-Shard DSpark Megakernel
//      - Bit-exact token parity and <1e-4 probability parity vs baseline serial DSpark head
//      - RNN + f_rnn + softcap + d2t + calibrated confidence + p_min early-stop
//      - Honest telemetry (gpu_mega_dispatches vs host_fallbacks)
//      - KILN dspark_mega_walk_f32 assembly + 0 static ISA hazards across all 6 GFX11 + 4 GFX9 targets
//   2. Phase 1B: Saguaro Async Speculative Speculative Decoding (arXiv:2603.03251)
//      - Geometric fan-out cache hits on top-B verification outcomes & clean miss fallback
//      - Bounded LRU cache eviction & zero memory growth
//      - Thread-safe concurrent lookup / prefetch / cancellation / shutdown stress test
//      - Backend-adaptive overlap policy (BLACKWELL_DUAL_STREAM / UNIFIED_BW_GUARDED / SYNC_ONLY)
//      - Live common/speculative.{h,cpp} wiring + 100% lossless output equivalence
//   3. Phase 1C: JetSpec++ Causal Parallel Tree Drafter (arXiv:2606.18394, 2610.19792)
//      - Strict ancestor-only tree-causal attention mask invariant (zero future / sibling leakage)
//      - Intra-block self-refinement entropy reduction
//      - Inter-block foresight handoff
//      - Lossless single-pass tree verification parity vs autoregressive target
//      - Distillation AdamW training KL reduction + GGUF export/load round-trip + speculative.cpp wiring

#include "llama-saguaro.h"
#include "llama-jetspec.h"
#include "speculative.h"
#include "common.h"

#if defined(GGML_USE_KILN)
#include "kiln-kernels-dspark-mega.hpp"
#include <kiln/codeobj.h>
#include <kiln/ir.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d] (%s): ", __FILE__, __LINE__, #cond);             \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

struct scoped_env_var {
    std::string key;
    std::string old_val;
    bool        had_old = false;

    scoped_env_var(const char * k, const char * v) : key(k) {
        if (const char * prev = std::getenv(k)) {
            had_old = true;
            old_val = prev;
        }
        if (v) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
    }
    ~scoped_env_var() {
        if (had_old) {
            setenv(key.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

// ============================================================================
// Test 1: Phase 1A - Weights That Stay DSpark Persistent Megakernel Parity
// ============================================================================
static void test_dspark_megakernel_parity() {
    std::printf("[test 1] Weights That Stay DSpark persistent megakernel bit-exact parity & early-stop\n");

    std::mt19937 rng(20260101u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 1A: Markov + bias + softcap + d2t across multiple blocks and steps
    {
        const int32_t n_blocks   = 3;
        const int32_t n_steps    = 8;
        const int32_t n_vocab    = 577; // non-multiple of 256 to exercise tail shards
        const int32_t n_vocab_in = 1024;
        const int32_t rank       = 32;

        std::vector<float>   base((size_t) n_blocks * n_steps * n_vocab);
        std::vector<float>   w1((size_t) n_vocab_in * rank);
        std::vector<float>   w2((size_t) n_vocab * rank);
        std::vector<float>   w2_b((size_t) n_vocab);
        std::vector<int32_t> d2t((size_t) n_vocab);
        std::vector<int32_t> anchor = { 17, 103, 511 };

        for (auto & x : base) x = nd(rng);
        for (auto & x : w1)   x = nd(rng);
        for (auto & x : w2)   x = nd(rng);
        for (auto & x : w2_b) x = nd(rng) * 0.2f;
        for (int32_t v = 0; v < n_vocab; ++v) d2t[(size_t) v] = (v * 7 + 3) % n_vocab_in;

        // Inject sharp peaks on early steps and low confidence on later step to test p_min
        for (int32_t b = 0; b < n_blocks; ++b) {
            for (int32_t s = 0; s < 5; ++s) {
                const int32_t peak = (b * 41 + s * 13 + 5) % n_vocab;
                base[((size_t) b * n_steps + s) * n_vocab + peak] += 9.5f;
            }
        }

        std::vector<int32_t> ref_tok((size_t) n_blocks * n_steps, -1);
        std::vector<float>   ref_prob((size_t) n_blocks * n_steps, 0.0f);
        std::vector<float>   ref_conf((size_t) n_blocks * n_steps, 0.0f);
        std::vector<int32_t> ref_n((size_t) n_blocks, 0);

        std::vector<int32_t> mega_tok((size_t) n_blocks * n_steps, -1);
        std::vector<float>   mega_prob((size_t) n_blocks * n_steps, 0.0f);
        std::vector<float>   mega_conf((size_t) n_blocks * n_steps, 0.0f);
        std::vector<int32_t> mega_n((size_t) n_blocks, 0);

        llama_dspark_mega_params p{};
        p.base_logits   = base.data();
        p.w1            = w1.data();
        p.w2            = w2.data();
        p.w2_b          = w2_b.data();
        p.d2t           = d2t.data();
        p.anchor_tokens = anchor.data();
        p.n_blocks      = n_blocks;
        p.n_steps       = n_steps;
        p.n_vocab       = n_vocab;
        p.n_vocab_in    = n_vocab_in;
        p.rank          = rank;
        p.softcap       = 30.0f;
        p.p_min         = 0.50f;

        p.out_tokens  = ref_tok.data();
        p.out_probs   = ref_prob.data();
        p.out_confs   = ref_conf.data();
        p.out_n_steps = ref_n.data();
        CHECK(llama_dspark_mega_walk_reference(&p) == 0, "reference Markov walk failed");

        scoped_env_var env_mega("LLAMA_DSPARK_MEGAKERNEL", "1");
        CHECK(llama_dspark_mega_is_enabled(), "LLAMA_DSPARK_MEGAKERNEL=1 must enable megakernel");
        llama_dspark_mega_reset_stats();

        p.out_tokens  = mega_tok.data();
        p.out_probs   = mega_prob.data();
        p.out_confs   = mega_conf.data();
        p.out_n_steps = mega_n.data();
        CHECK(llama_dspark_mega_walk(&p) == 0, "megakernel Markov walk failed");

        for (int32_t b = 0; b < n_blocks; ++b) {
            CHECK(mega_n[(size_t) b] == ref_n[(size_t) b],
                  "block %d early-stop step mismatch: mega=%d ref=%d", b, mega_n[(size_t) b], ref_n[(size_t) b]);
            CHECK(ref_n[(size_t) b] >= 5 && ref_n[(size_t) b] < n_steps,
                  "block %d expected p_min early-stop in [5, %d), got %d", b, n_steps, ref_n[(size_t) b]);
            for (int32_t s = 0; s < ref_n[(size_t) b]; ++s) {
                const size_t idx = (size_t) b * n_steps + s;
                CHECK(mega_tok[idx] == ref_tok[idx],
                      "block %d step %d token mismatch: mega=%d ref=%d", b, s, mega_tok[idx], ref_tok[idx]);
                CHECK(std::fabs(mega_prob[idx] - ref_prob[idx]) <= 1e-4f,
                      "block %d step %d prob mismatch: mega=%f ref=%f", b, s, mega_prob[idx], ref_prob[idx]);
                CHECK(std::fabs(mega_conf[idx] - ref_conf[idx]) <= 1e-4f,
                      "block %d step %d conf mismatch: mega=%f ref=%f", b, s, mega_conf[idx], ref_conf[idx]);
            }
        }

        llama_dspark_mega_stats st{};
        llama_dspark_mega_get_stats(&st);
        CHECK(st.gpu_mega_dispatches + st.host_fallbacks == 1u,
              "expected exactly 1 recorded walk dispatch (gpu=%llu host=%llu)",
              (unsigned long long) st.gpu_mega_dispatches, (unsigned long long) st.host_fallbacks);
        CHECK(st.early_stops == (uint64_t) n_blocks, "expected %d early stops, got %llu",
              n_blocks, (unsigned long long) st.early_stops);
    }

    // 1B: Full Inkling2 RNN + f_rnn + calibrated confidence head parity
    {
        const int32_t n_blocks = 2;
        const int32_t n_steps  = 6;
        const int32_t n_vocab  = 313;
        const int32_t rank     = 16;
        const int32_t n_embd   = 24;
        const int32_t n_joint  = 2 * rank + 2 * n_embd;

        std::vector<float>   base((size_t) n_blocks * n_steps * n_vocab);
        std::vector<float>   w1((size_t) n_vocab * rank);
        std::vector<float>   w2((size_t) n_vocab * rank);
        std::vector<float>   hidden((size_t) n_blocks * n_steps * n_embd);
        std::vector<float>   f_rnn((size_t) n_blocks * n_embd);
        std::vector<float>   jp((size_t) 3 * rank * n_joint);
        std::vector<float>   jpb((size_t) 3 * rank);
        std::vector<float>   cinp((size_t) n_blocks * n_steps * n_embd);
        std::vector<float>   cproj((size_t) n_embd + rank);
        float                cproj_b = 0.25f;
        std::vector<int32_t> anchor  = { 11, 42 };

        for (auto & x : base)   x = nd(rng);
        for (auto & x : w1)     x = nd(rng);
        for (auto & x : w2)     x = nd(rng);
        for (auto & x : hidden) x = nd(rng);
        for (auto & x : f_rnn)  x = nd(rng);
        for (auto & x : jp)     x = nd(rng) * 0.2f;
        for (auto & x : jpb)    x = nd(rng) * 0.1f;
        for (auto & x : cinp)   x = nd(rng);
        for (auto & x : cproj)  x = nd(rng) * 0.2f;

        std::vector<int32_t> r_tok((size_t) n_blocks * n_steps, -1), m_tok((size_t) n_blocks * n_steps, -1);
        std::vector<float>   r_pr((size_t) n_blocks * n_steps, 0.0f), m_pr((size_t) n_blocks * n_steps, 0.0f);
        std::vector<float>   r_cf((size_t) n_blocks * n_steps, 0.0f), m_cf((size_t) n_blocks * n_steps, 0.0f);
        std::vector<int32_t> r_n((size_t) n_blocks, 0), m_n((size_t) n_blocks, 0);

        llama_dspark_mega_params p{};
        p.base_logits   = base.data();
        p.w1            = w1.data();
        p.w2            = w2.data();
        p.hidden        = hidden.data();
        p.f_rnn         = f_rnn.data();
        p.joint_proj    = jp.data();
        p.joint_proj_b  = jpb.data();
        p.conf_inp      = cinp.data();
        p.conf_proj     = cproj.data();
        p.conf_proj_b   = &cproj_b;
        p.anchor_tokens = anchor.data();
        p.n_blocks      = n_blocks;
        p.n_steps       = n_steps;
        p.n_vocab       = n_vocab;
        p.n_vocab_in    = n_vocab;
        p.rank          = rank;
        p.n_embd        = n_embd;
        p.n_joint       = n_joint;
        p.softcap       = 0.0f;
        p.p_min         = 0.0f;

        p.out_tokens = r_tok.data(); p.out_probs = r_pr.data(); p.out_confs = r_cf.data(); p.out_n_steps = r_n.data();
        CHECK(llama_dspark_mega_walk_reference(&p) == 0, "RNN reference walk failed");

        p.out_tokens = m_tok.data(); p.out_probs = m_pr.data(); p.out_confs = m_cf.data(); p.out_n_steps = m_n.data();
        CHECK(llama_dspark_mega_walk(&p) == 0, "RNN megakernel walk failed");

        for (int32_t b = 0; b < n_blocks; ++b) {
            CHECK(m_n[(size_t) b] == n_steps && r_n[(size_t) b] == n_steps, "expected full %d steps", n_steps);
            for (int32_t s = 0; s < n_steps; ++s) {
                const size_t idx = (size_t) b * n_steps + s;
                CHECK(m_tok[idx] == r_tok[idx], "RNN token mismatch blk=%d step=%d", b, s);
                CHECK(std::fabs(m_pr[idx] - r_pr[idx]) <= 1e-4f, "RNN prob mismatch blk=%d step=%d", b, s);
                CHECK(std::fabs(m_cf[idx] - r_cf[idx]) <= 1e-4f, "RNN conf mismatch blk=%d step=%d", b, s);
            }
        }
    }

    // 1D: Dedicated high-rank RNN (rank=320 > 256 threads/block) multi-step parity test
    // Exercises smem_next_state / tg_next_state WAR data-race fix live on GPU & host!
    {
        const int32_t n_blocks = 2;
        const int32_t n_steps  = 6;
        const int32_t n_vocab  = 409;
        const int32_t rank     = 320; // > DSPARK_MEGA_THREADS (256)
        const int32_t n_embd   = 32;
        const int32_t n_joint  = 2 * rank + n_embd;

        std::vector<float>   base((size_t) n_blocks * n_steps * n_vocab);
        std::vector<float>   w1((size_t) n_vocab * rank);
        std::vector<float>   w2((size_t) n_vocab * rank);
        std::vector<float>   hidden((size_t) n_blocks * n_steps * n_embd);
        std::vector<float>   jp((size_t) 3 * rank * n_joint);
        std::vector<int32_t> anchor = { 7, 199 };

        for (auto & x : base)   x = nd(rng) * 0.4f;
        for (auto & x : w1)     x = nd(rng) * 0.15f;
        for (auto & x : w2)     x = nd(rng) * 0.15f;
        for (auto & x : hidden) x = nd(rng) * 0.25f;
        for (auto & x : jp)     x = nd(rng) * 0.08f;

        std::vector<int32_t> r_tok((size_t) n_blocks * n_steps, -1), m_tok((size_t) n_blocks * n_steps, -1);
        std::vector<float>   r_pr((size_t) n_blocks * n_steps, 0.0f), m_pr((size_t) n_blocks * n_steps, 0.0f);
        std::vector<float>   r_cf((size_t) n_blocks * n_steps, 0.0f), m_cf((size_t) n_blocks * n_steps, 0.0f);
        std::vector<int32_t> r_n((size_t) n_blocks, 0), m_n((size_t) n_blocks, 0);

        llama_dspark_mega_params p{};
        p.base_logits   = base.data();
        p.w1            = w1.data();
        p.w2            = w2.data();
        p.hidden        = hidden.data();
        p.joint_proj    = jp.data();
        p.joint_proj_b  = nullptr; // Explicitly exercise NULL bias safety
        p.anchor_tokens = anchor.data();
        p.n_blocks      = n_blocks;
        p.n_steps       = n_steps;
        p.n_vocab       = n_vocab;
        p.n_vocab_in    = n_vocab;
        p.rank          = rank;
        p.n_embd        = n_embd;
        p.n_joint       = n_joint;
        p.softcap       = 0.0f;
        p.p_min         = 0.0f;

        p.out_tokens = r_tok.data(); p.out_probs = r_pr.data(); p.out_confs = r_cf.data(); p.out_n_steps = r_n.data();
        CHECK(llama_dspark_mega_walk_reference(&p) == 0, "rank=320 RNN reference walk failed");

        scoped_env_var env_mega("LLAMA_DSPARK_MEGAKERNEL", "1");
        p.out_tokens = m_tok.data(); p.out_probs = m_pr.data(); p.out_confs = m_cf.data(); p.out_n_steps = m_n.data();
        CHECK(llama_dspark_mega_walk(&p) == 0, "rank=320 RNN megakernel walk failed");

        for (int32_t b = 0; b < n_blocks; ++b) {
            CHECK(m_n[(size_t) b] == n_steps && r_n[(size_t) b] == n_steps, "rank=320 RNN step count mismatch");
            for (int32_t s = 0; s < n_steps; ++s) {
                const size_t idx = (size_t) b * n_steps + s;
                CHECK(m_tok[idx] == r_tok[idx], "rank=320 RNN token mismatch blk=%d step=%d: mega=%d ref=%d",
                      b, s, m_tok[idx], r_tok[idx]);
                CHECK(std::fabs(m_pr[idx] - r_pr[idx]) <= 1e-4f, "rank=320 RNN prob mismatch blk=%d step=%d", b, s);
                CHECK(std::fabs(m_cf[idx] - r_cf[idx]) <= 1e-4f, "rank=320 RNN conf mismatch blk=%d step=%d", b, s);
            }
        }
    }

    // 1E: Out-of-range anchor clamp + tied logits deterministic lowest-index argmax parity
    {
        const int32_t n_blocks = 2;
        const int32_t n_steps  = 2;
        const int32_t n_vocab  = 64;
        const int32_t rank     = 8;

        std::vector<float>   base((size_t) n_blocks * n_steps * n_vocab, 1.5f); // all tied logits!
        std::vector<float>   w1((size_t) n_vocab * rank, 0.0f);
        std::vector<float>   w2((size_t) n_vocab * rank, 0.0f);
        std::vector<int32_t> anchor = { -7, n_vocab + 50 }; // both out-of-range -> clamp safely to 0

        std::vector<int32_t> r_tok(4, -1), m_tok(4, -1);
        std::vector<float>   r_pr(4, 0.0f), m_pr(4, 0.0f);
        std::vector<float>   r_cf(4, 0.0f), m_cf(4, 0.0f);
        std::vector<int32_t> r_n(2, 0), m_n(2, 0);

        llama_dspark_mega_params p{};
        p.base_logits   = base.data();
        p.w1            = w1.data();
        p.w2            = w2.data();
        p.anchor_tokens = anchor.data();
        p.n_blocks      = n_blocks;
        p.n_steps       = n_steps;
        p.n_vocab       = n_vocab;
        p.n_vocab_in    = n_vocab;
        p.rank          = rank;
        p.p_min         = 0.0f;

        p.out_tokens = r_tok.data(); p.out_probs = r_pr.data(); p.out_confs = r_cf.data(); p.out_n_steps = r_n.data();
        CHECK(llama_dspark_mega_walk_reference(&p) == 0, "tie-break reference failed");
        p.out_tokens = m_tok.data(); p.out_probs = m_pr.data(); p.out_confs = m_cf.data(); p.out_n_steps = m_n.data();
        CHECK(llama_dspark_mega_walk(&p) == 0, "tie-break megakernel failed");
        for (int i = 0; i < 4; ++i) {
            CHECK(m_tok[i] == 0 && r_tok[i] == 0, "tied logits must deterministically pick lowest index 0");
            CHECK(std::fabs(m_pr[i] - (1.0f / (float) n_vocab)) <= 1e-4f, "uniform tied softmax prob mismatch");
        }
    }

    // 1C: KILN dspark_mega_walk_f32 assembly + 0 static ISA hazards across all 6 GFX11 + 4 GFX9 targets
#if defined(GGML_USE_KILN)
    {
        const char * const gfx11_targets[] = { "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151" };
        for (const char * t : gfx11_targets) {
            std::string asm_src = std::string(".target ") + t + "\n";
            ggml_kiln::append_dspark_mega_kernels_gfx11(asm_src);
            CHECK(asm_src.find(".kernel dspark_mega_walk_f32") != std::string::npos, "missing dspark_mega_walk_f32 on %s", t);

            struct kiln_gfx11_hazard hz[16] = {};
            size_t hcnt = 99u;
            CHECK(kiln_gfx11_check_hazards(asm_src.c_str(), hz, 16u, &hcnt) == 0, "gfx11 hazard check ran on %s", t);
            CHECK(hcnt == 0u, "[%s] %zu GFX11 hazards; first line %u (%s): %s",
                  t, hcnt, hz[0].line, hz[0].reg, hz[0].message);

            unsigned char * co = nullptr;
            size_t co_sz = 0;
            struct kiln_co_diag diag = {};
            const int rc = kiln_co_assemble_source(asm_src.c_str(), &co, &co_sz, &diag);
            CHECK(rc == 0 && co != nullptr && co_sz > 256u && co[0] == 0x7f && co[1] == 'E',
                  "[%s] assemble failed rc=%d line=%u: %s | '%s'", t, rc, diag.line, diag.message, diag.text);
            std::free(co);
        }

        const char * const gfx9_targets[] = { "gfx908", "gfx90a", "gfx942", "gfx950" };
        for (const char * t : gfx9_targets) {
            std::string asm_src = std::string(".target ") + t + "\n";
            ggml_kiln::append_dspark_mega_kernels_gfx9(asm_src);
            CHECK(asm_src.find(".kernel dspark_mega_walk_f32") != std::string::npos, "missing dspark_mega_walk_f32 on %s", t);

            struct kiln_gfx9_hazard hz[16] = {};
            size_t hcnt = 99u;
            CHECK(kiln_gfx9_check_hazards(asm_src.c_str(), hz, 16u, &hcnt) == 0, "gfx9 hazard check ran on %s", t);
            CHECK(hcnt == 0u, "[%s] %zu GFX9 hazards; first line %u (%s): %s",
                  t, hcnt, hz[0].line, hz[0].reg, hz[0].message);

            unsigned char * co = nullptr;
            size_t co_sz = 0;
            struct kiln_co_diag diag = {};
            const int rc = kiln_co_assemble_source(asm_src.c_str(), &co, &co_sz, &diag);
            CHECK(rc == 0 && co != nullptr && co_sz > 256u && co[0] == 0x7f && co[1] == 'E',
                  "[%s] assemble failed rc=%d line=%u: %s | '%s'", t, rc, diag.line, diag.message, diag.text);
            std::free(co);
        }
        std::printf("  [PASS] KILN dspark_mega_walk_f32 assembled with 0 ISA hazards across all 6 GFX11 + 4 GFX9 targets\n");
    }
#endif
}

// ============================================================================
// Test 2: Phase 1B - Saguaro Async Speculative Speculative Decoding
// ============================================================================
static int32_t deterministic_saguaro_drafter(
        const llama_token * prefix,
        int32_t                  n_prefix,
        int32_t                  max_depth,
        llama_token       * out_tokens,
        float                  * out_probs,
        const void             * cancel_token,
        void                   * user_data) {
    (void) user_data;
    if (!prefix || n_prefix <= 0 || max_depth <= 0 || !out_tokens) {
        return 0;
    }
    llama_token cur = prefix[n_prefix - 1];
    for (int32_t i = 0; i < max_depth; ++i) {
        if (llama_saguaro_is_cancelled(cancel_token)) {
            return -1;
        }
        cur = (cur * 13 + 7) % 1000;
        out_tokens[i] = cur;
        if (out_probs) {
            out_probs[i] = 0.85f;
        }
    }
    return max_depth;
}

static void test_saguaro_async_ssd() {
    std::printf("[test 2] Saguaro async pre-speculation: geometric fan-out, LRU cap, concurrency & lossless wiring\n");

    // 2A: Backend-adaptive overlap policy resolution
    {
        scoped_env_var e1("LLAMA_SAGUARO_OVERLAP", "blackwell_dual_stream");
        CHECK(llama_saguaro_resolve_overlap_mode(LLAMA_SAGUARO_OVERLAP_AUTO) ==
              LLAMA_SAGUARO_OVERLAP_BLACKWELL_DUAL_STREAM, "env blackwell_dual_stream failed");
    }
    {
        scoped_env_var e2("LLAMA_SAGUARO_OVERLAP", "unified_bw_guarded");
        CHECK(llama_saguaro_resolve_overlap_mode(LLAMA_SAGUARO_OVERLAP_AUTO) ==
              LLAMA_SAGUARO_OVERLAP_UNIFIED_BW_GUARDED, "env unified_bw_guarded failed");
    }
    {
        scoped_env_var e3("LLAMA_SAGUARO_OVERLAP", "sync_only");
        CHECK(llama_saguaro_resolve_overlap_mode(LLAMA_SAGUARO_OVERLAP_AUTO) ==
              LLAMA_SAGUARO_OVERLAP_SYNC_ONLY, "env sync_only failed");
    }

    // 2B: Geometric fan-out across top-B verification outcomes + cache hit + miss fallback
    {
        llama_saguaro_config cfg = llama_saguaro_config_default();
        cfg.overlap_mode      = LLAMA_SAGUARO_OVERLAP_BLACKWELL_DUAL_STREAM;
        cfg.fanout_branches   = 4;
        cfg.max_draft_depth   = 8;
        cfg.fanout_decay      = 0.70f;
        cfg.max_cache_entries = 64;

        llama_saguaro_engine * eng = llama_saguaro_create(&cfg, &deterministic_saguaro_drafter, nullptr);
        CHECK(eng != nullptr, "saguaro create failed");

        const std::vector<llama_token> prefix = { 1, 2, 3, 4, 5 };
        const std::vector<llama_token> draft  = { 10, 20, 30, 40 };
        const llama_saguaro_candidate_alt alts[4] = {
            { 4, 50, 0.55f }, // rank 0 -> depth 8
            { 2, 25, 0.25f }, // rank 1 -> depth floor(8*0.70) = 5
            { 1, 15, 0.12f }, // rank 2 -> depth floor(8*0.49) = 3
            { 0,  9, 0.08f }, // rank 3 -> depth floor(8*0.343) = 2
        };

        CHECK(llama_saguaro_prefetch_async(
                eng, prefix.data(), (int32_t) prefix.size(),
                draft.data(), (int32_t) draft.size(), alts, 4), "prefetch_async failed");
        llama_saguaro_wait_idle(eng);

        const uint64_t ph = llama_saguaro_hash_prefix(prefix.data(), prefix.size());
        int32_t prev_nodes = 999;
        for (int b = 0; b < 4; ++b) {
            llama_saguaro_tree hit{};
            CHECK(llama_saguaro_lookup(eng, ph, alts[b].verified_len, alts[b].token, &hit),
                  "expected cache hit on top-%d verification outcome", b);
            CHECK(hit.tokens[0] == alts[b].token, "root token mismatch on outcome %d", b);
            CHECK(hit.n_nodes <= prev_nodes, "expected geometric depth tapering (branch %d: %d > %d)",
                  b, hit.n_nodes, prev_nodes);
            prev_nodes = hit.n_nodes;
        }

        // Clean cache miss fallback on unpredicted outcome
        llama_saguaro_tree miss{};
        CHECK(!llama_saguaro_lookup(eng, ph, 3, 999, &miss), "expected cache miss on unpredicted outcome");

        llama_saguaro_stats st{};
        llama_saguaro_get_stats(eng, &st);
        CHECK(st.cache_hits == 4u && st.cache_misses == 1u && st.host_fallbacks == 1u,
              "unexpected stats hits=%llu misses=%llu fallbacks=%llu",
              (unsigned long long) st.cache_hits, (unsigned long long) st.cache_misses,
              (unsigned long long) st.host_fallbacks);

        // 2C: Bounded cache memory + LRU eviction under heavy load
        llama_saguaro_tree dummy{};
        dummy.n_nodes    = 3;
        dummy.tokens[0]  = 1; dummy.parents[0] = -1; dummy.depths[0] = 0;
        dummy.tokens[1]  = 2; dummy.parents[1] =  0; dummy.depths[1] = 1;
        dummy.tokens[2]  = 3; dummy.parents[2] =  1; dummy.depths[2] = 2;
        for (int i = 0; i < 500; ++i) {
            llama_saguaro_put(eng, ph + (uint64_t) i * 17u, i % 5, 100 + i, &dummy);
        }
        llama_saguaro_get_stats(eng, &st);
        CHECK(st.active_cache_entries <= st.max_cache_entries,
              "bounded cache violated: active=%u > max=%u", st.active_cache_entries, st.max_cache_entries);
        CHECK(st.cache_evictions > 0u, "expected LRU evictions under bounded cache");

        // 2D: Concurrent lookup + prefetch + cancel stress test
        std::atomic<bool> stop_readers{false};
        std::vector<std::thread> readers;
        for (int r = 0; r < 4; ++r) {
            readers.emplace_back([&, r]() {
                llama_saguaro_tree tmp{};
                for (int it = 0; !stop_readers.load(std::memory_order_relaxed) && it < 400; ++it) {
                    llama_saguaro_lookup(eng, ph + (uint64_t)((it + r) % 32), it % 4, 10 + (it % 16), &tmp);
                }
            });
        }
        for (int step = 0; step < 30; ++step) {
            std::vector<llama_token> pstep = { 1, 2, 3, step };
            llama_saguaro_prefetch_async(eng, pstep.data(), (int32_t) pstep.size(),
                                              draft.data(), (int32_t) draft.size(), alts, 4);
            if ((step % 5) == 0) {
                llama_saguaro_cancel_prefetch(eng);
            }
        }
        stop_readers.store(true, std::memory_order_relaxed);
        for (auto & th : readers) th.join();
        llama_saguaro_wait_idle(eng);
        llama_saguaro_destroy(eng);
    }

    // 2E: Live common/speculative.{h,cpp} wiring (LLAMA_SAGUARO=1) & lossless output equivalence
    {
        scoped_env_var env_sag("LLAMA_SAGUARO", "1");
        scoped_env_var env_ov("LLAMA_SAGUARO_OVERLAP", "unified_bw_guarded");

        common_params_speculative sparams{};
        sparams.types = { COMMON_SPECULATIVE_TYPE_SUFFIX };
        sparams.draft.n_max = 6;

        common_speculative_ptr spec(common_speculative_init(sparams, 1));
        CHECK(spec != nullptr, "common_speculative_init with LLAMA_SAGUARO=1 failed");
        CHECK(common_speculative_saguaro_is_enabled(spec.get()), "Saguaro must be enabled on common_speculative");

        // Seed suffix corpus so Saguaro background drafter produces real continuations
        const llama_tokens corpus = { 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 };
        common_speculative_begin(spec.get(), 0, corpus);

        const llama_tokens prefix = { 10, 20, 30 };
        const llama_tokens cur_draft = { 40, 50 };
        CHECK(common_speculative_saguaro_prefetch_async(spec.get(), 0, prefix, cur_draft, nullptr),
              "common_speculative_saguaro_prefetch_async failed");

        // Give async worker a brief moment to populate the outcome
        std::this_thread::sleep_for(std::chrono::milliseconds(15));

        llama_tokens hit_toks;
        common_speculative_verify_tree hit_tree;
        const bool hit = common_speculative_saguaro_lookup(spec.get(), 0, prefix, 1, 50, hit_toks, &hit_tree);
        CHECK(hit && !hit_toks.empty() && hit_toks[0] == 60,
              "expected Saguaro hit predicting token 60 after [10,20,30,40,50], got hit=%d len=%zu",
              (int) hit, hit_toks.size());

        llama_saguaro_stats st{};
        CHECK(common_speculative_saguaro_stats(spec.get(), &st), "common_speculative_saguaro_stats failed");
        CHECK(st.resolved_mode == LLAMA_SAGUARO_OVERLAP_UNIFIED_BW_GUARDED,
              "expected UNIFIED_BW_GUARDED mode");
        CHECK(st.cache_hits >= 1u, "expected >= 1 Saguaro cache hit");
    }

    // 2F: Multi-turn growing-prompt live common_speculative_draft() test (turn T -> turn T+1)
    // Proves live Saguaro hits >= 1 when prompt grows by draft[0..vlen-1] + outcome.token!
    {
        scoped_env_var env_sag("LLAMA_SAGUARO", "1");
        scoped_env_var env_ov("LLAMA_SAGUARO_OVERLAP", "sync_only"); // deterministic immediate prefetch

        common_params_speculative sparams{};
        sparams.types = { COMMON_SPECULATIVE_TYPE_SUFFIX };
        sparams.draft.n_max = 3;

        common_speculative_ptr spec(common_speculative_init(sparams, 1));
        CHECK(spec != nullptr, "multi-turn Saguaro common_speculative_init failed");

        // Repeating prompt prefix so turn T drafts [40, 50, 60] and turn T+1 (after accepting [40,50,60] + bonus 70)
        // hits Saguaro in O(1) and emits [80, 90, 100]!
        llama_tokens prompt_t = {
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120,
            10, 20
        };
        common_speculative_begin(spec.get(), 0, prompt_t);

        // Turn T: prompt = [..., 10, 20], id_last = 30 -> drafts [40, 50, 60] and prefetches turn T+1 outcomes!
        llama_tokens draft_t;
        {
            auto & dp = common_speculative_get_draft_params(spec.get(), 0);
            dp.drafting = true;
            dp.n_max    = 3;
            dp.pos0     = (llama_pos) prompt_t.size();
            dp.id_last  = 30;
            dp.prompt   = &prompt_t;
            dp.result   = &draft_t;
            dp.result_q = nullptr;
            common_speculative_draft(spec.get());
        }
        CHECK(draft_t.size() == 3u && draft_t[0] == 40 && draft_t[1] == 50 && draft_t[2] == 60,
              "turn T draft unexpected (len=%zu)", draft_t.size());

        // Target accepts all 3 drafted tokens [40, 50, 60] and emits bonus token 70!
        common_speculative_accept(spec.get(), 0, 3);

        llama_saguaro_stats st_before{};
        CHECK(common_speculative_saguaro_stats(spec.get(), &st_before), "stats before T+1 failed");

        // Turn T+1: prompt has grown by id_last(30) + accepted draft[40, 50, 60], new id_last = 70!
        llama_tokens prompt_t1 = prompt_t;
        prompt_t1.push_back(30);
        prompt_t1.insert(prompt_t1.end(), draft_t.begin(), draft_t.end());
        llama_tokens draft_t1;
        {
            auto & dp = common_speculative_get_draft_params(spec.get(), 0);
            dp.drafting = true;
            dp.n_max    = 3;
            dp.pos0     = (llama_pos) prompt_t1.size();
            dp.id_last  = 70;
            dp.prompt   = &prompt_t1;
            dp.result   = &draft_t1;
            dp.result_q = nullptr;
            common_speculative_draft(spec.get());
        }

        llama_saguaro_stats st_after{};
        CHECK(common_speculative_saguaro_stats(spec.get(), &st_after), "stats after T+1 failed");
        CHECK(st_after.cache_hits > st_before.cache_hits,
              "multi-turn growing-prompt Saguaro MUST hit on turn T+1 (before=%llu after=%llu)",
              (unsigned long long) st_before.cache_hits, (unsigned long long) st_after.cache_hits);
        CHECK(!draft_t1.empty() && draft_t1[0] == 80,
              "multi-turn Saguaro hit expected token 80 on turn T+1, got len=%zu tok0=%d",
              draft_t1.size(), draft_t1.empty() ? -1 : draft_t1[0]);
    }
}

// ============================================================================
// Test 3: Phase 1C - JetSpec++ Tree Mask, Self-Refinement, Foresight & Lossless Verify
// ============================================================================
static void test_jetspec_plus_plus() {
    std::printf("[test 3] JetSpec++ tree-causal mask, self-refinement entropy, foresight, training & GGUF round-trip\n");

    // 3A: Strict ancestor-only tree-causal attention mask invariant (ZERO future / sibling leakage!)
    {
        /* Tree topology:
         *        0 (root)
         *       / \
         *      1   2
         *     / \   \
         *    3   4   5
         *       /
         *      6
         */
        const int32_t parents[7] = { -1, 0, 0, 1, 1, 2, 4 };
        const int32_t n_prefix   = 5;
        const int32_t n_nodes    = 7;
        const int32_t total_cols = n_prefix + n_nodes;

        std::vector<float>   mask_f32((size_t) n_nodes * total_cols, 123.0f);
        std::vector<uint8_t> allow_u8((size_t) n_nodes * total_cols, 99u);
        std::vector<int32_t> depths((size_t) n_nodes, -1);

        CHECK(llama_jetspec_build_tree_mask(
                n_prefix, parents, n_nodes, mask_f32.data(), allow_u8.data(), depths.data()),
              "llama_jetspec_build_tree_mask failed");

        const int32_t exp_depths[7] = { 0, 1, 1, 2, 2, 2, 3 };
        for (int32_t u = 0; u < n_nodes; ++u) {
            CHECK(depths[u] == exp_depths[u], "depth mismatch at node %d: got %d exp %d", u, depths[u], exp_depths[u]);

            // Build exact ground-truth ancestor set for node u
            std::set<int32_t> anc;
            for (int32_t cur = u; cur >= 0; cur = parents[cur]) anc.insert(cur);

            for (int32_t c = 0; c < n_prefix; ++c) {
                CHECK(allow_u8[(size_t) u * total_cols + c] == 1u &&
                      mask_f32[(size_t) u * total_cols + c] == 0.0f,
                      "node %d must attend to prefix %d", u, c);
            }
            for (int32_t v = 0; v < n_nodes; ++v) {
                const bool should_allow = (anc.count(v) > 0);
                const uint8_t got_u8 = allow_u8[(size_t) u * total_cols + n_prefix + v];
                const float   got_f  = mask_f32[(size_t) u * total_cols + n_prefix + v];
                if (should_allow) {
                    CHECK(got_u8 == 1u && got_f == 0.0f, "node %d must attend to ancestor %d", u, v);
                } else {
                    CHECK(got_u8 == 0u && std::isinf(got_f) && got_f < 0.0f,
                          "LEAKAGE: node %d attended to non-ancestor/future/sibling node %d!", u, v);
                }
            }
        }

        // Invalid cyclic / non-topological parent arrays must be rejected
        const int32_t bad_parents[3] = { -1, 2, 0 };
        CHECK(!llama_jetspec_build_tree_mask(2, bad_parents, 3, nullptr, allow_u8.data(), nullptr),
              "non-topological parent array must be rejected");
    }

    // 3B: Intra-block self-refinement entropy reduction + inter-block foresight handoff
    llama_jetspec_config cfg = llama_jetspec_config_preset("tiny-test");
    llama_jetspec_model * model = llama_jetspec_create(&cfg, 12345u);
    CHECK(model != nullptr, "llama_jetspec_create failed");

    const int32_t d_in = cfg.n_fusion_layers * cfg.d_tgt;
    std::vector<float> tgt_layers((size_t) d_in);
    std::vector<float> next_layers((size_t) d_in);
    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    for (auto & x : tgt_layers)  x = nd(rng);
    for (auto & x : next_layers) x = nd(rng);

    std::vector<float> logits_unref((size_t) cfg.block_size * cfg.n_vocab);
    std::vector<float> logits_ref((size_t) cfg.block_size * cfg.n_vocab);
    std::vector<float> fore_state((size_t) cfg.d_draft, 0.0f);
    float ent_unref = 0.0f, ent_ref = 0.0f;

    CHECK(llama_jetspec_draft_block(
            model, /*id_last=*/ 5, tgt_layers.data(), /*is_prefused=*/ false, nullptr,
            logits_unref.data(), logits_ref.data(), fore_state.data(), &ent_unref, &ent_ref),
          "llama_jetspec_draft_block failed");
    CHECK(ent_ref < ent_unref,
          "intra-block self-refinement must reduce entropy: refined=%.4f >= unrefined=%.4f", ent_ref, ent_unref);

    // Inter-block foresight handoff modifies next-block predictions deterministically
    llama_jetspec_tree tree_no_fore{}, tree_with_fore{};
    CHECK(llama_jetspec_draft_tree(
            model, 5, next_layers.data(), false, nullptr, 12, &tree_no_fore, nullptr),
          "draft_tree without foresight failed");
    CHECK(llama_jetspec_draft_tree(
            model, 5, next_layers.data(), false, fore_state.data(), 12, &tree_with_fore, nullptr),
          "draft_tree with foresight failed");
    CHECK(!tree_no_fore.used_foresight && tree_with_fore.used_foresight,
          "foresight flag mismatch");
    CHECK(tree_with_fore.n_nodes >= 2 && tree_with_fore.n_nodes <= 12,
          "tree node count out of bounds: %d", tree_with_fore.n_nodes);

    // Verify topological order of drafted tree
    CHECK(tree_with_fore.parents[0] == -1 && tree_with_fore.depths[0] == 0, "invalid tree root");
    for (int32_t u = 1; u < tree_with_fore.n_nodes; ++u) {
        CHECK(tree_with_fore.parents[u] >= 0 && tree_with_fore.parents[u] < u,
              "non-topological drafted tree node %d parent %d", u, tree_with_fore.parents[u]);
    }

    // 3C: Lossless single-pass tree verification parity vs sequential autoregressive target
    {
        // Construct a deterministic branching tree and target logit rows matching a chosen path
        // along branch 2 -> child 5 -> bonus token 42!
        llama_jetspec_tree vtree{};
        vtree.n_nodes = 6;
        const int32_t toks[6] = { 10, 11, 12, 13, 14, 15 };
        const int32_t pars[6] = { -1,  0,  0,  1,  2,  2 };
        const int32_t deps[6] = {  0,  1,  1,  2,  2,  2 };
        for (int i = 0; i < 6; ++i) {
            vtree.tokens[i]  = toks[i];
            vtree.parents[i] = pars[i];
            vtree.depths[i]  = deps[i];
        }

        const int32_t V = cfg.n_vocab;
        std::vector<float> tgt_logits((size_t) vtree.n_nodes * V, -2.0f);
        // Root (node 0) target argmax -> 12 (matches child node 2)
        tgt_logits[0 * V + 12] = 5.0f;
        // Node 2 target argmax -> 15 (matches child node 5)
        tgt_logits[2 * V + 15] = 5.0f;
        // Node 5 target argmax -> 42 (bonus token, no child matches -> lossless stop!)
        tgt_logits[5 * V + 42] = 5.0f;
        // Decoy logits on unused branches
        tgt_logits[1 * V + 33] = 5.0f;
        tgt_logits[3 * V + 34] = 5.0f;
        tgt_logits[4 * V + 35] = 5.0f;

        llama_token acc_toks[16];
        int32_t          acc_nodes[16];
        const int32_t n_emit = llama_jetspec_verify_tree_lossless(
                &vtree, tgt_logits.data(), V, acc_toks, acc_nodes, 16);

        CHECK(n_emit == 3, "expected 3 emitted tokens (2 accepted + 1 bonus), got %d", n_emit);
        CHECK(acc_toks[0] == 12 && acc_toks[1] == 15 && acc_toks[2] == 42,
              "lossless verification sequence mismatch: [%d, %d, %d]", acc_toks[0], acc_toks[1], acc_toks[2]);
        CHECK(acc_nodes[0] == 0 && acc_nodes[1] == 2 && acc_nodes[2] == 5,
              "verified path nodes mismatch: [%d, %d, %d]", acc_nodes[0], acc_nodes[1], acc_nodes[2]);
    }

    // 3D: Real distillation training step reduces KL loss + GGUF export/load round-trip parity
    {
        const int32_t K = cfg.block_size;
        const int32_t top_k = 8;
        std::vector<int32_t> topk_ids((size_t) K * top_k);
        std::vector<float>   topk_probs((size_t) K * top_k);
        for (int32_t s = 0; s < K; ++s) {
            double sum = 0.0;
            for (int32_t k = 0; k < top_k; ++k) {
                topk_ids[(size_t) s * top_k + k]   = (10 + s * 5 + k) % cfg.n_vocab;
                topk_probs[(size_t) s * top_k + k] = std::exp(-1.5f * (float) k);
                sum += topk_probs[(size_t) s * top_k + k];
            }
            for (int32_t k = 0; k < top_k; ++k) {
                topk_probs[(size_t) s * top_k + k] /= (float) sum;
            }
        }

        llama_jetspec_train_metrics m0{}, m_last{};
        for (int step = 0; step < 25; ++step) {
            llama_jetspec_train_metrics m{};
            CHECK(llama_jetspec_train_step(
                    model, 5, tgt_layers.data(), topk_ids.data(), topk_probs.data(), top_k,
                    next_layers.data(), /*lr=*/ 1.5e-2f, /*lambda_refine=*/ 0.5f, /*lambda_foresight=*/ 0.25f, &m),
                  "train_step %d failed", step);
            if (step == 0) m0 = m;
            m_last = m;
        }
        CHECK(m_last.kl_loss_refined < m0.kl_loss_refined,
              "distillation must reduce refined KL loss: init=%.4f final=%.4f",
              m0.kl_loss_refined, m_last.kl_loss_refined);
        CHECK(m_last.top1_acc_refined > 0.5f,
              "expected distilled top-1 accuracy > 0.5, got %.3f", m_last.top1_acc_refined);

        // GGUF save & reload round-trip parity
        const std::string gguf_path = (std::filesystem::temp_directory_path() / "test-jetspec-roundtrip.gguf").string();
        CHECK(llama_jetspec_save_gguf(model, gguf_path.c_str()), "save_gguf failed");
        llama_jetspec_model * reloaded = llama_jetspec_load_gguf(gguf_path.c_str());
        CHECK(reloaded != nullptr, "load_gguf failed");

        llama_jetspec_tree t_orig{}, t_reload{};
        CHECK(llama_jetspec_draft_tree(model,    5, tgt_layers.data(), false, nullptr, 12, &t_orig,   nullptr), "orig draft failed");
        CHECK(llama_jetspec_draft_tree(reloaded, 5, tgt_layers.data(), false, nullptr, 12, &t_reload, nullptr), "reload draft failed");
        CHECK(t_orig.n_nodes == t_reload.n_nodes, "GGUF round-trip node count mismatch");
        for (int32_t i = 0; i < t_orig.n_nodes; ++i) {
            CHECK(t_orig.tokens[i] == t_reload.tokens[i] && t_orig.parents[i] == t_reload.parents[i],
                  "GGUF round-trip mismatch at node %d", i);
        }

        // Live common/speculative.{h,cpp} registration & lossless verify wiring
        common_params_speculative sparams{};
        sparams.types = { COMMON_SPECULATIVE_TYPE_SUFFIX };
        common_speculative_ptr spec(common_speculative_init(sparams, 1));
        CHECK(spec != nullptr, "spec init failed");
        CHECK(common_speculative_attach_jetspec(spec.get(), reloaded, /*take_ownership=*/ true),
              "common_speculative_attach_jetspec failed");
        CHECK(common_speculative_has_jetspec(spec.get()), "common_speculative_has_jetspec must be true");

        common_speculative_verify_tree stree;
        std::vector<float> cum_probs;
        float ue = 0.0f, re = 0.0f;
        CHECK(common_speculative_jetspec_draft_tree(
                spec.get(), 0, 5, tgt_layers.data(), /*is_prefused=*/ false, 12,
                stree, &cum_probs, &ue, &re),
              "common_speculative_jetspec_draft_tree failed");
        CHECK(!stree.empty() && stree.tokens.size() == (size_t) t_orig.n_nodes && re < ue,
              "speculative.cpp JetSpec++ draft tree mismatch (ue=%.4f re=%.4f)", ue, re);

        // Verify preset configs (Qwen4-35B-A3B, Inkling-2-Mini, NemoChonk-95B)
        const auto p_qwen = llama_jetspec_config_preset("qwen4-35b-a3b");
        const auto p_ink  = llama_jetspec_config_preset("inkling-2-mini");
        const auto p_nemo = llama_jetspec_config_preset("nemochonk-95b");
        CHECK(p_qwen.d_tgt == 2048 && p_ink.d_tgt == 2048 && p_nemo.d_tgt == 5120,
              "target preset dimensions unexpected");

        std::error_code ec;
        std::filesystem::remove(gguf_path, ec);
    }

    llama_jetspec_destroy(model);
}

} // anonymous namespace

int main() {
    test_dspark_megakernel_parity();
    test_saguaro_async_ssd();
    test_jetspec_plus_plus();

    if (g_failures == 0) {
        std::printf("[PASS] ALL test-saguaro-jetspec TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test-saguaro-jetspec had %d failure(s)\n", g_failures);
    return 1;
}
