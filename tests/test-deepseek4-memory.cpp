// DeepSeek V4 Flash memory class (llama_memory_dsv4) and llama_decode end to end on the tiny f32 control GGUF.
// Needs DSV4_TEST_GGUF = the directory of tests/deepseek4/make_tiny_gguf.py + make_model_fixtures.py (model_fixtures.{json,bin}); SKIP without it.
// DSV4_TEST_ONLY=<substring> runs one test (the mutation checks run one test at a time).
//
// What is checked, all through the public API (llama_decode, llama_memory_*, llama_state_seq_*):
//   decode_matches_reference            llama_decode in several ubatch splits and token by token == the Task 8 reference fixtures (the same expected
//                                       values the direct-graph test uses), argmax identical at every position; graphs are reused between steps
//   truncate_then_extend_equals_recompute   truncation points 0 1 3 4 5 15 16 17 127 128 129 (pool boundaries of ratio 4 and 128, window 16 wrap): the state
//                                       after seq_rm + decoding DIFFERENT tokens gives the logits of recomputing the new sequence from scratch
//   truncation_beyond_rollback_is_refused    every p0 below min_truncate_pos is refused (false), nothing changes, the old sequence continues exactly
//   compressor_ring_decides_the_bound   hw zones where the ratio-4 ring (not the window) limits the rollback: pure bound + exact / refused decodes
//   partial_snapshot_needs_its_entries  a PARTIAL_ONLY snapshot is refused after the timeline forked inside its prefix (epochs)
//   save_restore_roundtrip              full snapshot into a fresh context, PARTIAL_ONLY snapshot into the same context after it ran ahead, corrupt snapshot
//   sequence_ops                        seq_cp / seq_keep / seq_add / seq_div / holes / foreign sequences: supported or refused loudly (one slot here; see test-deepseek4-multiseq)
//   batch_validation                    gaps, rewinds, another sequence id, over-long batches: error codes, memory untouched
//   memory_clear                        clear(true) / clear(false) / seq_rm(0, 0, -1): the next decode from 0 equals the reference again
//   memory_bytes_match_budget           the real buffers == the budget arithmetic; production dims at 256k and 1M
//   no_memory_for_stage_layers          a GGUF with mtp stage blocks: memory is sized from hparams.n_layer
#include "llama.h"
#include "llama-model.h"
#include "llama-memory.h"
#include "llama-memory-dsv4.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <nlohmann/json.hpp>

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

// Measured (printed by every run): llama_decode vs the Task 8 reference 6e-7 (the direct graph runner: 6.1e-7); chunked vs one-shot and truncate+extend vs
// recompute differ only by float summation order. Same tolerances as test-deepseek4-model-graph.cpp.
static const double F32_TOL  = 1e-5;
static const double LONG_TOL = 5e-2;   // 150 tokens: the reference's own f32 vs f64 gap is 1e-2 (expert activation flips)
static const double STEP_TOL = 2e-6;
// 150 tokens one by one vs one prefill. The routed experts are MXFP4, so their input is quantised to Q8_0: one ulp of fp32 noise upstream (a different
// accumulation order, which the bucketed graph shapes of the graph-shape contract change for the first positions of a sequence: k pinned to topk,
// entry views padded) occasionally flips one rounding step of one element, an ~1e-3 jump of that expert's output. Measured 5.3e-4 (the reference
// comparison of the same run, 9.1e-3, is unchanged within its 5e-2 tolerance); the 20-token checks above stay at 2e-6 / 1e-5.
static const double STEP_TOL_LONG = 2e-3;

static const uint32_t N_CTX = 256;
static const uint32_t ROLLBACK = 24;   // R of the tests (default 64): window 16 + 24 = 40 slots, ratio-4 rings 8 + 24 = 32, ratio-128 rings 128 + 24 = 152

static int g_threads = 4;
static void quiet_log(ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }

struct fixtures {
    nlohmann::json sc;
    std::vector<float> bin;
    std::map<std::string, std::pair<size_t, size_t>> at;
    std::vector<float> operator[](const std::string & n) const {
        auto it = at.find(n);
        CHECK(it != at.end());
        return std::vector<float>(bin.begin() + it->second.first, bin.begin() + it->second.first + it->second.second);
    }
    std::vector<int32_t> ints(const std::string & n) const { auto v = (*this)[n]; return std::vector<int32_t>(v.begin(), v.end()); }
};

static fixtures load_fixtures(const std::string & dir) {
    fixtures f;
    std::ifstream js(dir + "/model_fixtures.json");
    CHECK(js.good());
    nlohmann::json j = nlohmann::json::parse(js);
    for (auto & [name, v] : j["tensors"].items()) {
        size_t n = 1;
        for (auto & d : v["shape"]) n *= (size_t) d.get<int64_t>();
        f.at[name] = { (size_t) v["offset"].get<int64_t>(), n };
    }
    std::ifstream bin(dir + "/model_fixtures.bin", std::ios::binary | std::ios::ate);
    CHECK(bin.good());
    const size_t bytes = (size_t) bin.tellg();
    f.bin.resize((bytes + 3) / 4);  // round up: read() below writes all `bytes` bytes
    bin.seekg(0);
    bin.read((char *) f.bin.data(), bytes);
    return f;
}

static llama_model * load(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    CHECK(m != nullptr);
    return m;
}

static llama_context * make_ctx(llama_model * m, uint32_t n_ctx = N_CTX, uint32_t n_ubatch = 64, uint32_t rollback = ROLLBACK, uint32_t n_seq_max = 1) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = n_ubatch; cp.n_seq_max = n_seq_max;
    cp.n_threads = g_threads; cp.n_threads_batch = g_threads;
    cp.n_spec_rollback = rollback;
    return llama_init_from_model(m, cp);
}

static llama_memory_dsv4 * mem_of(llama_context * ctx) {
    auto * m = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(ctx));
    CHECK(m != nullptr);
    return m;
}

// ---- helpers ------------------------------------------------------------------------------------------------------------------------
static double max_abs(const std::vector<float> & a) { double m = 0; for (float x : a) { if (!std::isfinite(x)) return INFINITY; m = std::max(m, (double) std::fabs(x)); } return m; }
static double rel_diff(const std::vector<float> & a, const std::vector<float> & ref) {
    CHECK(a.size() == ref.size() && !a.empty());
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs((double) a[i] - (double) ref[i]);
        if (!(e <= INFINITY)) return INFINITY;
        d = std::max(d, e);
    }
    return d / max_abs(ref);
}
static void expect_argmax(const char * what, const std::vector<float> & got, const std::vector<float> & ref, int64_t V) {
    const int64_t T = (int64_t) ref.size() / V;
    int bad = 0;
    for (int64_t t = 0; t < T; ++t) {
        bad += (std::max_element(got.begin() + t * V, got.begin() + (t + 1) * V) - got.begin() - t * V) !=
               (std::max_element(ref.begin() + t * V, ref.begin() + (t + 1) * V) - ref.begin() - t * V);
    }
    printf("  %-52s argmax equal at %lld / %lld positions\n", what, (long long) (T - bad), (long long) T);
    CHECK(bad == 0);
}
static void expect_close(const char * what, const std::vector<float> & got, const std::vector<float> & ref, double tol) {
    const double r = rel_diff(got, ref);
    printf("  %-52s max-rel diff %.3e  (tol %.0e)\n", what, r, tol);
    CHECK(r < tol);
}

struct batch_in {
    std::vector<llama_token> tok;
    std::vector<llama_pos> pos;
    std::vector<int32_t> n_seq;
    std::vector<llama_seq_id> seq;
    std::vector<llama_seq_id *> seq_ptr;
    std::vector<int8_t> logits;
    llama_batch b;
    // tokens t[first .. first + n) at positions p0 .. (p0 < 0: first), sequence s, logits for all
    batch_in(const std::vector<int32_t> & t, int first, int n, int p0 = -1, llama_seq_id s = 0) {
        if (p0 < 0) p0 = first;
        tok.assign(t.begin() + first, t.begin() + first + n);
        pos.resize(n); n_seq.assign(n, 1); seq.assign(n, s); seq_ptr.resize(n); logits.assign(n, 1);
        for (int i = 0; i < n; ++i) { pos[i] = p0 + i; seq_ptr[i] = &seq[i]; }
        b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
    }
};

// decode tokens [first, first + n) (positions = indices) in ONE llama_decode call; logits [n][V]. rc != null: return code, empty on error
static std::vector<float> decode(llama_context * ctx, const std::vector<int32_t> & t, int first, int n, int64_t V, int * rc = nullptr) {
    batch_in bi(t, first, n);
    const int r = llama_decode(ctx, bi.b);
    if (rc) *rc = r; else CHECK(r == 0);
    std::vector<float> out;
    if (r != 0) return out;
    for (int i = 0; i < n; ++i) {
        const float * p = llama_get_logits_ith(ctx, i);
        CHECK(p);
        out.insert(out.end(), p, p + V);
    }
    return out;
}
// consecutive calls of the given sizes
static std::vector<float> decode_chunks(llama_context * ctx, const std::vector<int32_t> & t, int first, const std::vector<int> & chunks, int64_t V) {
    std::vector<float> out;
    for (int n : chunks) {
        const auto o = decode(ctx, t, first, n, V);
        out.insert(out.end(), o.begin(), o.end());
        first += n;
    }
    return out;
}
static std::vector<int> ones(int n) { return std::vector<int>(n, 1); }

static std::vector<int32_t> random_tokens(int n, int64_t V, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> t(n);
    for (auto & x : t) x = (int32_t) (rng() % V);
    return t;
}

// ---- tests --------------------------------------------------------------------------------------------------------------------------
static void test_decode_matches_reference(llama_model * m, const fixtures & f) {
    printf("decode_matches_reference\n");
    const int64_t V = m->output->ne[1];
    const auto tok20 = f.ints("tok20"), tok150 = f.ints("tok_long");
    const auto ref20 = f["f32.base20.logits"], ref150 = f["f32.long150.logits"];
    CHECK(tok20.size() == 20 && tok150.size() == 150);

    llama_context * ctx = make_ctx(m);
    CHECK(ctx);
    const auto one = decode(ctx, tok20, 0, 20, V);                                  // one call, n_ubatch 64: a single ubatch
    expect_close("20 tokens, one ubatch vs reference", one, ref20, F32_TOL);
    expect_argmax("20 tokens, one ubatch", one, ref20, V);

    const std::vector<std::vector<int>> splits = { { 7, 1, 1, 5, 1, 4, 1 }, { 5, 5, 5, 5 }, { 19, 1 }, { 3, 16, 1 }, ones(20) };
    for (const auto & sp : splits) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto got = decode_chunks(ctx, tok20, 0, sp, V);
        char what[96];
        snprintf(what, sizeof what, "20 tokens in %zu calls (first %d) vs reference", sp.size(), sp[0]);
        expect_close(what, got, ref20, F32_TOL);
        expect_argmax(what, got, ref20, V);
        expect_close("  ... vs the one-ubatch decode", got, one, STEP_TOL);
    }

    // one call with 20 tokens through several INTERNAL ubatches (n_ubatch 6: 6 + 6 + 6 + 2)
    {
        llama_context * c6 = make_ctx(m, N_CTX, 6);
        const auto got = decode(c6, tok20, 0, 20, V);
        expect_close("20 tokens, internal ubatches of 6 vs reference", got, ref20, F32_TOL);
        expect_argmax("20 tokens, internal ubatches of 6", got, ref20, V);
        llama_free(c6);
    }

    // 150 tokens: crosses the first ratio-128 entry and wraps the window 9 times; prefill, then token by token
    llama_memory_clear(llama_get_memory(ctx), true);
    const auto pre = decode(ctx, tok150, 0, 150, V);
    expect_close("150 tokens, 3 internal ubatches vs reference", pre, ref150, LONG_TOL);
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_perf_context_reset(ctx);
    const auto dec = decode_chunks(ctx, tok150, 0, ones(150), V);
    const auto perf = llama_perf_context(ctx);
    expect_close("150 x 1 token vs reference", dec, ref150, LONG_TOL);
    expect_close("150 x 1 token vs the prefill", dec, pre, STEP_TOL_LONG);
    expect_argmax("150 x 1 token", dec, ref150, V);
    printf("  graphs reused %d of %d single-token steps\n", perf.n_reused, 150);
    CHECK(perf.n_reused > 50);                                                      // the graph is rebuilt only when the number of complete entries changes

    CHECK(mem_of(ctx)->n_tokens() == 150);
    CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == 149);
    llama_free(ctx);
}

// The activation-quantization simulations ON (the default of the real decode path; LLAMA_DSV4_ACT_SIM unset): the 20-token prompt tok_sim of
// make_model_fixtures.py (stable under float noise with the simulations on), prefill, ragged ubatches and token by token (the quantized window ring and compressed
// entries are carried across calls) vs the reference with sims on. The truncation / snapshot tests below also run with them on (they compare the graph with itself).
static void test_decode_matches_reference_with_sims(llama_model * m, const fixtures & f) {
    printf("decode_matches_reference_with_sims\n");
    const int64_t V = m->output->ne[1];
    const auto tok = f.ints("tok_sim");
    const auto ref = f["simboth.f32.simp.logits"], plain = f["nosim.f32.simp.logits"];
    CHECK(tok.size() == 20);
    llama_context * ctx = make_ctx(m);
    const auto one = decode(ctx, tok, 0, 20, V);
    expect_close("sims on: 20 tokens, one ubatch vs reference", one, ref, F32_TOL);
    expect_argmax("sims on: 20 tokens", one, ref, V);
    for (const auto & sp : std::vector<std::vector<int>>{ { 7, 1, 1, 5, 1, 4, 1 }, { 5, 5, 5, 5 }, { 3, 16, 1 }, ones(20) }) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto got = decode_chunks(ctx, tok, 0, sp, V);
        char what[96];
        snprintf(what, sizeof what, "sims on: 20 tokens in %zu calls (first %d) vs reference", sp.size(), sp[0]);
        expect_close(what, got, ref, F32_TOL);
        expect_close("  ... vs the one-ubatch decode", got, one, STEP_TOL);
    }
    double eff = 0;   // and they are really on: the plain reference is far away
    { std::vector<float> d(one.size()); for (size_t i = 0; i < d.size(); ++i) d[i] = one[i] - plain[i];
      double mx = 0, mr = 0; for (size_t i = 0; i < d.size(); ++i) { mx = std::max(mx, (double) std::fabs(d[i])); mr = std::max(mr, (double) std::fabs(plain[i])); } eff = mx / mr; }
    printf("  the simulations move the logits by %.3e\n", eff);
    CHECK(eff > 1e-2);
    llama_free(ctx);
}

// The sequence `prefix[0, p0) + ext[p0, p0 + m_ext)` recomputed from scratch in `ref`: the prefix in one call, then the extension in one call.
static std::vector<float> recompute(llama_context * ref, const std::vector<int32_t> & prefix, int p0, const std::vector<int32_t> & ext, int m_ext, int64_t V) {
    llama_memory_clear(llama_get_memory(ref), true);
    std::vector<int32_t> seq(prefix.begin(), prefix.begin() + p0);
    seq.insert(seq.end(), ext.begin() + p0, ext.begin() + p0 + m_ext);
    if (p0 > 0) decode(ref, seq, 0, p0, V);
    return decode(ref, seq, p0, m_ext, V);
}

// Oracle design. The truncated run decodes S1[0, p0) in ONE call (exactly what the recompute does with its prefix), then S1[p0, L) (the tokens to be removed),
// then seq_rm(p0). So everything the two runs have in common is computed by the same ubatches and the only difference is the stale state of positions
// >= p0 left in the rings / entry arrays. (A random sequence is a poor oracle when the prefix is chunked differently: a near-tie in an expert choice or an indexer
// top-k flips with the summation order and moved the logits by 5e-4 between two RECOMPUTES that differed only in how the prefix was chunked; the earlier version
// of this test hit that at 4 + 20 and 17 + 20 tokens.)
static void test_truncate_then_extend_equals_recompute(llama_model * m) {
    printf("truncate_then_extend_equals_recompute\n");
    const int64_t V = m->output->ne[1];
    const auto S1 = random_tokens(200, V, 11);    // the old timeline
    const auto S2 = random_tokens(200, V, 99);    // what is decoded after the truncation: different tokens, so stale state would show
    llama_context * a = make_ctx(m), * ref = make_ctx(m);
    CHECK(a && ref);
    const int m_ext = 20;
    const int points[] = { 0, 1, 3, 4, 5, 15, 16, 17, 127, 128, 129 };
    double worst = 0;
    int n_cases = 0;
    for (int p0 : points) {
        // r = how many tokens the truncation removes: 1, a few, the full rollback capacity
        for (int r : { 1, 7, (int) ROLLBACK }) {
            const int L = p0 + r;
            llama_memory_clear(llama_get_memory(a), true);
            if (p0 > 0) decode(a, S1, 0, p0, V);
            decode(a, S1, p0, r, V);
            auto * mem = mem_of(a);
            CHECK(mem->n_tokens() == (uint32_t) L);
            CHECK(mem->min_truncate_pos() <= p0);                     // within R: always allowed
            CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, p0, -1));
            CHECK(mem->n_tokens() == (uint32_t) p0);
            CHECK(llama_memory_seq_pos_max(llama_get_memory(a), 0) == p0 - 1);
            const auto got = decode(a, S2, p0, m_ext, V);
            const auto want = recompute(ref, S1, p0, S2, m_ext, V);
            const double d = rel_diff(got, want);
            worst = std::max(worst, d);
            if (!(d < STEP_TOL)) {
                fprintf(stderr, "  truncate %d -> %d then %d new tokens: rel diff %.3e\n", L, p0, m_ext, d);
            }
            CHECK(d < STEP_TOL);
            int bad = 0;
            for (int t = 0; t < m_ext; ++t) {
                bad += (std::max_element(got.begin() + t * V, got.begin() + (t + 1) * V) - got.begin() - t * V) !=
                       (std::max_element(want.begin() + t * V, want.begin() + (t + 1) * V) - want.begin() - t * V);
            }
            CHECK(bad == 0);
            n_cases++;
        }
        printf("  truncation point %3d (removing 1, 7 and %u tokens, then 20 different ones)   ok\n", p0, ROLLBACK);
    }
    printf("  %d cases, worst rel diff vs recompute %.3e (tol %.0e)\n", n_cases, worst, STEP_TOL);

    // truncate twice before extending (the high-water mark keeps counting the first, longer sequence), and a truncation to the very end is a no-op
    {
        llama_memory_clear(llama_get_memory(a), true);
        decode(a, S1, 0, 105, V);
        decode(a, S1, 105, 15, V);                                      // 120 tokens
        CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, 110, -1));
        CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, 105, -1));
        CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, 105, -1));   // nothing to do
        CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, 200, -1));   // beyond the end: nothing to do
        CHECK(mem_of(a)->n_tokens() == 105);
        expect_close("120 -> 110 -> 105, then 20 new tokens vs recompute", decode(a, S2, 105, m_ext, V), recompute(ref, S1, 105, S2, m_ext, V), STEP_TOL);
    }
    // truncate, extend past the old end, truncate again: the second timeline is S1[0, 50) + S2[50, 90), cut at 85
    {
        llama_memory_clear(llama_get_memory(a), true);
        decode(a, S1, 0, 50, V);
        decode(a, S1, 50, 10, V);                                       // 60 tokens
        CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, 50, -1));
        decode(a, S2, 50, 35, V);
        decode(a, S2, 85, 5, V);                                         // 90 tokens now, new timeline (35 + 5 so the first 85 are the oracle's ubatches)
        CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, 85, -1));
        const auto got = decode(a, S2, 85, 10, V);
        std::vector<int32_t> seq(S1.begin(), S1.begin() + 50);
        seq.insert(seq.end(), S2.begin() + 50, S2.begin() + 95);
        llama_memory_clear(llama_get_memory(ref), true);
        decode(ref, seq, 0, 50, V);
        decode(ref, seq, 50, 35, V);                                    // 50 + 35, like the truncated run's 50 + 40 cut at 85 up to the cut
        expect_close("60 -> 50, +40, -> 85, +10 vs recompute", got, decode(ref, seq, 85, 10, V), 2e-6);
    }
    llama_free(a);
    llama_free(ref);
}

static void test_truncation_beyond_rollback_is_refused(llama_model * m) {
    printf("truncation_beyond_rollback_is_refused\n");
    const int64_t V = m->output->ne[1];
    const auto S1 = random_tokens(200, V, 5);
    llama_context * a = make_ctx(m), * ref = make_ctx(m);
    const int L = 150, tail = 12;
    // the oracle: the uninterrupted sequence
    decode(ref, S1, 0, L, V);
    const auto want = decode(ref, S1, L, tail, V);

    decode(a, S1, 0, L, V);
    auto * mem = mem_of(a);
    const int64_t lo = mem->min_truncate_pos();
    printf("  150 tokens, rollback capacity %u: lowest exact truncation point %lld (high-water %u)\n", ROLLBACK, (long long) lo, mem->high_water());
    CHECK(lo == L - (int64_t) ROLLBACK);                                           // the window ring decides it (hw - R)
    const int bad_points[] = { 1, 2, 5, 16, 100, 125, (int) lo - 1 };
    for (int p0 : bad_points) {
        CHECK(!llama_memory_seq_rm(llama_get_memory(a), 0, p0, -1));       // refused ...
        CHECK(mem->n_tokens() == (uint32_t) L && !mem->poisoned());                  // ... and nothing moved
        CHECK(llama_memory_seq_pos_max(llama_get_memory(a), 0) == L - 1);
    }
    // holes and prefix removal are refused whatever the capacity
    CHECK(!llama_memory_seq_rm(llama_get_memory(a), 0, 140, 145));
    CHECK(!llama_memory_seq_rm(llama_get_memory(a), 0, 0, 10));
    CHECK(mem->n_tokens() == (uint32_t) L);
    // the old sequence continues exactly as if nothing was asked
    expect_close("after 8 refused truncations, 12 more tokens vs uninterrupted", decode(a, S1, L, tail, V), want, STEP_TOL);

    // the boundary itself: lo is allowed, lo - 1 is not (and both leave the memory consistent)
    llama_memory_clear(llama_get_memory(a), true);
    decode(a, S1, 0, (int) lo, V);                                                 // (the prefix in the oracle's ubatches, see the oracle note above)
    decode(a, S1, (int) lo, L - (int) lo, V);
    CHECK(mem->min_truncate_pos() == lo);
    CHECK(!llama_memory_seq_rm(llama_get_memory(a), 0, lo - 1, -1));
    CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, lo, -1));
    CHECK(mem->n_tokens() == (uint32_t) lo);
    const auto S2 = random_tokens(200, V, 6);
    std::vector<int32_t> seq(S1.begin(), S1.begin() + lo);
    seq.insert(seq.end(), S2.begin() + lo, S2.begin() + lo + 10);
    llama_memory_clear(llama_get_memory(ref), true);
    decode(ref, seq, 0, (int) lo, V);
    expect_close("truncated exactly to the boundary, 10 new tokens vs recompute", decode(a, S2, (int) lo, 10, V), decode(ref, seq, (int) lo, 10, V), STEP_TOL);

    // a short sequence has not overwritten anything yet: any point works while every ring still holds its whole history
    llama_memory_clear(llama_get_memory(a), true);
    decode(a, S1, 0, 30, V);                                                       // 30 < 32 (the smallest ring, ratio 4: 8 + 24)
    CHECK(mem->min_truncate_pos() == 0);
    CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, 9, -1));

    // the failure path of llama_decode removes the failed ubatch with seq_rm(pos_min, -1): a ubatch larger than the rollback capacity cannot be undone
    // (its tokens overwrote the rings), so the state is poisoned: later batches are refused until the memory is cleared
    llama_memory_clear(llama_get_memory(a), true);
    decode(a, S1, 0, 100, V);
    decode(a, S1, 100, 60, V);                                                     // one ubatch of 60 > 24 at position 100
    CHECK(!llama_memory_seq_rm(llama_get_memory(a), 0, 100, -1));          // what the failure path would do
    CHECK(mem->poisoned());
    int rc = 0;
    decode(a, S1, 160, 1, V, &rc);
    CHECK(rc != 0);
    llama_memory_clear(llama_get_memory(a), true);
    CHECK(!mem->poisoned());
    decode(a, S1, 0, 5, V);                                                        // usable again
    llama_free(a);
    llama_free(ref);
}


// Review I1: the compressor rings (ratio 4: capacity 8 + R) wrap before the window ring (window + R) does, so for window + R >= hw > rows + R the
// ring-4 terms of the truncation bound are the ones that decide. tests/.. brute force (recorded in task-10-report.md): tiny dims differs for hw 33..40,
// production for hw 73..192; the ratio-128 terms never differ (the window term is always stricter there). Both the pure bound and real decodes.
static void test_compressor_ring_decides_the_bound(llama_model * m) {
    printf("compressor_ring_decides_the_bound\n");
    const int64_t V = m->output->ne[1];
    const std::vector<uint32_t> tiny = { 0, 0, 4, 128, 4, 128 };
    struct { int hw, lo; } tiny_expect[] = { { 32, 0 }, { 33, 8 }, { 36, 8 }, { 37, 12 }, { 38, 12 }, { 40, 12 }, { 41, 17 }, { 150, 126 }, { 152, 128 }, { 153, 129 }, { 160, 136 } };
    for (auto & e : tiny_expect) CHECK(dsv4_min_truncate_pos(e.hw, 16, 24, tiny) == e.lo);
    std::vector<uint32_t> prod = { 0, 0 };
    for (int il = 2; il < 43; ++il) prod.push_back(il % 2 == 0 ? 4 : 128);
    struct { int hw, lo; } prod_expect[] = { { 72, 0 }, { 73, 8 }, { 100, 32 }, { 192, 124 }, { 193, 129 }, { 300, 236 } };
    for (auto & e : prod_expect) CHECK(dsv4_min_truncate_pos(e.hw, 128, 64, prod) == e.lo);
    printf("  pure bound: tiny hw 38 -> 12 (a window-only bound would say 0), production hw 73 -> 8 (window-only: 0)\n");

    const auto S1 = random_tokens(200, V, 51), S2 = random_tokens(200, V, 52);
    llama_context * a = make_ctx(m), * ref = make_ctx(m);
    auto * mem = mem_of(a);
    // the reviewer's case: 38 tokens, p0 = 10 is refused (the ratio-4 ring holds [6, 38) and the continuation needs position 4), 14 is exact
    {
        decode(a, S1, 0, 20, V);
        decode(a, S1, 20, 18, V);                                              // (last ubatch <= R: a refusal at its start is not the decode failure path)
        CHECK(mem->n_tokens() == 38 && mem->min_truncate_pos() == 12);
        for (int p0 : { 10, 11 }) {
            CHECK(!llama_memory_seq_rm(llama_get_memory(a), 0, p0, -1));
            CHECK(mem->n_tokens() == 38 && !mem->poisoned());
        }
        decode(ref, S1, 0, 20, V);
        decode(ref, S1, 20, 18, V);
        expect_close("hw 38: after the refusals at 10 and 11, 12 more tokens vs uninterrupted", decode(a, S1, 38, 12, V), decode(ref, S1, 38, 12, V), STEP_TOL);
    }
    // every hw of the differing zone, and a few where the ratio-128 ring (capacity 152) wraps: the lowest allowed point is exact, one below is refused
    // (hw, lowest allowed point) from the brute-force script (/tmp/mut10/brute.py mirror, recorded in the report)
    const int cases[][2] = { { 33, 8 }, { 34, 8 }, { 36, 8 }, { 37, 12 }, { 38, 12 }, { 40, 12 }, { 41, 17 }, { 152, 128 }, { 153, 129 }, { 156, 132 }, { 160, 136 } };
    for (const auto & c : cases) {
        const int hw = c[0], lo = c[1];
        llama_memory_clear(llama_get_memory(a), true);
        decode(a, S1, 0, lo, V);
        decode(a, S1, lo, hw - lo, V);
        CHECK(mem->min_truncate_pos() == lo);
        if (lo > 0) CHECK(!llama_memory_seq_rm(llama_get_memory(a), 0, lo - 1, -1));
        CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, lo, -1));
        const auto got = decode(a, S2, lo, 10, V);
        char what[96];
        snprintf(what, sizeof what, "hw %d truncated to its lowest point %d, 10 new tokens vs recompute", hw, lo);
        expect_close(what, got, recompute(ref, S1, lo, S2, 10, V), STEP_TOL);
    }
    llama_free(a);
    llama_free(ref);
}

// Review I3: a PARTIAL_ONLY snapshot is only valid next to the entries of the SAME tokens
static void test_partial_snapshot_needs_its_entries(llama_model * m) {
    printf("partial_snapshot_needs_its_entries\n");
    const int64_t V = m->output->ne[1];
    const auto S1 = random_tokens(200, V, 61), S2 = random_tokens(200, V, 62);
    llama_context * a = make_ctx(m), * ref = make_ctx(m);
    auto * mem = mem_of(a);
    auto snap = [&](llama_context * c) {
        const size_t sz = llama_state_seq_get_size_ext(c, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        std::vector<uint8_t> d(sz);
        CHECK(sz > 0 && llama_state_seq_get_data_ext(c, d.data(), sz, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == sz);
        return d;
    };
    // (1) the sequence of the review: snapshot at 100; truncate to 90 (within R) and extend to 110 with DIFFERENT tokens; restoring the snapshot must be refused
    decode(a, S1, 0, 100, V);
    const auto P100 = snap(a);
    CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, 90, -1));
    decode(a, S2, 90, 20, V);
    CHECK(mem->n_tokens() == 110);
    CHECK(llama_state_seq_set_data_ext(a, P100.data(), P100.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0);
    CHECK(mem->n_tokens() == 110);                                                 // refused before anything was touched
    // the new timeline continues exactly (nothing was disturbed)
    {
        std::vector<int32_t> seq(S1.begin(), S1.begin() + 90);
        seq.insert(seq.end(), S2.begin() + 90, S2.begin() + 110);
        decode(ref, seq, 0, 90, V);
        decode(ref, seq, 90, 20, V);
        expect_close("after the refused restore, 10 more tokens vs recompute", decode(a, S2, 110, 10, V), [&] {
            std::vector<int32_t> full = seq; full.insert(full.end(), S2.begin() + 110, S2.begin() + 120);
            return decode(ref, full, 110, 10, V); }(), STEP_TOL);
    }
    // (2) a snapshot at 80 stays valid when the sequence is cut at 90 >= 80 (no fork inside its prefix) and extended with other tokens: exact continuation
    llama_memory_clear(llama_get_memory(a), true);
    decode(a, S1, 0, 80, V);
    const auto P80 = snap(a);
    decode(a, S1, 80, 20, V);
    CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, 90, -1));
    decode(a, S2, 90, 20, V);
    CHECK(llama_state_seq_set_data_ext(a, P80.data(), P80.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == P80.size());
    CHECK(mem->n_tokens() == 80);
    {
        // the server's flow after a restore: the common prefix is 80 tokens of S1, continue with S2
        const auto got = decode(a, S2, 80, 15, V);
        std::vector<int32_t> seq(S1.begin(), S1.begin() + 80);
        seq.insert(seq.end(), S2.begin() + 80, S2.begin() + 95);
        llama_memory_clear(llama_get_memory(ref), true);
        decode(ref, seq, 0, 80, V);
        expect_close("snapshot 80 restored after a cut at 90: 15 tokens vs recompute", got, decode(ref, seq, 80, 15, V), STEP_TOL);
    }
    // (3) a cut BELOW the snapshot's length invalidates it, also without any extension
    llama_memory_clear(llama_get_memory(a), true);
    decode(a, S1, 0, 100, V);
    const auto Q = snap(a);
    CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, 95, -1));
    CHECK(llama_state_seq_set_data_ext(a, Q.data(), Q.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0);
    // (4) after clear() nothing older is valid; and a snapshot from another memory is refused
    llama_memory_clear(llama_get_memory(a), true);
    decode(a, S1, 0, 100, V);
    CHECK(llama_state_seq_set_data_ext(a, Q.data(), Q.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0);
    // (5) a cut exactly AT the snapshot's length forks at n: still valid (the boundary of the rule)
    llama_memory_clear(llama_get_memory(a), true);
    decode(a, S1, 0, 100, V);
    const auto E = snap(a);
    decode(a, S1, 100, 10, V);
    CHECK(llama_memory_seq_rm(llama_get_memory(a), 0, 100, -1));
    decode(a, S2, 100, 10, V);
    CHECK(llama_state_seq_set_data_ext(a, E.data(), E.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == E.size());
    CHECK(mem->n_tokens() == 100);
    // (6) another memory holding the very same tokens: its snapshot is not this memory's entries
    {
        llama_context * c = make_ctx(m), * d = make_ctx(m);     // two fresh memories (epoch 0 both), the same 100 tokens
        decode(c, S1, 0, 100, V);
        decode(d, S1, 0, 100, V);
        const auto C = snap(c);
        CHECK(llama_state_seq_set_data_ext(d, C.data(), C.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0);
        llama_free(d);
        llama_free(c);
    }
    llama_free(a);
    llama_free(ref);
}

static void test_save_restore_roundtrip(llama_model * m) {
    printf("save_restore_roundtrip\n");
    const int64_t V = m->output->ne[1];
    const auto S1 = random_tokens(220, V, 21);
    llama_context * a = make_ctx(m), * b = make_ctx(m);
    const int N = 140, tail = 25;

    // oracle: one context decoding everything
    decode(a, S1, 0, N, V);
    const auto snap_size = llama_state_seq_get_size_ext(a, 0, 0);
    std::vector<uint8_t> snap(snap_size);
    CHECK(snap_size > 0 && llama_state_seq_get_data_ext(a, snap.data(), snap.size(), 0, 0) == snap_size);
    const auto want = decode(a, S1, N, tail, V);

    // full snapshot into a FRESH context, then continue
    CHECK(llama_state_seq_set_data_ext(b, snap.data(), snap.size(), 0, 0) == snap_size);
    auto * mb = mem_of(b);
    CHECK(mb->n_tokens() == (uint32_t) N && mb->high_water() == (uint32_t) N);
    CHECK(llama_memory_seq_pos_max(llama_get_memory(b), 0) == N - 1);
    const auto got = decode(b, S1, N, tail, V);
    expect_close("restored into a fresh context, 25 more tokens vs original", got, want, STEP_TOL);
    printf("  full snapshot %.1f KiB at %d tokens\n", snap_size / 1024.0, N);

    // the restored memory supports the same rollback as the original (the high-water mark travels with the snapshot)
    {
        llama_context * c = make_ctx(m);
        CHECK(llama_state_seq_set_data_ext(c, snap.data(), snap.size(), 0, 0) == snap_size);
        CHECK(mem_of(c)->min_truncate_pos() == mem_of(a)->min_truncate_pos() - tail);   // a ran 25 further
        CHECK(llama_memory_seq_rm(llama_get_memory(c), 0, N - (int) ROLLBACK, -1));
        CHECK(!llama_memory_seq_rm(llama_get_memory(c), 0, N - (int) ROLLBACK - 1, -1));
        llama_free(c);
    }

    // PARTIAL_ONLY (the server's context checkpoint): rings only; the entries stay in memory. a ran to N + tail; restore the checkpoint of N into a
    {
        llama_context * c = make_ctx(m);
        decode(c, S1, 0, N, V);
        const size_t full = llama_state_seq_get_size_ext(c, 0, 0);
        const size_t psize = llama_state_seq_get_size_ext(c, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        CHECK(psize > 0 && psize < full);
        std::vector<uint8_t> part(psize);
        CHECK(llama_state_seq_get_data_ext(c, part.data(), psize, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == psize);
        printf("  PARTIAL_ONLY checkpoint %.1f KiB (full %.1f KiB)\n", psize / 1024.0, full / 1024.0);
        decode(c, S1, N, tail, V);                                                 // ran ahead: rings overwritten, entries of N .. N + tail written
        CHECK(llama_state_seq_set_data_ext(c, part.data(), psize, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == psize);
        CHECK(mem_of(c)->n_tokens() == (uint32_t) N);
        expect_close("PARTIAL_ONLY checkpoint restored in place, 25 tokens vs original", decode(c, S1, N, tail, V), want, STEP_TOL);

        // a partial checkpoint cannot be restored where the entries are missing (fresh context): refused, nothing changes
        llama_context * d = make_ctx(m);
        CHECK(llama_state_seq_set_data_ext(d, part.data(), psize, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0);
        CHECK(mem_of(d)->n_tokens() == 0);
        // a full snapshot restored with the wrong kind of flag, and the other way round
        CHECK(llama_state_seq_set_data_ext(d, snap.data(), snap.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0);
        CHECK(llama_state_seq_set_data_ext(d, part.data(), psize, 0, 0) == 0);
        CHECK(mem_of(d)->n_tokens() == 0);
        llama_free(d);
        llama_free(c);
    }

    // a corrupt snapshot (cut short) leaves a cleared memory, never a half-restored one
    {
        llama_context * c = make_ctx(m);
        decode(c, S1, 0, 40, V);
        CHECK(llama_state_seq_set_data_ext(c, snap.data(), snap.size() / 2, 0, 0) == 0);
        CHECK(mem_of(c)->n_tokens() == 0 && llama_memory_seq_pos_max(llama_get_memory(c), 0) == -1);
        std::vector<uint8_t> bad = snap;
        bad[0] ^= 0x55;                                                            // magic
        CHECK(llama_state_seq_set_data_ext(c, bad.data(), bad.size(), 0, 0) == 0);
        CHECK(llama_state_seq_set_data_ext(c, snap.data(), snap.size(), 3, 0) == 0);   // another sequence id
        // and the memory works again from scratch
        llama_memory_clear(llama_get_memory(c), true);
        decode(c, S1, 0, 10, V);
        llama_free(c);
    }
    llama_free(a);
    llama_free(b);
}

// run `fn` in a child process; true when it died of SIGABRT (the loud failure of an unsupported operation)
template <class F> static bool aborts(F fn) {
    fflush(stdout); fflush(stderr);
    const pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        setenv("GGML_NO_BACKTRACE", "1", 1);   // no gdb in the child
        if (!freopen("/dev/null", "w", stderr) || !freopen("/dev/null", "w", stdout)) _exit(3);
        fn();
        _exit(0);
    }
    int st = 0;
    CHECK(waitpid(pid, &st, 0) == pid);
    return WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT;
}

static void test_sequence_ops(llama_model * m) {
    printf("sequence_ops\n");
    const int64_t V = m->output->ne[1];
    const auto S1 = random_tokens(100, V, 31);
    llama_context * a = make_ctx(m);
    llama_memory_t mem = llama_get_memory(a);
    decode(a, S1, 0, 50, V);
    // supported
    llama_memory_seq_cp(mem, 0, 0, -1, -1);                  // onto itself: nothing to do
    llama_memory_seq_keep(mem, 0);                           // keep the only sequence
    llama_memory_seq_add(mem, 0, 0, -1, 0);                  // shift by 0
    llama_memory_seq_div(mem, 0, 0, -1, 1);                  // divide by 1
    CHECK(!llama_memory_can_shift(mem));
    CHECK(mem_of(a)->n_tokens() == 50);
    CHECK(llama_memory_seq_rm(mem, 1, 0, -1));                // a sequence that does not exist: nothing to remove
    CHECK(mem_of(a)->n_tokens() == 50);
    CHECK(llama_memory_seq_pos_min(mem, 0) == 0 && llama_memory_seq_pos_max(mem, 0) == 49);
    CHECK(llama_memory_seq_pos_min(mem, 1) == -1 && llama_memory_seq_pos_max(mem, 1) == -1);
    // refused loudly: the process aborts rather than continuing on a state that is not what the caller asked for
    CHECK(aborts([&] { llama_memory_seq_cp(mem, 0, 1, -1, -1); }));
    CHECK(aborts([&] { llama_memory_seq_add(mem, 0, 10, -1, -5); }));
    CHECK(aborts([&] { llama_memory_seq_div(mem, 0, 0, -1, 2); }));
    CHECK(mem_of(a)->n_tokens() == 50);                            // (the children aborted, the parent state is untouched)
    printf("  seq_cp 0 -> 1, seq_add shift, seq_div 2: abort (SIGABRT in a child process)\n");
    // keeping another sequence drops this one
    llama_memory_seq_keep(mem, 1);
    CHECK(mem_of(a)->n_tokens() == 0 && llama_memory_seq_pos_max(mem, 0) == -1);
    // a context of more than 32 sequences cannot be created (Task 25A: 1 .. 32 slots; the multi-sequence behaviour is tested in test-deepseek4-multiseq)
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256 * 33; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 33;
    llama_context * two = nullptr;
    try { two = llama_init_from_model(m, cp); } catch (...) { two = nullptr; }
    CHECK(two == nullptr);
    printf("  n_seq_max 33: context creation refused\n");
    llama_free(a);
}

static void test_batch_validation(llama_model * m) {
    printf("batch_validation\n");
    const int64_t V = m->output->ne[1];
    const auto S1 = random_tokens(300, V, 41);
    llama_context * a = make_ctx(m), * ref = make_ctx(m);
    decode(ref, S1, 0, 30, V);
    const auto want = decode(ref, S1, 30, 5, V);

    decode(a, S1, 0, 30, V);
    int rc = 0;
    {   // a gap: the batch starts at 35 while 30 tokens are live
        batch_in bi(S1, 35, 5, 35);
        rc = llama_decode(a, bi.b);
        CHECK(rc != 0);
    }
    {   // a rewind without seq_rm: starts at 10
        batch_in bi(S1, 10, 5, 10);
        CHECK(llama_decode(a, bi.b) != 0);
    }
    {   // another sequence id
        batch_in bi(S1, 30, 5, 30, 1);
        CHECK(llama_decode(a, bi.b) != 0);
    }
    {   // positions that are not consecutive inside the batch
        batch_in bi(S1, 30, 5, 30);
        bi.pos[2] = 40; bi.pos[3] = 41; bi.pos[4] = 42;
        CHECK(llama_decode(a, bi.b) != 0);
    }
    {   // more tokens than the context holds (30 live + 230 > 256)
        batch_in bi(S1, 30, 230, 30);
        CHECK(llama_decode(a, bi.b) != 0);
    }
    CHECK(mem_of(a)->n_tokens() == 30 || mem_of(a)->n_tokens() == 0);   // nothing half applied (a failed batch may clear, never half apply)
    if (mem_of(a)->n_tokens() == 30) {
        expect_close("after 5 rejected batches the sequence continues exactly", decode(a, S1, 30, 5, V), want, STEP_TOL);
    }
    llama_free(a);
    llama_free(ref);
}

static void test_memory_clear(llama_model * m, const fixtures & f) {
    printf("memory_clear\n");
    const int64_t V = m->output->ne[1];
    const auto tok20 = f.ints("tok20");
    const auto ref20 = f["f32.base20.logits"];
    const auto junk = random_tokens(120, V, 77);
    llama_context * a = make_ctx(m);
    llama_memory_t mem = llama_get_memory(a);
    decode(a, junk, 0, 120, V);
    llama_memory_clear(mem, true);
    CHECK(mem_of(a)->n_tokens() == 0 && mem_of(a)->high_water() == 0 && llama_memory_seq_pos_max(mem, 0) == -1 && llama_memory_seq_pos_min(mem, 0) == -1);
    expect_close("clear(true), then the 20-token prompt vs reference", decode(a, tok20, 0, 20, V), ref20, F32_TOL);
    llama_memory_clear(mem, false);                           // metadata only: the stale rows must be unreachable
    CHECK(mem_of(a)->n_tokens() == 0);
    decode(a, junk, 0, 120, V);
    llama_memory_clear(mem, false);
    expect_close("clear(false), then the 20-token prompt vs reference", decode(a, tok20, 0, 20, V), ref20, F32_TOL);
    CHECK(llama_memory_seq_rm(mem, 0, 0, -1));                // truncating to 0 is a clear
    CHECK(mem_of(a)->n_tokens() == 0 && mem_of(a)->high_water() == 0);
    decode(a, junk, 0, 120, V);
    CHECK(llama_memory_seq_rm(mem, -1, -1, -1));              // seq -1, everything
    CHECK(mem_of(a)->n_tokens() == 0);
    expect_close("seq_rm(-1, -1, -1), then the 20-token prompt vs reference", decode(a, tok20, 0, 20, V), ref20, F32_TOL);
    llama_free(a);
}

static void test_memory_bytes_match_budget(llama_model * m) {
    printf("memory_bytes_match_budget\n");
    const auto & hp = m->hparams;
    // (1) the real buffers of the tiny model == the budget arithmetic
    {
        llama_context * a = make_ctx(m);
        auto * mem = mem_of(a);
        dsv4_memory_dims d;
        d.n_layer = hp.n_layer(); d.head_dim = m->layers[0].dsv4.wkv->ne[1]; d.idx_head_dim = hp.indexer_head_dim;
        d.window = hp.dsv4_window; d.rollback = ROLLBACK; d.n_ctx = N_CTX;
        for (uint32_t il = 0; il < hp.n_layer(); ++il) d.ratio.push_back(hp.compress_ratio(il));
        const auto b = dsv4_memory_budget(d);
        printf("  tiny model: %u layers, window %u + %u, n_ctx %u: budget %zu B, tensors %zu B\n", hp.n_layer(), d.window, ROLLBACK, N_CTX, b.total(), mem->total_bytes());
        CHECK(b.total() == mem->total_bytes());
        CHECK(mem->n_layer() == hp.n_layer());
        size_t per_layer = 0;
        for (uint32_t il = 0; il < hp.n_layer(); ++il) per_layer += mem->layer_bytes(il);
        CHECK(per_layer == mem->total_bytes());
        size_t buf = 0;
        for (const auto & kv : mem->memory_breakdown()) buf += kv.second;
        CHECK(buf >= mem->total_bytes() && buf <= mem->total_bytes() + 5 * hp.n_layer() * 64);    // allocator padding only
        // ring capacities: window + R slots, rows + R slots
        for (uint32_t il = 0; il < hp.n_layer(); ++il) {
            const auto & st = mem->layer_states()[il];
            CHECK(st.win_kv->ne[1] == (int64_t) (hp.dsv4_window + ROLLBACK));
            if (hp.compress_ratio(il) == 4) CHECK(st.comp.ring->ne[1] == 8 + (int64_t) ROLLBACK && st.idx.ring->ne[1] == 8 + (int64_t) ROLLBACK);
            if (hp.compress_ratio(il) == 128) CHECK(st.comp.ring->ne[1] == 128 + (int64_t) ROLLBACK && !st.idx.ring);
        }
        llama_free(a);
    }
    // (2) production dims: 43 layers = 2 ratio-0 + 21 ratio-4 + 20 ratio-128 (layers 0, 1: ratio 0; then 4 on even, 128 on odd), head 512, index head 128, window 128
    dsv4_memory_dims p;
    p.n_layer = 43; p.head_dim = 512; p.idx_head_dim = 128; p.window = 128; p.rollback = 64;
    for (int il = 0; il < 43; ++il) p.ratio.push_back(il < 2 ? 0 : (il % 2 == 0 ? 4 : 128));
    int n0 = 0, n4 = 0, n128 = 0;
    for (auto r : p.ratio) { n0 += r == 0; n4 += r == 4; n128 += r == 128; }
    CHECK(n0 == 2 && n4 == 21 && n128 == 20);
    const double KiB = 1024.0, GiB = 1024.0 * 1024 * 1024;
    // independent arithmetic (not the function under test)
    const size_t win_ring   = (size_t) (128 + 64) * 512 * 4;                     // per layer, all 43
    const size_t r4_ring    = (size_t) (8 + 64) * (2 * 2 * 512) * 4;             // ratio-4 Compressor: [2 * coff * 512, 8 + R]
    const size_t r4_idx     = (size_t) (8 + 64) * (2 * 2 * 128) * 4;
    const size_t r128_ring  = (size_t) (128 + 64) * (2 * 1 * 512) * 4;
    CHECK(win_ring == 393216 && r4_ring == 589824 && r4_idx == 147456 && r128_ring == 786432);
    const size_t fixed = 43 * win_ring + 21 * (r4_ring + r4_idx) + 20 * r128_ring;
    printf("  production (43 layers: 2 ratio-0, 21 ratio-4, 20 ratio-128; KV head 512 F32, index head 128, window 128, R = 64)\n");
    printf("    per layer ring bytes:  window %.0f KiB (all 43) | ratio-4 compressor %.0f KiB + indexer %.0f KiB | ratio-128 compressor %.0f KiB\n",
           win_ring / KiB, r4_ring / KiB, r4_idx / KiB, r128_ring / KiB);
    printf("    per token entry bytes: ratio-4 compressor 512 B + indexer 128 B (x21) | ratio-128 compressor 16 B (x20)  => %d B / token\n", 21 * (512 + 128) + 20 * 16);
    CHECK(21 * (512 + 128) + 20 * 16 == 13760);
    printf("    fixed (rings): %.2f MiB\n", fixed / KiB / KiB);
    for (int64_t n_ctx : { (int64_t) 262144, (int64_t) 1048576 }) {
        p.n_ctx = n_ctx;
        const auto b = dsv4_memory_budget(p);
        // entry arrays: (n_ctx / ratio + 1) columns (the extra one is the scratch column)
        const size_t entries = 21 * ((size_t) (n_ctx / 4 + 1) * 512 * 4 + (size_t) (n_ctx / 4 + 1) * 128 * 4) + 20 * (size_t) (n_ctx / 128 + 1) * 512 * 4;
        CHECK(b.total() == fixed + entries);
        CHECK(b.window_ring == 43 * win_ring && b.comp_ring == 21 * r4_ring + 20 * r128_ring && b.idx_ring == 21 * r4_idx);
        printf("    n_ctx %8lld: total %.3f GiB (rings %.3f MiB + entries %.3f GiB)\n", (long long) n_ctx, b.total() / GiB, fixed / KiB / KiB, entries / GiB);
    }
    p.n_ctx = 262144;
    CHECK(std::fabs(dsv4_memory_budget(p).total() / GiB - 3.40) < 0.01);
    p.n_ctx = 1048576;
    CHECK(std::fabs(dsv4_memory_budget(p).total() / GiB - 13.48) < 0.01);
    // the lowest exact truncation point is hw - R at production size (window ring decides; the compressor rings need the same or less)
    std::vector<uint32_t> ratios(p.ratio.begin(), p.ratio.end());
    CHECK(dsv4_min_truncate_pos(100000, 128, 64, ratios) == 100000 - 64);
    CHECK(dsv4_min_truncate_pos(100, 128, 64, ratios) <= 100);
}

static void test_no_memory_for_stage_layers(const std::string & dir) {
    printf("no_memory_for_stage_layers\n");
    const std::string path = dir + "/dsv4-tiny-mtp.gguf";
    if (!std::ifstream(path).good()) {
        printf("  SKIP (no %s)\n", path.c_str());
        return;
    }
    llama_model * mm = load(path);
    CHECK(mm->hparams.dsv4_n_mtp > 0 && mm->layers.size() > mm->hparams.n_layer());
    llama_context * a = make_ctx(mm);
    CHECK(mem_of(a)->n_layer() == mm->hparams.n_layer());
    printf("  %zu blocks in the model (%u stage), memory holds %u layers\n", mm->layers.size(), mm->hparams.dsv4_n_mtp, mem_of(a)->n_layer());
    llama_free(a);
    llama_model_free(mm);
}

static bool want(const char * name) {
    const char * only = getenv("DSV4_TEST_ONLY");
    return !only || !*only || strstr(name, only) != nullptr;
}

int main() {
    const char * dir = getenv("DSV4_TEST_GGUF");
    if (!dir || !*dir) {
        printf("test-deepseek4-memory: SKIP (DSV4_TEST_GGUF not set)\n");
        return 0;
    }
    // Task 15: these tests compare with the plain reference / a bounded flip distribution measured on the PLAIN graph (LLAMA_DSV4_FUSED=0 is the Task 13 graph). The fusions change
    // the float rounding of the CPU kernels by an ulp, which flips a near-tie router decision of this random-weight model on one token or stream (one token of the 20 jumps 1e-7 -> 1.5e-3
    // in test-deepseek4-model-graph, fusion_model_equivalence; one stream of 32 reaches a 0.45 gap here), so the fused graph is tested there (every fusion alone at float noise, all of
    // them within the flip bound, bit-identical on the Vulkan device and on the 3-node cluster) and these keep their historical numerics. A caller's explicit value wins.
    setenv("LLAMA_DSV4_FUSED", "0", 0);
    g_threads = std::max(1, (int) std::min(8u, std::thread::hardware_concurrency()));
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    const fixtures f = load_fixtures(dir);
    llama_model * m = load(std::string(dir) + "/dsv4-tiny-f32.gguf");
    CHECK(m->hparams.dsv4_window == 16);

    // the two tests that compare with the plain reference (sims off) run with the kill switch; every other test runs with the default, the simulations ON
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    if (want("decode_matches_reference")) test_decode_matches_reference(m, f);
    if (want("memory_clear")) test_memory_clear(m, f);
    unsetenv("LLAMA_DSV4_ACT_SIM");
    if (want("decode_matches_reference_with_sims")) test_decode_matches_reference_with_sims(m, f);
    if (want("truncate_then_extend_equals_recompute")) test_truncate_then_extend_equals_recompute(m);
    if (want("truncation_beyond_rollback_is_refused")) test_truncation_beyond_rollback_is_refused(m);
    if (want("compressor_ring_decides_the_bound")) test_compressor_ring_decides_the_bound(m);
    if (want("partial_snapshot_needs_its_entries")) test_partial_snapshot_needs_its_entries(m);
    if (want("save_restore_roundtrip")) test_save_restore_roundtrip(m);
    if (want("sequence_ops")) test_sequence_ops(m);
    if (want("batch_validation")) test_batch_validation(m);
    if (want("memory_bytes_match_budget")) test_memory_bytes_match_budget(m);
    if (want("no_memory_for_stage_layers")) test_no_memory_for_stage_layers(dir);

    llama_model_free(m);
    llama_backend_free();
    printf("test-deepseek4-memory: PASS\n");
    return 0;
}
