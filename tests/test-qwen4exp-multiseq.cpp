// qwen4exp (Qwen3.8-Flash-Next) with SEVERAL SEQUENCES in one context (server slots, --parallel N): every sequence of a batched run must give
// the logits that the same tokens give when they run alone (a fresh one-sequence context), on a single process and through the real
// tensor-parallel lockstep path (rank 0 = the hub driving the public API like the server, ranks 1 and 2 = tp_worker_run, loopback TCP).
// Needs QWEN4EXP_TP_TEST_DIR (make_fixtures.py DIR --geometry tp: the 3-rank-splittable tiny model); prints SKIP without it.
//
// Per-sequence state of this arch: the KV cells (attention keys / values, the raw QSA indexer key behind them, the token id for the n-gram
// hash) in ONE KV stream per sequence (kv_unified = false, forced by the context), the GDN conv + delta-rule state and the PLE dilated-conv
// history in the sequence's recurrent row.
//
//   memory      the KV holds n_ctx / n_seq_max cells per stream (not n_ctx per stream), and kv_unified = true is turned off
//   lengths     N = 1, 3, 8, 20 sequences of different lengths prefilled in ONE batch, then 8 decode steps of one token per sequence
//   descending  the server's real failing batch: a decode token of seq 3 ahead of seq 2's 9-token prompt (slot ids in any order)
//   finish together  prompt chunks of different lengths finishing in one batch next to decode tokens
//   long        the server's shape: 4 slots, prompts 70 / 9 / 33 / 100 tokens up to 220 positions, -b 64 prompt chunks mixed with decode tokens in
//               random order; bound = 2 x the solo run's own re-chunking floor (1.0e-4 at 220 positions)
//   interleave  8 sequences, a random schedule: per step a random subset, each with a chunk of 1..9 tokens (prefill chunks and decode
//               tokens of different sequences in one batch, non-consecutive sequence ids, tokens interleaved in the batch); sequence 2 is
//               removed (seq_rm) mid-way and re-added with other tokens
//   checkpoint  a context checkpoint (PARTIAL_ONLY) of one sequence while the others run; that sequence advances, then is restored
//               (recurrent rows + attention cut) and continues with other tokens; the others are untouched
//   copy        seq_cp of a whole sequence into an empty one (the server's n_cmpl > 1 children), then both continue differently
//   slot file   single process only (refused under TP): the full sequence state saved and loaded into a different sequence id
// Every scenario runs twice: logits for every token, and (the server's pattern) only for the last token of each prompt and every decode token.
// QWEN4EXP_MS_SERVER_LIKE=1 uses flash attention + f16 KV (the server defaults; INFO only: their rounding exceeds the 1e-4 bound).
//
// RED halves (ctest runs them with the hook set; the test then REQUIRES a gap > 100 x the tolerance): LLAMA_Q4X_TEST_MS_RED =
//   1  the GDN delta-rule state of the first sequence of a ubatch is used for every sequence (shared GDN state)
//   2  the QSA block map of the first stream of a ubatch is used for every stream (the selection mask of another sequence)
//   3  the n-gram hash reads the predecessors from another sequence (another sequence's tokens)
//   4  the PLE dilated-conv history of the first sequence is used for every sequence (state bleed)
#include "llama.h"
#include "ggml.h"

#include "../src/llama-context.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-model.h"
#include "../src/llama-tp-cmd.h"
#include "../src/llama-tp-ops.h"
#include "../src/llama-tp.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); fflush(stderr); _exit(1); } } while (0)
#define CHECKF(cond, ...) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d): ", #cond, __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); fflush(stderr); _exit(1); } } while (0)

// batched vs alone on the same engine: only the fp32 summation order of differently shaped matmuls (and chunked vs one-token GDN) differs.
// Measured worst gaps are printed; a state bleed or a wrong mask moves the logits by O(0.1..1).
static double       TOL     = 1e-4;   // QWEN4EXP_MS_TOL overrides it (the Vulkan / flash-attention runs round differently)
static double       TOL_REF = 2e-3;   // the fixture prompt vs the float64 reference (test-qwen4exp-model's bound)
static int          N_PER_SEQ = 256;  // cells per sequence (n_ctx_seq); QWEN4EXP_MS_NPERSEQ overrides it
static int          g_ngl = 0;        // QWEN4EXP_MS_NGL: layers offloaded to the (lavapipe) Vulkan device
static int g_nt = 2;
static int g_fail = 0;
static int g_red  = 0;
static double g_worst = 0.0;          // the worst gap of the scenarios of this run (the RED runs need it above 100 x TOL)

static void quiet_log(ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }
static void expect(bool ok, const char * what) {
    printf("  %-112s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
}

static bool g_server_like = false;   // QWEN4EXP_MS_SERVER_LIKE=1: flash attention + f16 KV cache (the server's defaults) instead of the exact f32 context
static llama_context_params make_cp(uint32_t n_seq) {
    llama_context_params cp = llama_context_default_params();
    cp.n_seq_max = n_seq;
    cp.n_ctx = N_PER_SEQ * n_seq; cp.n_batch = 512; cp.n_ubatch = 64;
    cp.n_threads = g_nt; cp.n_threads_batch = g_nt;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (g_server_like) {
        // what the server runs by default: flash attention, f16 KV cache
        cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    cp.kv_unified = false;
    return cp;
}

// ---- token streams -----------------------------------------------------------------------------------------------------------------------
// stream 0 starts with the fixture prompt (so one sequence is anchored to the float64 reference); the others are pseudo-random with an EOS
// (token 0, the tiny model's eos) now and then so the n-gram hash reset is exercised per sequence
static std::vector<int32_t> g_fixture;
static std::vector<int32_t> make_tokens(int key, int len) {
    std::vector<int32_t> t;
    std::mt19937 rng(1000 + key);
    if (key == 0) t = g_fixture;
    while ((int) t.size() < len) t.push_back(rng() % 11 == 0 ? 0 : (int32_t) (1 + rng() % 511));
    t.resize(len);
    return t;
}

// ---- the batched driver --------------------------------------------------------------------------------------------------------------------
struct seq_run {
    std::vector<int32_t> toks;   // the sequence's tokens (position = index)
    int                  done = 0;
    std::vector<float>   logits; // [done][V] (positions without an output row are NaN)
};

// logits requested only for the last token of every chunk (what the server does: the final prompt token and every decode token), not for every token;
// 0 = every token, 1 = last token of each chunk
static int g_out_mode = 0;
static const float NO_OUTPUT = -1.2345e30f;   // a finite sentinel: a real NaN where an output was requested still counts as an infinite error

// fin = this chunk ends the sequence's prompt or is a decode token: the server requests an output only there (a mid-prompt chunk has NO output rows)
struct chunk { int seq; int n; bool fin = true; };

// one llama_decode with the chunks (in the given order, or the tokens of all chunks interleaved one by one); logits for every token, or
// (g_out_mode 1, and not for the solo reference) for the last token of each chunk only
static void step(llama_context * ctx, std::map<int, seq_run> & S, const std::vector<chunk> & chunks, int64_t V, bool interleave, bool force_all = false) {
    struct item { int seq; int idx; };
    std::vector<item> order;
    if (!interleave) {
        for (const auto & c : chunks) for (int j = 0; j < c.n; ++j) order.push_back({ c.seq, S[c.seq].done + j });
    } else {
        for (int j = 0; ; ++j) {
            bool any = false;
            for (const auto & c : chunks) if (j < c.n) { order.push_back({ c.seq, S[c.seq].done + j }); any = true; }
            if (!any) break;
        }
    }
    const int n = (int) order.size();
    std::vector<llama_token> tok(n);
    std::vector<llama_pos> pos(n);
    std::vector<int32_t> n_seq(n, 1);
    std::vector<llama_seq_id> sid(n);
    std::vector<llama_seq_id *> sptr(n);
    std::vector<int8_t> lg(n, 1);
    std::map<int, int> last;   // sequence -> the position of its chunk's last token with an output (-1: the chunk has none)
    for (const auto & c : chunks) last[c.seq] = c.fin ? S[c.seq].done + c.n - 1 : -1;
    for (int i = 0; i < n; ++i) {
        const auto & r = S[order[i].seq];
        CHECK(order[i].idx < (int) r.toks.size());
        tok[i] = r.toks[order[i].idx]; pos[i] = order[i].idx; sid[i] = order[i].seq; sptr[i] = &sid[i];
        lg[i] = (force_all || g_out_mode == 0 || order[i].idx == last[order[i].seq]) ? 1 : 0;
    }
    llama_batch b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), sptr.data(), lg.data() };
    const int rc = llama_decode(ctx, b);
    CHECKF(rc == 0, "decode of %d tokens in %zu chunks returned %d", n, chunks.size(), rc);
    // logits in token order per sequence (each chunk's tokens are in position order within the batch); a token without an output row is NaN
    for (int i = 0; i < n; ++i) {
        auto & r = S[order[i].seq];
        CHECK((int64_t) r.logits.size() == (int64_t) order[i].idx * V);
        if (lg[i]) {
            const float * p = llama_get_logits_ith(ctx, i);
            CHECK(p);
            r.logits.insert(r.logits.end(), p, p + V);
        } else {
            r.logits.insert(r.logits.end(), (size_t) V, NO_OUTPUT);
        }
    }
    for (const auto & c : chunks) S[c.seq].done += c.n;
}

// ---- the solo reference: a fresh one-sequence context on the single-process model ---------------------------------------------------------
static llama_model * g_single = nullptr;
static std::map<std::vector<int32_t>, std::vector<float>> g_solo_cache;
static const std::vector<float> & solo(const std::vector<int32_t> & toks, int64_t V) {
    auto it = g_solo_cache.find(toks);
    if (it != g_solo_cache.end()) return it->second;
    llama_context * ctx = llama_init_from_model(g_single, make_cp(1));
    CHECK(ctx);
    std::map<int, seq_run> S;
    S[0].toks = toks;
    for (int first = 0; first < (int) toks.size(); first += 7) step(ctx, S, { { 0, std::min<int>(7, (int) toks.size() - first) } }, V, false, true);
    llama_free(ctx);
    return g_solo_cache[toks] = S[0].logits;
}

// the engine's own floor: the same tokens ALONE in chunks of `chunk` vs the solo reference (chunks of 7). Only the fp32 order differs (chunked vs
// one-token delta rule, matmul shapes), so a batched run cannot be held to less than this
static double solo_floor(const std::vector<int32_t> & toks, int64_t V, int chunk) {
    llama_context * ctx = llama_init_from_model(g_single, make_cp(1));
    CHECK(ctx);
    std::map<int, seq_run> S;
    S[0].toks = toks;
    for (int first = 0; first < (int) toks.size(); first += chunk) step(ctx, S, { { 0, std::min<int>(chunk, (int) toks.size() - first) } }, V, false, true);
    llama_free(ctx);
    const auto & ref = solo(toks, V);
    double m = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, (double) std::fabs(S[0].logits[i] - ref[i]));
    return m;
}

static double max_abs(const float * a, const float * b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] == NO_OUTPUT) continue;   // no output row was requested for this token
        m = std::max(m, std::isfinite(a[i]) && std::isfinite(b[i]) ? (double) std::fabs(a[i] - b[i]) : (double) INFINITY);
    }
    return m;
}

// every sequence of S vs its solo run (logits of positions [from, done) of the sequence; a restored / copied sequence compares from the
// point where it was put back); returns the worst gap
static double compare_all(const std::map<int, seq_run> & S, int64_t V, const std::map<int, int> & from = {}) {
    double worst = 0.0;
    for (const auto & [s, r] : S) {
        const auto & ref = solo(std::vector<int32_t>(r.toks.begin(), r.toks.begin() + r.done), V);
        const int f = from.count(s) ? from.at(s) : 0;
        CHECK((int64_t) r.logits.size() == (int64_t) r.done * V && (int64_t) ref.size() == (int64_t) r.done * V);
        worst = std::max(worst, max_abs(r.logits.data() + (size_t) f * V, ref.data() + (size_t) f * V, (size_t) (r.done - f) * V));
    }
    return worst;
}

static void report(const char * engine, const char * what, double gap, double tol = TOL) {
    g_worst = std::max(g_worst, gap);
    char line[320];
    if (g_red) {
        snprintf(line, sizeof(line), "%s %s: batched vs alone max|d| %.2e (RED run: recorded)", engine, what, gap);
        printf("  %s\n", line);
        return;
    }
    snprintf(line, sizeof(line), "%s %s: batched vs alone max|d| %.2e", engine, what, gap);
    expect(gap < tol, line);
}

// ---- scenarios ---------------------------------------------------------------------------------------------------------------------------------
static void scen_lengths(const char * engine, llama_context * ctx, int N, int64_t V) {
    llama_memory_clear(llama_get_memory(ctx), true);
    std::map<int, seq_run> S;
    std::vector<chunk> pre;
    for (int s = 0; s < N; ++s) {
        const int L = s == 0 ? 40 : 3 + (s * 7) % 37;
        S[s].toks = make_tokens(s, L + 8);
        pre.push_back({ s, L });
    }
    step(ctx, S, pre, V, false);
    for (int d = 0; d < 8; ++d) {
        std::vector<chunk> dec;
        for (int s = 0; s < N; ++s) dec.push_back({ s, 1 });
        step(ctx, S, dec, V, false);
    }
    char what[96];
    snprintf(what, sizeof(what), "lengths, N=%2d (one prefill batch of %d tokens + 8 decode steps)", N, [&] { int t = 0; for (auto & c : pre) t += c.n; return t; }());
    report(engine, what, compare_all(S, V));
}

// the server's shape: 4 slots, prompts of 70 / 9 / 33 / 100 tokens, each then generating up to ~230 positions (QSA blocks, masks and the n-gram
// history over long sequences next to short ones), prompts cut into chunks of at most 64 tokens (-b 64) that share a batch with the decode tokens
static void scen_long(const char * engine, llama_context * ctx, int64_t V) {
    llama_memory_clear(llama_get_memory(ctx), true);
    const int plen[4] = { 70, 9, 33, 100 }, total[4] = { 220, 69, 153, 190 };
    std::map<int, seq_run> S;
    for (int s = 0; s < 4; ++s) S[s].toks = make_tokens(500 + s, total[s]);
    std::mt19937 rng(11);
    for (int it = 0; it < 400; ++it) {
        std::vector<chunk> ch;
        int budget = 64;
        for (int s = 0; s < 4; ++s) {
            auto & r = S[s];
            if (r.done >= total[s]) continue;
            if (r.done >= plen[s]) { ch.push_back({ s, 1 }); budget--; }   // a decode token
        }
        for (int s = 0; s < 4 && budget > 0; ++s) {
            auto & r = S[s];
            if (r.done < plen[s]) {                                         // a prompt chunk
                const int n = std::min(plen[s] - r.done, budget);
                ch.push_back({ s, n, r.done + n == plen[s] }); budget -= n;
            }
        }
        if (ch.empty()) break;
        // the server hands out slots in any order (the first request of a fresh server got slot 3): chunks in a random order, ids descending
        // as often as ascending
        std::shuffle(ch.begin(), ch.end(), rng);
        step(ctx, S, ch, V, false);
    }
    for (int s = 0; s < 4; ++s) CHECK(S[s].done == total[s]);
    // up to 220 positions the solo run itself moves by ~1e-4 when only its chunking changes: the bound is 2 x that floor (at least TOL)
    double floor = 0.0;
    for (int s = 0; s < 4; ++s) for (int c : { 1, 64 }) floor = std::max(floor, solo_floor(S[s].toks, V, c));
    char what[200];
    snprintf(what, sizeof(what), "long: 4 slots (prompts 70/9/33/100, up to 220 positions), -b 64 chunks + decode tokens (alone re-chunked: %.2e)", floor);
    report(engine, what, compare_all(S, V), std::max(TOL, 2 * floor));
}

// What the server sends when a second request arrives while the first one generates (batch 424 of a real server log, the failing case): a decode
// token of seq 3 FIRST, then the 9-token prompt of seq 2, i.e. DESCENDING sequence ids with the decode token's sequence the higher one (the server hands
// out slots in any order: the first request of a fresh server runs on slot 3). Outputs only on the decode token and on the last prompt token.
static void scen_descending(const char * engine, llama_context * ctx, int64_t V) {
    llama_memory_clear(llama_get_memory(ctx), true);
    std::map<int, seq_run> S;
    S[3].toks = make_tokens(604, 80);
    S[2].toks = make_tokens(605, 30);
    step(ctx, S, { { 3, 64, false } }, V, false);        // the first 64 prompt tokens: no output rows at all
    step(ctx, S, { { 3, 6 } }, V, false);                // the last 6 prompt tokens
    step(ctx, S, { { 3, 1 }, { 2, 9 } }, V, false);      // seq 3's first decode token, THEN seq 2's whole prompt
    for (int k = 0; k < 5; ++k) step(ctx, S, { { 3, 1 }, { 2, 1 } }, V, false);
    report(engine, "descending ids: seq 3's decode token ahead of seq 2's 9-token prompt in one batch, then decode", compare_all(S, V));
}

// two prompts that FINISH in the same batch with different chunk lengths and an output only on each chunk's last token (what the server sends when
// a 9-token prompt arrives while a 70-token prompt is on its last 6 tokens): equal split puts the shorter chunk's output in a later ubatch than the
// longer one's, so the output rows come out in a different order than the batch order
static void scen_finish_together(const char * engine, llama_context * ctx, int64_t V) {
    llama_memory_clear(llama_get_memory(ctx), true);
    std::map<int, seq_run> S;
    S[3].toks = make_tokens(600, 90);
    S[2].toks = make_tokens(601, 40);
    S[1].toks = make_tokens(602, 40);
    S[0].toks = make_tokens(603, 40);
    step(ctx, S, { { 3, 64, false } }, V, false);
    step(ctx, S, { { 2, 9 }, { 3, 6 } }, V, false);                 // ids ascending: 2 (9 tokens), 3 (6 tokens)
    for (int k = 0; k < 6; ++k) step(ctx, S, { { 2, 1 }, { 3, 1 } }, V, false);
    step(ctx, S, { { 3, 1 }, { 2, 1 }, { 1, 5 }, { 0, 11 } }, V, false);   // ids descending, a short and a long chunk finishing together
    step(ctx, S, { { 3, 1 }, { 2, 1 }, { 1, 9 }, { 0, 2 } }, V, false);
    report(engine, "finish together: 9- and 6-token prompt chunks in one batch (outputs on the last token of each), then decode", compare_all(S, V));
}

static void scen_interleave(const char * engine, llama_context * ctx, int64_t V) {
    llama_memory_clear(llama_get_memory(ctx), true);
    const int N = 8;
    std::map<int, seq_run> S;
    for (int s = 0; s < N; ++s) S[s].toks = make_tokens(100 + s, 60);
    std::mt19937 rng(7);
    const int sizes[] = { 1, 1, 1, 2, 5, 9 };
    bool readded = false;
    std::map<int, int> from;
    for (int it = 0; it < 200; ++it) {
        if (it == 4 && !readded) {
            // remove sequence 2 entirely (a slot that finished) and give the slot a new prompt
            CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 2, -1, -1));
            S[2] = seq_run{};
            S[2].toks = make_tokens(900, 50);
            readded = true;
        }
        std::vector<chunk> ch;
        for (int s = 0; s < N; ++s) {
            if (S[s].done >= (int) S[s].toks.size() || rng() % 3 == 0) continue;
            ch.push_back({ s, std::min<int>(sizes[rng() % 6], (int) S[s].toks.size() - S[s].done) });
        }
        if (ch.empty()) {
            bool left = false;
            for (auto & [s, r] : S) left = left || r.done < (int) r.toks.size();
            if (!left) break;
            continue;
        }
        step(ctx, S, ch, V, it % 2 == 1);
    }
    for (auto & [s, r] : S) CHECK(r.done == (int) r.toks.size());
    report(engine, "interleave, 8 sequences, random prefill/decode mix, seq 2 removed + re-added", compare_all(S, V, from));
}

static void scen_checkpoint(const char * engine, llama_context * ctx, int64_t V) {
    llama_memory_clear(llama_get_memory(ctx), true);
    const int N = 3, CKP = 23;
    std::map<int, seq_run> S;
    for (int s = 0; s < N; ++s) S[s].toks = make_tokens(200 + s, 45);
    // all three to position CKP (sequence 1 in two chunks)
    step(ctx, S, { { 0, CKP }, { 1, 10 }, { 2, CKP } }, V, false);
    step(ctx, S, { { 1, CKP - 10 } }, V, false);
    const llama_state_seq_flags CK = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    const size_t n = llama_state_seq_get_size_ext(ctx, 1, CK);
    CHECK(n > 0);
    std::vector<uint8_t> blob(n);
    CHECK(llama_state_seq_get_data_ext(ctx, blob.data(), n, 1, CK) == n);
    // everyone advances 9 tokens (sequence 1 too: its live state moves past the checkpoint)
    step(ctx, S, { { 0, 9 }, { 1, 9 }, { 2, 9 } }, V, true);
    // restore sequence 1 at CKP: the recurrent rows back, the attention cache cut; then other tokens than before
    CHECK(llama_state_seq_set_data_ext(ctx, blob.data(), blob.size(), 1, CK) == blob.size());
    CHECK(llama_memory_seq_rm_attn_only(llama_get_memory(ctx), 1, CKP, -1));
    {
        auto & r = S[1];
        auto alt = make_tokens(777, 45);
        r.toks.resize(CKP);
        r.toks.insert(r.toks.end(), alt.begin() + CKP, alt.end());
        r.done = CKP;
        r.logits.resize((size_t) CKP * V);
    }
    for (int k = 0; k < 4; ++k) step(ctx, S, { { 0, 2 }, { 1, 3 }, { 2, 1 } }, V, false);
    report(engine, "checkpoint of seq 1 at 23 while 0 and 2 run, advance, restore, other continuation", compare_all(S, V));
}

static void scen_copy(const char * engine, llama_context * ctx, int64_t V) {
    llama_memory_clear(llama_get_memory(ctx), true);
    std::map<int, seq_run> S;
    S[0].toks = make_tokens(300, 30);
    S[1].toks = make_tokens(301, 20);
    step(ctx, S, { { 0, 30 }, { 1, 20 } }, V, false);
    // the server's copy_state_to (n_cmpl > 1): clear the child, copy the parent
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 3, -1, -1));
    const bool ok = llama_memory_seq_cp_prefix(llama_get_memory(ctx), 0, 3, 30);
    char what[160];
    snprintf(what, sizeof(what), "%s copy: seq_cp_prefix of a whole sequence into an empty one is accepted", engine);
    expect(ok, what);
    if (!ok) return;
    S[3] = S[0];
    S[0].toks.resize(30); { auto a = make_tokens(302, 40); S[0].toks.insert(S[0].toks.end(), a.begin() + 30, a.end()); }
    S[3].toks.resize(30); { auto a = make_tokens(303, 40); S[3].toks.insert(S[3].toks.end(), a.begin() + 30, a.end()); }
    S[1].toks.resize(20); { auto a = make_tokens(304, 30); S[1].toks.insert(S[1].toks.end(), a.begin() + 20, a.end()); }
    for (int k = 0; k < 10; ++k) step(ctx, S, { { 0, 1 }, { 1, 1 }, { 3, 1 } }, V, false);
    report(engine, "copy, seq 0 (30 tokens) copied into empty seq 3, both continue differently, seq 1 untouched", compare_all(S, V));
    // a prefix shorter than the sequence cannot be represented by the recurrent state: refused, nothing changed
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 2, -1, -1));
    const bool part = llama_memory_seq_cp_prefix(llama_get_memory(ctx), 0, 2, 12);
    snprintf(what, sizeof(what), "%s copy: a partial prefix (12 of 40) is refused (the recurrent state is the tail state only)", engine);
    expect(!part && llama_memory_seq_pos_max(llama_get_memory(ctx), 2) == -1, what);
}

// What the server does to a slot between two requests (hybrid memory, several slots): seq_rm of that sequence ONLY, never a clear of the buffers
// (llama_memory_clear(mem, true) zeroes them; the scenarios above call it once at their start and then never dirty a cell). The recurrent cell a
// finished sequence leaves is full of its GDN / PLE state; a new sequence that takes the cell next must start from ZERO (the graph zeroes it: rs_z), and
// its KV cells must not see the old ones. Four sequences of 120 tokens run to the end and are removed in a scrambled order; four NEW ones (other
// tokens, ids reversed against the cells they land in) are then started with the server's pattern (a prompt chunk next to decode tokens) and
// compared with their solo runs: any stale state moves the logits by O(0.1..1).
static void scen_stale(const char * engine, llama_context * ctx, int64_t V) {
    llama_memory_clear(llama_get_memory(ctx), true);
    std::map<int, seq_run> S;
    for (int s = 0; s < 4; ++s) S[s].toks = make_tokens(1100 + s, 120);
    step(ctx, S, { { 0, 64 }, { 1, 64 }, { 2, 64 }, { 3, 64 } }, V, false);
    step(ctx, S, { { 0, 56 }, { 1, 56 }, { 2, 56 }, { 3, 56 } }, V, false);
    for (int s : { 2, 0, 3, 1 }) CHECK(llama_memory_seq_rm(llama_get_memory(ctx), s, -1, -1));
    S.clear();
    for (int s = 0; s < 4; ++s) S[s].toks = make_tokens(1200 + s, 48);
    step(ctx, S, { { 1, 30 } }, V, false);                              // the first request
    step(ctx, S, { { 1, 1 }, { 3, 20 } }, V, false);                    // a second one arrives while it decodes
    step(ctx, S, { { 1, 1 }, { 3, 1 }, { 0, 25 } }, V, false);          // a third
    step(ctx, S, { { 0, 1 }, { 1, 1 }, { 2, 17 }, { 3, 1 } }, V, false);
    for (int k = 0; k < 12; ++k) step(ctx, S, { { 0, 1 }, { 1, 1 }, { 2, 1 }, { 3, 1 } }, V, false);
    report(engine, "stale: 4 sequences run to 120 tokens and are seq_rm'ed (no buffer clear), 4 new ones take their cells (server pattern)", compare_all(S, V));
}

static void scen_slot_file(llama_context * ctx, int64_t V) {
    llama_memory_clear(llama_get_memory(ctx), true);
    std::map<int, seq_run> S;
    S[1].toks = make_tokens(400, 40);
    S[0].toks = make_tokens(401, 40);
    step(ctx, S, { { 0, 17 }, { 1, 26 } }, V, false);
    std::vector<uint8_t> st(llama_state_seq_get_size(ctx, 1));
    CHECK(llama_state_seq_get_data(ctx, st.data(), st.size(), 1) == st.size());
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1));
    CHECK(llama_state_seq_set_data(ctx, st.data(), st.size(), 4) > 0);
    S[4] = S[1];
    S.erase(1);
    for (int k = 0; k < 7; ++k) step(ctx, S, { { 0, 2 }, { 4, 2 } }, V, false);
    report("single", "slot save of seq 1 (26 tokens) restored into seq 4, continued next to seq 0", compare_all(S, V));
}

// ---- the lockstep rig (as test-qwen4exp-tp-lockstep) ---------------------------------------------------------------------------------------------
struct lrig {
    std::unique_ptr<tp_comm> hub;
    tp_model_config          cfg0;
    llama_model *       model = nullptr;
    llama_context *     ctx   = nullptr;
    std::thread              wth[2];
    std::atomic<int>         wstate[2] = { 0, 0 };
    std::string              werr[2];
    tp_worker_hooks          hooks[2];
};
static bool lrig_up(lrig & g, const std::string & path, const llama_context_params & cp, std::string * err) {
    const std::vector<double> shares = { 1, 1, 1 };
    uint16_t port = 0;
    int fd = tp_listen(0, &port);
    CHECK(fd >= 0);
    for (int r = 1; r <= 2; ++r) {
        g.wth[r - 1] = std::thread([&g, r, port, shares]() {
            tp_config c;
            c.rank = r; c.n_ranks = 3; c.shares = shares; c.build_hash = "q4x-ms"; c.connect_timeout_ms = 30000; c.wire_f32 = true;
            c.peers = { "127.0.0.1:" + std::to_string(port) };
            std::unique_ptr<tp_comm> comm = tp_comm::create(c);
            if (!comm) { g.werr[r - 1] = "comm create failed"; g.wstate[r - 1] = 2; return; }
            comm->set_timeout_ms(60000);
            comm->set_spin_us(200);
            tp_worker_config wc;
            wc.mparams = llama_model_default_params();
            wc.mparams.load_mode = LLAMA_LOAD_MODE_NONE; wc.mparams.n_gpu_layers = g_ngl;
            wc.n_threads = g_nt; wc.n_threads_batch = g_nt;
            std::string e;
            const bool ok = tp_worker_run(*comm, wc, &g.hooks[r - 1], &e);
            g.werr[r - 1] = e;
            g.wstate[r - 1] = ok ? 1 : 2;
        });
    }
    tp_config c;
    c.rank = 0; c.n_ranks = 3; c.shares = shares; c.build_hash = "q4x-ms"; c.connect_timeout_ms = 30000; c.wire_f32 = true; c.listen_fd = fd;
    g.hub = tp_comm::create(c);
    CHECK(g.hub);
    g.hub->set_timeout_ms(60000);
    g.hub->set_spin_us(200);
    std::string e;
    if (!tp_hub_send_bringup(*g.hub, path, cp, &e)) { if (err) *err = e; return false; }
    g.cfg0.comm = g.hub.get(); g.cfg0.rank = 0; g.cfg0.n_ranks = 3; g.cfg0.shares = shares; g.cfg0.stream_to_workers = true;
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = g_ngl; mp.tp = &g.cfg0;
    g.model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(g.model);
    g.ctx = llama_init_from_model(g.model, cp);
    CHECK(g.ctx);
    if (!tp_hub_finish_bringup(*g.hub, g.model, 600000, &e, 3000)) { if (err) *err = e; return false; }
    return true;
}
static void lrig_down(lrig & g) {
    if (g.model) tp_cmd_shutdown(g.model);
    for (int i = 0; i < 2; ++i) if (g.wth[i].joinable()) g.wth[i].join();
    if (g.ctx) llama_free(g.ctx);
    if (g.model) llama_model_free(g.model);
    g.ctx = nullptr; g.model = nullptr;
    g.hub.reset();
}

// QWEN4EXP_MS_SCEN = a comma list of scenario names (lengths3 lengths8 lengths20 descending finish long interleave checkpoint copy slotfile) restricts the run
// (the lavapipe runs are slow); unset = all
static bool want(const char * name) {
    const char * e = getenv("QWEN4EXP_MS_SCEN");
    if (!e || !*e) return true;
    const std::string l = std::string(",") + e + ",";
    return l.find(std::string(",") + name + ",") != std::string::npos;
}

static void run_all(const char * engine, llama_context * ctx, int n_seq_max, int64_t V, bool single) {
    for (int mode : { 0, 1 }) {
        if (mode == 1 && getenv("QWEN4EXP_MS_ONE_MODE")) break;
        g_out_mode = mode;
        char eng[64];
        snprintf(eng, sizeof(eng), "%s%s", engine, mode ? " [last-token outputs]" : "");
        for (int N : { 1, 3, 8, 20 }) {
            char nm[16];
            snprintf(nm, sizeof(nm), "lengths%d", N);
            if (N <= n_seq_max && want(nm)) scen_lengths(eng, ctx, N, V);
        }
        if (want("descending")) scen_descending(eng, ctx, V);
        if (want("finish")) scen_finish_together(eng, ctx, V);
        if (want("long")) scen_long(eng, ctx, V);
        if (want("interleave")) scen_interleave(eng, ctx, V);
        if (want("checkpoint")) scen_checkpoint(eng, ctx, V);
        if (want("copy")) scen_copy(eng, ctx, V);
        if (want("stale")) scen_stale(eng, ctx, V);
        if (single && want("slotfile")) scen_slot_file(ctx, V);
    }
    g_out_mode = 0;
}

int main() {
    const char * dir_c = getenv("QWEN4EXP_TP_TEST_DIR");
    if (!dir_c || !*dir_c) {
        printf("test-qwen4exp-multiseq: SKIP (QWEN4EXP_TP_TEST_DIR not set; run tests/qwen4exp/make_fixtures.py DIR --geometry tp)\n");
        return 0;
    }
    if (const char * e = getenv("LLAMA_Q4X_TEST_MS_RED")) g_red = atoi(e);
    const bool skip_tp = getenv("QWEN4EXP_MS_SKIP_TP") != nullptr;
    g_server_like = getenv("QWEN4EXP_MS_SERVER_LIKE") != nullptr;
    if (const char * e = getenv("QWEN4EXP_MS_TOL")) TOL = atof(e);
    if (const char * e = getenv("QWEN4EXP_MS_NPERSEQ")) N_PER_SEQ = atoi(e);
    if (const char * e = getenv("QWEN4EXP_MS_NGL")) g_ngl = atoi(e);
    if (g_ngl > 0) TOL_REF = std::max(TOL_REF, TOL);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    const std::string dir = dir_c;
    std::ifstream js(dir + "/fixtures.json");
    CHECK(js.good());
    const nlohmann::json fx = nlohmann::json::parse(js);
    g_fixture = fx["tokens"].get<std::vector<int32_t>>();
    const auto ref = fx["logits"].get<std::vector<std::vector<double>>>();
    const int64_t V = fx["n_vocab"].get<int64_t>();
    // QWEN4EXP_MS_GGUF: another GGUF of the fixture directory (a quantized one); the float64-reference anchor then only holds to its quantization error
    const std::string path = dir + "/" + (getenv("QWEN4EXP_MS_GGUF") ? getenv("QWEN4EXP_MS_GGUF") : "qwen4exp-tiny-f32.gguf");
    printf("test-qwen4exp-multiseq%s\n", g_red ? (" (RED " + std::to_string(g_red) + ")").c_str() : "");

    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = g_ngl;
    g_single = llama_model_load_from_file(path.c_str(), mp);
    CHECK(g_single);
    // the 40-layer Qwen4 fixtures (expert FF 512): batched vs alone moves by 1.2e-4 .. 2.8e-4 in float32 (80 residual updates), so 5e-4, 20 x below the 1e-2 floor of the RED runs
    if (g_single->hparams.n_layer() >= 40 && !getenv("QWEN4EXP_MS_TOL")) TOL = 5e-4;

    const int NMAX = 20;
    // ---- memory layout
    if (!g_red) {
        printf("memory:\n");
        llama_context_params cp = make_cp(NMAX);
        llama_context * c = llama_init_from_model(g_single, cp);
        CHECK(c);
        auto * hyb = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(c));
        CHECK(hyb);
        char what[200];
        snprintf(what, sizeof(what), "%d sequences x %d positions: %u KV cells per stream (n_ctx / n_seq_max), %u recurrent rows", NMAX, N_PER_SEQ,
                 hyb->get_mem_attn()->get_size(), hyb->get_mem_recr()->size);
        expect(hyb->get_mem_attn()->get_size() == (uint32_t) N_PER_SEQ && hyb->get_mem_recr()->size == (uint32_t) NMAX, what);
        llama_free(c);
        cp.kv_unified = true;
        c = llama_init_from_model(g_single, cp);
        CHECK(c);
        snprintf(what, sizeof(what), "kv_unified = true with %d sequences is turned off (QSA block maps and n-gram history are per stream)", NMAX);
        expect(!c->get_cparams().kv_unified, what);
        llama_free(c);
    }

    // diagnostic: QWEN4EXP_MS_DUMP_CHUNKS=DIR (QWEN4EXP_MS_DUMP_LEN tokens, default 220): the same tokens alone in chunks of 1 / 7 / 64, logits of every
    // position written to DIR/chunk<c>.f32 ([L][V] float32), for comparing a device against the CPU (tests/qwen4exp/chunk_cmp.py)
    if (const char * dd = getenv("QWEN4EXP_MS_DUMP_CHUNKS")) {
        const int L = getenv("QWEN4EXP_MS_DUMP_LEN") ? atoi(getenv("QWEN4EXP_MS_DUMP_LEN")) : 220;
        const auto toks = make_tokens(500, L);
        for (int c : { 1, 7, 64 }) {
            llama_context * ctx = llama_init_from_model(g_single, make_cp(1));
            CHECK(ctx);
            std::map<int, seq_run> S;
            S[0].toks = toks;
            for (int first = 0; first < L; first += c) step(ctx, S, { { 0, std::min<int>(c, L - first) } }, V, false, true);
            llama_free(ctx);
            const std::string fn = std::string(dd) + "/chunk" + std::to_string(c) + ".f32";
            std::ofstream f(fn, std::ios::binary);
            f.write((const char *) S[0].logits.data(), S[0].logits.size() * sizeof(float));
            printf("wrote %s\n", fn.c_str());
        }
        llama_model_free(g_single);
        return 0;
    }

    // ---- the solo reference is anchored to the float64 reference
    {
        const auto & s = solo(g_fixture, V);
        double d = 0.0;
        for (size_t t = 0; t < g_fixture.size(); ++t) for (int64_t v = 0; v < V; ++v) d = std::max(d, std::fabs((double) s[t * V + v] - ref[t][v]));
        char what[160];
        snprintf(what, sizeof(what), "solo run of the fixture prompt vs the float64 reference: max|d| %.2e", d);
        expect(d < TOL_REF, what);
    }

    // ---- single process
    const bool skip_single = getenv("QWEN4EXP_MS_SKIP_SINGLE") != nullptr;
    if (!skip_single) printf("single process (n_seq_max %d):\n", NMAX);
    if (!skip_single) {
        llama_context * c = llama_init_from_model(g_single, make_cp(NMAX));
        CHECK(c);
        run_all("single", c, NMAX, V, true);
        llama_free(c);
    }

    // the server's own shape: 4 slots
    if (!skip_single) {
        llama_context * c = llama_init_from_model(g_single, make_cp(4));
        CHECK(c);
        for (int mode : { 0, 1 }) { g_out_mode = mode; scen_long(mode ? "single n_seq_max=4 [last-token outputs]" : "single n_seq_max=4", c, V); }
        g_out_mode = 0;
        llama_free(c);
    }

    // ---- tensor parallelism through the lockstep command layer
    if (!skip_tp) {
        printf("tensor parallelism, 3 loopback ranks (hub + 2 tp_worker_run), shares 1,1,1, n_seq_max %d:\n", NMAX);
        lrig g;
        std::string err;
        CHECKF(lrig_up(g, path, make_cp(NMAX), &err), "bring-up failed: %s", err.c_str());
        CHECK(tp_hub_ping(g.model) == 0);
        run_all("tp    ", g.ctx, NMAX, V, false);
        CHECK(tp_hub_ping(g.model) == 0);
        lrig_down(g);
        for (int i = 0; i < 2; ++i) CHECKF(g.wstate[i] != 2, "worker %d failed: %s", i + 1, g.werr[i].c_str());
    }

    llama_model_free(g_single);
    if (g_red) {
        char what[160];
        snprintf(what, sizeof(what), "RED %d: the worst batched-vs-alone gap %.2e must exceed %.0e", g_red, g_worst, 100 * TOL);
        expect(g_worst > 100 * TOL, what);
    }
    printf("test-qwen4exp-multiseq: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
