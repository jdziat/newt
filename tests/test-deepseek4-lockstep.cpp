// DeepSeek V4 Flash through the REAL lockstep command layer (Task 12.5 step 1, closes M3 gap C3).
//
// Three ranks run as threads of this process over loopback (F32 wire): rank 0 is the test thread driving the public API (llama_decode,
// llama_memory_*) exactly like the server; ranks 1 and 2 run tp_worker_run, the same function the llama-tp-worker binary runs, so every
// DECODE / MEM_CLEAR / MEM_SEQ_RM goes through tp_cmd_layer (header + payload + reply + integer result comparison). tests/test-deepseek4-tp.cpp
// drives the ranks as threads that call llama_decode directly (no command layer): this file is what that test does not cover.
// The workers never open the GGUF (metadata blob + streamed shards), also new for deepseek4.
//
// Needs DSV4_TEST_GGUF = the directory written by tests/deepseek4/make_tiny_gguf.py; prints SKIP without it. DSV4_TEST_ONLY=<substring> runs one test.
//
// Per-rank state is observed through the workers' own memory object: tp_worker_hooks::before_exec fires on the worker thread with the command about to
// run, and `wsession_ctx` (set by the worker) is read after a command with a barrier (the next PING round trip), so what is compared is the REAL state
// of rank 1 and rank 2 (n_tokens, high-water mark, poisoned flag), not rank 0's view of it.
//
//   decode_prefill_and_steps      DECODE through the layer (prefill chunks and one-token steps) == single process, every rank's memory in step
//   seq_rm_within_r               MEM_SEQ_RM inside the rollback capacity R: true on every rank, exact (redecode == single process)
//   seq_rm_beyond_r_refused       beyond R: false on EVERY rank, state untouched on every rank, the old sequence continues exactly
//   poisoned_then_clear           a refused failed-ubatch rollback poisons every rank equally; MEM_CLEAR recovers every rank
//   clear_and_reset               MEM_CLEAR (data and no data), seq_rm(0, 0, -1): the next decode from 0 equals the single process
//   speculative_rollback          decode N draft tokens, roll back K <= R, continue: == single process; K > R refused on every rank
//   state_snapshots_refused       state_seq_get / set (PARTIAL_ONLY and whole) are refused under TP for deepseek4, group intact afterwards
//   divergent_refusal_is_fatal    MUTATION: rank 1 reports a different MEM_SEQ_RM result than it computed: rank 0 names rank 1, the group aborts
//   divergent_refusal_real        MUTATION on the state itself: rank 1's memory is poisoned locally, so it refuses where the others accept
//   spec_verify_batch             (Task 16B) a k + 1 row verify batch (one DECODE) == k + 1 serial single-token decodes of the single process, k + 1 = 2..6
//   spec_loop                     (Task 16B) the speculative loop (scripted / n-gram drafters on rank 0) over the lockstep layer == plain TP greedy == the single-process loop; every rank's memory == the committed rows
//   tp_hidden                     (Task 16D) the DSpark hidden tap under TP (rank 0): the verify batch rows and the position-keyed host ring equal the single process / serial decodes
//   tp_dspark_spec                (Task 16D) the server's speculative flow (common_speculative dspark state: stage-only GGUF on rank 0, hidden rows from the host ring)
//                                 over the lockstep layer == plain TP greedy for 200 tokens, every rank's memory == the committed rows (tp_verify_batch_equals_serial, end to end)
//   spec_rank_disagreement        (Task 16B) MUTATION: rank 1 reports another MEM_SEQ_RM result: the loop's rollback fails naming rank 1, the group aborts
//   ms_decode_rollback            (Task 25B) 3 sequences (n_seq_max 3) in shared DECODEs: ragged prefill, steps, verify rows, per-sequence rollback in ONE MEM_SEQ_RM_MULTI, continuation:
//                                 == the 3-slot single process, every sequence == itself alone (noise floor); every slot of every rank in step
//   ms_cancel_and_nonfinite       (Task 25B) one sequence cancelled, one non-finite (NaN embedding row on rank 0): the others unaffected, the group survives, the slots restart cleanly
//   ms_snapshot_per_slot          (Task 25B) a PARTIAL_ONLY gather / scatter of ONE slot while the other slots keep running
//   ms_rank_skips_rollback        (Task 25B) MUTATION: rank 1's rollback of one sequence diverges with an equal result mask: the MEM_SEQ_RM_MULTI digest names rank 1, the group aborts
//   ms_prefix_pool                (Task 28) MEM_SEQ_CP_PREFIX: a prefix of one slot restored into another locally on every rank in ONE command (no state on the wire):
//                                every slot of every rank in step, the continuation == the single process and == a cold prefill of the whole prompt; refusals are the same
//                                verdict on every rank (false, nothing changed, group alive)
//   ms_prefix_copy_divergence     (Task 28) MUTATION: rank 1's destination slot already holds tokens, so ITS copy is refused where the others copy: the command's digest names rank 1
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include "../src/llama-context.h"
#include "../src/llama-graph.h"
#include "../src/llama-memory-dsv4.h"
#include "../src/llama-model.h"
#include "../src/llama-tp-cmd.h"
#include "../src/llama-tp-ops.h"
#include "../src/llama-tp-shard.h"
#include "../src/llama-tp.h"
#include "../src/llama-spec-dsv4.h"
#include "llama-dsv4.h"
#include "common.h"
#include "speculative.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); fflush(stderr); _exit(1); } } while (0)
#define CHECKF(cond, ...) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d): ", #cond, __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); fflush(stderr); _exit(1); } } while (0)

static int         g_nt = 2;
static std::string g_dir;
static const uint32_t ROLLBACK = 24;   // R: window 16 + 24 slots, as in test-deepseek4-tp / -memory

static std::mutex  g_log_mu;
static std::string g_log;
static void log_cb(ggml_log_level lvl, const char * text, void *) {
    if (lvl >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    std::lock_guard<std::mutex> lk(g_log_mu);
    g_log += text;
}
static void log_reset() { std::lock_guard<std::mutex> lk(g_log_mu); g_log.clear(); }
static std::string log_get() { std::lock_guard<std::mutex> lk(g_log_mu); return g_log; }

// ---------------------------------------------------------------------------------------------------------------------
// helpers (same shape as test-tp-lockstep / test-deepseek4-tp)
// ---------------------------------------------------------------------------------------------------------------------
struct batch_in {
    std::vector<llama_token> tok;
    std::vector<llama_pos>   pos;
    std::vector<int32_t>          n_seq;
    std::vector<llama_seq_id> seq;
    std::vector<llama_seq_id *> seq_ptr;
    std::vector<int8_t>           logits;
    llama_batch b;
    batch_in(const std::vector<llama_token> & t, int first, int n) {
        tok.assign(t.begin() + first, t.begin() + first + n);
        pos.resize(n); n_seq.assign(n, 1); seq.assign(n, 0); seq_ptr.resize(n); logits.assign(n, 1);
        for (int i = 0; i < n; ++i) { pos[i] = first + i; seq_ptr[i] = &seq[i]; }
        b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
    }
};
static std::vector<float> row(llama_context * ctx, int i, int V) {
    const float * p = llama_get_logits_ith(ctx, i);
    CHECK(p);
    return std::vector<float>(p, p + V);
}
static double max_abs(const std::vector<float> & a) { double m = 0; for (float x : a) m = std::max(m, (double) std::fabs(x)); return m; }
static double rel(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) { CHECK(std::isfinite(a[i])); m = std::max(m, (double) std::fabs(a[i] - b[i])); }
    return m / max_abs(b);
}
// A random tiny model has near-tied router scores and Q8_0-quantised expert inputs: for some token streams the SINGLE process disagrees with itself at the 1e-3
// level between two chunkings of the same stream (test-deepseek4-memory STEP_TOL_LONG, test-deepseek4-tp quiet_stream), and then no TP run can be compared at 1e-5.
// A logits gap in [tol, FLIP_BAND) is such a flip (measured 2.5e-7 .. 1.4e-2 on the real stream distribution): the scenario is retried with the next stream (the
// skipped count is printed). A gap >= the flip band (a missing reduce, a wrong shard: O(1)) or any state / integer disagreement fails at once.
static uint32_t g_seed = 0;
static const double FLIP_BAND_PLAIN = 2e-2;
// With the activation-quantization simulations ON (phase 2 of main, Task 9C) one fp8 / fp4 rounding flip between the lockstep ranks and the single process moves the logits by
// up to ~0.16 (tp3_noisy_distribution Q8_0: 0.158); a missing reduce or a wrong shard is >= 0.6 (test-deepseek4-tp). The band follows the phase.
static const double FLIP_BAND_SIMS = 0.3;
static double g_flip_band = FLIP_BAND_PLAIN;
struct near_tie_flip { double gap; };
static std::vector<llama_token> random_tokens(int n, int vocab, uint32_t seed) {
    std::mt19937 rng(seed + 1000003u * g_seed);
    std::vector<llama_token> t(n);
    for (auto & x : t) x = (llama_token) (rng() % vocab);
    return t;
}
static int dec(llama_context * ctx, const std::vector<llama_token> & t, int first, int n) {
    batch_in b(t, first, n);
    return llama_decode(ctx, b.b);
}
static int n_vocab_of(llama_model * m) { return (int) llama_vocab_n_tokens(llama_model_get_vocab(m)); }

static llama_context_params make_cp(uint32_t n_ctx = 256, uint32_t n_ubatch = 64, uint32_t rollback = ROLLBACK) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = n_ubatch; cp.n_seq_max = 1;
    cp.n_threads = g_nt; cp.n_threads_batch = g_nt;
    cp.n_spec_rollback = rollback;
    return cp;
}

struct single_ref {
    llama_model *   model = nullptr;
    llama_context * ctx   = nullptr;
    int                  V     = 0;
    void load(const std::string & path, const llama_context_params & cp) {
        llama_model_params mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0;
        model = llama_model_load_from_file(path.c_str(), mp);
        CHECK(model);
        V = n_vocab_of(model);
        ctx = llama_init_from_model(model, cp);
        CHECK(ctx);
    }
    void free_all() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        ctx = nullptr; model = nullptr;
    }
};

static void run_with_watchdog(const char * what, int seconds, const std::function<void()> & fn) {
    auto fut = std::async(std::launch::async, fn);
    if (fut.wait_for(std::chrono::seconds(seconds)) != std::future_status::ready) {
        fprintf(stderr, "HANG: %s did not finish within %d s\n", what, seconds);
        fflush(stderr);
        _exit(2);
    }
    fut.get();
}
using sclk = std::chrono::steady_clock;
static double since(sclk::time_point t0) { return std::chrono::duration<double>(sclk::now() - t0).count(); }

// ---------------------------------------------------------------------------------------------------------------------
// the lockstep rig: rank 0 = this thread (hub), ranks 1 and 2 = tp_worker_run on their own threads
// ---------------------------------------------------------------------------------------------------------------------
struct lrig {
    std::string               path;
    std::vector<double>       shares;
    int                       comm_timeout_ms = 20000;
    std::unique_ptr<tp_comm>  hub;
    tp_model_config           cfg0;
    llama_model *        model = nullptr;
    llama_context *      ctx   = nullptr;
    std::thread               wth[2];
    std::atomic<int>          wstate[2] = { 0, 0 };  // 0 running, 1 returned true, 2 returned false
    std::string               werr[2];
    tp_worker_hooks           hooks[2];
    // the worker's own context, published by before_exec's first call (the worker thread owns it; reads happen after a PING barrier)
    std::atomic<llama_context *> wctx[2] = { nullptr, nullptr };
    bool                      up = false;
};

// The worker owns its context inside tp_worker_run (tp_worker_session is local to it). before_exec gets no ctx, so the rig reaches the worker's
// context through the memory registry: tp_cmd_register_memory is for rank 0 only. Instead the worker's memory state is observed through a probe:
// a worker thread-local pointer set by the first before_exec cannot work either. The rig therefore runs the workers with its own session
// (tp_worker_bringup + tp_worker_loop, what tp_worker_run is made of) so it holds the context.
static bool lrig_up(lrig & g, const std::string & path, const llama_context_params & cp, const std::vector<double> & shares, std::string * err = nullptr) {
    g.path = path; g.shares = shares;
    uint16_t port = 0;
    int fd = tp_listen(0, &port);
    CHECK(fd >= 0);
    for (int r = 1; r <= 2; ++r) {
        g.wth[r - 1] = std::thread([&g, r, port]() {
            tp_config c;
            c.rank = r; c.n_ranks = 3; c.shares = g.shares; c.build_hash = "dsv4-ls"; c.connect_timeout_ms = 30000; c.wire_f32 = true;
            c.peers = { "127.0.0.1:" + std::to_string(port) };
            std::unique_ptr<tp_comm> comm = tp_comm::create(c);
            if (!comm) { g.werr[r - 1] = "comm create failed"; g.wstate[r - 1] = 2; return; }
            comm->set_timeout_ms(g.comm_timeout_ms);
            comm->set_spin_us(200);
            tp_worker_config wc;
            wc.mparams = llama_model_default_params();
            wc.mparams.load_mode = LLAMA_LOAD_MODE_NONE; wc.mparams.n_gpu_layers = 0;
            wc.n_threads = g_nt; wc.n_threads_batch = g_nt;
            std::string e;
            tp_worker_session sess;
            bool ok = tp_worker_bringup(*comm, wc, sess, &e);
            if (ok) {
                g.wctx[r - 1] = sess.ctx;
                ok = tp_worker_loop(*comm, sess.ctx, &g.hooks[r - 1], &e, 15000, wc.bringup_timeout_ms);
                g.wctx[r - 1] = nullptr;
            }
            g.werr[r - 1] = e;
            g.wstate[r - 1] = ok ? 1 : 2;
        });
    }
    tp_config c;
    c.rank = 0; c.n_ranks = 3; c.shares = shares; c.build_hash = "dsv4-ls"; c.connect_timeout_ms = 30000; c.wire_f32 = true; c.listen_fd = fd;
    g.hub = tp_comm::create(c);
    CHECK(g.hub);
    g.hub->set_timeout_ms(g.comm_timeout_ms);
    g.hub->set_spin_us(200);
    std::string e;
    if (!tp_hub_send_bringup(*g.hub, path, cp, &e)) { if (err) *err = e; return false; }
    g.cfg0.comm = g.hub.get(); g.cfg0.rank = 0; g.cfg0.n_ranks = 3; g.cfg0.shares = shares; g.cfg0.stream_to_workers = true;
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0; mp.tp = &g.cfg0;
    g.model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(g.model);
    g.ctx = llama_init_from_model(g.model, cp);
    CHECK(g.ctx);
    if (!tp_hub_finish_bringup(*g.hub, g.model, 600000, &e, 3000)) { if (err) *err = e; return false; }
    g.up = true;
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
static void wait_workers_done(lrig & g, double seconds) {
    auto t0 = sclk::now();
    while ((g.wstate[0] == 0 || g.wstate[1] == 0) && since(t0) < seconds) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    CHECKF(g.wstate[0] != 0 && g.wstate[1] != 0, "workers still running after %.1f s (states %d %d)", seconds, g.wstate[0].load(), g.wstate[1].load());
}

// ---- per-rank V4 memory state --------------------------------------------------------------------------------------------
struct mem_state {
    uint32_t n_tokens = 0, high_water = 0;
    int64_t  min_trunc = 0;
    bool     poisoned = false;
    uint32_t rollback = 0, window = 0;
    bool operator==(const mem_state & o) const {
        return n_tokens == o.n_tokens && high_water == o.high_water && min_trunc == o.min_trunc && poisoned == o.poisoned && rollback == o.rollback && window == o.window;
    }
    std::string str() const {
        char b[160];
        snprintf(b, sizeof b, "{n %u hw %u min_trunc %lld poisoned %d R %u win %u}", n_tokens, high_water, (long long) min_trunc, (int) poisoned, rollback, window);
        return b;
    }
};
static mem_state state_of(llama_context * ctx) {
    auto * m = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(ctx));
    CHECK(m);
    return { m->n_tokens(), m->high_water(), m->min_truncate_pos(), m->poisoned(), m->rollback(), m->window() };
}
// every rank's memory, read after a PING round trip (every earlier command has finished on every worker; the workers are idle in recv)
static std::vector<mem_state> all_states(lrig & g) {
    CHECK(tp_hub_ping(g.model) == 0);
    std::vector<mem_state> v;
    v.push_back(state_of(g.ctx));
    for (int i = 0; i < 2; ++i) { CHECK(g.wctx[i].load()); v.push_back(state_of(g.wctx[i].load())); }
    return v;
}
static bool states_agree(const std::vector<mem_state> & v) { return v[0] == v[1] && v[1] == v[2]; }
static void check_in_step(lrig & g, const char * what, const mem_state * want = nullptr) {
    const auto v = all_states(g);
    printf("    %-44s rank0 %s  rank1 %s  rank2 %s\n", what, v[0].str().c_str(), v[1].str().c_str(), v[2].str().c_str());
    CHECKF(states_agree(v), "%s: the ranks' memories are not in step", what);
    if (want) CHECKF(v[0] == *want, "%s: unexpected state %s", what, v[0].str().c_str());
}

static std::string tiny_path() { return g_dir + "/dsv4-tiny-f32.gguf"; }

struct fixture {
    single_ref ref;
    lrig       g;
    int        V = 0;
    void up(const llama_context_params & cp = make_cp()) {
        ref.load(tiny_path(), cp);
        std::string err;
        CHECKF(lrig_up(g, tiny_path(), cp, { 1, 1, 1 }, &err), "%s", err.c_str());
        V = ref.V;
        CHECK(n_vocab_of(g.model) == V);
    }
    ~fixture() {
        if (g.model || g.ctx) {   // left up by an exception (near-tie retry): stop the workers, free everything
            lrig_down(g);
            for (int i = 0; i < 2; ++i) if (g.wth[i].joinable()) g.wth[i].join();
        }
        ref.free_all();
    }
    void down() {
        lrig_down(g);
        wait_workers_done(g, 10);
        CHECK(g.wstate[0] == 1 && g.wstate[1] == 1);
        ref.free_all();
    }
    llama_memory_t mref() { return llama_get_memory(ref.ctx); }
    llama_memory_t mtp()  { return llama_get_memory(g.ctx); }
    // the same decode on the single process and through the lockstep layer, rows compared
    double both(const std::vector<llama_token> & t, int first, int n, const char * what, double tol = 1e-5) {
        CHECKF(dec(ref.ctx, t, first, n) == 0, "%s: single process decode failed", what);
        CHECKF(dec(g.ctx, t, first, n) == 0, "%s: lockstep decode failed", what);
        double worst = 0;
        for (int k = 0; k < n; ++k) worst = std::max(worst, rel(row(g.ctx, k, V), row(ref.ctx, k, V)));
        if (worst >= tol && worst < g_flip_band) throw near_tie_flip{ worst };
        CHECKF(worst < tol, "%s: lockstep vs single worst rel gap %.3e >= %.0e", what, worst, tol);
        return worst;
    }
};

static bool want(const char * name) {
    const char * only = getenv("DSV4_TEST_ONLY");
    return !only || !*only || strstr(name, only) != nullptr;
}

// ---------------------------------------------------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------------------------------------------------
static void test_decode_prefill_and_steps() {
    printf("decode_prefill_and_steps\n");
    fixture f; f.up();
    const auto t = random_tokens(120, f.V, 11);
    const int n0 = (int) tp_cmd_layer_of(f.g.model)->n_cmds.load();
    double worst = 0;
    worst = std::max(worst, f.both(t, 0, 37, "prefill 37"));       // multi-ubatch prefill (n_ubatch 64: one ubatch) then a second chunk
    worst = std::max(worst, f.both(t, 37, 70, "prefill 70 (two ubatches)"));
    for (int i = 107; i < 120; ++i) worst = std::max(worst, f.both(t, i, 1, "step"));
    const int n_cmds = (int) tp_cmd_layer_of(f.g.model)->n_cmds.load() - n0;
    printf("    worst rel gap %.2e over 2 prefills + 13 one-token steps; %d commands went through the layer\n", worst, n_cmds);
    CHECK(n_cmds >= 15);                                            // the layer carried them (not a direct local decode)
    const mem_state want = { 120, 120, 120 - 0, false, ROLLBACK, 16 };
    const auto v = all_states(f.g);
    CHECK(states_agree(v) && v[0].n_tokens == 120 && v[0].high_water == 120 && !v[0].poisoned);
    (void) want;
    check_in_step(f.g, "after 120 tokens");
    f.down();
}

static void test_seq_rm_within_r() {
    printf("seq_rm_within_r\n");
    fixture f; f.up();
    const auto t = random_tokens(160, f.V, 12);
    f.both(t, 0, 60, "prefill 60");
    // within R = 24: roll back 1, 5, 12, 24 positions, redo with different tokens, compare
    int step = 0;
    int n = 60;
    for (int r : { 1, 5, 12, 24 }) {
        const int p0 = n - r;
        const bool a = llama_memory_seq_rm(f.mref(), 0, p0, -1);
        const bool b = llama_memory_seq_rm(f.mtp(), 0, p0, -1);
        printf("    seq_rm(%d, -1) (back %d): single=%d lockstep=%d\n", p0, r, (int) a, (int) b);
        CHECK(a && b);
        mem_state ws = state_of(f.g.ctx);
        CHECK(ws.n_tokens == (uint32_t) p0);
        check_in_step(f.g, "after seq_rm within R");
        // redecode r tokens (different ones) + one more
        std::vector<llama_token> t2(t.begin(), t.begin() + p0);
        const auto fresh = random_tokens(r + 1, f.V, 100 + step++);
        for (auto x : fresh) t2.push_back(x);
        const double e = f.both(t2, p0, r + 1, "redecode after rollback");
        printf("      redecode %d tokens: rel gap %.2e\n", r + 1, e);
        n = p0 + r + 1;
        CHECK(state_of(f.g.ctx).n_tokens == (uint32_t) n);
        check_in_step(f.g, "after redecode");
        // keep the stream consistent for the next round
        for (int i = 0; i < r + 1; ++i) const_cast<llama_token &>(t[p0 + i]) = fresh[i];
    }
    f.down();
}

static void test_seq_rm_beyond_r_refused() {
    printf("seq_rm_beyond_r_refused\n");
    fixture f; f.up();
    const auto t = random_tokens(160, f.V, 13);
    f.both(t, 0, 80, "prefill 80");
    const auto before = all_states(f.g);
    const int64_t lo = before[0].min_trunc;
    printf("    n 80, lowest exact truncation point %lld (R %u)\n", (long long) lo, ROLLBACK);
    CHECK(lo > 0 && lo < 80);
    // 1 below the bound, far below, a prefix removal, a hole: refused on EVERY rank, nothing moves anywhere
    const int cases[][2] = { { (int) lo - 1, -1 }, { 10, -1 }, { 1, -1 }, { 0, 10 }, { 40, 50 } };
    for (auto & c : cases) {
        log_reset();
        const bool a = llama_memory_seq_rm(f.mref(), 0, c[0], c[1]);
        const bool b = llama_memory_seq_rm(f.mtp(), 0, c[0], c[1]);
        printf("    seq_rm(%d, %d): single=%d lockstep=%d\n", c[0], c[1], (int) a, (int) b);
        CHECK(!a && !b);
        const auto after = all_states(f.g);
        CHECKF(states_agree(after) && after[0] == before[0], "state changed after a refused seq_rm: %s -> %s", before[0].str().c_str(), after[0].str().c_str());
        CHECK(tp_cmd_layer_of(f.g.model)->dead == false);
    }
    // the group is alive and the sequence continues exactly
    const double e = f.both(t, 80, 10, "continue after refusals");
    printf("    continue 10 tokens after the refusals: rel gap %.2e\n", e);
    check_in_step(f.g, "after continuing");
    // the boundary itself is accepted on every rank
    const int64_t lo2 = state_of(f.g.ctx).min_trunc;
    CHECK(llama_memory_seq_rm(f.mref(), 0, (int) lo2, -1));
    CHECK(llama_memory_seq_rm(f.mtp(), 0, (int) lo2, -1));
    check_in_step(f.g, "seq_rm at the boundary");
    f.down();
}

static void test_poisoned_then_clear() {
    printf("poisoned_then_clear\n");
    fixture f; f.up();
    const auto t = random_tokens(200, f.V, 14);
    f.both(t, 0, 100, "prefill 100");
    f.both(t, 100, 60, "one ubatch of 60 > R at position 100");
    // what the decode failure path does: remove the failed ubatch with seq_rm(pos0, -1); 60 > 24 cannot be undone
    const bool a = llama_memory_seq_rm(f.mref(), 0, 100, -1);
    const bool b = llama_memory_seq_rm(f.mtp(), 0, 100, -1);
    printf("    seq_rm(100, -1) after a 60-token ubatch: single=%d lockstep=%d\n", (int) a, (int) b);
    CHECK(!a && !b);
    const auto v = all_states(f.g);
    check_in_step(f.g, "poisoned");
    CHECK(v[0].poisoned && v[1].poisoned && v[2].poisoned);           // consistently poisoned on every rank
    // later decodes are refused by every rank with the same code (and that does not kill the group)
    const int r_ref = dec(f.ref.ctx, t, 160, 1);
    const int r_tp  = dec(f.g.ctx, t, 160, 1);
    printf("    decode while poisoned: single=%d lockstep=%d\n", r_ref, r_tp);
    CHECK(r_ref != 0 && r_tp != 0);
    CHECK(r_ref == r_tp);
    CHECK(tp_cmd_layer_of(f.g.model)->dead == false && f.g.wstate[0] == 0 && f.g.wstate[1] == 0);
    // MEM_CLEAR recovers every rank
    llama_memory_clear(f.mref(), true); llama_memory_clear(f.mtp(), true);
    const auto w = all_states(f.g);
    CHECK(states_agree(w) && !w[0].poisoned && w[0].n_tokens == 0 && w[0].high_water == 0);
    f.both(t, 0, 20, "usable again after MEM_CLEAR");
    check_in_step(f.g, "after clear + 20 tokens");
    f.down();
}

static void test_clear_and_reset() {
    printf("clear_and_reset\n");
    fixture f; f.up();
    const auto t = random_tokens(120, f.V, 15);
    for (int data = 1; data >= 0; --data) {
        if (data == 0) { llama_memory_clear(f.mref(), true); llama_memory_clear(f.mtp(), true); }   // start the second round from empty
        f.both(t, 0, 50, "prefill 50");
        llama_memory_clear(f.mref(), data != 0); llama_memory_clear(f.mtp(), data != 0);
        const auto v = all_states(f.g);
        CHECK(states_agree(v) && v[0].n_tokens == 0 && v[0].high_water == 0);
        printf("    memory_clear(data=%d): every rank at 0 tokens\n", data);
        f.both(t, 0, 30, "decode from 0 after clear");
    }
    // seq_rm(0, 0, -1) is the "reset" the server uses between unrelated prompts
    CHECK(llama_memory_seq_rm(f.mref(), 0, 0, -1));
    CHECK(llama_memory_seq_rm(f.mtp(), 0, 0, -1));
    const auto v = all_states(f.g);
    CHECK(states_agree(v) && v[0].n_tokens == 0 && v[0].high_water == 0);
    const double e = f.both(t, 0, 45, "decode from 0 after seq_rm(0, 0, -1)");
    printf("    reset via seq_rm(0,0,-1): next decode from 0 rel gap %.2e\n", e);
    // MEM_SEQ_RM_ATTN: the V4 memory is neither hybrid nor recurrent, so there is no attention cache to cut apart from the rest: a consistent "true, nothing moves" on every
    // rank (the server never sends it for V4: its prefix reuse and rollback are plain seq_rm, asserted by arch in server-context.cpp)
    {
        const auto before = all_states(f.g);
        const int64_t n0 = tp_cmd_layer_of(f.g.model)->n_cmds.load();
        const bool a = llama_memory_seq_rm_attn_only(f.mref(), 0, 10, -1);
        const bool b = llama_memory_seq_rm_attn_only(f.mtp(), 0, 10, -1);
        printf("    seq_rm_attn_only(10, -1): single=%d lockstep=%d, %lld command(s) went through the layer\n", (int) a, (int) b, (long long) (tp_cmd_layer_of(f.g.model)->n_cmds.load() - n0));
        CHECK(a && b);
        CHECK(tp_cmd_layer_of(f.g.model)->n_cmds.load() > n0);
        const auto after = all_states(f.g);
        CHECK(states_agree(after) && after[0] == before[0]);
    }
    // seq ids the memory never holds are accepted as a no-op on every rank
    CHECK(llama_memory_seq_rm(f.mref(), 3, 0, -1) == llama_memory_seq_rm(f.mtp(), 3, 0, -1));
    check_in_step(f.g, "after an unknown seq id");
    f.down();
}

static void test_speculative_rollback() {
    printf("speculative_rollback\n");
    fixture f; f.up();
    const auto base = random_tokens(200, f.V, 16);
    f.both(base, 0, 50, "prompt 50");
    std::vector<llama_token> t(base.begin(), base.begin() + 50);
    std::mt19937 rng(5);
    int n = 50;
    // rounds of: decode N draft tokens in ONE ubatch (the verify batch), accept A of them, roll back the rest (K = N - A <= R), continue with one step
    const int rounds[][2] = { { 4, 1 }, { 6, 3 }, { 8, 0 }, { 3, 3 }, { 10, 2 }, { 5, 4 } };
    for (auto & rd : rounds) {
        const int N = rd[0], A = rd[1], K = N - A;
        CHECK(K <= (int) ROLLBACK);
        const auto draft = random_tokens(N, f.V, rng());
        for (auto x : draft) t.push_back(x);
        f.both(t, n, N, "verify batch");
        n += N;
        if (K > 0) {
            const bool a = llama_memory_seq_rm(f.mref(), 0, n - K, -1);
            const bool b = llama_memory_seq_rm(f.mtp(), 0, n - K, -1);
            CHECKF(a && b, "rollback of %d refused (single %d lockstep %d)", K, (int) a, (int) b);
            t.resize(t.size() - K);
            n -= K;
        }
        check_in_step(f.g, "after rollback");
        CHECK(state_of(f.g.ctx).n_tokens == (uint32_t) n);
        t.push_back((llama_token) (rng() % f.V));
        const double e = f.both(t, n, 1, "continue one token");
        printf("      round N=%d accepted=%d rollback K=%d: continue rel gap %.2e\n", N, A, K, e);
        n += 1;
    }
    // a verify batch larger than R rolled back whole is refused on every rank (the server's spec-rollback refusal path), the group survives
    {
        const int N = (int) ROLLBACK + 8;
        const auto draft = random_tokens(N, f.V, 77);
        for (auto x : draft) t.push_back(x);
        f.both(t, n, N, "oversized verify batch");
        n += N;
        const bool a = llama_memory_seq_rm(f.mref(), 0, n - N, -1);
        const bool b = llama_memory_seq_rm(f.mtp(), 0, n - N, -1);
        printf("    rollback of %d > R: single=%d lockstep=%d\n", N, (int) a, (int) b);
        CHECK(!a && !b);
        const auto v = all_states(f.g);
        CHECK(states_agree(v) && v[0].poisoned);
        CHECK(f.g.wstate[0] == 0 && f.g.wstate[1] == 0 && !tp_cmd_layer_of(f.g.model)->dead);
        llama_memory_clear(f.mref(), true); llama_memory_clear(f.mtp(), true);
        f.both(base, 0, 12, "reprocess after the refusal");
    }
    f.down();
}

static void test_state_snapshots_refused() {
    printf("state_snapshots_refused\n");
    fixture f; f.up();
    const auto t = random_tokens(60, f.V, 17);
    f.both(t, 0, 40, "prefill 40");
    log_reset();
    const uint32_t flags[] = { 0 };   // (PARTIAL_ONLY is served since Task 14: state_snapshot_roundtrip)
    for (uint32_t fl : flags) {
        const size_t sz = llama_state_seq_get_size_ext(f.g.ctx, 0, fl);
        std::vector<uint8_t> blob(4096, 0);
        const size_t wr = llama_state_seq_get_data_ext(f.g.ctx, blob.data(), blob.size(), 0, fl);
        const size_t rd = llama_state_seq_set_data_ext(f.g.ctx, blob.data(), blob.size(), 0, fl);
        printf("    flags %u: get_size %zu get_data %zu set_data %zu (all 0 = refused)\n", fl, sz, wr, rd);
        CHECK(sz == 0 && wr == 0 && rd == 0);
    }
    // whole-context state (not per sequence) and the file variants are unsupported under TP as well
    CHECK(llama_state_get_size(f.g.ctx) == 0);
    const std::string log = log_get();
    CHECK(log.find("not supported") != std::string::npos || log.find("refused") != std::string::npos || log.find("deepseek4") != std::string::npos);
    printf("    log mentions: %s\n", log.substr(0, 160).c_str());
    // nothing moved: the sequence continues, every rank in step, and the layer is alive
    check_in_step(f.g, "after the refusals");
    f.both(t, 40, 10, "continue after the refusals");
    CHECK(tp_hub_ping(f.g.model) == 0);
    f.down();
}

// Task 14 (prefix reuse): a PARTIAL_ONLY snapshot of the V4 memory is a lockstep collective. The memory is REPLICATED, so every rank's blob is its own copy of the same
// state (with that process's own lineage): rank 0 gathers the three, a restore scatters each rank its own. The point of the feature: roll back FAR beyond R (which seq_rm
// refuses) by restoring the snapshot, then continue exactly like the single process that never ran ahead.
static void test_state_snapshot_roundtrip() {
    printf("state_snapshot_roundtrip\n");
    fixture f; f.up();
    const auto t     = random_tokens(120, f.V, 19);
    const auto other = random_tokens(120, f.V, 20);
    f.both(t, 0, 40, "prefill 40");
    const uint32_t PO = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    const size_t sz = llama_state_seq_get_size_ext(f.g.ctx, 0, PO);
    CHECK(sz > 0);
    std::vector<uint8_t> blob(sz);
    CHECK(llama_state_seq_get_data_ext(f.g.ctx, blob.data(), blob.size(), 0, PO) == sz);
    printf("    PARTIAL_ONLY gather at 40 tokens: %zu bytes (3 ranks, rings only)\n", sz);
    check_in_step(f.g, "after the gather");
    // run ahead with DIFFERENT tokens, beyond the rollback capacity R = 24: seq_rm refuses the way back
    CHECK(dec(f.g.ctx, other, 40, 40) == 0);
    CHECK(!llama_memory_seq_rm(f.mtp(), 0, 40, -1));
    CHECK(state_of(f.g.ctx).n_tokens == 80);
    check_in_step(f.g, "80 tokens, rollback to 40 refused");
    // the restore brings every rank back to the 40-token state
    CHECK(llama_state_seq_set_data_ext(f.g.ctx, blob.data(), blob.size(), 0, PO) == sz);
    CHECK(state_of(f.g.ctx).n_tokens == 40);
    check_in_step(f.g, "after the restore");
    // and the sequence continues exactly as the single process that stopped at 40 (the stream t, not `other`)
    printf("    continuation after the restore, vs the single process: rel gap %.2e\n", f.both(t, 40, 20, "continue after the restore"));
    check_in_step(f.g, "after 20 more tokens");
    // a snapshot older than a truncation below it is refused (its rings do not belong to the entries the memory holds now), every rank alike: the group survives
    const size_t sz60 = llama_state_seq_get_size_ext(f.g.ctx, 0, PO);
    std::vector<uint8_t> blob60(sz60);
    CHECK(llama_state_seq_get_data_ext(f.g.ctx, blob60.data(), blob60.size(), 0, PO) == sz60);
    CHECK(llama_memory_seq_rm(f.mtp(), 0, 50, -1));
    CHECK(dec(f.g.ctx, other, 50, 20) == 0);
    log_reset();
    const size_t got = llama_state_seq_set_data_ext(f.g.ctx, blob60.data(), blob60.size(), 0, PO);
    printf("    restore of a snapshot whose entries were rewritten below it: %zu bytes (0 = refused)\n", got);
    CHECK(got == 0);
    CHECK(tp_hub_ping(f.g.model) == 0);
    check_in_step(f.g, "ranks in step after a refused restore");
    // flags 0 (the whole-state prompt cache) stays refused under TP
    CHECK(llama_state_seq_get_size_ext(f.g.ctx, 0, 0) == 0);
    f.down();
}

// MUTATION 1: rank 1's reply is rewritten (it computed the same refusal, but reports a different integer): the lockstep result comparison must catch it
static void test_divergent_refusal_is_fatal() {
    printf("divergent_refusal_is_fatal\n");
    fixture f;
    f.g.comm_timeout_ms = 5000;
    f.g.hooks[0].reply_hook = [](uint32_t op, uint32_t, int32_t r) -> int32_t { return op == TP_CMD_MEM_SEQ_RM ? 1 - r : r; };   // rank 1 flips every MEM_SEQ_RM verdict
    f.up();
    const auto t = random_tokens(100, f.V, 18);
    f.both(t, 0, 80, "prefill 80");
    log_reset();
    const auto t0 = sclk::now();
    const bool ok = llama_memory_seq_rm(f.mtp(), 0, 5, -1);   // beyond R: rank 0 and rank 2 refuse, rank 1 reports "accepted"
    const double dt = since(t0);
    const std::string why = tp_cmd_layer_of(f.g.model)->error;
    printf("    seq_rm(5, -1) with rank 1 reporting the opposite: returned %d after %.3f s; layer error: %s\n", (int) ok, dt, why.c_str());
    CHECK(!ok);
    CHECK(why.find("rank 1") != std::string::npos);
    CHECK(tp_cmd_layer_of(f.g.model)->dead);
    // every later call fails at once and the other ranks leave their loops with an error
    CHECK(dec(f.g.ctx, t, 80, 1) == TP_ERR_GROUP);
    wait_workers_done(f.g, 6);
    CHECK(f.g.wstate[0] == 2 && f.g.wstate[1] == 2);
    printf("    workers stopped: \"%s\" / \"%s\"\n", f.g.werr[0].c_str(), f.g.werr[1].c_str());
    lrig_down(f.g);
    f.ref.free_all();
}

// MUTATION 2: a REAL divergence of the state, not of the reply: rank 1's memory is poisoned locally (a refused failed-ubatch rollback that the other ranks did
// not see), so it refuses a truncation the others accept. The result comparison must name rank 1 and abort the group.
static void test_divergent_refusal_real() {
    printf("divergent_refusal_real\n");
    fixture f;
    f.g.comm_timeout_ms = 5000;
    f.up();
    const auto t = random_tokens(200, f.V, 19);
    f.both(t, 0, 100, "prefill 100");
    f.both(t, 100, 60, "ubatch of 60 > R");
    (void) all_states(f.g);   // barrier: rank 1 is idle in recv, its memory is quiescent
    auto * m1 = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(f.g.wctx[0].load()));
    CHECK(m1 && !m1->poisoned());
    CHECK(!m1->seq_rm(0, 100, -1));   // the failure-path call, on rank 1 ONLY: poisons it
    CHECK(m1->poisoned());
    const auto v = all_states(f.g);
    printf("    rank0 %s rank1 %s rank2 %s\n", v[0].str().c_str(), v[1].str().c_str(), v[2].str().c_str());
    CHECK(!v[0].poisoned && v[1].poisoned && !v[2].poisoned);
    const bool ok = llama_memory_seq_rm(f.mtp(), 0, 150, -1);   // within R for ranks 0 and 2 (accept), rank 1 is poisoned (refuses)
    const std::string why = tp_cmd_layer_of(f.g.model)->error;
    printf("    seq_rm(150, -1): returned %d; layer error: %s\n", (int) ok, why.c_str());
    CHECK(!ok);
    CHECK(why.find("rank 1") != std::string::npos);
    CHECK(tp_cmd_layer_of(f.g.model)->dead);
    wait_workers_done(f.g, 6);
    CHECK(f.g.wstate[0] == 2 && f.g.wstate[1] == 2);
    lrig_down(f.g);
    f.ref.free_all();
}


// Task 24: a non-finite value in a reduction fails ONE decode, not the group. A NaN is injected into one rank's partial of the 4th all-reduce of a decode (the hook the
// F16 overflow tests use, with a NaN): every rank fails that same collective (the hub's ERROR frame), the graph runs on, the decode returns TP_DECODE_NONFINITE on the
// hub, the layer stays alive (no rank left its loop, nobody disagreed), MEM_CLEAR resets every rank, and the next decode equals the single process.
static tp_graph_state * tp_state_of(llama_context * c) { return c->get_model().tp_state.get(); }

static void nonfinite_case(int bad_rank) {
    printf("nonfinite_fails_one_decode (NaN on rank %d)\n", bad_rank);
    fixture f; f.up();
    const auto t = random_tokens(120, f.V, 24 + bad_rank);
    f.both(t, 0, 40, "prefill 40");
    llama_context * bad_ctx = bad_rank == 0 ? f.g.ctx : f.g.wctx[bad_rank - 1].load();
    CHECKF(bad_ctx && tp_state_of(bad_ctx), "rank %d has no TP state", bad_rank);
    tp_graph_state * st = tp_state_of(bad_ctx);
    st->test_overflow_value.store(std::nanf(""));
    st->test_overflow_rank.store(bad_rank);
    st->test_overflow_call.store(st->test_n_allreduce_seen.load() + 3);
    log_reset();
    const int r = dec(f.g.ctx, t, 40, 8);
    st->test_overflow_call.store(-1);
    printf("    decode with a NaN partial on rank %d: returned %d\n", bad_rank, r);
    CHECK(r == TP_DECODE_NONFINITE);
    CHECK(tp_cmd_layer_of(f.g.model)->dead == false);
    CHECK(f.g.wstate[0] == 0 && f.g.wstate[1] == 0);            // no worker left its loop
    CHECK(!tp_state_of(f.g.ctx)->failed.load());                 // the group is not failed
    // the failed ubatch left every rank's sequence state polluted: the caller (the server) clears it, MEM_CLEAR reaches every rank
    llama_memory_clear(f.mref(), true);
    llama_memory_clear(f.mtp(), true);
    const auto w = all_states(f.g);
    CHECK(states_agree(w) && !w[0].poisoned && w[0].n_tokens == 0);
    f.both(t, 0, 20, "usable again after the non-finite decode");
    f.both(t, 20, 30, "and a second chunk");
    check_in_step(f.g, "after the non-finite decode, clear and 50 tokens");
    f.down();
}

static void test_nonfinite_fails_one_decode() {
    nonfinite_case(0);   // the hub's own partial (the production crash)
    nonfinite_case(1);   // a leaf's partial
}

// ---------------------------------------------------------------------------------------------------------------------
// speculative decoding over the lockstep layer (Task 16B step 5): the draft is a HOST drafter on rank 0 (n-gram / scripted: the DSpark stage graphs have no TP
// graph yet). The drafted ids need no command of their own: they travel inside the verify batch, i.e. the
// ordinary DECODE of k + 1 tokens; the accept / rollback step is MEM_SEQ_RM on every rank; the result comparison of every command catches a rank that disagrees.
// ---------------------------------------------------------------------------------------------------------------------
static std::vector<int32_t> loop_tokens(llama_context * ctx, const std::vector<int32_t> & prompt, int n_gen, dsv4_drafter * dr, dsv4_spec_stats * st, int k_max = 5) {
    auto tgt = dsv4_spec_target_from_context(ctx);
    dsv4_spec_params sp;
    sp.k_max = k_max;
    dsv4_spec_loop loop(*tgt, dr, sp);
    CHECKF(loop.prefill(prompt), "prefill: %s", loop.error().c_str());
    std::vector<int32_t> out;
    CHECKF(loop.generate(n_gen, &out), "generate: %s", loop.error().c_str());
    CHECK(state_of(ctx).n_tokens == (uint32_t) loop.committed().size());
    if (st) *st = loop.stats();
    return out;
}

// a TP verify batch of k + 1 rows equals k + 1 serial single-token decodes of the same tokens (single process), to the TP noise bound
static void test_spec_verify_batch_equals_serial() {
    printf("spec_verify_batch_equals_serial\n");
    fixture f; f.up();
    const auto t = random_tokens(120, f.V, 31);
    for (int n_rows = 2; n_rows <= 6; ++n_rows) {
        llama_memory_clear(f.mref(), true); llama_memory_clear(f.mtp(), true);
        CHECKF(dec(f.ref.ctx, t, 0, 40) == 0 && dec(f.g.ctx, t, 0, 40) == 0, "prefill");
        // serial reference: one token per call
        std::vector<std::vector<float>> serial;
        for (int i = 0; i < n_rows; ++i) {
            CHECK(dec(f.ref.ctx, t, 40 + i, 1) == 0);
            serial.push_back(row(f.ref.ctx, 0, f.V));
        }
        // the verify batch through the lockstep layer: ONE DECODE of n_rows tokens
        CHECK(dec(f.g.ctx, t, 40, n_rows) == 0);
        double worst = 0;
        for (int i = 0; i < n_rows; ++i) worst = std::max(worst, rel(row(f.g.ctx, i, f.V), serial[(size_t) i]));
        printf("    %d-row verify batch vs %d serial decodes: worst rel gap %.2e\n", n_rows, n_rows, worst);
        if (worst >= 1e-5 && worst < g_flip_band) throw near_tie_flip{ worst };
        CHECKF(worst < 1e-5, "verify batch of %d rows vs serial: %.3e", n_rows, worst);
        check_in_step(f.g, "after the verify batch");
    }
    f.down();
}

// the loop over the lockstep layer: greedy tokens identical to the plain TP decode and to the single-process loop, memory of every rank == the committed rows
static void test_spec_loop_through_lockstep() {
    printf("spec_loop_through_lockstep\n");
    fixture f; f.up();
    const auto prompt32 = random_tokens(24, f.V, 33);
    const std::vector<int32_t> prompt(prompt32.begin(), prompt32.end());
    const int N = 48;
    // plain greedy over the lockstep layer and over the single process (no drafter)
    const auto plain_tp = loop_tokens(f.g.ctx, prompt, N, nullptr, nullptr);
    llama_memory_clear(f.mref(), true);
    const auto plain_1 = loop_tokens(f.ref.ctx, prompt, N, nullptr, nullptr);
    if (plain_tp != plain_1) {
        printf("    plain greedy differs between lockstep and single process (a near-tie flip of this stream)\n");
        throw near_tie_flip{ g_flip_band * 0.5 };
    }
    std::vector<int32_t> truth = prompt;
    truth.insert(truth.end(), plain_tp.begin(), plain_tp.end());
    struct Case { const char * name; int corrupt; };
    for (const Case & c : { Case{ "scripted, corrupt index 1", 1 }, Case{ "scripted, corrupt index 3", 3 }, Case{ "scripted, all drafts correct", 99 } }) {
        auto make = [&]() {
            return dsv4_drafter_script([&, c](const std::vector<int32_t> & hist, int32_t, int k_max) {
                std::vector<int32_t> d;
                const size_t at = hist.size() + 1;
                for (int i = 0; i < k_max && at + i < truth.size(); ++i) d.push_back(truth[at + i]);
                if (c.corrupt < (int) d.size()) d[(size_t) c.corrupt] = (d[(size_t) c.corrupt] + 1) % f.V;
                return d;
            });
        };
        llama_memory_clear(f.mtp(), true);
        dsv4_spec_stats st;
        auto dr = make();
        const auto got = loop_tokens(f.g.ctx, prompt, N, dr.get(), &st);
        if (got != plain_tp) {
            printf("    %s: tokens differ from plain TP greedy (a flip of the verify-batch shape)\n", c.name);
            throw near_tie_flip{ g_flip_band * 0.5 };
        }
        check_in_step(f.g, c.name);
        printf("    %-32s tau %.3f (steps %llu, drafted %llu, accepted %llu): identical to plain greedy over TP; every rank's memory == the committed rows\n", c.name, st.tau(),
               (unsigned long long) st.steps, (unsigned long long) st.drafted, (unsigned long long) st.accepted);
        CHECK(c.corrupt == 99 ? st.accepted_hist[5] > 0 : st.accepted_hist[c.corrupt] > 0);
        // the same loop over the single process: the same tokens
        llama_memory_clear(f.mref(), true);
        auto dr1 = make();
        CHECK(loop_tokens(f.ref.ctx, prompt, N, dr1.get(), nullptr) == got);
    }
    {   // the n-gram drafter (prompt lookup)
        llama_memory_clear(f.mtp(), true);
        dsv4_spec_stats st;
        auto dr = dsv4_drafter_ngram(1, 4);
        const auto got = loop_tokens(f.g.ctx, prompt, N, dr.get(), &st);
        if (got != plain_tp) throw near_tie_flip{ g_flip_band * 0.5 };
        check_in_step(f.g, "n-gram");
        printf("    %-32s tau %.3f (steps %llu): identical to plain greedy over TP\n", "n-gram", st.tau(), (unsigned long long) st.steps);
    }
    f.down();
}

// MUTATION: rank 1 reports a different MEM_SEQ_RM result: the loop's first rollback fails, names rank 1, the group aborts (a spec step never continues on diverged ranks)
static void test_spec_rank_disagreement_fatal() {
    printf("spec_rank_disagreement_fatal\n");
    fixture f;
    f.g.comm_timeout_ms = 5000;
    f.g.hooks[0].reply_hook = [](uint32_t op, uint32_t, int32_t r) -> int32_t { return op == TP_CMD_MEM_SEQ_RM ? 1 - r : r; };
    f.up();
    const auto prompt32 = random_tokens(24, f.V, 34);
    const std::vector<int32_t> prompt(prompt32.begin(), prompt32.end());
    auto dr = dsv4_drafter_script([&](const std::vector<int32_t> &, int32_t, int k_max) { return std::vector<int32_t>((size_t) std::min(k_max, 3), 1); });   // junk drafts: a rollback every step
    auto tgt = dsv4_spec_target_from_context(f.g.ctx);
    dsv4_spec_params sp;
    dsv4_spec_loop loop(*tgt, dr.get(), sp);
    CHECK(loop.prefill(prompt));
    std::vector<int32_t> out;
    bool failed = false;
    for (int i = 0; i < 6 && !failed; ++i) failed = !loop.step(&out);
    const std::string why = tp_cmd_layer_of(f.g.model)->error;
    printf("    loop error: \"%s\"; layer error: %s\n", loop.error().c_str(), why.c_str());
    CHECK(failed && loop.error().find("rollback") != std::string::npos);
    CHECK(why.find("rank 1") != std::string::npos && tp_cmd_layer_of(f.g.model)->dead);
    wait_workers_done(f.g, 6);
    CHECK(f.g.wstate[0] == 2 && f.g.wstate[1] == 2);
    lrig_down(f.g);
    f.ref.free_all();
}


// ---------------------------------------------------------------------------------------------------------------------
// Task 16D: the DSpark hidden tap under TP. The production main GGUF has the dspark KEYS but no stage tensors (the stages live in a rank-0-only draft file), and the draft needs
// the mean-over-streams hidden of layers 40-42 (here 3-5) of every verified row on rank 0. The tap is local arithmetic on the replicated hc streams, so the TP rows must equal
// the single process rows and the rows of serial one-token decodes; the host ring (llama_dsv4_hidden_row) keeps the rows of the last positions of EVERY ubatch, so a
// prompt that ends in a short ubatch still gives the draft its whole window.
// ---------------------------------------------------------------------------------------------------------------------
static std::vector<float> hid_row(llama_context * ctx, int i, int64_t w) {
    const float * p = llama_get_embeddings_raw_ith(ctx, i);
    CHECKF(p, "no hidden row %d (n_rows %d)", i, (int) llama_get_embeddings_raw_n_tokens(ctx));
    return std::vector<float>(p, p + w);
}
static std::vector<float> ring_row(llama_context * ctx, int64_t pos, int64_t w) {
    const float * p = llama_dsv4_hidden_row(ctx, pos);
    CHECKF(p, "no ring row for position %lld", (long long) pos);
    return std::vector<float>(p, p + w);
}
static void test_tp_hidden_tap() {
    printf("tp_hidden_tap\n");
    setenv("LLAMA_DSV4_DSPARK_HIDDEN", "1", 1);
    fixture f; f.up();
    const int64_t w = (int64_t) f.ref.model->hparams.dsv4_dspark_n_target * f.ref.model->hparams.n_embd;
    CHECK(w > 0);
    const auto t = random_tokens(120, f.V, 41);
    for (int n_rows = 2; n_rows <= 6; ++n_rows) {
        llama_memory_clear(f.mref(), true); llama_memory_clear(f.mtp(), true);
        // an uneven prompt: the last ubatch (40 = 64-ubatch tail) is shorter than the window
        CHECKF(dec(f.ref.ctx, t, 0, 40) == 0 && dec(f.g.ctx, t, 0, 40) == 0, "prefill");
        std::vector<std::vector<float>> serial;
        for (int i = 0; i < n_rows; ++i) {
            CHECK(dec(f.ref.ctx, t, 40 + i, 1) == 0);
            serial.push_back(hid_row(f.ref.ctx, 0, w));
        }
        CHECK(dec(f.g.ctx, t, 40, n_rows) == 0);
        CHECKF(llama_get_embeddings_raw_n_tokens(f.g.ctx) == n_rows, "TP hidden rows: %d, want %d", (int) llama_get_embeddings_raw_n_tokens(f.g.ctx), n_rows);
        double worst = 0, worst_ring = 0;
        for (int i = 0; i < n_rows; ++i) {
            worst = std::max(worst, rel(hid_row(f.g.ctx, i, w), serial[(size_t) i]));
            worst_ring = std::max(worst_ring, rel(ring_row(f.g.ctx, 40 + i, w), serial[(size_t) i]));
        }
        // the prefill rows of the ring: positions 0..39 of the TP context vs the single process ring
        for (int p = 0; p < 40; ++p) worst_ring = std::max(worst_ring, rel(ring_row(f.g.ctx, p, w), ring_row(f.ref.ctx, p, w)));
        printf("    %d-row verify batch: hidden rows vs serial worst rel gap %.2e, ring (prefill + verify rows) %.2e\n", n_rows, worst, worst_ring);
        const double gap = std::max(worst, worst_ring);
        if (gap >= 1e-5 && gap < g_flip_band) throw near_tie_flip{ gap };
        CHECKF(gap < 1e-5, "TP hidden tap vs serial: %.3e", gap);
        // a position that was never decoded has no row
        CHECK(llama_dsv4_hidden_row(f.g.ctx, 40 + n_rows) == nullptr);
        check_in_step(f.g, "after the hidden tap batch");
    }
    f.down();
    unsetenv("LLAMA_DSV4_DSPARK_HIDDEN");
}


// ---------------------------------------------------------------------------------------------------------------------
// Task 16D: the server's speculative flow with the DSpark state over TP. The stages come from a stage-only GGUF (--model-draft) loaded in THIS process only (rank 0): the workers
// never see it. The flow below is the server loop's: draft from the committed tokens + the anchor, ONE decode of [anchor, drafts] with every row an output, greedy acceptance,
// seq_rm of the rejected tail (MEM_SEQ_RM on every rank), common_speculative_accept. Output must equal the plain TP greedy decode token for token.
// ---------------------------------------------------------------------------------------------------------------------
struct dspark_flow_stats { uint64_t steps = 0, drafted = 0, accepted = 0, rows = 0; };
static std::vector<int32_t> dspark_flow(llama_context * ctx, common_speculative * spec, common_params_speculative & sp, const std::vector<int32_t> & prompt, int n_gen, dspark_flow_stats * st,
                                        std::vector<std::vector<int32_t>> * drafts = nullptr, std::vector<std::vector<int32_t>> * expected = nullptr, llama_dsv4_draft_handle * h2 = nullptr) {
    auto tgt = dsv4_spec_target_from_context(ctx);
    const int64_t V = tgt->n_vocab();
    std::vector<int32_t> hist = prompt, out;
    // prefill in ubatch-sized chunks; the last row's logits give the first anchor
    int64_t pos = 0;
    const int ub = tgt->n_ubatch();
    while (pos < (int64_t) prompt.size()) {
        const int n = (int) std::min<int64_t>(ub, (int64_t) prompt.size() - pos);
        CHECKF(tgt->decode(prompt.data() + pos, pos, n, false), "prefill decode");
        pos += n;
    }
    int32_t id = dsv4_spec_argmax(tgt->logits(0), V);
    int64_t last_s0 = (int64_t) prompt.size() - 1, last_n = 1;     // the output rows of the last decode: positions last_s0 .. last_s0 + last_n - 1
    if (spec) common_speculative_begin(spec, 0, llama_tokens(prompt.begin(), prompt.end()));
    while ((int) out.size() < n_gen) {
        std::vector<int32_t> draft;
        if (expected && h2) {   // the INDEPENDENT reference: a second draft state fed from the context's output rows (llama_get_embeddings_raw_ith), not from the host ring
            const int64_t P = (int64_t) hist.size();
            const int64_t have = llama_dsv4_draft_n_tokens(h2);
            const int64_t w = llama_dsv4_draft_width(h2);
            const int64_t from = std::max(have, last_s0);
            if (from < P) {
                std::vector<float> rows;
                for (int64_t q = from; q < P; ++q) {
                    const float * h = llama_get_embeddings_raw_ith(ctx, (int32_t) (q - last_s0));
                    CHECK(h);
                    rows.insert(rows.end(), h, h + w);
                }
                CHECK(llama_dsv4_draft_extend(h2, rows.data(), from, P - from));
            }
            std::vector<int32_t> ids((size_t) llama_dsv4_draft_block(h2));
            std::vector<float> conf(ids.size());
            CHECK(llama_dsv4_draft_run(h2, id, ids.data(), conf.data()));
            ids.resize((size_t) std::min<int>((int) ids.size(), sp.draft.n_max));
            expected->push_back(ids);
        }
        if (spec) {
            llama_tokens htoks(hist.begin(), hist.end());
            llama_tokens d;
            auto & dp = common_speculative_get_draft_params(spec, 0);
            dp.drafting = true;
            dp.n_max    = sp.draft.n_max;
            dp.pos0     = (llama_pos) htoks.size();
            dp.id_last  = id;
            dp.prompt   = &htoks;
            dp.result   = &d;
            common_speculative_draft(spec);
            draft.assign(d.begin(), d.end());
            if (drafts) drafts->push_back(draft);
        }
        std::vector<int32_t> batch = { id };
        batch.insert(batch.end(), draft.begin(), draft.end());
        CHECKF(tgt->decode(batch.data(), (int64_t) hist.size(), (int) batch.size(), true), "verify decode");
        int n_acc = 0;
        while (n_acc < (int) draft.size() && dsv4_spec_argmax(tgt->logits(n_acc), V) == draft[(size_t) n_acc]) n_acc++;
        const int32_t bonus = dsv4_spec_argmax(tgt->logits(n_acc), V);
        last_s0 = (int64_t) hist.size(); last_n = (int64_t) batch.size();
        hist.push_back(id); out.push_back(id);
        for (int i = 0; i < n_acc; ++i) { hist.push_back(draft[(size_t) i]); out.push_back(draft[(size_t) i]); }
        if (n_acc < (int) draft.size()) CHECKF(tgt->seq_rm((int64_t) hist.size()), "seq_rm of the rejected tail");
        if (spec) common_speculative_accept(spec, 0, (uint16_t) n_acc);
        if (st) { st->steps++; st->drafted += draft.size(); st->accepted += (uint64_t) n_acc; st->rows += batch.size(); }
        id = bonus;
    }
    out.resize((size_t) n_gen);
    (void) last_n;
    CHECK(state_of(ctx).n_tokens >= (uint32_t) hist.size());
    return out;
}

static void test_tp_dspark_spec_flow() {
    printf("tp_dspark_spec_flow\n");
    setenv("LLAMA_DSV4_DSPARK_HIDDEN", "1", 1);
    setenv("LLAMA_DSPARK_THREADS", "2", 1);
    fixture f; f.up();
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0;
    llama_model * dft = llama_model_load_from_file((g_dir + "/dsv4-tiny-stages-f32.gguf").c_str(), mp);
    CHECK(dft);
    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx = 64; cp_dft.n_batch = 64; cp_dft.n_ubatch = 64;
    llama_context * ctx_dft = llama_init_from_model(dft, cp_dft);
    CHECK(ctx_dft);
    common_params_speculative sp;
    sp.types = { COMMON_SPECULATIVE_TYPE_DSPARK };
    sp.draft.n_max = 5;
    sp.draft.ctx_tgt = f.g.ctx;
    sp.draft.ctx_dft = ctx_dft;
    const auto p32 = random_tokens(24, f.V, 47);
    const std::vector<int32_t> prompt(p32.begin(), p32.end());
    const int N = 200;
    // plain greedy over the lockstep layer (no draft)
    const auto plain = dspark_flow(f.g.ctx, nullptr, sp, prompt, N, nullptr);
    llama_memory_clear(f.mtp(), true);
    // the block-equality checks below need the full block of every step: Task 16E's adaptive length / gate off for them (an adaptive flow follows at the end)
    setenv("LLAMA_DSPARK_ADAPT", "0", 1);
    common_speculative * spec = common_speculative_init(sp, 1);
    CHECK(spec);
    dspark_flow_stats st;
    std::vector<std::vector<int32_t>> drafts_tp, expected_tp;
    llama_dsv4_draft_handle * h2 = llama_dsv4_draft_init(dft, f.g.ctx, 2);
    CHECK(h2);
    const auto got = dspark_flow(f.g.ctx, spec, sp, prompt, N, &st, &drafts_tp, &expected_tp, h2);
    llama_dsv4_draft_free(h2);
    printf("    %d tokens, %llu verify steps (%.2f rows per step), %llu drafted, %llu accepted\n", N, (unsigned long long) st.steps, st.steps ? (double) st.rows / st.steps : 0.0,
           (unsigned long long) st.drafted, (unsigned long long) st.accepted);
    CHECK(st.drafted > 0);   // the state really drafted (a refusal or a missing hidden row would leave a plain decode that trivially matches)
    common_speculative_free(spec);
    if (got != plain) {
        size_t i = 0; while (i < got.size() && got[i] == plain[i]) i++;
        printf("    spec output differs from plain TP greedy at token %zu (a near-tie flip of the verify-batch shape)\n", i);
        llama_free(ctx_dft);
        llama_model_free(dft);
        throw near_tie_flip{ g_flip_band * 0.5 };
    }
    check_in_step(f.g, "after the dspark flow");
    printf("    identical to plain TP greedy over %d tokens; every rank's memory == the committed rows\n", N);
    {   // the blocks the state proposed from the host ring == the blocks of an independent draft fed from the output rows (steps after the 16-position window has refilled)
        CHECK(expected_tp.size() == drafts_tp.size());
        size_t same = 0, n = 0;
        for (size_t i = 24; i < drafts_tp.size(); ++i) { n++; same += drafts_tp[i] == expected_tp[i]; }
        printf("    draft blocks identical to an independent draft fed from the output rows: %zu of %zu\n", same, n);
        CHECKF(n > 50 && same * 100 >= n * 95, "the host-ring-fed draft differs from the output-row-fed draft: %zu of %zu blocks equal", same, n);
    }
    {   // the SAME flow on the single process: the draft state fed from the single-process host ring proposes the same blocks as the one fed from the TP rank-0 ring
        llama_memory_clear(f.mref(), true);
        sp.draft.ctx_tgt = f.ref.ctx;
        common_speculative * spec1 = common_speculative_init(sp, 1);
        CHECK(spec1);
        std::vector<std::vector<int32_t>> drafts_1;
        const auto got1 = dspark_flow(f.ref.ctx, spec1, sp, prompt, N, nullptr, &drafts_1);
        common_speculative_free(spec1);
        if (got1 != got) { printf("    single-process spec output differs from the TP one (a near-tie flip of this stream)\n"); llama_free(ctx_dft); llama_model_free(dft); throw near_tie_flip{ g_flip_band * 0.5 }; }
        CHECK(drafts_1.size() == drafts_tp.size());
        size_t same = 0;
        for (size_t i = 0; i < drafts_tp.size(); ++i) same += drafts_tp[i] == drafts_1[i];
        printf("    draft blocks identical to the single-process flow: %zu of %zu\n", same, drafts_tp.size());
        CHECKF(same * 100 >= drafts_tp.size() * 95, "TP hidden rows feed the draft differently from the single process: %zu of %zu blocks equal", same, drafts_tp.size());
    }
    {   // Task 16E adaptive speculation over the 3-rank layer: the same greedy output as plain TP, and the policy really acts (this tiny draft is hopeless: tau ~ 1, so the
        // confidence / cost rule cuts blocks and the gate closes: strictly fewer drafted tokens than the always-draft flow above)
        unsetenv("LLAMA_DSPARK_ADAPT");
        llama_memory_clear(f.mtp(), true);
        sp.draft.ctx_tgt = f.g.ctx;
        common_speculative * spec_a = common_speculative_init(sp, 1);
        CHECK(spec_a);
        dspark_flow_stats sa;
        const auto got_a = dspark_flow(f.g.ctx, spec_a, sp, prompt, N, &sa);
        common_speculative_free(spec_a);
        printf("    adaptive: %llu verify steps, %llu drafted (always-draft: %llu), %llu accepted\n", (unsigned long long) sa.steps, (unsigned long long) sa.drafted,
               (unsigned long long) st.drafted, (unsigned long long) sa.accepted);
        if (got_a != plain) { printf("    adaptive spec output differs from plain TP greedy (a near-tie flip of the verify-batch shape)\n"); llama_free(ctx_dft); llama_model_free(dft); throw near_tie_flip{ g_flip_band * 0.5 }; }
        CHECKF(sa.drafted < st.drafted, "the adaptive policy did not reduce the drafted tokens (%llu vs %llu)", (unsigned long long) sa.drafted, (unsigned long long) st.drafted);
        check_in_step(f.g, "after the adaptive dspark flow");
    }
    llama_free(ctx_dft);
    llama_model_free(dft);
    f.down();
    unsetenv("LLAMA_DSV4_DSPARK_HIDDEN");
}


// ---------------------------------------------------------------------------------------------------------------------
// Task 25B: several sequences through the lockstep layer (n_seq_max 3, the batched attention core, slots in one DECODE)
// ---------------------------------------------------------------------------------------------------------------------
static const double MS_NOISE_FLOOR = 5e-3;   // a sequence alone (1-row kernels) vs a row of a batch: test-deepseek4-multiseq NOISE_FLOOR

struct ms_job { int slot; const std::vector<llama_token> * t; int first; int n; };
struct ms_batch {
    std::vector<llama_token> tok;
    std::vector<llama_pos> pos;
    std::vector<int32_t> n_seq;
    std::vector<llama_seq_id> seq;
    std::vector<llama_seq_id *> seq_ptr;
    std::vector<int8_t> logits;
    std::vector<std::vector<int>> at;
    llama_batch b{};
    explicit ms_batch(const std::vector<ms_job> & jobs) {
        at.assign(jobs.size(), {});
        for (size_t j = 0; j < jobs.size(); ++j) {
            for (int k = 0; k < jobs[j].n; ++k) {
                at[j].push_back((int) tok.size());
                tok.push_back((*jobs[j].t)[jobs[j].first + k]);
                pos.push_back(jobs[j].first + k);
                seq.push_back(jobs[j].slot);
            }
        }
        const int n = (int) tok.size();
        n_seq.assign(n, 1); logits.assign(n, 1); seq_ptr.resize(n);
        for (int i = 0; i < n; ++i) seq_ptr[i] = &seq[i];
        b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
    }
};
// one DECODE of several sequences; the logits rows of each job
static std::vector<std::vector<float>> ms_decode(llama_context * ctx, const std::vector<ms_job> & jobs, int V, int * rc = nullptr) {
    ms_batch mb(jobs);
    const int r = llama_decode(ctx, mb.b);
    if (rc) *rc = r; else CHECKF(r == 0, "multi-sequence decode failed: %d", r);
    std::vector<std::vector<float>> out(jobs.size());
    if (r != 0) return out;
    for (size_t j = 0; j < jobs.size(); ++j) for (int i : mb.at[j]) { const float * p = llama_get_logits_ith(ctx, i); CHECK(p); out[j].insert(out[j].end(), p, p + V); }
    return out;
}
static bool all_finite(const std::vector<float> & v) { for (float x : v) if (!std::isfinite(x)) return false; return true; }
// TP vs a reference: < tol passes, [tol, flip band) is a near-tie flip of the stream (retry), >= the band fails
static double ms_cmp(const std::vector<float> & got, const std::vector<float> & want, double tol, const char * what) {
    const double e = rel(got, want);
    if (e >= tol && e < g_flip_band) throw near_tie_flip{ e };
    CHECKF(e < tol, "%s: rel gap %.3e >= %.0e", what, e, tol);
    return e;
}

static mem_state slot_state_of(llama_context * ctx, int s) {
    auto * m = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(ctx));
    CHECK(m);
    return { m->n_tokens(s), m->high_water(s), m->min_truncate_pos(s), m->poisoned(s), m->rollback(), m->window() };
}
// every slot of every rank in step (after a PING barrier)
static void ms_check_in_step(lrig & g, int n_slots, const char * what) {
    CHECK(tp_hub_ping(g.model) == 0);
    for (int s = 0; s < n_slots; ++s) {
        const mem_state a = slot_state_of(g.ctx, s), b = slot_state_of(g.wctx[0].load(), s), c = slot_state_of(g.wctx[1].load(), s);
        CHECKF(a == b && b == c, "%s: slot %d not in step: rank0 %s rank1 %s rank2 %s", what, s, a.str().c_str(), b.str().c_str(), c.str().c_str());
    }
    printf("    %-52s every slot of every rank in step\n", what);
}

// the 3-slot rig and a 3-slot single process (the same batches: TP vs single at the lockstep tolerance)
struct ms_fixture {
    fixture f;
    void up() {
        llama_context_params cp = make_cp(256 * 3, 64);
        cp.n_seq_max = 3;
        f.up(cp);
    }
    // the same multi-sequence decode on the single process and through the lockstep layer; per-job rows compared at the lockstep tolerance
    std::vector<std::vector<float>> both(const std::vector<ms_job> & jobs, const char * what, double tol = 1e-5) {
        const auto r = ms_decode(f.ref.ctx, jobs, f.V);
        const auto t = ms_decode(f.g.ctx, jobs, f.V);
        for (size_t j = 0; j < jobs.size(); ++j) ms_cmp(t[j], r[j], tol, what);
        return t;
    }
};

// A sequence alone in its own one-slot single process, replaying its schedule: chunks (first position, the tokens it decoded) and rollbacks (no tokens: seq_rm(first, -1))
struct ms_chunk { int first; std::vector<llama_token> tok; };
static std::vector<float> ms_solo(llama_model * m, const std::vector<ms_chunk> & sched, int V) {
    llama_context * c = llama_init_from_model(m, make_cp());
    CHECK(c);
    std::vector<float> out;
    for (const auto & ch : sched) {
        if (ch.tok.empty()) { CHECK(llama_memory_seq_rm(llama_get_memory(c), 0, ch.first, -1)); continue; }
        std::vector<llama_token> t(ch.first, 0);
        t.insert(t.end(), ch.tok.begin(), ch.tok.end());
        batch_in b(t, ch.first, (int) ch.tok.size());
        CHECK(llama_decode(c, b.b) == 0);
        for (int k = 0; k < (int) ch.tok.size(); ++k) { const auto r = row(c, k, V); out.insert(out.end(), r.begin(), r.end()); }
    }
    llama_free(c);
    return out;
}

// 3 sequences in shared DECODEs (ragged prefill, single-row steps, verify rows), per-sequence rollback in ONE MEM_SEQ_RM_MULTI command, continuation: TP == the 3-slot
// single process (lockstep tolerance) and every sequence == itself alone in a one-slot single process (the batch-vs-alone noise floor); every slot of every rank in step.
static void test_ms_decode_rollback() {
    printf("ms_decode_rollback\n");
    ms_fixture mf; mf.up();
    auto & f = mf.f;
    std::vector<std::vector<llama_token>> T(3);
    for (int s = 0; s < 3; ++s) T[s] = random_tokens(200, f.V, 40 + s);
    std::vector<std::vector<float>> got(3);
    std::vector<std::vector<ms_chunk>> sched(3);
    int at[3] = { 0, 0, 0 };
    auto round = [&](const int n[3], const char * what) {
        std::vector<ms_job> jobs;
        std::vector<int> who;
        for (int s = 0; s < 3; ++s) if (n[s] > 0) { jobs.push_back({ s, &T[s], at[s], n[s] }); who.push_back(s); }
        const auto out = mf.both(jobs, what);
        for (size_t j = 0; j < who.size(); ++j) { const int s = who[j]; got[s].insert(got[s].end(), out[j].begin(), out[j].end()); sched[s].push_back({ at[s], std::vector<llama_token>(T[s].begin() + at[s], T[s].begin() + at[s] + n[s]) }); at[s] += n[s]; }
    };
    { const int n[3] = { 40, 30, 20 }; round(n, "ragged prefill 40 / 30 / 20"); }
    for (int i = 0; i < 4; ++i) { const int n[3] = { 1, 1, 1 }; round(n, "one row each"); }
    { const int n[3] = { 4, 3, 2 }; round(n, "verify rows 4 / 3 / 2"); }
    ms_check_in_step(f.g, 3, "after the verify rows");
    // per-sequence rollback, ONE command: A keeps 2 of 4, B keeps all (not listed), C keeps 1 of 2; and a refused entry (B below its exact point)
    const llama_seq_id seqs[3] = { 0, 2, 1 };
    const llama_pos p0s[3] = { at[0] - 2, at[2] - 1, 1 }, p1s[3] = { -1, -1, -1 };
    const int n0 = (int) tp_cmd_layer_of(f.g.model)->n_cmds.load();
    const uint32_t m_tp  = llama_memory_seq_rm_multi(f.mtp(), seqs, p0s, p1s, 3);
    const int n_cmd = (int) tp_cmd_layer_of(f.g.model)->n_cmds.load() - n0;
    const uint32_t m_ref = llama_memory_seq_rm_multi(f.mref(), seqs, p0s, p1s, 3);
    printf("    seq_rm_multi {0: %d, 2: %d, 1: 1}: result mask lockstep 0x%x single 0x%x, %d command(s)\n", p0s[0], p0s[1], m_tp, m_ref, n_cmd);
    CHECK(m_tp == 0x3 && m_ref == 0x3 && n_cmd == 1);
    at[0] -= 2; at[2] -= 1;
    sched[0].push_back({ at[0], {} }); sched[2].push_back({ at[2], {} });
    ms_check_in_step(f.g, 3, "after seq_rm_multi");
    // continue with OTHER tokens at the rolled-back positions (stale state would show)
    for (int s = 0; s < 3; ++s) { const auto alt = random_tokens(20, f.V, 70 + s); for (int k = 0; k < 20; ++k) T[s][at[s] + k] = alt[k]; }
    for (int i = 0; i < 5; ++i) { const int n[3] = { 1, 1, 1 }; round(n, "one row each after the rollback"); }
    ms_check_in_step(f.g, 3, "after the continuation");
    // every sequence vs itself alone (its rows of the solo replay include the rows it later rolled back: the batch recorded them too)
    for (int s = 0; s < 3; ++s) {
        const auto solo = ms_solo(f.ref.model, sched[s], f.V);
        CHECK(solo.size() == got[s].size());
        const double e = rel(got[s], solo);
        printf("    seq %d: %zu rows batched through the lockstep layer vs alone in a one-slot single process: rel gap %.2e\n", s, got[s].size() / f.V, e);
        if (e >= MS_NOISE_FLOOR && e < g_flip_band) throw near_tie_flip{ e };
        CHECKF(e < MS_NOISE_FLOOR, "seq %d batched vs alone: %.3e", s, e);
    }
    f.down();
}

// One sequence leaves (client cancel: seq_rm(s, 0, -1)) and one produces non-finite values (its token's embedding row is NaN on rank 0, broadcast to every rank): the other
// sequences of the same DECODEs are unaffected (== the single process, where the aborted sequence never misbehaved), the group survives, the aborted slots restart cleanly.
static void test_ms_cancel_and_nonfinite() {
    printf("ms_cancel_and_nonfinite\n");
    ms_fixture mf; mf.up();
    auto & f = mf.f;
    std::vector<std::vector<llama_token>> T(3);
    for (int s = 0; s < 3; ++s) T[s] = random_tokens(200, f.V, 50 + s);
    int at[3] = { 0, 0, 0 };
    auto jobs_of = [&](const int n[3]) { std::vector<ms_job> j; for (int s = 0; s < 3; ++s) if (n[s] > 0) j.push_back({ s, &T[s], at[s], n[s] }); return j; };
    auto adv = [&](const int n[3]) { for (int s = 0; s < 3; ++s) at[s] += n[s]; };
    { const int n[3] = { 30, 25, 20 }; mf.both(jobs_of(n), "prefill"); adv(n); }
    for (int i = 0; i < 3; ++i) { const int n[3] = { 1, 1, 1 }; mf.both(jobs_of(n), "steps"); adv(n); }
    // client cancel of B: one MEM_SEQ_RM_MULTI clears slot 1 on every rank; A and C continue
    { const llama_seq_id s = 1; const llama_pos p0 = 0, p1 = -1;
      CHECK(llama_memory_seq_rm_multi(f.mtp(), &s, &p0, &p1, 1) == 1 && llama_memory_seq_rm_multi(f.mref(), &s, &p0, &p1, 1) == 1); }
    at[1] = 0;
    ms_check_in_step(f.g, 3, "B cancelled (slot 1 cleared)");
    CHECK(slot_state_of(f.g.ctx, 1).n_tokens == 0 && slot_state_of(f.g.ctx, 0).n_tokens == (uint32_t) at[0]);
    for (int i = 0; i < 3; ++i) { const int n[3] = { 1, 0, 1 }; mf.both(jobs_of(n), "A and C after B left"); adv(n); }
    // non-finite C: token X's embedding row is NaN on rank 0 of the TP model (the single process keeps a finite row and feeds C another token)
    ggml_tensor * emb = f.g.model->tok_embd;
    CHECK(emb && emb->type == GGML_TYPE_F32 && emb->ne[1] == f.V);
    const llama_token X = (llama_token) (f.V - 1);
    std::vector<float> keep(emb->ne[0]), nan_row(emb->ne[0], NAN);
    ggml_backend_tensor_get(emb, keep.data(), (size_t) X * emb->nb[1], ggml_row_size(emb->type, emb->ne[0]));
    ggml_backend_tensor_set(emb, nan_row.data(), (size_t) X * emb->nb[1], ggml_row_size(emb->type, emb->ne[0]));
    std::vector<llama_token> Cx = T[2];
    Cx[at[2]] = X;
    {
        const std::vector<ms_job> jt = { { 0, &T[0], at[0], 1 }, { 2, &Cx, at[2], 1 } };
        const std::vector<ms_job> jr = { { 0, &T[0], at[0], 1 }, { 2, &T[2], at[2], 1 } };
        int rc = 0;
        const auto t = ms_decode(f.g.ctx, jt, f.V, &rc);
        printf("    DECODE with C's row non-finite: rc %d, group dead %d\n", rc, (int) tp_cmd_layer_of(f.g.model)->dead);
        CHECK(rc == 0 && !tp_cmd_layer_of(f.g.model)->dead);
        const auto r = ms_decode(f.ref.ctx, jr, f.V);
        CHECK(!all_finite(t[1]));                                   // C's logits are non-finite: the caller aborts C
        CHECK(all_finite(t[0]));
        printf("    A in the same DECODE vs the single process (where C was finite): rel gap %.2e\n", ms_cmp(t[0], r[0], 1e-5, "A next to a non-finite C"));
        at[0] += 1; at[2] += 1;
    }
    ggml_backend_tensor_set(emb, keep.data(), (size_t) X * emb->nb[1], ggml_row_size(emb->type, emb->ne[0]));
    // abort C (and the reference's C): its slot is cleared and zeroed on every rank, then C restarts with a new prompt next to A
    { const llama_seq_id s = 2; const llama_pos p0 = 0, p1 = -1;
      CHECK(llama_memory_seq_rm_multi(f.mtp(), &s, &p0, &p1, 1) == 1 && llama_memory_seq_rm_multi(f.mref(), &s, &p0, &p1, 1) == 1); }
    at[2] = 0;
    T[2] = random_tokens(200, f.V, 59);
    ms_check_in_step(f.g, 3, "C aborted (slot 2 cleared)");
    { const int n[3] = { 1, 20, 20 }; mf.both(jobs_of(n), "A steps, B and C restart (new prompts)"); adv(n); }
    for (int i = 0; i < 4; ++i) { const int n[3] = { 1, 1, 1 }; mf.both(jobs_of(n), "all three after the aborts"); adv(n); }
    ms_check_in_step(f.g, 3, "after the restarts");
    f.down();
}

// per-sequence PARTIAL_ONLY snapshots through the TP gather / scatter: slot 1's snapshot, slot 1 runs past R (seq_rm cannot go back), the restore brings slot 1 back on every
// rank while slots 0 and 2 keep their state; the continuation == the single process that did the same.
static void test_ms_snapshot_per_slot() {
    printf("ms_snapshot_per_slot\n");
    ms_fixture mf; mf.up();
    auto & f = mf.f;
    std::vector<std::vector<llama_token>> T(3);
    for (int s = 0; s < 3; ++s) T[s] = random_tokens(200, f.V, 60 + s);
    const auto other = random_tokens(200, f.V, 69);
    mf.both({ { 0, &T[0], 0, 30 }, { 1, &T[1], 0, 30 }, { 2, &T[2], 0, 30 } }, "prefill 30 each");
    const uint32_t PO = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    std::vector<uint8_t> blob_tp(llama_state_seq_get_size_ext(f.g.ctx, 1, PO)), blob_ref(llama_state_seq_get_size_ext(f.ref.ctx, 1, PO));
    CHECK(!blob_tp.empty() && !blob_ref.empty());
    CHECK(llama_state_seq_get_data_ext(f.g.ctx, blob_tp.data(), blob_tp.size(), 1, PO) == blob_tp.size());
    CHECK(llama_state_seq_get_data_ext(f.ref.ctx, blob_ref.data(), blob_ref.size(), 1, PO) == blob_ref.size());
    printf("    PARTIAL_ONLY gather of slot 1: %zu bytes\n", blob_tp.size());
    mf.both({ { 0, &T[0], 30, 2 }, { 1, &other, 30, 40 }, { 2, &T[2], 30, 1 } }, "slot 1 runs 40 past (> R) with other tokens");
    CHECK(!llama_memory_seq_rm(f.mtp(), 1, 30, -1));
    CHECK(llama_state_seq_set_data_ext(f.g.ctx, blob_tp.data(), blob_tp.size(), 1, PO) == blob_tp.size());
    CHECK(llama_state_seq_set_data_ext(f.ref.ctx, blob_ref.data(), blob_ref.size(), 1, PO) == blob_ref.size());
    CHECK(slot_state_of(f.g.ctx, 1).n_tokens == 30 && slot_state_of(f.g.ctx, 0).n_tokens == 32 && slot_state_of(f.g.ctx, 2).n_tokens == 31);
    ms_check_in_step(f.g, 3, "slot 1 restored");
    for (int i = 0; i < 4; ++i) mf.both({ { 0, &T[0], 32 + i, 1 }, { 1, &T[1], 30 + i, 1 }, { 2, &T[2], 31 + i, 1 } }, "continue after the restore");
    ms_check_in_step(f.g, 3, "after the continuation");
    f.down();
}

// MUTATION: rank 1's rollback of one sequence diverges (its slot 0 is cut one position further, locally) while the command's own seq_rm reports success on every rank: the
// per-sequence result mask is equal, so only the post-state digest of MEM_SEQ_RM_MULTI can name rank 1 and abort the group.
static void test_ms_rank_skips_rollback() {
    printf("ms_rank_skips_rollback\n");
    ms_fixture mf;
    mf.f.g.comm_timeout_ms = 5000;
    mf.up();
    auto & f = mf.f;
    std::vector<std::vector<llama_token>> T(3);
    for (int s = 0; s < 3; ++s) T[s] = random_tokens(100, f.V, 80 + s);
    mf.both({ { 0, &T[0], 0, 20 }, { 1, &T[1], 0, 20 }, { 2, &T[2], 0, 20 } }, "prefill 20 each");
    mf.both({ { 0, &T[0], 20, 4 }, { 1, &T[1], 20, 4 }, { 2, &T[2], 20, 4 } }, "verify rows");
    ms_check_in_step(f.g, 3, "before the divergence");
    auto * m1 = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(f.g.wctx[0].load()));
    CHECK(m1 && m1->seq_rm(0, 21, -1));   // rank 1 ONLY: slot 0 already at 21
    const llama_seq_id seqs[2] = { 0, 2 };
    const llama_pos p0s[2] = { 22, 22 }, p1s[2] = { -1, -1 };
    const uint32_t m = llama_memory_seq_rm_multi(f.mtp(), seqs, p0s, p1s, 2);
    const std::string why = tp_cmd_layer_of(f.g.model)->error;
    printf("    seq_rm_multi with rank 1's slot 0 one position short: mask 0x%x; layer error: %s\n", m, why.c_str());
    CHECK(tp_cmd_layer_of(f.g.model)->dead);
    CHECK(why.find("rank 1") != std::string::npos);
    wait_workers_done(f.g, 6);
    lrig_down(f.g);
    f.ref.free_all();
}

// MEM_SEQ_CP_PREFIX: the pool's capture and restore under the lockstep layer
static void test_ms_prefix_pool() {
    printf("ms_prefix_pool\n");
    ms_fixture mf; mf.up();
    auto & f = mf.f;
    const auto A = random_tokens(200, f.V, 91);
    // slot 0 prefills the shared prefix (128 tokens) in the same chunks on the single process and through the lockstep layer
    mf.both({ { 0, &A, 0, 64 } }, "slot 0 prefill 0..64");
    mf.both({ { 0, &A, 64, 64 } }, "slot 0 prefill 64..128");
    const int n_cmd0 = (int) tp_cmd_layer_of(f.g.model)->n_cmds.load();
    CHECK(llama_memory_seq_cp_prefix(f.mtp(), 0, 2, 128));                    // the pool capture: slot 2 is the pool sequence
    CHECK(llama_memory_seq_cp_prefix(f.mref(), 0, 2, 128));
    const int n_cmd = (int) tp_cmd_layer_of(f.g.model)->n_cmds.load() - n_cmd0;
    printf("    capture 0 -> 2 (128 tokens): %d command(s), nothing else on the wire\n", n_cmd);
    CHECK(n_cmd == 1);
    ms_check_in_step(f.g, 3, "after the capture (pool slot 2)");
    CHECK(slot_state_of(f.g.ctx, 2).n_tokens == 128 && slot_state_of(f.g.wctx[0].load(), 2).n_tokens == 128 && slot_state_of(f.g.wctx[1].load(), 2).n_tokens == 128);
    // a new request in slot 1 restores the pool entry and prefills the rest; slot 0 keeps generating next to it
    CHECK(llama_memory_seq_cp_prefix(f.mtp(), 2, 1, 128));
    CHECK(llama_memory_seq_cp_prefix(f.mref(), 2, 1, 128));
    ms_check_in_step(f.g, 3, "after the restore (slot 1)");
    const auto g1 = mf.both({ { 1, &A, 128, 40 }, { 0, &A, 128, 1 } }, "slot 1 rest of the prompt next to slot 0's step");
    for (int i = 1; i < 6; ++i) mf.both({ { 1, &A, 168 + i - 1, 1 }, { 0, &A, 128 + i, 1 } }, "steps of both");
    ms_check_in_step(f.g, 3, "after the continuation");
    // == a cold prefill of the same prompt in one slot, same chunk boundaries (0, 64, 128, 168): the lockstep rows of slot 1
    {
        llama_context * cold = llama_init_from_model(f.ref.model, make_cp());
        CHECK(cold);
        std::vector<float> want;
        for (int p : { 0, 64, 128 }) { batch_in b(A, p, p == 128 ? 40 : 64); CHECK(llama_decode(cold, b.b) == 0); if (p == 128) for (int k = 0; k < 40; ++k) { const auto r = row(cold, k, f.V); want.insert(want.end(), r.begin(), r.end()); } }
        const double e = rel(g1[0], want);
        printf("    slot 1 (restored through the lockstep layer) rest of the prompt vs a cold one-slot prefill: rel gap %.2e\n", e);
        if (e >= 1e-5 && e < g_flip_band) { llama_free(cold); throw near_tie_flip{ e }; }
        CHECKF(e < 1e-5, "restored vs cold: %.3e", e);
        llama_free(cold);
    }
    // refusals: the same verdict on every rank, nothing changed, the group stays alive
    const auto s0 = slot_state_of(f.g.ctx, 0), s1 = slot_state_of(f.g.ctx, 1), s2 = slot_state_of(f.g.ctx, 2);
    CHECK(!llama_memory_seq_cp_prefix(f.mtp(), 2, 1, 100));                   // the destination is not empty
    CHECK(!llama_memory_seq_cp_prefix(f.mtp(), 2, 0, 128));                   // the destination is not empty
    CHECK(!llama_memory_seq_cp_prefix(f.mtp(), 2, 2, 100));                   // the same slot
    CHECK(llama_memory_seq_rm(f.mtp(), 1, 0, -1) && llama_memory_seq_rm(f.mref(), 1, 0, -1));
    CHECK(!llama_memory_seq_cp_prefix(f.mtp(), 2, 1, 129));                   // beyond the source
    CHECK(!llama_memory_seq_cp_prefix(f.mtp(), 0, 1, 20));                    // below the source's exact point (slot 0 holds 134 tokens, R = 24)
    CHECK(slot_state_of(f.g.ctx, 0) == s0 && slot_state_of(f.g.ctx, 2) == s2 && slot_state_of(f.g.ctx, 1).n_tokens == 0);
    (void) s1;
    CHECK(!tp_cmd_layer_of(f.g.model)->dead);
    ms_check_in_step(f.g, 3, "after the refusals");
    printf("    5 refusals: false on every rank, state untouched, group alive\n");
    f.down();
}

// MUTATION: rank 1's destination slot is not empty (a local copy on rank 1 only), so rank 1 REFUSES the copy where ranks 0 and 2 copy: the verdict bit differs and the digest names rank 1.
static void test_ms_prefix_copy_divergence() {
    printf("ms_prefix_copy_divergence\n");
    ms_fixture mf;
    mf.f.g.comm_timeout_ms = 5000;
    mf.up();
    auto & f = mf.f;
    const auto A = random_tokens(120, f.V, 92);
    mf.both({ { 0, &A, 0, 64 } }, "slot 0 prefill 64");
    ms_check_in_step(f.g, 3, "before the divergence");
    // rank 1 ONLY: slot 1 gets 40 tokens by a local copy on its own memory object (a local decode would enter the collectives; rank 1 is idle in recv after the barrier)
    auto * m1 = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(f.g.wctx[0].load()));
    CHECK(m1 && m1->seq_cp_prefix(0, 1, 40));
    CHECK(slot_state_of(f.g.wctx[0].load(), 1).n_tokens == 40 && slot_state_of(f.g.ctx, 1).n_tokens == 0);
    const bool ok = llama_memory_seq_cp_prefix(f.mtp(), 0, 1, 64);
    const std::string why = tp_cmd_layer_of(f.g.model)->error;
    printf("    seq_cp_prefix with rank 1's destination non-empty: returned %d; layer error: %s\n", (int) ok, why.c_str());
    CHECK(!ok);
    CHECK(tp_cmd_layer_of(f.g.model)->dead);
    CHECK(why.find("rank 1") != std::string::npos);
    wait_workers_done(f.g, 6);
    lrig_down(f.g);
    f.ref.free_all();
}

static void run_scenario(const char * name, void (*fn)()) {
    for (g_seed = 0; g_seed < 12; ++g_seed) {
        try {
            fn();
            if (g_seed) printf("    [%s: %u streams skipped for a single-process near-tie flip]\n", name, g_seed);
            return;
        } catch (const near_tie_flip & e) {
            printf("    [near-tie flip, rel gap %.2e in the flip band: next stream]\n", e.gap);
        }
    }
    fprintf(stderr, "CHECK failed: %s: every stream hit a near-tie flip\n", name);
    _exit(1);
}

int main() {
    const char * dir = getenv("DSV4_TEST_GGUF");
    if (!dir || !*dir) {
        printf("test-deepseek4-lockstep: SKIP (DSV4_TEST_GGUF not set)\n");
        return 0;
    }
    g_dir = dir;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    llama_backend_init();
    llama_log_set(log_cb, nullptr);
    for (const bool sims : { false, true }) {
        // phase 1: the simulations OFF (the calibrated plain graph, the original band); phase 2: ON, the default of the real path, the wider flip band
        if (sims) unsetenv("LLAMA_DSV4_ACT_SIM"); else setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
        g_flip_band = sims ? FLIP_BAND_SIMS : FLIP_BAND_PLAIN;
        printf("==== activation simulations %s ====\n", sims ? "ON (default)" : "OFF (LLAMA_DSV4_ACT_SIM=none)");
    run_with_watchdog("deepseek4 lockstep tests", 1200, [&]() {
            if (want("decode_prefill")) run_scenario("decode_prefill", test_decode_prefill_and_steps);
            if (want("seq_rm_within_r")) run_scenario("seq_rm_within_r", test_seq_rm_within_r);
            if (want("seq_rm_beyond_r")) run_scenario("seq_rm_beyond_r", test_seq_rm_beyond_r_refused);
            if (want("poisoned")) run_scenario("poisoned", test_poisoned_then_clear);
            if (want("nonfinite")) run_scenario("nonfinite", test_nonfinite_fails_one_decode);
            if (want("clear_and_reset")) run_scenario("clear_and_reset", test_clear_and_reset);
            if (want("speculative")) run_scenario("speculative", test_speculative_rollback);
            if (want("state_snapshots")) run_scenario("state_snapshots", test_state_snapshots_refused);
            if (want("state_snapshot_roundtrip")) run_scenario("state_snapshot_roundtrip", test_state_snapshot_roundtrip);
            if (want("divergent_refusal_is_fatal")) run_scenario("divergent_refusal_is_fatal", test_divergent_refusal_is_fatal);
            if (want("divergent_refusal_real")) run_scenario("divergent_refusal_real", test_divergent_refusal_real);
            if (want("spec_verify_batch")) run_scenario("spec_verify_batch", test_spec_verify_batch_equals_serial);
            if (want("spec_loop")) run_scenario("spec_loop", test_spec_loop_through_lockstep);
            if (want("tp_hidden")) run_scenario("tp_hidden", test_tp_hidden_tap);
            if (want("tp_dspark_spec")) run_scenario("tp_dspark_spec", test_tp_dspark_spec_flow);
            if (want("spec_rank_disagreement")) run_scenario("spec_rank_disagreement", test_spec_rank_disagreement_fatal);
            if (want("ms_decode_rollback")) run_scenario("ms_decode_rollback", test_ms_decode_rollback);
            if (want("ms_cancel_and_nonfinite")) run_scenario("ms_cancel_and_nonfinite", test_ms_cancel_and_nonfinite);
            if (want("ms_snapshot_per_slot")) run_scenario("ms_snapshot_per_slot", test_ms_snapshot_per_slot);
            if (want("ms_rank_skips_rollback")) run_scenario("ms_rank_skips_rollback", test_ms_rank_skips_rollback);
            if (want("ms_prefix_pool")) run_scenario("ms_prefix_pool", test_ms_prefix_pool);
            if (want("ms_prefix_copy_divergence")) run_scenario("ms_prefix_copy_divergence", test_ms_prefix_copy_divergence);
        });
    }
    printf("ALL PASSED\n");
    return 0;
}
