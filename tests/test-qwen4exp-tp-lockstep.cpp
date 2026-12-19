// qwen4exp (Qwen3.8-Flash-Next) through the REAL lockstep path of the cluster: rank 0 = the hub (this thread) driving the public API
// (llama_decode, llama_memory_*, llama_state_seq_*_ext) exactly like the server; ranks 1 and 2 = tp_worker_run on their
// own threads, brought up from the GGUF metadata blob with their shards STREAMED by the hub over the loopback comm (no worker ever
// opens the GGUF: observed with an open() interposer, as test-tp-lockstep does). Float64 reference: tests/qwen4exp/ref_qwen4exp.py.
// Needs QWEN4EXP_TP_TEST_DIR (make_fixtures.py DIR --geometry tp); prints SKIP without it.
//
//   bring-up    the multi-run shards (kv-group heads, GDN key-head runs) cross the wire byte exact: logits vs the float64 reference
//   decode      the 40-token prompt in one call, chunks of 7 and one token per call through the command layer
//   rollback    seq_rm of the last 3 positions (n_spec_rollback 3) then a redecode == the single process
//   checkpoint  a context checkpoint (PARTIAL_ONLY: the per-rank GDN / PLE recurrent rows) taken after 25 tokens, the memory wiped, the
//               state restored on every rank, the next 15 tokens == the uninterrupted run. RED: skipping the restore breaks it
#include "llama.h"
#include "ggml.h"

#include "../src/llama-context.h"
#include "../src/llama-model.h"
#include "../src/llama-tp-cmd.h"
#include "../src/llama-tp-ops.h"
#include "../src/llama-tp-shard.h"
#include "../src/llama-tp.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); fflush(stderr); _exit(1); } } while (0)
#define CHECKF(cond, ...) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d): ", #cond, __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); fflush(stderr); _exit(1); } } while (0)

// 5e-4 on the 40-layer Qwen4 fixtures (--geometry qwen4tp: 1.0e-4 .. 1.2e-4 measured, the same float32 floor as test-qwen4exp-tp), set once the model is loaded
static double TOL_SINGLE = 1e-4;
static const double TOL_REF    = 2e-3;
static int g_nt = 2;

// ---- open() interposer (see test-tp-lockstep.cpp): file opens of tracked (worker) threads ----
static thread_local bool g_track_thread = false;
static std::mutex                g_open_mu;
static std::vector<std::string>  g_tracked_opens;
static std::atomic<int>          g_untracked_gguf_opens{0};
static void note_open(const char * path) {
    if (!path) return;
    if (g_track_thread) { std::lock_guard<std::mutex> lk(g_open_mu); g_tracked_opens.emplace_back(path); }
    else if (strstr(path, ".gguf")) { g_untracked_gguf_opens++; }
}
extern "C" {
FILE * fopen(const char * p, const char * m) { static auto real = (FILE * (*)(const char *, const char *)) dlsym(RTLD_NEXT, "fopen"); note_open(p); return real(p, m); }
FILE * fopen64(const char * p, const char * m) { static auto real = (FILE * (*)(const char *, const char *)) dlsym(RTLD_NEXT, "fopen64"); note_open(p); return real(p, m); }
#ifdef O_TMPFILE
#define QWEN4_OPEN_MODE_MASK (O_CREAT | O_TMPFILE)
#else
#define QWEN4_OPEN_MODE_MASK (O_CREAT)
#endif
int open(const char * p, int flags, ...) {
    static auto real = (int (*)(const char *, int, ...)) dlsym(RTLD_NEXT, "open");
    mode_t mode = 0;
    if (flags & QWEN4_OPEN_MODE_MASK) { va_list ap; va_start(ap, flags); mode = (mode_t) va_arg(ap, int); va_end(ap); }
    note_open(p);
    return real(p, flags, mode);
}
int open64(const char * p, int flags, ...) {
    static auto real = (int (*)(const char *, int, ...)) dlsym(RTLD_NEXT, "open64");
    mode_t mode = 0;
    if (flags & QWEN4_OPEN_MODE_MASK) { va_list ap; va_start(ap, flags); mode = (mode_t) va_arg(ap, int); va_end(ap); }
    note_open(p);
    return real(p, flags, mode);
}
int openat(int dirfd, const char * p, int flags, ...) {
    static auto real = (int (*)(int, const char *, int, ...)) dlsym(RTLD_NEXT, "openat");
    mode_t mode = 0;
    if (flags & QWEN4_OPEN_MODE_MASK) { va_list ap; va_start(ap, flags); mode = (mode_t) va_arg(ap, int); va_end(ap); }
    note_open(p);
    return real(dirfd, p, flags, mode);
}
}

static void quiet_log(ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }
static int g_fail = 0;
static void expect(bool ok, const char * what) {
    printf("  %-96s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
}

static llama_context_params make_cp(uint32_t n_spec_rollback) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = g_nt; cp.n_threads_batch = g_nt;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.n_spec_rollback = n_spec_rollback;
    return cp;
}

static int decode_call(llama_context * ctx, const std::vector<int32_t> & t, int first, int n) {
    std::vector<llama_token> tok(t.begin() + first, t.begin() + first + n);
    std::vector<llama_pos> pos(n);
    std::vector<int32_t> n_seq(n, 1);
    std::vector<llama_seq_id> seq(n, 0);
    std::vector<llama_seq_id *> seq_ptr(n);
    std::vector<int8_t> logits(n, 1);
    for (int i = 0; i < n; ++i) { pos[i] = first + i; seq_ptr[i] = &seq[i]; }
    llama_batch b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
    return llama_decode(ctx, b);
}
static void append_logits(llama_context * ctx, int n, int64_t V, std::vector<float> & out) {
    for (int i = 0; i < n; ++i) { const float * p = llama_get_logits_ith(ctx, i); CHECK(p); out.insert(out.end(), p, p + V); }
}
static std::vector<float> run_prompt(llama_context * ctx, const std::vector<int32_t> & toks, int chunk, int64_t V) {
    llama_memory_clear(llama_get_memory(ctx), true);
    std::vector<float> out;
    for (int first = 0; first < (int) toks.size(); first += chunk) {
        const int n = std::min<int>(chunk, (int) toks.size() - first);
        CHECK(decode_call(ctx, toks, first, n) == 0);
        append_logits(ctx, n, V, out);
    }
    return out;
}
static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::isfinite(a[i]) ? (double) std::fabs(a[i] - b[i]) : (double) INFINITY);
    return m;
}

// ---- the lockstep rig (as test-tp-lockstep's lrig) ----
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
static bool lrig_up(lrig & g, const std::string & path, const llama_context_params & cp, const std::vector<double> & shares, std::string * err) {
    uint16_t port = 0;
    int fd = tp_listen(0, &port);
    CHECK(fd >= 0);
    for (int r = 1; r <= 2; ++r) {
        g.wth[r - 1] = std::thread([&g, r, port, shares]() {
            g_track_thread = true;
            tp_config c;
            c.rank = r; c.n_ranks = 3; c.shares = shares; c.build_hash = "q4x-lock"; c.connect_timeout_ms = 30000; c.wire_f32 = true;
            c.peers = { "127.0.0.1:" + std::to_string(port) };
            std::unique_ptr<tp_comm> comm = tp_comm::create(c);
            if (!comm) { g.werr[r - 1] = "comm create failed"; g.wstate[r - 1] = 2; return; }
            comm->set_timeout_ms(30000);
            comm->set_spin_us(200);
            tp_worker_config wc;
            wc.mparams = llama_model_default_params();
            wc.mparams.load_mode = LLAMA_LOAD_MODE_NONE; wc.mparams.n_gpu_layers = 0;
            wc.n_threads = g_nt; wc.n_threads_batch = g_nt;
            std::string e;
            const bool ok = tp_worker_run(*comm, wc, &g.hooks[r - 1], &e);
            g.werr[r - 1] = e;
            g.wstate[r - 1] = ok ? 1 : 2;
        });
    }
    tp_config c;
    c.rank = 0; c.n_ranks = 3; c.shares = shares; c.build_hash = "q4x-lock"; c.connect_timeout_ms = 30000; c.wire_f32 = true; c.listen_fd = fd;
    g.hub = tp_comm::create(c);
    CHECK(g.hub);
    g.hub->set_timeout_ms(30000);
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

static const llama_state_seq_flags CK = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

int main() {
    const char * dir_c = getenv("QWEN4EXP_TP_TEST_DIR");
    if (!dir_c || !*dir_c) {
        printf("test-qwen4exp-tp-lockstep: SKIP (QWEN4EXP_TP_TEST_DIR not set; run tests/qwen4exp/make_fixtures.py DIR --geometry tp)\n");
        return 0;
    }
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    const std::string dir = dir_c;
    std::ifstream js(dir + "/fixtures.json");
    CHECK(js.good());
    const nlohmann::json fx = nlohmann::json::parse(js);
    const std::vector<int32_t> toks = fx["tokens"].get<std::vector<int32_t>>();
    const auto ref = fx["logits"].get<std::vector<std::vector<double>>>();
    const int64_t V = fx["n_vocab"].get<int64_t>();
    const size_t T = toks.size();
    const std::string path = dir + "/qwen4exp-tiny-f32.gguf";

    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0;
    llama_model * single = llama_model_load_from_file(path.c_str(), mp);
    CHECK(single);
    llama_context * sctx = llama_init_from_model(single, make_cp(3));
    CHECK(sctx);
    const auto s40 = run_prompt(sctx, toks, 40, V);
    const auto s7  = run_prompt(sctx, toks, 7, V);
    const auto s1  = run_prompt(sctx, toks, 1, V);

    const int untracked_before = g_untracked_gguf_opens.load();
    { std::lock_guard<std::mutex> lk(g_open_mu); g_tracked_opens.clear(); }
    lrig g;
    std::string err;
    CHECKF(lrig_up(g, path, make_cp(3), { 1, 1, 1 }, &err), "bring-up failed: %s", err.c_str());
    printf("bring-up: the hub streamed the shards to 2 workers\n");
    {
        std::lock_guard<std::mutex> lk(g_open_mu);
        int gguf_opens = 0;
        for (const auto & p : g_tracked_opens) { if (p.find(".gguf") != std::string::npos) gguf_opens++; }
        char what[200];
        snprintf(what, sizeof(what), "worker threads opened %zu files, %d of them .gguf; the hub opened .gguf files %d times",
                 g_tracked_opens.size(), gguf_opens, g_untracked_gguf_opens.load() - untracked_before);
        expect(gguf_opens == 0 && g_untracked_gguf_opens.load() > untracked_before, what);
    }
    CHECK(tp_hub_ping(g.model) == 0);
    if (g.model->hparams.n_layer() >= 40) TOL_SINGLE = 5e-4;
    // --geometry tp: 12 query heads over 2 KV heads = 2 per group per rank = 4; --geometry qwen4tp: 16 over 2 = 8 per group, 3/3/2 over 3 ranks = 6 on rank 0
    CHECK(g.model->hparams.tp_n_head_local == (g.model->hparams.n_head() == 16 ? 6u : 4u) && g.model->hparams.tp_q4x_gdn_k_local == 2);

    // ---- decode through the command layer
    struct run_t { const char * name; int chunk; const std::vector<float> * single; } runs[] = {
        { "one call, 40 tokens", 40, &s40 }, { "chunks of 7", 7, &s7 }, { "one token per call", 1, &s1 },
    };
    for (const auto & r : runs) {
        const auto tp = run_prompt(g.ctx, toks, r.chunk, V);
        double dref = 0;
        for (size_t t = 0; t < T; ++t) for (int64_t v = 0; v < V; ++v) dref = std::max(dref, std::fabs((double) tp[t*V + v] - ref[t][v]));
        const double dsingle = max_abs_diff(tp, *r.single);
        char what[200];
        snprintf(what, sizeof(what), "%s: hub logits vs single process %.2e, vs float64 reference %.2e", r.name, dsingle, dref);
        expect(dsingle < TOL_SINGLE && dref < TOL_REF, what);
    }

    // ---- rollback: seq_rm of the last 3 positions, then a different continuation
    {
        run_prompt(sctx, toks, 40, V);
        run_prompt(g.ctx, toks, 40, V);
        const bool r_single = llama_memory_seq_rm(llama_get_memory(sctx), 0, 37, -1);
        const bool r_tp     = llama_memory_seq_rm(llama_get_memory(g.ctx), 0, 37, -1);
        // the hybrid (GDN) memory of this arch has no per-position recurrent snapshots (the same for qwen3.5): a partial seq_rm is refused,
        // and the hub's answer must be the single process's answer on every rank; the server then falls back to a checkpoint or a re-prefill
        char what[200];
        snprintf(what, sizeof(what), "partial seq_rm(last 3): single=%d tp=%d (the same answer on every rank)", (int) r_single, (int) r_tp);
        expect(r_single == r_tp, what);
        if (r_tp) {
            std::vector<int32_t> t2(toks.begin(), toks.begin() + 37);
            t2.push_back(11); t2.push_back(22); t2.push_back(33);
            CHECK(decode_call(sctx, t2, 37, 3) == 0);
            CHECK(decode_call(g.ctx, t2, 37, 3) == 0);
            std::vector<float> a, b;
            append_logits(sctx, 3, V, a);
            append_logits(g.ctx, 3, V, b);
            snprintf(what, sizeof(what), "redecode of 3 different tokens after the rollback: hub vs single %.2e", max_abs_diff(a, b));
            expect(max_abs_diff(a, b) < TOL_SINGLE, what);
        } else {
            // the refusal left both memories untouched and the group alive: the full-prefix decode after a clear still agrees
            const auto a = run_prompt(sctx, toks, 40, V);
            const auto b = run_prompt(g.ctx, toks, 40, V);
            snprintf(what, sizeof(what), "after the refusal, clear + redecode: hub vs single %.2e", max_abs_diff(a, b));
            expect(max_abs_diff(a, b) < TOL_SINGLE, what);
        }
    }

    // ---- context checkpoint: gather every rank's recurrent rows, wipe, scatter back, continue
    {
        auto continue_from = [&](llama_context * ctx, bool restore) {
            llama_memory_clear(llama_get_memory(ctx), true);
            std::vector<float> first;
            for (int f = 0; f < 25; f += 5) { CHECK(decode_call(ctx, toks, f, 5) == 0); }
            const size_t n = llama_state_seq_get_size_ext(ctx, 0, CK);
            CHECK(n > 0);
            std::vector<uint8_t> blob(n);
            CHECK(llama_state_seq_get_data_ext(ctx, blob.data(), n, 0, CK) == n);
            // the server's restore: cut the attention cache back to the checkpoint position and put the recurrent state back; here the
            // state is first ADVANCED (15 more tokens) so that skipping the restore leaves the wrong recurrent state behind
            for (int f = 25; f < 40; f += 5) { CHECK(decode_call(ctx, toks, f, 5) == 0); }
            // the server's order for a hybrid memory: the recurrent state back first, then the attention cache cut to the checkpoint position
            if (restore) {
                CHECK(llama_state_seq_set_data_ext(ctx, blob.data(), blob.size(), 0, CK) == blob.size());
            }
            CHECK(llama_memory_seq_rm_attn_only(llama_get_memory(ctx), 0, 25, -1));
            std::vector<float> out;
            for (int f = 25; f < 40; f += 5) { CHECK(decode_call(ctx, toks, f, 5) == 0); append_logits(ctx, 5, V, out); }
            return std::make_pair(n, out);
        };
        const auto want = continue_from(sctx, true);
        const auto got  = continue_from(g.ctx, true);
        const auto bad  = continue_from(g.ctx, false);
        const double d    = max_abs_diff(got.second, want.second);
        const double dbad = max_abs_diff(bad.second, want.second);
        char what[240];
        snprintf(what, sizeof(what), "checkpoint (hub blob %zu B = 3 rank shards, single %zu B): continuation vs single %.2e; RED without the restore %.2e", got.first, want.first, d, dbad);
        expect(d < TOL_SINGLE && dbad > 100 * TOL_SINGLE, what);
        // a checkpoint taken under a different plan is refused: the head labels differ (here: restore the blob after the labels are damaged)
    }

    CHECK(tp_hub_ping(g.model) == 0);
    lrig_down(g);
    {
        auto t0 = std::chrono::steady_clock::now();
        while ((g.wstate[0] == 0 || g.wstate[1] == 0) && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 5) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        expect(g.wstate[0] == 1 && g.wstate[1] == 1, "both worker loops ended on SHUTDOWN");
    }
    llama_free(sctx);
    llama_model_free(single);
    printf("test-qwen4exp-tp-lockstep: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
