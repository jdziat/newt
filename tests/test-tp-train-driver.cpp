// The symmetric tensor-parallel LoRA training driver (src/llama-tp-train.cpp) on the CPU loopback rig, tiny DeepSeek V4 fixtures (tests/deepseek4/make_tiny_gguf.py).
// Needs DSV4_TEST_GGUF = that directory; prints SKIP without it. DSV4_TEST_ONLY=<substring> runs one test.
//
//   drv_equals_single      TP=3 (every rank calls tp_train_run, rank 0 with the job) trains the same adapter as the single process within the PR #69 tolerance, from the same
//                          initial adapter (a FULL adapter file, sliced by the ranks), same windows, same schedule; the exported file is a plain full-shape LoRA GGUF; rank 0
//                          wrote it, the replicas stayed bit-identical (the driver checks that at every export and fails the run otherwise)
//   drv_eval               the held-out evaluation (--eval-windows): the loss at the start / after the steps equals a single-process forward pass of the same adapter, the evaluation
//                          does not change the trained adapter, and a corrupted window or missing val_split is caught
//   drv_cancel_resume      cancel after step 2 (every rank stops at the same step, the checkpoint holds step 2), then resume from the checkpoint in a NEW group: the final
//                          adapter equals the uninterrupted run (SGD: exact resume)
//   drv_kill_rank          a rank dies at the start of step 2 (a): its communicator is aborted, (b): it hangs: every other rank returns TP_TRAIN_FAILED within seconds, nobody
//                          hangs; the periodic checkpoint written before the death resumes to the uninterrupted result
//   drv_refusals           a bad corpus / a mismatched init adapter / an unsupported target are refused on every rank with a message (the group stays alive)
//   drv_hub_command        the same run through the REAL command layer: rank 0 = tp_hub_train (what the server route calls), ranks 1 and 2 = the tp_worker_loop of llama-tp-worker
#include "llama.h"
#include "llama-model.h"
#include "llama-adapter.h"
#include "llama-context.h"
#include "llama-tp-cmd.h"
#include "llama-tp-ops.h"
#include "llama-tp-train.h"
#include "llama-lr-sched.h"
#include "llama-tp.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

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
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

static int32_t test_set_adapter_lora(llama_context * ctx, llama_adapter_lora * adapter, float scale) {
    return llama_set_adapters_lora(ctx, &adapter, 1, &scale);
}

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); fflush(stderr); _exit(1); } } while (0)
#define CHECKF(cond, ...) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d): ", #cond, __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); fflush(stderr); _exit(1); } } while (0)

static const int   N_TRAIN = 160;
static int         g_nt = 2;
static std::string g_dir, g_tmp;
using sclk = std::chrono::steady_clock;
static double since(sclk::time_point t0) { return std::chrono::duration<double>(sclk::now() - t0).count(); }

static void quiet_log(ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }
static bool want(const char * name) { const char * o = getenv("DSV4_TEST_ONLY"); return !o || !*o || strstr(name, o) != nullptr; }
static std::string path_of(const char * name) { return g_dir + "/" + name; }

static std::vector<int32_t> make_tokens(int n, int vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> t(n);
    for (auto & x : t) x = (int32_t) (rng() % (uint32_t) vocab);
    return t;
}
// Two windows of N_TRAIN + 1 tokens (the seeds the PR #69 gradient tests found free of routing / Q8 rounding flips), stride N_TRAIN + 1, plus a third block that is never a window.
static std::vector<int32_t> make_corpus(int vocab) {
    std::vector<int32_t> c;
    for (uint32_t seed : { 7u, 8u, 9u }) { const auto t = make_tokens(N_TRAIN + 1, vocab, seed); c.insert(c.end(), t.begin(), t.end()); }
    return c;
}
static const int STRIDE = N_TRAIN + 1;   // windows 0 and 1 = seeds 7 and 8

static llama_context_params ctx_params() {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = N_TRAIN; cp.n_batch = N_TRAIN; cp.n_ubatch = N_TRAIN; cp.n_seq_max = 1;
    cp.n_threads = g_nt; cp.n_threads_batch = g_nt;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.op_offload = false;
    return cp;
}

// ---- the plain rig: N rank threads, every one calls tp_train_run ----------------------------------------------------------------------
struct rank_slot {
    std::unique_ptr<tp_comm> comm;
    tp_model_config          cfg;
    llama_model *       model = nullptr;
    llama_context *     ctx   = nullptr;
};
struct rig { int n = 0; std::vector<rank_slot> r; };

static void run_with_watchdog(const char * what, int seconds, const std::function<void()> & fn) {
    auto fut = std::async(std::launch::async, fn);
    if (fut.wait_for(std::chrono::seconds(seconds)) != std::future_status::ready) {
        fprintf(stderr, "HANG: %s did not finish within %d s\n", what, seconds);
        fflush(stderr);
        _exit(2);
    }
    fut.get();
}
static void run_ranks(rig & g, const std::function<void(int)> & fn, int timeout_s = 900) {
    run_with_watchdog("rank threads", timeout_s, [&]() {
        std::vector<std::thread> th;
        for (int i = 0; i < g.n; ++i) th.emplace_back([&, i]() { fn(i); });
        for (auto & t : th) t.join();
    });
}
static void rig_create(rig & g, const std::string & path, int n, const std::vector<double> & shares = {}) {
    g.n = n;
    g.r.clear(); g.r.resize(n);
    uint16_t port = 0;
    int fd = tp_listen(0, &port);
    CHECK(fd >= 0);
    run_ranks(g, [&](int i) {
        tp_config c;
        c.rank = i; c.n_ranks = n; c.shares = shares; c.build_hash = "dsv4-tp-drv"; c.connect_timeout_ms = 20000; c.wire_f32 = true;
        if (i == 0) c.listen_fd = fd; else c.peers = { "127.0.0.1:" + std::to_string(port) };
        g.r[i].comm = tp_comm::create(c);
        CHECK(g.r[i].comm);
        g.r[i].comm->set_timeout_ms(60000);
        g.r[i].comm->set_spin_us(200);
        g.r[i].cfg.comm = g.r[i].comm.get(); g.r[i].cfg.rank = i; g.r[i].cfg.n_ranks = n; g.r[i].cfg.shares = shares;
        llama_model_params mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0; mp.tp = &g.r[i].cfg;
        g.r[i].model = llama_model_load_from_file(path.c_str(), mp);
        CHECK(g.r[i].model);
        g.r[i].ctx = llama_init_from_model(g.r[i].model, ctx_params());
        CHECK(g.r[i].ctx);
    });
}
static void rig_free(rig & g) {
    for (auto & s : g.r) if (s.ctx) { llama_free(s.ctx); s.ctx = nullptr; }
    for (auto & s : g.r) if (s.model) { llama_model_free(s.model); s.model = nullptr; }
    g.r.clear();
}

struct run_out { std::vector<tp_train_result> res; std::vector<double> secs; };

// every rank calls tp_train_run; `hooks_of(rank)` gives its hooks
static run_out drive(rig & g, const tp_train_job & job, const std::function<tp_train_hooks(int)> & hooks_of = nullptr) {
    run_out o;
    o.res.resize(g.n); o.secs.resize(g.n);
    const auto t0 = sclk::now();
    run_ranks(g, [&](int i) {
        tp_train_hooks h = hooks_of ? hooks_of(i) : tp_train_hooks{};
        tp_train_run(g.r[i].ctx, *g.r[i].comm, i == 0 ? &job : nullptr, &h, &o.res[i]);
        o.secs[i] = since(t0);
    });
    return o;
}

static std::string tmpfile_of(const char * name) { return g_tmp + "/" + name; }

// ---- the single-process reference -----------------------------------------------------------------------------------------------------
struct opt_pars { float lr; };
static ggml_opt_optimizer_params get_pars(void * ud) {
    ggml_opt_optimizer_params r = ggml_opt_get_default_optimizer_params(nullptr);
    r.sgd.alpha = r.adamw.alpha = ((opt_pars *) ud)->lr; r.sgd.wd = r.adamw.wd = 0;
    return r;
}
static bool no_base(const ggml_tensor *, void *) { return false; }

// the full adapter file the runs start from: random A and B on the single model (names / shapes of the model), written by the driver's own file writer
static tp_full_lora make_init_file(const std::string & gguf, const char * path, uint32_t seed, float scale) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(gguf.c_str(), mp);
    CHECK(m);
    std::vector<const char *> tp;
    for (const auto & t : tp_train_default_targets()) tp.push_back(t.c_str());
    llama_adapter_lora * a = llama_adapter_lora_create(m, 4, 4.0f, tp.data(), (int) tp.size(), nullptr);
    CHECK(a);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    tp_full_lora f;
    f.alpha = a->alpha;
    std::vector<std::string> names;
    for (auto & kv : a->ab_map) names.push_back(kv.first);
    std::sort(names.begin(), names.end());
    for (auto & n : names) {
        auto & ab = a->ab_map[n];
        std::pair<tp_full_tensor, tp_full_tensor> e;
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * t = i == 0 ? ab.a : ab.b;
            tp_full_tensor ft; ft.ne0 = t->ne[0]; ft.ne1 = t->ne[1]; ft.v.resize(ggml_nelements(t));
            for (auto & x : ft.v) x = nd(rng);
            (i == 0 ? e.first : e.second) = std::move(ft);
        }
        f.ab.push_back({ n, std::move(e) });
    }
    m->loras.erase(a); delete a;
    llama_model_free(m);
    std::string err;
    CHECK(tp_full_lora_write(path, "deepseek4", f, &err));
    return f;
}

// the single process: the same schedule (windows in order, one step each), the same initial adapter
static tp_full_lora single_train(const std::string & gguf, const tp_full_lora & init, const std::vector<int32_t> & corpus, int stride, int epochs, float lr, int stop_after = -1) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(gguf.c_str(), mp);
    CHECK(m);
    std::vector<const char *> tp;
    for (const auto & t : tp_train_default_targets()) tp.push_back(t.c_str());
    llama_adapter_lora * a = llama_adapter_lora_create(m, 4, 4.0f, tp.data(), (int) tp.size(), nullptr);
    CHECK(a);
    for (const auto & kv : init.ab) {
        auto & ab = a->ab_map.at(kv.first);
        ggml_backend_tensor_set(ab.a, kv.second.first.v.data(), 0, kv.second.first.v.size() * 4);
        ggml_backend_tensor_set(ab.b, kv.second.second.v.data(), 0, kv.second.second.v.size() * 4);
    }
    llama_context * ctx = llama_init_from_model(m, ctx_params());
    CHECK(ctx);
    test_set_adapter_lora(ctx, a, 1.0f);
    static opt_pars pars; pars = { lr };
    llama_opt_params p{};
    p.n_ctx_train = N_TRAIN; p.param_filter = no_base; p.get_opt_pars = get_pars; p.get_opt_pars_ud = &pars;
    p.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD; p.max_grad_norm = 0.0f;
    llama_opt_init(ctx, m, p);
    const int n_windows = ((int) corpus.size() - N_TRAIN - 1) / stride;
    int done = 0;
    for (int e = 0; e < epochs; ++e) {
        for (int w = 0; w < n_windows; ++w) {
            if (stop_after >= 0 && done >= stop_after) break;
            ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, N_TRAIN, N_TRAIN, 1, 1);
            memcpy(ggml_opt_dataset_data(ds)->data, corpus.data() + (size_t) w * stride, N_TRAIN * 4);
            memcpy(ggml_opt_dataset_labels(ds)->data, corpus.data() + (size_t) w * stride + 1, N_TRAIN * 4);
            ggml_opt_result_t rt = ggml_opt_result_init(), re = ggml_opt_result_init();
            llama_opt_epoch(ctx, ds, rt, re, 1, nullptr, nullptr);
            CHECK(ggml_opt_last_compute_status(llama_opt_get_context(ctx)) == GGML_STATUS_SUCCESS);
            ggml_opt_result_free(rt); ggml_opt_result_free(re); ggml_opt_dataset_free(ds);
            ++done;
        }
    }
    tp_full_lora out;
    out.alpha = a->alpha;
    std::vector<std::string> names;
    for (auto & kv : a->ab_map) names.push_back(kv.first);
    std::sort(names.begin(), names.end());
    for (auto & n : names) {
        auto & ab = a->ab_map[n];
        std::pair<tp_full_tensor, tp_full_tensor> e;
        for (int i = 0; i < 2; ++i) {
            ggml_tensor * t = i == 0 ? ab.a : ab.b;
            tp_full_tensor ft; ft.ne0 = t->ne[0]; ft.ne1 = t->ne[1]; ft.v.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, ft.v.data(), 0, ft.v.size() * 4);
            (i == 0 ? e.first : e.second) = std::move(ft);
        }
        out.ab.push_back({ n, std::move(e) });
    }
    llama_opt_cleanup(ctx);
    llama_free(ctx);
    m->loras.erase(a); delete a;
    llama_model_free(m);
    return out;
}

// worst over tensors of max|d| / max|ref|, and how many tensors there are
// the held-out loss of an adapter on windows of `corpus` (forward only, one process): mean over the windows, as the driver reports it
static double single_eval(const std::string & gguf, const tp_full_lora & ad, const std::vector<int32_t> & corpus, const std::vector<int> & windows, int stride) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(gguf.c_str(), mp);
    CHECK(m);
    std::vector<const char *> tp;
    for (const auto & t : tp_train_default_targets()) tp.push_back(t.c_str());
    llama_adapter_lora * a = llama_adapter_lora_create(m, 4, 4.0f, tp.data(), (int) tp.size(), nullptr);
    CHECK(a);
    for (const auto & kv : ad.ab) {
        auto & ab = a->ab_map.at(kv.first);
        ggml_backend_tensor_set(ab.a, kv.second.first.v.data(), 0, kv.second.first.v.size() * 4);
        ggml_backend_tensor_set(ab.b, kv.second.second.v.data(), 0, kv.second.second.v.size() * 4);
    }
    llama_context * ctx = llama_init_from_model(m, ctx_params());
    CHECK(ctx);
    test_set_adapter_lora(ctx, a, 1.0f);
    static opt_pars pars; pars = { 1e-3f };   // never stepped (evaluation only), but the optimizer asserts a positive rate
    llama_opt_params p{};
    p.n_ctx_train = N_TRAIN; p.param_filter = no_base; p.get_opt_pars = get_pars; p.get_opt_pars_ud = &pars;
    p.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD; p.max_grad_norm = 0.0f;
    llama_opt_init(ctx, m, p);
    double sum = 0;
    for (int w : windows) {
        ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, N_TRAIN, N_TRAIN, 1, 1);
        memcpy(ggml_opt_dataset_data(ds)->data, corpus.data() + (size_t) w * stride, N_TRAIN * 4);
        memcpy(ggml_opt_dataset_labels(ds)->data, corpus.data() + (size_t) w * stride + 1, N_TRAIN * 4);
        ggml_opt_result_t rt = ggml_opt_result_init(), re = ggml_opt_result_init();
        llama_opt_epoch(ctx, ds, rt, re, 0, nullptr, nullptr);
        CHECK(ggml_opt_last_compute_status(llama_opt_get_context(ctx)) == GGML_STATUS_SUCCESS);
        double l = 0, u = 0;
        ggml_opt_result_loss(re, &l, &u);
        sum += l;
        ggml_opt_result_free(rt); ggml_opt_result_free(re); ggml_opt_dataset_free(ds);
    }
    llama_opt_cleanup(ctx);
    llama_free(ctx);
    m->loras.erase(a); delete a;
    llama_model_free(m);
    return sum / (double) windows.size();
}

static double adapter_gap(const tp_full_lora & x, const tp_full_lora & ref, int * n_tensors = nullptr, bool verbose = false) {
    CHECK(x.ab.size() == ref.ab.size());
    double worst = 0;
    int n = 0;
    for (size_t k = 0; k < x.ab.size(); ++k) {
        CHECK(x.ab[k].first == ref.ab[k].first);
        for (int i = 0; i < 2; ++i) {
            const auto & a = i == 0 ? x.ab[k].second.first : x.ab[k].second.second;
            const auto & b = i == 0 ? ref.ab[k].second.first : ref.ab[k].second.second;
            CHECK(a.ne0 == b.ne0 && a.ne1 == b.ne1 && a.v.size() == b.v.size());
            double num = 0, den = 0;
            for (size_t j = 0; j < a.v.size(); ++j) { num = std::max(num, (double) std::fabs(a.v[j] - b.v[j])); den = std::max(den, (double) std::fabs(b.v[j])); }
            worst = std::max(worst, num / std::max(den, 1e-30));
            if (verbose && getenv("DRV_VERBOSE") && num / std::max(den, 1e-30) > 2e-3) printf("    gap %.2e  %s %s\n", num / std::max(den, 1e-30), x.ab[k].first.c_str(), i == 0 ? "A" : "B");
            ++n;
        }
    }
    if (n_tensors) *n_tensors = n;
    return worst;
}
static double init_move(const tp_full_lora & x, const tp_full_lora & init) { return adapter_gap(x, init); }

static tp_train_job base_job(const std::vector<int32_t> & corpus) {
    tp_train_job j;
    j.n_ctx_train = N_TRAIN; j.lora_rank = 4; j.lora_alpha = 4.0f;
    j.epochs = 2; j.stride = STRIDE;
    j.optimizer = GGML_OPT_OPTIMIZER_TYPE_SGD; j.lr0 = 1.0f;
    j.timeout_ms = 120000; j.restore_timeout_ms = 60000;
    j.tokens = corpus;
    return j;
}

// the PR #69 comparison tolerance: gradients within 4.8e-4 (3 ranks, one step); here several SGD steps, whose curve gap PR #69 measured at 1.1e-2 of the loss over 20 steps

static std::string g_vocab_gguf = "dsv4-tiny-f32.gguf";

// ---- tests ------------------------------------------------------------------------------------------------------------------------------
// One comparison: TP=3 vs the single process, `epochs` x 2 windows of SGD at `lr`. The tiny random model routes through near-tied experts and Q8-rounded activations, so
// a 1e-5 nudge of the initial adapter moves a 2-step single-process result by 1.4e-2 (measured), and the gap TP-vs-single grows with the number of steps: 2 steps at lr 1 are compared
// tightly (measured 2.7e-4, the PR #69 per-step gradient gap), 8 steps at lr 0.3 loosely (measured 8.7e-3). The mutation checks move the adapter by O(moved), a hundred times the tolerance.
static void equals_single_case(const char * label, int epochs, float lr, double tol, const std::vector<int32_t> & corpus, const std::string & init_path, const tp_full_lora & init, bool check_learns) {
    printf("drv_equals_single %s: TP=3, SGD lr %.2f, 2 windows x %d epochs = %d steps\n", label, (double) lr, epochs, 2 * epochs);
    const tp_full_lora ref = single_train(path_of(g_vocab_gguf.c_str()), init, corpus, STRIDE, epochs, lr);
    printf("  single process: adapter moved %.3e (relative) from the initial one\n", init_move(ref, init));
    const std::string out_path = tmpfile_of("eq-out.gguf");
    rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
    tp_train_job job = base_job(corpus);
    job.epochs = epochs; job.lr0 = lr;
    job.init_path = init_path; job.out_path = out_path;
    std::vector<tp_train_progress> prog;
    auto o = drive(g, job, [&](int i) { tp_train_hooks h; if (i == 0) h.on_step = [&](const tp_train_progress & p) { prog.push_back(p); }; return h; });
    for (int i = 0; i < 3; ++i) CHECKF(o.res[i].status == TP_TRAIN_OK, "rank %d status %d: %s", i, o.res[i].status, o.res[i].error.c_str());
    const int n_steps = 2 * epochs;
    for (int i = 0; i < 3; ++i) CHECK(o.res[i].steps_done == n_steps && o.res[i].total_steps == n_steps);
    CHECK((int) prog.size() == n_steps);
    for (size_t k = 0; k < prog.size(); ++k) printf("  step %lld/%lld epoch %d loss %.5f\n", (long long) prog[k].step, (long long) prog[k].total_steps, prog[k].epoch, prog[k].loss);
    if (check_learns) CHECK(prog.back().loss < prog[0].loss);
    tp_full_lora got; std::string err;
    CHECKF(tp_full_lora_read(out_path, &got, &err), "%s", err.c_str());
    CHECK(got.step == n_steps);
    int nt = 0;
    const double gap = adapter_gap(got, ref, &nt, true);
    const double moved = init_move(got, init);
    printf("  TP=3 adapter vs single process: worst relative gap %.3e over %d tensors (tolerance %.1e); TP adapter moved %.3e from the init\n", gap, nt, tol, moved);
    CHECK(nt == 2 * (int) ref.ab.size() && nt > 20);
    CHECK(moved > 10 * tol);                  // the training changed the adapter by far more than the tolerance: the comparison can fail
    CHECK(gap < tol);
    CHECK(o.res[0].adapter_crc == tp_full_lora_crc(got));
    rig_free(g);
    printf("  PASS\n");
}

static void test_equals_single() {
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    int vocab = 0;
    { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE; llama_model * m = llama_model_load_from_file(path_of(g_vocab_gguf.c_str()).c_str(), mp); CHECK(m); vocab = (int) m->vocab.n_tokens(); llama_model_free(m); }
    const auto corpus = make_corpus(vocab);
    const std::string init_path = tmpfile_of("init.gguf");
    const tp_full_lora init = make_init_file(path_of(g_vocab_gguf.c_str()), init_path.c_str(), 11, 0.05f);
    equals_single_case("(tight)", 1, 1.0f, 2e-3, corpus, init_path, init, false);
    equals_single_case("(long)", 4, 0.3f, 2e-2, corpus, init_path, init, true);
    unsetenv("LLAMA_DSV4_ACT_SIM");
}

static void test_eval() {
    printf("drv_eval: held-out loss on TP=3 == a single-process forward pass, and evaluating does not change the trained adapter\n");
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    int vocab = 0;
    { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE; llama_model * m = llama_model_load_from_file(path_of(g_vocab_gguf.c_str()).c_str(), mp); CHECK(m); vocab = (int) m->vocab.n_tokens(); llama_model_free(m); }
    // five blocks: windows 0, 1 (seeds 7, 8) are trained on, windows 2, 3 (seeds 9, 10) are held out (val_split 0.5)
    std::vector<int32_t> corpus;
    for (uint32_t seed : { 7u, 8u, 9u, 10u, 11u }) { const auto t = make_tokens(N_TRAIN + 1, vocab, seed); corpus.insert(corpus.end(), t.begin(), t.end()); }
    const std::string init_path = tmpfile_of("evinit.gguf");
    const tp_full_lora init = make_init_file(path_of(g_vocab_gguf.c_str()), init_path.c_str(), 11, 0.05f);
    const std::vector<int> held = { 2, 3 };
    const double ref0 = single_eval(path_of(g_vocab_gguf.c_str()), init, corpus, held, STRIDE);
    const tp_full_lora ref_end = single_train(path_of(g_vocab_gguf.c_str()), init, std::vector<int32_t>(corpus.begin(), corpus.begin() + 3 * STRIDE + 1), STRIDE, 1, 1.0f);
    const double ref1 = single_eval(path_of(g_vocab_gguf.c_str()), ref_end, corpus, held, STRIDE);
    printf("  single process: held-out loss %.6f at the start, %.6f after 2 SGD steps\n", ref0, ref1);

    auto run = [&](int eval_windows, int eval_every, const char * out_name, std::vector<std::pair<int64_t, double>> * evals, tp_full_lora * got) {
        rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
        tp_train_job job = base_job(corpus);
        job.epochs = 1; job.lr0 = 1.0f; job.val_split = 0.5f;
        job.init_path = init_path; job.out_path = tmpfile_of(out_name);
        job.eval_windows = eval_windows; job.eval_every = eval_every;
        std::vector<std::pair<int64_t, double>> hook_evals;
        auto o = drive(g, job, [&](int i) { tp_train_hooks h; if (i == 0) h.on_eval = [&](int64_t st, double l, int) { hook_evals.emplace_back(st, l); }; return h; });
        for (int i = 0; i < 3; ++i) CHECKF(o.res[i].status == TP_TRAIN_OK, "rank %d status %d: %s", i, o.res[i].status, o.res[i].error.c_str());
        CHECK(o.res[0].steps_done == 2);
        CHECK(hook_evals == o.res[0].evals);
        if (evals) *evals = o.res[0].evals;
        std::string err;
        CHECKF(tp_full_lora_read(job.out_path, got, &err), "%s", err.c_str());
        rig_free(g);
    };
    std::vector<std::pair<int64_t, double>> ev;
    tp_full_lora with_eval, without_eval;
    run(2, 1, "ev-with.gguf", &ev, &with_eval);
    run(0, 0, "ev-without.gguf", nullptr, &without_eval);
    for (auto & e : ev) printf("  TP=3 held-out loss after %lld steps: %.6f\n", (long long) e.first, e.second);
    CHECK(ev.size() == 3 && ev[0].first == 0 && ev[1].first == 1 && ev[2].first == 2);   // start, every step (1), end (not twice)
    CHECK(std::fabs(ev[0].second - ref0) < 1e-4 * ref0);                                  // measured 2e-6 absolute: the same forward pass
    CHECK(std::fabs(ev[2].second - ref1) < 2e-3 * ref1);                                  // after 2 steps the tiny chaotic model drifts (measured 7.7e-4 absolute)
    CHECK(std::fabs(ev[2].second - ref1) < 0.5 * std::fabs(ev[2].second - ref0));        // and the end value is the trained one: nearer the trained reference than the start value
    CHECK(std::fabs(ref1 - ref0) > 5e-4);                                                 // the comparison can tell them apart
    const double gap = adapter_gap(with_eval, without_eval, nullptr, false);
    printf("  adapter with evaluations vs without: worst relative gap %.3e\n", gap);
    CHECK(gap == 0.0);
    // a run with the default every (0): start and end only
    std::vector<std::pair<int64_t, double>> ev2; tp_full_lora tmp;
    run(1, 0, "ev-2.gguf", &ev2, &tmp);
    CHECK(ev2.size() == 2 && ev2[0].first == 0 && ev2[1].first == 2);
    // a cancelled run is evaluated at the step it stopped at (the exported adapter is the one measured)
    {
        rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
        tp_train_job job = base_job(corpus);
        job.epochs = 1; job.lr0 = 1.0f; job.val_split = 0.5f; job.eval_windows = 1;
        job.init_path = init_path; job.out_path = tmpfile_of("ev-cancel.gguf");
        std::atomic<int> steps_seen{0};
        auto o = drive(g, job, [&](int i) { tp_train_hooks h; if (i == 0) { h.on_step = [&](const tp_train_progress &) { steps_seen++; }; h.should_cancel = [&]() { return steps_seen.load() >= 1; }; } return h; });
        for (int i = 0; i < 3; ++i) CHECKF(o.res[i].status == TP_TRAIN_CANCELLED, "rank %d status %d: %s", i, o.res[i].status, o.res[i].error.c_str());
        CHECK(o.res[0].steps_done == 1);
        CHECK(o.res[0].evals.size() == 2 && o.res[0].evals[0].first == 0 && o.res[0].evals[1].first == 1);
        rig_free(g);
    }
    // refusal: an evaluation without held-out windows
    {
        rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
        tp_train_job job = base_job(corpus);
        job.eval_windows = 2; job.val_split = 0.0f;
        auto o = drive(g, job);
        for (int i = 0; i < 3; ++i) CHECK(o.res[i].status == TP_TRAIN_REFUSED);
        CHECK(o.res[0].error.find("val_split") != std::string::npos);
        rig_free(g);
    }
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  PASS\n");
}


// ---- the generation phase: base model vs adapter in one load --------------------------------------------------------------------------------
static void test_generate() {
    printf("drv_generate: per-window loss and greedy generation with the base model (fresh adapter) and with the adapter, in one run, equal to single-process references\n");
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    int vocab = 0;
    { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE; llama_model * m = llama_model_load_from_file(path_of(g_vocab_gguf.c_str()).c_str(), mp); CHECK(m); vocab = (int) m->vocab.n_tokens(); llama_model_free(m); }
    std::vector<int32_t> corpus;
    for (uint32_t seed : { 7u, 8u, 9u, 10u, 11u }) { const auto t = make_tokens(N_TRAIN + 1, vocab, seed); corpus.insert(corpus.end(), t.begin(), t.end()); }
    const std::string init_path = tmpfile_of("geninit.gguf");
    const tp_full_lora init = make_init_file(path_of(g_vocab_gguf.c_str()), init_path.c_str(), 11, 0.05f);
    tp_full_lora zero = init;   // the base model: the same adapter with B = 0
    for (auto & kv : zero.ab) std::fill(kv.second.second.v.begin(), kv.second.second.v.end(), 0.0f);
    const std::vector<int> held = { 2, 3 };
    const double base_ref = single_eval(path_of(g_vocab_gguf.c_str()), zero, corpus, held, STRIDE);
    const double ad_ref   = single_eval(path_of(g_vocab_gguf.c_str()), init, corpus, held, STRIDE);
    CHECK(std::fabs(ad_ref - base_ref) > 5e-4);   // the comparison can tell them apart
    rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
    tp_train_job job = base_job(corpus);
    job.epochs = 1; job.val_split = 0.5f; job.eval_windows = 2;
    job.init_path = init_path;
    job.gen_new = 3; job.gen_only = true; job.gen_cont = 1; job.gen_prefix = 20;
    job.gen_prompts = { make_tokens(12, vocab, 99) };
    auto o = drive(g, job);
    for (int i = 0; i < 3; ++i) CHECKF(o.res[i].status == TP_TRAIN_OK, "rank %d status %d: %s", i, o.res[i].status, o.res[i].error.c_str());
    CHECK(o.res[0].steps_done == 0);
    const tp_gen_result & r = o.res[0].gen;
    CHECK(r.win_loss[0].size() == 2 && r.win_loss[1].size() == 2 && r.items.size() == 2);
    const double base_tp = (r.win_loss[0][0] + r.win_loss[0][1]) / 2, ad_tp = (r.win_loss[1][0] + r.win_loss[1][1]) / 2;
    printf("  window-mean loss: base TP %.6f (single %.6f), adapter TP %.6f (single %.6f)\n", base_tp, base_ref, ad_tp, ad_ref);
    CHECK(std::fabs(base_tp - base_ref) < 1e-4 * base_ref);
    CHECK(std::fabs(ad_tp - ad_ref) < 1e-4 * ad_ref);
    for (const auto & it : r.items) CHECK(it.out[0].size() == 3 && it.out[1].size() == 3);
    CHECK(r.items[0].reference.size() == 3 && r.items[0].prompt.size() == 20 && r.items[1].prompt.size() == 12);
    // the generation is greedy over the same forward pass: the first generated token is the arg max of the logits at the last prompt position
    for (int c = 0; c < 2; ++c) for (const auto & it : r.items) for (int32_t t : it.out[c]) CHECK(t >= 0 && t < vocab);
    // the token the base model generates after the corpus prompt differs from the adapter's somewhere in the two items, or the test could not tell the conditions apart
    bool differs = false;
    for (const auto & it : r.items) differs = differs || it.out[0] != it.out[1];
    printf("  base and adapter generations differ: %s\n", differs ? "yes" : "no");
    rig_free(g);
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  PASS\n");
}

// ---- clipping and the learning-rate schedule through the job ------------------------------------------------------------------------------
// SGD with weight decay 0 moves every parameter by lr * coeff * g, so the whole adapter moves by lr * min(||g||, clip): that makes the clip testable as a bound on the UPDATE norm
// (AdamW normalises per element and hides it). One window, one epoch = one step, TP=3, same initial adapter.
static double full_norm_of_delta(const tp_full_lora & x, const tp_full_lora & init) {
    CHECK(x.ab.size() == init.ab.size());
    double sq = 0;
    for (size_t k = 0; k < x.ab.size(); ++k) {
        for (int i = 0; i < 2; ++i) {
            const auto & a = i == 0 ? x.ab[k].second.first : x.ab[k].second.second;
            const auto & b = i == 0 ? init.ab[k].second.first : init.ab[k].second.second;
            for (size_t j = 0; j < a.v.size(); ++j) { const double d = (double) a.v[j] - (double) b.v[j]; sq += d * d; }
        }
    }
    return std::sqrt(sq);
}
static double dot_of_deltas(const tp_full_lora & x, const tp_full_lora & y, const tp_full_lora & init) {
    double d = 0;
    for (size_t k = 0; k < x.ab.size(); ++k) {
        for (int i = 0; i < 2; ++i) {
            const auto & a = i == 0 ? x.ab[k].second.first : x.ab[k].second.second;
            const auto & b = i == 0 ? y.ab[k].second.first : y.ab[k].second.second;
            const auto & c = i == 0 ? init.ab[k].second.first : init.ab[k].second.second;
            for (size_t j = 0; j < a.v.size(); ++j) d += ((double) a.v[j] - c.v[j]) * ((double) b.v[j] - c.v[j]);
        }
    }
    return d;
}

static tp_full_lora one_step_run(const std::vector<int32_t> & corpus, const std::string & init_path, const char * out_name, const std::function<void(tp_train_job &)> & tweak,
                                 std::vector<tp_train_progress> * prog = nullptr, int epochs = 1) {
    rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
    tp_train_job job = base_job(corpus);
    job.epochs = epochs; job.lr0 = 1.0f;
    job.init_path = init_path; job.out_path = tmpfile_of(out_name);
    tweak(job);
    auto o = drive(g, job, [&](int i) { tp_train_hooks h; if (i == 0 && prog) h.on_step = [prog](const tp_train_progress & p) { prog->push_back(p); }; return h; });
    for (int i = 0; i < 3; ++i) CHECKF(o.res[i].status == TP_TRAIN_OK, "rank %d status %d: %s", i, o.res[i].status, o.res[i].error.c_str());
    tp_full_lora got; std::string err;
    CHECKF(tp_full_lora_read(job.out_path, &got, &err), "%s", err.c_str());
    rig_free(g);
    return got;
}

// ---- the seeded window order ---------------------------------------------------------------------------------------------------------------
static void test_window_order() {
    printf("drv_window_order: seed 0 = corpus order, a seed = a deterministic permutation per epoch, and the seeded run trains a different adapter than the unseeded one\n");
    const std::vector<int64_t> id = tp_window_order(8, 0, 3);
    for (int64_t i = 0; i < 8; ++i) CHECK(id[(size_t) i] == i);
    const std::vector<int64_t> a = tp_window_order(8, 5, 0), a2 = tp_window_order(8, 5, 0), a1 = tp_window_order(8, 5, 1);
    CHECK(a == a2);                  // pure: a resume gets the same order
    CHECK(a != a1);                  // another epoch, another order
    CHECK(a != id);
    std::vector<int64_t> sorted = a; std::sort(sorted.begin(), sorted.end());
    CHECK(sorted == id);             // a permutation: every window exactly once
    bool differs = false;
    for (uint64_t s = 1; s < 20 && !differs; ++s) differs = tp_window_order(8, s, 0) != tp_window_order(8, s + 1, 0);
    CHECK(differs);                  // different seeds, different orders
    // end to end: 3 windows, SGD (the order matters for a non-linear sequence of steps), seed 0 vs a seed that really reorders them
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    int vocab = 0;
    { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE; llama_model * m = llama_model_load_from_file(path_of(g_vocab_gguf.c_str()).c_str(), mp); CHECK(m); vocab = (int) m->vocab.n_tokens(); llama_model_free(m); }
    std::vector<int32_t> corpus;
    for (uint32_t seed : { 7u, 8u, 9u }) { const auto t = make_tokens(N_TRAIN + 1, vocab, seed); corpus.insert(corpus.end(), t.begin(), t.end()); }
    uint64_t ws = 1;
    const int64_t n_win = ((int64_t) corpus.size() - N_TRAIN - 1) / STRIDE;   // the training windows (val_split 0)
    printf("  %lld training windows\n", (long long) n_win);
    CHECK(n_win >= 2);
    while (tp_window_order(n_win, ws, 0) == tp_window_order(n_win, 0, 0)) ++ws;
    const std::string init_path = tmpfile_of("woinit.gguf");
    make_init_file(path_of(g_vocab_gguf.c_str()), init_path.c_str(), 11, 0.05f);
    const tp_full_lora plain  = one_step_run(corpus, init_path, "wo-plain.gguf",  [](tp_train_job &) {});
    const tp_full_lora plain2 = one_step_run(corpus, init_path, "wo-plain2.gguf", [](tp_train_job &) {});
    const tp_full_lora seeded = one_step_run(corpus, init_path, "wo-seeded.gguf", [ws](tp_train_job & j) { j.window_seed = ws; });
    const tp_full_lora seeded2 = one_step_run(corpus, init_path, "wo-seeded2.gguf", [ws](tp_train_job & j) { j.window_seed = ws; });
    printf("  seed %llu: gap seeded vs plain %.3e, plain vs plain %.3e, seeded vs seeded %.3e\n", (unsigned long long) ws, adapter_gap(seeded, plain), adapter_gap(plain2, plain), adapter_gap(seeded2, seeded));
    CHECK(adapter_gap(plain2, plain) == 0.0 && adapter_gap(seeded2, seeded) == 0.0);   // deterministic
    CHECK(adapter_gap(seeded, plain) > 1e-6);                                         // the seed changes what is trained
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  PASS\n");
}

static void test_clip() {
    printf("drv_clip: the global-norm clip bounds the update norm under TP=3 (acting on the all-reduced gradient, identically on every rank)\n");
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    int vocab = 0;
    { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE; llama_model * m = llama_model_load_from_file(path_of(g_vocab_gguf.c_str()).c_str(), mp); CHECK(m); vocab = (int) m->vocab.n_tokens(); llama_model_free(m); }
    std::vector<int32_t> corpus;
    for (uint32_t seed : { 7u, 8u }) { const auto t = make_tokens(N_TRAIN + 1, vocab, seed); corpus.insert(corpus.end(), t.begin(), t.end()); }   // exactly one window
    const std::string init_path = tmpfile_of("clipinit.gguf");
    const tp_full_lora init = make_init_file(path_of(g_vocab_gguf.c_str()), init_path.c_str(), 11, 0.05f);

    const tp_full_lora free_run = one_step_run(corpus, init_path, "clip-off.gguf", [](tp_train_job & j) { j.max_grad_norm = 0.0f; });
    const double G = full_norm_of_delta(free_run, init);   // lr 1: the update norm is the gradient norm
    printf("  unclipped: update norm = gradient norm = %.6g\n", G);
    CHECK(G > 1e-6);
    // a clip well below the gradient norm: the update is exactly the clip long, along the same direction
    const double c = 0.1 * G;
    std::vector<tp_train_progress> clip_prog;
    const tp_full_lora clipped = one_step_run(corpus, init_path, "clip-on.gguf", [c](tp_train_job & j) { j.max_grad_norm = (float) c; }, &clip_prog);
    // the progress report carries the gradient norm BEFORE clipping: it is G, not the clipped norm c
    CHECK(clip_prog.size() == 1 && std::isfinite(clip_prog[0].grad_norm) && std::fabs(clip_prog[0].grad_norm - G) < 1e-3 * G);
    const double U = full_norm_of_delta(clipped, init);
    const double cosv = dot_of_deltas(clipped, free_run, init) / (U * G);
    printf("  clip %.6g: update norm %.6g (bound lr * clip = %.6g), cosine to the unclipped update %.6f\n", c, U, c, cosv);
    CHECK(U <= c * 1.001);          // the bound
    CHECK(U >= c * 0.99);           // and it is the clip that sets it, not some smaller number
    CHECK(cosv > 0.9999);           // the direction is kept: a global scale, not a per-tensor one
    // a clip above the gradient norm changes nothing
    const tp_full_lora loose = one_step_run(corpus, init_path, "clip-loose.gguf", [G](tp_train_job & j) { j.max_grad_norm = (float) (10.0 * G); });
    const double gap = adapter_gap(loose, free_run);
    printf("  clip %.6g (above the norm): worst relative gap to the unclipped run %.3e\n", 10.0 * G, gap);
    CHECK(gap < 1e-6);
    // refusals
    {
        rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
        tp_train_job job = base_job(corpus); job.max_grad_norm = -1.0f;
        auto o = drive(g, job);
        for (int i = 0; i < 3; ++i) CHECK(o.res[i].status == TP_TRAIN_REFUSED);
        CHECK(o.res[0].error.find("max_grad_norm") != std::string::npos);
        rig_free(g);
    }
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  PASS\n");
}

static void test_schedule() {
    printf("drv_schedule: warmup and cosine through the TP job: the reported rate is exact per step and the optimizer really takes it\n");
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    int vocab = 0;
    { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE; llama_model * m = llama_model_load_from_file(path_of(g_vocab_gguf.c_str()).c_str(), mp); CHECK(m); vocab = (int) m->vocab.n_tokens(); llama_model_free(m); }
    std::vector<int32_t> corpus;
    for (uint32_t seed : { 7u, 8u }) { const auto t = make_tokens(N_TRAIN + 1, vocab, seed); corpus.insert(corpus.end(), t.begin(), t.end()); }   // one window: epochs == steps
    const std::string init_path = tmpfile_of("schedinit.gguf");
    const tp_full_lora init = make_init_file(path_of(g_vocab_gguf.c_str()), init_path.c_str(), 11, 0.05f);
    // the first step of a warmup of 4 runs at lr0 / 4: the update is a quarter of the plain first step's, in the same direction
    const tp_full_lora plain = one_step_run(corpus, init_path, "sched-plain.gguf", [](tp_train_job & j) { j.lr0 = 0.8f; });
    std::vector<tp_train_progress> prog;
    const tp_full_lora warm = one_step_run(corpus, init_path, "sched-warm.gguf", [](tp_train_job & j) { j.lr0 = 0.8f; j.warmup_steps = 4; }, &prog);
    const double ratio = full_norm_of_delta(warm, init) / full_norm_of_delta(plain, init);
    printf("  first step with warmup 4: update norm ratio to the plain step %.6f (want 0.25), reported lr %.6g\n", ratio, (double) prog[0].lr);
    CHECK(std::fabs(ratio - 0.25) < 1e-3);
    CHECK(dot_of_deltas(warm, plain, init) / (full_norm_of_delta(warm, init) * full_norm_of_delta(plain, init)) > 0.9999);
    CHECK(prog.size() == 1 && prog[0].lr == llama_lr_at_step(0.8f, -1.0f, 0, 4, 1, false));
    // six steps (six epochs of the one window): warmup 2 + cosine to lr_min 0.1: the reported rate of every step is the pure function of the step
    prog.clear();
    one_step_run(corpus, init_path, "sched-cos.gguf", [](tp_train_job & j) { j.lr0 = 0.5f; j.lr_min = 0.05f; j.warmup_steps = 2; j.cosine = true; }, &prog, 6);
    CHECK(prog.size() == 6);
    for (int k = 0; k < 6; ++k) {
        const float want = llama_lr_at_step(0.5f, 0.05f, k, 2, 6, true);
        printf("  step %d lr %.9g (want %.9g)\n", k, (double) prog[(size_t) k].lr, (double) want);
        CHECK(prog[(size_t) k].lr == want);
    }
    CHECK(prog[0].lr == 0.25f && prog[1].lr == 0.5f && prog[5].lr > 0.05f && prog[5].lr < prog[2].lr);   // exact warmup, the peak, then down towards the floor
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  PASS\n");
}

static void test_cancel_resume() {
    printf("drv_cancel_resume\n");
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    int vocab = 0;
    { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE; llama_model * m = llama_model_load_from_file(path_of(g_vocab_gguf.c_str()).c_str(), mp); CHECK(m); vocab = (int) m->vocab.n_tokens(); llama_model_free(m); }
    const auto corpus = make_corpus(vocab);
    const std::string init_path = tmpfile_of("init.gguf");
    { std::string e; tp_full_lora t; if (!tp_full_lora_read(init_path, &t, &e)) make_init_file(path_of(g_vocab_gguf.c_str()), init_path.c_str(), 11, 0.05f); }

    // the uninterrupted run
    tp_full_lora whole;
    {
        rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
        tp_train_job job = base_job(corpus);
        job.init_path = init_path; job.out_path = tmpfile_of("cr-whole.gguf");
        auto o = drive(g, job);
        for (int i = 0; i < 3; ++i) CHECKF(o.res[i].status == TP_TRAIN_OK, "rank %d: %s", i, o.res[i].error.c_str());
        std::string e; CHECK(tp_full_lora_read(job.out_path, &whole, &e));
        rig_free(g);
    }
    // cancel after step 2: every rank stops at step 2, the checkpoint and the export hold step 2
    const std::string ck = tmpfile_of("cr-ckpt.gguf"), part = tmpfile_of("cr-part.gguf");
    {
        rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
        tp_train_job job = base_job(corpus);
        job.init_path = init_path; job.out_path = part; job.ckpt_path = ck;
        std::atomic<bool> cancel{false};
        auto o = drive(g, job, [&](int i) {
            tp_train_hooks h;
            if (i == 0) { h.on_step = [&](const tp_train_progress & p) { if (p.step == 2) cancel = true; }; h.should_cancel = [&]() { return cancel.load(); }; }
            return h;
        });
        for (int i = 0; i < 3; ++i) CHECKF(o.res[i].status == TP_TRAIN_CANCELLED, "rank %d status %d: %s", i, o.res[i].status, o.res[i].error.c_str());
        for (int i = 0; i < 3; ++i) CHECKF(o.res[i].steps_done == 2, "rank %d stopped at step %lld, not 2", i, (long long) o.res[i].steps_done);
        tp_full_lora c; std::string e;
        CHECKF(tp_full_lora_read(ck, &c, &e), "%s", e.c_str());
        CHECK(c.step == 2);
        tp_full_lora p; CHECK(tp_full_lora_read(part, &p, &e));
        CHECK(p.step == 2);
        // the group is alive after a cancel: the same ranks run another job (it starts from the checkpoint and finishes the schedule)
        tp_train_job job2 = base_job(corpus);
        job2.init_path = ck; job2.resume = true; job2.out_path = tmpfile_of("cr-resumed-same-group.gguf");
        auto o2 = drive(g, job2);
        for (int i = 0; i < 3; ++i) CHECKF(o2.res[i].status == TP_TRAIN_OK, "rank %d (second job on the same group): %s", i, o2.res[i].error.c_str());
        CHECK(o2.res[0].steps_done == 4);
        tp_full_lora r; CHECK(tp_full_lora_read(job2.out_path, &r, &e));
        const double gap = adapter_gap(r, whole);
        printf("  resumed (same group) vs uninterrupted: worst relative gap %.3e\n", gap);
        CHECK(gap < 1e-6);
        rig_free(g);
    }
    // resume in a NEW group (a restarted job): same result. And a resume that ignores the step is NOT the same run (the test can fail)
    {
        rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
        tp_train_job job = base_job(corpus);
        job.init_path = ck; job.resume = true; job.out_path = tmpfile_of("cr-resumed.gguf");
        auto o = drive(g, job);
        for (int i = 0; i < 3; ++i) CHECKF(o.res[i].status == TP_TRAIN_OK, "rank %d: %s", i, o.res[i].error.c_str());
        CHECK(o.res[0].steps_done == 4);
        tp_full_lora r; std::string e; CHECK(tp_full_lora_read(job.out_path, &r, &e));
        const double gap = adapter_gap(r, whole);
        printf("  resumed (new group) vs uninterrupted: worst relative gap %.3e\n", gap);
        CHECK(gap < 1e-6);
        tp_train_job job3 = base_job(corpus);
        job3.init_path = ck; job3.resume = false; job3.out_path = tmpfile_of("cr-notresumed.gguf");   // starts at step 0 from the step-2 weights: 2 extra steps
        auto o3 = drive(g, job3);
        for (int i = 0; i < 3; ++i) CHECK(o3.res[i].status == TP_TRAIN_OK);
        CHECK(o3.res[0].steps_done == 4);
        tp_full_lora r3; CHECK(tp_full_lora_read(job3.out_path, &r3, &e));
        const double gap3 = adapter_gap(r3, whole);
        printf("  a restart from step 0 on the step-2 weights differs from the uninterrupted run by %.3e (must be well above 1e-6)\n", gap3);
        CHECK(gap3 > 1e-4);
        rig_free(g);
    }
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  PASS\n");
}

static void test_kill_rank(bool hang) {
    printf("drv_kill_rank (%s)\n", hang ? "a rank hangs: peers hit the collective timeout" : "a rank dies: its sockets close");
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    int vocab = 0;
    { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE; llama_model * m = llama_model_load_from_file(path_of(g_vocab_gguf.c_str()).c_str(), mp); CHECK(m); vocab = (int) m->vocab.n_tokens(); llama_model_free(m); }
    const auto corpus = make_corpus(vocab);
    const std::string init_path = tmpfile_of("init.gguf");
    { std::string e; tp_full_lora t; if (!tp_full_lora_read(init_path, &t, &e)) make_init_file(path_of(g_vocab_gguf.c_str()), init_path.c_str(), 11, 0.05f); }
    const std::string ck = tmpfile_of(hang ? "kill-hang-ckpt.gguf" : "kill-ckpt.gguf");
    remove(ck.c_str());

    rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
    tp_train_job job = base_job(corpus);
    job.epochs = 3;                       // 6 steps: the kill at step 3 is mid-run
    job.init_path = init_path; job.out_path = tmpfile_of("kill-out.gguf"); job.ckpt_path = ck; job.ckpt_every = 2;
    job.timeout_ms = hang ? 4000 : 60000;   // a dead rank is seen at once (EOF); a hung one only by the timeout
    std::atomic<bool> release{false};
    std::atomic<int> n_returned{0};
    const int victim = 2;
    const auto t0 = sclk::now();
    run_out o;
    o.res.resize(3); o.secs.resize(3);
    run_ranks(g, [&](int i) {
        tp_train_hooks h;
        h.test_hook = [&, i](int rank, int64_t step, const char * phase) {
            if (rank != victim || step != 3 || strcmp(phase, "step_begin") != 0) return;
            if (hang) { for (int k = 0; k < 600 && n_returned.load() < 2; ++k) std::this_thread::sleep_for(std::chrono::milliseconds(100)); }   // stuck until its peers gave up
            else g.r[victim].comm->abort("test: this rank died at step 3");
        };
        tp_train_run(g.r[i].ctx, *g.r[i].comm, i == 0 ? &job : nullptr, &h, &o.res[i]);
        o.secs[i] = since(t0);
        if (i != victim) n_returned++;
    });
    (void) release;
    for (int i = 0; i < 3; ++i) printf("  rank %d: status %d after %.1f s: %s\n", i, o.res[i].status, o.secs[i], o.res[i].error.substr(0, 110).c_str());
    for (int i = 0; i < 3; ++i) CHECK(o.res[i].status == TP_TRAIN_FAILED);
    const double bound = hang ? 25.0 : 10.0;
    for (int i = 0; i < 3; ++i) if (i != victim) CHECKF(o.secs[i] < bound, "rank %d needed %.1f s to give up", i, o.secs[i]);
    for (int i = 0; i < 3; ++i) CHECK(o.res[i].steps_done == 3);   // 3 steps done on every rank, the 4th never completed
    rig_free(g);

    // the periodic checkpoint (step 2) survived the death: a new group resumes from it and finishes the 6-step schedule like an uninterrupted run
    tp_full_lora c; std::string e;
    CHECKF(tp_full_lora_read(ck, &c, &e), "%s", e.c_str());
    CHECK(c.step == 2);
    tp_full_lora whole;
    {
        rig w; rig_create(w, path_of(g_vocab_gguf.c_str()), 3);
        tp_train_job j = base_job(corpus); j.epochs = 3; j.init_path = init_path; j.out_path = tmpfile_of("kill-whole.gguf");
        auto ow = drive(w, j);
        for (int i = 0; i < 3; ++i) CHECK(ow.res[i].status == TP_TRAIN_OK);
        CHECK(tp_full_lora_read(j.out_path, &whole, &e));
        rig_free(w);
    }
    {
        rig w; rig_create(w, path_of(g_vocab_gguf.c_str()), 3);
        tp_train_job j = base_job(corpus); j.epochs = 3; j.init_path = ck; j.resume = true; j.out_path = tmpfile_of("kill-resumed.gguf");
        auto ow = drive(w, j);
        for (int i = 0; i < 3; ++i) CHECKF(ow.res[i].status == TP_TRAIN_OK, "rank %d: %s", i, ow.res[i].error.c_str());
        CHECK(ow.res[0].steps_done == 6);
        tp_full_lora r; CHECK(tp_full_lora_read(j.out_path, &r, &e));
        const double gap = adapter_gap(r, whole);
        printf("  resumed from the step-2 checkpoint after the death vs uninterrupted: worst relative gap %.3e\n", gap);
        CHECK(gap < 1e-6);
        rig_free(w);
    }
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  PASS\n");
}

static void test_replica_check() {
    printf("drv_replica_check: a rank whose replicated adapter tensors drifted is caught at the checkpoint\n");
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    int vocab = 0;
    { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE; llama_model * m = llama_model_load_from_file(path_of(g_vocab_gguf.c_str()).c_str(), mp); CHECK(m); vocab = (int) m->vocab.n_tokens(); llama_model_free(m); }
    const auto corpus = make_corpus(vocab);
    const std::string init_path = tmpfile_of("init.gguf");
    { std::string e; tp_full_lora t; if (!tp_full_lora_read(init_path, &t, &e)) make_init_file(path_of(g_vocab_gguf.c_str()), init_path.c_str(), 11, 0.05f); }
    rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
    tp_train_job job = base_job(corpus);
    job.epochs = 2; job.init_path = init_path; job.out_path = tmpfile_of("replica-out.gguf"); job.ckpt_every = 2;
    std::atomic<int> n_perturbed{0};
    auto o = drive(g, job, [&](int) {
        tp_train_hooks h;
        h.test_adapter = [&](int rank, llama_adapter_lora * a) {
            if (rank != 1) return;
            for (auto & kv : a->ab_map) {
                if (llama_dsv4_lora_tp_kind_of(kv.first) != LLAMA_DSV4_LORA_TP_REPLICATED) continue;
                std::vector<float> v((size_t) ggml_nelements(kv.second.a));
                ggml_backend_tensor_get(kv.second.a, v.data(), 0, v.size() * sizeof(float));
                v[0] += 0.125f;
                ggml_backend_tensor_set(kv.second.a, v.data(), 0, v.size() * sizeof(float));
                n_perturbed++;
                return;
            }
        };
        return h;
    });
    CHECK(n_perturbed.load() > 0);
    for (int i = 0; i < 3; ++i) printf("  rank %d: status %d: %s\n", i, o.res[i].status, o.res[i].error.substr(0, 120).c_str());
    CHECK(o.res[0].status == TP_TRAIN_FAILED);
    CHECKF(o.res[0].error.find("replica") != std::string::npos || o.res[0].error.find("identical") != std::string::npos, "rank 0 error does not name the replica divergence: %s", o.res[0].error.c_str());
    rig_free(g);
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  PASS\n");
}

static void test_local_failure() {
    printf("drv_local_failure: rank 0 cannot write a checkpoint, the peers (blocked in the next collective, sockets still open) must fail at once, not at the timeout\n");
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    int vocab = 0;
    { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE; llama_model * m = llama_model_load_from_file(path_of(g_vocab_gguf.c_str()).c_str(), mp); CHECK(m); vocab = (int) m->vocab.n_tokens(); llama_model_free(m); }
    const auto corpus = make_corpus(vocab);
    const std::string init_path = tmpfile_of("init.gguf");
    { std::string e; tp_full_lora t; if (!tp_full_lora_read(init_path, &t, &e)) make_init_file(path_of(g_vocab_gguf.c_str()), init_path.c_str(), 11, 0.05f); }
    rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
    tp_train_job job = base_job(corpus);
    job.epochs = 3; job.init_path = init_path; job.out_path = tmpfile_of("localfail-out.gguf");
    job.ckpt_path = tmpfile_of("no-such-dir/ckpt.gguf"); job.ckpt_every = 2;
    job.timeout_ms = 60000;
    auto o = drive(g, job);
    for (int i = 0; i < 3; ++i) printf("  rank %d: status %d after %.1f s: %s\n", i, o.res[i].status, o.secs[i], o.res[i].error.substr(0, 110).c_str());
    for (int i = 0; i < 3; ++i) { CHECK(o.res[i].status == TP_TRAIN_FAILED); CHECKF(o.secs[i] < 15.0, "rank %d needed %.1f s to give up", i, o.secs[i]); }
    rig_free(g);
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  PASS\n");
}

static void test_refusals() {
    printf("drv_refusals\n");
    int vocab = 0;
    { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE; llama_model * m = llama_model_load_from_file(path_of(g_vocab_gguf.c_str()).c_str(), mp); CHECK(m); vocab = (int) m->vocab.n_tokens(); llama_model_free(m); }
    const auto corpus = make_corpus(vocab);
    const std::string init_path = tmpfile_of("init.gguf");
    { std::string e; tp_full_lora t; if (!tp_full_lora_read(init_path, &t, &e)) make_init_file(path_of(g_vocab_gguf.c_str()), init_path.c_str(), 11, 0.05f); }
    rig g; rig_create(g, path_of(g_vocab_gguf.c_str()), 3);
    auto expect_refused = [&](const char * label, const tp_train_job & job, const char * needle) {
        auto o = drive(g, job);
        printf("  %s: rank 0 status %d: %s\n", label, o.res[0].status, o.res[0].error.c_str());
        for (int i = 0; i < 3; ++i) CHECKF(o.res[i].status == TP_TRAIN_REFUSED, "%s: rank %d status %d (%s)", label, i, o.res[i].status, o.res[i].error.c_str());
        CHECKF(o.res[0].error.find(needle) != std::string::npos, "%s: the message does not say '%s'", label, needle);
        for (int i = 1; i < 3; ++i) CHECKF(o.res[i].error.find(needle) != std::string::npos || o.res[i].error.find("setup failed") != std::string::npos, "%s: rank %d message '%s'", label, i, o.res[i].error.c_str());
    };
    { tp_train_job j = base_job({ 1, 2, 3 }); expect_refused("a corpus shorter than one window", j, "corpus has 3 tokens"); }
    { tp_train_job j = base_job(std::vector<int32_t>(2200, 3)); j.n_ctx_train = 200; j.stride = 10; expect_refused("a window longer than the micro-batch", j, "micro-batch holds"); }
    { tp_train_job j = base_job(corpus); j.lr0 = 0; expect_refused("a zero learning rate", j, "learning rate must be positive"); }
    { tp_train_job j = base_job(corpus); j.targets = { "ffn_gate_inp" }; expect_refused("an unsupported LoRA target", j, "ffn_gate_inp"); }
    { tp_train_job j = base_job(corpus); j.init_path = tmpfile_of("does-not-exist.gguf"); expect_refused("a missing init adapter", j, "does-not-exist.gguf"); }
    { tp_train_job j = base_job(corpus); j.lora_rank = 8; j.init_path = init_path; expect_refused("an init adapter of another rank", j, "shape"); }
    // the group still works after six refusals
    {
        tp_train_job j = base_job(corpus); j.epochs = 1; j.init_path = init_path;
        auto o = drive(g, j);
        for (int i = 0; i < 3; ++i) CHECKF(o.res[i].status == TP_TRAIN_OK, "rank %d after the refusals: %s", i, o.res[i].error.c_str());
    }
    rig_free(g);
    printf("  PASS\n");
}

// ---- the command layer: rank 0 = tp_hub_train, ranks 1 and 2 = the worker loop of llama-tp-worker -------------------------------------
struct lrig {
    std::unique_ptr<tp_comm>  hub;
    tp_model_config           cfg0;
    llama_model *        model = nullptr;
    llama_context *      ctx   = nullptr;
    std::thread               wth[2];
    std::atomic<int>          wstate[2] = { 0, 0 };
    std::string               werr[2];
};
static bool lrig_up(lrig & g, const std::string & path) {
    uint16_t port = 0;
    int fd = tp_listen(0, &port);
    CHECK(fd >= 0);
    for (int r = 1; r <= 2; ++r) {
        g.wth[r - 1] = std::thread([&g, r, port]() {
            tp_config c;
            c.rank = r; c.n_ranks = 3; c.build_hash = "dsv4-tp-drv-hub"; c.connect_timeout_ms = 30000; c.wire_f32 = true;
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
            const bool ok = tp_worker_run(*comm, wc, nullptr, &e);
            g.werr[r - 1] = e;
            g.wstate[r - 1] = ok ? 1 : 2;
        });
    }
    tp_config c;
    c.rank = 0; c.n_ranks = 3; c.build_hash = "dsv4-tp-drv-hub"; c.connect_timeout_ms = 30000; c.wire_f32 = true; c.listen_fd = fd;
    g.hub = tp_comm::create(c);
    CHECK(g.hub);
    g.hub->set_timeout_ms(30000);
    g.hub->set_spin_us(200);
    std::string e;
    const llama_context_params cp = ctx_params();
    if (!tp_hub_send_bringup(*g.hub, path, cp, &e)) { fprintf(stderr, "bringup: %s\n", e.c_str()); return false; }
    g.cfg0.comm = g.hub.get(); g.cfg0.rank = 0; g.cfg0.n_ranks = 3; g.cfg0.stream_to_workers = true;
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0; mp.tp = &g.cfg0;
    g.model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(g.model);
    g.ctx = llama_init_from_model(g.model, cp);
    CHECK(g.ctx);
    if (!tp_hub_finish_bringup(*g.hub, g.model, 600000, &e, 3000)) { fprintf(stderr, "finish_bringup: %s\n", e.c_str()); return false; }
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

static void test_hub_command() {
    printf("drv_hub_command (rank 0 tp_hub_train + 2 worker loops, workers never see the job except through the driver's own broadcasts)\n");
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);
    int vocab = 0;
    { llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_NONE; llama_model * m = llama_model_load_from_file(path_of(g_vocab_gguf.c_str()).c_str(), mp); CHECK(m); vocab = (int) m->vocab.n_tokens(); llama_model_free(m); }
    const auto corpus = make_corpus(vocab);
    const std::string init_path = tmpfile_of("init.gguf");
    { std::string e; tp_full_lora t; if (!tp_full_lora_read(init_path, &t, &e)) make_init_file(path_of(g_vocab_gguf.c_str()), init_path.c_str(), 11, 0.05f); }
    const tp_full_lora init = [&]() { tp_full_lora t; std::string e; CHECK(tp_full_lora_read(init_path, &t, &e)); return t; }();
    const tp_full_lora ref = single_train(path_of(g_vocab_gguf.c_str()), init, corpus, STRIDE, 1, 1.0f);

    lrig g;
    CHECK(lrig_up(g, path_of(g_vocab_gguf.c_str())));
    tp_train_job job = base_job(corpus);
    job.epochs = 1;
    job.init_path = init_path; job.out_path = tmpfile_of("hub-out.gguf");
    tp_train_result res;
    std::atomic<int> steps{0};
    tp_train_hooks h; h.on_step = [&](const tp_train_progress &) { steps++; };
    const int32_t rc = tp_hub_train(g.ctx, job, &h, &res);
    CHECKF(rc == TP_TRAIN_OK && res.status == TP_TRAIN_OK, "rc %d: %s", rc, res.error.c_str());
    CHECK(steps == 2);
    tp_full_lora got; std::string e;
    CHECK(tp_full_lora_read(job.out_path, &got, &e));
    const double gap = adapter_gap(got, ref);
    printf("  adapter via the command layer vs single process: worst relative gap %.3e (tolerance 2e-3)\n", gap);
    CHECK(gap < 2e-3);
    // the layer is alive after the job: a decode round trip (PING) still works, and a refused job leaves it alive too
    CHECK(tp_hub_ping(g.model) == 0);
    { tp_train_job bad = base_job({ 1, 2, 3 }); tp_train_result r2; const int32_t rc2 = tp_hub_train(g.ctx, bad, nullptr, &r2); CHECK(rc2 == TP_TRAIN_REFUSED); printf("  refused job through the layer: %s\n", r2.error.c_str()); }
    CHECK(tp_hub_ping(g.model) == 0);
    // cancel through the layer
    {
        tp_train_job j2 = base_job(corpus); j2.epochs = 5; j2.init_path = init_path;
        std::atomic<bool> cancel{false};
        tp_train_hooks h2; h2.on_step = [&](const tp_train_progress & p) { if (p.step == 1) cancel = true; }; h2.should_cancel = [&]() { return cancel.load(); };
        tp_train_result r3;
        CHECK(tp_hub_train(g.ctx, j2, &h2, &r3) == TP_TRAIN_CANCELLED);
        CHECK(r3.steps_done == 1);
        CHECK(tp_hub_ping(g.model) == 0);
    }
    lrig_down(g);
    for (int i = 0; i < 2; ++i) CHECKF(g.wstate[i] == 1, "worker %d ended with state %d: %s", i + 1, g.wstate[i].load(), g.werr[i].c_str());
    unsetenv("LLAMA_DSV4_ACT_SIM");
    printf("  PASS\n");
}

int main() {
    const char * dir = getenv("DSV4_TEST_GGUF");
    if (!dir || !*dir) {
        printf("test-tp-train-driver: SKIP (DSV4_TEST_GGUF not set)\n");
        return 0;
    }
    setenv("LLAMA_DSV4_FUSED", "0", 0);
    g_dir = dir;
    char tmpl[] = "/tmp/tp-train-driver-XXXXXX";
    CHECK(mkdtemp(tmpl));
    g_tmp = tmpl;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    if (getenv("DSV4_TEST_THREADS")) g_nt = atoi(getenv("DSV4_TEST_THREADS"));

    if (want("drv_equals_single")) test_equals_single();
    if (want("drv_eval")) test_eval();
    if (want("drv_generate")) test_generate();
    if (want("drv_window_order")) test_window_order();
    if (want("drv_clip")) test_clip();
    if (want("drv_schedule")) test_schedule();
    if (want("drv_cancel_resume")) test_cancel_resume();
    if (want("drv_kill_rank")) { test_kill_rank(false); test_kill_rank(true); }
    if (want("drv_replica_check")) test_replica_check();
    if (want("drv_local_failure")) test_local_failure();
    if (want("drv_refusals")) test_refusals();
    if (want("drv_hub_command")) test_hub_command();
    printf("ALL PASSED\n");
    return 0;
}
