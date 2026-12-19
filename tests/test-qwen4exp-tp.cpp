// qwen4exp (Qwen3.8-Flash-Next) tensor parallelism on CPU: 3 ranks (one thread each, the CPU backend, the loopback TCP tp_comm the
// cluster runs; there is no in-memory communicator) against the single process and against the independent float64 reference
// (tests/qwen4exp/ref_qwen4exp.py). Same harness as test-deepseek4-tp.
//
// Needs QWEN4EXP_TP_TEST_DIR = the output of `tests/qwen4exp/make_fixtures.py DIR --geometry tp` (12 query heads over 2 kv heads,
// 4 GDN key heads with 3 value heads each, expert / shared FF 160: the smallest tiny model 3 ranks can split the way the real model is
// split); prints SKIP without it.
//
//   shares 1,1,1   attention 2+2 heads per rank (per kv group 2), GDN key heads 2/1/1, FF 64/64/32, vocab 192/160/160
//   shares 2,1,1   attention 3+2+1 per kv group, GDN 2/1/1, FF 96/32/32, vocab 256/128/128
//   each: the 40-token prompt in one call, in chunks of 7 and one token per call (the per-rank GDN state and conv rows, the
//   replicated KV / QSA block maps and PLE history, the n-gram rows broadcast from rank 0)
//
// "Equal" here: the all-reduces sum the per-rank partials in a different fp32 order than the single process's one dot product, so
// TP vs single differs in the last bits; the measured gap is printed. The bound vs the single process is TOL_SINGLE (1e-4 absolute on
// logits of magnitude ~5), vs the float64 reference TOL_REF (2e-3, the single-process test's bound). A missing all-reduce or a wrong
// shard offset moves the logits by O(1).
//
// RED halves (run by ctest as separate tests with the hook set; the test then REQUIRES the gap to exceed 100 x TOL_SINGLE):
//   LLAMA_TP_TEST_Q4X_SKIP_AR=1   the token-mixer all-reduce is left out
//   LLAMA_TP_TEST_Q4X_SKIP_AR=2   the MoE all-reduce is left out
//   LLAMA_TP_TEST_Q4X_SHIFT=1     every rank's GDN key-head range is shifted by one head (a wrong shard offset)
#include "llama.h"
#include "ggml.h"

#include "../src/llama-context.h"
#include "../src/llama-graph.h"
#include "../src/llama-model.h"
#include "../src/llama-tp-ops.h"
#include "../src/llama-tp-shard.h"
#include "../src/llama-tp.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <unordered_map>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); fflush(stderr); _exit(1); } } while (0)

// GPU window / lavapipe: QWEN4EXP_TP_TEST_NGL=99 runs the three TP ranks on the Vulkan backend (the GPU all-reduce bridge when the device allows it),
// QWEN4EXP_TP_TEST_TOL widens both bounds (f16 prefill matmul noise); the single-process reference stays on the CPU
static const double TOL_SCALE  = getenv("QWEN4EXP_TP_TEST_TOL") ? atof(getenv("QWEN4EXP_TP_TEST_TOL")) / 2e-3 : 1.0;
static const int    TP_NGL     = getenv("QWEN4EXP_TP_TEST_NGL") ? atoi(getenv("QWEN4EXP_TP_TEST_NGL")) : 0;
static const double TOL_REF    = 2e-3 * TOL_SCALE;
// on a device both runs carry the f16 prefill noise (TP vs single is then as large as either vs the float64 reference), and near ties may flip an argmax
static const bool   DEVICE_RUN = TOL_SCALE > 1.0 || TP_NGL > 0;
// the 40-layer Qwen4 fixtures (expert FF 512) accumulate more float32 reassociation noise through the 80 all-reduces: 1.1e-4 .. 1.7e-4 measured (single process vs the float64
// reference is 1.65e-4 there as well), so those fixtures get 5e-4, which is still 20 x below the 1e-2 floor the RED halves must exceed (their breaks move the logits by >= 0.87)
static double TOL_SINGLE = DEVICE_RUN ? TOL_REF : 1e-4;
static int g_fail = 0;

static void quiet_log(ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }

static llama_context * make_ctx(llama_model * m) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * c = llama_init_from_model(m, cp);
    CHECK(c != nullptr);
    return c;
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
    for (int i = 0; i < n; ++i) {
        const float * p = llama_get_logits_ith(ctx, i);
        CHECK(p);
        out.insert(out.end(), p, p + V);
    }
}

struct diff_t { double max_abs; int pos; int argmax_mismatch; };

template <class R>
static diff_t compare(const std::vector<float> & got, const R & ref_at, size_t T, int64_t V) {
    diff_t d = { 0.0, -1, 0 };
    for (size_t t = 0; t < T; ++t) {
        int ag = 0, ar = 0;
        for (int64_t v = 0; v < V; ++v) {
            const double e = std::isfinite(got[t*V + v]) ? std::fabs((double) got[t*V + v] - ref_at(t, v)) : INFINITY;
            if (e > d.max_abs) { d.max_abs = e; d.pos = (int) t; }
            if (got[t*V + v] > got[t*V + ag]) ag = (int) v;
            if (ref_at(t, v) > ref_at(t, ar)) ar = (int) v;
        }
        d.argmax_mismatch += ag != ar;
    }
    return d;
}

static void expect(bool ok, const char * what) {
    printf("  %-84s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
}

// ---- the rig: n loopback ranks in threads -------------------------------------------------------------------------------------------
static void run_with_watchdog(const char * what, int seconds, const std::function<void()> & fn) {
    auto fut = std::async(std::launch::async, fn);
    if (fut.wait_for(std::chrono::seconds(seconds)) != std::future_status::ready) {
        fprintf(stderr, "HANG: %s did not finish within %d s\n", what, seconds);
        fflush(stderr);
        _exit(2);
    }
    fut.get();
}

struct rank_slot {
    std::unique_ptr<tp_comm> comm;
    tp_model_config          cfg;
    llama_model *       model = nullptr;
};

struct rig {
    int n = 0;
    std::vector<rank_slot> r;
    void run(const std::function<void(int)> & fn, int timeout_s = 600) {
        run_with_watchdog("rank threads", timeout_s, [&]() {
            std::vector<std::thread> th;
            for (int i = 0; i < n; ++i) th.emplace_back([&, i]() { fn(i); });
            for (auto & t : th) t.join();
        });
    }
    void create(const std::string & path, int n_ranks, const std::vector<double> & shares) {
        n = n_ranks;
        r.clear();
        r.resize(n);
        uint16_t port = 0;
        const int fd = tp_listen(0, &port);
        CHECK(fd >= 0);
        run([&](int i) {
            tp_config c;
            c.rank = i; c.n_ranks = n; c.shares = shares; c.build_hash = "q4x-tp"; c.connect_timeout_ms = 20000; c.wire_f32 = true;
            if (i == 0) c.listen_fd = fd; else c.peers = { "127.0.0.1:" + std::to_string(port) };
            r[i].comm = tp_comm::create(c);
            CHECK(r[i].comm);
            r[i].comm->set_timeout_ms(120000);
            r[i].comm->set_spin_us(200);
            r[i].cfg.comm = r[i].comm.get(); r[i].cfg.rank = i; r[i].cfg.n_ranks = n; r[i].cfg.shares = shares;
            llama_model_params mp = llama_model_default_params();
            mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = TP_NGL; mp.tp = &r[i].cfg;
            r[i].model = llama_model_load_from_file(path.c_str(), mp);
            CHECK(r[i].model);
        });
    }
    // the prompt decoded in calls of `chunk` tokens on every rank (fresh contexts); rank 0's logits rows
    std::vector<float> run_prompt(const std::vector<int32_t> & toks, int chunk, int64_t V) {
        std::vector<llama_context *> ctx(n, nullptr);
        run([&](int i) { ctx[i] = make_ctx(r[i].model); });
        std::vector<float> out;
        for (int first = 0; first < (int) toks.size(); first += chunk) {
            const int m = std::min<int>(chunk, (int) toks.size() - first);
            std::vector<int> st(n, -99);
            run([&](int i) { st[i] = decode_call(ctx[i], toks, first, m); });
            for (int i = 0; i < n; ++i) CHECK(st[i] == 0);
            append_logits(ctx[0], m, V, out);
        }
        run([&](int i) { llama_free(ctx[i]); });
        return out;
    }
    void free_all() {
        for (auto & s : r) { if (s.model) llama_model_free(s.model); s.model = nullptr; }
        r.clear();
    }
};


// ---- collective order ---------------------------------------------------------------------------------------------------------------
// With the GPU all-reduce bridge a rank's all-reduces are served by a helper thread while the CPU backend may already be running a later node:
// the wire order of the collectives is then the order the DATA DEPENDENCIES force, not the node order. Every TP collective (embed broadcast,
// n-gram broadcast, mixer / MoE all-reduce, logits gather) must therefore depend on the previous one. The n-gram broadcast of the PLE layer
// (rank 0: a get_rows on the host table, workers: no source at all) used to be free-floating: it could run, and hit the wire, in front of the
// previous layers' all-reduces (`wrong op: expected ALLREDUCE, got BROADCAST` on the real ring, GPU all-reduce only).
static std::vector<std::string> collective_order_violations(ggml_cgraph * gf) {
    std::vector<std::string> bad;
    // the highest index k of a collective (in node order) among a node's ancestors. Collective k must have k - 1 as an ancestor, so by induction every lower one is too and
    // "highest ancestor == k - 1" is the same test as the 64-bit ancestor mask this replaced, which overflowed at 40 layers (80 all-reduces + 3 broadcasts > 63)
    std::unordered_map<const ggml_tensor *, int> anc;
    int n_col = 0;
    std::string prev_name;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * n = ggml_graph_node(gf, i);
        int a = -1;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (!n->src[s]) continue;
            auto it = anc.find(n->src[s]);
            if (it != anc.end()) a = std::max(a, it->second);
        }
        const int kind = tp_node_kind(n);
        // the hash checks are debug ops with their own ordering rule (they read the residual, so they are ordered like any consumer)
        if (kind >= 0 && kind != TP_SITE_CHECK_HIDDEN && kind != TP_SITE_CHECK_ROUTER && kind != TP_SITE_CHECK_INDEXER) {
            if (n_col > 0 && a != n_col - 1) {
                bad.push_back(std::string(n->name) + " (site kind " + std::to_string(kind) + ") does not depend on the previous collective " + prev_name);
            }
            a = n_col;
            n_col++;
            prev_name = n->name;
        }
        anc[n] = a;
    }
    CHECK(n_col >= 4);   // embed, per layer 2 all-reduces, the n-gram broadcast, the logits gather
    return bad;
}

static void test_collective_order(rig & g) {
    for (int i = 0; i < g.n; ++i) {
        llama_context * ctx = make_ctx(g.r[i].model);
        ggml_cgraph * gf = ctx->get_gf_res_reserve()->get_gf();
        CHECK(gf);
        const auto bad = collective_order_violations(gf);
        char what[512];
        std::string all;
        for (const auto & b : bad) all += (all.empty() ? "" : "; ") + b;
        snprintf(what, sizeof(what), "rank %d: every TP collective depends on the previous one (%zu violations%s%s)", i, bad.size(), bad.empty() ? "" : ": ", all.c_str());
        expect(bad.empty(), what);
        llama_free(ctx);
    }
}

static std::vector<float> run_single(llama_model * m, const std::vector<int32_t> & toks, int chunk, int64_t V) {
    llama_context * ctx = make_ctx(m);
    std::vector<float> out;
    for (int first = 0; first < (int) toks.size(); first += chunk) {
        const int n = std::min<int>(chunk, (int) toks.size() - first);
        CHECK(decode_call(ctx, toks, first, n) == 0);
        append_logits(ctx, n, V, out);
    }
    llama_free(ctx);
    return out;
}

int main() {
    const char * dir_c = getenv("QWEN4EXP_TP_TEST_DIR");
    if (!dir_c || !*dir_c) {
        printf("test-qwen4exp-tp: SKIP (QWEN4EXP_TP_TEST_DIR not set; run tests/qwen4exp/make_fixtures.py DIR --geometry tp)\n");
        return 0;
    }
    const bool red = getenv("LLAMA_TP_TEST_Q4X_SKIP_AR") || getenv("LLAMA_TP_TEST_Q4X_SHIFT");
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    const std::string dir = dir_c;
    std::ifstream js(dir + "/fixtures.json");
    CHECK(js.good());
    const nlohmann::json fx = nlohmann::json::parse(js);
    if (fx.value("family", "qwen4exp") == "qwen4" && !DEVICE_RUN) {
        TOL_SINGLE = 5e-4;
    }
    const std::vector<int32_t> toks = fx["tokens"].get<std::vector<int32_t>>();
    const auto ref = fx["logits"].get<std::vector<std::vector<double>>>();
    const int64_t V = fx["n_vocab"].get<int64_t>();
    const size_t T = toks.size();
    const std::string path = dir + "/qwen4exp-tiny-f32.gguf";

    // the single process (no TP) and its own gap to the float64 reference
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0;
    llama_model * single = llama_model_load_from_file(path.c_str(), mp);
    CHECK(single);
    // --geometry tp: 12 query heads, FF 160; --geometry qwen4tp: the Qwen4 ratios (16 query heads over 2 KV heads of 256, FF 512, V:K 2)
    CHECK(((single->hparams.n_head() == 12 && single->hparams.n_ff_exp() == 160) || (single->hparams.n_head() == 16 && single->hparams.n_ff_exp() == 512)) &&
          single->hparams.ssm_n_group == 4 && "QWEN4EXP_TP_TEST_DIR must be made with --geometry tp or qwen4tp");
    auto ref_at = [&](size_t t, int64_t v) { return ref[t][v]; };
    const auto s40 = run_single(single, toks, 40, V);
    const auto s7  = run_single(single, toks, 7, V);
    const auto s1  = run_single(single, toks, 1, V);
    {
        const diff_t d = compare(s40, ref_at, T, V);
        printf("single process vs float64 reference: max|d| %.2e, argmax mismatches %d\n", d.max_abs, d.argmax_mismatch);
        CHECK(d.max_abs < TOL_REF && d.argmax_mismatch == 0);
    }

    struct cfg { const char * name; std::vector<double> shares; };
    const std::vector<cfg> cfgs = red ? std::vector<cfg>{ { "3 ranks, shares 1,1,1", { 1, 1, 1 } } }
                                      : std::vector<cfg>{ { "3 ranks, shares 1,1,1", { 1, 1, 1 } }, { "3 ranks, shares 2,1,1", { 2, 1, 1 } } };
    double worst_red = 0.0;
    for (const cfg & c : cfgs) {
        printf("%s\n", c.name);
        rig g;
        g.create(path, 3, c.shares);
        {
            // the local counts the graph uses come from the plan's functions
            const auto & h0 = g.r[0].model->hparams;
            const auto & h2 = g.r[2].model->hparams;
            printf("  rank 0: %u attention heads, %u GDN key heads, FF %u; rank 2: %u heads, %u key heads, FF %u\n",
                   h0.tp_n_head_local, h0.tp_q4x_gdn_k_local, h0.tp_n_ff_exp_local, h2.tp_n_head_local, h2.tp_q4x_gdn_k_local, h2.tp_n_ff_exp_local);
        }
        struct run_t { const char * name; int chunk; const std::vector<float> * single; } runs[] = {
            { "one call, 40 tokens", 40, &s40 }, { "chunks of 7", 7, &s7 }, { "one token per call", 1, &s1 },
        };
        for (const auto & r : runs) {
            const auto tp = g.run_prompt(toks, r.chunk, V);
            const auto & sv = *r.single;
            const diff_t ds = compare(tp, [&](size_t t, int64_t v) { return (double) sv[t*V + v]; }, T, V);
            const diff_t dr = compare(tp, ref_at, T, V);
            char what[256];
            if (red) {
                worst_red = std::max(worst_red, ds.max_abs);
                snprintf(what, sizeof(what), "RED %s: TP vs single max|d| %.2e (must exceed %.0e)", r.name, ds.max_abs, (DEVICE_RUN ? 1.0 : 100*TOL_SINGLE));
                expect(ds.max_abs > (DEVICE_RUN ? 1.0 : 100*TOL_SINGLE), what);
                continue;
            }
            snprintf(what, sizeof(what), "%s: TP vs single max|d| %.2e (pos %d), vs float64 ref %.2e, argmax mismatches %d/%d",
                     r.name, ds.max_abs, ds.pos, dr.max_abs, ds.argmax_mismatch, dr.argmax_mismatch);
            expect(ds.max_abs < TOL_SINGLE && dr.max_abs < TOL_REF && (DEVICE_RUN || (ds.argmax_mismatch == 0 && dr.argmax_mismatch == 0)), what);
        }
        if (!red) {
            test_collective_order(g);
            // the communication the plan promises: per layer one mixer and one MoE all-reduce, one logits gather, two broadcasts
            // (token embedding, n-gram rows) per ubatch
            tp_graph_state * st = llama_model_tp_state(g.r[1].model);
            CHECK(st);
            const int64_t n_layer = (int64_t) g.r[1].model->hparams.n_layer();
            int64_t n_attn = 0, n_ffn = 0;
            for (int64_t il = 0; il < n_layer; ++il) { n_attn += st->site(TP_SITE_ATTN, (int) il)->calls; n_ffn += st->site(TP_SITE_FFN, (int) il)->calls; }
            const int64_t ubatches = 1 + (40 + 6) / 7 + 40;   // the three runs above
            const int64_t n_emb0 = st->site(TP_SITE_EMBED, 0)->calls, n_emb1 = st->site(TP_SITE_EMBED, 1)->calls, n_lg = st->site(TP_SITE_LOGITS, 0)->calls;
            char what[256];
            snprintf(what, sizeof(what), "collectives on rank 1: %lld mixer + %lld MoE all-reduces, %lld + %lld broadcasts, %lld logits gathers (%lld ubatches)",
                     (long long) n_attn, (long long) n_ffn, (long long) n_emb0, (long long) n_emb1, (long long) n_lg, (long long) ubatches);
            expect(n_attn == n_layer * ubatches && n_ffn == n_layer * ubatches && n_emb0 == ubatches && n_emb1 == ubatches && n_lg == ubatches, what);
        }
        g.free_all();
    }
    llama_model_free(single);
    if (red) {
        printf("RED run: worst TP vs single gap %.2e\n", worst_red);
    }
    printf("test-qwen4exp-tp: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
