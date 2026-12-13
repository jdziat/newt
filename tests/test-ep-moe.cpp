// Expert-parallel training of a tiny MoE through the real optimizer (ggml_opt), N in-process ranks over loopback TCP against ONE process on the combined batch.
//
//   model: embedding -> router (sqrt(softplus) scores as DeepSeek V4, top-2 of 8, the weights renormalised, a fixed bias keeps expert 7 from ever being selected) -> MoE block (gate / up / down,
//          SwiGLU, trainable F32 experts) + a SHARED LoRA adapter on the expert input and output (2-D A / B used by every expert, as build_lora_mm_id does) -> residual
//          -> LM head -> cross entropy.
//   data:  24 tokens in all. Rank r of N trains on its block of 24/N tokens (data parallel for everything but the experts); the single process trains on all 24.
//   class of every parameter (docs/expert-parallel-training.md, section 5):
//          embedding, router, head, LoRA A/B   replicated, gradient all-reduced (the LoRA gradients are PARTIAL: each rank only sees the rows routed to its experts)
//          expert gate / up / down             expert-local: no all-reduce over the EP group, each rank holds E/N experts (3/3/2 for N = 3)
//
// Tests (EP_TEST_ONLY=<substring> selects):
//   grad_<mode>_N      one SGD step with lr 1: the parameter delta IS minus the gradient. Loss, every replicated gradient (on EVERY rank) and every rank's expert slice
//                      against the single process; the replicated gradients are bit-identical across the ranks.
//   curve_<mode>_N     20 AdamW steps: the loss curve equals the single process, replicated parameters stay bit-identical across the ranks, the expert shards equal the
//                      matching slice of the single process's experts, the never-selected expert is bit-for-bit unchanged, the load balance is reported.
//   dpxep              a 2 x 2 grid (2 replicas of a 2-rank EP group) on the same 24 tokens.
//   failure            a rank dies mid-training: every other rank stops within seconds.
// EP_TEST_MUTANT=<n> sets ep_state::mutant (see ep_mutant): the run must then FAIL (the tests prove they can fail).
#include "../src/llama-ep.h"
#include "ep_test_rig.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <random>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static const int64_t D = 32, FF = 32, E = 8, K = 2, V = 40, R = 4, NT = 24;
static const float LORA_SCALE = 0.5f;
static int g_mutant = 0;

static bool want(const char * n) { const char * o = getenv("EP_TEST_ONLY"); return !o || !*o || strstr(n, o); }

// ---- the full model state ------------------------------------------------------------------------------------------------------
struct full_params {
    std::vector<float> emb, wr, head, a_ug, b_up, b_gate, a_d, b_d;   // a_ug: A of up and gate shares one tensor per projection below
    std::vector<float> a_up, a_gate;
    std::vector<float> up, gate, down;                                 // [D, FF, E], [D, FF, E], [FF, D, E]
};

static std::vector<float> rnd(size_t n, std::mt19937 & g, float s) {
    std::uniform_real_distribution<float> d(-s, s);
    std::vector<float> v(n);
    for (auto & x : v) { x = d(g); }
    return v;
}

static full_params make_params() {
    std::mt19937 g(5);
    full_params p;
    p.emb = rnd(D * V, g, 1.0f);   p.wr = rnd(D * E, g, 0.5f);   p.head = rnd(D * V, g, 0.35f);
    p.up = rnd(D * FF * E, g, 0.35f); p.gate = rnd(D * FF * E, g, 0.35f); p.down = rnd(FF * D * E, g, 0.35f);
    p.a_up = rnd(D * R, g, 0.3f); p.b_up = rnd(R * FF, g, 0.3f); p.a_gate = rnd(D * R, g, 0.3f); p.b_gate = rnd(R * FF, g, 0.3f);
    p.a_d = rnd(FF * R, g, 0.3f); p.b_d = rnd(R * D, g, 0.3f);
    return p;
}

struct tokens { std::vector<int32_t> tok, label; };
static tokens make_tokens() {
    std::mt19937 g(9);
    tokens t;
    t.tok.resize(NT); t.label.resize(NT);
    for (auto & x : t.tok) { x = (int32_t) (g() % V); }
    for (int64_t i = 0; i < NT; ++i) { t.label[i] = (t.tok[i] * 7 + 3) % V; }
    return t;
}

// a router weight picked by one-hot contraction (GET_ROWS of a 3-D source has no gradient), as dsv4_router_pick
static ggml_tensor * pick(ggml_context * c, ggml_tensor * scores, ggml_tensor * idx) {
    const int64_t Eg = scores->ne[0], T = scores->ne[1], Ku = idx->ne[0];
    ggml_tensor * e_pos = ggml_reshape_3d(c, ggml_arange(c, 0.0f, (float) Eg, 1.0f), Eg, 1, 1);
    ggml_tensor * shape = ggml_new_tensor_3d(c, GGML_TYPE_F32, Eg, Ku, T);
    ggml_tensor * idx_f = ggml_reshape_3d(c, ggml_cast(c, ggml_cont(c, idx), GGML_TYPE_F32), 1, Ku, T);
    ggml_tensor * dist  = ggml_abs(c, ggml_sub(c, ggml_repeat(c, e_pos, shape), ggml_repeat(c, idx_f, shape)));
    ggml_tensor * oh    = ggml_relu(c, ggml_scale_bias(c, dist, -1.0f, 1.0f));
    ggml_tensor * picked = ggml_mul(c, oh, ggml_repeat(c, ggml_reshape_3d(c, scores, Eg, 1, T), shape));
    return ggml_reshape_2d(c, ggml_sum_rows(c, picked), Ku, T);
}

struct net {
    ggml_context * cs = nullptr, * cc = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *emb, *wr, *head, *a_up, *b_up, *a_gate, *b_gate, *a_d, *b_d, *up, *gate, *down;
    ggml_tensor *tok, *bias, *out;
    ggml_cgraph * gf = nullptr;
    int64_t T = 0, n_local = E;
};

// st == nullptr: the whole model on this process (the reference)
static void build_net(net & m, ggml_backend_t be, int64_t T, ep_state * st) {
    m.T = T;
    m.n_local = st && st->active() ? st->layout.n_local() : E;
    ggml_init_params p1 = { ggml_tensor_overhead() * 32, nullptr, true };
    m.cs = ggml_init(p1);
    ggml_init_params p2 = { ggml_tensor_overhead() * 1024 + ggml_graph_overhead_custom(4096, true) * 3, nullptr, true };
    m.cc = ggml_init(p2);
    ggml_context * cs = m.cs, * c = m.cc;
    m.emb = ggml_new_tensor_2d(cs, GGML_TYPE_F32, D, V);     m.wr = ggml_new_tensor_2d(cs, GGML_TYPE_F32, D, E);  m.head = ggml_new_tensor_2d(cs, GGML_TYPE_F32, D, V);
    m.a_up = ggml_new_tensor_2d(cs, GGML_TYPE_F32, D, R);    m.b_up = ggml_new_tensor_2d(cs, GGML_TYPE_F32, R, FF);
    m.a_gate = ggml_new_tensor_2d(cs, GGML_TYPE_F32, D, R);  m.b_gate = ggml_new_tensor_2d(cs, GGML_TYPE_F32, R, FF);
    m.a_d = ggml_new_tensor_2d(cs, GGML_TYPE_F32, FF, R);    m.b_d = ggml_new_tensor_2d(cs, GGML_TYPE_F32, R, D);
    m.up = ggml_new_tensor_3d(cs, GGML_TYPE_F32, D, FF, m.n_local); m.gate = ggml_new_tensor_3d(cs, GGML_TYPE_F32, D, FF, m.n_local); m.down = ggml_new_tensor_3d(cs, GGML_TYPE_F32, FF, D, m.n_local);
    for (ggml_tensor * t : { m.emb, m.wr, m.head, m.a_up, m.b_up, m.a_gate, m.b_gate, m.a_d, m.b_d, m.up, m.gate, m.down }) { ggml_set_param(t); }
    ggml_set_name(m.emb, "emb"); ggml_set_name(m.wr, "wr"); ggml_set_name(m.head, "head");
    ggml_set_name(m.a_up, "a_up"); ggml_set_name(m.b_up, "b_up"); ggml_set_name(m.a_gate, "a_gate"); ggml_set_name(m.b_gate, "b_gate");
    ggml_set_name(m.a_d, "a_d"); ggml_set_name(m.b_d, "b_d"); ggml_set_name(m.up, "up"); ggml_set_name(m.gate, "gate"); ggml_set_name(m.down, "down");
    m.buf = ggml_backend_alloc_ctx_tensors(cs, be);

    m.tok = ggml_new_tensor_1d(c, GGML_TYPE_I32, T);          ggml_set_input(m.tok);
    m.bias = ggml_new_tensor_2d(c, GGML_TYPE_F32, E, 1);      ggml_set_input(m.bias);   // -1e4 on expert 7: never selected
    ggml_tensor * x = ggml_get_rows(c, m.emb, m.tok);                                            // [D, T]
    ggml_tensor * logits = ggml_mul_mat(c, m.wr, x);                                              // [E, T]
    // the DeepSeek V4 router score (sqrt(softplus(x))). EP_TEST_SOFTMAX=1 uses ggml_soft_max: before PR #72 its backward gave a wrong router gradient in this graph (in-place SOFT_MAX_BACK);
    // with #72 the one-step gradients agree (3e-6), the 20-step AdamW curve of wr still differs by 6e-3..1.6e-2 relative (near-zero gradient amplification), so it is not the default
    ggml_tensor * probs  = getenv("EP_TEST_SOFTMAX") ? ggml_soft_max(c, logits) : ggml_sqrt(c, ggml_softplus(c, logits));
    ggml_tensor * ids    = ggml_argsort_top_k(c, ggml_add(c, probs, m.bias), (int) K);   // the bias shifts the SELECTION only (as DeepSeek V4)                               // [K, T] I32
    ggml_tensor * w      = pick(c, probs, ids);                                                  // [K, T]
    w = ggml_div(c, w, ggml_sum_rows(c, w));
    w = ggml_reshape_3d(c, w, 1, K, T);

    ep_moe_args a;
    a.u = x; a.ids = ids; a.weights = w; a.gate = m.gate; a.up = m.up; a.down = m.down; a.layer = 0;
    // the shared adapter (build_lora_mm_id): ab = B (A x), broadcast to the slots when the input has one row per token
    a.mm_id = [&](ggml_tensor * we, ggml_tensor * xin, ggml_tensor * idt) {
        ggml_tensor * res = ggml_mul_mat_id(c, we, xin, idt);
        ggml_tensor *A = we == m.up ? m.a_up : we == m.gate ? m.a_gate : m.a_d, *B = we == m.up ? m.b_up : we == m.gate ? m.b_gate : m.b_d;
        ggml_tensor * ab = ggml_mul_mat(c, B, ggml_mul_mat(c, A, xin));
        if (!ggml_are_same_shape(ab, res)) { ab = ggml_repeat(c, ab, res); }
        return ggml_add_scaled(c, res, ab, LORA_SCALE);
    };
    ggml_tensor * moe = ep_moe_ffn(c, st, a);                                                    // [D, T]
    ggml_tensor * y = ggml_add(c, x, moe);
    m.out = ggml_mul_mat(c, m.head, y);                                                          // [V, T]
    ggml_set_output(m.out);
    m.gf = ggml_new_graph_custom(c, 4096, false);
    ggml_build_forward_expand(m.gf, m.out);
}

static void release(net & m) {
    if (m.buf) { ggml_backend_buffer_free(m.buf); }
    ggml_free(m.cs); ggml_free(m.cc);
    m = net();
}

static std::vector<float> get(const ggml_tensor * t) { std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); return v; }
static void put(ggml_tensor * t, const std::vector<float> & v) { EP_CHECK((size_t) ggml_nelements(t) == v.size()); ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); }

struct pars_ud { float lr; bool sgd; };
static ggml_opt_optimizer_params get_pars(void * ud) {
    pars_ud * u = (pars_ud *) ud;
    ggml_opt_optimizer_params r = ggml_opt_get_default_optimizer_params(nullptr);
    r.adamw.alpha = u->lr; r.adamw.wd = 0.0f; r.sgd.alpha = u->lr; r.sgd.wd = 0.0f;
    return r;
}

struct run_out {
    std::vector<double> loss;                       // per step
    std::map<std::string, std::vector<float>> p0, p1;   // parameters before / after (this rank's tensors)
    std::map<std::string, uint32_t> crc;            // crc of every replicated parameter at the end
    std::vector<std::vector<int64_t>> rows;         // per step: rows received by every EP rank
    bool failed = false;
    double fail_secs = 0;
};

static const char * REPL[] = { "emb", "wr", "head", "a_up", "b_up", "a_gate", "b_gate", "a_d", "b_d" };
static const char * LOCAL[] = { "up", "gate", "down" };

// one rank (or the single process when st == nullptr): trains `steps` steps on tokens [t0, t0 + T) of the combined batch. die_step >= 0: this rank dies (abort) at that step.
static run_out train(const full_params & fp, const tokens & tk, int64_t T, int64_t t0, ep_state * st, int steps, float lr, bool sgd, int die_step = -1) {
    run_out ro;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);
    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, 4096, false, true);
    net m;
    build_net(m, cpu, T, st);
    const bool ep = st && st->active();
    auto put_shard = [&](ggml_tensor * t, const std::vector<float> & full, size_t bpe_floats) {
        if (!ep) { put(t, full); return; }
        std::vector<uint8_t> sh = ep_shard_bytes(full.data(), bpe_floats * 4, st->layout, st->layout.rank);
        EP_CHECK(sh.size() == (size_t) ggml_nbytes(t));
        ggml_backend_tensor_set(t, sh.data(), 0, sh.size());
    };
    put(m.emb, fp.emb); put(m.wr, fp.wr); put(m.head, fp.head); put(m.a_up, fp.a_up); put(m.b_up, fp.b_up); put(m.a_gate, fp.a_gate); put(m.b_gate, fp.b_gate);
    put(m.a_d, fp.a_d); put(m.b_d, fp.b_d);
    put_shard(m.up, fp.up, D * FF); put_shard(m.gate, fp.gate, D * FF); put_shard(m.down, fp.down, FF * D);
    std::map<std::string, ggml_tensor *> by_name = { { "emb", m.emb }, { "wr", m.wr }, { "head", m.head }, { "a_up", m.a_up }, { "b_up", m.b_up }, { "a_gate", m.a_gate },
                                                     { "b_gate", m.b_gate }, { "a_d", m.a_d }, { "b_d", m.b_d }, { "up", m.up }, { "gate", m.gate }, { "down", m.down } };
    for (auto & kv : by_name) { ro.p0[kv.first] = get(kv.second); }

    pars_ud pu = { lr, sgd };
    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    op.optimizer = sgd ? GGML_OPT_OPTIMIZER_TYPE_SGD : GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    op.get_opt_pars = get_pars; op.get_opt_pars_ud = &pu;
    ggml_opt_context_t oc = ggml_opt_init(op);
    ggml_opt_set_reuse_graphs(oc, true);
    if (ep) {
        for (ggml_tensor * t : { m.up, m.gate, m.down }) { st->add_local_param(t); }
        ep_install_optimizer_hooks(st, oc, getenv("EP_TEST_NOVERIFY") == nullptr);
    }
    ggml_opt_prepare_alloc(oc, m.cc, m.gf, m.tok, m.out);
    ggml_opt_result_t res = ggml_opt_result_init();
    std::vector<float> bias(E, 0.0f);
    bias[E - 1] = -1e4f;
    std::vector<float> oh((size_t) V * T, 0.0f);
    for (int64_t i = 0; i < T; ++i) { oh[(size_t) i * V + tk.label[t0 + i]] = 1.0f; }
    const auto tstart = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        if (ep && s == die_step) { st->comm->abort("test: this rank dies"); ro.failed = true; break; }
        ggml_opt_alloc(oc, true);
        ggml_backend_tensor_set(m.tok, tk.tok.data() + t0, 0, T * 4);
        ggml_backend_tensor_set(m.bias, bias.data(), 0, bias.size() * 4);
        ggml_backend_tensor_set(ggml_opt_labels(oc), oh.data(), 0, oh.size() * 4);
        ggml_opt_result_reset(res);
        ggml_opt_eval(oc, res);
        if (ggml_opt_last_compute_status(oc) != GGML_STATUS_SUCCESS || (ep && st->failed.load())) {
            ro.failed = true;
            ro.fail_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tstart).count();
            break;
        }
        double l, u;
        ggml_opt_result_loss(res, &l, &u);
        ro.loss.push_back(l);
        if (ep) { ro.rows.push_back(st->take_rows_per_rank()); }
    }
    for (auto & kv : by_name) { ro.p1[kv.first] = get(kv.second); }
    for (const char * n : REPL) { ro.crc[n] = ep_tensor_crc(by_name[n]); }
    ggml_opt_result_free(res);
    ggml_opt_free(oc);
    release(m);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    return ro;
}

// ---- comparison helpers ---------------------------------------------------------------------------------------------------
static double max_abs(const std::vector<float> & a) { double m = 0; for (float x : a) { m = std::fmax(m, std::fabs(x)); } return m; }
// max |a - b| / max |b|
static double rel_err(const std::vector<float> & a, const std::vector<float> & b) {
    EP_CHECK(a.size() == b.size());
    double num = 0;
    for (size_t i = 0; i < a.size(); ++i) { num = std::fmax(num, std::fabs((double) a[i] - (double) b[i])); }
    return num / std::fmax(max_abs(b), 1e-30);
}
static std::vector<float> delta(const run_out & r, const std::string & n) {
    std::vector<float> d(r.p0.at(n).size());
    for (size_t i = 0; i < d.size(); ++i) { d[i] = r.p1.at(n)[i] - r.p0.at(n)[i]; }
    return d;
}
// the shard of the single process's tensor `full` (a [.., E] tensor) that rank r of `lay` owns
static std::vector<float> shard_of(const std::vector<float> & full, size_t per_expert, const ep_layout & lay) {
    std::vector<uint8_t> b = ep_shard_bytes(full.data(), per_expert * 4, lay, lay.rank);
    std::vector<float> o(b.size() / 4);
    memcpy(o.data(), b.data(), b.size());
    return o;
}

struct grid { int ep = 1, dp = 1; };

// runs the group (ep * dp ranks): rank g = replica * ep + ep_index, trains on block g of the combined batch
static std::vector<run_out> run_group(const full_params & fp, const tokens & tk, const grid & gr, ep_mode mode, bool interleaved, int steps, float lr, bool sgd, int die_rank = -1, int die_step = -1) {
    const int W = gr.ep * gr.dp;
    const int64_t T = NT / W;
    // EP group communicators (one per replica) and DP communicators (one per ep index)
    std::vector<std::vector<std::unique_ptr<tp_comm>>> epc(gr.dp), dpc(gr.ep);
    for (int d = 0; d < gr.dp; ++d) { epc[d] = ep_make_comms(gr.ep, 30000); }
    for (int e = 0; e < gr.ep; ++e) { dpc[e] = ep_make_comms(gr.dp, 30000); }
    std::vector<run_out> out(W);
    std::vector<std::unique_ptr<ep_state>> sts(W);
    for (int g = 0; g < W; ++g) {
        const int d = g / gr.ep, e = g % gr.ep;
        ep_layout lay{ E, gr.ep, e, interleaved };
        EP_CHECK(lay.validate().empty());
        sts[g] = std::make_unique<ep_state>(lay, gr.ep > 1 ? epc[d][e].get() : nullptr, mode);
        if (gr.dp > 1) { sts[g]->dp_comm = dpc[e][d].get(); sts[g]->dp_world = gr.dp; }
        sts[g]->mutant = g_mutant;
    }
    ep_run_ranks(W, 300, [&](int g) { out[g] = train(fp, tk, T, g * T, sts[g].get(), steps, lr, sgd, g == die_rank ? die_step : -1); });
    for (int g = 0; g < W; ++g) {
        if (sts[g]->failed.load()) { out[g].failed = true; }
    }
    return out;
}

// a rank that failed (or stopped early) leaves no usable result: report it as a failed check instead of reading missing data
static bool group_ok(const std::vector<run_out> & rk, size_t steps, const char * what) {
    for (size_t r = 0; r < rk.size(); ++r) {
        if (rk[r].failed || rk[r].loss.size() != steps) {
            CHECK(false, "%s: rank %zu did not complete its %zu steps (failed=%d, %zu steps done)", what, r, steps, (int) rk[r].failed, rk[r].loss.size());
            return false;
        }
    }
    return true;
}

static const char * mode_name(ep_mode m) { return m == EP_MODE_A2A ? "a2a" : "gather"; }

// ---- the tests ------------------------------------------------------------------------------------------------------------------------
static void test_grad(int N, ep_mode mode, bool interleaved) {
    const full_params fp = make_params();
    const tokens tk = make_tokens();
    const run_out ref = train(fp, tk, NT, 0, nullptr, 1, 1.0f, true);
    std::vector<run_out> rk = run_group(fp, tk, { N, 1 }, mode, interleaved, 1, 1.0f, true);
    if (!group_ok(rk, 1, "grad")) { return; }
    printf("grad %s N=%d%s: single loss %.6f\n", mode_name(mode), N, interleaved ? " interleaved" : "", ref.loss[0]);
    // tolerance: fp32 reduction order (the mean of N partial sums vs one sum over 24 tokens)
    const double TOL = 5e-5;
    double mean_loss = 0;
    for (int r = 0; r < N; ++r) { mean_loss += rk[r].loss[0] / N; }
    CHECK(std::fabs(mean_loss - ref.loss[0]) / ref.loss[0] < 1e-5, "mean of the rank losses %.7f vs single %.7f", mean_loss, ref.loss[0]);
    for (int r = 0; r < N; ++r) {
        ep_layout lay{ E, N, r, interleaved };
        double worst_repl = 0, worst_local = 0;
        for (const char * n : REPL) {
            const double e = rel_err(delta(rk[r], n), delta(ref, n));
            worst_repl = std::fmax(worst_repl, e);
            CHECK(e < TOL, "grad(%s) on rank %d differs from the single process: rel err %.2e (tol %.0e)", n, r, e, TOL);
            CHECK(max_abs(delta(ref, n)) > 1e-7, "grad(%s) of the single process is zero: the check would be vacuous", n);
        }
        for (const char * n : LOCAL) {
            const size_t per = (std::string(n) == "down" ? FF * D : D * FF);
            const double e = rel_err(delta(rk[r], n), shard_of(delta(ref, n), per, lay));
            worst_local = std::fmax(worst_local, e);
            CHECK(e < TOL, "grad(%s) slice on rank %d differs from the single process: rel err %.2e (tol %.0e)", n, r, e, TOL);
            CHECK(max_abs(delta(rk[r], n)) > 1e-7, "grad(%s) on rank %d is zero: the check would be vacuous", n, r);
        }
        printf("  rank %d: worst replicated grad err %.2e, worst expert-local grad err %.2e\n", r, worst_repl, worst_local);
    }
    // the replicated gradient (hence the parameter after the step) is bit-identical on every rank
    for (int r = 1; r < N; ++r) { for (const char * n : REPL) { CHECK(rk[r].crc.at(n) == rk[0].crc.at(n), "param %s differs between rank %d and rank 0 after the step", n, r); } }
}

static void test_curve(int N, ep_mode mode, bool interleaved) {
    const full_params fp = make_params();
    const tokens tk = make_tokens();
    const int steps = 20;
    const run_out ref = train(fp, tk, NT, 0, nullptr, steps, 4e-3f, false);
    std::vector<run_out> rk = run_group(fp, tk, { N, 1 }, mode, interleaved, steps, 4e-3f, false);
    if (!group_ok(rk, steps, "curve")) { return; }
    // the rank-mean of the losses is the single process loss
    double worst = 0;
    std::vector<double> mean(steps, 0.0);
    for (int s = 0; s < steps; ++s) {
        EP_CHECK((int) rk[0].loss.size() == steps);
        for (int r = 0; r < N; ++r) { mean[s] += rk[r].loss[s] / N; }
        worst = std::fmax(worst, std::fabs(mean[s] - ref.loss[s]));
    }
    printf("curve %s N=%d%s: loss %.5f -> %.5f (single %.5f -> %.5f), worst step gap %.2e\n", mode_name(mode), N, interleaved ? " interleaved" : "", mean[0], mean[steps - 1], ref.loss[0], ref.loss[steps - 1], worst);
    CHECK(worst < 2e-3, "loss curve deviates from the single process by %.3e (tol 2e-3)", worst);
    CHECK(ref.loss[steps - 1] < 0.7 * ref.loss[0], "the single process did not learn (%.4f -> %.4f)", ref.loss[0], ref.loss[steps - 1]);
    for (int r = 0; r < N; ++r) {
        ep_layout lay{ E, N, r, interleaved };
        for (const char * n : REPL) {
            CHECK(rk[r].crc.at(n) == rk[0].crc.at(n), "replicated param %s differs between rank %d and rank 0 (bit-identity broken)", n, r);
            CHECK(rel_err(rk[r].p1.at(n), ref.p1.at(n)) < 5e-3, "replicated param %s on rank %d far from the single process (%.2e)", n, r, rel_err(rk[r].p1.at(n), ref.p1.at(n)));
        }
        for (const char * n : LOCAL) {
            const size_t per = (std::string(n) == "down" ? FF * D : D * FF);
            const double e = rel_err(rk[r].p1.at(n), shard_of(ref.p1.at(n), per, lay));
            CHECK(e < 5e-3, "expert-local %s on rank %d is not the single process's slice (%.2e)", n, r, e);
            // ownership: the shard moved (it trains), and the expert nobody routes to is bit-for-bit unchanged
            CHECK(max_abs(delta(rk[r], n)) > 1e-4, "expert-local %s on rank %d did not train", n, r);
            const int64_t never = E - 1;
            if (lay.owner(never) == r) {
                const size_t off = (size_t) lay.local(never) * per;
                const bool same = std::equal(rk[r].p0.at(n).begin() + off, rk[r].p0.at(n).begin() + off + per, rk[r].p1.at(n).begin() + off);
                CHECK(same, "%s: the never-routed expert %d on rank %d changed", n, (int) never, r);
                printf("  rank %d owns the never-routed expert %d (%s): unchanged %s\n", r, (int) never, n, same ? "yes" : "NO");
            }
        }
    }
    // load balance: rows received per EP rank, summed over steps (every rank reports the same numbers)
    if (mode == EP_MODE_A2A) {
        std::vector<int64_t> tot(N, 0);
        for (auto & row : rk[0].rows) { for (int r = 0; r < N; ++r) { tot[r] += row[r]; } }
        printf("  rows received per rank over %d steps:", steps);
        int64_t all = 0;
        for (int r = 0; r < N; ++r) { printf(" %lld", (long long) tot[r]); all += tot[r]; }
        printf("  (total %lld = %d steps x %lld tokens x %d slots)\n", (long long) all, steps, (long long) NT, (int) K);
        CHECK(all == steps * NT * K, "rows received do not add up to tokens x slots");
        for (int r = 1; r < N; ++r) { CHECK(rk[r].rows == rk[0].rows, "rank %d reports a different load than rank 0", r); }
    }
}

static void test_dpxep() {
    const full_params fp = make_params();
    const tokens tk = make_tokens();
    const int steps = 20;
    const run_out ref = train(fp, tk, NT, 0, nullptr, steps, 4e-3f, false);
    std::vector<run_out> rk = run_group(fp, tk, { 2, 2 }, EP_MODE_A2A, false, steps, 4e-3f, false);
    if (!group_ok(rk, steps, "dpxep")) { return; }
    double worst = 0, first = 0, last = 0;
    for (int s = 0; s < steps; ++s) {
        double mean = 0;
        for (int g = 0; g < 4; ++g) { mean += rk[g].loss[s] / 4; }
        if (s == 0) { first = mean; }
        last = mean;
        worst = std::fmax(worst, std::fabs(mean - ref.loss[s]));
    }
    printf("dp x ep 2x2: loss %.5f -> %.5f (single %.5f -> %.5f), worst step gap %.2e\n", first, last, ref.loss[0], ref.loss[steps - 1], worst);
    CHECK(worst < 2e-3, "DP x EP loss curve deviates from the single process by %.3e", worst);
    for (int g = 0; g < 4; ++g) {
        ep_layout lay{ E, 2, g % 2, false };
        for (const char * n : REPL) { CHECK(rk[g].crc.at(n) == rk[0].crc.at(n), "replicated %s differs between rank %d and rank 0", n, g); }
        for (const char * n : LOCAL) {
            const size_t per = (std::string(n) == "down" ? FF * D : D * FF);
            CHECK(rel_err(rk[g].p1.at(n), shard_of(ref.p1.at(n), per, lay)) < 5e-3, "expert-local %s on grid rank %d is not the single process's slice", n, g);
        }
    }
    // the two replicas of the same shard hold bit-identical experts (the DP reduction of the local gradient)
    for (const char * n : LOCAL) {
        CHECK(rk[0].p1.at(n) == rk[2].p1.at(n) && rk[1].p1.at(n) == rk[3].p1.at(n), "expert shard %s differs between DP replicas", n);
    }
}

static void test_failure() {
    const full_params fp = make_params();
    const tokens tk = make_tokens();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<run_out> rk = run_group(fp, tk, { 3, 1 }, EP_MODE_A2A, false, 10, 4e-3f, false, /*die_rank=*/2, /*die_step=*/3);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("failure: rank 2 dies at step 3; rank 0 stopped after %zu steps (failed=%d), rank 1 after %zu steps (failed=%d), whole run %.2f s (collective timeout 30 s)\n",
           rk[0].loss.size(), (int) rk[0].failed, rk[1].loss.size(), (int) rk[1].failed, secs);
    CHECK(rk[0].failed && rk[1].failed && rk[2].failed, "a surviving rank did not notice the dead rank");
    CHECK(rk[0].loss.size() == 3 && rk[1].loss.size() == 3, "survivors ran %zu / %zu steps instead of stopping at the death step", rk[0].loss.size(), rk[1].loss.size());
    CHECK(secs < 10.0, "the survivors needed %.1f s (they must not wait for the collective timeout)", secs);
}

int main() {
    ggml_backend_load_all();
    if (const char * m = getenv("EP_TEST_MUTANT")) { g_mutant = atoi(m); printf("MUTANT %d active: this run must FAIL\n", g_mutant); }
    for (int N : { 2, 3, 4 }) {
        if (want("grad_a2a")) { test_grad(N, EP_MODE_A2A, false); }
    }
    if (want("grad_il")) { test_grad(3, EP_MODE_A2A, true); }
    if (want("grad_gather")) { for (int N : { 2, 3 }) { test_grad(N, EP_MODE_GATHER, false); } }
    for (int N : { 2, 3, 4 }) {
        if (want("curve_a2a")) { test_curve(N, EP_MODE_A2A, false); }
    }
    if (want("curve_gather")) { test_curve(3, EP_MODE_GATHER, false); }
    if (want("curve_il")) { test_curve(3, EP_MODE_A2A, true); }
    if (want("dpxep")) { test_dpxep(); }
    if (want("failure")) { test_failure(); }
    if (g_fail) { fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    printf("test-ep-moe: PASS\n");
    return 0;
}
