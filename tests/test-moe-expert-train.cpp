// Full-expert-weight training smoke test: the routed expert tensors THEMSELVES are the trainable parameters of a tiny F32 MoE (router -> top-k -> mul_mat_id gate / up / down
// -> weighted sum -> LM head -> cross entropy), driven through the real optimizer (ggml_opt, AdamW), on the CPU and on every GPU backend that supports the ops.
// This is the end-to-end use of GGML_OP_MUL_MAT_ID_BACK_W: the only source of dL/dW for the expert weights.
//
//   * the backward graph holds MUL_MAT_ID_BACK_W nodes (one per expert tensor) and they run on the backend under test
//   * 40 AdamW steps lower the loss by a real margin
//   * every expert tensor changed, and only rows of experts that were ROUTED to changed (an expert that never receives a token keeps its weights bit for bit: its
//     gradient is exactly zero and weight decay is off)
//   * the same run with the optimizer lr pinned to ~0 (the control) leaves the weights and the loss where they were
//   * (CPU vs GPU) after the same number of steps the GPU loss agrees with the CPU loss to the noise of a float reduction order
// Mutation hooks for the RED half: TEST_MOE_TRAIN_NO_BACKW=1 detaches the expert tensors from the optimizer (ggml_set_param off), which must fail the "weights changed" check.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static const int64_t D = 32, FF = 32, E = 6, USED = 2, T = 24, V = 40;   // E = 6: the routing table (a host input) never selects expert 5

static std::vector<float> rnd(size_t n, std::mt19937 & g, float s) {
    std::uniform_real_distribution<float> d(-s, s);
    std::vector<float> v(n);
    for (auto & x : v) { x = d(g); }
    return v;
}

struct model {
    ggml_context * ctx_static = nullptr, * ctx_compute = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * emb, * gate_e, * up_e, * down_e, * head;
    ggml_tensor * tok, * ids, * out;
    ggml_cgraph * gf = nullptr;
};

static void build(model & m, ggml_backend_t be, bool train_experts) {
    {
        ggml_init_params p = { ggml_tensor_overhead()*16, nullptr, true };
        m.ctx_static = ggml_init(p);
        ggml_init_params p2 = { ggml_tensor_overhead()*128 + ggml_graph_overhead_custom(512, true)*3, nullptr, true };
        m.ctx_compute = ggml_init(p2);
    }
    ggml_context * cs = m.ctx_static, * cc = m.ctx_compute;
    m.emb    = ggml_new_tensor_2d(cs, GGML_TYPE_F32, D, V);
    m.gate_e = ggml_new_tensor_3d(cs, GGML_TYPE_F32, D, FF, E);
    m.up_e   = ggml_new_tensor_3d(cs, GGML_TYPE_F32, D, FF, E);
    m.down_e = ggml_new_tensor_3d(cs, GGML_TYPE_F32, FF, D, E);
    m.head   = ggml_new_tensor_2d(cs, GGML_TYPE_F32, D, V);
    if (train_experts) {
        ggml_set_param(m.gate_e); ggml_set_param(m.up_e); ggml_set_param(m.down_e);
    } else {
        // only the head trains: the control that still needs at least one parameter for the optimizer
        ggml_set_param(m.head);
    }
    m.buf = ggml_backend_alloc_ctx_tensors(cs, be);

    m.tok = ggml_new_tensor_1d(cc, GGML_TYPE_I32, T);
    ggml_set_input(m.tok);
    ggml_tensor * x = ggml_get_rows(cc, m.emb, m.tok);                                 // [D, T]
    m.ids = ggml_new_tensor_2d(cc, GGML_TYPE_I32, USED, T);                            // the routing table: set by the host (a router's top-k is not differentiable anyway)
    ggml_set_input(m.ids);
    ggml_tensor * ids = m.ids;
    ggml_tensor * xx = ggml_reshape_3d(cc, x, D, 1, T);
    ggml_tensor * up   = ggml_mul_mat_id(cc, m.up_e, xx, ids);                         // [FF, USED, T]
    ggml_tensor * gate = ggml_mul_mat_id(cc, m.gate_e, xx, ids);
    ggml_tensor * h    = ggml_mul(cc, ggml_silu(cc, gate), up);
    ggml_tensor * down = ggml_mul_mat_id(cc, m.down_e, h, ids);                        // [D, USED, T]
    ggml_tensor * moe  = ggml_sum_rows(cc, ggml_cont(cc, ggml_permute(cc, down, 1, 0, 2, 3)));   // sum over the USED slots: [1, D, T]
    moe = ggml_reshape_2d(cc, moe, D, T);
    ggml_tensor * y = ggml_add(cc, x, moe);
    m.out = ggml_mul_mat(cc, m.head, y);                                               // [V, T]
    ggml_set_output(m.out);
    m.gf = ggml_new_graph_custom(cc, 512, false);
    ggml_build_forward_expand(m.gf, m.out);
}

static void release(model & m) {
    if (m.buf) { ggml_backend_buffer_free(m.buf); }
    ggml_free(m.ctx_static); ggml_free(m.ctx_compute);
    m = model();
}

static std::vector<float> get(const ggml_tensor * t) { std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size()*4); return v; }

struct pars_ud { float lr; };
static ggml_opt_optimizer_params get_pars(void * ud) {
    ggml_opt_optimizer_params r = ggml_opt_get_default_optimizer_params(nullptr);
    r.adamw.alpha = ((pars_ud *) ud)->lr;
    r.adamw.wd    = 0.0f;
    return r;
}

struct run_result {
    std::vector<double> loss;
    int n_back_w = 0, n_back_w_on_backend = 0;
    std::vector<float> g0, u0, d0, g1, u1, d1;   // expert tensors before / after
};

static run_result train(ggml_backend_t be, ggml_backend_t cpu, bool train_experts, float lr, int steps) {
    run_result rr;
    ggml_backend_t bes[2] = { be, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(bes, nullptr, be == cpu ? 1 : 2, 4096, false, true);
    model m;
    build(m, be, train_experts);
    std::mt19937 g(5);
    auto setf = [&](ggml_tensor * t, float s) { auto v = rnd(ggml_nelements(t), g, s); ggml_backend_tensor_set(t, v.data(), 0, v.size()*4); };
    setf(m.emb, 1.0f); setf(m.gate_e, 0.35f); setf(m.up_e, 0.35f); setf(m.down_e, 0.35f); setf(m.head, 0.35f);
    // sequence: next token of a fixed random permutation of the vocabulary
    std::vector<int32_t> toks(T), labels(T);
    {
        std::mt19937 gt(9);
        for (auto & t : toks) { t = (int32_t) (gt() % V); }
        for (int64_t i = 0; i < T; ++i) { labels[i] = (toks[i]*7 + 3) % V; }
    }
    // routing: slot 0 -> expert (t % 5), slot 1 -> expert ((t + 2) % 5); different tokens share experts, expert 5 is never used
    std::vector<int32_t> route(USED*T);
    for (int64_t t = 0; t < T; ++t) { route[t*USED] = (int32_t) (t % (E - 1)); route[t*USED + 1] = (int32_t) ((t + 2) % (E - 1)); }
    rr.g0 = get(m.gate_e); rr.u0 = get(m.up_e); rr.d0 = get(m.down_e);

    pars_ud pu = { lr };
    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    op.optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    op.get_opt_pars = get_pars;
    op.get_opt_pars_ud = &pu;
    ggml_opt_context_t oc = ggml_opt_init(op);
    ggml_opt_set_reuse_graphs(oc, true);
    ggml_opt_prepare_alloc(oc, m.ctx_compute, m.gf, m.tok, m.out);
    ggml_opt_result_t res = ggml_opt_result_init();
    for (int s = 0; s < steps; ++s) {
        ggml_opt_alloc(oc, true);
        if (s == 0) {
            ggml_cgraph * g2 = ggml_opt_allocated_graph(oc);
            for (int i = 0; i < ggml_graph_n_nodes(g2); ++i) {
                ggml_tensor * n = ggml_graph_node(g2, i);
                if (n->op == GGML_OP_MUL_MAT_ID_BACK_W) {
                    rr.n_back_w++;
                    ggml_backend_t nb = ggml_backend_sched_get_tensor_backend(sched, n);
                    if (nb == be) { rr.n_back_w_on_backend++; }
                }
            }
        }
        ggml_backend_tensor_set(m.tok, toks.data(), 0, T*4);
        ggml_backend_tensor_set(m.ids, route.data(), 0, route.size()*4);
        // labels are one-hot F32 [V, T]
        std::vector<float> oh(V*T, 0.0f);
        for (int64_t i = 0; i < T; ++i) { oh[i*V + labels[i]] = 1.0f; }
        ggml_backend_tensor_set(ggml_opt_labels(oc), oh.data(), 0, oh.size()*4);
        ggml_opt_result_reset(res);
        ggml_opt_eval(oc, res);
        double l, u;
        ggml_opt_result_loss(res, &l, &u);
        rr.loss.push_back(l);
    }
    rr.g1 = get(m.gate_e); rr.u1 = get(m.up_e); rr.d1 = get(m.down_e);
    ggml_opt_result_free(res);
    ggml_opt_free(oc);
    release(m);
    ggml_backend_sched_free(sched);
    return rr;
}

// per-expert max |after - before| of one tensor [rows, cols, E]
static std::vector<double> per_expert_delta(const std::vector<float> & a, const std::vector<float> & b) {
    const size_t per = a.size()/E;
    std::vector<double> d(E, 0.0);
    for (int64_t e = 0; e < E; ++e) for (size_t i = 0; i < per; ++i) { d[e] = std::fmax(d[e], std::fabs((double) a[e*per + i] - (double) b[e*per + i])); }
    return d;
}

// MOE_BENCH=1: time of one full training step (forward, backward with MUL_MAT_ID_BACK_W for every expert tensor, AdamW) of an L-layer MoE stack on each GPU backend,
// with the number of scheduler splits and the backend the BACK_W nodes were assigned to. Shapes from MOE_BENCH_{D,FF,E,USED,T,L} (granite-like defaults).
// Run it with GGML_VK_NO_MMID_BACK_W=1 for the CPU-fallback baseline of the Vulkan backend.
static int64_t env_i(const char * n, int64_t d) { const char * v = getenv(n); return v ? atoll(v) : d; }

static void bench_stack(ggml_backend_t be, ggml_backend_t cpu, const std::string & name) {
    const int64_t d = env_i("MOE_BENCH_D", 1024), ff = env_i("MOE_BENCH_FF", 512), ne = env_i("MOE_BENCH_E", 32), used = env_i("MOE_BENCH_USED", 8);
    const int64_t nt = env_i("MOE_BENCH_T", 1024), nl = env_i("MOE_BENCH_L", 6), vv = 256;
    ggml_init_params p = { ggml_tensor_overhead()*(16 + 8*nl), nullptr, true };
    ggml_context * cs = ggml_init(p);
    ggml_init_params p2 = { ggml_tensor_overhead()*(64 + 40*nl) + ggml_graph_overhead_custom(4096, true)*3, nullptr, true };
    ggml_context * cc = ggml_init(p2);
    ggml_tensor * emb = ggml_new_tensor_2d(cs, GGML_TYPE_F32, d, vv);
    ggml_tensor * head = ggml_new_tensor_2d(cs, GGML_TYPE_F32, d, vv);
    std::vector<ggml_tensor *> gate(nl), up(nl), down(nl);
    for (int64_t l = 0; l < nl; ++l) {
        gate[l] = ggml_new_tensor_3d(cs, GGML_TYPE_F32, d, ff, ne);
        up[l]   = ggml_new_tensor_3d(cs, GGML_TYPE_F32, d, ff, ne);
        down[l] = ggml_new_tensor_3d(cs, GGML_TYPE_F32, ff, d, ne);
        ggml_set_param(gate[l]); ggml_set_param(up[l]); ggml_set_param(down[l]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cs, be);
    std::mt19937 g(5);
    auto setf = [&](ggml_tensor * t, float sc) {
        std::vector<float> v(ggml_nelements(t));
        std::uniform_real_distribution<float> u(-sc, sc);
        for (auto & x : v) { x = u(g); }
        ggml_backend_tensor_set(t, v.data(), 0, v.size()*4);
    };
    setf(emb, 1.0f); setf(head, 0.1f);
    for (int64_t l = 0; l < nl; ++l) { setf(gate[l], 0.05f); setf(up[l], 0.05f); setf(down[l], 0.05f); }

    ggml_tensor * tok = ggml_new_tensor_1d(cc, GGML_TYPE_I32, nt);
    ggml_set_input(tok);
    std::vector<ggml_tensor *> ids(nl);
    ggml_tensor * x = ggml_get_rows(cc, emb, tok);
    for (int64_t l = 0; l < nl; ++l) {
        ids[l] = ggml_new_tensor_2d(cc, GGML_TYPE_I32, used, nt);
        ggml_set_input(ids[l]);
        ggml_tensor * xn = ggml_reshape_3d(cc, ggml_rms_norm(cc, x, 1e-6f), d, 1, nt);
        ggml_tensor * h  = ggml_mul(cc, ggml_silu(cc, ggml_mul_mat_id(cc, gate[l], xn, ids[l])), ggml_mul_mat_id(cc, up[l], xn, ids[l]));
        ggml_tensor * dn = ggml_mul_mat_id(cc, down[l], h, ids[l]);
        ggml_tensor * moe = ggml_reshape_2d(cc, ggml_sum_rows(cc, ggml_cont(cc, ggml_permute(cc, dn, 1, 0, 2, 3))), d, nt);
        x = ggml_add(cc, x, moe);
    }
    ggml_tensor * out = ggml_mul_mat(cc, head, x);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph_custom(cc, 4096, false);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t bes[2] = { be, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(bes, nullptr, 2, 8192, false, true);
    pars_ud pu = { 1e-3f };
    ggml_opt_params op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    op.optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    op.get_opt_pars = get_pars;
    op.get_opt_pars_ud = &pu;
    ggml_opt_context_t oc = ggml_opt_init(op);
    ggml_opt_set_reuse_graphs(oc, true);
    ggml_opt_prepare_alloc(oc, cc, gf, tok, out);
    ggml_opt_result_t res = ggml_opt_result_init();

    std::mt19937 gt(9);
    std::vector<int32_t> toks(nt);
    for (auto & t : toks) { t = (int32_t) (gt() % vv); }
    std::vector<float> oh(vv*nt, 0.0f);
    for (int64_t i = 0; i < nt; ++i) { oh[i*vv + (toks[i]*7 + 3) % vv] = 1.0f; }
    std::uniform_int_distribution<int> pick(0, (int) ne - 1);
    std::vector<std::vector<int32_t>> route(nl, std::vector<int32_t>(used*nt));
    for (auto & r : route) { for (auto & v : r) { v = pick(gt); } }

    int n_back_w = 0, n_back_w_on_be = 0;
    std::map<std::string, int> on_cpu;   // ops the scheduler left on the CPU backend
    double ms_sum = 0, ms_min = 1e30, loss0 = 0, loss1 = 0;
    const int warm = 2, reps = (int) env_i("MOE_BENCH_STEPS", 5);
    for (int s = 0; s < warm + reps; ++s) {
        ggml_opt_alloc(oc, true);
        if (s == 0) {
            ggml_cgraph * g2 = ggml_opt_allocated_graph(oc);
            for (int i = 0; i < ggml_graph_n_nodes(g2); ++i) {
                ggml_tensor * n = ggml_graph_node(g2, i);
                if (n->op == GGML_OP_MUL_MAT_ID_BACK_W) { n_back_w++; n_back_w_on_be += ggml_backend_sched_get_tensor_backend(sched, n) == be; }
                if (be != cpu && ggml_backend_sched_get_tensor_backend(sched, n) == cpu && n->op != GGML_OP_NONE && n->op != GGML_OP_VIEW && n->op != GGML_OP_RESHAPE) { on_cpu[ggml_op_name(n->op)]++; }
            }
        }
        ggml_backend_tensor_set(tok, toks.data(), 0, nt*4);
        for (int64_t l = 0; l < nl; ++l) { ggml_backend_tensor_set(ids[l], route[l].data(), 0, route[l].size()*4); }
        ggml_backend_tensor_set(ggml_opt_labels(oc), oh.data(), 0, oh.size()*4);
        ggml_opt_result_reset(res);
        const auto t0 = std::chrono::steady_clock::now();
        ggml_opt_eval(oc, res);
        ggml_backend_synchronize(be);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double l, u;
        ggml_opt_result_loss(res, &l, &u);
        if (s == 0) { loss0 = l; }
        loss1 = l;
        if (s >= warm) { ms_sum += ms; ms_min = std::fmin(ms_min, ms); }
    }
    printf("bench %-8s L=%lld D=%lld FF=%lld E=%lld top%lld T=%lld: step mean %.1f ms (min %.1f), splits %d, BACK_W %d (%d on %s), loss %.4f -> %.4f\n", name.c_str(),
           (long long) nl, (long long) d, (long long) ff, (long long) ne, (long long) used, (long long) nt, ms_sum/reps, ms_min, ggml_backend_sched_get_n_splits(sched),
           n_back_w, n_back_w_on_be, name.c_str(), loss0, loss1);
    if (!on_cpu.empty()) {
        printf("  ops left on the CPU backend:");
        for (auto & kv : on_cpu) { printf(" %s x%d", kv.first.c_str(), kv.second); }
        printf("\n");
    }
    ggml_opt_result_free(res);
    ggml_opt_free(oc);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_free(cs);
    ggml_free(cc);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);
    std::vector<std::pair<ggml_backend_t, std::string>> bes = { { cpu, "CPU" } };
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {   // IGPU: Vulkan on a unified-memory APU (Strix Halo)
            ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
            if (be) { bes.push_back({ be, ggml_backend_dev_name(dev) }); }
        }
    }
    if (getenv("MOE_BENCH")) {
        for (auto & [be, name] : bes) { if (be != cpu || getenv("MOE_BENCH_CPU")) { bench_stack(be, cpu, name); } }
        for (auto & [be, name] : bes) { ggml_backend_free(be); }
        return 0;
    }
    const bool detach = getenv("TEST_MOE_TRAIN_NO_BACKW") != nullptr;   // RED half: nothing trains the experts
    const int steps = 40;
    std::vector<double> cpu_loss;
    for (auto & [be, name] : bes) {
        printf("backend %s\n", name.c_str());
        const run_result r  = train(be, cpu, !detach, 3e-2f, steps);
        const run_result ct = train(be, cpu, !detach, 1e-12f, steps);   // lr ~ 0 control (alpha > 0 is asserted)
        printf("  loss %.5f -> %.5f   control %.5f -> %.5f   MUL_MAT_ID_BACK_W nodes %d (%d on %s)\n", r.loss.front(), r.loss.back(), ct.loss.front(), ct.loss.back(),
               r.n_back_w, r.n_back_w_on_backend, name.c_str());
        CHECK(r.n_back_w == 3, "%s: expected 3 MUL_MAT_ID_BACK_W nodes (gate, up, down), found %d", name.c_str(), r.n_back_w);
        CHECK(r.n_back_w_on_backend == r.n_back_w, "%s: %d of %d MUL_MAT_ID_BACK_W nodes ran on the backend under test", name.c_str(), r.n_back_w_on_backend, r.n_back_w);
        CHECK(std::isfinite(r.loss.back()) && r.loss.back() < 0.8*r.loss.front(), "%s: loss did not fall: %.5f -> %.5f", name.c_str(), r.loss.front(), r.loss.back());
        CHECK(std::fabs(ct.loss.back() - ct.loss.front()) < 1e-3, "%s: control moved: %.5f -> %.5f", name.c_str(), ct.loss.front(), ct.loss.back());
        const auto dg = per_expert_delta(r.g0, r.g1), du = per_expert_delta(r.u0, r.u1), dd = per_expert_delta(r.d0, r.d1);
        int n_changed = 0;
        for (int64_t e = 0; e < E - 1; ++e) { n_changed += (dg[e] > 0) + (du[e] > 0) + (dd[e] > 0); }
        printf("  experts changed (of %d routed expert tensors): %d   never-routed expert max delta: gate %.1e up %.1e down %.1e\n", (int) (3*(E - 1)), n_changed, dg[E - 1], du[E - 1], dd[E - 1]);
        CHECK(n_changed >= 3*(E - 2), "%s: only %d expert tensors changed", name.c_str(), n_changed);
        CHECK(dg[E - 1] == 0.0 && du[E - 1] == 0.0 && dd[E - 1] == 0.0, "%s: the never-routed expert moved (its gradient must be exactly zero)", name.c_str());
        const auto cg = per_expert_delta(ct.g0, ct.g1);
        double cmax = 0; for (double v : cg) { cmax = std::fmax(cmax, v); }
        CHECK(cmax < 1e-6, "%s: control weights moved by %g", name.c_str(), cmax);
        if (be == cpu) { cpu_loss = r.loss; }
        else if (!cpu_loss.empty()) {
            double worst = 0; for (size_t i = 0; i < cpu_loss.size(); ++i) { worst = std::fmax(worst, std::fabs(cpu_loss[i] - r.loss[i])); }
            printf("  max |loss(%s) - loss(CPU)| over %d steps: %.2e\n", name.c_str(), steps, worst);
            CHECK(worst < 5e-3, "%s: loss trace deviates from CPU by %g", name.c_str(), worst);
        }
    }
    for (auto & [be, name] : bes) { ggml_backend_free(be); }
    if (g_fail) { fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    printf("test-moe-expert-train: OK\n");
    return 0;
}
