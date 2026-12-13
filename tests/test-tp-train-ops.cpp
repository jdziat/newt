// Backward of the tensor-parallel collectives (src/llama-tp-ops.h, "training"), op level: a tiny Megatron-style block on 3 in-process ranks (loopback TCP, the
// communicator the cluster runs) against the same block on one process.
//
//   x0   replicated trainable activation [D, T]          (stands for the embedding / residual stream: its gradient must be the SAME on every rank and equal the
//                                                         single-process one; the residual path reaches it without a collective, the sharded path through tp_enter)
//   W0   replicated trainable [D, D]                     (a replicated parameter consumed BEFORE the sharded region: identical whole gradient everywhere)
//   Wc_r column-parallel shard [D, F_r] of Wc [D, F]     (sharded parameter: its gradient is its own slice)
//   Wr_r row-parallel shard [F_r, D] of Wr [F, D]        (sharded parameter)
//   Wo_r vocab slice [D, V_r] of Wo [D, V]               (sharded parameter, logits gathered with tp_logits_all)
//
//   h = W0 x0 ; a = Wc^T tp_enter(h) ; z = silu(a) ; y = tp_allreduce(Wr^T z) ; o = y + x0 ; logits = tp_logits_all(Wo^T tp_enter(o)) ; loss = CE(logits, labels)
//
// Checks: the loss and every gradient (replicated ones on every rank, sharded ones slice by slice) equal the single process within the fp32 reduction-order
// noise; the replicated gradients are BIT-identical across the ranks (the hub sums in rank order and broadcasts the result).
// TP_TRAIN_OPS_MUTANT=<name> breaks the op on purpose (the test must then FAIL: it proves every assertion can fail):
//   no_enter     the sharded regions read h and o directly (no all-reduce of their gradients)
//   enter_twice  the residual path ALSO goes through tp_enter (the replicated consumer's gradient is counted n_ranks times)
// (the mutations of the library backwards themselves, tp_allreduce / tp_enter / tp_logits_all, were made in src/llama-tp-ops.cpp and are in the task report)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "../src/llama-tp.h"
#include "../src/llama-tp-ops.h"
#include "../src/llama-tp-shard.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); fflush(stderr); _exit(1); } } while (0)

static const int64_t D = 32, T = 8, F = 96, V = 768, NR = 3;

struct weights_full {
    std::vector<float> x0, W0, Wc, Wr, Wo;      // Wc [D, F] (ne0 = D), Wr [F, D], Wo [D, V]
    std::vector<int32_t> labels;
};

static weights_full make_weights() {
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    weights_full w;
    auto fill = [&](std::vector<float> & v, size_t n, float s) { v.resize(n); for (auto & x : v) x = nd(rng) * s; };
    fill(w.x0, D * T, 1.0f);
    fill(w.W0, D * D, 0.5f);
    fill(w.Wc, D * F, 0.5f);
    fill(w.Wr, F * D, 0.5f);
    fill(w.Wo, D * V, 0.5f);
    w.labels.resize(T);
    for (auto & l : w.labels) l = (int32_t) (rng() % V);
    return w;
}

struct grads {
    double loss = 0;
    std::vector<float> x0, W0, Wc, Wr, Wo;   // for a rank: x0 / W0 full, Wc / Wr / Wo are the rank's slice
};

// slice of a full row-major-by-ne1 matrix: a ggml tensor [ne0, ne1] stores ne1 rows of ne0 floats; a slice along ne1 is contiguous, a slice along ne0 is not
static std::vector<float> slice_ne1(const std::vector<float> & full, int64_t ne0, int64_t b, int64_t c) {
    return std::vector<float>(full.begin() + b * ne0, full.begin() + (b + c) * ne0);
}
static std::vector<float> slice_ne0(const std::vector<float> & full, int64_t ne0, int64_t ne1, int64_t b, int64_t c) {
    std::vector<float> o((size_t) (c * ne1));
    for (int64_t j = 0; j < ne1; ++j) for (int64_t i = 0; i < c; ++i) o[j * c + i] = full[j * ne0 + b + i];
    return o;
}

static std::vector<float> get(const ggml_tensor * t) { std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); return v; }
static void set(ggml_tensor * t, const std::vector<float> & v) { CHECK((size_t) ggml_nelements(t) == v.size()); ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); }

// one forward + backward. st == nullptr: the single process with the full weights; else this rank's slices
static grads run(const weights_full & w, tp_graph_state * st, const std::string & mutant) {
    const int rank = st ? st->rank : 0;
    int64_t fb = 0, fc = F, vb = 0, vc = V;
    if (st) {
        fc = F / NR; fb = fc * rank;                 // an even split of the toy FF dim
        const tp_tensor_shape full = { { 1, V, 1, 1 }, GGML_TYPE_F32 };
        const tp_shard sh = tp_plan_shard("output.weight", full, rank, st->shares, GGML_TYPE_F32, st->n_head, 0, st->n_group);
        CHECK(sh.kind == tp_split::VOCAB);
        vb = sh.begin; vc = sh.count;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
    ggml_tensor * W0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);
    ggml_tensor * Wc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, fc);
    ggml_tensor * Wr = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fc, D);
    ggml_tensor * Wo = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, vc);
    ggml_tensor * lab = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, T);
    for (ggml_tensor * p : { x0, W0, Wc, Wr, Wo }) ggml_set_param(p);
    ggml_set_input(lab);
    ggml_tensor * h = ggml_mul_mat(ctx, W0, x0);                                   // [D, T]
    ggml_tensor * hin = st && mutant != "no_enter" ? tp_enter(ctx, h, st, 0) : h;
    ggml_tensor * z = ggml_silu(ctx, ggml_mul_mat(ctx, Wc, hin));                  // [fc, T]
    ggml_tensor * y = ggml_mul_mat(ctx, Wr, z);                                    // [D, T] (partial under TP)
    if (st) y = tp_allreduce(ctx, y, st, 0, TP_SITE_ATTN);
    ggml_tensor * res = st && mutant == "enter_twice" ? tp_enter(ctx, x0, st, 1) : x0;
    ggml_tensor * o = ggml_add(ctx, y, res);
    // o is replicated and feeds the vocab-sharded head: it enters sharded compute exactly like h does
    ggml_tensor * oin = st && mutant != "no_enter" ? tp_enter(ctx, o, st, 2) : o;
    ggml_tensor * logits = ggml_mul_mat(ctx, Wo, oin);                             // [vc, T]
    if (st) logits = tp_logits_all(ctx, logits, V, st);
    ggml_tensor * loss = ggml_cross_entropy_loss(ctx, logits, lab);
    ggml_set_loss(loss);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, true);
    ggml_build_forward_expand(gf, loss);
    ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    CHECK(ggml_gallocr_alloc_graph(ga, gf));
    set(x0, w.x0); set(W0, w.W0);
    set(Wc, st ? slice_ne1(w.Wc, D, fb, fc) : w.Wc);
    set(Wr, st ? slice_ne0(w.Wr, F, D, fb, fc) : w.Wr);
    set(Wo, st ? slice_ne1(w.Wo, D, vb, vc) : w.Wo);
    std::vector<float> lv((size_t) (V * T), 0.0f);
    for (int64_t t = 0; t < T; ++t) lv[t * V + w.labels[t]] = 1.0f;
    set(lab, lv);
    ggml_graph_reset(gf);
    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
    if (st) CHECK(!st->failed.load());
    grads g;
    g.loss = get(loss)[0];
    g.x0 = get(ggml_graph_get_grad(gf, x0));
    g.W0 = get(ggml_graph_get_grad(gf, W0));
    g.Wc = get(ggml_graph_get_grad(gf, Wc));
    g.Wr = get(ggml_graph_get_grad(gf, Wr));
    g.Wo = get(ggml_graph_get_grad(gf, Wo));
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return g;
}

static double rel_err(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { num = std::max(num, (double) std::fabs(a[i] - b[i])); den = std::max(den, (double) std::fabs(b[i])); }
    return num / std::max(den, 1e-30);
}

int main() {
    const char * mut_env = getenv("TP_TRAIN_OPS_MUTANT");
    const std::string mutant = mut_env ? mut_env : "";
    const weights_full w = make_weights();
    const grads ref = run(w, nullptr, "");
    printf("single process: loss %.6f  |grad x0| max %.3e\n", ref.loss, (double) *std::max_element(ref.x0.begin(), ref.x0.end()));
    CHECK(std::isfinite(ref.loss));

    // the 3 ranks
    uint16_t port = 0;
    int fd = tp_listen(0, &port);
    CHECK(fd >= 0);
    std::vector<std::unique_ptr<tp_comm>> comms(NR);
    std::vector<std::unique_ptr<tp_graph_state>> states(NR);
    std::vector<grads> out(NR);
    auto fut = std::async(std::launch::async, [&]() {
        std::vector<std::thread> th;
        for (int i = 0; i < NR; ++i) {
            th.emplace_back([&, i]() {
                tp_config c;
                c.rank = i; c.n_ranks = (int) NR; c.shares = { 1, 1, 1 }; c.build_hash = "tp-train-ops"; c.connect_timeout_ms = 20000; c.wire_f32 = true;
                if (i == 0) c.listen_fd = fd; else c.peers = { "127.0.0.1:" + std::to_string(port) };
                comms[i] = tp_comm::create(c);
                CHECK(comms[i]);
                comms[i]->set_timeout_ms(60000);
                comms[i]->set_spin_us(200);
                states[i] = std::make_unique<tp_graph_state>(comms[i].get(), i, (int) NR, std::vector<double>{ 1, 1, 1 }, 12);
                CHECK(tp_training_refusal(states[i].get()).empty());
                out[i] = run(w, states[i].get(), mutant);
            });
        }
        for (auto & t : th) t.join();
    });
    if (fut.wait_for(std::chrono::seconds(120)) != std::future_status::ready) { fprintf(stderr, "HANG\n"); _exit(2); }
    fut.get();

    bool ok = true;
    auto check = [&](const char * what, double e, double tol) {
        const bool pass = e <= tol;
        printf("  %-34s rel err %.3e  (tol %.0e) %s\n", what, e, tol, pass ? "ok" : "FAIL");
        ok = ok && pass;
    };
    const double TOL = 2e-5;   // fp32 reduction order (3 partial sums vs one dot) and the summed vocab slices
    for (int r = 0; r < NR; ++r) {
        printf("rank %d\n", r);
        check("loss", std::fabs(out[r].loss - ref.loss) / std::fabs(ref.loss), TOL);
        check("grad x0 (replicated, whole)", rel_err(out[r].x0, ref.x0), TOL);
        check("grad W0 (replicated, whole)", rel_err(out[r].W0, ref.W0), TOL);
        const int64_t fc = F / NR, fb = fc * r;
        check("grad Wc (own slice)", rel_err(out[r].Wc, slice_ne1(ref.Wc, D, fb, fc)), TOL);
        check("grad Wr (own slice)", rel_err(out[r].Wr, slice_ne0(ref.Wr, F, D, fb, fc)), TOL);
        const tp_tensor_shape full = { { 1, V, 1, 1 }, GGML_TYPE_F32 };
        const tp_shard sh = tp_plan_shard("output.weight", full, r, states[r]->shares, GGML_TYPE_F32, states[r]->n_head, 0, states[r]->n_group);
        check("grad Wo (own vocab slice)", rel_err(out[r].Wo, slice_ne1(ref.Wo, D, sh.begin, sh.count)), TOL);
    }
    // replicated gradients: BIT-identical on every rank
    for (int r = 1; r < NR; ++r) {
        const bool same = out[r].x0 == out[0].x0 && out[r].W0 == out[0].W0 && out[r].loss == out[0].loss;
        printf("rank %d replicated grads + loss bit-identical to rank 0: %s\n", r, same ? "yes" : "NO");
        ok = ok && same;
    }
    if (!ok) { printf("%s\n", mutant.empty() ? "FAIL" : "FAIL (expected: mutant)"); return 1; }
    printf("PASS\n");
    return 0;
}
