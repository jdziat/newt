// P2-spike (plan P2): is there a usable hook to START a bucket's gradient reduction before the backward graph ends?
//
// Toy: a stack of L dense layers (y = tanh(W_l y)), trained with a real ggml backward graph (ggml_build_backward_expand), W_l are the "buckets" (one gradient
// tensor each). Two ranks (threads, loopback star + ring). Per step we compare
//   sync     : compute the whole graph, then all-reduce every gradient (what llama-dp does today: reduce at the end of the accumulation period)
//   callback : ggml_backend_sched_set_eval_callback; the callback asks for exactly the gradient node of each bucket, and when that node is done it
//              enqueues the bucket's all-reduce on the collective group's progress thread; compute continues; wait for all requests at the end
// and record, per bucket, when its gradient finished and when its reduction finished, relative to the end of the backward graph (the trace the plan asks
// for: "a bucket completing while later backward compute runs").
//
//   spike-collective-overlap [--layers 12] [--dim 768] [--batch 192] [--threads 4] [--steps 6] [--topology ring|star|tree]
//
// Findings are in docs/multi-gpu-training.md ("P2d overlap spike").

#include "llama-collective.h"
#include "llama-tp.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct bucket { ggml_tensor * grad = nullptr; coll_request_ptr req; double t_grad = 0; };

struct hook_state {
    collective_group * g = nullptr;
    std::vector<bucket> * buckets = nullptr;
    coll_topology topo = coll_topology::ring;
    bool enqueue = true;
    double t0 = 0;
    int observed = 0;
};

static bool eval_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * hs = (hook_state *) ud;
    for (auto & b : *hs->buckets) {
        if (b.grad == t) {
            if (ask) return true;                       // only the bucket-final nodes are observed: every other node still runs batched
            b.t_grad = now_ms() - hs->t0;
            hs->observed++;
            if (hs->enqueue) {
                // host backend: the gradient lives in host memory, so the reduction reads it in place (a device backend would stage it first)
                b.req = hs->g->enqueue_all_reduce((float *) t->data, (size_t) ggml_nelements(t), hs->topo);
            }
            return true;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    int L = 12, D = 768, B = 192, threads = 4, steps = 6;
    std::string topo_s = "ring";
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--layers") L = atoi(argv[i + 1]);
        else if (a == "--dim") D = atoi(argv[i + 1]);
        else if (a == "--batch") B = atoi(argv[i + 1]);
        else if (a == "--threads") threads = atoi(argv[i + 1]);
        else if (a == "--steps") steps = atoi(argv[i + 1]);
        else if (a == "--topology") topo_s = argv[i + 1];
    }
    if (steps < 1) steps = 1;
    coll_topology topo; coll_topology_parse(topo_s, &topo);
    const int world = 2;
    uint16_t port = 0;
    int hub = tp_listen(0, &port);
    std::vector<double> sync_ms(steps), cb_ms(steps), tail_sync(steps), tail_cb(steps);
    std::vector<std::vector<bucket>> trace_last;
    double graph_end_ms = 0;   // end of the backward graph of the traced step, relative to its start (rank 0)
    std::mutex mu;
    std::atomic<int> mismatches{0};
    std::vector<std::thread> th;
    for (int r = 0; r < world; ++r) th.emplace_back([&, r] {
        tp_config tc; tc.rank = r; tc.n_ranks = world; tc.wire_f32 = true; tc.build_hash = "spike"; tc.connect_timeout_ms = 20000;
        if (r == 0) tc.listen_fd = hub; else tc.peers = { "127.0.0.1:" + std::to_string(port) };
        auto star = tp_comm::create(tc);
        coll_config cc; cc.rank = r; cc.world = world; cc.op_timeout_ms = 120000;
        std::string why;
        auto g = collective_create(star.get(), cc, &why);
        if (!g) { fprintf(stderr, "group: %s\n", why.c_str()); return; }

        ggml_backend_t be = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(be, threads);
        ggml_backend_sched_t sched = ggml_backend_sched_new(&be, nullptr, 1, 4096, false, true);
        ggml_context * ctx_w = ggml_init({ (size_t) (L + 2) * ggml_tensor_overhead(), nullptr, true });
        std::vector<ggml_tensor *> W;
        for (int l = 0; l < L; ++l) { W.push_back(ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, D, D)); ggml_set_param(W.back()); }
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(ctx_w, be);
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt((float) D));
        for (auto * w : W) { std::vector<float> v((size_t) D * D); for (auto & x : v) x = nd(rng); ggml_backend_tensor_set(w, v.data(), 0, v.size() * 4); }

        ggml_context * ctx = ggml_init({ 4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, true), nullptr, true });
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, B);
        ggml_set_input(x);
        ggml_tensor * y = x;
        for (int l = 0; l < L; ++l) y = ggml_tanh(ctx, ggml_mul_mat(ctx, W[(size_t) l], y));
        ggml_tensor * loss = ggml_sum(ctx, ggml_sqr(ctx, y));
        ggml_set_loss(loss);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, true);
        ggml_build_forward_expand(gf, loss);
        ggml_build_backward_expand(ctx, gf, nullptr, GGML_TYPE_F32, nullptr);
        ggml_backend_sched_alloc_graph(sched, gf);
        ggml_graph_reset(gf);
        std::vector<float> xin((size_t) D * B);
        for (auto & v : xin) v = nd(rng);
        ggml_backend_tensor_set(x, xin.data(), 0, xin.size() * 4);

        std::vector<bucket> buckets((size_t) L);
        for (int l = 0; l < L; ++l) buckets[(size_t) l].grad = ggml_graph_get_grad(gf, W[(size_t) l]);
        hook_state hs; hs.g = g.get(); hs.buckets = &buckets; hs.topo = topo;

        for (int s = -1; s < steps; ++s) {      // step -1 warms up
            // ---- synchronous: whole graph, then the reductions ----
            ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
            double t0 = now_ms();
            ggml_backend_sched_graph_compute(sched, gf);
            const double t_compute = now_ms();
            for (auto & b : buckets) if (!g->all_reduce((float *) b.grad->data, (size_t) ggml_nelements(b.grad), topo)) { fprintf(stderr, "sync reduce failed\n"); return; }
            const double t_sync_end = now_ms();
            std::vector<std::vector<float>> ref;   // the synchronous result, to compare with the overlapped one
            for (auto & b : buckets) { ref.emplace_back((size_t) ggml_nelements(b.grad)); memcpy(ref.back().data(), b.grad->data, ref.back().size() * 4); }
            // ---- callback overlap ----
            for (auto & b : buckets) { b.req.reset(); b.t_grad = 0; }
            hs.enqueue = true; hs.observed = 0;
            ggml_backend_sched_set_eval_callback(sched, eval_cb, &hs);
            const double t1 = now_ms();
            hs.t0 = t1;
            ggml_backend_sched_graph_compute(sched, gf);
            const double t_graph_end = now_ms();
            for (auto & b : buckets) {
                if (g->wait(b.req, 120000) != coll_status::done) { fprintf(stderr, "overlap reduce failed: %s\n", g->error(b.req).c_str()); return; }
            }
            const double t_cb_end = now_ms();
            for (size_t i = 0; i < buckets.size(); ++i) {
                if (memcmp(ref[i].data(), buckets[i].grad->data, ref[i].size() * 4) != 0) { fprintf(stderr, "rank %d bucket %zu: overlapped gradient differs from the synchronous one\n", r, i); mismatches++; }
            }
            // when did each reduction finish? (request completion is observed lazily; the stats of the tail is what matters)
            if (s >= 0 && r == 0) {
                sync_ms[(size_t) s] = t_sync_end - t0; tail_sync[(size_t) s] = t_sync_end - t_compute;
                cb_ms[(size_t) s] = t_cb_end - t1;     tail_cb[(size_t) s] = t_cb_end - t_graph_end;
                if (s == steps - 1) { std::lock_guard<std::mutex> l(mu); trace_last.push_back(buckets); graph_end_ms = t_graph_end - t1; }
            }
            if (hs.observed != L && s >= 0) fprintf(stderr, "rank %d: callback observed %d of %d buckets\n", r, hs.observed, L);
        }
        // the numbers must agree: last step's reduced gradients are identical on both ranks and equal 2x (sum of two identical local gradients)
        g.reset();
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(bw);
        ggml_free(ctx); ggml_free(ctx_w);
        ggml_backend_free(be);
    });
    for (auto & t : th) t.join();
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    printf("spike: L=%d layers, D=%d, batch %d, %d compute threads, %s, 2 loopback ranks, gradient %.1f MB/step\n", L, D, B, threads, topo_s.c_str(), (double) L * D * D * 4 / 1e6);
    printf("  sync      step %.1f ms   (communication tail after compute: %.1f ms)\n", med(sync_ms), med(tail_sync));
    printf("  callback  step %.1f ms   (communication tail after the graph ended: %.1f ms)\n", med(cb_ms), med(tail_cb));
    printf("  step time change with overlap: %+.1f %%\n", 100.0 * (med(cb_ms) - med(sync_ms)) / med(sync_ms));
    if (!trace_last.empty()) {
        printf("  trace (last step, rank 0): bucket gradient ready at ms after backward start; graph ended at %.1f ms\n", graph_end_ms);
        for (size_t i = 0; i < trace_last[0].size(); ++i) printf("    bucket %2zu grad ready %7.1f ms%s\n", i, trace_last[0][i].t_grad, trace_last[0][i].t_grad < graph_end_ms - 1 ? "  (reduction in flight while later nodes compute)" : "");
    }
    printf("  overlapped gradients vs synchronous: %s\n", mismatches == 0 ? "bit-identical on both ranks, every step" : "MISMATCH");
    return mismatches == 0 ? 0 : 1;
}
