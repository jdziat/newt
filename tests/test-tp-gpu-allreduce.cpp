// GPU-resident all-reduce (task 12): 3 TP ranks as 3 threads of this process over loopback sockets. One rank (the "GPU
// rank") runs its graph on the local Vulkan device with the all-reduce nodes claimed by ggml-vulkan; the others run the CPU
// callback path. Both speak the same wire, so the result must be bit-identical to a host simulation and to the all-CPU run.
//
// Only ONE rank can use the GPU here: ggml-vulkan shares one VkDevice/queue per physical GPU, and a spinning all-reduce
// of one rank would starve the dispatch another rank needs (bounded by the spin cap, but pointless). On the cluster every
// rank has its own GPU.
//
// Graph: x -> [perm-matmul_r -> all-reduce (attn) -> clamp -> perm-matmul_r -> all-reduce (ffn) -> clamp] x L. Weights are
// signed permutations and values are clamped to [-8, 8], so every number is a small integer: exact in F32 and F16, independent
// of summation order and of the backend that multiplied it.
//
// Skips (exit 0) when no Vulkan device is present or the device lacks the host-visible device-coherent memory type.

#include "llama-tp-ops.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

static std::atomic<int> g_fail{0};
#define CHECK(cond, ...)                                                                         \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            fprintf(stderr, "  CHECK FAILED %s:%d: %s ", __FILE__, __LINE__, #cond);             \
            fprintf(stderr, " " __VA_ARGS__);                                                     \
            fprintf(stderr, "\n");                                                               \
            g_fail++;                                                                            \
        }                                                                                        \
    } while (0)

static int E = 256; // embedding width (the large-T tests switch to 4096)
static constexpr int NR = 3;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct perm { std::vector<int> p; std::vector<float> s; };

static perm make_perm(int rank, int layer, int sub) {
    perm r;
    r.p.resize(E); r.s.resize(E);
    uint32_t h = 2654435761u * (uint32_t) (rank * 1000 + layer * 10 + sub + 1);
    for (int o = 0; o < E; ++o) {
        h = h * 1664525u + 1013904223u;
        r.p[o] = (int) ((h >> 8) % E);
        r.s[o] = (h >> 5) & 1 ? 1.0f : -1.0f;
    }
    return r;
}

// host simulation of the whole graph
static std::vector<float> simulate(const std::vector<float> & x0, int T, int L, bool ew = false) {
    std::vector<float> x = x0;
    for (int l = 0; l < L; ++l) {
        for (int sub = 0; sub < 2; ++sub) {
            std::vector<float> sum((size_t) E * T, 0.0f);
            for (int r = 0; r < NR; ++r) {
                perm pm = make_perm(r, l, sub);
                for (int t = 0; t < T; ++t) {
                    for (int o = 0; o < E; ++o) {
                        sum[(size_t) t * E + o] += ew ? pm.s[o] * x[(size_t) t * E + o] : pm.s[o] * x[(size_t) t * E + pm.p[o]];
                    }
                }
            }
            for (auto & v : sum) { v = std::fmin(8.0f, std::fmax(-8.0f, v)); }
            x = sum;
        }
    }
    return x;
}

struct rank_graph {
    ggml_context *      ctx = nullptr;     // tensors
    ggml_backend_buffer_t wbuf = nullptr;
    ggml_cgraph *       gf = nullptr;
    ggml_tensor *       in = nullptr;
    ggml_tensor *       out = nullptr;
    ggml_backend_sched_t sched = nullptr;
    int                 T = 0, L = 0;
};

static ggml_backend_t g_vk = nullptr;  // shared: only the GPU rank uses it

static ggml_backend_t init_vk() {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        return nullptr;
    }
    return ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
}

// builds the rank's graph; `use_vk`: weights and compute on Vulkan
static void build(rank_graph & g, tp_graph_state * st, int rank, int T, int L, bool use_vk, ggml_backend_t cpu, bool ew = false, bool split = false) {
    const size_t nt = (size_t) (2 * L + 4);
    ggml_init_params ip = { ggml_tensor_overhead() * nt * 4 + ggml_graph_overhead_custom(8192, false) + (size_t) 1 << 20, nullptr, true };
    g.ctx = ggml_init(ip);
    g.T = T; g.L = L;
    std::vector<ggml_tensor *> w;
    for (int i = 0; i < 2 * L; ++i) {
        w.push_back(ew ? ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, E, 1) : ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, E, E));
    }
    g.wbuf = ggml_backend_alloc_ctx_tensors(g.ctx, use_vk ? g_vk : cpu);
    CHECK(g.wbuf != nullptr, "weight alloc");
    for (int l = 0; l < L; ++l) {
        for (int sub = 0; sub < 2; ++sub) {
            perm pm = make_perm(rank, l, sub);
            std::vector<float> d((size_t) E * (ew ? 1 : E), 0.0f);
            for (int o = 0; o < E; ++o) { if (ew) { d[o] = pm.s[o]; } else { d[(size_t) o * E + pm.p[o]] = pm.s[o]; } }
            ggml_backend_tensor_set(w[2 * l + sub], d.data(), 0, d.size() * sizeof(float));
        }
    }
    // graph tensors live in a second no-alloc context so the sched places them
    ggml_init_params ip2 = { ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(8192, false), nullptr, true };
    ggml_context * gctx = ggml_init(ip2);
    g.gf = ggml_new_graph_custom(gctx, 8192, false);
    g.in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, E, T);
    ggml_set_input(g.in);
    ggml_tensor * x = g.in;
    if (split) {
        // the model's split-ubatch schedule (glm-dsa.cpp): attn(H1) publish; attn(H2) publish; wait H1 -> ffn(H1) publish; wait H2 -> ffn(H2)
        // publish; the previous layer's ffn reductions are waited just before the next layer's attention of the same half
        const int64_t T1 = tp_split_point(T);
        CHECK(T1 > 0, "split needs T >= 128");
        struct half { ggml_tensor * x; ggml_tensor * part = nullptr, * tick = nullptr; int ka, kf; };
        half h[2] = { { ggml_view_2d(gctx, g.in, E, T1, g.in->nb[1], 0), nullptr, nullptr, TP_SITE_ATTN, TP_SITE_FFN },
                      { ggml_view_2d(gctx, g.in, E, T - T1, g.in->nb[1], (size_t) T1 * g.in->nb[1]), nullptr, nullptr, TP_SITE_ATTN_H2, TP_SITE_FFN_H2 } };
        ggml_tensor * prev = nullptr;
        auto stage = [&](int hi, int l, int sub) {
            half & q = h[hi];
            q.part = ew ? ggml_mul(gctx, q.x, w[2 * l + sub]) : ggml_mul_mat(gctx, w[2 * l + sub], q.x);
            q.tick = prev = tp_publish(gctx, q.part, prev, st, l, sub == 0 ? q.ka : q.kf);
        };
        auto finish = [&](int hi, int l, int sub, ggml_tensor * anchor) {
            half & q = h[hi];
            q.x = ggml_clamp(gctx, tp_wait(gctx, q.part, q.tick, anchor, st, l, sub == 0 ? q.ka : q.kf), -8.0f, 8.0f);
        };
        for (int l = 0; l < L; ++l) {
            if (l > 0) finish(0, l - 1, 1, h[1].part);
            stage(0, l, 0);
            if (l > 0) finish(1, l - 1, 1, h[0].part);
            stage(1, l, 0);
            finish(0, l, 0, h[1].part);
            stage(0, l, 1);
            finish(1, l, 0, h[0].part);
            stage(1, l, 1);
        }
        finish(0, L - 1, 1, h[1].part);
        finish(1, L - 1, 1, h[0].x); // anchor = the other half's result, which the line above has just produced (earlier waits anchor on .part)
        x = ggml_concat(gctx, h[0].x, h[1].x, 1);
    } else {
    for (int l = 0; l < L; ++l) {
        for (int sub = 0; sub < 2; ++sub) {
            ggml_tensor * part = ew ? ggml_mul(gctx, x, w[2 * l + sub]) : ggml_mul_mat(gctx, w[2 * l + sub], x);
            ggml_tensor * red  = tp_allreduce(gctx, part, st, l, sub == 0 ? TP_SITE_ATTN : TP_SITE_FFN);
            x = ggml_clamp(gctx, red, -8.0f, 8.0f);
        }
    }
    }
    g.out = x;
    ggml_set_output(g.out);
    ggml_build_forward_expand(g.gf, g.out);
    ggml_backend_t be[2] = { use_vk ? g_vk : cpu, cpu };
    g.sched = ggml_backend_sched_new(be, nullptr, use_vk ? 2 : 1, 8192, false, false);
    CHECK(ggml_backend_sched_alloc_graph(g.sched, g.gf), "sched alloc");
    (void) rank;
}

static void free_graph(rank_graph & g) {
    ggml_backend_sched_free(g.sched);
    ggml_backend_buffer_free(g.wbuf);
    ggml_free(g.ctx);
}

struct cluster {
    int hub_fd; uint16_t port; bool wire_f32;
    explicit cluster(bool f32) : wire_f32(f32) { hub_fd = tp_listen(0, &port); if (hub_fd < 0) { fprintf(stderr, "tp_listen failed\n"); exit(2); } }
    tp_config cfg(int rank) const {
        tp_config c;
        c.rank = rank; c.n_ranks = NR; c.proto_version = 2; c.build_hash = "h1"; c.wire_f32 = wire_f32; c.connect_timeout_ms = 10000;
        if (rank == 0) { c.listen_fd = hub_fd; } else { c.peers = { "127.0.0.1:" + std::to_string(port) }; }
        return c;
    }
};

static void fill_input(std::vector<float> & x, uint32_t seed) {
    uint32_t h = seed * 2246822519u + 12345u;
    for (auto & v : x) { h = h * 1664525u + 1013904223u; v = (float) ((int) ((h >> 10) % 17) - 8); }
}

struct run_cfg {
    int gpu_rank;        // -1: all CPU
    bool gpu_ar;         // GPU rank enables the bridge (false: Vulkan matmuls but CPU-callback all-reduce = the old split path)
    bool wire_f32;
    int T, L, iters;
    uint32_t spin_cap = 0;
    int stall_rank = -1; // this rank sleeps stall_ms before its first compute
    int stall_ms = 0;
    int drop_rank = -1;  // this rank closes its sockets instead of computing (peer loss)
    bool expect_fail = false;
    bool ew = false;     // element-wise (exact for any T) instead of mul_mat
    bool split = false;  // the split-ubatch schedule (tp_publish / tp_wait nodes, two staging slots)
    int  cap_tokens = 8; // bridge capacity in tokens
    float tol = 0.0f;    // Vulkan's F32 mul_mat is not exact for >= 16 tokens (pre-existing, independent of the bridge): the fallback cases compare with a tolerance
};

struct run_result { int splits = 0; double ms_per_reduce = 0; int vk_nodes = 0; bool failed = false; std::string err; int mismatches = 0; double fail_ms = 0; };

static run_result run(const run_cfg & rc) {
    cluster cl(rc.wire_f32);
    run_result res[NR];
    std::vector<std::thread> th;
    std::atomic<int> ready{0};
    for (int r = 0; r < NR; ++r) {
        th.emplace_back([&, r] {
            auto comm = tp_comm::create(cl.cfg(r));
            if (!comm) { g_fail++; fprintf(stderr, "comm create failed\n"); return; }
            tp_graph_state st(comm.get(), r, NR, {}, 64);
            ggml_backend_t cpu = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(cpu, 2);
            const bool is_gpu = r == rc.gpu_rank;
            if (is_gpu && rc.gpu_ar) {
                if (rc.spin_cap) { setenv("LLAMA_TP_GPU_AR_SPIN_CAP", std::to_string(rc.spin_cap).c_str(), 1); }
                if (!tp_gpu_enable_index(&st, 0, E, rc.cap_tokens)) { fprintf(stderr, "  GPU bridge unavailable\n"); g_fail++; return; }
                unsetenv("LLAMA_TP_GPU_AR_SPIN_CAP");
            }
            rank_graph g;
            build(g, &st, r, rc.T, rc.L, is_gpu, cpu, rc.ew, rc.split);
            res[r].splits = ggml_backend_sched_get_n_splits(g.sched);
            std::vector<float> x((size_t) E * rc.T), o((size_t) E * rc.T);
            if (r == rc.stall_rank) { std::this_thread::sleep_for(std::chrono::milliseconds(rc.stall_ms)); }
            const int iters_eff = r == rc.drop_rank ? 0 : rc.iters;
            if (r == rc.drop_rank) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); comm->abort("peer dropped (test)"); res[r].failed = true; }
            const double t0 = now_ms();
            for (int it = 0; it < iters_eff; ++it) {
                fill_input(x, 1000u + it);
                ggml_backend_tensor_set(g.in, x.data(), 0, x.size() * sizeof(float));
                const double t_it = now_ms();
                ggml_status s = ggml_backend_sched_graph_compute(g.sched, g.gf);
                if (st.poll_gpu_error() || st.failed.load() || s != GGML_STATUS_SUCCESS) { res[r].failed = true; res[r].err = st.error(); res[r].fail_ms = now_ms() - t_it; break; }
                ggml_backend_tensor_get(g.out, o.data(), 0, o.size() * sizeof(float));
                std::vector<float> e = simulate(x, rc.T, rc.L, rc.ew);
                bool same = true;
                for (size_t i = 0; i < e.size() && same; ++i) { same = rc.tol == 0.0f ? e[i] == o[i] : std::fabs(e[i] - o[i]) <= rc.tol; }
                if (!same) {
                    if (res[r].mismatches++ == 0) { fprintf(stderr, "  rank %d iter %d: result differs from the host simulation\n", r, it); }
                }
            }
            res[r].ms_per_reduce = (now_ms() - t0) / std::max(1, rc.iters * rc.L * 2);
            // lockstep teardown: nobody frees its comm while a peer is still inside a collective
            comm->abort("test done");
            free_graph(g);
            ggml_backend_free(cpu);
        });
    }
    for (auto & t : th) { t.join(); }
    run_result out = res[rc.gpu_rank >= 0 ? rc.gpu_rank : 0];
    for (int r = 0; r < NR; ++r) {
        if (res[r].failed) { out.failed = true; if (out.err.empty()) out.err = res[r].err; }
        out.mismatches += (r == rc.gpu_rank ? 0 : res[r].mismatches);
    }
    out.mismatches = 0;
    for (int r = 0; r < NR; ++r) out.mismatches += res[r].mismatches;
    return out;
}

int main() {
    ggml_backend_load_all();
    g_vk = init_vk();
    if (!g_vk) { printf("SKIP: no Vulkan device\n"); return 0; }
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
    auto nodes_run = (int (*)(void)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tp_nodes_run");
    if (!ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tp_bridge_create")) { printf("SKIP: Vulkan backend has no tp bridge\n"); return 0; }
    {   // probe the memory type
        tp_comm * none = nullptr; tp_graph_state probe(none, 0, 2, {}, 64);
        // active() needs a comm: use the bridge entry directly
        auto create = (ggml_vk_tp_bridge_t (*)(int, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tp_bridge_create");
        auto freef = (void (*)(ggml_vk_tp_bridge_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tp_bridge_free");
        ggml_vk_tp_bridge_t b = create(0, 4096);
        if (!b) { printf("SKIP: no host-visible device-coherent memory type\n"); return 0; }
        freef(b);
    }

    for (int wire = 1; wire >= 0; --wire) {
        printf("== wire %s\n", wire ? "F32" : "F16");
        // 1. all CPU reference
        run_cfg c0{ -1, false, wire != 0, 1, 6, 20 };
        run_result r0 = run(c0);
        printf("  all-CPU:             splits %d, %.3f ms/reduce, mismatches %d\n", r0.splits, r0.ms_per_reduce, r0.mismatches);
        CHECK(!r0.failed && r0.mismatches == 0, "all-CPU reference");
        for (int gr = 0; gr < NR; ++gr) {
            // 2. old path: Vulkan compute, CPU-callback all-reduce (scheduler splits at every site)
            run_cfg c1{ gr, false, wire != 0, 1, 6, 20 };
            run_result r1 = run(c1);
            // 3. GPU-resident all-reduce
            const int n0 = nodes_run();
            run_cfg c2{ gr, true, wire != 0, 1, 6, 20 };
            run_result r2 = run(c2);
            const int ran = nodes_run() - n0;
            printf("  gpu rank %d: CPU-callback splits %d (%.3f ms/reduce) | GPU-AR splits %d (%.3f ms/reduce), vk nodes recorded %d, mismatches %d/%d\n",
                   gr, r1.splits, r1.ms_per_reduce, r2.splits, r2.ms_per_reduce, ran, r1.mismatches, r2.mismatches);
            CHECK(!r1.failed && r1.mismatches == 0, "callback path rank %d", gr);
            CHECK(!r2.failed && r2.mismatches == 0, "GPU path rank %d (%s)", gr, r2.err.c_str());
            CHECK(r2.splits == 1, "GPU-AR must leave ONE scheduler split on the GPU rank, got %d", r2.splits);
            CHECK(r1.splits > 6 * 2, "the CPU-callback path should split at every site, got %d", r1.splits);
            CHECK(ran >= 12, "no GPU all-reduce node was recorded (%d)", ran);
        }
        // 4. more tokens (up to the 8-token capacity) and the prefill fallback (16 tokens > capacity -> CPU callback on the GPU rank)
        {   // reference for the fallback case: all CPU at 16 tokens
            run_result rc16 = run(run_cfg{ -1, false, wire != 0, 16, 4, 10 });
            printf("  all-CPU T=16: mismatches %d\n", rc16.mismatches);
            CHECK(!rc16.failed && rc16.mismatches == 0, "all-CPU T=16");
        }
        {   // Vulkan compute with the plain CPU-callback all-reduce at 16 tokens (no bridge at all)
            run_result rv = run([&] { run_cfg c{ 1, false, wire != 0, 16, 4, 10 }; c.tol = 0.05f; return c; }());
            printf("  vulkan+callback T=16: splits %d mismatches %d\n", rv.splits, rv.mismatches);
            CHECK(!rv.failed && rv.mismatches == 0, "vulkan+callback T=16");
        }
        for (int T : { 4, 8, 16 }) {
            run_cfg c{ 1, true, wire != 0, T, 4, 10 };
            if (T > 8) { c.tol = 0.05f; }
            run_result r = run(c);
            printf("  T=%2d gpu rank 1: splits %d, mismatches %d\n", T, r.splits, r.mismatches);
            CHECK(!r.failed && r.mismatches == 0, "T=%d", T);
            if (T <= 8) { CHECK(r.splits == 1, "T=%d splits %d", T, r.splits); } else { CHECK(r.splits > 4, "T=16 falls back to CPU callbacks (splits %d)", r.splits); }
        }
    }

    // 4b. large token counts (task 17): the bridge carries prefill ubatches. Element-wise graphs are exact at any T, so results must be
    // bit-equal to the host simulation (F32 wire; F16 wire: values are small integers, exact in F16 too) and the GPU rank must run ONE split.
    for (int wire = 1; wire >= 0; --wire) {
        for (int T : { 16, 64, 128, 512 }) {
            const int n0 = nodes_run();
            run_cfg c{ 1, true, wire != 0, T, 4, T >= 512 ? 4 : 8 };
            c.ew = true; c.cap_tokens = 512;
            const double t0 = now_ms();
            run_result r = run(c);
            printf("== big T=%3d wire %s gpu rank 1: splits %d, %.3f ms/reduce, vk nodes %d, mismatches %d (%.1f s)\n", T, wire ? "F32" : "F16", r.splits,
                   r.ms_per_reduce, nodes_run() - n0, r.mismatches, (now_ms() - t0) / 1e3);
            CHECK(!r.failed && r.mismatches == 0, "big T=%d (%s)", T, r.err.c_str());
            CHECK(r.splits == 1, "big T=%d must be one split, got %d", T, r.splits);
            CHECK(nodes_run() - n0 >= 8, "big T=%d: no GPU node recorded", T);
        }
        {   // above the capacity: falls back to the CPU callback (more splits), still exact
            run_cfg c{ 1, true, wire != 0, 128, 4, 4 };
            c.ew = true; c.cap_tokens = 64;
            run_result r = run(c);
            printf("== T=128 over capacity 64: splits %d, mismatches %d\n", r.splits, r.mismatches);
            CHECK(!r.failed && r.mismatches == 0 && r.splits > 4, "over-capacity fallback");
        }
    }

    // 4c. production-sized rows (n_embd 4096): T=128 and 512 are 2 MB and 8 MB F32 payloads through the chunked path
    E = 4096;
    for (int wire = 1; wire >= 0; --wire) {
        for (int T : { 128, 512 }) {
            run_cfg c{ 2, true, wire != 0, T, 3, 3 };
            c.ew = true; c.cap_tokens = 512;
            const int n0 = nodes_run();
            const double t0 = now_ms();
            run_result r = run(c);
            printf("== E=4096 T=%3d wire %s gpu rank 2: splits %d, %.3f ms/reduce, vk nodes %d, mismatches %d (%.1f s)\n", T, wire ? "F32" : "F16", r.splits,
                   r.ms_per_reduce, nodes_run() - n0, r.mismatches, (now_ms() - t0) / 1e3);
            CHECK(!r.failed && r.mismatches == 0, "E=4096 T=%d (%s)", T, r.err.c_str());
            CHECK(r.splits == 1, "E=4096 T=%d splits %d", T, r.splits);
        }
    }
    E = 256;

    // 5. stress: 1e5 reduces on the GPU rank, every result checked against the host simulation (no stale read anywhere)
    {
        const int L = 50, iters = 1000;            // 100 reduces per graph
        const int n0 = nodes_run();
        const double t0 = now_ms();
        run_cfg c{ 0, true, true, 1, L, iters };
        run_result r = run(c);
        printf("== stress: %d GPU reduces in %.1f s (%.1f us/reduce incl. network+matmul), mismatches %d, failed %d\n", nodes_run() - n0, (now_ms() - t0) / 1e3,
               r.ms_per_reduce * 1e3, r.mismatches, (int) r.failed);
        CHECK(!r.failed && r.mismatches == 0, "stress");
        CHECK(nodes_run() - n0 >= iters * L * 2, "stress node count");
    }

    // 6. failure handling: a peer that stalls past the GPU spin cap must give a clean, bounded failure (no hang)
    {
        run_cfg c{ 0, true, true, 1, 3, 3 };
        c.spin_cap = 300000; // ~30 ms
        c.stall_rank = 2; c.stall_ms = 800;
        // calibration: TP_TEST_STALL_CAP=<spins> TP_TEST_STALL_MS=<ms> measure the cost of one spin of the bounded WAIT loop
        // (the graph compute time of the GPU rank until its wait gives up, divided by the cap). Keep cap * ns well under the stall.
        if (const char * e = getenv("TP_TEST_STALL_CAP")) { c.spin_cap = (uint32_t) atoll(e); }
        if (const char * e = getenv("TP_TEST_STALL_MS")) { c.stall_ms = atoi(e); }
        const double t0 = now_ms();
        run_result r = run(c);
        printf("== stalled peer: failed=%d after %.0f ms: %s\n", (int) r.failed, now_ms() - t0, r.err.c_str());
        printf("   gpu rank gave up after %.1f ms with cap %u spins = %.1f ns/spin (includes the graph around the wait)\n", r.fail_ms, c.spin_cap,
               r.fail_ms * 1e6 / std::max<uint32_t>(1, c.spin_cap));
        CHECK(r.failed, "a stalled peer must fail the group");
        CHECK(now_ms() - t0 < 20000, "bounded");
    }

    // 7. peer loss: the helper's collective fails, the GPU wait is released by the failure sentinel (not the cap), group fails
    {
        run_cfg c{ 0, true, true, 1, 3, 3 };
        c.drop_rank = 2;
        const double t0 = now_ms();
        run_result r = run(c);
        printf("== dropped peer: failed=%d after %.0f ms: %s\n", (int) r.failed, now_ms() - t0, r.err.c_str());
        CHECK(r.failed, "a dropped peer must fail the group");
        CHECK(now_ms() - t0 < 5000, "the sentinel must release the GPU well before the spin cap");
    }

    // 8. split-ubatch publish / wait nodes (task 22): every rank builds the half-batch schedule; the GPU rank uses the bridge's PUBLISH / WAIT
    // modes with two staging slots, the others the host async reducer. Element-wise graphs are exact, so the result must equal the host simulation.
    for (int wire = 1; wire >= 0; --wire) {
        for (int T : { 128, 130, 512 }) {
            for (int gr : { -1, 0, 2 }) {
                const int n0 = nodes_run();
                run_cfg c{ gr, gr >= 0, wire != 0, T, 4, T >= 512 ? 4 : 8 };
                c.ew = true; c.split = true; c.cap_tokens = 512;
                run_result r = run(c);
                printf("== split T=%3d wire %s gpu rank %2d: splits %d, %.3f ms/reduce, vk nodes %d, mismatches %d\n", T, wire ? "F32" : "F16", gr, r.splits,
                       r.ms_per_reduce, nodes_run() - n0, r.mismatches);
                CHECK(!r.failed && r.mismatches == 0, "split T=%d gpu rank %d (%s)", T, gr, r.err.c_str());
                if (gr >= 0) {
                    CHECK(r.splits == 1, "split T=%d: the GPU rank must run ONE scheduler split, got %d", T, r.splits);
                    // per graph execution: 2 half-batches x L layers x 2 sub-layers x (1 publish + 1 wait) = 8 L nodes, iters executions
                    CHECK(nodes_run() - n0 >= c.iters * c.L * 8, "split T=%d: GPU publish / wait nodes missing (%d recorded)", T, nodes_run() - n0);
                }
            }
        }
    }
    {   // production-sized rows: 4096 x 512 = two 4 MB halves in flight
        E = 4096;
        run_cfg c{ 1, true, false, 512, 3, 3 };
        c.ew = true; c.split = true; c.cap_tokens = 512;
        run_result r = run(c);
        printf("== split E=4096 T=512 wire F16 gpu rank 1: splits %d, %.3f ms/reduce, mismatches %d\n", r.splits, r.ms_per_reduce, r.mismatches);
        CHECK(!r.failed && r.mismatches == 0 && r.splits == 1, "split E=4096 (%s)", r.err.c_str());
        E = 256;
    }
    {   // skewed ranks: a peer that is late (well inside the spin cap) must only delay the waits, never corrupt a slot
        run_cfg c{ 0, true, true, 128, 3, 3 };
        c.ew = true; c.split = true; c.cap_tokens = 128; c.stall_rank = 2; c.stall_ms = 400;
        run_result r = run(c);
        printf("== split with a rank 400 ms late: failed=%d mismatches %d\n", (int) r.failed, r.mismatches);
        CHECK(!r.failed && r.mismatches == 0, "skewed split (%s)", r.err.c_str());
    }
    {   // a stalled peer past the GPU spin cap: the WAIT node gives up, the group fails cleanly and in bounded time
        run_cfg c{ 0, true, true, 128, 3, 3 };
        c.ew = true; c.split = true; c.cap_tokens = 128; c.spin_cap = 300000; c.stall_rank = 2; c.stall_ms = 800;
        if (const char * e = getenv("TP_TEST_STALL_CAP")) { c.spin_cap = (uint32_t) atoll(e); }  // calibration, see scenario 6
        if (const char * e = getenv("TP_TEST_STALL_MS")) { c.stall_ms = atoi(e); }
        const double t0 = now_ms();
        run_result r = run(c);
        printf("== split stalled peer: failed=%d after %.0f ms: %s\n", (int) r.failed, now_ms() - t0, r.err.c_str());
        printf("   gpu rank (WAIT node) gave up after %.1f ms with cap %u spins = %.1f ns/spin\n", r.fail_ms, c.spin_cap,
               r.fail_ms * 1e6 / std::max<uint32_t>(1, c.spin_cap));
        CHECK(r.failed, "a stalled peer must fail the split group");
        CHECK(now_ms() - t0 < 20000, "bounded");
    }
    {   // peer loss mid-split: the failure sentinel releases the WAIT node
        run_cfg c{ 0, true, true, 128, 3, 3 };
        c.ew = true; c.split = true; c.cap_tokens = 128; c.drop_rank = 2;
        const double t0 = now_ms();
        run_result r = run(c);
        printf("== split dropped peer: failed=%d after %.0f ms: %s\n", (int) r.failed, now_ms() - t0, r.err.c_str());
        CHECK(r.failed, "a dropped peer must fail the split group");
        CHECK(now_ms() - t0 < 5000, "the sentinel must release the GPU well before the spin cap");
    }

    ggml_backend_free(g_vk);
    if (g_fail) { printf("FAILED (%d)\n", g_fail.load()); return 1; }
    printf("OK\n");
    return 0;
}
