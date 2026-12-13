// P2c acceptance program for the rented lane `gpu-multi` (ci/vast/, plan section "Rented GPU lane"): the NCCL collective provider against the star reference.
//
//   test-collective-gpu --provider nccl|tcp --worlds 2,3,4 [--scenarios correctness,staging,abort,kill,freeze] [--devices N] [--op-timeout-ms 20000]
//                       [--tol-ulps 4] [--big] [--json FILE] [--only-case SUBSTR]
//
// --provider nccl : device buffers, one GPU per rank (rank r uses device r % --devices), the provider under test is NCCL (needs a build with -DLLAMA_NCCL=ON).
// --provider tcp  : host buffers, the TCP ring provider. This is the REHEARSAL of the whole session script on owned hardware (NCCL cannot run two ranks on one
//                   device); it exercises every scenario, the process model and the result protocol, not NCCL.
//
// Process model: the parent never touches CUDA. For every (world, scenario) it forks one process per rank; each rank builds TWO groups over two loopback stars:
// the provider under test and a host-memory STAR group that is the numerical reference on the same instance. Ranks report one line per case over a pipe; the parent
// aggregates (and compares result hashes across ranks) and writes the JSON record. Exit 0 only when every case passed.
//
// Scenarios
//   correctness  all-reduce / reduce-scatter / all-gather / broadcast: odd counts, counts below the world size, zero counts, equal, uneven and zero-length slices,
//                every root. Float data: |got - reference| <= tol_ulps * 2^-23 * sum_r |x_r| per element (the order of the float additions differs; the largest ratio
//                seen is reported: that is the per-SKU calibration number). Integer-valued data: bit-identical to the star. Copy ops: bit-identical. All-reduce
//                results are bit-identical across ranks (hash compared by the parent).
//   staging      a host pointer given to the provider is refused (never copied); host_copies stays 0 after the whole correctness run (nccl only).
//   abort        the last rank aborts its group without joining an operation while the others are inside one: they fail within op-timeout + slack, never hang.
//   kill         one rank process is SIGKILLed between operations: the survivors fail within the bound.
//   freeze       one rank process SIGSTOPs itself: the survivors fail within the bound; the parent then kills the frozen process.

#include "llama-collective.h"
#include "llama-collective-nccl.h"
#include "llama-tp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef LLAMA_HAVE_NCCL
#include <cuda_runtime.h>
#endif

static int64_t now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct args_t {
    std::string provider = "tcp";
    std::vector<int> worlds = { 2 };
    std::vector<std::string> scenarios = { "correctness", "staging", "abort", "kill", "freeze" };
    int devices = 0;               // 0 = world
    int op_timeout_ms = 20000;
    double tol_ulps = 4.0;
    bool big = false;
    std::string json, only_case, outdir = ".";
};

// ------------------------------------------------------------------------------------------------------------------------------------------------------------
// memory: host for the TCP rehearsal, device for NCCL
// ------------------------------------------------------------------------------------------------------------------------------------------------------------
struct memory {
    bool dev = false;
    float * alloc(size_t n) {
        if (!dev) return (float *) calloc(n + 1, 4);
#ifdef LLAMA_HAVE_NCCL
        void * p = nullptr;
        if (cudaMalloc(&p, (n + 1) * 4) != cudaSuccess) { fprintf(stderr, "cudaMalloc failed\n"); _exit(20); }
        cudaMemset(p, 0, (n + 1) * 4);
        return (float *) p;
#else
        return nullptr;
#endif
    }
    void release(float * p) {
        if (!dev) { free(p); return; }
#ifdef LLAMA_HAVE_NCCL
        cudaFree(p);
#endif
    }
    void put(float * d, const void * h, size_t bytes) {
        if (!dev) { memcpy(d, h, bytes); return; }
#ifdef LLAMA_HAVE_NCCL
        cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();   // the provider runs on its own stream: the data must be complete before enqueue
#endif
    }
    void get(void * h, const float * d, size_t bytes) {
        if (!dev) { memcpy(h, d, bytes); return; }
#ifdef LLAMA_HAVE_NCCL
        cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost);
#endif
    }
};

static float val(int rank, size_t i, int salt, bool exact) {
    uint64_t x = (uint64_t) (rank + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t) (i + 1) * 0xBF58476D1CE4E5B9ull ^ (uint64_t) (salt + 1) * 0x94D049BB133111EBull;
    x ^= x >> 31; x *= 0xD6E8FEB86659FD93ull; x ^= x >> 32;
    if (exact) return (float) ((int) (x % 2001) - 1000);
    return (float) ((double) (x % 2000001) / 1000000.0 - 1.0);
}

static uint64_t fnv(const void * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char * b = (const unsigned char *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

// ------------------------------------------------------------------------------------------------------------------------------------------------------------
// the rank process
// ------------------------------------------------------------------------------------------------------------------------------------------------------------
struct shared_t { volatile int64_t event_ms; };   // MAP_SHARED: the victim stamps the moment it dies or freezes

struct rank_env {
    const args_t * a;
    int rank, world, report_fd;
    shared_t * sh;
    int hubA, hubB;
    uint16_t portA, portB;
};

static void report(const rank_env & e, const std::string & name, bool ok, double ratio, uint64_t hash, const std::string & msg) {
    char b[1024];
    snprintf(b, sizeof b, "C|%s|%d|%.6g|%016llx|%s\n", name.c_str(), ok ? 1 : 0, ratio, (unsigned long long) hash, msg.c_str());
    (void) !write(e.report_fd, b, strlen(b));
}

static std::unique_ptr<tp_comm> make_star(const rank_env & e, int hub, uint16_t port, const char * tag) {
    tp_config tc; tc.rank = e.rank; tc.n_ranks = e.world; tc.wire_f32 = true; tc.build_hash = tag; tc.connect_timeout_ms = 60000;
    if (e.rank == 0) tc.listen_fd = hub; else tc.peers = { "127.0.0.1:" + std::to_string(port) };
    return tp_comm::create(tc);
}

struct groups {
    std::unique_ptr<tp_comm> starA, starB;
    std::unique_ptr<collective_group> g, ref;
};

static bool build_groups(const rank_env & e, groups * gs, std::string * why, bool with_ref = true) {
    const bool nccl = e.a->provider == "nccl";
    gs->starA = make_star(e, e.hubA, e.portA, "gpu-test-A");
    if (!gs->starA) { *why = "star A failed"; return false; }
    coll_config cc; cc.rank = e.rank; cc.world = e.world; cc.op_timeout_ms = e.a->op_timeout_ms; cc.connect_timeout_ms = 60000; cc.generation = 1;
    cc.topology = nccl ? coll_topology::nccl : coll_topology::automatic;
    cc.cuda_device = nccl ? e.rank % (e.a->devices ? e.a->devices : e.world) : -1;
    gs->g = collective_create(gs->starA.get(), cc, why);
    if (!gs->g) return false;
    if (with_ref) {
        gs->starB = make_star(e, e.hubB, e.portB, "gpu-test-B");
        if (!gs->starB) { *why = "star B failed"; return false; }
        coll_config rc = cc; rc.topology = coll_topology::star; rc.cuda_device = -1; rc.op_timeout_ms = 120000;
        gs->ref = collective_create(gs->starB.get(), rc, why);
        if (!gs->ref) return false;
    }
    return true;
}

static coll_topology op_topo(const rank_env & e) { return (e.a->provider == "nccl" || e.world < 2) ? coll_topology::automatic : coll_topology::ring; }

static std::vector<int64_t> layout(const char * kind, int W, size_t n) {
    std::vector<int64_t> b((size_t) W + 1, 0);
    const std::string k = kind;
    if (k == "equal") { for (int r = 0; r <= W; ++r) b[(size_t) r] = (int64_t) (n / (size_t) W) * r; b[(size_t) W] = (int64_t) n; }   // n is a multiple of W for this kind
    else if (k == "uneven") { int64_t at = 0; for (int r = 0; r < W; ++r) { at = std::min<int64_t>((int64_t) n, at + (int64_t) (r + 1) * 37 + 1); b[(size_t) r + 1] = at; } b[(size_t) W] = (int64_t) n; }
    else if (k == "zeros") { for (int r = 0; r <= W; ++r) b[(size_t) r] = (r <= 1 ? 0 : (int64_t) n * (r - 1) / std::max(W - 1, 1)); b[(size_t) W] = (int64_t) n; if (W >= 2) b[1] = 0; }
    else if (k == "last") { for (int r = 0; r < W; ++r) b[(size_t) r] = 0; b[(size_t) W] = (int64_t) n; }
    else if (k == "first") { for (int r = 1; r <= W; ++r) b[(size_t) r] = (int64_t) n; }
    for (int r = 1; r <= W; ++r) b[(size_t) r] = std::max(b[(size_t) r], b[(size_t) r - 1]);
    b[(size_t) W] = (int64_t) n;
    return b;
}

static int scenario_correctness(const rank_env & e) {
    groups gs; std::string why;
    if (!build_groups(e, &gs, &why)) { report(e, "create", false, 0, 0, why); return 1; }
    memory mem; mem.dev = e.a->provider == "nccl";
    const int W = e.world, R = e.rank;
    const double tol = e.a->tol_ulps * std::ldexp(1.0, -23);
    const coll_topology topo = op_topo(e);
    double worst = 0;
    auto want = [&](const std::string & name) { return e.a->only_case.empty() || name.find(e.a->only_case) != std::string::npos; };
    char nm[160];

    // ---- all-reduce
    std::vector<size_t> counts = { 0, 1, 2, 3, 5, 7, 13, 1023, 4097, 65537, (1u << 20) + 3, (1u << 22) + 1 };
    if (e.a->big) counts.push_back((1u << 24) + 1);
    for (size_t n : counts) for (int exact = 1; exact >= 0; --exact) {
        snprintf(nm, sizeof nm, "all_reduce n=%zu %s", n, exact ? "exact" : "float");
        if (!want(nm)) continue;
        std::vector<float> h(n + 1), ab(n + 1), refv(n + 1), got(n + 1);
        for (size_t i = 0; i < n; ++i) { h[i] = val(R, i, (int) (n % 1000), exact); ab[i] = std::fabs(h[i]); }
        refv = h;
        float * d = mem.alloc(n); mem.put(d, h.data(), n * 4);
        const bool ok1 = gs.g->all_reduce(d, n, topo);
        const bool ok2 = gs.ref->all_reduce(refv.data(), n) && gs.ref->all_reduce(ab.data(), n);
        mem.get(got.data(), d, n * 4);
        bool ok = ok1 && ok2; double ratio = 0; std::string msg = ok ? "" : gs.g->last_error() + " / " + gs.ref->last_error();
        for (size_t i = 0; ok && i < n; ++i) {
            if (exact) { if (memcmp(&got[i], &refv[i], 4) != 0) { ok = false; msg = "exact data differs from the star at " + std::to_string(i); } }
            else {
                const double err = std::fabs((double) got[i] - (double) refv[i]);
                const double r = ab[i] > 0 ? err / (std::ldexp(1.0, -23) * ab[i]) : (err > 0 ? 1e9 : 0);
                ratio = std::max(ratio, r);
                if (err > tol * ab[i] + 1e-30) { ok = false; msg = "float error beyond tolerance at " + std::to_string(i); }
            }
        }
        if (!exact) worst = std::max(worst, ratio);
        report(e, nm, ok, ratio, fnv(got.data(), n * 4), msg);
        mem.release(d);
        if (!gs.g->ok()) return 1;
    }

    // ---- reduce-scatter and all-gather over layouts
    struct L { const char * kind; size_t n; };
    std::vector<L> ls;
    for (const char * k : { "equal", "uneven", "zeros", "last", "first" })
        for (size_t n : { (size_t) 0, (size_t) 1, (size_t) 7, (size_t) 1001, (size_t) 100003 }) ls.push_back({ k, n });
    for (size_t n : { (size_t) (W * 3), (size_t) (W * 1000), (size_t) W * 65536 }) ls.push_back({ "equal", n });
    for (auto & l : ls) {
        auto b = layout(l.kind, W, l.n);
        const size_t n = l.n;
        const int64_t a = b[(size_t) R], z = b[(size_t) R + 1];
        for (int exact = 1; exact >= 0; --exact) {
            snprintf(nm, sizeof nm, "reduce_scatter %s n=%zu %s", l.kind, n, exact ? "exact" : "float");
            if (want(nm)) {
                std::vector<float> h(n + 1), ab(n + 1), refv(n + 1), got(n + 1, -9.0f), refout(n + 1, -9.0f);
                for (size_t i = 0; i < n; ++i) { h[i] = val(R, i, 77, exact); ab[i] = std::fabs(h[i]); }
                float * din = mem.alloc(n); float * dout = mem.alloc(n);
                mem.put(din, h.data(), n * 4); mem.put(dout, got.data(), (n + 1) * 4);   // sentinel -9 in the output
                const bool ok1 = gs.g->reduce_scatter(din, n, b.data(), dout, topo);
                bool ok = ok1 && gs.ref->reduce_scatter(h.data(), n, b.data(), refout.data()) && gs.ref->reduce_scatter(ab.data(), n, b.data(), refv.data());
                mem.get(got.data(), dout, (n + 1) * 4);
                double ratio = 0; std::string msg = ok ? "" : gs.g->last_error() + " / " + gs.ref->last_error();
                for (int64_t i = 0; ok && i < z - a; ++i) {
                    if (exact) { if (memcmp(&got[(size_t) i], &refout[(size_t) i], 4)) { ok = false; msg = "exact data differs at " + std::to_string(i); } }
                    else {
                        const double err = std::fabs((double) got[(size_t) i] - (double) refout[(size_t) i]), s = refv[(size_t) i];
                        ratio = std::max(ratio, s > 0 ? err / (std::ldexp(1.0, -23) * s) : (err > 0 ? 1e9 : 0));
                        if (err > tol * s + 1e-30) { ok = false; msg = "float error beyond tolerance at " + std::to_string(i); }
                    }
                }
                for (int64_t i = z - a; ok && i < (int64_t) n + 1; ++i) if (got[(size_t) i] != -9.0f ) { ok = false; msg = "wrote past the slice"; }
                if (!exact) worst = std::max(worst, ratio);
                report(e, nm, ok, ratio, 0, msg);
                mem.release(din); mem.release(dout);
                if (!gs.g->ok()) return 1;
            }
        }
        snprintf(nm, sizeof nm, "all_gather %s n=%zu", l.kind, n);
        if (want(nm)) {
            std::vector<float> h(n + 1, -5.0f), got(n + 1), refv(n + 1);
            for (int64_t i = a; i < z; ++i) h[(size_t) i] = val(R, (size_t) i, 31, false);
            refv = h;
            float * d = mem.alloc(n); mem.put(d, h.data(), (n + 1) * 4);
            bool ok = gs.g->all_gather(d, n, b.data(), topo) && gs.ref->all_gather(refv.data(), n, b.data());
            mem.get(got.data(), d, n * 4);
            std::string msg = ok ? "" : gs.g->last_error() + " / " + gs.ref->last_error();
            if (ok && memcmp(got.data(), refv.data(), n * 4) != 0) { ok = false; msg = "gathered data differs from the star"; }
            report(e, nm, ok, 0, fnv(got.data(), n * 4), msg);
            mem.release(d);
            if (!gs.g->ok()) return 1;
        }
    }

    // ---- broadcast
    for (int root = 0; root < W; ++root) for (size_t fl : { (size_t) 0, (size_t) 1, (size_t) 1025, (size_t) (1u << 20) + 5 }) {
        snprintf(nm, sizeof nm, "broadcast root=%d floats=%zu", root, fl);
        if (!want(nm)) continue;
        std::vector<float> h(fl + 1, R == root ? 0.0f : -1.0f), got(fl + 1), refv(fl + 1);
        if (R == root) for (size_t i = 0; i < fl; ++i) h[i] = val(root, i, 3, false);
        refv = h;
        float * d = mem.alloc(fl); mem.put(d, h.data(), (fl + 1) * 4);
        bool ok = gs.g->broadcast(d, fl * 4, root, topo) && gs.ref->broadcast(refv.data(), fl * 4, root);
        mem.get(got.data(), d, fl * 4);
        std::string msg = ok ? "" : gs.g->last_error();
        if (ok && memcmp(got.data(), refv.data(), fl * 4) != 0) { ok = false; msg = "broadcast differs from the star"; }
        report(e, nm, ok, 0, fnv(got.data(), fl * 4), msg);
        mem.release(d);
        if (!gs.g->ok()) return 1;
    }

    // ---- the provider's own counters
    const auto st = gs.g->stats();
    if (e.a->provider == "nccl") report(e, "host_copies == 0 after the run", st.host_copies == 0 && gs.g->caps().device_buffers && gs.g->caps().nccl, 0, 0,
                                       "host_copies=" + std::to_string(st.host_copies));
    char sum[160]; snprintf(sum, sizeof sum, "worst float ratio %.3f x 2^-23 x sum|x| (tolerance %.1f)", worst, e.a->tol_ulps);
    report(e, "calibration", worst <= e.a->tol_ulps, worst, 0, sum);
    return 0;
}

static int scenario_staging(const rank_env & e) {
    groups gs; std::string why;
    if (!build_groups(e, &gs, &why, false)) { report(e, "create", false, 0, 0, why); return 1; }
    if (e.a->provider != "nccl") { report(e, "host pointer refused (not applicable to the TCP provider: host buffers are its contract)", true, 0, 0, "n/a"); return 0; }
    std::vector<float> host(1024, 1.0f);   // host memory handed to a device-only provider
    auto r = gs.g->enqueue_all_reduce(host.data(), host.size());
    const coll_status s = gs.g->wait(r, e.a->op_timeout_ms);
    const bool refused = s == coll_status::failed && gs.g->error(r).find("never stages through the host") != std::string::npos;
    report(e, "host pointer refused, not staged", refused && gs.g->stats().host_copies == 0, 0, 0, gs.g->error(r));
    return 0;
}

static int scenario_abort(const rank_env & e) {
    groups gs; std::string why;
    if (!build_groups(e, &gs, &why, false)) { report(e, "create", false, 0, 0, why); return 1; }
    memory mem; mem.dev = e.a->provider == "nccl";
    const size_t n = 1u << 18;
    float * d = mem.alloc(n);
    std::vector<float> h(n, 1.0f); mem.put(d, h.data(), n * 4);
    for (int k = 0; k < 3; ++k) if (!gs.g->all_reduce(d, n, op_topo(e))) { report(e, "abort warm-up", false, 0, 0, gs.g->last_error()); return 1; }
    const int quitter = e.world - 1;
    if (e.rank == quitter) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        gs.g->abort("scenario abort: this rank leaves the communicator");
        auto r = gs.g->enqueue_all_reduce(d, n, op_topo(e));
        report(e, "aborted rank: later requests fail", gs.g->wait(r, 2000) == coll_status::failed && !gs.g->ok(), 0, 0, gs.g->last_error());
        return 0;
    }
    const int64_t t0 = now_ms();
    auto r = gs.g->enqueue_all_reduce(d, n, op_topo(e));
    const coll_status s = gs.g->wait(r, e.a->op_timeout_ms + 30000);
    const int64_t dt = now_ms() - t0;
    const bool ok = s != coll_status::done && s != coll_status::timeout && dt <= e.a->op_timeout_ms + 10000 && !gs.g->ok();
    report(e, "survivor fails within the bound after a peer aborted", ok, (double) dt, 0, "ms to failure=" + std::to_string(dt) + " " + gs.g->error(r));
    return 0;
}

static int scenario_victim(const rank_env & e, bool freeze) {
    groups gs; std::string why;
    if (!build_groups(e, &gs, &why, false)) { report(e, "create", false, 0, 0, why); return 1; }
    memory mem; mem.dev = e.a->provider == "nccl";
    const size_t n = 1u << 18;
    float * d = mem.alloc(n);
    std::vector<float> h(n, 1.0f); mem.put(d, h.data(), n * 4);
    const int victim = std::min(1, e.world - 1);
    const char * what = freeze ? "freeze" : "kill";
    for (int k = 0; k < 3; ++k) if (!gs.g->all_reduce(d, n, op_topo(e))) { report(e, "warm-up", false, 0, 0, gs.g->last_error()); return 1; }
    if (e.rank == victim) {
        e.sh->event_ms = now_ms();
        raise(freeze ? SIGSTOP : SIGKILL);
        _exit(0);
    }
    int done = 0; const int64_t t0 = now_ms();
    while (gs.g->all_reduce(d, n, op_topo(e))) { if (++done > 100000 || now_ms() - t0 > e.a->op_timeout_ms + 60000) break; }
    const int64_t t_fail = now_ms();
    const int64_t t_ev = e.sh->event_ms;
    const int64_t dt = t_ev ? t_fail - t_ev : -1;
    const bool ok = !gs.g->ok() && t_ev && dt <= e.a->op_timeout_ms + 10000;
    char nm[96]; snprintf(nm, sizeof nm, "%s of rank %d: survivor fails within the bound", what, victim);
    report(e, nm, ok, (double) dt, 0, "ms from the event to the failure=" + std::to_string(dt) + " err=" + gs.g->last_error());
    return 0;
}

static int rank_main(const rank_env & e, const std::string & scenario) {
    if (e.a->provider == "nccl") {
#ifndef LLAMA_HAVE_NCCL
        report(e, "create", false, 0, 0, "this binary was built without NCCL (-DLLAMA_NCCL=ON)");
        return 1;
#else
        const int ndev = e.a->devices ? e.a->devices : e.world;
        cudaSetDevice(e.rank % ndev);
#endif
    }
    if (scenario == "correctness") return scenario_correctness(e);
    if (scenario == "staging")     return scenario_staging(e);
    if (scenario == "abort")       return scenario_abort(e);
    if (scenario == "kill")        return scenario_victim(e, false);
    if (scenario == "freeze")      return scenario_victim(e, true);
    report(e, "scenario", false, 0, 0, "unknown scenario " + scenario);
    return 2;
}

// ------------------------------------------------------------------------------------------------------------------------------------------------------------
// the parent
// ------------------------------------------------------------------------------------------------------------------------------------------------------------
struct line_rec { int rank; std::string name; bool ok; double ratio; std::string hash, msg; };

static std::vector<std::string> split(const std::string & s, char c) {
    std::vector<std::string> v; std::string cur;
    for (char ch : s) { if (ch == c) { v.push_back(cur); cur.clear(); } else cur += ch; }
    v.push_back(cur);
    return v;
}

struct scen_result { std::string scenario; int world; std::vector<line_rec> lines; std::string problem; };

static scen_result run_scenario(const args_t & a, int world, const std::string & scenario) {
    scen_result res; res.scenario = scenario; res.world = world;
    uint16_t pa = 0, pb = 0;
    int hubA = tp_listen(0, &pa), hubB = tp_listen(0, &pb);
    auto * sh = (shared_t *) mmap(nullptr, sizeof(shared_t), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (hubA < 0 || hubB < 0 || sh == MAP_FAILED) { res.problem = "cannot create the loopback listeners or the shared page"; return res; }
    sh->event_ms = 0;
    std::vector<pid_t> kids; std::vector<int> fds;
    for (int r = 0; r < world; ++r) {
        int p[2]; if (pipe(p)) { res.problem = "pipe failed"; return res; }
        pid_t pid = fork();
        if (pid == 0) {
            close(p[0]);
            if (r != 0) { close(hubA); close(hubB); }
            setpgid(0, 0);
            rank_env e{ &a, r, world, p[1], sh, hubA, hubB, pa, pb };
            const int rc = rank_main(e, scenario);
            fflush(nullptr);
            _exit(rc);
        }
        close(p[1]);
        fcntl(p[0], F_SETFL, O_NONBLOCK);
        kids.push_back(pid); fds.push_back(p[0]);
    }
    close(hubA); close(hubB);
    std::vector<std::string> buf((size_t) world);
    std::vector<int> status((size_t) world, -1);
    std::vector<bool> exited((size_t) world, false), open((size_t) world, true);
    const bool victim_scn = scenario == "kill" || scenario == "freeze";
    const int victim = std::min(1, world - 1);
    const int64_t t0 = now_ms();
    const int64_t limit = scenario == "correctness" ? 1800000 : 240000;
    bool timed_out = false;
    for (;;) {
        std::vector<pollfd> pf;
        for (int r = 0; r < world; ++r) if (open[(size_t) r]) pf.push_back({ fds[(size_t) r], POLLIN, 0 });
        if (!pf.empty()) poll(pf.data(), pf.size(), 200); else usleep(200000);
        for (int r = 0; r < world; ++r) {
            if (!open[(size_t) r]) continue;
            char tmp[4096]; ssize_t n;
            while ((n = read(fds[(size_t) r], tmp, sizeof tmp)) > 0) buf[(size_t) r].append(tmp, (size_t) n);
            if (n == 0) open[(size_t) r] = false;
        }
        int alive = 0;
        for (int r = 0; r < world; ++r) {
            if (exited[(size_t) r]) continue;
            int st = 0; pid_t w = waitpid(kids[(size_t) r], &st, WNOHANG | WUNTRACED);
            if (w == kids[(size_t) r]) {
                if (WIFSTOPPED(st)) { alive++; continue; }   // the frozen victim: stays until the survivors are done
                exited[(size_t) r] = true; status[(size_t) r] = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
            } else alive++;
        }
        // a frozen victim is not "alive" for the purpose of finishing: once all survivors exited, kill it
        if (victim_scn) {
            int surv = 0; for (int r = 0; r < world; ++r) if (r != victim && !exited[(size_t) r]) surv++;
            if (surv == 0 && !exited[(size_t) victim]) { kill(kids[(size_t) victim], SIGKILL); }
        }
        if (alive == 0) break;
        if (now_ms() - t0 > limit) { timed_out = true; break; }
    }
    if (timed_out) {
        res.problem = "scenario timeout (a rank hung): all ranks killed";
        for (int r = 0; r < world; ++r) if (!exited[(size_t) r]) { kill(-kids[(size_t) r], SIGKILL); kill(kids[(size_t) r], SIGKILL); }
    }
    for (int r = 0; r < world; ++r) {
        if (!exited[(size_t) r]) { int st; waitpid(kids[(size_t) r], &st, 0); if (status[(size_t) r] < 0) status[(size_t) r] = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st); }
        char tmp[4096]; ssize_t n;
        while (open[(size_t) r] && (n = read(fds[(size_t) r], tmp, sizeof tmp)) > 0) buf[(size_t) r].append(tmp, (size_t) n);
        close(fds[(size_t) r]);
        for (auto & ln : split(buf[(size_t) r], '\n')) {
            auto f = split(ln, '|');
            if (f.size() >= 6 && f[0] == "C") res.lines.push_back({ r, f[1], f[2] == "1", atof(f[3].c_str()), f[4], f[5] });
        }
        if (!(victim_scn && r == victim) && status[(size_t) r] != 0) res.problem += (res.problem.empty() ? "" : "; ") + std::string("rank ") + std::to_string(r) + " exited with " + std::to_string(status[(size_t) r]);
    }
    munmap(sh, sizeof(shared_t));
    return res;
}

static std::string jesc(const std::string & s) {
    std::string o;
    for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if ((unsigned char) c < 32) o += ' '; else o += c; }
    return o;
}

int main(int argc, char ** argv) {
    signal(SIGPIPE, SIG_IGN);
    args_t a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(2); } return argv[++i]; };
        if (k == "--provider") a.provider = next();
        else if (k == "--worlds") { a.worlds.clear(); for (auto & s : split(next(), ',')) a.worlds.push_back(atoi(s.c_str())); }
        else if (k == "--scenarios") a.scenarios = split(next(), ',');
        else if (k == "--devices") a.devices = atoi(next().c_str());
        else if (k == "--op-timeout-ms") a.op_timeout_ms = atoi(next().c_str());
        else if (k == "--tol-ulps") a.tol_ulps = atof(next().c_str());
        else if (k == "--big") a.big = true;
        else if (k == "--json") a.json = next();
        else if (k == "--only-case") a.only_case = next();
        else if (k == "--outdir") a.outdir = next();
        else { fprintf(stderr, "unknown argument %s\n", k.c_str()); return 2; }
    }
    if (a.provider != "nccl" && a.provider != "tcp") { fprintf(stderr, "--provider must be nccl or tcp\n"); return 2; }
    if (a.provider == "nccl") {
        // NCCL's own record of the transport it picked (P2P, SHM, NET) goes next to the results
        setenv("NCCL_DEBUG", "INFO", 0);
        setenv("NCCL_DEBUG_SUBSYS", "INIT,GRAPH,ENV", 0);
        std::string f = a.outdir + "/nccl-debug.%h.%p.log";
        setenv("NCCL_DEBUG_FILE", f.c_str(), 0);
    }
    std::vector<scen_result> all;
    int failures = 0;
    std::string js = "{\n \"provider\": \"" + a.provider + "\",\n \"tol_ulps\": " + std::to_string(a.tol_ulps) + ",\n \"results\": [\n";
    bool first = true;
    for (int world : a.worlds) {
        if (world < 1) { fprintf(stderr, "worlds must be >= 1\n"); return 2; }
        for (const auto & sc : a.scenarios) {
            if (world == 1 && sc != "correctness" && sc != "staging") continue;   // a single rank has no peer to abort, kill or freeze (world 1 is the single-GPU smoke)
            printf("== world %d, scenario %s, provider %s\n", world, sc.c_str(), a.provider.c_str());
            fflush(stdout);
            scen_result r = run_scenario(a, world, sc);
            // aggregate per case name
            std::map<std::string, std::vector<const line_rec *>> by;
            std::vector<std::string> order;
            for (auto & l : r.lines) { if (!by.count(l.name)) order.push_back(l.name); by[l.name].push_back(&l); }
            const bool victim_scn = sc == "kill" || sc == "freeze";
            const int expect = victim_scn ? world - 1 : world;
            int spass = 0, sfail = 0;
            for (auto & name : order) {
                auto & v = by[name];
                bool ok = (int) v.size() == (name == "aborted rank: later requests fail" ? 1 : (sc == "abort" ? (name.rfind("survivor", 0) == 0 ? world - 1 : 1) : expect));
                if (name == "create") ok = false;
                double ratio = 0; std::string msg;
                for (auto * l : v) { ok = ok && l->ok; ratio = std::max(ratio, l->ratio); if (!l->ok && msg.empty()) msg = "rank " + std::to_string(l->rank) + ": " + l->msg; }
                if (ok && name.rfind("all_reduce", 0) == 0) for (auto * l : v) if (l->hash != v[0]->hash) { ok = false; msg = "ranks hold different bits"; }
                if (ok && name.rfind("broadcast", 0) == 0) for (auto * l : v) if (l->hash != v[0]->hash) { ok = false; msg = "ranks hold different bits"; }
                if (!ok && msg.empty() && (int) v.size() != expect) msg = "only " + std::to_string(v.size()) + " ranks reported";
                if (ok) spass++; else sfail++;
                const bool show = !ok || sc != "correctness" || name == "calibration" || name.find("n=100003") != std::string::npos || name.find("n=65537") != std::string::npos || name.find("host_copies") != std::string::npos;
                if (show) printf("  [%s] %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(), ok ? "" : "  -- ", ok ? "" : msg.c_str());
                if (!first) js += ",\n";
                first = false;
                char rb[64]; snprintf(rb, sizeof rb, "%.6g", ratio);
                js += "  {\"world\": " + std::to_string(world) + ", \"scenario\": \"" + sc + "\", \"case\": \"" + jesc(name) + "\", \"pass\": " + (ok ? "true" : "false") + ", \"ratio\": " + rb +
                      ", \"detail\": \"" + jesc(ok ? v[0]->msg : msg) + "\"}";
            }
            if (!r.problem.empty() || order.empty()) {
                sfail++;
                printf("  [FAIL] scenario problem: %s\n", r.problem.empty() ? "no rank reported anything" : r.problem.c_str());
                if (!first) js += ",\n";
                first = false;
                js += "  {\"world\": " + std::to_string(world) + ", \"scenario\": \"" + sc + "\", \"case\": \"process\", \"pass\": false, \"ratio\": 0, \"detail\": \"" + jesc(r.problem) + "\"}";
            }
            printf("  world %d %s: %d case(s) passed, %d failed\n", world, sc.c_str(), spass, sfail);
            failures += sfail;
            all.push_back(std::move(r));
        }
    }
    js += "\n ],\n \"failures\": " + std::to_string(failures) + "\n}\n";
    if (!a.json.empty()) { FILE * f = fopen(a.json.c_str(), "w"); if (f) { fputs(js.c_str(), f); fclose(f); } }
    printf("test-collective-gpu (%s): %s (%d failure%s)\n", a.provider.c_str(), failures ? "FAILED" : "all passed", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
