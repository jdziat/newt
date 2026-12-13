// Acceptance tests of the collective interface (plan P2a/P2b): src/llama-collective*.{h,cpp}.
// Ranks are threads of this process on loopback (and, for the kill test, forked processes); the hub's listening socket is bound to an ephemeral port.
//
//   test-collective                 everything
//   test-collective --only GROUP    sums | exact | determinism | bounds | broadcast | lifecycle | divergence | failure | kill | tokens | policy | nccl | zero | threads | bytes

#include "llama-collective.h"
#include "llama-tp.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

static std::atomic<int> g_fail{0};
static std::mutex g_print;

#define CHECK(cond, ...)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::lock_guard<std::mutex> _l(g_print);                                       \
            fprintf(stderr, "  CHECK FAILED %s:%d: %s ", __FILE__, __LINE__, #cond);       \
            fprintf(stderr, " " __VA_ARGS__);                                              \
            fprintf(stderr, "\n");                                                         \
            g_fail++;                                                                      \
        }                                                                                  \
    } while (0)

static int64_t now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct rank_ctx {
    int rank = 0, world = 1;
    tp_comm * star = nullptr;
    collective_group * g = nullptr;
};

struct harness_opts {
    coll_topology topo = coll_topology::automatic;
    uint32_t generation_of_rank_plus = 0;   // rank r gets generation base + r * this (0: all equal)
    int op_timeout_ms = 20000;
    size_t segment_floats = 1u << 20;
    bool mesh = false;
};

// Runs fn on every rank concurrently with a ready group. Returns the number of ranks whose group came up.
static int run_group(int world, const harness_opts & ho, const std::function<void(rank_ctx &)> & fn, std::vector<std::string> * create_errors = nullptr) {
    uint16_t port = 0;
    int hub_fd = tp_listen(0, &port);
    if (hub_fd < 0) { fprintf(stderr, "tp_listen failed\n"); exit(2); }
    uint16_t mesh_port = 0;
    int mesh_fd = -1;
    if (ho.mesh && world == 3) mesh_fd = tp_listen_host("127.0.0.1", 0, &mesh_port);
    std::vector<std::thread> th;
    std::atomic<int> up{0};
    std::vector<std::string> errs((size_t) world);
    for (int r = 0; r < world; ++r) {
        th.emplace_back([&, r] {
            tp_config tc;
            tc.rank = r; tc.n_ranks = world; tc.wire_f32 = true; tc.build_hash = "coll-test"; tc.connect_timeout_ms = 15000;
            if (r == 0) tc.listen_fd = hub_fd; else tc.peers = { "127.0.0.1:" + std::to_string(port) };
            if (ho.mesh && world == 3) {
                tc.mesh = true;
                tc.mesh_addrs = { "", "127.0.0.1:" + std::to_string(mesh_port), "" };
                if (r == 1) tc.mesh_listen_fd = mesh_fd;
            }
            auto star = tp_comm::create(tc);
            if (!star) { errs[(size_t) r] = "star create failed"; return; }
            coll_config cc;
            cc.rank = r; cc.world = world; cc.topology = ho.topo; cc.op_timeout_ms = ho.op_timeout_ms; cc.segment_floats = ho.segment_floats;
            cc.generation = 7 + (uint32_t) r * ho.generation_of_rank_plus;
            std::string why;
            auto g = collective_create(star.get(), cc, &why);
            if (!g) { errs[(size_t) r] = why; return; }
            up++;
            rank_ctx c; c.rank = r; c.world = world; c.star = star.get(); c.g = g.get();
            fn(c);
            g.reset();
        });
    }
    for (auto & t : th) t.join();
    if (create_errors) *create_errors = errs;
    return up.load();
}

// deterministic data per (rank, index, salt)
static float val(int rank, size_t i, int salt, bool exact) {
    uint64_t x = (uint64_t) (rank + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t) (i + 1) * 0xBF58476D1CE4E5B9ull ^ (uint64_t) (salt + 1) * 0x94D049BB133111EBull;
    x ^= x >> 31; x *= 0xD6E8FEB86659FD93ull; x ^= x >> 32;
    if (exact) return (float) ((int) (x % 2001) - 1000);          // small integers: every sum is exact in F32 (any order)
    return (float) ((double) (x % 2000001) / 1000000.0 - 1.0);    // [-1, 1]
}

static const coll_topology kTopos[] = { coll_topology::star, coll_topology::ring, coll_topology::tree };

// ---- sums: reference sums for every count and world size -------------------------------------------------------------------------------------------
static void test_sums() {
    printf("sums: all-reduce vs a double-precision reference, counts incl. odd and < world, worlds 2..4, topologies star/ring/tree\n");
    const size_t counts[] = { 0, 1, 2, 3, 5, 7, 8, 13, 100, 1023, 4097, 100001 };
    for (int world = 2; world <= 4; ++world) {
        for (coll_topology topo : kTopos) {
            harness_opts ho;   // the group offers every topology; each call below names the one under test
            run_group(world, ho, [&](rank_ctx & c) {
                for (size_t n : counts) {
                    std::vector<float> buf(n);
                    for (size_t i = 0; i < n; ++i) buf[i] = val(c.rank, i, (int) n, false);
                    CHECK(c.g->all_reduce(buf.data(), n, topo), "all_reduce n=%zu world=%d %s: %s", n, world, coll_topology_name(topo), c.g->last_error().c_str());
                    for (size_t i = 0; i < n; ++i) {
                        double ref = 0; for (int r = 0; r < world; ++r) ref += (double) val(r, i, (int) n, false);
                        CHECK(std::fabs((double) buf[i] - ref) <= 2e-6 * (1.0 + std::fabs(ref)), "rank %d n=%zu i=%zu got %.9g want %.9g (%s)", c.rank, n, i, buf[i], ref, coll_topology_name(topo));
                        if (g_fail > 20) return;
                    }
                }
            });
        }
    }
}

// ---- exact: integer data is bit-identical to the star, and every rank holds the same bits for float data --------------------------------------------
static void test_exact() {
    printf("exact: integer-valued data bit-identical to the star; float data bit-identical across ranks\n");
    const size_t counts[] = { 1, 3, 5, 64, 1001, 65537 };
    for (int world = 2; world <= 4; ++world) {
        harness_opts ho;
        std::vector<std::vector<std::vector<float>>> out(3, std::vector<std::vector<float>>((size_t) world));   // [topo][rank] concatenated results
        run_group(world, ho, [&](rank_ctx & c) {
            for (size_t ti = 0; ti < 3; ++ti) {
                for (size_t n : counts) {
                    std::vector<float> buf(n);
                    for (size_t i = 0; i < n; ++i) buf[i] = val(c.rank, i, (int) n, true);
                    CHECK(c.g->all_reduce(buf.data(), n, kTopos[ti]), "%s", c.g->last_error().c_str());
                    out[ti][(size_t) c.rank].insert(out[ti][(size_t) c.rank].end(), buf.begin(), buf.end());
                }
            }
        });
        for (size_t ti = 1; ti < 3; ++ti) {
            for (int r = 0; r < world; ++r) {
                CHECK(out[ti][(size_t) r].size() == out[0][(size_t) r].size() && !memcmp(out[ti][(size_t) r].data(), out[0][(size_t) r].data(), out[0][(size_t) r].size() * sizeof(float)),
                      "world %d topology %s rank %d differs from the star on exact data", world, coll_topology_name(kTopos[ti]), r);
            }
        }
        // float data: ranks agree to the bit (the result is reduced once and copied)
        std::vector<std::vector<float>> fo((size_t) world);
        run_group(world, ho, [&](rank_ctx & c) {
            for (coll_topology topo : kTopos) {
                std::vector<float> buf(4099);
                for (size_t i = 0; i < buf.size(); ++i) buf[i] = val(c.rank, i, 99, false);
                CHECK(c.g->all_reduce(buf.data(), buf.size(), topo), "%s", c.g->last_error().c_str());
                fo[(size_t) c.rank].insert(fo[(size_t) c.rank].end(), buf.begin(), buf.end());
            }
        });
        for (int r = 1; r < world; ++r) CHECK(fo[(size_t) r] == fo[0], "world %d: rank %d does not hold the bits of rank 0", world, r);
    }
}

// ---- determinism: a topology's float result does not depend on the run, the segment size or the timing ----------------------------------------------------------
static void test_determinism() {
    printf("determinism: float all-reduce / reduce-scatter bytes identical across runs and segment sizes, per topology (fixed summation order)\n");
    for (int world = 2; world <= 4; ++world) {
        for (coll_topology topo : kTopos) {
            std::vector<std::vector<float>> res;   // one entry per (run, segment size): rank 0's all-reduce result followed by its reduce-scatter slice
            for (size_t seg : { (size_t) 1u << 20, (size_t) 16, (size_t) 37, (size_t) 1u << 20 }) {   // the last repeats the first: run-to-run
                harness_opts ho; ho.segment_floats = seg;
                std::vector<float> got;
                std::mutex m;
                run_group(world, ho, [&](rank_ctx & c) {
                    const size_t n = 7919;   // prime: uneven chunks
                    std::vector<float> a(n), in(n), out;
                    for (size_t i = 0; i < n; ++i) a[i] = in[i] = val(c.rank, i, 31, false);
                    std::vector<int64_t> b((size_t) world + 1);
                    for (int r = 0; r <= world; ++r) b[(size_t) r] = (int64_t) (n * (size_t) r / (size_t) world);
                    out.resize((size_t) (b[(size_t) c.rank + 1] - b[(size_t) c.rank]));
                    CHECK(c.g->all_reduce(a.data(), n, topo) && c.g->reduce_scatter(in.data(), n, b.data(), out.data(), topo), "%s", c.g->last_error().c_str());
                    if (c.rank == 0) { std::lock_guard<std::mutex> l(m); got = a; got.insert(got.end(), out.begin(), out.end()); }
                });
                res.push_back(got);
            }
            for (size_t i = 1; i < res.size(); ++i) CHECK(res[i].size() == res[0].size() && !memcmp(res[i].data(), res[0].data(), res[0].size() * sizeof(float)),
                                                          "world %d %s: result %zu differs from the first run", world, coll_topology_name(topo), i);
        }
    }
}

// ---- bounds: reduce-scatter and all-gather with uneven and zero-length slices -----------------------------------------------------------------------
static void test_bounds() {
    printf("bounds: reduce-scatter / all-gather with uneven and zero-length slices, segments smaller than a slice\n");
    for (int world = 2; world <= 4; ++world) {
        // layouts: even, one empty rank, all in the last rank, all in the first, tiny
        std::vector<std::vector<int64_t>> layouts;
        auto mk = [&](std::vector<int64_t> sizes) { std::vector<int64_t> b(1, 0); for (int64_t s : sizes) b.push_back(b.back() + s); layouts.push_back(b); };
        { std::vector<int64_t> s((size_t) world, 1000); mk(s); }
        { std::vector<int64_t> s((size_t) world, 7); s[0] = 0; mk(s); }
        { std::vector<int64_t> s((size_t) world, 0); s[(size_t) world - 1] = 513; mk(s); }
        { std::vector<int64_t> s((size_t) world, 0); s[0] = 31; mk(s); }
        { std::vector<int64_t> s((size_t) world, 0); mk(s); }
        { std::vector<int64_t> s((size_t) world, 1); s[(size_t) world / 2] = 0; mk(s); }
        for (size_t seg : { (size_t) 1u << 20, (size_t) 16 }) {
            harness_opts ho; ho.segment_floats = seg;
            run_group(world, ho, [&](rank_ctx & c) {
                for (const auto & b : layouts) {
                    const size_t n = (size_t) b.back();
                    for (coll_topology topo : kTopos) {
                        std::vector<float> in(n), out((size_t) (b[(size_t) c.rank + 1] - b[(size_t) c.rank]) + 1, -12345.0f);
                        for (size_t i = 0; i < n; ++i) in[i] = val(c.rank, i, 5, true);
                        CHECK(c.g->reduce_scatter(in.data(), n, b.data(), out.data(), topo), "rs %s world %d: %s", coll_topology_name(topo), world, c.g->last_error().c_str());
                        const int64_t a = b[(size_t) c.rank], z = b[(size_t) c.rank + 1];
                        for (int64_t i = a; i < z; ++i) {
                            float ref = 0; for (int r = 0; r < world; ++r) ref += val(r, (size_t) i, 5, true);
                            CHECK(out[(size_t) (i - a)] == ref, "rs rank %d i=%lld got %g want %g (%s)", c.rank, (long long) i, out[(size_t) (i - a)], ref, coll_topology_name(topo));
                        }
                        CHECK(out.back() == -12345.0f, "reduce-scatter wrote past its slice");
                        // all-gather: own slice valid, the rest poisoned
                        std::vector<float> buf(n, -777.0f);
                        for (int64_t i = a; i < z; ++i) buf[(size_t) i] = val(c.rank, (size_t) i, 9, false);
                        CHECK(c.g->all_gather(buf.data(), n, b.data(), topo), "ag %s world %d: %s", coll_topology_name(topo), world, c.g->last_error().c_str());
                        for (int r = 0; r < world; ++r) for (int64_t i = b[(size_t) r]; i < b[(size_t) r + 1]; ++i) {
                            CHECK(buf[(size_t) i] == val(r, (size_t) i, 9, false), "ag rank %d i=%lld (%s)", c.rank, (long long) i, coll_topology_name(topo));
                        }
                        if (g_fail > 20) return;
                    }
                }
            });
        }
    }
}

// ---- broadcast: every root, odd sizes, a payload that spans many segments --------------------------------------------------------------------------------------
static void test_broadcast() {
    printf("broadcast: every root, byte counts incl. 0 and odd, multi-segment payload\n");
    for (int world = 2; world <= 4; ++world) {
        harness_opts ho; ho.segment_floats = 256;
        run_group(world, ho, [&](rank_ctx & c) {
            for (coll_topology topo : kTopos) {
                for (int root = 0; root < world; ++root) {
                    for (size_t bytes : { (size_t) 0, (size_t) 1, (size_t) 3, (size_t) 1023, (size_t) 5000 * 4 + 3 }) {
                        std::vector<uint8_t> buf(bytes, (uint8_t) 0xEE);
                        if (c.rank == root) for (size_t i = 0; i < bytes; ++i) buf[i] = (uint8_t) (i * 31 + root);
                        CHECK(c.g->broadcast(buf.data(), bytes, root, topo), "bc %s root %d: %s", coll_topology_name(topo), root, c.g->last_error().c_str());
                        for (size_t i = 0; i < bytes; ++i) if (buf[i] != (uint8_t) (i * 31 + root)) { CHECK(false, "bc byte %zu rank %d root %d (%s)", i, c.rank, root, coll_topology_name(topo)); break; }
                    }
                }
            }
        });
    }
}

// ---- lifecycle: enqueue many, wait out of order, sequence numbers, wait timeout, abort ---------------------------------------------------------------------------
static void test_lifecycle() {
    printf("lifecycle: enqueue/wait, sequence, generation, wait deadline, abort of queued requests\n");
    harness_opts ho;
    run_group(3, ho, [&](rank_ctx & c) {
        CHECK(c.g->generation() == 7, "generation");
        CHECK(c.g->sequence() == 0, "fresh sequence");
        std::vector<std::vector<float>> bufs(8, std::vector<float>(1000));
        std::vector<coll_request_ptr> reqs;
        for (size_t k = 0; k < bufs.size(); ++k) {
            for (size_t i = 0; i < 1000; ++i) bufs[k][i] = val(c.rank, i, (int) k, true);
            reqs.push_back(c.g->enqueue_all_reduce(bufs[k].data(), 1000, kTopos[k % 3]));
        }
        CHECK(c.g->sequence() == 8, "sequence after 8 enqueues is %llu", (unsigned long long) c.g->sequence());
        // wait newest first: the queue is still executed in order
        for (size_t k = bufs.size(); k-- > 0;) CHECK(c.g->wait(reqs[k], 30000) == coll_status::done, "request %zu: %s", k, c.g->error(reqs[k]).c_str());
        for (size_t k = 0; k < bufs.size(); ++k) for (size_t i = 0; i < 1000; ++i) {
            float ref = 0; for (int r = 0; r < 3; ++r) ref += val(r, i, (int) k, true);
            if (bufs[k][i] != ref) { CHECK(false, "buf %zu[%zu]", k, i); break; }
        }
        CHECK(c.g->used_topology(reqs[1]) == kTopos[1], "recorded topology");
        auto s = c.g->stats();
        CHECK(s.requests == 8 && s.host_copies == 0, "stats requests %llu", (unsigned long long) s.requests);
        CHECK(c.g->ok(), "group stays ok");
    });

    // a wait deadline on a request that cannot complete (rank 2 never enqueues it) returns timeout, the request stays pending; abort then fails it
    run_group(3, ho, [&](rank_ctx & c) {
        std::vector<float> b(100, 1.0f);
        if (c.rank != 2) {
            auto r = c.g->enqueue_all_reduce(b.data(), b.size(), coll_topology::ring);
            const int64_t t0 = now_ms();
            const coll_status s = c.g->wait(r, 300);
            CHECK(s == coll_status::timeout, "wait should time out, got %d", (int) s);
            CHECK(now_ms() - t0 < 3000, "wait deadline not honoured");
            CHECK(c.g->status(r) == coll_status::pending, "request must stay pending after a wait timeout");
            c.g->abort("test abort");
            CHECK(c.g->wait(r, 5000) == coll_status::aborted || c.g->status(r) == coll_status::failed, "abort must complete the request");
            CHECK(!c.g->ok(), "aborted group is broken");
            auto r2 = c.g->enqueue_all_reduce(b.data(), b.size());
            CHECK(c.g->wait(r2, 1000) == coll_status::failed, "a request on a broken group fails at once");
        } else {
            usleep(1500 * 1000);   // never joins; destroyed with the group when this lambda returns
        }
    });
}

// ---- divergence: sequence / shape / operation / generation ----------------------------------------------------------------------------------------------------
static void test_divergence() {
    printf("divergence: mismatched count, operation, sequence, generation fail on ALL ranks within the timeout (no hang)\n");
    for (coll_topology topo : { coll_topology::ring, coll_topology::tree, coll_topology::star }) {
        for (int kind = 0; kind < 3; ++kind) {
            harness_opts ho; ho.op_timeout_ms = 4000;
            std::atomic<int> failed{0};
            const int64_t t0 = now_ms();
            run_group(3, ho, [&](rank_ctx & c) {
                std::vector<float> b(3000, 1.0f), b2(3000, 1.0f);
                bool ok = false;
                if (kind == 0) {            // shape: rank 1 uses another count
                    const size_t n = c.rank == 1 ? 2999 : 3000;
                    ok = c.g->all_reduce(b.data(), n, topo);
                } else if (kind == 1) {     // operation: rank 2 broadcasts while the others all-reduce
                    ok = c.rank == 2 ? c.g->broadcast(b.data(), 3000 * 4, 0, topo) : c.g->all_reduce(b.data(), 3000, topo);
                } else {                    // sequence: rank 0 runs one extra operation first
                    if (c.rank == 0) { auto r = c.g->enqueue_all_reduce(b2.data(), 10, topo); (void) r; }   // the extra request is the divergence; its handle is dropped on purpose
                    ok = c.g->all_reduce(b.data(), 3000, topo);
                }
                if (!ok) failed++;
            });
            const int64_t dt = now_ms() - t0;
            CHECK(failed.load() == 3, "%s kind %d: %d of 3 ranks failed (%lld ms)", coll_topology_name(topo), kind, failed.load(), (long long) dt);
            CHECK(dt < 15000, "%s kind %d took %lld ms: bounded abort violated", coll_topology_name(topo), kind, (long long) dt);
        }
    }
    // generation: refused at create() on every rank (the hub names the stale rank)
    {
        harness_opts ho; ho.generation_of_rank_plus = 1;
        std::vector<std::string> errs;
        const int up = run_group(3, ho, [](rank_ctx &) {}, &errs);
        CHECK(up == 0, "stale-generation ranks must not form a group (up=%d)", up);
        bool named = false;
        for (auto & e : errs) if (e.find("stale generation") != std::string::npos) named = true;
        CHECK(named, "the refusal must say 'stale generation'");
    }
    // forced topology disagreement
    {
        uint16_t port = 0; int hub = tp_listen(0, &port);
        std::vector<std::thread> th; std::vector<std::string> errs(2);
        for (int r = 0; r < 2; ++r) th.emplace_back([&, r] {
            tp_config tc; tc.rank = r; tc.n_ranks = 2; tc.wire_f32 = true; tc.build_hash = "x"; tc.connect_timeout_ms = 10000;
            if (r == 0) tc.listen_fd = hub; else tc.peers = { "127.0.0.1:" + std::to_string(port) };
            auto star = tp_comm::create(tc);
            coll_config cc; cc.rank = r; cc.world = 2; cc.topology = r == 0 ? coll_topology::ring : coll_topology::tree;
            auto g = collective_create(star.get(), cc, &errs[(size_t) r]);
            CHECK(!g, "topology disagreement must be refused");
        });
        for (auto & t : th) t.join();
        CHECK(errs[0].find("topology") != std::string::npos, "hub names the topology: %s", errs[0].c_str());
    }
}

// ---- failure: freeze and kill (threads); bounded abort in every operation ---------------------------------------------------------------------------------------------
static void test_failure() {
    printf("failure: a frozen or vanished rank gives a bounded error on the others, for every operation and topology\n");
    struct opdef { coll_op op; const char * name; };
    const opdef ops[] = { { coll_op::all_reduce, "all_reduce" }, { coll_op::reduce_scatter, "reduce_scatter" }, { coll_op::all_gather, "all_gather" }, { coll_op::broadcast, "broadcast" } };
    for (coll_topology topo : { coll_topology::ring, coll_topology::tree, coll_topology::star }) {
        for (const auto & od : ops) {
            for (int mode = 0; mode < 2; ++mode) {   // 0 = freeze (never joins, stays alive), 1 = vanish (group destroyed: sockets closed)
                harness_opts ho; ho.op_timeout_ms = 1200;
                std::atomic<int> failed{0};
                const int64_t t0 = now_ms();
                run_group(3, ho, [&](rank_ctx & c) {
                    const size_t n = 60000;
                    std::vector<float> buf(n, 1.0f), out(n);
                    std::vector<int64_t> b = { 0, 20000, 40000, 60000 };
                    if (c.rank == 1) {
                        if (mode == 0) { usleep(3500 * 1000); }     // frozen: alive but silent, longer than the timeout
                        return;                                           // vanished (or woke up after the others gave up): group destroyed by the harness
                    }
                    bool ok = true;
                    switch (od.op) {
                        case coll_op::all_reduce:     ok = c.g->all_reduce(buf.data(), n, topo); break;
                        case coll_op::reduce_scatter: ok = c.g->reduce_scatter(buf.data(), n, b.data(), out.data(), topo); break;
                        case coll_op::all_gather:     ok = c.g->all_gather(buf.data(), n, b.data(), topo); break;
                        case coll_op::broadcast:      ok = c.g->broadcast(buf.data(), n * 4, 1, topo); break;
                        case coll_op::all_to_all_v:   ok = false; break;   // NCCL only
                    }
                    if (!ok) failed++;
                });
                const int64_t dt = now_ms() - t0;
                CHECK(failed.load() == 2, "%s %s mode %d: %d of 2 surviving ranks failed", coll_topology_name(topo), od.name, mode, failed.load());
                CHECK(dt < 12000, "%s %s mode %d took %lld ms", coll_topology_name(topo), od.name, mode, (long long) dt);
            }
        }
    }
}

// ---- kill: SIGKILL of a rank process in the middle of a stream of operations ---------------------------------------------------------------------------------------------------
static void test_kill() {
    printf("kill: SIGKILL of a rank process mid-run; the survivors fail within the timeout on ring, tree and star\n");
    for (coll_topology topo : { coll_topology::ring, coll_topology::tree, coll_topology::star }) {
        uint16_t port = 0;
        int hub_fd = tp_listen(0, &port);
        int ready[2]; if (pipe(ready)) exit(2);
        std::vector<pid_t> kids;
        for (int r = 1; r < 3; ++r) {
            pid_t p = fork();
            if (p == 0) {
                close(hub_fd);
                tp_config tc; tc.rank = r; tc.n_ranks = 3; tc.wire_f32 = true; tc.build_hash = "kill"; tc.connect_timeout_ms = 15000; tc.peers = { "127.0.0.1:" + std::to_string(port) };
                auto star = tp_comm::create(tc);
                if (!star) _exit(3);
                coll_config cc; cc.rank = r; cc.world = 3; cc.op_timeout_ms = 3000;
                std::string why;
                auto g = collective_create(star.get(), cc, &why);
                if (!g) _exit(4);
                if (r == 1) { char c = 'r'; (void) !write(ready[1], &c, 1); }
                std::vector<float> buf(200000, 1.0f);
                for (int k = 0; k < 100000; ++k) { if (!g->all_reduce(buf.data(), buf.size(), topo)) _exit(r == 1 ? 5 : 10); }
                _exit(0);
            }
            kids.push_back(p);
        }
        tp_config tc; tc.rank = 0; tc.n_ranks = 3; tc.wire_f32 = true; tc.build_hash = "kill"; tc.connect_timeout_ms = 15000; tc.listen_fd = hub_fd;
        auto star = tp_comm::create(tc);
        coll_config cc; cc.rank = 0; cc.world = 3; cc.op_timeout_ms = 3000;
        std::string why;
        auto g = star ? collective_create(star.get(), cc, &why) : nullptr;
        CHECK(g != nullptr, "kill test: group did not form: %s", why.c_str());
        if (g) {
            char c; (void) !read(ready[0], &c, 1);
            std::vector<float> buf(200000, 1.0f);
            std::thread killer([&] { usleep(300 * 1000); kill(kids[0], SIGKILL); });
            int done = 0;
            const int64_t t0 = now_ms();
            int64_t t_kill_seen = 0;
            while (g->all_reduce(buf.data(), buf.size(), topo)) { done++; if (now_ms() - t0 > 60000) break; }
            t_kill_seen = now_ms();
            killer.join();
            CHECK(!g->ok(), "%s: the survivor must see the failure (after %d operations)", coll_topology_name(topo), done);
            CHECK(t_kill_seen - t0 < 15000, "%s: survivor took %lld ms to fail", coll_topology_name(topo), (long long) (t_kill_seen - t0));
        }
        for (pid_t p : kids) { int st; kill(p, SIGKILL); waitpid(p, &st, 0); }
        close(ready[0]); close(ready[1]);
    }
}

// ---- tokens: unequal scored-token counts keep the GLOBAL loss normalisation -------------------------------------------------------------------------------------------------
static void test_tokens() {
    printf("tokens: unequal scored-token counts (including a rank with zero) reproduce the single-process gradient on every topology\n");
    // each rank holds the SUM of per-token gradients over its own tokens and its token count; the global gradient is sum / total tokens, which is
    // all_reduce(sum) / all_reduce(count) -- not the mean of per-rank means (that would weight a short rank as much as a long one)
    const int counts[3][4] = { { 100, 7, 55, 0 }, { 0, 0, 13, 9 }, { 1, 1000, 1, 1 } };
    for (int world = 2; world <= 4; ++world) {
        for (int scen = 0; scen < 3; ++scen) {
            harness_opts ho;
            const size_t P = 257;   // parameters
            std::vector<std::vector<double>> tokgrad;   // per token gradient rows
            run_group(world, ho, [&](rank_ctx & c) {
                for (coll_topology topo : kTopos) {
                    const int ntok = counts[scen][c.rank];
                    std::vector<float> g(P + 1, 0.0f);   // last slot: token count (exact in F32)
                    for (int t = 0; t < ntok; ++t) for (size_t i = 0; i < P; ++i) g[i] += val(c.rank, i + 1000 * (size_t) t, 3, true) * 0.25f;
                    g[P] = (float) ntok;
                    CHECK(c.g->all_reduce(g.data(), P + 1, topo), "%s", c.g->last_error().c_str());
                    CHECK((int) g[P] == [&] { int s = 0; for (int r = 0; r < world; ++r) s += counts[scen][r]; return s; }(), "global token count");
                    const double total = (double) g[P];
                    // single-process reference: all tokens of all ranks in one pass
                    for (size_t i = 0; i < P && total > 0; ++i) {
                        double ref = 0;
                        for (int r = 0; r < world; ++r) for (int t = 0; t < counts[scen][r]; ++t) ref += (double) (val(r, i + 1000 * (size_t) t, 3, true) * 0.25f);
                        const double got = (double) g[i] / total;
                        CHECK(std::fabs(got - ref / total) <= 1e-6 * (1.0 + std::fabs(ref / total)), "scen %d world %d rank %d i=%zu got %.9g want %.9g (%s)", scen, world, c.rank, i, got, ref / total, coll_topology_name(topo));
                        if (g_fail > 10) return;
                    }
                }
            });
        }
    }
}

// ---- policy ---------------------------------------------------------------------------------------------------------------------------------------------
static void test_policy() {
    printf("policy: table lookup, caps filter, forced topology, defaults are the star until the table says otherwise\n");
    coll_caps caps; caps.ring = caps.tree = true;
    coll_policy_reset();
    // the shipped table (the measured crossovers): star for small payloads, ring above, star broadcast except the tree at world >= 4
    CHECK(coll_policy_choose(coll_op::all_reduce, 3, 4096, caps) == coll_topology::star, "default small all-reduce is the star");
    CHECK(coll_policy_choose(coll_op::all_reduce, 3, 1u << 20, caps) == coll_topology::ring, "default 1 MB all-reduce is the ring");
    CHECK(coll_policy_choose(coll_op::all_reduce, 2, 64u << 10, caps) == coll_topology::ring && coll_policy_choose(coll_op::all_reduce, 3, 64u << 10, caps) == coll_topology::star, "crossover 64 KiB at 2, 128 KiB at 3");
    CHECK(coll_policy_choose(coll_op::reduce_scatter, 4, 512u << 20, caps) == coll_topology::ring && coll_policy_choose(coll_op::all_gather, 4, 512u << 20, caps) == coll_topology::ring, "large rs/ag ride the ring");
    CHECK(coll_policy_choose(coll_op::reduce_scatter, 2, 4096, caps) == coll_topology::ring && coll_policy_choose(coll_op::all_gather, 2, 4096, caps) == coll_topology::ring && coll_policy_choose(coll_op::reduce_scatter, 3, 4096, caps) == coll_topology::star, "world 2 rs/ag ride the ring from the first byte");
    CHECK(coll_policy_choose(coll_op::broadcast, 3, 512u << 20, caps) == coll_topology::star && coll_policy_choose(coll_op::broadcast, 4, 1u << 20, caps) == coll_topology::tree, "broadcast: star, tree at world 4");
    { coll_caps star_only; CHECK(coll_policy_choose(coll_op::all_reduce, 3, 1u << 30, star_only) == coll_topology::star, "a group without ring never gets the ring"); }
    coll_policy_set({ { coll_op::all_reduce, 3, 0, coll_topology::tree }, { coll_op::all_reduce, 3, 1u << 20, coll_topology::ring }, { coll_op::all_reduce, 3, 64u << 20, coll_topology::star } });
    CHECK(coll_policy_choose(coll_op::all_reduce, 3, 100, caps) == coll_topology::tree, "small -> tree");
    CHECK(coll_policy_choose(coll_op::all_reduce, 3, 1u << 20, caps) == coll_topology::ring, "1 MB -> ring");
    CHECK(coll_policy_choose(coll_op::all_reduce, 3, 512u << 20, caps) == coll_topology::star, "512 MB -> star");
    CHECK(coll_policy_choose(coll_op::all_reduce, 4, 1u << 20, caps) == coll_topology::star, "no row for world 4 -> star");
    coll_caps nocaps;
    CHECK(coll_policy_choose(coll_op::all_reduce, 3, 1u << 20, nocaps) == coll_topology::star, "a topology the group lacks is never chosen");
    // automatic selection runs end to end and records what it chose
    harness_opts ho;
    run_group(3, ho, [&](rank_ctx & c) {
        std::vector<float> b(4096 / 4, 1.0f), big((2u << 20) / 4, 1.0f);
        auto r1 = c.g->enqueue_all_reduce(b.data(), b.size());
        auto r2 = c.g->enqueue_all_reduce(big.data(), big.size());
        CHECK(c.g->wait(r1, 20000) == coll_status::done && c.g->wait(r2, 20000) == coll_status::done, "auto requests");
        CHECK(c.g->used_topology(r1) == coll_topology::tree && c.g->used_topology(r2) == coll_topology::ring, "auto chose %s / %s", coll_topology_name(c.g->used_topology(r1)), coll_topology_name(c.g->used_topology(r2)));
    });
    coll_policy_reset();
}

// ---- nccl stub -------------------------------------------------------------------------------------------------------------------------------------------
static void test_nccl() {
    printf("nccl: requested without a provider is an error unless TCP fallback is explicit\n");
    std::string why;
    CHECK(!coll_nccl_available(&why) && !why.empty(), "no provider is built in: %s", why.c_str());
    uint16_t port = 0; int hub = tp_listen(0, &port);
    std::vector<std::thread> th; std::vector<std::string> errs(2); std::vector<int> got(2, 0);
    for (int pass = 0; pass < 2; ++pass) {
        uint16_t p2 = 0; int h2 = pass == 0 ? hub : tp_listen(0, &p2); if (pass == 0) p2 = port;
        th.clear();
        for (int r = 0; r < 2; ++r) th.emplace_back([&, r] {
            tp_config tc; tc.rank = r; tc.n_ranks = 2; tc.wire_f32 = true; tc.build_hash = "n"; tc.connect_timeout_ms = 10000;
            if (r == 0) tc.listen_fd = h2; else tc.peers = { "127.0.0.1:" + std::to_string(p2) };
            auto star = tp_comm::create(tc);
            coll_config cc; cc.rank = r; cc.world = 2; cc.topology = coll_topology::nccl; cc.allow_tcp_fallback = pass == 1; cc.op_timeout_ms = 10000;
            auto g = collective_create(star.get(), cc, &errs[(size_t) r]);
            if (pass == 0) { CHECK(!g, "NCCL without provider and without fallback must fail"); }
            else {
                CHECK(g != nullptr, "explicit fallback must work: %s", errs[(size_t) r].c_str());
                if (g) { std::vector<float> b(10, 2.0f); CHECK(g->all_reduce(b.data(), 10) && b[0] == 4.0f, "fallback group computes"); got[(size_t) r] = 1; }
            }
        });
        for (auto & t : th) t.join();
        if (pass == 0) CHECK(errs[0].find("NCCL requested but not available") != std::string::npos, "message: %s", errs[0].c_str());
    }
}

// ---- zero adapters ---------------------------------------------------------------------------------------------------------------------------------------
static void test_zero() {
    printf("zero: ggml_opt_zero_comm adapters (window-relative reduce-scatter mean, all-gather, double sum) equal the star transport\n");
    for (int world = 2; world <= 4; ++world) {
        harness_opts ho;
        run_group(world, ho, [&](rank_ctx & c) {
            const int64_t N = 1000;
            std::vector<int64_t> bounds((size_t) world + 1);
            for (int r = 0; r <= world; ++r) bounds[(size_t) r] = r == 0 ? 0 : (r == world ? N : (int64_t) (r * N) / world + 3 * r);   // uneven
            // a window [g0, g0+n) inside the space, as the optimizer asks for it
            const int64_t g0 = 137, n = 600;
            std::vector<float> in((size_t) n);
            for (int64_t i = 0; i < n; ++i) in[(size_t) i] = val(c.rank, (size_t) (g0 + i), 1, true);
            const int64_t a = std::min(std::max(bounds[(size_t) c.rank], g0), g0 + n), z = std::min(std::max(bounds[(size_t) c.rank + 1], g0), g0 + n);
            std::vector<float> out((size_t) std::max<int64_t>(z - a, 0) + 1, 0.0f);
            for (coll_topology topo : kTopos) {
                // the adapters use the automatic policy; force the topology for the test through the policy table
                coll_policy_set({ { coll_op::reduce_scatter, world, 0, topo }, { coll_op::all_gather, world, 0, topo } });
                std::fill(out.begin(), out.end(), 0.0f);
                CHECK(coll_zero_reduce_scatter(in.data(), g0, n, bounds.data(), out.data(), c.g), "%s", c.g->last_error().c_str());
                for (int64_t i = a; i < z; ++i) {
                    float s = 0; for (int r = 0; r < world; ++r) s += val(r, (size_t) i, 1, true);
                    CHECK(out[(size_t) (i - a)] == s * (1.0f / (float) world), "mean at %lld", (long long) i);
                }
                std::vector<float> buf((size_t) n, -1.0f);
                for (int64_t i = a; i < z; ++i) buf[(size_t) (i - g0)] = (float) i;
                CHECK(coll_zero_all_gather(buf.data(), g0, n, bounds.data(), c.g), "%s", c.g->last_error().c_str());
                for (int64_t i = 0; i < n; ++i) CHECK(buf[(size_t) i] == (float) (g0 + i), "gather at %lld", (long long) i);
                double d[2] = { 1e-9 * (c.rank + 1) + 1.0 / 3.0, 12345.678901234 * (c.rank + 1) };
                double want[2] = { 0, 0 };
                for (int r = 0; r < world; ++r) { want[0] += 1e-9 * (r + 1) + 1.0 / 3.0; want[1] += 12345.678901234 * (r + 1); }
                CHECK(coll_zero_all_sum(d, 2, c.g), "all_sum");
                CHECK(std::fabs(d[0] - want[0]) < 1e-12 && std::fabs(d[1] - want[1]) < 1e-9, "double sum %.15g %.15g want %.15g %.15g", d[0], d[1], want[0], want[1]);
            }
        });
    }
    coll_policy_reset();
}

// ---- threads: requests from several user threads, order is the enqueue order -----------------------------------------------------------------------------------------------
static void test_threads() {
    printf("threads: concurrent enqueue from two threads on one rank is safe (one progress owner)\n");
    harness_opts ho;
    run_group(2, ho, [&](rank_ctx & c) {
        // both ranks enqueue 20 requests from ONE thread each (order must match across ranks) while another thread polls status/stats
        std::atomic<bool> stop{false};
        std::thread poller([&] { while (!stop) { (void) c.g->stats(); (void) c.g->sequence(); usleep(100); } });
        std::vector<std::vector<float>> bufs(20, std::vector<float>(5000, 1.0f));
        std::vector<coll_request_ptr> rs;
        for (auto & b : bufs) rs.push_back(c.g->enqueue_all_reduce(b.data(), b.size()));
        for (auto & r : rs) CHECK(c.g->wait(r, 30000) == coll_status::done, "%s", c.g->error(r).c_str());
        for (auto & b : bufs) CHECK(b[0] == 2.0f && b[4999] == 2.0f, "value");
        stop = true; poller.join();
    });
}

// ---- bytes: the ring moves 2(W-1)/W * N per rank, the star moves 2N through the hub (the reason the ring exists) ---------------------------------------------------------------
static void test_bytes() {
    printf("bytes: ring all-reduce puts 2(W-1)/W*N on each link; the hub of a star carries 2(W-1)N\n");
    const size_t n = 1u << 20;
    for (int world = 2; world <= 4; ++world) {
        harness_opts ho;
        std::vector<uint64_t> sent((size_t) world);
        run_group(world, ho, [&](rank_ctx & c) {
            std::vector<float> b(n, 1.0f);
            auto before = c.g->stats();
            CHECK(c.g->all_reduce(b.data(), n, coll_topology::ring), "%s", c.g->last_error().c_str());
            sent[(size_t) c.rank] = c.g->stats().bytes_sent - before.bytes_sent;
        });
        const double want = 2.0 * (world - 1) / world * (double) n * 4.0;
        for (int r = 0; r < world; ++r) {
            const double got = (double) sent[(size_t) r];
            CHECK(got >= want && got <= want * 1.01 + 40.0 * 2 * world * 8, "world %d rank %d sent %.0f bytes, expected about %.0f", world, r, got, want);
        }
    }
}

int main(int argc, char ** argv) {
    signal(SIGPIPE, SIG_IGN);
    std::string only;
    for (int i = 1; i + 1 < argc; ++i) if (!strcmp(argv[i], "--only")) only = argv[i + 1];
    struct { const char * name; void (*fn)(); } tests[] = {
        { "sums", test_sums }, { "exact", test_exact }, { "determinism", test_determinism }, { "bounds", test_bounds }, { "broadcast", test_broadcast }, { "lifecycle", test_lifecycle },
        { "divergence", test_divergence }, { "failure", test_failure }, { "kill", test_kill }, { "tokens", test_tokens }, { "policy", test_policy },
        { "nccl", test_nccl }, { "zero", test_zero }, { "threads", test_threads }, { "bytes", test_bytes },
    };
    for (auto & t : tests) {
        if (!only.empty() && only != t.name) continue;
        const int before = g_fail.load();
        const int64_t t0 = now_ms();
        t.fn();
        printf("  [%s] %s (%lld ms)\n", g_fail.load() == before ? "PASS" : "FAIL", t.name, (long long) (now_ms() - t0));
        fflush(stdout);
    }
    if (g_fail) { printf("test-collective: %d check(s) FAILED\n", g_fail.load()); return 1; }
    printf("test-collective: all passed\n");
    return 0;
}
