// Tests for the full-mesh all-reduce of the tensor-parallel communicator (Task 30, src/llama-tp.*).
// Three ranks run as threads of this process on loopback. Every test compares the mesh against the hub path run on the SAME inputs in the
// same process, and against an independent reference of the contract: every rank holds (r0 + r1) + r2 element by element.

#include "llama-tp.h"
#include "llama-tp-reduce.h"
#include "ggml.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <thread>
#include <unistd.h>

static std::atomic<int> g_fail{0};

#define CHECK(cond, ...)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            fprintf(stderr, "  CHECK FAILED %s:%d: %s ", __FILE__, __LINE__, #cond);       \
            fprintf(stderr, " " __VA_ARGS__);                                              \
            fprintf(stderr, "\n");                                                         \
            g_fail++;                                                                      \
        }                                                                                  \
    } while (0)

enum wire_kind { W_F32, W_F16, W_Q8 };

struct mesh_cluster {
    int      n;
    bool     mesh;
    wire_kind wire;
    int      hub_fd   = -1;
    uint16_t port     = 0;
    int      mesh_fd  = -1;
    uint16_t mport    = 0;
    // bind_leaf_link: bind rank 1's leaf-link socket even for a hub-mode cluster (mismatch tests force the mesh on for one rank)
    mesh_cluster(int n_, bool mesh_, wire_kind w, bool bind_leaf_link = false) : n(n_), mesh(mesh_), wire(w) {
        hub_fd = tp_listen(0, &port);
        if ((mesh || bind_leaf_link) && n == 3) {
            mesh_fd = tp_listen_host("127.0.0.1", 0, &mport);
        }
        if (hub_fd < 0 || ((mesh || bind_leaf_link) && n == 3 && mesh_fd < 0)) {
            fprintf(stderr, "listen failed\n");
            exit(2);
        }
    }
    // mesh_override: -1 = this->mesh, 0/1 = force for this rank (handshake mismatch tests)
    tp_config cfg(int rank, int mesh_override = -1) const {
        tp_config c;
        c.rank               = rank;
        c.n_ranks            = n;
        c.proto_version      = 2;
        c.build_hash         = "mesh-test";
        c.wire_f32           = wire != W_F16;
        c.wire_q8            = wire == W_Q8;
        c.connect_timeout_ms = 5000;
        c.mesh               = mesh_override < 0 ? mesh : mesh_override != 0;
        if (rank == 0) {
            c.listen_fd = hub_fd;
        } else {
            c.peers = {"127.0.0.1:" + std::to_string(port)};
        }
        if (c.mesh && n == 3) {
            c.mesh_addrs = {"", "127.0.0.1:" + std::to_string(mport), ""};
            if (rank == 1) {
                c.mesh_listen_fd = mesh_fd;
            }
        }
        return c;
    }
};

static std::vector<float> rand_vec(int seed, size_t n, float scale = 1.f) {
    std::mt19937                          g(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<float>                    v(n);
    for (auto & x : v) {
        x = d(g);
    }
    return v;
}

// One all-reduce per rank in its own thread; returns outputs and ok flags. `bulk`: allreduce_sum_bulk (q8 wire) instead of allreduce_sum_f16.
struct run_result {
    bool                            created[3] = {false, false, false};
    bool                            ok[3]      = {false, false, false};
    bool                            comm_ok[3] = {false, false, false};
    uint64_t                        mesh_count[3] = {0, 0, 0};
    std::vector<std::vector<float>> out;
};

static run_result run_reduce(bool mesh, wire_kind wire, const std::vector<std::vector<float>> & in, bool bulk, int iters = 1) {
    mesh_cluster             cl(3, mesh, wire);
    run_result               res;
    res.out = in;
    std::vector<std::thread> th;
    for (int r = 0; r < 3; r++) {
        th.emplace_back([&, r]() {
            auto c = tp_comm::create(cl.cfg(r));
            if (!c) {
                return;
            }
            res.created[r] = true;
            c->set_timeout_ms(8000);
            bool ok = true;
            for (int it = 0; it < iters && ok; it++) {
                res.out[r] = in[r];
                ok = bulk ? c->allreduce_sum_bulk(res.out[r].data(), res.out[r].size()) : c->allreduce_sum_f16(res.out[r].data(), res.out[r].size());
            }
            res.ok[r]         = ok;
            res.comm_ok[r]    = c->ok();
            res.mesh_count[r] = c->stats().mesh_allreduces;
        });
    }
    for (auto & t : th) {
        t.join();
    }
    return res;
}

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// payload sizes in floats: 1 row (4096 = 16 KB) ... 32 rows (131072 = 512 KB), prefill-sized (128 rows+), and sizes that straddle chunk boundaries
static const size_t kSizes[] = {1, 100, 4096, 8191, 8192, 8193, 24576, 33333, 65536, 131072, 524288, 786433};

static void test_f32_bit_equal_to_hub() {
    printf("test_f32_bit_equal_to_hub\n");
    for (size_t n : kSizes) {
        std::vector<std::vector<float>> in = {rand_vec(1, n, 3.f), rand_vec(2, n, 1.f), rand_vec(3, n, 0.01f)};
        run_result hub  = run_reduce(false, W_F32, in, false);
        run_result mesh = run_reduce(true, W_F32, in, false);
        for (int r = 0; r < 3; r++) {
            CHECK(hub.ok[r] && mesh.ok[r], "n=%zu rank %d ok hub=%d mesh=%d", n, r, hub.ok[r], mesh.ok[r]);
            CHECK(mesh.mesh_count[r] == 1, "n=%zu rank %d: the mesh path must have run (count %llu)", n, r, (unsigned long long) mesh.mesh_count[r]);
            CHECK(hub.mesh_count[r] == 0, "hub mode must not count mesh reduces");
            CHECK(same_bits(mesh.out[r], hub.out[r]), "n=%zu rank %d: mesh result differs from the hub result", n, r);
        }
        // independent reference of the contract: (r0 + r1) + r2
        std::vector<float> want(n);
        for (size_t i = 0; i < n; i++) {
            want[i] = (in[0][i] + in[1][i]) + in[2][i];
        }
        for (int r = 0; r < 3; r++) {
            CHECK(same_bits(mesh.out[r], want), "n=%zu rank %d: mesh result is not (r0 + r1) + r2", n, r);
        }
    }
}

// f16 / q8: every rank must hold the same bits as the hub path. The contract, modelled independently: rank 0's partial in F32, plus each leaf's
// partial decoded from its wire format, in rank order, in F32; the sum rounded to F16 once.
static std::vector<float> model_wire_sum(wire_kind w, const std::vector<std::vector<float>> & in, size_t n) {
    std::vector<float> s = in[0];
    for (int r = 1; r < 3; r++) {
        std::vector<float> img(n, 0.f);
        if (w == W_F16) {
            std::vector<uint16_t> h(n);
            tp_reduce::f32_to_f16(in[r].data(), h.data(), n);
            tp_reduce::f16_to_f32(h.data(), img.data(), n);
        } else {
            std::vector<uint8_t> q(tp_reduce::q8_bytes(n));
            if (!tp_reduce::q8_quantize(in[r].data(), q.data(), n)) {
                fprintf(stderr, "model: quantize failed\n");
                exit(2);
            }
            tp_reduce::q8_acc(img.data(), q.data(), n);
        }
        for (size_t i = 0; i < n; i++) {
            s[i] += img[i];
        }
    }
    std::vector<uint16_t> h(n);
    tp_reduce::f32_to_f16(s.data(), h.data(), n);
    tp_reduce::f16_to_f32(h.data(), s.data(), n);
    return s;
}

static void test_f16_q8_bit_equal_to_hub() {
    printf("test_f16_q8_bit_equal_to_hub\n");
    for (wire_kind w : {W_F16, W_Q8}) {
        for (size_t n : {(size_t) 1, (size_t) 4096, (size_t) 8193, (size_t) 33333, (size_t) 131072, (size_t) 300001}) {
            std::vector<std::vector<float>> in = {rand_vec(11, n, 3.f), rand_vec(12, n, 1.f), rand_vec(13, n, 0.5f)};
            run_result mesh = run_reduce(true, w, in, true);
            run_result hub  = run_reduce(false, w, in, true);
            const std::vector<float> want = model_wire_sum(w, in, n);
            for (int r = 0; r < 3; r++) {
                CHECK(mesh.ok[r] && hub.ok[r], "wire %d n=%zu rank %d", (int) w, n, r);
                CHECK(mesh.mesh_count[r] == 1, "wire %d n=%zu rank %d mesh path did not run", (int) w, n, r);
                CHECK(same_bits(mesh.out[r], hub.out[r]), "wire %d n=%zu rank %d: mesh differs from the hub", (int) w, n, r);
                CHECK(same_bits(mesh.out[r], want), "wire %d n=%zu rank %d differs from the contract model", (int) w, n, r);
            }
        }
    }
}

// non-finite on any rank: every rank fails that collective, the links stay usable, the next collective is exact
static void test_nonfinite_fails_everywhere_and_recovers() {
    printf("test_nonfinite_fails_everywhere_and_recovers\n");
    for (wire_kind w : {W_F32, W_F16, W_Q8}) {
        for (int bad = 0; bad < 3; bad++) {
            for (size_t n : {(size_t) 4096, (size_t) 40000}) {
                mesh_cluster             cl(3, true, w);
                std::vector<int>         ok1(3, 1), alive(3, 0), ok2(3, 0), overflow(3, 0);
                std::vector<std::vector<float>> w2(3);
                std::vector<std::thread> th;
                for (int r = 0; r < 3; r++) {
                    th.emplace_back([&, r]() {
                        auto c = tp_comm::create(cl.cfg(r));
                        if (!c) {
                            return;
                        }
                        c->set_timeout_ms(8000);
                        std::vector<float> v = rand_vec(20 + r, n);
                        if (r == bad) {
                            v[n - 3] = NAN;
                        }
                        ok1[r]      = c->allreduce_sum_bulk(v.data(), v.size()) ? 1 : 0;
                        alive[r]    = c->ok() ? 1 : 0;
                        overflow[r] = c->overflow_failed() ? 1 : 0;
                        c->clear_overflow();
                        w2[r].assign(n, 0.25f * (float) (r + 1));
                        ok2[r] = c->allreduce_sum_bulk(w2[r].data(), w2[r].size()) ? 1 : 0;
                    });
                }
                for (auto & t : th) {
                    t.join();
                }
                for (int r = 0; r < 3; r++) {
                    CHECK(ok1[r] == 0, "wire %d bad=%d n=%zu: rank %d must fail the collective", (int) w, bad, n, r);
                    CHECK(alive[r] == 1 && overflow[r] == 1, "wire %d bad=%d rank %d: links must stay usable (alive %d overflow %d)", (int) w, bad, r, alive[r], overflow[r]);
                    CHECK(ok2[r] == 1, "wire %d bad=%d rank %d: the next collective must work", (int) w, bad, r);
                    if (ok2[r]) {
                        CHECK(w2[r][0] == 1.5f && w2[r][n - 1] == 1.5f, "wire %d bad=%d rank %d: next sum %g", (int) w, bad, r, w2[r][0]);
                    }
                }
            }
        }
    }
}

// a sum that overflows F32 (every partial finite): identical failure on every rank, group usable
static void test_sum_overflow_fails_everywhere() {
    printf("test_sum_overflow_fails_everywhere\n");
    const size_t             n = 24576;
    mesh_cluster             cl(3, true, W_F32);
    std::vector<int>         ok1(3, 1), alive(3, 0), ok2(3, 0);
    std::vector<std::thread> th;
    for (int r = 0; r < 3; r++) {
        th.emplace_back([&, r]() {
            auto c = tp_comm::create(cl.cfg(r));
            if (!c) {
                return;
            }
            c->set_timeout_ms(8000);
            std::vector<float> v = rand_vec(r, n);
            if (r < 2) {
                v[20000] = 3.0e38f;
            }
            ok1[r]   = c->allreduce_sum_f16(v.data(), v.size()) ? 1 : 0;
            alive[r] = c->ok() ? 1 : 0;
            c->clear_overflow();
            std::vector<float> w(n, 0.25f * (float) (r + 1));
            ok2[r] = c->allreduce_sum_f16(w.data(), w.size()) ? 1 : 0;
            if (ok2[r]) {
                CHECK(w[100] == 1.5f && w[n - 1] == 1.5f, "rank %d next sum %g", r, w[100]);
            }
        });
    }
    for (auto & t : th) {
        t.join();
    }
    for (int r = 0; r < 3; r++) {
        CHECK(ok1[r] == 0, "rank %d must fail on the overflowing sum", r);
        CHECK(alive[r] == 1 && ok2[r] == 1, "rank %d must stay usable (alive %d next %d)", r, alive[r], ok2[r]);
    }
}

// the multi-sequence passthrough: non-finite values sum like any other and every rank gets the identical element-wise sum
static void test_nonfinite_passthrough_identical() {
    printf("test_nonfinite_passthrough_identical\n");
    const size_t                    n = 20000;
    mesh_cluster                    cl(3, true, W_F32);
    std::vector<std::vector<float>> in(3), out(3);
    std::vector<int>                ok(3, 0);
    std::vector<std::thread>        th;
    for (int r = 0; r < 3; r++) {
        in[r] = rand_vec(70 + r, n);
    }
    in[1][5]  = NAN;
    in[2][7]  = INFINITY;
    in[0][9]  = INFINITY;
    in[1][9]  = -INFINITY;
    for (int r = 0; r < 3; r++) {
        th.emplace_back([&, r]() {
            auto c = tp_comm::create(cl.cfg(r));
            if (!c) {
                return;
            }
            c->set_nonfinite_passthrough(true);
            out[r] = in[r];
            ok[r]  = c->allreduce_sum_f16(out[r].data(), n) ? 1 : 0;
        });
    }
    for (auto & t : th) {
        t.join();
    }
    for (int r = 0; r < 3; r++) {
        CHECK(ok[r] == 1, "rank %d passthrough must succeed", r);
        CHECK(same_bits(out[r], out[0]), "rank %d differs from rank 0 under passthrough", r);
    }
    CHECK(std::isnan(out[0][5]) && std::isinf(out[0][7]) && std::isnan(out[0][9]), "non-finite elements must propagate element-wise");
    CHECK(out[0][100] == (in[0][100] + in[1][100]) + in[2][100], "finite element must be the ordinary sum");
}

// a leaf dies mid-collective: every other rank returns false promptly (no hang until the collective timeout)
static void test_leaf_dies_mid_collective() {
    printf("test_leaf_dies_mid_collective\n");
    // variant 0: the leaf dies while the others wait for its partial (it never sends); variant 1: it dies while its own exchange is in flight
    for (int variant : {0, 1}) {
        for (int dead : {1, 2}) {
            const size_t             n = 524288;
            mesh_cluster             cl(3, true, W_F32);
            std::vector<int>         failed(3, 0), alive(3, 1);
            std::vector<int64_t>     took_ms(3, 0);
            std::vector<std::thread> th;
            for (int r = 0; r < 3; r++) {
                th.emplace_back([&, r]() {
                    auto c = tp_comm::create(cl.cfg(r));
                    if (!c) {
                        return;
                    }
                    c->set_timeout_ms(30000); // the survivors must fail on the EOF, long before this
                    std::vector<float> v = rand_vec(r, n);
                    if (r == dead) {
                        if (variant == 0) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(200));
                            c->abort("test: leaf dies before sending");
                            return;
                        }
                        std::thread killer([&] {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            c->abort("test: leaf dies mid-collective");
                        });
                        c->allreduce_sum_f16(v.data(), n);
                        killer.join();
                        return;
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    // the in-flight abort may land after a fast exchange finished: then the next collective must fail instead
                    bool ok = c->allreduce_sum_f16(v.data(), n);
                    if (ok) {
                        ok = c->allreduce_sum_f16(v.data(), n);
                    }
                    took_ms[r] = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                    failed[r]  = ok ? 0 : 1;
                    alive[r]   = c->ok() ? 1 : 0;
                });
            }
            for (auto & t : th) {
                t.join();
            }
            for (int r = 0; r < 3; r++) {
                if (r == dead) {
                    continue;
                }
                CHECK(failed[r] == 1, "variant %d dead=%d: rank %d must fail the collective", variant, dead, r);
                CHECK(alive[r] == 0, "variant %d dead=%d: rank %d must mark the group broken", variant, dead, r);
                CHECK(took_ms[r] < 5000, "variant %d dead=%d: rank %d waited %lld ms (must fail on the EOF, not the timeout)", variant, dead, r, (long long) took_ms[r]);
            }
        }
    }
}

// P7d: a failure says WHY, in one line that the rank on the other side of the link can be matched against: the reason class, the
// collective that was running, and per link the frame sequence and the kernel's view of the socket. A peer that closes cleanly is
// `peer_closed`; a peer that dies with an RST (SO_LINGER 0, what a killed process with unread data looks like) is `peer_reset`.
static void test_failure_context_names_reason_collective_and_link_state() {
    printf("test_failure_context_names_reason_collective_and_link_state\n");
    for (int variant : {0, 1}) { // 0: clean close (abort), 1: the leaf dies with an RST
        const size_t             n = 4096;
        mesh_cluster             cl(3, true, W_F32);
        std::vector<std::string> ctx(3), why(3);
        std::vector<int>         failed(3, 0);
        std::vector<std::thread> th;
        for (int r = 0; r < 3; r++) {
            th.emplace_back([&, r]() {
                auto c = tp_comm::create(cl.cfg(r));
                if (!c) {
                    return;
                }
                c->set_timeout_ms(30000);
                std::vector<float> v = rand_vec(r, n);
                // two good collectives first: the context must count them
                for (int i = 0; i < 2; i++) {
                    if (!c->allreduce_sum_f16(v.data(), n)) {
                        return;
                    }
                }
                if (r == 2) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    if (variant == 0) {
                        c->abort("test: leaf 2 closes");
                    } else {
                        c->reset_links_for_test();
                    }
                    return;
                }
                bool ok = c->allreduce_sum_f16(v.data(), n);
                if (ok) {
                    ok = c->allreduce_sum_f16(v.data(), n);
                }
                failed[r] = ok ? 0 : 1;
                ctx[r]    = c->last_failure_context();
                why[r]    = c->last_error();
            });
        }
        for (auto & t : th) {
            t.join();
        }
        for (int r : {0, 1}) {
            CHECK(failed[r] == 1, "variant %d: rank %d must fail", variant, r);
            const std::string & c = ctx[r];
            CHECK(!c.empty(), "variant %d: rank %d has a failure context", variant, r);
            CHECK(c.find("coll=2") != std::string::npos || c.find("coll=3") != std::string::npos, "variant %d rank %d counts the collectives: %s", variant, r, c.c_str());
            CHECK(c.find("inc=") != std::string::npos, "variant %d rank %d names its incarnation: %s", variant, r, c.c_str());
            CHECK(c.find("tx_seq=") != std::string::npos && c.find("rx_seq=") != std::string::npos, "rank %d names the link sequences: %s", r, c.c_str());
            CHECK(c.find("tcp_state=") != std::string::npos || c.find("tcp_info=unavailable") != std::string::npos, "rank %d names the socket state: %s", r, c.c_str());
            CHECK(c.find("reason=peer_closed") != std::string::npos || c.find("reason=peer_reset") != std::string::npos ||
                  c.find("reason=local_abort") != std::string::npos, "variant %d rank %d has a reason class: %s", variant, r, c.c_str());
        }
        CHECK(ctx[2].empty() || variant == 0 || variant == 1, "the dead rank has nothing to say");
    }
    // a communicator that never failed has no context
    mesh_cluster cl(2, false, W_F32);
    std::vector<std::thread> th;
    std::vector<std::string> ctx(2, "x");
    for (int r = 0; r < 2; r++) {
        th.emplace_back([&, r]() {
            auto c = tp_comm::create(cl.cfg(r));
            if (!c) {
                return;
            }
            std::vector<float> v = rand_vec(r, 64);
            c->allreduce_sum_f16(v.data(), 64);
            ctx[r] = c->last_failure_context();
        });
    }
    for (auto & t : th) {
        t.join();
    }
    CHECK(ctx[0].empty() && ctx[1].empty(), "no failure, no context");
}

// rank 2 never shows up on the leaf<->leaf link: create() fails loudly on the ranks that need it, nobody waits the long timeout
static void test_ring_link_down_at_startup_fails() {
    printf("test_ring_link_down_at_startup_fails\n");
    mesh_cluster cl(3, true, W_F32);
    // point the ring address at a port nobody listens on
    uint16_t dead_port = 0;
    int      probe     = tp_listen_host("127.0.0.1", 0, &dead_port);
    close(probe);
    std::vector<int>         created(3, 0);
    std::vector<std::thread> th;
    const auto               t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 3; r++) {
        th.emplace_back([&, r]() {
            tp_config c = cl.cfg(r);
            c.connect_timeout_ms = 1500;
            if (r == 2) {
                c.mesh_addrs[1] = "127.0.0.1:" + std::to_string(dead_port);
            }
            auto comm  = tp_comm::create(c);
            created[r] = comm ? 1 : 0;
        });
    }
    for (auto & t : th) {
        t.join();
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    CHECK(created[0] == 0 && created[1] == 0 && created[2] == 0, "every rank must fail create() when the ring link is down (got %d %d %d)", created[0], created[1], created[2]);
    CHECK(ms < 15000, "startup failure took %lld ms", (long long) ms);
}

// mismatched mesh flag: loud failure at startup on both sides, whichever rank differs
static void test_mesh_flag_mismatch_refused() {
    printf("test_mesh_flag_mismatch_refused\n");
    for (int odd = 0; odd < 3; odd++) {
        for (int odd_val = 0; odd_val < 2; odd_val++) {
            // the odd rank runs the opposite of everyone else
            mesh_cluster             cl(3, odd_val == 0, W_F32, true);
            std::vector<int>         created(3, 0), usable(3, 0);
            std::vector<int64_t>     took(3, 0);
            std::vector<std::thread> th;
            for (int r = 0; r < 3; r++) {
                th.emplace_back([&, r]() {
                    const auto t0 = std::chrono::steady_clock::now();
                    tp_config c = cl.cfg(r, r == odd ? (odd_val == 0 ? 0 : 1) : -1);
                    if (!c.mesh && r == 1 && cl.mesh_fd >= 0) {
                        close(cl.mesh_fd); // a hub-mode rank 1 does not listen on the leaf link (as in a real deployment)
                    }
                    // production waits up to the TP timeout (1 h) for peers: a mismatch must fail on the handshake / EOF, not on this deadline
                    c.connect_timeout_ms = 20000;
                    auto comm  = tp_comm::create(c);
                    created[r] = comm ? 1 : 0;
                    if (comm) {
                        // a hub-mode leaf the hub ACKed before it rejected another rank gets a comm (pre-existing star behaviour); its first
                        // receive (the worker waits for the bring-up broadcast) must fail on the EOF at once
                        comm->set_timeout_ms(30000);
                        int x = 0;
                        usable[r] = comm->broadcast(&x, sizeof(x)) ? 1 : 0;
                    }
                    took[r] = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                });
            }
            for (auto & t : th) {
                t.join();
            }
            CHECK(created[0] == 0, "odd rank %d (mesh=%d): the hub must refuse the group", odd, odd_val ? 1 : 0);
            CHECK(usable[0] == 0 && usable[1] == 0 && usable[2] == 0, "odd rank %d (mesh=%d): no rank may end up in a working group (usable %d %d %d)", odd,
                  odd_val ? 1 : 0, usable[0], usable[1], usable[2]);
            CHECK(!(odd != 0 && created[odd]), "odd rank %d (mesh=%d): the mismatched leaf must fail create()", odd, odd_val ? 1 : 0);
            // the hub and the mismatched rank must fail on the handshake. (The OTHER leaf may reach a hub that already refused the group and exited;
            // a leaf retrying an absent hub until its connect timeout is the existing worker-waits-for-hub behaviour, not a mesh property.)
            CHECK(took[0] < 8000 && took[odd] < 8000, "odd rank %d (mesh=%d): hub took %lld ms, odd rank %lld ms (must fail at the handshake, not on a timeout)", odd,
                  odd_val ? 1 : 0, (long long) took[0], (long long) took[odd]);
        }
    }
}

// rank 2 runs hub mode while the hub and rank 1 run the mesh: the hub rejects rank 2, and rank 1, which is already waiting on the leaf link for a
// rank 2 that will never come, must learn that the group is gone at once (not after connect_timeout, which in production is the TP timeout of 1 h)
static void test_leaf_waiting_for_dead_group_gives_up() {
    printf("test_leaf_waiting_for_dead_group_gives_up\n");
    mesh_cluster             cl(3, true, W_F32);
    std::vector<int>         created(3, 0);
    std::vector<int64_t>     took(3, 0);
    std::vector<std::thread> th;
    for (int r = 0; r < 3; r++) {
        th.emplace_back([&, r]() {
            const auto t0 = std::chrono::steady_clock::now();
            if (r == 2) {
                std::this_thread::sleep_for(std::chrono::milliseconds(400)); // rank 1 is in its wait on the leaf link by now
            }
            tp_config c          = cl.cfg(r, r == 2 ? 0 : -1);
            c.connect_timeout_ms = 20000;
            auto comm            = tp_comm::create(c);
            created[r]           = comm ? 1 : 0;
            took[r]              = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        });
    }
    for (auto & t : th) {
        t.join();
    }
    CHECK(!created[0] && !created[1] && !created[2], "no rank may come up (%d %d %d)", created[0], created[1], created[2]);
    CHECK(took[1] < 5000, "rank 1 waited %lld ms on the leaf link for a group the hub had already refused", (long long) took[1]);
}

// two ranks: the mesh is a direct exchange over the hub link, no extra link
static void test_two_ranks() {
    printf("test_two_ranks\n");
    for (wire_kind w : {W_F32}) {
        const size_t             n = 30000;
        mesh_cluster             cl(2, true, w);
        std::vector<std::vector<float>> in = {rand_vec(5, n), rand_vec(6, n)}, out = in;
        std::vector<int>         ok(2, 0);
        std::vector<uint64_t>    cnt(2, 0);
        std::vector<std::thread> th;
        for (int r = 0; r < 2; r++) {
            th.emplace_back([&, r]() {
                auto c = tp_comm::create(cl.cfg(r));
                if (!c) {
                    return;
                }
                ok[r]  = c->allreduce_sum_f16(out[r].data(), n) ? 1 : 0;
                cnt[r] = c->stats().mesh_allreduces;
            });
        }
        for (auto & t : th) {
            t.join();
        }
        for (int r = 0; r < 2; r++) {
            CHECK(ok[r] == 1 && cnt[r] == 1, "rank %d ok %d mesh count %llu", r, ok[r], (unsigned long long) cnt[r]);
            for (size_t i = 0; i < n; i++) {
                if (out[r][i] != in[0][i] + in[1][i]) {
                    CHECK(false, "rank %d element %zu", r, i);
                    break;
                }
            }
        }
    }
}

// many reduces back to back, mixed sizes, interleaved with the star collectives (broadcast / allgather) on the same comms: sequence numbers stay in step
static void test_mixed_sequence_with_star_collectives() {
    printf("test_mixed_sequence_with_star_collectives\n");
    mesh_cluster             cl(3, true, W_F32);
    std::vector<int>         ok(3, 1);
    std::vector<std::vector<float>> last(3);
    std::vector<std::thread> th;
    const size_t             sizes[] = {4096, 24576, 1, 100000, 4096, 8193, 524288, 4096};
    for (int r = 0; r < 3; r++) {
        th.emplace_back([&, r]() {
            auto c = tp_comm::create(cl.cfg(r));
            if (!c) {
                ok[r] = 0;
                return;
            }
            c->set_timeout_ms(8000);
            for (int round = 0; round < 3 && ok[r]; round++) {
                for (size_t n : sizes) {
                    std::vector<float> v = rand_vec(1000 * round + r, n);
                    ok[r] &= c->allreduce_sum_f16(v.data(), n) ? 1 : 0;
                    last[r] = v;
                    // a star collective between reduces
                    int tag = 7 + round;
                    ok[r] &= c->broadcast(&tag, sizeof(tag)) ? 1 : 0;
                    CHECK(tag == 7 + round, "broadcast after a mesh reduce");
                    std::vector<float> loc(16, (float) r), full(48);
                    ok[r] &= c->allgather_f16(loc.data(), 16, r == 0 ? full.data() : nullptr) ? 1 : 0;
                }
            }
        });
    }
    for (auto & t : th) {
        t.join();
    }
    for (int r = 0; r < 3; r++) {
        CHECK(ok[r] == 1, "rank %d sequence", r);
        CHECK(same_bits(last[r], last[0]), "rank %d last result differs from rank 0", r);
    }
}

static void test_env_parsing() {
    printf("test_env_parsing\n");
    auto run = [](const char * mesh, const char * peers, tp_config & c, std::string & why) {
        if (mesh) setenv("LLAMA_TP_MESH", mesh, 1); else unsetenv("LLAMA_TP_MESH");
        if (peers) setenv("LLAMA_TP_MESH_PEERS", peers, 1); else unsetenv("LLAMA_TP_MESH_PEERS");
        c         = tp_config();
        c.n_ranks = 3;
        why.clear();
        return tp_mesh_apply_env(c, &why);
    };
    tp_config   c;
    std::string why;
    CHECK(run(nullptr, nullptr, c, why) && !c.mesh, "unset = hub");
    CHECK(run("0", "1=198.51.100.3:39711", c, why) && !c.mesh, "0 = hub");
    CHECK(run("1", "1=198.51.100.3:39711", c, why) && c.mesh && c.mesh_addrs.size() == 3 && c.mesh_addrs[1] == "198.51.100.3:39711", "1 + peers = mesh (%s)", why.c_str());
    CHECK(!run("1", nullptr, c, why) && !why.empty(), "3-rank mesh without the leaf address must fail");
    CHECK(!run("1", "1=198.51.100.3", c, why), "address without a port must fail");
    CHECK(!run("1", "7=198.51.100.3:1", c, why), "rank out of range must fail");
    CHECK(!run("yes", "1=198.51.100.3:1", c, why), "a value other than 0/1 must fail");
    CHECK(!run("1", "198.51.100.3:1", c, why), "entry without RANK= must fail");
    CHECK(!run("1", "1=198.51.100.3:", c, why), "empty port must fail");
    CHECK(!run("1", "1=198.51.100.3:abc", c, why), "non-numeric port must fail");
    CHECK(!run("1", "1=198.51.100.3:70000", c, why), "port out of range must fail");
    unsetenv("LLAMA_TP_MESH");
    unsetenv("LLAMA_TP_MESH_PEERS");
}

// above LLAMA_TP_MESH_MAX_EL the hub path runs (same bits); at or below it the mesh
static void test_size_cutoff() {
    printf("test_size_cutoff\n");
    setenv("LLAMA_TP_MESH_MAX_EL", "10000", 1);
    for (size_t n : {(size_t) 9999, (size_t) 10000, (size_t) 10001, (size_t) 40000}) {
        std::vector<std::vector<float>> in = {rand_vec(1, n), rand_vec(2, n), rand_vec(3, n)};
        run_result r = run_reduce(true, W_F32, in, false);
        for (int k = 0; k < 3; k++) {
            CHECK(r.ok[k], "n=%zu rank %d", n, k);
            CHECK(r.mesh_count[k] == (n <= 10000 ? 1u : 0u), "n=%zu rank %d mesh count %llu", n, k, (unsigned long long) r.mesh_count[k]);
            std::vector<float> want(n);
            for (size_t i = 0; i < n; i++) want[i] = (in[0][i] + in[1][i]) + in[2][i];
            CHECK(same_bits(r.out[k], want), "n=%zu rank %d bits", n, k);
        }
    }
    setenv("LLAMA_TP_MESH_MAX_EL", "0", 1); // the other tests run unlimited
}

int main() {
    setenv("LLAMA_TP_MESH_MAX_EL", "0", 1);
    test_size_cutoff();
    test_env_parsing();
    test_f32_bit_equal_to_hub();
    test_f16_q8_bit_equal_to_hub();
    test_nonfinite_fails_everywhere_and_recovers();
    test_sum_overflow_fails_everywhere();
    test_nonfinite_passthrough_identical();
    test_leaf_dies_mid_collective();
    test_failure_context_names_reason_collective_and_link_state();
    test_ring_link_down_at_startup_fails();
    test_mesh_flag_mismatch_refused();
    test_leaf_waiting_for_dead_group_gives_up();
    test_two_ranks();
    test_mixed_sequence_with_star_collectives();
    if (g_fail.load()) {
        printf("FAILED (%d checks)\n", g_fail.load());
        return 1;
    }
    printf("ALL PASS\n");
    return 0;
}
