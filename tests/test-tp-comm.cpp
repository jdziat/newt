// Tests for the tensor-parallel communicator (src/llama-tp.*).
// All ranks run as threads of this process on loopback; the hub's listening
// socket is bound to an ephemeral port up front (tp_listen) and shared in-process,
// so there are no fixed ports and parallel ctest runs cannot collide.

#include "llama-tp.h"
#include "ggml.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <thread>
#include <unistd.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

static std::atomic<int> g_fail{0};

#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            fprintf(stderr, "  CHECK FAILED %s:%d: %s ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, " " __VA_ARGS__);                          \
            fprintf(stderr, "\n");                                    \
            g_fail++;                                                 \
        }                                                             \
    } while (0)

struct cluster {
    int      n;
    int      hub_fd;
    uint16_t port;
    bool     wire_f32 = false;
    explicit cluster(int n_) : n(n_) {
        hub_fd = tp_listen(0, &port);
        if (hub_fd < 0) {
            fprintf(stderr, "tp_listen failed\n");
            exit(2);
        }
    }
    tp_config cfg(int rank, const std::string & hash = "h1") const {
        tp_config c;
        c.rank               = rank;
        c.n_ranks            = n;
        c.proto_version      = 2;
        c.build_hash         = hash;
        c.wire_f32           = wire_f32; // the protocol tests below speak F16 frames; the F32 default has its own tests
        c.connect_timeout_ms = 10000;
        if (rank == 0) {
            c.listen_fd = hub_fd;
        } else {
            c.peers = {"127.0.0.1:" + std::to_string(port)};
        }
        return c;
    }
};

// Runs fn(rank, comm) for every rank concurrently. Returns false if any create failed.
static bool run_ranks(int n, const std::function<void(int, tp_comm &)> & fn) {
    cluster                  cl(n);
    std::vector<std::thread> th;
    std::vector<int>         created(n, 0);
    for (int r = 0; r < n; r++) {
        th.emplace_back([&, r]() {
            auto c = tp_comm::create(cl.cfg(r));
            if (!c) {
                return;
            }
            created[r] = 1;
            fn(r, *c);
        });
    }
    for (auto & t : th) {
        t.join();
    }
    for (int r = 0; r < n; r++) {
        if (!created[r]) {
            return false;
        }
    }
    return true;
}

static std::vector<float> rand_vec(int seed, size_t n) {
    std::mt19937                          g(seed);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    std::vector<float>                    v(n);
    for (auto & x : v) {
        x = d(g);
    }
    return v;
}

// Relative to the sum of |inputs| (the conditioning of the sum): a sum near zero
// from large terms legitimately carries error proportional to the terms.
static bool close_f16_sum(const std::vector<float> & got, const std::vector<std::vector<float>> & in, size_t n) {
    for (size_t i = 0; i < n; i++) {
        double ref = 0, mag = 0;
        for (auto & v : in) {
            ref += v[i];
            mag += std::fabs(v[i]);
        }
        if (std::fabs(got[i] - ref) > 2e-3 * mag + 1e-6) {
            fprintf(stderr, "  mismatch at %zu: got %g ref %g\n", i, got[i], ref);
            return false;
        }
    }
    return true;
}

static void test_allreduce_matches_reference() {
    printf("test_allreduce_matches_reference\n");
    const size_t                    n = 4096;
    std::vector<std::vector<float>> in;
    for (int r = 0; r < 3; r++) {
        in.push_back(rand_vec(100 + r, n));
    }
    std::vector<std::vector<float>> out(3);
    bool ok = run_ranks(3, [&](int r, tp_comm & c) {
        out[r] = in[r];
        CHECK(c.allreduce_sum_f16(out[r].data(), n));
    });
    CHECK(ok);
    for (int r = 0; r < 3; r++) {
        CHECK(close_f16_sum(out[r], in, n), "rank %d", r);
    }
}

static void test_all_ranks_bit_identical() {
    printf("test_all_ranks_bit_identical\n");
    const size_t                    n = 5000;
    std::vector<std::vector<float>> out(3);
    bool ok = run_ranks(3, [&](int r, tp_comm & c) {
        out[r] = rand_vec(7 + r, n);
        for (int it = 0; it < 5; it++) {
            CHECK(c.allreduce_sum_f16(out[r].data(), n));
            for (auto & x : out[r]) {
                x *= 0.37f; // feed the result back: any divergence would amplify
            }
        }
        CHECK(c.allreduce_sum_f16(out[r].data(), n));
    });
    CHECK(ok);
    CHECK(memcmp(out[0].data(), out[1].data(), n * 4) == 0, "rank0 vs rank1");
    CHECK(memcmp(out[0].data(), out[2].data(), n * 4) == 0, "rank0 vs rank2");
    // and the result must be exactly representable in half (rank 0 rounded too)
    bool all_half = true;
    for (size_t i = 0; i < n; i++) {
        all_half &= ggml_fp16_to_fp32(ggml_fp32_to_fp16(out[0][i])) == out[0][i];
    }
    CHECK(all_half, "result is half-representable");
}

static void test_allgather_vocab_slices() {
    printf("test_allgather_vocab_slices\n");
    // uneven slices of a "vocab" like the lm-head shards
    const size_t sizes[3] = {1000, 777, 1223};
    std::vector<float> full(3000, -999.f);
    size_t             total = 0;
    std::vector<std::vector<float>> in(3);
    for (int r = 0; r < 3; r++) {
        in[r] = rand_vec(50 + r, sizes[r]);
    }
    bool ok = run_ranks(3, [&](int r, tp_comm & c) {
        bool g = c.allgather_f16(in[r].data(), sizes[r], full.data(), full.size(), &total);
        CHECK(g, "rank %d", r);
    });
    CHECK(ok);
    CHECK(total == 3000, "total %zu", total);
    size_t off = 0;
    for (int r = 0; r < 3; r++) {
        for (size_t i = 0; i < sizes[r]; i++) {
            float want = ggml_fp16_to_fp32(ggml_fp32_to_fp16(in[r][i]));
            if (full[off + i] != want) {
                CHECK(false, "slice %d elt %zu", r, i);
                break;
            }
        }
        off += sizes[r];
    }
    // equal-size 3-arg form
    std::vector<float> full2(3 * 64);
    ok = run_ranks(3, [&](int r, tp_comm & c) {
        auto v = rand_vec(9 + r, 64);
        CHECK(c.allgather_f16(v.data(), 64, r == 0 ? full2.data() : nullptr));
    });
    CHECK(ok);
    // capacity overflow must fail, not write out of bounds
    std::vector<float> small(10);
    ok = run_ranks(3, [&](int r, tp_comm & c) {
        c.set_timeout_ms(1000);
        auto v = rand_vec(9 + r, 64);
        size_t t = 0;
        bool   g = c.allgather_f16(v.data(), 64, small.data(), small.size(), &t);
        if (r == 0) {
            CHECK(!g, "overflow must fail");
        }
    });
    CHECK(ok);
}

static void test_broadcast() {
    printf("test_broadcast\n");
    std::vector<std::vector<unsigned char>> bufs(3, std::vector<unsigned char>(100000, 0));
    for (size_t i = 0; i < bufs[0].size(); i++) {
        bufs[0][i] = (unsigned char) (i * 31 + 7);
    }
    bool ok = run_ranks(3, [&](int r, tp_comm & c) {
        CHECK(c.broadcast(bufs[r].data(), bufs[r].size()));
        // p2p both ways
        if (r == 0) {
            int v = 1234;
            CHECK(c.send_to(2, &v, sizeof(v)));
            int back = 0;
            CHECK(c.recv_from(1, &back, sizeof(back)));
            CHECK(back == 4321);
        } else if (r == 1) {
            int v = 4321;
            CHECK(c.send_to(0, &v, sizeof(v)));
        } else {
            int v = 0;
            CHECK(c.recv_from(0, &v, sizeof(v)));
            CHECK(v == 1234);
        }
    });
    CHECK(ok);
    CHECK(bufs[1] == bufs[0] && bufs[2] == bufs[0], "broadcast payload");
}

using sclk = std::chrono::steady_clock;
static double since(sclk::time_point t0) { return std::chrono::duration<double>(sclk::now() - t0).count(); }

// raw client socket to the hub, for protocol-level misbehaviour
static int raw_connect(uint16_t port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family      = AF_INET;
    a.sin_port        = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (sockaddr *) &a, sizeof(a)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

// Rank 2 is a real comm that takes part in the protocol up to a point, then misbehaves.
// mode 0: sends its partial (a real allreduce frame) then closes before the result arrives
// mode 1: stays alive and silent (no EOF) until the others have given up
static void drop_scenario(int mode, int timeout_ms, double * dt_out, std::vector<int> & res) {
    cluster                  cl(3);
    std::atomic<int>         others_done{0};
    std::vector<std::thread> th;
    auto t0 = sclk::now();
    for (int r = 0; r < 3; r++) {
        th.emplace_back([&, r]() {
            auto c = tp_comm::create(cl.cfg(r));
            CHECK(c != nullptr);
            if (!c) {
                return;
            }
            c->set_timeout_ms(timeout_ms);
            std::vector<float> v = rand_vec(r, 4096);
            if (r == 2) {
                if (mode == 0) {
                    // vanishes right after setup (EOF path); the mid-reduce case is test_leaf_vanishes_after_partial
                } else {
                    while (others_done.load() < 2 && since(t0) < 5.0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    }
                }
                return;
            }
            res[r] = c->allreduce_sum_f16(v.data(), v.size()) ? 1 : 0;
            CHECK(!c->allreduce_sum_f16(v.data(), v.size()), "comm must stay broken");
            others_done++;
        });
    }
    for (auto & t : th) {
        t.join();
    }
    *dt_out = since(t0);
}

static void test_peer_drop_fails_loudly() {
    printf("test_peer_drop_fails_loudly\n");
    // rank 2 closes right after setup, before the reduce
    std::vector<int> res(3, -1);
    double           dt = 0;
    drop_scenario(0, 2000, &dt, res);
    CHECK(res[0] == 0 && res[1] == 0, "survivors must return false (%d %d)", res[0], res[1]);
    CHECK(dt < 2.0, "took %.2f s", dt);
}

static void test_leaf_vanishes_after_partial() {
    printf("test_leaf_vanishes_after_partial\n");
    // Rank 2 uses a raw socket speaking the wire format: valid HELLO, then an
    // ALLREDUCE frame header, then dies half way through the payload (a drop after a full
    // partial would legitimately succeed: the hub already has everything).
    cluster                  cl(3);
    std::vector<int>         res(3, -1);
    auto                     t0 = sclk::now();
    std::vector<std::thread> th;
    for (int r = 0; r < 2; r++) {
        th.emplace_back([&, r]() {
            auto c = tp_comm::create(cl.cfg(r));
            CHECK(c != nullptr);
            if (!c) {
                return;
            }
            c->set_timeout_ms(2000);
            std::vector<float> v = rand_vec(r, 4096);
            res[r]               = c->allreduce_sum_f16(v.data(), v.size()) ? 1 : 0;
        });
    }
    th.emplace_back([&]() {
        int fd = raw_connect(cl.port);
        CHECK(fd >= 0);
        if (fd < 0) {
            return;
        }
        uint32_t     hash_len = 2;
        uint32_t     h[4 + 5]  = {0x31504d54u, 1, 0, 20 + hash_len, 2, 2, 3, 0 /* wire f16 */, hash_len};
        char         buf[sizeof(h) + 2];
        memcpy(buf, h, sizeof(h));
        memcpy(buf + sizeof(h), "h1", 2);
        send(fd, buf, sizeof(buf), 0);
        // read the ACK (16 hdr + 4 status)
        char ack[20];
        size_t got = 0;
        while (got < sizeof(ack)) {
            ssize_t r = recv(fd, ack + got, sizeof(ack) - got, 0);
            if (r <= 0) {
                break;
            }
            got += (size_t) r;
        }
        // partial: ALLREDUCE frame seq 1, 8192 bytes of zeros (half 0)
        std::vector<char> part(16 + 8192, 0);
        uint32_t          ph[4] = {0x31504d54u, 3, 1, 8192};
        memcpy(part.data(), ph, 16);
        send(fd, part.data(), 16 + 4096, 0); // header + HALF the payload: dies mid-frame
        usleep(20000);
        close(fd);
    });
    for (auto & t : th) {
        t.join();
    }
    double dt = since(t0);
    CHECK(res[0] == 0 && res[1] == 0, "survivors must fail (%d %d)", res[0], res[1]);
    CHECK(dt < 2.0, "took %.2f s", dt);
}

static void test_silent_peer_times_out() {
    printf("test_silent_peer_times_out\n");
    std::vector<int> res(3, -1);
    double           dt = 0;
    drop_scenario(1, 300, &dt, res);
    CHECK(res[0] == 0 && res[1] == 0, "survivors must return false (%d %d)", res[0], res[1]);
    CHECK(dt > 0.25 && dt < 1.5, "stall bound: took %.3f s (want 0.25..1.5)", dt);
}

static void test_hub_dies_mid_reduce() {
    printf("test_hub_dies_mid_reduce\n");
    std::vector<int> res(3, -1);
    auto             t0 = sclk::now();
    bool ok = run_ranks(3, [&](int r, tp_comm & c) {
        c.set_timeout_ms(2000);
        std::vector<float> v = rand_vec(r, 4096);
        if (r == 0) {
            // hub takes one leaf's frame via p2p-less path: just vanish after create
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            return;
        }
        res[r] = c.allreduce_sum_f16(v.data(), v.size()) ? 1 : 0;
    });
    CHECK(ok);
    CHECK(res[1] == 0 && res[2] == 0, "leaves must fail (%d %d)", res[1], res[2]);
    CHECK(since(t0) < 2.0, "took %.2f s", since(t0));
}

// ---- F16 overflow / non-finite -------------------------------------------

// every rank contributes `fill`, except mutate(rank, vec) can change it. Returns per-rank result.
static void overflow_case(const std::function<void(int, std::vector<float> &)> & mutate, std::vector<int> & res,
                          std::vector<std::string> & errs, std::vector<std::vector<float>> * out = nullptr) {
    res.assign(3, -1);
    errs.assign(3, "");
    if (out) {
        out->assign(3, {});
    }
    auto t0 = sclk::now();
    bool ok = run_ranks(3, [&](int r, tp_comm & c) {
        c.set_timeout_ms(2000);
        std::vector<float> v(4096, 0.5f);
        mutate(r, v);
        res[r]  = c.allreduce_sum_f16(v.data(), v.size()) ? 1 : 0;
        errs[r] = c.last_error();
        if (out) {
            (*out)[r] = v;
        }
    });
    CHECK(ok);
    CHECK(since(t0) < 1.5, "must not hang/timeout: %.2f s", since(t0));
}

static void test_f16_overflow_fails_everywhere() {
    printf("test_f16_overflow_fails_everywhere\n");
    std::vector<int>         res;
    std::vector<std::string> errs;
    for (int bad = 0; bad < 3; bad++) { // the offending rank may be the hub or either leaf
        overflow_case([&](int r, std::vector<float> & v) { if (r == bad) v[123] = 7e4f; }, res, errs);
        for (int r = 0; r < 3; r++) {
            CHECK(res[r] == 0, "bad=%d rank %d must fail", bad, r);
            CHECK(!errs[r].empty(), "rank %d needs an error text", r);
        }
        CHECK(errs[bad].find("123") != std::string::npos && errs[bad].find("rank " + std::to_string(bad)) != std::string::npos,
              "offender message must name rank and index: '%s'", errs[bad].c_str());
    }
    // partials are fine (4e4 < 65504) but their sum 8e4 overflows
    overflow_case([&](int r, std::vector<float> & v) { if (r < 2) v[7] = 4e4f; }, res, errs);
    for (int r = 0; r < 3; r++) {
        CHECK(res[r] == 0, "sum overflow: rank %d must fail", r);
        CHECK(!errs[r].empty(), "rank %d error text", r);
    }
    CHECK(errs[0].find("7") != std::string::npos, "hub names the element: '%s'", errs[0].c_str());
    // -inf + inf style: +7e4 and -7e4 partials are each non-finite on the wire
    overflow_case([&](int r, std::vector<float> & v) { if (r == 1) v[0] = 7e4f; if (r == 2) v[0] = -7e4f; }, res, errs);
    for (int r = 0; r < 3; r++) {
        CHECK(res[r] == 0, "inf partials: rank %d must fail", r);
    }
}

static void test_large_finite_values_ok() {
    printf("test_large_finite_values_ok\n");
    std::vector<int>                 res;
    std::vector<std::string>         errs;
    std::vector<std::vector<float>>  out;
    overflow_case([&](int r, std::vector<float> & v) { v[5] = r == 0 ? 3.0e4f : (r == 1 ? 2.0e4f : 1.0e4f); v[6] = -6.0e4f; if (r) v[6] = 0; }, res, errs, &out);
    for (int r = 0; r < 3; r++) {
        CHECK(res[r] == 1, "rank %d must succeed: %s", r, errs[r].c_str());
    }
    CHECK(std::fabs(out[0][5] - 6.0e4f) <= 6.0e4f * 1e-3f, "sum %g", out[0][5]);
    CHECK(out[0] == out[1] && out[0] == out[2]);
}

static void test_nan_input_fails() {
    printf("test_nan_input_fails\n");
    std::vector<int>         res;
    std::vector<std::string> errs;
    overflow_case([&](int r, std::vector<float> & v) { if (r == 2) v[99] = std::nanf(""); }, res, errs);
    for (int r = 0; r < 3; r++) {
        CHECK(res[r] == 0, "rank %d must fail on NaN", r);
    }
    CHECK(errs[2].find("99") != std::string::npos, "'%s'", errs[2].c_str());
}

// ---- hub setup robustness ---------------------------------------------------

static void test_stray_connection_ignored() {
    printf("test_stray_connection_ignored\n");
    cluster cl(2);
    std::unique_ptr<tp_comm> hub, leaf;
    auto                     t0 = sclk::now();
    std::thread              stray([&]() {
        int fd = raw_connect(cl.port); // connects and sends garbage, then stays open
        if (fd >= 0) {
            const char junk[32] = "GET / HTTP/1.0\r\n\r\n";
            send(fd, junk, sizeof(junk), 0);
            usleep(1500000);
            close(fd);
        }
    });
    std::thread a([&]() { hub = tp_comm::create(cl.cfg(0)); });
    std::thread b([&]() {
        usleep(100000);
        leaf = tp_comm::create(cl.cfg(1));
    });
    a.join();
    b.join();
    stray.join();
    CHECK(hub && leaf, "garbage connection must not abort setup");
    CHECK(since(t0) < 5.0, "took %.2f", since(t0));
    if (hub && leaf) {
        std::vector<float> x(8, 1.f), y(8, 2.f);
        std::thread        t([&]() { CHECK(leaf->allreduce_sum_f16(y.data(), 8)); });
        CHECK(hub->allreduce_sum_f16(x.data(), 8));
        t.join();
        CHECK(x[0] == 3.f);
    }
    // a silent connection (never sends HELLO) must not stall setup either
    cluster cl2(2);
    std::unique_ptr<tp_comm> hub2, leaf2;
    auto                     t1 = sclk::now();
    int                      sfd = raw_connect(cl2.port);
    std::thread              a2([&]() { hub2 = tp_comm::create(cl2.cfg(0)); });
    std::thread              b2([&]() { usleep(100000); leaf2 = tp_comm::create(cl2.cfg(1)); });
    a2.join();
    b2.join();
    if (sfd >= 0) {
        close(sfd);
    }
    CHECK(hub2 && leaf2, "silent connection must not abort setup");
    CHECK(since(t1) < 5.0, "silent stray stalled setup: %.2f", since(t1));
}

static void test_bad_magic_rejected() {
    printf("test_bad_magic_rejected\n");
    cluster cl(2);
    std::unique_ptr<tp_comm> hub;
    std::thread              a([&]() {
        tp_config c = cl.cfg(0);
        c.connect_timeout_ms = 700;
        hub = tp_comm::create(c); // no valid leaf ever arrives: must fail by its deadline, not hang
    });
    int fd = raw_connect(cl.port);
    uint32_t bad[4] = {0xdeadbeef, 1, 0, 0};
    send(fd, bad, sizeof(bad), 0);
    a.join();
    close(fd);
    CHECK(!hub, "hub must not come up from a bad-magic peer");
}

static void test_duplicate_rank_rejected() {
    printf("test_duplicate_rank_rejected\n");
    cluster cl(3);
    std::unique_ptr<tp_comm> hub, l1a, l1b;
    std::thread              a([&]() {
        tp_config c = cl.cfg(0);
        c.connect_timeout_ms = 1500;
        hub = tp_comm::create(c);
    });
    std::thread b([&]() { tp_config c = cl.cfg(1); c.connect_timeout_ms = 1500; l1a = tp_comm::create(c); });
    std::thread d([&]() { usleep(200000); tp_config c = cl.cfg(1); c.connect_timeout_ms = 1500; l1b = tp_comm::create(c); });
    a.join();
    b.join();
    d.join();
    CHECK(!hub, "hub must not complete with two rank-1 leaves and no rank 2");
    CHECK(!l1b, "duplicate rank must be refused");
}

static void test_handshake_rejects_hash_mismatch() {
    printf("test_handshake_rejects_hash_mismatch\n");
    cluster                  cl(2);
    std::unique_ptr<tp_comm> hub, leaf;
    std::thread              a([&]() { hub = tp_comm::create(cl.cfg(0, "build-A")); });
    std::thread              b([&]() { leaf = tp_comm::create(cl.cfg(1, "build-B")); });
    a.join();
    b.join();
    CHECK(!hub && !leaf, "both sides must refuse a build-hash mismatch");

    cluster cl2(2);
    std::unique_ptr<tp_comm> hub2, leaf2;
    std::thread a2([&]() { hub2 = tp_comm::create(cl2.cfg(0)); });
    std::thread b2([&]() {
        tp_config c = cl2.cfg(1);
        c.proto_version = 1;
        leaf2 = tp_comm::create(c);
    });
    a2.join();
    b2.join();
    CHECK(!hub2 && !leaf2, "protocol mismatch must be refused");
}

static void test_handshake_rejects_wire_mismatch() {
    printf("test_handshake_rejects_wire_mismatch\n");
    // capture stderr: the refusal must name both modes
    fflush(stderr);
    int saved = dup(2);
    FILE * tmp = tmpfile();
    dup2(fileno(tmp), 2);
    cluster                  cl(2);
    std::unique_ptr<tp_comm> hub, leaf;
    std::thread              a([&]() { tp_config c = cl.cfg(0); c.wire_f32 = true; hub = tp_comm::create(c); });
    std::thread              b([&]() { tp_config c = cl.cfg(1); c.wire_f32 = false; leaf = tp_comm::create(c); });
    a.join();
    b.join();
    fflush(stderr);
    dup2(saved, 2);
    close(saved);
    rewind(tmp);
    std::string log;
    char        buf[512];
    size_t      got;
    while ((got = fread(buf, 1, sizeof(buf), tmp)) > 0) {
        log.append(buf, got);
    }
    fclose(tmp);
    CHECK(!hub && !leaf, "both sides must refuse a wire-mode mismatch");
    CHECK(log.find("wire mode mismatch: hub f32, leaf rank 1 f16") != std::string::npos, "message must name both modes: %s", log.c_str());
}

static void test_f32_wire_is_the_default() {
    printf("test_f32_wire_is_the_default\n");
    tp_config d;
    CHECK(d.wire_f32, "tp_config defaults to the F32 wire (R9)");
    cluster cl(3);
    cl.wire_f32 = true;
    std::vector<std::vector<float>> in(3), out(3);
    std::vector<int> ok(3, 0);
    std::vector<std::thread> th;
    for (int r = 0; r < 3; r++) {
        in[r] = rand_vec(r, 5000);
        for (auto & x : in[r]) x *= 70000.f; // beyond the F16 range: only the F32 wire can carry it
        out[r] = in[r];
        th.emplace_back([&, r]() {
            auto c = tp_comm::create(cl.cfg(r));
            CHECK(c && c->wire_f32());
            if (!c) return;
            ok[r] = c->allreduce_sum_f16(out[r].data(), out[r].size()) ? 1 : 0;
        });
    }
    for (auto & t : th) t.join();
    for (int r = 0; r < 3; r++) CHECK(ok[r] == 1);
    for (size_t i = 0; i < 5000; i++) {
        const float want = (in[0][i] + in[1][i]) + in[2][i]; // rank order, F32 accumulation: exact
        for (int r = 0; r < 3; r++) CHECK(out[r][i] == want, "element %zu rank %d: %g vs %g", i, r, out[r][i], want);
    }
}

static void test_abort_unblocks_peers_fast() {
    printf("test_abort_unblocks_peers_fast\n");
    cluster cl(3);
    cl.wire_f32 = true;
    std::vector<int> res(3, -1);
    std::vector<double> ms(3, 0);
    std::vector<std::thread> th;
    for (int r = 0; r < 3; r++) {
        th.emplace_back([&, r]() {
            auto c = tp_comm::create(cl.cfg(r));
            CHECK(c != nullptr);
            if (!c) return;
            c->set_timeout_ms(5000);
            if (r == 1) {
                usleep(50000);
                c->abort("local failure");
                res[r] = c->ok() ? 1 : 0;
                return;
            }
            auto t0 = sclk::now();
            std::vector<float> v = rand_vec(r, 4096);
            res[r] = c->allreduce_sum_f16(v.data(), v.size()) ? 1 : 0;
            ms[r]  = std::chrono::duration<double, std::milli>(sclk::now() - t0).count();
        });
    }
    for (auto & t : th) t.join();
    CHECK(res[0] == 0 && res[1] == 0 && res[2] == 0);
    CHECK(ms[0] < 1000 && ms[2] < 1000, "peers must fail at the abort (~50 ms), not at the 5 s timeout: %.0f / %.0f ms", ms[0], ms[2]);
}

static void test_wrong_op_detected() {
    printf("test_wrong_op_detected\n");
    std::vector<int> res(2, -1);
    std::string      hub_err;
    bool ok = run_ranks(2, [&](int r, tp_comm & c) {
        c.set_timeout_ms(1000);
        std::vector<float> v(64, 1.f);
        if (r == 0) {
            res[0] = c.allreduce_sum_f16(v.data(), v.size()) ? 1 : 0;
            hub_err = c.last_error();
        } else {
            // desynced: the leaf sends a P2P frame where the hub expects ALLREDUCE
            c.send_to(0, v.data(), 64 * 4);
            res[1] = 0;
        }
    });
    CHECK(ok);
    CHECK(res[0] == 0, "hub must reject the wrong op");
    CHECK(!hub_err.empty() && hub_err.find("wrong op") != std::string::npos, "reason: '%s'", hub_err.c_str());
}

static void test_odd_sizes() {
    printf("test_odd_sizes\n");
    for (size_t n : {(size_t) 1, (size_t) 7, (size_t) 4096, (size_t) 16384}) {
        std::vector<std::vector<float>> in, out(3);
        for (int r = 0; r < 3; r++) {
            in.push_back(rand_vec(1000 + (int) n + r, n));
        }
        bool ok = run_ranks(3, [&](int r, tp_comm & c) {
            out[r] = in[r];
            CHECK(c.allreduce_sum_f16(out[r].data(), n), "n=%zu", n);
        });
        CHECK(ok);
        for (int r = 0; r < 3; r++) {
            CHECK(close_f16_sum(out[r], in, n), "n=%zu rank %d", n, r);
        }
        CHECK(out[0] == out[1] && out[0] == out[2], "n=%zu identical", n);
    }
}

// ---- 8-bit prefill wire ------------------------------------------------------------------------------------------------

// Runs fn(rank, comm) for 3 ranks with the given wire flags on every rank.
static bool run_ranks_wire(int n, bool f32, bool q8, const std::function<void(int, tp_comm &)> & fn) {
    cluster cl(n);
    cl.wire_f32 = f32;
    std::vector<std::thread> th;
    std::vector<int>         created(n, 0);
    for (int r = 0; r < n; r++) {
        th.emplace_back([&, r]() {
            tp_config c = cl.cfg(r);
            c.wire_q8 = q8;
            auto cm = tp_comm::create(c);
            if (!cm) {
                return;
            }
            created[r] = 1;
            fn(r, *cm);
        });
    }
    for (auto & t : th) {
        t.join();
    }
    for (int r = 0; r < n; r++) {
        if (!created[r]) {
            return false;
        }
    }
    return true;
}

// Heavy-tailed activations like a real hidden state: mostly small, a few outliers per row.
static std::vector<float> act_vec(int seed, size_t n) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.f, 1.f);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; i++) {
        v[i] = d(g) * (g() % 97 == 0 ? 30.f : 1.f);
    }
    return v;
}

static void test_q8_allreduce_vs_f32_reference() {
    printf("test_q8_allreduce_vs_f32_reference\n");
    // 3-rank loopback: the q8 wire against the exact F32 sum. Sizes: a block multiple, a tail (n % 32 != 0), one chunk boundary
    // (> 128K elements) and a tiny one. Error bound: per leaf element <= amax_block / 254 * 1.001 (the quantiser), plus the F16 rounding of
    // the returned sum (2^-11 relative); the check is on the vector norm (the brief's ~1e-2) AND per element on the block bound.
    for (size_t n : {(size_t) 1, (size_t) 33, (size_t) 512 * 64, (size_t) 131072 + 40, (size_t) 300000}) {
        std::vector<std::vector<float>> in, out(3);
        for (int r = 0; r < 3; r++) {
            in.push_back(act_vec(500 + r + (int) n, n));
        }
        bool ok = run_ranks_wire(3, false, true, [&](int r, tp_comm & c) {
            out[r] = in[r];
            CHECK(c.allreduce_sum_bulk(out[r].data(), n), "n=%zu", n);
        });
        CHECK(ok);
        CHECK(out[0] == out[1] && out[0] == out[2], "n=%zu: every rank must hold the identical sum", n);
        double err2 = 0, ref2 = 0;
        size_t viol = 0;
        for (size_t i = 0; i < n; i++) {
            double ref = (double) in[0][i] + in[1][i] + in[2][i];
            // per-element bound: the leaves' block maxima / 254 each (ranks 1 and 2 only: the hub's own partial is exact), + F16 round of the sum
            double bound = 0;
            for (int r = 1; r < 3; r++) {
                size_t b0 = i / 32 * 32;
                float amax = 0;
                for (size_t j = b0; j < std::min(n, b0 + 32); j++) amax = std::max(amax, std::fabs(in[r][j]));
                bound += amax / 254.0 * 1.002;
            }
            bound += std::fabs(ref) * 0.001 + 1e-6; // F16 rounding of the returned sum (2^-11) with slack
            if (std::fabs(out[0][i] - ref) > bound) viol++;
            err2 += (out[0][i] - ref) * (out[0][i] - ref);
            ref2 += ref * ref;
        }
        const double rel = std::sqrt(err2 / ref2);
        printf("  n=%zu relative L2 error %.3e, element-bound violations %zu\n", n, rel, viol);
        CHECK(viol == 0, "n=%zu", n);
        CHECK(rel < 1e-2, "n=%zu relative error %g", n, rel);
    }
}

static void test_q8_decode_wire_unchanged() {
    printf("test_q8_decode_wire_unchanged\n");
    // allreduce_sum_f16 on a q8 group is the base wire, bit for bit (decode and the MTP verify never see the 8-bit wire)
    const size_t n = 4096;
    std::vector<std::vector<float>> in, a(3), b(3);
    for (int r = 0; r < 3; r++) in.push_back(act_vec(900 + r, n));
    CHECK(run_ranks_wire(3, false, true, [&](int r, tp_comm & c) { a[r] = in[r]; CHECK(c.allreduce_sum_f16(a[r].data(), n)); }));
    CHECK(run_ranks_wire(3, false, false, [&](int r, tp_comm & c) { b[r] = in[r]; CHECK(c.allreduce_sum_f16(b[r].data(), n)); }));
    CHECK(a[0] == b[0] && a[1] == b[1] && a[2] == b[2], "base wire must not depend on wire_q8");
    // and without wire_q8 the bulk call is the plain one
    std::vector<std::vector<float>> c2(3);
    CHECK(run_ranks_wire(3, false, false, [&](int r, tp_comm & c) { c2[r] = in[r]; CHECK(c.allreduce_sum_bulk(c2[r].data(), n)); }));
    CHECK(c2[0] == b[0], "bulk without q8 equals the F16 wire");
}

static void test_q8_overflow_fails_everywhere() {
    printf("test_q8_overflow_fails_everywhere\n");
    // a leaf partial past the 8-bit scale range (|x| / 127 > 65504) and a NaN: both fail every rank loudly (no silent clamp)
    for (int kind = 0; kind < 3; kind++) {
        const size_t n = 1024;
        std::atomic<int> failed{0}, loud{0};
        CHECK(run_ranks_wire(3, false, true, [&](int r, tp_comm & c) {
            std::vector<float> v = act_vec(77 + r, n);
            if (r == 2) v[100] = kind == 0 ? 1e9f : (kind == 1 ? std::nanf("") : INFINITY);
            if (!c.allreduce_sum_bulk(v.data(), n)) {
                failed++;
                loud += !c.last_error().empty(); // the failure is reported, not a bare false
            }
        }), "kind %d: bring-up", kind);
        // only rank 2's input is bad: the hub's failure must reach the other two ranks (a collective that fails on one rank only hangs the group)
        CHECK(failed.load() == 3, "kind %d: %d of 3 ranks failed", kind, failed.load());
        CHECK(loud.load() == 3, "kind %d: %d of 3 failures carried an error message", kind, loud.load());
    }
}

static void test_q8_handshake_mismatch_refused() {
    printf("test_q8_handshake_mismatch_refused\n");
    fflush(stderr);
    int saved = dup(2);
    FILE * tmp = tmpfile();
    dup2(fileno(tmp), 2);
    cluster                  cl(2);
    std::unique_ptr<tp_comm> hub, leaf;
    std::thread              a([&]() { tp_config c = cl.cfg(0); c.wire_q8 = true; hub = tp_comm::create(c); });
    std::thread              b([&]() { tp_config c = cl.cfg(1); c.wire_q8 = false; leaf = tp_comm::create(c); });
    a.join();
    b.join();
    fflush(stderr);
    dup2(saved, 2);
    close(saved);
    rewind(tmp);
    std::string log;
    char        buf[512];
    size_t      got;
    while ((got = fread(buf, 1, sizeof(buf), tmp)) > 0) log.append(buf, got);
    fclose(tmp);
    CHECK(!hub && !leaf, "a q8 hub must refuse a non-q8 leaf");
    CHECK(log.find("wire mode mismatch: hub f16+q8 prefill, leaf rank 1 f16") != std::string::npos, "message: %s", log.c_str());
}

// Task 18A: the hub streams the reduced chunks of an F32 all-reduce back to the leaves while it is still receiving the later chunks
// (the old hub sent nothing until the whole sum was ready). Same sums, same order: bit-identical to (r0 + r1) + r2 for every size,
// including sizes that are not a multiple of the chunk. A non-finite sum found in a LATE chunk (after earlier chunks went out)
// still fails every rank.
static void test_f32_hub_streams_chunks() {
    printf("test_f32_hub_streams_chunks\n");
    for (size_t n : {(size_t) 4096, (size_t) 8192, (size_t) 24576, (size_t) 33333, (size_t) 98304, (size_t) 200001}) {
        cluster cl(3);
        cl.wire_f32 = true;
        std::vector<std::vector<float>> in(3), out(3);
        std::vector<int>      ok(3, 0);
        std::vector<uint64_t> streamed(3, 0);
        std::vector<std::thread> th;
        for (int r = 0; r < 3; r++) {
            in[r]  = rand_vec(40 + r, n);
            out[r] = in[r];
            th.emplace_back([&, r]() {
                auto c = tp_comm::create(cl.cfg(r));
                CHECK(c && c->wire_f32());
                if (!c) return;
                for (int it = 0; it < 3; it++) { // frames follow each other on the same links: the stream must stay in sync
                    out[r] = in[r];
                    ok[r]  = c->allreduce_sum_f16(out[r].data(), out[r].size()) ? 1 : 0;
                    if (!ok[r]) return;
                }
                streamed[r] = c->stats().pipelined_chunks;
            });
        }
        for (auto & t : th) t.join();
        for (int r = 0; r < 3; r++) CHECK(ok[r] == 1, "n=%zu rank %d", n, r);
        for (size_t i = 0; i < n; i++) {
            const float want = (in[0][i] + in[1][i]) + in[2][i];
            for (int r = 0; r < 3; r++) {
                if (out[r][i] != want) { CHECK(false, "n=%zu element %zu rank %d: %g vs %g", n, i, r, out[r][i], want); break; }
            }
        }
        if (n <= 4096) {
            CHECK(streamed[0] == 0, "a one-row reduce is a single chunk: nothing is streamed (n=%zu got %llu)", n, (unsigned long long) streamed[0]);
        } else if (n >= 24576) {
            CHECK(streamed[0] >= 3, "n=%zu: the hub must stream chunks (3 reduces, got %llu)", n, (unsigned long long) streamed[0]);
        }
        CHECK(streamed[1] == 0 && streamed[2] == 0, "only the hub streams");
    }
    // a late-chunk overflow: ranks 0 and 1 both add 3e38 at element 20000, the F32 sum is +inf in the third chunk
    {
        cluster cl(3);
        cl.wire_f32 = true;
        std::vector<int> ok(3, 1), next_ok(3, 0), alive(3, 0);
        std::vector<std::thread> th;
        for (int r = 0; r < 3; r++) {
            th.emplace_back([&, r]() {
                auto c = tp_comm::create(cl.cfg(r));
                if (!c) return;
                c->set_timeout_ms(5000);
                std::vector<float> v = rand_vec(r, 24576);
                if (r < 2) v[20000] = 3.0e38f;
                ok[r] = c->allreduce_sum_f16(v.data(), v.size()) ? 1 : 0;
                // Task 24: the header of a streamed reduce is out before its sum is known, so only the hub can report the late non-finite sum; the leaves read a full
                // frame and every link stays in step: the group is NOT torn down and the next reduce on the same comms is exact
                alive[r] = c->ok() ? 1 : 0;
                std::vector<float> w(24576, 0.25f * (float) (r + 1));
                next_ok[r] = c->allreduce_sum_f16(w.data(), w.size()) ? 1 : 0;
                if (next_ok[r]) CHECK(w[100] == 1.5f && w[24575] == 1.5f, "rank %d sum after the late overflow: %g", r, w[100]);
            });
        }
        for (auto & t : th) t.join();
        CHECK(ok[0] == 0, "late non-finite sum: the hub must fail");
        for (int r = 0; r < 3; r++) {
            CHECK(alive[r] == 1, "late non-finite sum: rank %d comm must stay usable", r);
            CHECK(next_ok[r] == 1, "late non-finite sum: rank %d next reduce must work", r);
        }
    }
}

// Task 24: a non-finite / out-of-range value fails THAT collective on every rank but must not break the group: every link stays in step and the next
// collective on the same communicators is exact. wire: 0 = F16 (f16 frames), 1 = F32, 2 = q8 prefill wire (bulk). bad = the offending rank (hub or either leaf);
// what: 0 = NaN, 1 = a value outside the F16 range (F16 wire only: finite on the F32 wire), 2 = sum overflow with fine partials (F16 wire).
static void overflow_then_next_case(int wire, int bad, int what) {
    if (wire == 1 && what > 0) {
        return; // finite on the F32 wire
    }
    if (wire == 2 && what == 2) {
        return;
    }
    std::vector<int>         first(3, -1), next(3, -1), alive(3, 0), flagged(3, 0), cleared(3, 0);
    std::vector<std::string> err(3);
    std::vector<std::vector<float>> out(3);
    const size_t n = wire == 2 ? 20480 : 4096;   // q8: whole rows beyond the decode token cap (bulk), F16 / F32: one row
    CHECK(run_ranks_wire(3, wire == 1, wire == 2, [&](int r, tp_comm & cc) {
            tp_comm * c = &cc;
            c->set_timeout_ms(5000);
            std::vector<float> v(n, 0.5f);
            if (what == 0 && r == bad) v[123] = std::nanf("");
            if (what == 1 && r == bad) v[123] = 7e4f;
            if (what == 2 && r < 2) v[7] = 4e4f;
            auto run = [&](std::vector<float> & x) { return wire == 2 ? c->allreduce_sum_bulk(x.data(), x.size()) : c->allreduce_sum_f16(x.data(), x.size()); };
            first[r]   = run(v) ? 1 : 0;
            err[r]     = c->last_error();
            alive[r]   = c->ok() ? 1 : 0;
            flagged[r] = c->overflow_failed() ? 1 : 0;
            c->clear_overflow();
            cleared[r] = c->overflow_failed() ? 0 : 1;
            std::vector<float> w(n, 0.25f * (float) (r + 1));
            next[r] = run(w) ? 1 : 0;
            out[r]  = w;
    }), "bring-up");
    for (int r = 0; r < 3; r++) {
        CHECK(first[r] == 0, "wire %d bad %d what %d: rank %d must fail the collective", wire, bad, what, r);
        CHECK(alive[r] == 1 && flagged[r] == 1, "wire %d bad %d what %d: rank %d comm must stay usable and report an overflow failure (alive %d flagged %d)", wire, bad, what, r, alive[r], flagged[r]);
        CHECK(cleared[r] == 1, "rank %d clear_overflow", r);
        CHECK(next[r] == 1, "wire %d bad %d what %d: rank %d next collective must work", wire, bad, what, r);
        if (next[r] == 1) {
            CHECK(std::fabs(out[r][5] - 1.5f) < 2e-2f && out[r] == out[0], "wire %d bad %d what %d: rank %d next sum %g", wire, bad, what, r, out[r][5]);
        }
    }
}

static void test_overflow_keeps_group_usable() {
    printf("test_overflow_keeps_group_usable\n");
    for (int wire = 0; wire < 3; wire++) {
        for (int what = 0; what < 3; what++) {
            for (int bad = 0; bad < 3; bad++) {
                if (what == 2 && bad > 0) continue;   // the sum overflow has no single offender
                overflow_then_next_case(wire, bad, what);
            }
        }
    }
}


// A frame far larger than the socket buffers (the 132 MB logits gather of a real training step): the hub streams its sums back while a leaf is still sending, so a leaf that
// finishes its whole send before it reads blocks the hub in send() and deadlocks (found on the 3-node ring; the serving frames are a few MB). The timeout is short: the
// old code fails this case after 20 s instead of passing.
static void test_f32_large_frame_does_not_deadlock() {
    printf("test_f32_large_frame_does_not_deadlock\n");
    const size_t n = (size_t) 24 * 1024 * 1024;   // 96 MB per rank
    cluster cl(3);
    cl.wire_f32 = true;
    std::vector<std::vector<float>> in(3), out(3);
    std::vector<int> ok(3, 0);
    std::vector<std::thread> th;
    for (int r = 0; r < 3; r++) {
        in[r]  = rand_vec(70 + r, n);
        th.emplace_back([&, r]() {
            auto c = tp_comm::create(cl.cfg(r));
            CHECK(c && c->wire_f32());
            if (!c) return;
            c->set_timeout_ms(20000);
            for (int it = 0; it < 2; it++) {   // the second frame must find the links in step
                out[r] = in[r];
                ok[r]  = c->allreduce_sum_bulk(out[r].data(), out[r].size()) ? 1 : 0;
                if (!ok[r]) return;
            }
        });
    }
    for (auto & t : th) t.join();
    for (int r = 0; r < 3; r++) CHECK(ok[r] == 1, "rank %d", r);
    if (ok[0] && ok[1] && ok[2]) {
        for (size_t i = 0; i < n; i += 997) {
            const float want = (in[0][i] + in[1][i]) + in[2][i];
            for (int r = 0; r < 3; r++) {
                if (out[r][i] != want) { CHECK(false, "element %zu rank %d: %g vs %g", i, r, out[r][i], want); break; }
            }
        }
    }
}

int main() {
    test_f32_hub_streams_chunks();
    test_f32_large_frame_does_not_deadlock();
    test_q8_allreduce_vs_f32_reference();
    test_q8_decode_wire_unchanged();
    test_q8_overflow_fails_everywhere();
    test_q8_handshake_mismatch_refused();
    test_allreduce_matches_reference();
    test_all_ranks_bit_identical();
    test_allgather_vocab_slices();
    test_broadcast();
    test_peer_drop_fails_loudly();
    test_leaf_vanishes_after_partial();
    test_silent_peer_times_out();
    test_hub_dies_mid_reduce();
    test_f16_overflow_fails_everywhere();
    test_large_finite_values_ok();
    test_nan_input_fails();
    test_overflow_keeps_group_usable();
    test_stray_connection_ignored();
    test_bad_magic_rejected();
    test_duplicate_rank_rejected();
    test_handshake_rejects_hash_mismatch();
    test_handshake_rejects_wire_mismatch();
    test_f32_wire_is_the_default();
    test_abort_unblocks_peers_fast();
    test_wrong_op_detected();
    test_odd_sizes();
    if (g_fail.load()) {
        printf("FAILED (%d checks)\n", g_fail.load());
        return 1;
    }
    printf("ALL PASS\n");
    return 0;
}
