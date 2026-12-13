// Unit tests of the NCCL provider layer (plan P2c) WITHOUT NCCL and without a GPU: src/llama-collective-nccl.cpp runs against a fake backend that emulates the
// NCCL calls on host memory (the ranks are threads of this process; "device memory" is a registered set of host ranges). What this proves: provider selection and the
// refusal paths, the all-ranks votes (uniform success, uniform failure, uniform fallback), the mapping of the four collectives (equal, uneven and zero-length slices) onto
// backend calls, the no-staging rule (a host pointer fails the request, host_copies stays 0), the bounded wait and the abort. What it cannot prove: anything about real NCCL
// (that is test-collective-gpu on the rented lane).
//
//   test-collective-nccl [--only selection|votes|collectives|staging|abort|fallback]

#include "llama-collective-nccl.h"
#include "llama-collective.h"
#include "llama-tp.h"
#include "llama-ep.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static std::atomic<int> g_fail{0};
#define CHECK(cond, ...)                                                                       \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            fprintf(stderr, "  CHECK FAILED %s:%d: %s ", __FILE__, __LINE__, #cond);           \
            fprintf(stderr, " " __VA_ARGS__);                                                  \
            fprintf(stderr, "\n");                                                             \
            g_fail++;                                                                          \
        }                                                                                      \
    } while (0)

static int64_t now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ------------------------------------------------------------------------------------------------------------------------------------------------------------
// fake backend
// ------------------------------------------------------------------------------------------------------------------------------------------------------------
namespace {

enum class fk { all_reduce, rs_equal, reduce, ag_equal, broadcast, p2p_send, p2p_recv, copy };
struct fop { fk kind; const void * in; void * out; size_t n; int root; };

struct fworld {
    std::mutex mu;
    std::condition_variable cv;
    int world = 0, joined = 0;
    bool aborted = false;
    std::vector<std::vector<std::vector<fop>>> subs;   // [rank][batch][op]
    size_t done = 0;                                    // batches executed
    std::string error;
};

struct fcomm final : coll_nccl_backend::comm {
    std::shared_ptr<fworld> w;
    int rank = 0;
    std::vector<fop> cur;
    bool in_group = false;
    size_t submitted = 0;
};

class fake_backend final : public coll_nccl_backend {
public:
    bool available_ok = true;
    int  fail_init_rank = -1;          // that rank's init_rank fails at once
    int  unavailable_rank = -1;        // available() fails when called from a thread whose rank (thread_local) matches
    bool propagate_abort = false;      // an aborting rank makes the peers' poll fail (real NCCL does not promise this)
    std::atomic<int> aborts{0}, destroys{0}, init_calls{0};

    static thread_local int tl_rank;

    // registered "device" ranges
    void mark_device(const void * p, size_t bytes) { std::lock_guard<std::mutex> l(dmu_); dev_[(uintptr_t) p] = bytes; }

    const char * name() const override { return "fake"; }
    bool available(std::string * why) override {
        if (!available_ok || (unavailable_rank >= 0 && tl_rank == unavailable_rank)) { if (why) *why = "fake: no CUDA device here"; return false; }
        return true;
    }
    std::string versions() override { return "fake 0"; }
    size_t unique_id_bytes() const override { return 16; }
    bool make_unique_id(void * out, std::string *) override {
        static std::atomic<uint64_t> ctr{0x1234};
        uint64_t v[2] = { ctr.fetch_add(1), 0xfeedu };
        memcpy(out, v, 16);
        return true;
    }
    comm * init_rank(int world, int rank, int, const void * id, int timeout_ms, std::string * why) override {
        init_calls++;
        if (rank == fail_init_rank) { if (why) *why = "fake: init refused on this rank"; return nullptr; }
        std::string key((const char *) id, 16);
        std::shared_ptr<fworld> w;
        {
            std::lock_guard<std::mutex> l(gmu_);
            auto & slot = worlds_[key];
            if (!slot) { slot = std::make_shared<fworld>(); slot->world = world; slot->subs.resize((size_t) world); }
            w = slot;
        }
        std::unique_lock<std::mutex> l(w->mu);
        w->joined++;
        w->cv.notify_all();
        if (!w->cv.wait_for(l, std::chrono::milliseconds(timeout_ms), [&] { return w->joined >= w->world; })) { if (why) *why = "fake: init timed out, a rank did not join"; w->joined--; return nullptr; }
        auto * c = new fcomm();
        c->w = w; c->rank = rank;
        return c;
    }
    bool is_device_ptr(const void * p) override {
        std::lock_guard<std::mutex> l(dmu_);
        for (auto & kv : dev_) if ((uintptr_t) p >= kv.first && (uintptr_t) p < kv.first + kv.second) return true;
        return false;
    }
    bool group_begin(comm * c, std::string *) override { ((fcomm *) c)->in_group = true; return true; }
    bool group_end(comm * c, std::string *) override { auto * f = (fcomm *) c; f->in_group = false; flush(f, true); return true; }   // an empty group still is a batch (a rank with no peer traffic stays aligned)
    bool all_reduce(comm * c, float * buf, size_t n, std::string *) override { return add(c, { fk::all_reduce, buf, buf, n, 0 }); }
    bool reduce_scatter_equal(comm * c, const float * in, float * out, size_t per, std::string *) override { return add(c, { fk::rs_equal, in, out, per, 0 }); }
    bool reduce(comm * c, const float * in, float * out, size_t n, int root, std::string *) override { return add(c, { fk::reduce, in, out, n, root }); }
    bool all_gather_equal(comm * c, const float * mine, float * all, size_t per, std::string *) override { return add(c, { fk::ag_equal, mine, all, per, 0 }); }
    bool broadcast(comm * c, void * buf, size_t bytes, int root, std::string *) override { return add(c, { fk::broadcast, buf, buf, bytes, root }); }
    bool send(comm * c, const void * buf, size_t bytes, int peer, std::string *) override { return add(c, { fk::p2p_send, buf, nullptr, bytes, peer }); }
    bool recv(comm * c, void * buf, size_t bytes, int peer, std::string *) override { return add(c, { fk::p2p_recv, nullptr, buf, bytes, peer }); }
    bool copy_device(comm * c, void * dst, const void * src, size_t bytes, std::string *) override { return add(c, { fk::copy, src, dst, bytes, 0 }); }

    int poll(comm * c, std::string * why) override {
        auto * f = (fcomm *) c;
        std::lock_guard<std::mutex> l(f->w->mu);
        fworld & w = *f->w;
        if (!w.error.empty()) { if (why) *why = w.error; return -1; }
        if (w.aborted) { if (why) *why = "fake: a peer aborted"; return -1; }
        for (;;) {
            bool all = true;
            for (auto & s : w.subs) if (s.size() <= w.done) { all = false; break; }
            if (!all) break;
            execute(w);
            if (!w.error.empty()) { if (why) *why = w.error; return -1; }
            w.done++;
        }
        return f->submitted <= w.done ? 1 : 0;
    }
    void abort(comm * c) override {
        auto * f = (fcomm *) c;
        aborts++;
        if (propagate_abort) { std::lock_guard<std::mutex> l(f->w->mu); f->w->aborted = true; }
        delete f;
    }
    void destroy(comm * c) override { destroys++; delete (fcomm *) c; }

private:
    bool add(comm * c, fop o) {
        auto * f = (fcomm *) c;
        f->cur.push_back(o);
        if (!f->in_group) flush(f);
        return true;
    }
    void flush(fcomm * f, bool force = false) {
        if (f->cur.empty() && !force) return;
        std::lock_guard<std::mutex> l(f->w->mu);
        f->w->subs[(size_t) f->rank].push_back(f->cur);
        f->submitted = f->w->subs[(size_t) f->rank].size();
        f->cur.clear();
    }
    // runs batch w.done on every rank's data; sums in rank order (bit-identical to the star)
    static void execute(fworld & w) {
        const int W = w.world;
        // a point-to-point batch (ncclSend / ncclRecv group): every send must meet the recv of its peer in the same batch, byte counts equal; a mismatch is an error (real NCCL would hang)
        bool p2p = false;
        for (int r = 0; r < W; ++r) for (auto & o : w.subs[(size_t) r][w.done]) if (o.kind == fk::p2p_send || o.kind == fk::p2p_recv || o.kind == fk::copy) p2p = true;
        if (p2p) {
            for (int r = 0; r < W; ++r) {
                for (auto & o : w.subs[(size_t) r][w.done]) if (o.kind == fk::copy) memcpy(o.out, o.in, o.n);
            }
            std::vector<std::vector<size_t>> used((size_t) W, std::vector<size_t>((size_t) W, 0));   // used[dst][src]: recvs of dst from src already matched
            for (int r = 0; r < W; ++r) {
                for (auto & o : w.subs[(size_t) r][w.done]) {
                    if (o.kind != fk::p2p_send) continue;
                    const int d = o.root;
                    size_t seen = 0; const fop * m = nullptr;
                    for (auto & q : w.subs[(size_t) d][w.done]) if (q.kind == fk::p2p_recv && q.root == r) { if (seen++ == used[(size_t) d][(size_t) r]) { m = &q; break; } }
                    if (!m) { w.error = "fake: rank " + std::to_string(r) + " sends " + std::to_string(o.n) + " bytes to rank " + std::to_string(d) + " that posted no matching recv"; return; }
                    if (m->n != o.n) { w.error = "fake: rank " + std::to_string(r) + " sends " + std::to_string(o.n) + " bytes to rank " + std::to_string(d) + " that receives " + std::to_string(m->n); return; }
                    used[(size_t) d][(size_t) r]++;
                    memcpy(m->out, o.in, o.n);
                }
            }
            for (int d = 0; d < W; ++d) {   // a recv without a send would hang real NCCL
                size_t recvs_from[16] = {0};
                for (auto & q : w.subs[(size_t) d][w.done]) if (q.kind == fk::p2p_recv) recvs_from[q.root]++;
                for (int r = 0; r < W; ++r) if (recvs_from[r] != used[(size_t) d][(size_t) r]) { w.error = "fake: rank " + std::to_string(d) + " waits for bytes from rank " + std::to_string(r) + " that were never sent"; return; }
            }
            return;
        }
        const size_t nops = w.subs[0][w.done].size();
        for (int r = 0; r < W; ++r) if (w.subs[(size_t) r][w.done].size() != nops) { w.error = "fake: ranks submitted different batch sizes"; return; }
        for (size_t j = 0; j < nops; ++j) {
            const fop & a = w.subs[0][w.done][j];
            for (int r = 1; r < W; ++r) {
                const fop & b = w.subs[(size_t) r][w.done][j];
                if (b.kind != a.kind || b.n != a.n || b.root != a.root) { w.error = "fake: ranks disagree on op " + std::to_string(j); return; }
            }
            auto op = [&](int r) -> const fop & { return w.subs[(size_t) r][w.done][j]; };
            switch (a.kind) {
                case fk::all_reduce: {
                    std::vector<float> s(a.n, 0.0f);
                    for (int r = 0; r < W; ++r) for (size_t i = 0; i < a.n; ++i) s[i] += ((const float *) op(r).in)[i];
                    for (int r = 0; r < W; ++r) memcpy(op(r).out, s.data(), a.n * 4);
                    break;
                }
                case fk::rs_equal: {
                    std::vector<float> s(a.n * (size_t) W, 0.0f);
                    for (int r = 0; r < W; ++r) for (size_t i = 0; i < s.size(); ++i) s[i] += ((const float *) op(r).in)[i];
                    for (int r = 0; r < W; ++r) memcpy(op(r).out, s.data() + (size_t) r * a.n, a.n * 4);
                    break;
                }
                case fk::reduce: {
                    std::vector<float> s(a.n, 0.0f);
                    for (int r = 0; r < W; ++r) for (size_t i = 0; i < a.n; ++i) s[i] += ((const float *) op(r).in)[i];
                    memcpy(op(a.root).out, s.data(), a.n * 4);
                    break;
                }
                case fk::ag_equal:
                    for (int r = 0; r < W; ++r) for (int k = 0; k < W; ++k) memcpy((float *) op(r).out + (size_t) k * a.n, op(k).in, a.n * 4);
                    break;
                case fk::broadcast:
                    for (int r = 0; r < W; ++r) if (r != a.root) memcpy(op(r).out, op(a.root).in, a.n);
                    break;
                default: break;
            }
        }
    }

    std::mutex gmu_, dmu_;
    std::map<std::string, std::shared_ptr<fworld>> worlds_;
    std::map<uintptr_t, size_t> dev_;
};
thread_local int fake_backend::tl_rank = -1;

} // namespace

// ------------------------------------------------------------------------------------------------------------------------------------------------------------
// harness: ranks are threads; star over loopback; the group is built with topology nccl
// ------------------------------------------------------------------------------------------------------------------------------------------------------------
struct rctx { int rank, world; collective_group * g; std::shared_ptr<fake_backend> be; tp_comm * star = nullptr; };

struct opts {
    int  op_timeout_ms = 5000;
    int  connect_timeout_ms = 3000;
    std::function<bool(int)> fallback = [](int) { return false; };
    coll_topology topo = coll_topology::nccl;
};

static void run(int world, const opts & o, const std::shared_ptr<fake_backend> & be, const std::function<void(rctx &)> & fn, std::vector<std::string> * errs = nullptr, std::vector<int> * up = nullptr) {
    uint16_t port = 0;
    int hub = tp_listen(0, &port);
    std::vector<std::thread> th;
    std::vector<std::string> e((size_t) world);
    std::vector<int> u((size_t) world, 0);
    for (int r = 0; r < world; ++r) th.emplace_back([&, r] {
        fake_backend::tl_rank = r;
        tp_config tc; tc.rank = r; tc.n_ranks = world; tc.wire_f32 = true; tc.build_hash = "nccl-fake"; tc.connect_timeout_ms = 15000;
        if (r == 0) tc.listen_fd = hub; else tc.peers = { "127.0.0.1:" + std::to_string(port) };
        auto star = tp_comm::create(tc);
        if (!star) { e[(size_t) r] = "star failed"; return; }
        coll_config cc; cc.rank = r; cc.world = world; cc.topology = o.topo; cc.op_timeout_ms = o.op_timeout_ms; cc.connect_timeout_ms = o.connect_timeout_ms;
        cc.allow_tcp_fallback = o.fallback(r); cc.generation = 3;
        auto g = collective_create(star.get(), cc, &e[(size_t) r]);
        if (!g) return;
        u[(size_t) r] = 1;
        rctx c{ r, world, g.get(), be, star.get() };
        fn(c);
        g.reset();
    });
    for (auto & t : th) t.join();
    if (errs) *errs = e;
    if (up) *up = u;
}

static float val(int rank, size_t i, int salt) {
    uint64_t x = (uint64_t) (rank + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t) (i + 1) * 0xBF58476D1CE4E5B9ull ^ (uint64_t) (salt + 1) * 0x94D049BB133111EBull;
    x ^= x >> 31; x *= 0xD6E8FEB86659FD93ull; x ^= x >> 32;
    return (float) ((int) (x % 2001) - 1000);   // small integers: sums are exact in any order
}

struct install {
    std::shared_ptr<fake_backend> be = std::make_shared<fake_backend>();
    install() { coll_nccl_set_backend(be); }
    ~install() { coll_nccl_set_backend(nullptr); }
};

// ---- selection ---------------------------------------------------------------------------------------------------------------------------------------------
static void test_selection() {
    printf("selection: default off; without a backend nccl is refused on every rank; with one it is used; other topologies are refused in an NCCL group\n");
    {
        coll_nccl_set_backend(nullptr);
        std::string why;
        CHECK(!coll_nccl_available(&why) && why.find("built without NCCL") != std::string::npos, "no backend: %s", why.c_str());
        std::vector<std::string> errs; std::vector<int> up;
        run(2, opts(), nullptr, [](rctx &) {}, &errs, &up);
        CHECK(!up[0] && !up[1], "no group without a backend");
        CHECK(errs[0].find("NCCL requested but not available") != std::string::npos && errs[1].find("NCCL requested but not available") != std::string::npos, "both ranks refuse: '%s' / '%s'", errs[0].c_str(), errs[1].c_str());
    }
    install in;
    // automatic never picks NCCL: an automatic group is a TCP group even with a backend present
    {
        opts o; o.topo = coll_topology::automatic;
        run(2, o, in.be, [](rctx & c) { CHECK(!c.g->caps().nccl && !c.g->caps().device_buffers, "automatic group is TCP"); });
        CHECK(in.be->init_calls == 0, "automatic never touches NCCL");
    }
    run(2, opts(), in.be, [](rctx & c) {
        CHECK(c.g->caps().nccl && c.g->caps().device_buffers && !c.g->caps().star, "nccl caps");
        std::vector<float> b(8, 1.0f);
        c.be->mark_device(b.data(), b.size() * 4);
        auto r = c.g->enqueue_all_reduce(b.data(), b.size(), coll_topology::ring);
        CHECK(c.g->wait(r, 5000) == coll_status::failed && c.g->error(r).find("not available in an NCCL group") != std::string::npos, "ring in an NCCL group: %s", c.g->error(r).c_str());
    });
}

// ---- votes -------------------------------------------------------------------------------------------------------------------------------------------------
static void test_votes() {
    printf("votes: NCCL unavailable on ONE rank, or its init failing on one rank, fails creation on EVERY rank (no hang, no half-built group)\n");
    {
        install in; in.be->unavailable_rank = 1;
        std::vector<std::string> errs; std::vector<int> up;
        const int64_t t0 = now_ms();
        run(3, opts(), in.be, [](rctx &) {}, &errs, &up);
        CHECK(!up[0] && !up[1] && !up[2], "no rank builds a group");
        for (int r = 0; r < 3; ++r) CHECK(errs[(size_t) r].find("rank 1") != std::string::npos && errs[(size_t) r].find("no CUDA device") != std::string::npos, "rank %d message: %s", r, errs[(size_t) r].c_str());
        CHECK(now_ms() - t0 < 10000, "bounded");
    }
    {
        install in; in.be->fail_init_rank = 2;
        opts o; o.connect_timeout_ms = 1500;
        std::vector<std::string> errs; std::vector<int> up;
        const int64_t t0 = now_ms();
        run(3, o, in.be, [](rctx &) {}, &errs, &up);
        CHECK(!up[0] && !up[1] && !up[2], "init failure on rank 2 fails all");
        for (int r = 0; r < 3; ++r) CHECK(errs[(size_t) r].find("could not initialise") != std::string::npos, "rank %d message: %s", r, errs[(size_t) r].c_str());
        CHECK(now_ms() - t0 < 15000, "bounded by the connect timeout");
        CHECK(in.be->aborts == 0 || in.be->aborts == 2, "ranks that joined clean up their half-built communicator (aborts=%d)", in.be->aborts.load());
    }
    {
        // fallback flag must be equal on every rank
        install in;
        opts o; o.fallback = [](int r) { return r == 1; };
        std::vector<std::string> errs; std::vector<int> up;
        run(2, o, in.be, [](rctx &) {}, &errs, &up);
        CHECK(!up[0] && !up[1] && errs[0].find("allow_tcp_fallback differs") != std::string::npos, "mismatch refused: %s", errs[0].c_str());
    }
}

// ---- fallback ----------------------------------------------------------------------------------------------------------------------------------------------
static void test_fallback() {
    printf("fallback: with allow_tcp_fallback on every rank a failed NCCL init runs on TCP on every rank, and says so\n");
    install in; in.be->fail_init_rank = 1;
    opts o; o.connect_timeout_ms = 1500; o.fallback = [](int) { return true; };
    std::vector<int> up;
    run(3, o, in.be, [](rctx & c) {
        CHECK(!c.g->caps().nccl && c.g->caps().ring, "TCP group");
        std::vector<float> b(100, (float) (c.rank + 1));
        CHECK(c.g->all_reduce(b.data(), b.size()) && b[0] == 6.0f && b[99] == 6.0f, "computes on TCP: %s", c.g->last_error().c_str());
    }, nullptr, &up);
    CHECK(up[0] && up[1] && up[2], "all ranks have a group");
}

// ---- collectives -------------------------------------------------------------------------------------------------------------------------------------------
static void test_collectives() {
    printf("collectives: all-reduce, reduce-scatter, all-gather, broadcast on worlds 1-4; odd counts, uneven and zero-length slices; results equal the host reference\n");
    const size_t counts[] = { 0, 1, 2, 3, 5, 7, 13, 1023, 4097 };
    for (int world = 1; world <= 4; ++world) {
        install in;
        run(world, opts(), in.be, [&](rctx & c) {
            const int W = world;
            // all-reduce
            for (size_t n : counts) {
                std::vector<float> b(n + 1);
                for (size_t i = 0; i < n; ++i) b[i] = val(c.rank, i, (int) n);
                c.be->mark_device(b.data(), b.size() * 4);
                CHECK(c.g->all_reduce(b.data(), n), "all_reduce n=%zu: %s", n, c.g->last_error().c_str());
                for (size_t i = 0; i < n; ++i) { float want = 0; for (int r = 0; r < W; ++r) want += val(r, i, (int) n); CHECK(b[i] == want, "ar world %d n %zu i %zu", W, n, i); }
            }
            // slice layouts for reduce-scatter / all-gather: equal, uneven, zero-length ranks, all on one rank
            struct lay { const char * name; std::vector<int64_t> b; };
            std::vector<lay> lays;
            for (size_t n : { (size_t) 12, (size_t) 13, (size_t) 5, (size_t) 1 }) {
                std::vector<int64_t> eq((size_t) W + 1), un((size_t) W + 1), z((size_t) W + 1, 0), one((size_t) W + 1, (int64_t) n);
                for (int r = 0; r <= W; ++r) eq[(size_t) r] = (int64_t) (n * (size_t) r / (size_t) W);
                // uneven: slice r has size r+1 until the data runs out, the rest to the last rank
                int64_t at = 0; un[0] = 0;
                for (int r = 0; r < W; ++r) { at = std::min<int64_t>((int64_t) n, at + r + 1); un[(size_t) r + 1] = at; }
                un[(size_t) W] = (int64_t) n;
                // a zero-length slice on rank 0 and on the last rank
                z[0] = 0; for (int r = 1; r < W; ++r) z[(size_t) r] = (int64_t) ((n * (size_t) r) / (size_t) std::max(W - 1, 1)); z[(size_t) W] = (int64_t) n;
                if (W > 1) z[1] = 0;
                for (int r = 1; r <= W; ++r) z[(size_t) r] = std::max(z[(size_t) r], z[(size_t) r - 1]);
                z[(size_t) W] = (int64_t) n;
                one[0] = 0;   // everything on rank W-1: bounds 0,0,...,0,n
                for (int r = 0; r < W; ++r) one[(size_t) r] = 0;
                lays.push_back({ "equal", eq }); lays.push_back({ "uneven", un }); lays.push_back({ "zeros", z }); lays.push_back({ "one-rank", one });
            }
            for (auto & L : lays) {
                const size_t n = (size_t) L.b[(size_t) W];
                // reduce-scatter
                std::vector<float> in_(n + 1), out_(n + 1, -7.0f);
                for (size_t i = 0; i < n; ++i) in_[i] = val(c.rank, i, 99);
                c.be->mark_device(in_.data(), in_.size() * 4); c.be->mark_device(out_.data(), out_.size() * 4);
                CHECK(c.g->reduce_scatter(in_.data(), n, L.b.data(), out_.data()), "rs %s: %s", L.name, c.g->last_error().c_str());
                const int64_t a = L.b[(size_t) c.rank], z = L.b[(size_t) c.rank + 1];
                for (int64_t i = a; i < z; ++i) { float want = 0; for (int r = 0; r < W; ++r) want += val(r, (size_t) i, 99); CHECK(out_[(size_t) (i - a)] == want, "rs %s world %d i %lld", L.name, W, (long long) i); }
                CHECK(out_[(size_t) (z - a)] == -7.0f || z - a >= (int64_t) n, "rs %s wrote past its slice", L.name);
                // all-gather: own slice valid, rest poisoned
                std::vector<float> g_(n + 1, -3.0f);
                for (int64_t i = a; i < z; ++i) g_[(size_t) i] = val(c.rank, (size_t) i, 5);
                c.be->mark_device(g_.data(), g_.size() * 4);
                CHECK(c.g->all_gather(g_.data(), n, L.b.data()), "ag %s: %s", L.name, c.g->last_error().c_str());
                for (int owner = 0; owner < W; ++owner) for (int64_t i = L.b[(size_t) owner]; i < L.b[(size_t) owner + 1]; ++i) CHECK(g_[(size_t) i] == val(owner, (size_t) i, 5), "ag %s world %d owner %d i %lld", L.name, W, owner, (long long) i);
            }
            // broadcast from every root, odd byte counts
            for (int root = 0; root < W; ++root) for (size_t bytes : { (size_t) 0, (size_t) 1, (size_t) 7, (size_t) 4099 }) {
                std::vector<unsigned char> b(bytes + 1, c.rank == root ? 0xAB : 0x11);
                c.be->mark_device(b.data(), b.size());
                CHECK(c.g->broadcast(b.data(), bytes, root), "bc: %s", c.g->last_error().c_str());
                for (size_t i = 0; i < bytes; ++i) CHECK(b[i] == 0xAB, "bc root %d bytes %zu i %zu", root, bytes, i);
                CHECK(b[bytes] == (c.rank == root ? 0xAB : 0x11), "bc wrote past the end");
            }
            CHECK(c.g->stats().host_copies == 0, "host_copies %llu", (unsigned long long) c.g->stats().host_copies);
            CHECK(c.g->used_topology(c.g->enqueue_all_reduce(nullptr, 0)) == coll_topology::nccl, "topology");
        });
        CHECK(in.be->destroys == world && in.be->aborts == 0, "world %d orderly teardown (destroys %d aborts %d)", world, in.be->destroys.load(), in.be->aborts.load());
    }
}

// ---- staging -----------------------------------------------------------------------------------------------------------------------------------------------
static void test_staging() {
    printf("staging: a host pointer is refused, never copied; host_copies stays 0\n");
    install in;
    run(2, opts(), in.be, [](rctx & c) {
        std::vector<float> host(64, 1.0f);   // NOT registered as device memory
        auto r = c.g->enqueue_all_reduce(host.data(), host.size());
        CHECK(c.g->wait(r, 5000) == coll_status::failed && c.g->error(r).find("never stages through the host") != std::string::npos, "refused: %s", c.g->error(r).c_str());
        CHECK(c.g->stats().host_copies == 0, "no staging");
        CHECK(!c.g->ok(), "the group is broken after a refused buffer (every rank sees the same refusal)");
    });
}

// ---- abort -------------------------------------------------------------------------------------------------------------------------------------------------
static void test_abort() {
    printf("abort: a rank that never joins an operation gives a bounded abort on the others; abort() from another thread fails a hung operation at once\n");
    {
        install in;   // rank 1 never enqueues; rank 0 and 2 time out (no propagation: the real library does not promise it)
        opts o; o.op_timeout_ms = 1200;
        std::atomic<int> timed_out{0};
        const int64_t t0 = now_ms();
        run(3, o, in.be, [&](rctx & c) {
            std::vector<float> b(256, 1.0f);
            c.be->mark_device(b.data(), 1024);
            if (c.rank == 1) { std::this_thread::sleep_for(std::chrono::milliseconds(3000)); return; }
            auto r = c.g->enqueue_all_reduce(b.data(), b.size());
            const coll_status s = c.g->wait(r, 20000);
            CHECK(s == coll_status::failed && c.g->error(r).find("communicator aborted") != std::string::npos, "rank %d: %s", c.rank, c.g->error(r).c_str());
            CHECK(!c.g->ok(), "group broken");
            auto r2 = c.g->enqueue_all_reduce(b.data(), b.size());
            CHECK(c.g->wait(r2, 1000) == coll_status::failed, "later requests fail");
            timed_out++;
        });
        CHECK(timed_out == 2, "both waiting ranks aborted");
        CHECK(now_ms() - t0 < 8000, "bounded (%lld ms)", (long long) (now_ms() - t0));
        CHECK(in.be->aborts >= 2, "the waiting ranks aborted their communicators (%d)", in.be->aborts.load());
    }
    {
        install in;
        opts o; o.op_timeout_ms = 60000;   // only the explicit abort can end this
        const int64_t t0 = now_ms();
        run(2, o, in.be, [&](rctx & c) {
            std::vector<float> b(64, 1.0f);
            c.be->mark_device(b.data(), 256);
            if (c.rank == 1) { std::this_thread::sleep_for(std::chrono::milliseconds(2500)); return; }
            auto r = c.g->enqueue_all_reduce(b.data(), b.size());
            std::thread killer([&] { std::this_thread::sleep_for(std::chrono::milliseconds(300)); c.g->abort("test abort"); });
            CHECK(c.g->wait(r, 20000) == coll_status::aborted || c.g->status(r) == coll_status::failed, "aborted");
            killer.join();
        });
        CHECK(now_ms() - t0 < 6000, "abort took %lld ms", (long long) (now_ms() - t0));
    }
}

// ---- all-to-all (W13 M6) -------------------------------------------------------------------------------------------------------------------------------------
// bytes rank s sends to rank d: deterministic, includes empty pairs, a silent rank and an all-empty round
static int64_t a2a_cnt(int s, int d, int round, int W) {
    uint32_t x = (uint32_t) (s * 7919 + d * 104729 + round * 1299709 + 13);
    x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15;
    int64_t n = (int64_t) (x % 301);
    if ((s + d + round) % 4 == 0) n = 0;
    if (round == 3 && s == 1 % W) n = 0;      // one rank sends nothing
    if (round == 4) n = 0;                    // nobody sends anything
    if (round == 2) n *= 50;                  // large blocks
    return n;
}
static unsigned char a2a_byte(int s, int d, int round, int64_t i) { return (unsigned char) (s * 31 + d * 17 + round * 5 + i * 3 + (i >> 8)); }

static void test_all_to_all() {
    printf("all_to_all_v: ncclSend/ncclRecv mapping at worlds 1-8, uneven and empty blocks, equal to the single-process permutation; mismatched counts and host pointers fail bounded\n");
    for (int W : { 1, 2, 3, 4, 5, 6, 7, 8 }) {
        install in;
        run(W, opts(), in.be, [&](rctx & c) {
            for (int round = 0; round < 6; ++round) {
                std::vector<int64_t> sb((size_t) W), rb((size_t) W);
                int64_t ts = 0, tr = 0;
                for (int k = 0; k < W; ++k) { sb[(size_t) k] = a2a_cnt(c.rank, k, round, W); rb[(size_t) k] = a2a_cnt(k, c.rank, round, W); ts += sb[(size_t) k]; tr += rb[(size_t) k]; }
                std::vector<unsigned char> send((size_t) ts + 1, 0), recv((size_t) tr + 1, 0xEE);
                size_t w = 0;
                for (int d = 0; d < W; ++d) for (int64_t i = 0; i < sb[(size_t) d]; ++i) send[w++] = a2a_byte(c.rank, d, round, i);
                c.be->mark_device(send.data(), send.size()); c.be->mark_device(recv.data(), recv.size());
                CHECK(c.g->all_to_all_v(send.data(), sb.data(), recv.data(), rb.data()), "a2a world %d round %d: %s", W, round, c.g->last_error().c_str());
                size_t o = 0; bool same = true;
                for (int s2 = 0; s2 < W; ++s2) for (int64_t i = 0; i < rb[(size_t) s2]; ++i) if (recv[o++] != a2a_byte(s2, c.rank, round, i)) same = false;
                CHECK(same, "a2a world %d round %d rank %d: inbox differs from the permutation", W, round, c.rank);
                CHECK(recv[(size_t) tr] == 0xEE, "a2a wrote past the inbox");
            }
            CHECK(c.g->stats().host_copies == 0, "no staging");
        });
    }
    {   // counts that disagree between the two ends: the exchange fails on the ranks involved within the operation timeout (the fake reports it; real NCCL would hang until the abort)
        install in; opts o; o.op_timeout_ms = 3000;
        run(3, o, in.be, [&](rctx & c) {
            std::vector<int64_t> sb(3, 8), rb(3, 8);
            if (c.rank == 0) rb[1] = 16;   // rank 0 expects 16 bytes from rank 1, which sends 8
            std::vector<unsigned char> send(24, 1), recv(48, 0);
            c.be->mark_device(send.data(), send.size()); c.be->mark_device(recv.data(), recv.size());
            const int64_t t0 = now_ms();
            const bool ok = c.g->all_to_all_v(send.data(), sb.data(), recv.data(), rb.data());
            CHECK(!ok, "mismatched counts must fail (rank %d)", c.rank);
            CHECK(now_ms() - t0 < 8000, "bounded");
        });
    }
    {   // host memory is refused, never copied
        install in;
        run(2, opts(), in.be, [&](rctx & c) {
            std::vector<int64_t> sb(2, 4), rb(2, 4);
            std::vector<unsigned char> send(8, 1), recv(8, 0);   // not registered as device memory
            auto r = c.g->enqueue_all_to_all_v(send.data(), sb.data(), recv.data(), rb.data());
            CHECK(c.g->wait(r, 5000) == coll_status::failed && c.g->error(r).find("never stages through the host") != std::string::npos, "refused: %s", c.g->error(r).c_str());
        });
    }
    {   // a TCP group refuses the operation with the pointer to the TCP path
        opts o; o.topo = coll_topology::automatic;
        install in;
        run(2, o, in.be, [&](rctx & c) {
            std::vector<int64_t> sb(2, 4), rb(2, 4);
            unsigned char b[16] = {0};
            auto r = c.g->enqueue_all_to_all_v(b, sb.data(), b + 8, rb.data());
            CHECK(c.g->wait(r, 5000) == coll_status::failed && c.g->error(r).find("ep_all_to_all_v") != std::string::npos, "TCP refuses: %s", c.g->error(r).c_str());
        });
    }
}

// the EP exchange over the NCCL provider equals the TCP exchange (ep_all_to_all_v over tp_comm) byte for byte, N = 2..8
static void test_ep_group() {
    printf("ep_all_to_all_v_group: the NCCL-provider exchange (byte matrix on the star, payloads by ncclSend/Recv) equals ep_all_to_all_v over tp_comm byte for byte, N = 2..8\n");
    for (int W : { 2, 3, 4, 5, 6, 7, 8 }) {
        install in;
        run(W, opts(), in.be, [&](rctx & c) {
            for (int round = 0; round < 5; ++round) {
                std::vector<int64_t> sb((size_t) W);
                int64_t ts = 0;
                for (int k = 0; k < W; ++k) { sb[(size_t) k] = a2a_cnt(c.rank, k, round, W); ts += sb[(size_t) k]; }
                std::vector<unsigned char> send((size_t) ts + 1, 0);
                size_t w = 0;
                for (int d = 0; d < W; ++d) for (int64_t i = 0; i < sb[(size_t) d]; ++i) send[w++] = a2a_byte(c.rank, d, round, i);
                std::vector<unsigned char> ref; std::vector<int64_t> rbr, Mr;
                CHECK(ep_all_to_all_v(*c.star, send.data(), sb, ref, rbr, &Mr), "tcp exchange");
                std::vector<unsigned char> got(ref.size() + 1, 0xEE); std::vector<int64_t> rb, M;
                c.be->mark_device(send.data(), send.size()); c.be->mark_device(got.data(), got.size());
                CHECK(ep_all_to_all_v_group(*c.star, *c.g, send.data(), sb, got.data(), ref.size(), rb, &M), "group exchange: %s", c.g->last_error().c_str());
                CHECK(rb == rbr && M == Mr, "byte matrix and per-source sizes agree");
                CHECK(memcmp(got.data(), ref.data(), ref.size()) == 0 && got[ref.size()] == 0xEE, "world %d round %d rank %d: inbox differs from the TCP exchange", W, round, c.rank);
                // an inbox that does not fit is refused before any byte moves
                if (ref.size() > 0) { std::vector<int64_t> rb2; CHECK(!ep_all_to_all_v_group(*c.star, *c.g, send.data(), sb, got.data(), ref.size() - 1, rb2), "too small an inbox must be refused"); break; }
            }
        });
    }
}

int main(int argc, char ** argv) {
    std::string only;
    for (int i = 1; i + 1 < argc; ++i) if (!strcmp(argv[i], "--only")) only = argv[i + 1];
    struct { const char * name; void (*fn)(); } tests[] = {
        { "selection", test_selection }, { "votes", test_votes }, { "fallback", test_fallback }, { "collectives", test_collectives }, { "staging", test_staging }, { "abort", test_abort }, { "all_to_all", test_all_to_all }, { "ep_group", test_ep_group },
    };
    for (auto & t : tests) {
        if (!only.empty() && only != t.name) continue;
        const int before = g_fail.load();
        const int64_t t0 = now_ms();
        t.fn();
        printf("  [%s] %s (%lld ms)\n", g_fail.load() == before ? "PASS" : "FAIL", t.name, (long long) (now_ms() - t0));
        fflush(stdout);
    }
    if (g_fail) { printf("test-collective-nccl: %d check(s) FAILED\n", g_fail.load()); return 1; }
    printf("test-collective-nccl: all passed\n");
    return 0;
}
