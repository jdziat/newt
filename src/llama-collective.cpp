#include "llama-collective-internal.h"

#include "llama-tp.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

// =====================================================================================================================================
// names
// =====================================================================================================================================

const char * coll_topology_name(coll_topology t) {
    switch (t) {
        case coll_topology::automatic: return "auto";
        case coll_topology::star:      return "star";
        case coll_topology::mesh:      return "mesh";
        case coll_topology::ring:      return "ring";
        case coll_topology::tree:      return "tree";
        case coll_topology::nccl:      return "nccl";
    }
    return "?";
}

bool coll_topology_parse(const std::string & s, coll_topology * out) {
    static const coll_topology all[] = { coll_topology::automatic, coll_topology::star, coll_topology::mesh, coll_topology::ring, coll_topology::tree, coll_topology::nccl };
    for (coll_topology t : all) {
        if (s == coll_topology_name(t)) { *out = t; return true; }
    }
    return false;
}

const char * coll_op_name(coll_op op) {
    switch (op) {
        case coll_op::all_reduce:     return "all_reduce";
        case coll_op::reduce_scatter: return "reduce_scatter";
        case coll_op::all_gather:     return "all_gather";
        case coll_op::broadcast:      return "broadcast";
        case coll_op::all_to_all_v:   return "all_to_all_v";
    }
    return "?";
}

// =====================================================================================================================================
// policy table
// =====================================================================================================================================
//
// Defaults from the measurement matrix of 2026-12-05 (docs/multi-gpu-training.md, "Collective topology policy"). Measured columns: loopback between local ranks
// (8 cores, CPU only) and a two-host Wi-Fi LAN link. The Strix USB4 column is a documented pending command; until it exists the table is the
// loopback table and the star stays the default below the crossover and for every op the matrix did not show a win for.
//   all-reduce, reduce-scatter, all-gather: star below the crossover (64 KiB at world 2, 128 KiB at 3 and 4), ring above it (1.1-3.5x); world 2
//   reduce-scatter and all-gather: ring from the first byte
//   broadcast: star (a direct send); the tree wins only at world 4 above 64 KiB (1.1-1.3x)
//   tree all-reduce never won against both star and ring in the matrix, so no default row selects it; it stays selectable (LLAMA_COLL_TOPOLOGY=tree)
// Rows are (op, world, min_bytes -> topology); for a payload the row with the largest min_bytes <= bytes wins.
static std::vector<coll_policy_row> default_policy() {
    using T = coll_topology;
    std::vector<coll_policy_row> r;
    for (int w = 2; w <= 8; ++w) {
        const uint64_t cross = w == 2 ? (64u << 10) : (128u << 10);
        for (coll_op op : { coll_op::all_reduce, coll_op::reduce_scatter, coll_op::all_gather }) {
            // world 2 reduce-scatter / all-gather: the ring from the first byte (LAN: 2.3x at 4 KB, 1.3-1.8x above; loopback: a tie of microseconds)
            const bool ring_always = w == 2 && op != coll_op::all_reduce;
            r.push_back({ op, w, 0,     ring_always ? T::ring : T::star });
            r.push_back({ op, w, cross, T::ring });
        }
        r.push_back({ coll_op::broadcast, w, 0, T::star });
        if (w >= 4) r.push_back({ coll_op::broadcast, w, 64u << 10, T::tree });
    }
    return r;
}

static std::mutex g_policy_mu;
static std::vector<coll_policy_row> g_policy;
static bool g_policy_init = false;

static void policy_init_locked() {
    if (g_policy_init) return;
    g_policy = default_policy();
    g_policy_init = true;
    if (const char * f = getenv("LLAMA_COLL_POLICY")) {
        std::ifstream in(f);
        std::string line;
        std::vector<coll_policy_row> rows;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string op, topo; int w = 0; unsigned long long mb = 0;
            if (!(ss >> op >> w >> mb >> topo)) continue;
            coll_topology t;
            if (!coll_topology_parse(topo, &t)) continue;
            coll_op o;
            if      (op == "all_reduce")     o = coll_op::all_reduce;
            else if (op == "reduce_scatter") o = coll_op::reduce_scatter;
            else if (op == "all_gather")     o = coll_op::all_gather;
            else if (op == "broadcast")      o = coll_op::broadcast;
            else { fprintf(stderr, "[collective] LLAMA_COLL_POLICY: unknown operation '%s' ignored\n", op.c_str()); continue; }
            rows.push_back({ o, w, (uint64_t) mb, t });
        }
        if (!rows.empty()) g_policy = rows;
    }
}

void coll_policy_set(const std::vector<coll_policy_row> & rows) { std::lock_guard<std::mutex> l(g_policy_mu); g_policy = rows; g_policy_init = true; }
void coll_policy_reset() { std::lock_guard<std::mutex> l(g_policy_mu); g_policy_init = false; policy_init_locked(); }
std::vector<coll_policy_row> coll_policy_get() { std::lock_guard<std::mutex> l(g_policy_mu); policy_init_locked(); return g_policy; }

static bool caps_has(const coll_caps & c, coll_topology t) {
    switch (t) {
        case coll_topology::star: return c.star;
        case coll_topology::mesh: return c.mesh;
        case coll_topology::ring: return c.ring;
        case coll_topology::tree: return c.tree;
        case coll_topology::nccl: return c.nccl;
        default: return false;
    }
}

coll_topology coll_policy_choose(coll_op op, int world, uint64_t bytes, const coll_caps & caps) {
    if (const char * f = getenv("LLAMA_COLL_TOPOLOGY")) {   // forced for an experiment; a forced topology the group cannot run falls through to the table
        coll_topology t;
        if (coll_topology_parse(f, &t) && t != coll_topology::automatic && caps_has(caps, t)) return t;
    }
    std::lock_guard<std::mutex> l(g_policy_mu);
    policy_init_locked();
    const coll_policy_row * best = nullptr;
    for (const auto & r : g_policy) {
        if (r.op == op && r.world == world && r.min_bytes <= bytes && caps_has(caps, r.topo) && (!best || r.min_bytes >= best->min_bytes)) best = &r;
    }
    return best ? best->topo : coll_topology::star;
}

// =====================================================================================================================================
// NCCL registration (P2c stub)
// =====================================================================================================================================

#include "llama-collective-nccl.h"

static const coll_nccl_factory * g_nccl = coll_nccl_default_factory();   // the provider is always linked; it is unavailable without a backend
void coll_nccl_register(const coll_nccl_factory * f) { g_nccl = f; }
bool coll_nccl_available(std::string * why) {
    if (!g_nccl) { if (why) *why = "no NCCL provider is registered"; return false; }
    return g_nccl->available(why);
}

// =====================================================================================================================================
// engine
// =====================================================================================================================================

static int64_t mono_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

coll_engine::coll_engine(const coll_config & cfg, const coll_caps & caps) : cfg_(cfg), caps_(caps) {}

coll_engine::~coll_engine() {
    shutdown();   // a subclass has normally done this already (it must, while its links still exist)
}

// Stops the progress thread: wakes it out of any blocking I/O (break_links), then joins. Safe to call twice.
void coll_engine::shutdown() {
    {
        std::lock_guard<std::mutex> l(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) {
        // an idle group leaves the star communicator alone (the owner may keep using it); a busy one must be woken out of its I/O
        if (!shut_ && busy_.load()) { shut_ = true; break_links("group destroyed while a request was in flight"); }
        th_.join();
    }
}

void coll_engine::start() {
    started_ = true;
    th_ = std::thread([this] { loop(); });
}

const std::string & coll_engine::last_error() const {
    std::lock_guard<std::mutex> l(mu_);
    return err_;
}

collective_group::counters coll_engine::stats() const { std::lock_guard<std::mutex> l(ctr_mu_); return ctr_; }

bool coll_engine::resolve_topology(coll_op op, size_t bytes, coll_topology asked, coll_topology * out, std::string * why) const {
    coll_topology t = asked;
    if (op == coll_op::all_to_all_v && !caps_.nccl) {
        if (why) *why = "all_to_all_v is an NCCL-provider operation; on TCP the expert-parallel code uses ep_all_to_all_v over tp_comm";
        return false;
    }
    if (caps_.nccl) {   // an NCCL group runs everything on NCCL; naming another topology is an error
        if (asked == coll_topology::automatic || asked == coll_topology::nccl) { *out = coll_topology::nccl; return true; }
        if (why) *why = std::string("topology ") + coll_topology_name(asked) + " is not available in an NCCL group";
        return false;
    }
    if (t == coll_topology::automatic) {
        t = coll_policy_choose(op, cfg_.world, bytes, caps_);
    }
    if (t == coll_topology::mesh && op != coll_op::all_reduce) t = coll_topology::star;   // the mesh is an all-reduce path; everything else rides the star
    if (!caps_has(caps_, t)) {
        if (why) *why = std::string("topology ") + coll_topology_name(t) + " is not available in this group";
        return false;
    }
    if (op == coll_op::reduce_scatter && t == coll_topology::mesh) t = coll_topology::star;
    *out = t;
    return true;
}

coll_request_ptr coll_engine::submit(coll_request_ptr r, coll_topology asked, size_t bytes) {
    std::string why;
    {
        std::lock_guard<std::mutex> l(mu_);
        r->seq = next_seq_.fetch_add(1);
        if (broken_.load()) {
            r->st = coll_status::failed;
            r->err = err_.empty() ? "group is broken" : err_;
            return r;
        }
    }
    coll_topology t;
    if (!resolve_topology(r->op, bytes, asked, &t, &why)) {
        std::lock_guard<std::mutex> l(mu_);
        r->st = coll_status::failed;
        r->err = why;
        return r;
    }
    r->topo = t;
    {
        std::lock_guard<std::mutex> l(mu_);
        if (broken_.load()) {
            r->st = coll_status::failed;
            r->err = err_.empty() ? "group is broken" : err_;
            return r;
        }
        q_.push_back(r);
    }
    cv_.notify_all();
    return r;
}

static bool bounds_ok(const int64_t * b, int world, size_t n) {
    if (!b || b[0] != 0 || b[world] != (int64_t) n) return false;
    for (int i = 0; i < world; ++i) if (b[i + 1] < b[i]) return false;
    return true;
}

coll_request_ptr coll_engine::enqueue_all_reduce(float * buf, size_t n, coll_topology topo) {
    auto r = std::make_shared<coll_request>();
    r->op = coll_op::all_reduce; r->buf = buf; r->n = n;
    return submit(r, topo, n * sizeof(float));
}

coll_request_ptr coll_engine::enqueue_reduce_scatter(const float * in, size_t n, const int64_t * bounds, float * out, coll_topology topo) {
    auto r = std::make_shared<coll_request>();
    r->op = coll_op::reduce_scatter; r->in = in; r->out = out; r->n = n;
    if (bounds_ok(bounds, cfg_.world, n)) r->bounds.assign(bounds, bounds + cfg_.world + 1);
    else { r->st = coll_status::failed; r->err = "reduce_scatter: bounds must be world+1 non-decreasing offsets from 0 to n"; r->seq = next_seq_.fetch_add(1); return r; }
    return submit(r, topo, n * sizeof(float));
}

coll_request_ptr coll_engine::enqueue_all_gather(float * buf, size_t n, const int64_t * bounds, coll_topology topo) {
    auto r = std::make_shared<coll_request>();
    r->op = coll_op::all_gather; r->buf = buf; r->n = n;
    if (bounds_ok(bounds, cfg_.world, n)) r->bounds.assign(bounds, bounds + cfg_.world + 1);
    else { r->st = coll_status::failed; r->err = "all_gather: bounds must be world+1 non-decreasing offsets from 0 to n"; r->seq = next_seq_.fetch_add(1); return r; }
    return submit(r, topo, n * sizeof(float));
}

coll_request_ptr coll_engine::enqueue_broadcast(void * buf, size_t bytes, int root, coll_topology topo) {
    auto r = std::make_shared<coll_request>();
    r->op = coll_op::broadcast; r->buf = (float *) buf; r->n = bytes; r->root = root;
    if (root < 0 || root >= cfg_.world) { r->st = coll_status::failed; r->err = "broadcast: root out of range"; r->seq = next_seq_.fetch_add(1); return r; }
    return submit(r, topo, bytes);
}

coll_request_ptr coll_engine::enqueue_all_to_all_v(const void * send, const int64_t * send_bytes, void * recv, const int64_t * recv_bytes, coll_topology topo) {
    auto r = std::make_shared<coll_request>();
    r->op = coll_op::all_to_all_v; r->send_p = send; r->recv_p = recv;
    int64_t tot = 0;
    bool ok = send_bytes && recv_bytes;
    for (int i = 0; ok && i < cfg_.world; ++i) { if (send_bytes[i] < 0 || recv_bytes[i] < 0) ok = false; tot += send_bytes[i]; }
    if (!ok) { r->st = coll_status::failed; r->err = "all_to_all_v: byte counts must be non-negative, world entries each"; r->seq = next_seq_.fetch_add(1); return r; }
    r->send_b.assign(send_bytes, send_bytes + cfg_.world);
    r->recv_b.assign(recv_bytes, recv_bytes + cfg_.world);
    return submit(r, topo, (size_t) tot);
}

coll_status coll_engine::wait(const coll_request_ptr & req, int timeout_ms) {
    std::unique_lock<std::mutex> l(mu_);
    auto done = [&] { return req->st != coll_status::pending; };
    if (timeout_ms < 0) cv_.wait(l, done);
    else cv_.wait_for(l, std::chrono::milliseconds(timeout_ms), done);
    return req->st == coll_status::pending ? coll_status::timeout : req->st;
}

coll_status coll_engine::status(const coll_request_ptr & req) const { std::lock_guard<std::mutex> l(mu_); return req->st; }
std::string coll_engine::error(const coll_request_ptr & req) const { std::lock_guard<std::mutex> l(mu_); return req->err; }
coll_topology coll_engine::used_topology(const coll_request_ptr & req) const { std::lock_guard<std::mutex> l(mu_); return req->topo; }

void coll_engine::fail_group(const std::string & why) {
    bool first = false;
    {
        std::lock_guard<std::mutex> l(mu_);
        if (!broken_.exchange(true)) { first = true; err_ = why; }
        for (auto & r : q_) { if (r->st == coll_status::pending) { r->st = coll_status::aborted; r->err = err_; } }
        q_.clear();
    }
    if (first) break_links(why.c_str());
    cv_.notify_all();
}

void coll_engine::abort(const char * reason) {
    fail_group(std::string("aborted: ") + (reason ? reason : "unspecified"));
}

void coll_engine::loop() {
    for (;;) {
        coll_request_ptr r;
        {
            std::unique_lock<std::mutex> l(mu_);
            cv_.wait(l, [&] { return stop_ || !q_.empty(); });
            if (stop_ && q_.empty()) return;
            if (q_.empty()) continue;
            r = q_.front();
        }
        std::string why;
        busy_ = true;
        const bool ok = execute(*r, &why);
        busy_ = false;
        {
            std::lock_guard<std::mutex> l(mu_);
            if (!q_.empty() && q_.front() == r) q_.pop_front();
            if (r->st == coll_status::pending) {
                r->st = ok ? coll_status::done : coll_status::failed;
                if (!ok) r->err = why;
            }
            ctr_.requests++;
            ctr_.by_topology[(int) r->topo & 7]++;
        }
        if (!ok) fail_group(why);
        cv_.notify_all();
    }
}

// sync wrappers
bool collective_group::all_reduce(float * buf, size_t n, coll_topology topo) {
    auto r = enqueue_all_reduce(buf, n, topo);
    return wait(r, -1) == coll_status::done;
}
bool collective_group::reduce_scatter(const float * in, size_t n, const int64_t * bounds, float * out, coll_topology topo) {
    auto r = enqueue_reduce_scatter(in, n, bounds, out, topo);
    return wait(r, -1) == coll_status::done;
}
bool collective_group::all_gather(float * buf, size_t n, const int64_t * bounds, coll_topology topo) {
    auto r = enqueue_all_gather(buf, n, bounds, topo);
    return wait(r, -1) == coll_status::done;
}
bool collective_group::all_to_all_v(const void * send, const int64_t * send_bytes, void * recv, const int64_t * recv_bytes, coll_topology topo) {
    auto r = enqueue_all_to_all_v(send, send_bytes, recv, recv_bytes, topo);
    return wait(r, -1) == coll_status::done;
}
bool collective_group::broadcast(void * buf, size_t bytes, int root, coll_topology topo) {
    auto r = enqueue_broadcast(buf, bytes, root, topo);
    return wait(r, -1) == coll_status::done;
}

// =====================================================================================================================================
// star provider: the tp_comm star, with the algorithms the DP and ZeRO transports have always used (llama-dp.cpp zero_*), so the reference does not change
// =====================================================================================================================================

namespace {

class coll_star final : public coll_engine {
public:
    coll_star(tp_comm * star, const coll_config & cfg, const coll_caps & caps) : coll_engine(cfg, caps), tp_(star) {
        tp_->set_timeout_ms(cfg.op_timeout_ms);
        start();
    }
    ~coll_star() override { shutdown(); }

protected:
    void break_links(const char * reason) override { if (tp_) tp_->abort(reason); }

    bool execute(coll_request & r, std::string * why) override {
        const int world = cfg_.world, rank = cfg_.rank;
        auto fail = [&](const char * what) { *why = std::string("star ") + what + " failed: " + tp_->last_error(); return false; };
        if (world == 1) {
            if (r.op == coll_op::reduce_scatter) memcpy(r.out, r.in, (size_t) r.bounds[1] * sizeof(float));
            return true;
        }
        switch (r.op) {
            case coll_op::all_reduce:
                // F32 wire (tp_config::wire_f32): the hub sums in rank order; with the mesh enabled in the star this is the mesh all-reduce
                if (!tp_->allreduce_sum_f16(r.buf, r.n)) return fail("all-reduce");
                count_bytes(r.n * 4, r.n * 4);
                return true;
            case coll_op::reduce_scatter: {
                const size_t n = r.n;
                auto slice = [&](int k, int64_t * a, int64_t * b) { *a = r.bounds[(size_t) k]; *b = r.bounds[(size_t) k + 1]; };
                if (rank == 0) {
                    std::vector<float> acc(r.in, r.in + n), tmp(n);
                    for (int k = 1; k < world; ++k) {
                        if (!tp_->recv_from(k, tmp.data(), n * sizeof(float))) return fail("reduce-scatter receive");
                        for (size_t i = 0; i < n; ++i) acc[i] += tmp[i];
                    }
                    for (int k = 1; k < world; ++k) {
                        int64_t a, b; slice(k, &a, &b);
                        if (b > a && !tp_->send_to(k, acc.data() + a, (size_t) (b - a) * sizeof(float))) return fail("reduce-scatter send");
                    }
                    int64_t a, b; slice(0, &a, &b);
                    if (b > a) memcpy(r.out, acc.data() + a, (size_t) (b - a) * sizeof(float));
                    return true;
                }
                if (!tp_->send_to(0, r.in, n * sizeof(float))) return fail("reduce-scatter send");
                int64_t a, b; slice(rank, &a, &b);
                if (b > a && !tp_->recv_from(0, r.out, (size_t) (b - a) * sizeof(float))) return fail("reduce-scatter receive");
                return true;
            }
            case coll_op::all_gather: {
                if (rank == 0) {
                    for (int k = 1; k < world; ++k) {
                        const int64_t a = r.bounds[(size_t) k], b = r.bounds[(size_t) k + 1];
                        if (b > a && !tp_->recv_from(k, r.buf + a, (size_t) (b - a) * sizeof(float))) return fail("all-gather receive");
                    }
                } else {
                    const int64_t a = r.bounds[(size_t) rank], b = r.bounds[(size_t) rank + 1];
                    if (b > a && !tp_->send_to(0, r.buf + a, (size_t) (b - a) * sizeof(float))) return fail("all-gather send");
                }
                if (!tp_->broadcast(r.buf, r.n * sizeof(float))) return fail("all-gather broadcast");
                return true;
            }
            case coll_op::broadcast: {
                // the star broadcasts from rank 0; another root first sends its bytes to rank 0
                if (r.root != 0) {
                    if (rank == r.root && !tp_->send_to(0, r.buf, r.n)) return fail("broadcast root send");
                    if (rank == 0 && !tp_->recv_from(r.root, r.buf, r.n)) return fail("broadcast root receive");
                }
                if (!tp_->broadcast(r.buf, r.n)) return fail("broadcast");
                return true;
            }
            case coll_op::all_to_all_v: return fail("all_to_all_v is not a star operation");
        }
        return false;
    }

private:
    tp_comm * tp_;
};

} // namespace


// =====================================================================================================================================
// create: negotiation over the star
// =====================================================================================================================================

namespace {

struct hello_rec {
    uint32_t magic, version, generation, world, topology, caps_mask, tcp;
    uint32_t pad;
};
constexpr uint32_t HELLO_MAGIC = 0x434f4c4cu;   // "COLL"

uint32_t caps_to_mask(const coll_caps & c) { return (c.star ? 1u : 0) | (c.mesh ? 2u : 0) | (c.ring ? 4u : 0) | (c.tree ? 8u : 0) | (c.nccl ? 16u : 0); }

} // namespace


bool coll_vote(tp_comm * star, int rank, int world, const std::string & mine, int timeout_ms, std::string * verdict, std::string * star_err) {
    constexpr size_t N = 200;
    if (world <= 1) { *verdict = mine; return true; }
    char buf[N] = {0}, out[N] = {0};
    snprintf(buf, N, "%s", mine.c_str());
    auto fail = [&](const char * what) { if (star_err) *star_err = std::string(what) + ": " + star->last_error(); return false; };
    if (rank == 0) {
        std::string first = mine;
        for (int r = 1; r < world; ++r) {
            char rb[N] = {0};
            if (!star->recv_from(r, rb, N, timeout_ms)) return fail("vote receive");
            rb[N - 1] = 0;
            if (first.empty() && rb[0]) first = rb;
        }
        snprintf(out, N, "%s", first.c_str());
        for (int r = 1; r < world; ++r) if (!star->send_to(r, out, N)) return fail("vote send");
    } else {
        if (!star->send_to(0, buf, N) || !star->recv_from(0, out, N, timeout_ms)) return fail("vote exchange");
        out[N - 1] = 0;
    }
    *verdict = out;
    return true;
}

std::unique_ptr<collective_group> collective_create(tp_comm * star, const coll_config & cfg_in, std::string * why) {
    auto err = [&](const std::string & m) -> std::unique_ptr<collective_group> { if (why) *why = m; return nullptr; };
    coll_config cfg = cfg_in;
    if (!star) return err("collective_create: no star communicator");
    if (cfg.world != star->n_ranks() || cfg.rank != star->rank()) return err("collective_create: rank/world do not match the star communicator");

    coll_caps caps;
    caps.star = true;
    caps.mesh = star->mesh();
    caps.ring = caps.tree = cfg.world >= 2;
    caps.nccl = false;
    if (const char * f = getenv("LLAMA_COLL_TOPOLOGY")) {   // validated early so every rank fails the same way
        coll_topology t;
        if (!coll_topology_parse(f, &t)) return err(std::string("LLAMA_COLL_TOPOLOGY=") + f + " is not one of auto|star|mesh|ring|tree|nccl");
    }

    // agree on generation / world / forced topology / capability mask: every rank sends its hello to the hub, the hub verifies and answers ok or the reason
    hello_rec mine = { HELLO_MAGIC, 1, cfg.generation, (uint32_t) cfg.world, (uint32_t) cfg.topology, caps_to_mask(caps), 0, cfg.allow_tcp_fallback ? 1u : 0u };
    char verdict[200] = {0};
    if (cfg.world > 1) {
        if (cfg.rank == 0) {
            std::string bad;
            for (int r = 1; r < cfg.world; ++r) {
                hello_rec h = {};
                if (!star->recv_from(r, &h, sizeof h)) return err("collective handshake: rank " + std::to_string(r) + " did not answer: " + star->last_error());
                if (h.magic != HELLO_MAGIC || h.version != mine.version) bad = "rank " + std::to_string(r) + " speaks another collective protocol";
                else if (h.generation != mine.generation) bad = "stale generation: rank " + std::to_string(r) + " has " + std::to_string(h.generation) + ", rank 0 has " + std::to_string(mine.generation);
                else if (h.world != mine.world) bad = "world size differs on rank " + std::to_string(r);
                else if (h.topology != mine.topology) bad = std::string("rank ") + std::to_string(r) + " asked for topology " + coll_topology_name((coll_topology) h.topology) + ", rank 0 for " + coll_topology_name(cfg.topology);
                else if (h.pad != mine.pad) bad = "allow_tcp_fallback differs on rank " + std::to_string(r);
                else if (h.caps_mask != mine.caps_mask) bad = "capability mask differs on rank " + std::to_string(r) + " (mesh must be configured on every rank)";
            }
            if (!bad.empty()) snprintf(verdict, sizeof verdict, "%s", bad.c_str());
            for (int r = 1; r < cfg.world; ++r) {
                if (!star->send_to(r, verdict, sizeof verdict)) return err("collective handshake: cannot answer rank " + std::to_string(r));
            }
        } else {
            if (!star->send_to(0, &mine, sizeof mine) || !star->recv_from(0, verdict, sizeof verdict)) return err("collective handshake with rank 0 failed: " + star->last_error());
        }
        if (verdict[0]) return err(std::string("collective handshake refused: ") + verdict);
    }

    if (cfg.topology == coll_topology::nccl) {
        // every rank reports whether NCCL is usable HERE; the verdict is the same on every rank, so either all go on to create the communicators or none does
        std::string nw, mine_problem, verdict, serr;
        if (!g_nccl) mine_problem = "no NCCL provider is registered";
        else if (!g_nccl->available(&nw)) mine_problem = "rank " + std::to_string(cfg.rank) + ": " + nw;
        const int vote_ms = cfg.connect_timeout_ms + 15000;
        if (!coll_vote(star, cfg.rank, cfg.world, mine_problem, vote_ms, &verdict, &serr)) return err("NCCL availability vote failed: " + serr);
        std::string failure = verdict;
        if (failure.empty()) {
            std::string cwhy;
            auto g = g_nccl->create(star, cfg, &cwhy);
            if (g) return g;
            failure = cwhy.empty() ? "NCCL initialisation failed" : cwhy;
            if (!cfg.allow_tcp_fallback) return err(failure.rfind("NCCL requested", 0) == 0 ? failure : "NCCL requested but could not initialise: " + failure);
        } else if (!cfg.allow_tcp_fallback) {
            return err("NCCL requested but not available: " + failure + " (set allow_tcp_fallback to run on TCP instead)");
        }
        fprintf(stderr, "[collective rank %d] NCCL requested but unavailable (%s); falling back to TCP as explicitly requested\n", cfg.rank, failure.c_str());
        cfg.topology = coll_topology::automatic;
    }

    if (cfg.topology == coll_topology::mesh && !caps.mesh) return err("topology mesh needs the star communicator built with tp_config::mesh");
    if (cfg.topology == coll_topology::ring || cfg.topology == coll_topology::tree) {
        if (cfg.world < 2) return err(std::string("topology ") + coll_topology_name(cfg.topology) + " needs world >= 2");
    }

    const bool needs_tcp = (cfg.world >= 2) && (cfg.topology == coll_topology::automatic || cfg.topology == coll_topology::ring || cfg.topology == coll_topology::tree);
    if (needs_tcp) {
        return coll_tcp_create(star, cfg, caps, why);
    }
    caps.ring = caps.tree = false;
    return std::make_unique<coll_star>(star, cfg, caps);
}

// star-group factory for the TCP provider (it routes star-policy requests through the same code)
std::unique_ptr<collective_group> coll_star_create(tp_comm * star, const coll_config & cfg, const coll_caps & caps) {
    return std::make_unique<coll_star>(star, cfg, caps);
}

// =====================================================================================================================================
// adapters for the ZeRO transport
// =====================================================================================================================================

bool coll_zero_reduce_scatter(const float * in, int64_t g0, int64_t n, const int64_t * bounds, float * out, void * ud) {
    auto * g = (collective_group *) ud;
    const int w = g->world();
    std::vector<int64_t> b((size_t) w + 1);
    // the slice of rank r inside the window [g0, g0+n) is [max(bounds[r], g0), min(bounds[r+1], g0+n)): clamp both ends, window-relative
    for (int r = 0; r < w; ++r) {
        const int64_t lo = std::min(std::max(bounds[r], g0), g0 + n) - g0;
        int64_t hi = std::min(std::max(bounds[r + 1], g0), g0 + n) - g0;
        if (hi < lo) hi = lo;
        b[(size_t) r] = lo;
        b[(size_t) r + 1] = hi;
    }
    // the global bounds tile the whole space, so the clamped ranges tile [0, n); the collective's contract needs the ends pinned
    b[0] = 0; b[(size_t) w] = n;
    std::vector<float> tmp((size_t) std::max<int64_t>(b[(size_t) g->rank() + 1] - b[(size_t) g->rank()], 0));
    if (!g->reduce_scatter(in, (size_t) n, b.data(), tmp.empty() ? out : tmp.data())) return false;
    const float inv = 1.0f / (float) w;
    for (size_t i = 0; i < tmp.size(); ++i) out[i] = tmp[i] * inv;
    return true;
}

bool coll_zero_all_gather(float * buf, int64_t g0, int64_t n, const int64_t * bounds, void * ud) {
    auto * g = (collective_group *) ud;
    const int w = g->world();
    std::vector<int64_t> b((size_t) w + 1);
    for (int r = 0; r < w; ++r) {
        int64_t lo = std::min(std::max(bounds[r], g0), g0 + n) - g0;
        int64_t hi = std::min(std::max(bounds[r + 1], g0), g0 + n) - g0;
        if (hi < lo) hi = lo;
        b[(size_t) r] = lo;
        b[(size_t) r + 1] = hi;
    }
    b[0] = 0; b[(size_t) w] = n;
    return g->all_gather(buf, (size_t) n, b.data());
}

// sum of doubles: each travels as two exact floats (hi, lo); every rank adds the same values in rank order => identical everywhere
bool coll_zero_all_sum(double * v, int n, void * ud) {
    auto * g = (collective_group *) ud;
    const int world = g->world(), rank = g->rank();
    if (world == 1) return true;
    std::vector<float> slots((size_t) world * n * 2, 0.0f);
    for (int i = 0; i < n; ++i) {
        const float hi = (float) v[i];
        slots[((size_t) rank * n + i) * 2]     = hi;
        slots[((size_t) rank * n + i) * 2 + 1] = (float) (v[i] - (double) hi);
    }
    // an all-gather of the per-rank pair blocks is exact (no float adds), so it is independent of the provider's summation order
    std::vector<int64_t> b((size_t) world + 1);
    for (int r = 0; r <= world; ++r) b[(size_t) r] = (int64_t) r * n * 2;
    if (!g->all_gather(slots.data(), slots.size(), b.data())) return false;
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int r = 0; r < world; ++r) s += (double) slots[((size_t) r * n + i) * 2] + (double) slots[((size_t) r * n + i) * 2 + 1];
        v[i] = s;
    }
    return true;
}

bool coll_dp_reduce_grads(struct ggml_tensor * const * grads, int n, void * ud) {
    auto * g = (collective_group *) ud;
    if (!g) return false;
    const float inv_world = 1.0f / (float) g->world();
    constexpr size_t bucket_floats = 16u << 20;
    std::vector<float> buf;
    int i = 0;
    while (i < n) {
        // a bucket: consecutive gradients up to bucket_floats floats (a single larger gradient is its own bucket)
        std::vector<int> idx;
        size_t total = 0;
        while (i < n && (idx.empty() || total + (size_t) ggml_nelements(grads[i]) <= bucket_floats)) {
            GGML_ASSERT(grads[i]->type == GGML_TYPE_F32);
            total += (size_t) ggml_nelements(grads[i]);
            idx.push_back(i++);
        }
        buf.resize(total);
        size_t off = 0;
        for (int k : idx) {
            ggml_backend_tensor_get(grads[k], buf.data() + off, 0, ggml_nbytes(grads[k]));
            off += (size_t) ggml_nelements(grads[k]);
        }
        if (!g->all_reduce(buf.data(), total)) {
            fprintf(stderr, "[collective rank %d] gradient all-reduce failed: %s\n", g->rank(), g->last_error().c_str());
            return false;
        }
        for (float & x : buf) x *= inv_world;
        off = 0;
        for (int k : idx) {
            ggml_backend_tensor_set(grads[k], buf.data() + off, 0, ggml_nbytes(grads[k]));
            off += (size_t) ggml_nelements(grads[k]);
        }
    }
    return true;
}
