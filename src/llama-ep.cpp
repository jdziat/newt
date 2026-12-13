#include "llama-ep.h"

#include "llama-tp.h"
#include "llama-tp-shard.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

// ---- partition ---------------------------------------------------------------------------------------------------

std::string ep_layout::validate() const {
    if (n_ranks < 1 || rank < 0 || rank >= n_ranks) {
        return "expert parallel: bad rank " + std::to_string(rank) + " of " + std::to_string(n_ranks);
    }
    if (n_expert < n_ranks) {
        return "expert parallel: " + std::to_string(n_expert) + " experts cannot be split over " + std::to_string(n_ranks) + " ranks (every rank needs at least one)";
    }
    return "";
}

int64_t ep_layout::count(int r) const {
    if (n_ranks < 1) { return 0; }
    return n_expert / n_ranks + (r < n_expert % n_ranks ? 1 : 0);
}

// first global expert of rank r in the contiguous layout
static int64_t ep_start(const ep_layout & l, int r) {
    const int64_t base = l.n_expert / l.n_ranks, rem = l.n_expert % l.n_ranks;
    return r < rem ? r * (base + 1) : rem * (base + 1) + (r - rem) * base;
}

int ep_layout::owner(int64_t e) const {
    GGML_ASSERT(n_ranks >= 1 && n_expert >= n_ranks && e >= 0 && e < n_expert && "ep_layout::owner: invalid layout or expert id (call validate() first)");
    if (interleaved) {
        return (int) (e % n_ranks);
    }
    const int64_t base = n_expert / n_ranks, rem = n_expert % n_ranks, big = rem * (base + 1);
    return e < big ? (int) (e / (base + 1)) : (int) (rem + (e - big) / base);
}

int64_t ep_layout::local(int64_t e) const {
    return interleaved ? e / n_ranks : e - ep_start(*this, owner(e));
}

int64_t ep_layout::global(int r, int64_t i) const {
    return interleaved ? r + i * n_ranks : ep_start(*this, r) + i;
}

std::vector<uint8_t> ep_shard_bytes(const void * full, size_t bpe, const ep_layout & lay, int r) {
    const int64_t n = lay.count(r);
    std::vector<uint8_t> out((size_t) n * bpe);
    for (int64_t i = 0; i < n; ++i) {
        memcpy(out.data() + (size_t) i * bpe, (const uint8_t *) full + (size_t) lay.global(r, i) * bpe, bpe);
    }
    return out;
}

std::vector<uint8_t> ep_unshard_bytes(const std::vector<std::vector<uint8_t>> & shards, size_t bpe, const ep_layout & lay) {
    std::vector<uint8_t> out((size_t) lay.n_expert * bpe);
    for (int r = 0; r < lay.n_ranks; ++r) {
        for (int64_t i = 0; i < lay.count(r); ++i) {
            memcpy(out.data() + (size_t) lay.global(r, i) * bpe, shards[r].data() + (size_t) i * bpe, bpe);
        }
    }
    return out;
}

tp_shard ep_plan_shard(const std::string & name, const tp_tensor_shape & full, int rank, int n_ranks, bool interleaved) {
    tp_shard sh;
    const bool exps = name.compare(0, 4, "blk.") == 0 &&
        (name.find(".ffn_gate_exps.weight") != std::string::npos || name.find(".ffn_up_exps.weight") != std::string::npos || name.find(".ffn_down_exps.weight") != std::string::npos);
    if (!exps || n_ranks <= 1) {
        return sh;   // NONE: replicated
    }
    const ep_layout lay{ full.ne[2], n_ranks, rank, interleaved };
    const std::string bad = lay.validate();
    if (!bad.empty()) {
        throw std::runtime_error(name + ": " + bad);
    }
    sh.kind     = tp_split::EXPERT_E;
    sh.dim      = 2;
    sh.full_dim = full.ne[2];
    sh.count    = lay.count(rank);
    sh.begin    = lay.global(rank, 0);
    if (interleaved) {
        for (int64_t i = 0; i < sh.count; ++i) {
            sh.segs.push_back({ lay.global(rank, i), 1 });
        }
    }
    return sh;
}

// ---- the all-to-all primitive ----------------------------------------------------------------------------------------

static std::atomic<int64_t> g_a2a_direct{0}, g_a2a_relayed{0}, g_a2a_us{0};
int64_t ep_a2a_time_us() { return g_a2a_us.load(); }
namespace {
struct a2a_timer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~a2a_timer() { g_a2a_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count(); }
};
}

void ep_a2a_path_counts(int64_t * direct, int64_t * relayed) {
    if (direct)  { *direct  = g_a2a_direct.load(); }
    if (relayed) { *relayed = g_a2a_relayed.load(); }
}

// Every pair of ranks has its own link: 2 ranks (the one hub link), or 3 ranks with the leaf<->leaf link of the full-mesh all-reduce. Then no payload needs a relay through rank 0.
static bool ep_direct_links(const tp_comm & c) {
    return c.n_ranks() == 2 || (c.n_ranks() == 3 && c.mesh()) || c.p2p_mesh();
}

// The direct exchange. Same contract and the same bytes as the relayed one (the inbox is the blocks of ranks 0..N-1 in rank order). Every rank sends its blocks to the peers from one thread per
// peer while the calling thread receives, so a frame larger than the socket buffers cannot deadlock a pair.
static bool ep_all_to_all_direct(tp_comm & c, const void * send, const std::vector<int64_t> & sb, std::vector<uint8_t> & recv, std::vector<int64_t> & rb, std::vector<int64_t> * matrix) {
    const int N = c.n_ranks(), me = c.rank();
    std::vector<int64_t> M((size_t) N * N, 0);
    std::copy(sb.begin(), sb.end(), M.begin() + (size_t) me * N);
    // 1. the byte matrix: every rank sends its row to every peer (N int64: always below the socket buffer, so the order is free of deadlock), then reads every peer's row
    for (int p = 0; p < N; ++p) {
        if (p != me && !c.send_to(p, sb.data(), (size_t) N * sizeof(int64_t))) {
            return false;
        }
    }
    for (int p = 0; p < N; ++p) {
        if (p != me && !c.recv_from(p, &M[(size_t) p * N], (size_t) N * sizeof(int64_t))) {
            return false;
        }
    }
    int64_t inbox = 0;
    for (int s = 0; s < N; ++s) {
        inbox += M[(size_t) s * N + me];
    }
    // 2. payloads
    std::vector<size_t> off_send(N + 1, 0);
    for (int d = 0; d < N; ++d) {
        off_send[d + 1] = off_send[d] + (size_t) sb[d];
    }
    std::atomic<bool> send_ok{true};
    std::vector<std::thread> th;
    // Small payloads (every block fits a socket buffer, so no send can block on a peer that has not started reading): sent inline, no thread per peer. A thread spawn per peer per exchange
    // is most of the cost of a tiny exchange at N = 8 (measured, tests/test-qwen4exp-ep-train ep_scale); large blocks keep one sender thread per peer.
    bool all_small = true;
    for (int p = 0; p < N; ++p) {
        all_small = all_small && sb[p] <= (int64_t) 32768;
    }
    if (all_small) {
        for (int p = 0; p < N && send_ok.load(); ++p) {
            if (p != me && sb[p] > 0 && !c.send_to(p, (const uint8_t *) send + off_send[p], (size_t) sb[p])) {
                send_ok = false;
            }
        }
    }
    for (int p = 0; p < N && !all_small; ++p) {
        if (p == me || sb[p] == 0) {
            continue;
        }
        th.emplace_back([&, p]() {
            if (!c.send_to(p, (const uint8_t *) send + off_send[p], (size_t) sb[p])) {
                send_ok = false;
            }
        });
    }
    recv.assign((size_t) inbox, 0);
    bool recv_ok = true;
    size_t w = 0;
    for (int s = 0; s < N && recv_ok; ++s) {
        const size_t n = (size_t) M[(size_t) s * N + me];
        if (n == 0) {
            continue;
        }
        if (s == me) {
            memcpy(recv.data() + w, (const uint8_t *) send + off_send[me], n);
        } else if (!c.recv_from(s, recv.data() + w, n)) {
            recv_ok = false;
        }
        w += n;
    }
    if (!recv_ok) {
        c.abort("all-to-all: receive failed");   // wakes the sender threads blocked on a peer that no longer reads
    }
    for (auto & t : th) {
        t.join();
    }
    if (!recv_ok || !send_ok.load()) {
        return false;
    }
    rb.assign(N, 0);
    for (int s = 0; s < N; ++s) {
        rb[s] = M[(size_t) s * N + me];
    }
    if (matrix) {
        *matrix = M;
    }
    return true;
}

// The N x N byte matrix (row = source) on every rank, through rank 0 (N int64 per rank: far below the socket buffers).
static bool ep_exchange_matrix(tp_comm & c, const std::vector<int64_t> & sb, std::vector<int64_t> & M) {
    const int N = c.n_ranks(), me = c.rank();
    M.assign((size_t) N * N, 0);
    if (me == 0) {
        std::copy(sb.begin(), sb.end(), M.begin());
        for (int i = 1; i < N; ++i) {
            if (!c.recv_from(i, &M[(size_t) i * N], (size_t) N * sizeof(int64_t))) {
                return false;
            }
        }
    } else if (!c.send_to(0, sb.data(), (size_t) N * sizeof(int64_t))) {
        return false;
    }
    return N == 1 || c.broadcast(M.data(), M.size() * sizeof(int64_t));
}

bool ep_all_to_all_v_group(tp_comm & c, collective_group & g, const void * send, const std::vector<int64_t> & sb, void * recv, size_t recv_capacity, std::vector<int64_t> & rb, std::vector<int64_t> * matrix) {
    a2a_timer timer;
    const int N = c.n_ranks(), me = c.rank();
    if ((int) sb.size() != N || g.world() != N || g.rank() != me) {
        return false;
    }
    for (int64_t b : sb) {
        if (b < 0) {
            return false;
        }
    }
    std::vector<int64_t> M;
    if (!ep_exchange_matrix(c, sb, M)) {
        return false;
    }
    rb.assign(N, 0);
    int64_t inbox = 0;
    for (int s = 0; s < N; ++s) {
        rb[s] = M[(size_t) s * N + me];
        inbox += rb[s];
    }
    if ((size_t) inbox > recv_capacity) {
        return false;
    }
    if (matrix) {
        *matrix = M;
    }
    return g.all_to_all_v(send, sb.data(), recv, rb.data());
}

bool ep_all_to_all_v(tp_comm & c, const void * send, const std::vector<int64_t> & sb, std::vector<uint8_t> & recv, std::vector<int64_t> & rb, std::vector<int64_t> * matrix) {
    a2a_timer timer;
    const int N = c.n_ranks(), me = c.rank();
    if ((int) sb.size() != N) {
        return false;
    }
    for (int64_t b : sb) {
        if (b < 0) {
            return false;
        }
    }
    if (N > 1 && ep_direct_links(c) && !getenv("LLAMA_EP_A2A_RELAY")) {
        g_a2a_direct++;
        return ep_all_to_all_direct(c, send, sb, recv, rb, matrix);
    }
    g_a2a_relayed++;
    std::vector<int64_t> M((size_t) N * N, 0);
    // 1. the byte matrix: leaves send their row to rank 0, rank 0 broadcasts the whole matrix (every rank learns every rank's load)
    if (me == 0) {
        std::copy(sb.begin(), sb.end(), M.begin());
        for (int i = 1; i < N; ++i) {
            if (!c.recv_from(i, &M[(size_t) i * N], (size_t) N * sizeof(int64_t))) {
                return false;
            }
        }
    } else if (!c.send_to(0, sb.data(), (size_t) N * sizeof(int64_t))) {
        return false;
    }
    if (N > 1 && !c.broadcast(M.data(), M.size() * sizeof(int64_t))) {
        return false;
    }
    for (int s = 0; s < N; ++s) {
        int64_t tot = 0;
        for (int d = 0; d < N; ++d) {
            tot += M[(size_t) s * N + d];
        }
        // a rank's declared row must be what it sends: guards a desynchronised group
        if (s == me && tot != std::accumulate(sb.begin(), sb.end(), (int64_t) 0)) {
            return false;
        }
    }
    auto inbox_bytes = [&](int d) { int64_t t = 0; for (int s = 0; s < N; ++s) { t += M[(size_t) s * N + d]; } return t; };
    // 2. payloads through rank 0
    if (me == 0) {
        std::vector<std::vector<uint8_t>> from(N);
        std::vector<int64_t> row_total(N, 0);
        for (int s = 0; s < N; ++s) {
            for (int d = 0; d < N; ++d) {
                row_total[s] += M[(size_t) s * N + d];
            }
        }
        for (int s = 1; s < N; ++s) {
            from[s].resize((size_t) row_total[s]);
            if (row_total[s] > 0 && !c.recv_from(s, from[s].data(), (size_t) row_total[s])) {
                return false;
            }
        }
        auto src_ptr = [&](int s) -> const uint8_t * { return s == 0 ? (const uint8_t *) send : from[s].data(); };
        std::vector<uint8_t> box;
        for (int d = N - 1; d >= 0; --d) {   // leaves first, the own inbox last (the loop order does not affect the bytes)
            box.assign((size_t) inbox_bytes(d), 0);
            size_t w = 0;
            for (int s = 0; s < N; ++s) {
                size_t off = 0;
                for (int d2 = 0; d2 < d; ++d2) {
                    off += (size_t) M[(size_t) s * N + d2];
                }
                const size_t n = (size_t) M[(size_t) s * N + d];
                if (n) {
                    memcpy(box.data() + w, src_ptr(s) + off, n);
                }
                w += n;
            }
            if (d == 0) {
                recv.swap(box);
            } else if (!box.empty() && !c.send_to(d, box.data(), box.size())) {
                return false;
            }
        }
    } else {
        const int64_t tot = std::accumulate(sb.begin(), sb.end(), (int64_t) 0);
        if (tot > 0 && !c.send_to(0, send, (size_t) tot)) {
            return false;
        }
        recv.assign((size_t) inbox_bytes(me), 0);
        if (!recv.empty() && !c.recv_from(0, recv.data(), recv.size())) {
            return false;
        }
    }
    rb.assign(N, 0);
    for (int s = 0; s < N; ++s) {
        rb[s] = M[(size_t) s * N + me];
    }
    if (matrix) {
        *matrix = M;
    }
    return true;
}

// Rank 0 may do long non-collective work between two gathers (the export writes the non-expert tensors, tens of GB, alone), while a leaf has nothing to do for those tensors and
// reaches the next gather at once. A leaf that sent its shard then would sit in send() with unread bytes in flight, and the kernel gives up on that after TCP_USER_TIMEOUT (15 s): the
// M8 ring export died that way after 154 s. So the leaf first waits, idle, for a one byte "ready" from rank 0; an idle wait is bounded by the dead-peer checks (keepalive, EOF), not by that
// timeout, and `ready_timeout_ms` bounds it for a rank 0 that is alive but stuck (default 1 h, LLAMA_EP_GATHER_READY_S).
static int ep_gather_ready_ms() {
    const char * e = getenv("LLAMA_EP_GATHER_READY_S");
    const long s = e ? atol(e) : 3600;
    return (int) std::min<long>(std::max<long>(s, 1), 24 * 3600) * 1000;
}

bool ep_gather_shards(tp_comm & c, const ep_layout & lay, const void * shard, size_t bpe, std::vector<uint8_t> * full) {
    if (lay.n_ranks == 1) {
        if (full) { full->assign((const uint8_t *) shard, (const uint8_t *) shard + (size_t) lay.count(0) * bpe); }
        return true;
    }
    if (lay.rank != 0) {
        if (full) { full->clear(); }
        uint8_t ready = 0;
        if (!c.recv_from(0, &ready, 1, ep_gather_ready_ms())) { return false; }
        return c.send_to(0, shard, (size_t) lay.n_local() * bpe);
    }
    std::vector<std::vector<uint8_t>> shards(lay.n_ranks);
    shards[0].assign((const uint8_t *) shard, (const uint8_t *) shard + (size_t) lay.count(0) * bpe);
    for (int r = 1; r < lay.n_ranks; ++r) {   // one leaf at a time: only the leaf being read has bytes in flight
        const uint8_t ready = 1;
        if (!c.send_to(r, &ready, 1)) { return false; }
        shards[r].resize((size_t) lay.count(r) * bpe);
        if (!shards[r].empty() && !c.recv_from(r, shards[r].data(), shards[r].size())) {
            return false;
        }
    }
    if (full) { *full = ep_unshard_bytes(shards, bpe, lay); }
    return true;
}

// ---- state ---------------------------------------------------------------------------------------------------------------

ep_state::ep_state(const ep_layout & lay, tp_comm * comm_, ep_mode m) : layout(lay), mode(m), comm(comm_), rows_acc((size_t) lay.n_ranks, 0) {
    if (const char * b = getenv("LLAMA_EP_BLOCK_ROWS")) { block_rows = std::max(0, atoi(b)); }
    if (const char * k = getenv("LLAMA_EP_PAD_SKIP")) { pad_skip = atoi(k) != 0; }
}
ep_state::~ep_state() = default;

ep_site * ep_state::site(int layer) {
    std::lock_guard<std::mutex> lk(mu);
    auto & p = sites[layer];
    if (!p) {
        p = std::make_unique<ep_site>();
        p->st    = this;
        p->layer = layer;
    }
    return p.get();
}

void ep_state::fail(const std::string & why) {
    {
        std::lock_guard<std::mutex> lk(mu);
        if (err.empty()) {
            err = why;
            fprintf(stderr, "[ep rank %d] %s\n", layout.rank, why.c_str());
        }
    }
    failed.store(true);
    if (comm)    { comm->abort(why.c_str()); }
    if (dp_comm) { dp_comm->abort(why.c_str()); }
}

std::string ep_state::error() const {
    std::lock_guard<std::mutex> lk(mu);
    return err;
}

void ep_state::note_rows(const std::vector<int64_t> & per_rank) {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < per_rank.size() && i < rows_acc.size(); ++i) {
        rows_acc[i] += per_rank[i];
    }
}

std::vector<int64_t> ep_state::take_rows_per_rank() {
    std::lock_guard<std::mutex> lk(mu);
    std::vector<int64_t> r = rows_acc;
    std::fill(rows_acc.begin(), rows_acc.end(), 0);
    return r;
}

int64_t ep_cap_rows(const ep_state * st, int64_t T, int64_t K) {
    const int64_t base = st->cap_rows > 0 ? st->cap_rows : (int64_t) st->layout.n_ranks * T * K;
    // compact layout: every local expert may add up to block_rows - 1 padding rows to the live rows
    return st->block_rows > 0 ? base + st->layout.n_local() * (st->block_rows - 1) : base;
}

static int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- custom ops --------------------------------------------------------------------------------------------------------------

static bool f32c(const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); }

// one all-to-all through the site's communicator, with accounting
static bool ep_xchg(ep_state * st, const void * send, const std::vector<int64_t> & sb, std::vector<uint8_t> & recv, std::vector<int64_t> & rb, std::vector<int64_t> * matrix = nullptr) {
    const int64_t t0 = now_us();
    const bool ok = ep_all_to_all_v(*st->comm, send, sb, recv, rb, matrix);
    st->us_comm += now_us() - t0;
    st->n_a2a++;
    if (!ok) {
        st->fail("all-to-all failed: " + st->comm->last_error());
    }
    return ok;
}

// rows travelling pair -> owner: `row_of(p)` is the D floats of pair p; with_id appends the global expert id as a float. Fills the plan when `build_plan`.
static bool ep_send_to_owner(ep_site * s, const std::function<const float *(int64_t)> & row_of, const int32_t * gid, bool with_id, std::vector<uint8_t> & recv, std::vector<int64_t> & rb,
                             std::vector<int64_t> * matrix) {
    ep_state * st = s->st;
    const int64_t D = s->D, P = s->T * s->K, rowf = D + (with_id ? 1 : 0);
    const int N = st->layout.n_ranks;
    std::vector<float> buf((size_t) P * rowf);
    for (int64_t i = 0; i < P; ++i) {
        const int64_t p = s->send_pair[i];
        memcpy(&buf[(size_t) i * rowf], row_of(p), (size_t) D * sizeof(float));
        if (with_id) {
            buf[(size_t) i * rowf + D] = (float) gid[p];
        }
    }
    std::vector<int64_t> sb(N);
    for (int d = 0; d < N; ++d) {
        sb[d] = s->send_cnt[d] * rowf * (int64_t) sizeof(float);
    }
    return ep_xchg(st, buf.data(), sb, recv, rb, matrix);
}

// rows travelling owner -> origin: `rows` holds the received rows in receive order (D floats each); the result holds one row per pair in PAIR order
static bool ep_send_to_origin(ep_site * s, const float * rows, std::vector<float> & pair_rows) {
    ep_state * st = s->st;
    const int64_t D = s->D, P = s->T * s->K;
    const int N = st->layout.n_ranks;
    std::vector<int64_t> sb(N), rb;
    for (int r = 0; r < N; ++r) {
        sb[r] = s->recv_cnt[r] * D * (int64_t) sizeof(float);
    }
    std::vector<uint8_t> recv;
    if (!ep_xchg(st, rows, sb, recv, rb)) {
        return false;
    }
    for (int d = 0; d < N; ++d) {
        if (rb[d] != s->send_cnt[d] * D * (int64_t) sizeof(float)) {
            st->fail("all-to-all: the returned row count does not match what was sent (desynchronised group)");
            return false;
        }
    }
    pair_rows.assign((size_t) P * D, 0.0f);
    const float * in = (const float *) recv.data();
    for (int64_t i = 0; i < P; ++i) {
        memcpy(&pair_rows[(size_t) s->send_pair[i] * D], in + (size_t) i * D, (size_t) D * sizeof(float));
    }
    return true;
}

// ---- sort-and-compact layout (ep_state::block_rows > 0) ----------------------------------------------------------------------------------------
// The received rows (arrival order: by source rank, then the sender's order) are sorted by LOCAL expert (stable: the rows of one expert keep their arrival order) and every expert's extent
// is padded up to a multiple of `block_rows`. recv_slot[j] = where received row j lives in the [D, cap] buffer; slot_expert[i] = the local expert of slot i (padding slots carry their block's
// expert; they hold zero rows, so they add exactly zero to every gradient). Returns false when the compact extent does not fit the buffer.
static bool ep_build_compact_plan(ep_site * s, int64_t cap, int64_t B) {
    ep_state * st = s->st;
    const int64_t nl = st->layout.n_local();
    std::vector<int64_t> cnt((size_t) nl, 0);
    for (int64_t j = 0; j < s->n_recv; ++j) { cnt[(size_t) st->layout.local(s->recv_gid[j])]++; }
    std::vector<int64_t> off((size_t) nl + 1, 0);
    for (int64_t e = 0; e < nl; ++e) {
        // padded extent of expert e: its rows rounded up to whole blocks (mutant: the rounding is off by one, a full block spills into the next expert's rows)
        const int64_t ext = st->mutant == EP_MUTANT_BLOCK_OFF_BY_ONE ? std::max<int64_t>(0, (cnt[(size_t) e] + B - 2) / B) * B : ((cnt[(size_t) e] + B - 1) / B) * B;
        off[(size_t) e + 1] = off[(size_t) e] + ext;
    }
    s->n_pad = off[(size_t) nl];
    if (s->n_pad > cap) {
        return false;
    }
    s->slot_expert.assign((size_t) s->n_pad, 0);
    for (int64_t e = 0; e < nl; ++e) {
        for (int64_t i = off[(size_t) e]; i < off[(size_t) e + 1]; ++i) { s->slot_expert[(size_t) i] = (int32_t) e; }
    }
    std::vector<int64_t> fill((size_t) nl, 0);
    s->recv_slot.assign((size_t) s->n_recv, 0);
    for (int64_t j = 0; j < s->n_recv; ++j) {
        const int64_t e = st->layout.local(s->recv_gid[j]);
        int64_t slot = off[(size_t) e] + fill[(size_t) e]++;
        if (slot >= s->n_pad) { slot = s->n_pad - 1; }   // only reachable with a mutant: the plan stays memory safe, the result is wrong
        s->recv_slot[(size_t) j] = (int32_t) slot;
    }
    return true;
}

// rows of the compact buffer -> received order (what the all-to-all back to the origins sends). Mutant WRONG_SORT_INV: the inverse permutation is wrong for every odd row.
static void ep_compact_to_recv_order(const ep_site * s, const float * buf, std::vector<float> & out) {
    out.assign((size_t) s->n_recv * s->D, 0.0f);
    for (int64_t j = 0; j < s->n_recv; ++j) {
        int64_t slot = s->recv_slot[(size_t) j];
        if (s->st->mutant == EP_MUTANT_WRONG_SORT_INV && (j & 1) && j + 1 < s->n_recv) { slot = s->recv_slot[(size_t) j + 1]; }
        memcpy(&out[(size_t) j * s->D], buf + (size_t) slot * s->D, (size_t) s->D * sizeof(float));
    }
}

static void ep_dispatch_cb(ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) { return; }
    ep_site * s = (ep_site *) ud;
    ep_state * st = s->st;
    const ggml_tensor * x = dst->src[0], * ids = dst->src[1];
    GGML_ASSERT(f32c(x) && ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && ids->ne[1] == x->ne[1] && dst->ne[0] == x->ne[0]);
    memset(dst->data, 0, ggml_nbytes(dst));
    s->n_recv = 0;
    if (st->failed.load()) { return; }
    const int N = st->layout.n_ranks;
    s->D = x->ne[0]; s->T = x->ne[1]; s->K = ids->ne[0]; s->cap = dst->ne[1];
    const int32_t * id = (const int32_t *) ids->data;
    const int64_t P = s->T * s->K;
    s->send_cnt.assign(N, 0);
    for (int64_t p = 0; p < P; ++p) {
        if (id[p] < 0 || id[p] >= st->layout.n_expert) {
            st->fail("expert id " + std::to_string(id[p]) + " out of range [0, " + std::to_string(st->layout.n_expert) + ")");
            return;
        }
        s->send_cnt[st->layout.owner(id[p])]++;
    }
    std::vector<int64_t> pos(N, 0);
    for (int d = 1; d < N; ++d) { pos[d] = pos[d - 1] + s->send_cnt[d - 1]; }
    s->send_pair.assign((size_t) P, 0);
    for (int64_t p = 0; p < P; ++p) { s->send_pair[pos[st->layout.owner(id[p])]++] = (int32_t) p; }
    const float * xd = (const float *) x->data;
    std::vector<uint8_t> recv;
    std::vector<int64_t> rb, M;
    if (!ep_send_to_owner(s, [&](int64_t p) { return xd + (p / s->K) * s->D; }, id, true, recv, rb, &M)) { return; }
    const int64_t rowb = (s->D + 1) * (int64_t) sizeof(float);
    s->recv_cnt.assign(N, 0);
    s->n_recv = 0;
    for (int r = 0; r < N; ++r) {
        s->recv_cnt[r] = rb[r] / rowb;
        s->n_recv += s->recv_cnt[r];
    }
    if (s->n_recv > s->cap) {
        st->fail("expert parallel: " + std::to_string(s->n_recv) + " rows routed to this rank exceed the receive capacity " + std::to_string(s->cap) + " (layer " + std::to_string(s->layer) +
                 "); raise cap_rows (0 = the worst case N*T*K)");
        s->n_recv = 0;
        return;
    }
    const float * in = (const float *) recv.data();
    float * out = (float *) dst->data;
    s->recv_gid.assign((size_t) s->n_recv, 0);
    for (int64_t j = 0; j < s->n_recv; ++j) {
        s->recv_gid[j] = (int32_t) in[(size_t) j * (s->D + 1) + s->D];
    }
    s->recv_slot.clear();
    s->slot_expert.clear();
    s->n_pad = 0;
    if (st->block_rows > 0) {
        // Few rows per expert (a small batch): block padding of up to n_local experts can exceed the legacy worst-case extent. The compact layout must never process MORE rows than the legacy one
        // (cap minus the extra rows the compact buffer reserved for padding), so such a call is laid out with blocks of one row (no padding at all; the grouped kernels are not asked for blocks
        // there anyway: the batch is too small to fill them).
        const int64_t nominal = s->cap - st->layout.n_local() * (st->block_rows - 1);
        bool planned = ep_build_compact_plan(s, s->cap, st->block_rows);
        if (planned && s->n_pad > nominal) { planned = ep_build_compact_plan(s, s->cap, 1); }
        if (!planned) {
            st->fail("expert parallel: the compact expert layout needs " + std::to_string(s->n_pad) + " rows (live rows plus block padding) but the buffer holds " + std::to_string(s->cap) + " (layer " +
                     std::to_string(s->layer) + "); raise cap_rows");
            s->n_recv = 0;
            return;
        }
        for (int64_t j = 0; j < s->n_recv; ++j) {
            memcpy(out + (size_t) s->recv_slot[(size_t) j] * s->D, in + (size_t) j * (s->D + 1), (size_t) s->D * sizeof(float));
        }
    } else {
        for (int64_t j = 0; j < s->n_recv; ++j) {
            memcpy(out + (size_t) j * s->D, in + (size_t) j * (s->D + 1), (size_t) s->D * sizeof(float));
        }
    }
    std::vector<int64_t> per_rank(N, 0);
    for (int d = 0; d < N; ++d) {
        for (int src = 0; src < N; ++src) { per_rank[d] += M[(size_t) src * N + d] / rowb; }
    }
    st->note_rows(per_rank);
    st->rows_live += s->n_recv;
    // legacy layout: the expert kernels run over the whole [D, cap] buffer. Compact layout: over the blocks only when the tail slots are skipped (host expert weights), else over everything too
    st->rows_processed += (st->block_rows > 0 && s->skip_tail) ? s->n_pad : s->cap;
    s->calls++;
}

static void ep_dispatch_ids_cb(ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) { return; }
    ep_site * s = (ep_site *) ud;
    ep_state * st = s->st;
    int32_t * out = (int32_t *) dst->data;
    memset(out, 0, ggml_nbytes(dst));
    if (st->failed.load()) { return; }
    GGML_ASSERT(dst->ne[1] == s->cap || s->n_recv == 0);
    const int64_t nl = st->layout.n_local();
    if (st->block_rows > 0) {
        // compact: slot i belongs to the expert of its block; the slots past the last block are skipped by the expert kernels (-1) when the weights are host tensors, else they run as expert 0
        for (int64_t i = 0; i < dst->ne[1]; ++i) { out[i] = i < s->n_pad ? s->slot_expert[(size_t) i] : (s->skip_tail ? -1 : 0); }
        if (st->mutant == EP_MUTANT_WRONG_REMAP) { for (int64_t i = 0; i < s->n_pad; ++i) { out[i] = (int32_t) ((out[i] + 1) % nl); } }
        return;
    }
    for (int64_t j = 0; j < s->n_recv; ++j) {
        int64_t l = st->layout.local(s->recv_gid[j]);
        if (st->mutant == EP_MUTANT_WRONG_REMAP) { l = (l + 1) % nl; }
        out[j] = (int32_t) l;
    }
}

// [D, cap] results of the local experts -> [D, K, T] at the origin
static void ep_combine_cb(ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) { return; }
    ep_site * s = (ep_site *) ud;
    ep_state * st = s->st;
    const ggml_tensor * y = dst->src[0];
    GGML_ASSERT(f32c(y) && y->ne[0] == dst->ne[0]);
    memset(dst->data, 0, ggml_nbytes(dst));
    if (st->failed.load()) { return; }
    GGML_ASSERT(dst->ne[0] == s->D && dst->ne[1] * dst->ne[2] == s->T * s->K);
    std::vector<float> pair_rows, ordered;
    const float * yrows = (const float *) y->data;
    if (st->block_rows > 0) { ep_compact_to_recv_order(s, yrows, ordered); yrows = ordered.data(); }
    if (!ep_send_to_origin(s, yrows, pair_rows)) { return; }
    memcpy(dst->data, pair_rows.data(), pair_rows.size() * sizeof(float));
}

// backward of dispatch: [D, cap] gradient of the received rows -> [D, T] gradient of x (rows come back to the origin, summed over the slots)
static void ep_dispatch_bwd_cb(ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) { return; }
    ep_site * s = (ep_site *) ud;
    ep_state * st = s->st;
    memset(dst->data, 0, ggml_nbytes(dst));
    if (st->failed.load() || st->mutant == EP_MUTANT_NO_BACKWARD_A2A) { return; }
    const ggml_tensor * g = dst->src[0];
    GGML_ASSERT(f32c(g) && dst->ne[0] == s->D && dst->ne[1] == s->T);
    std::vector<float> pair_rows, ordered;
    const float * grows = (const float *) g->data;
    if (st->block_rows > 0) { ep_compact_to_recv_order(s, grows, ordered); grows = ordered.data(); }
    if (!ep_send_to_origin(s, grows, pair_rows)) { return; }
    float * out = (float *) dst->data;
    for (int64_t t = 0; t < s->T; ++t) {
        for (int64_t k = 0; k < s->K; ++k) {
            const float * r = &pair_rows[(size_t) (t * s->K + k) * s->D];
            for (int64_t d = 0; d < s->D; ++d) {
                out[(size_t) t * s->D + d] += r[d];
            }
        }
    }
}

// backward of combine: [D, K, T] gradient of the combined rows -> [D, cap] gradient of the local expert results (rows go to the owners)
static void ep_combine_bwd_cb(ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) { return; }
    ep_site * s = (ep_site *) ud;
    ep_state * st = s->st;
    memset(dst->data, 0, ggml_nbytes(dst));
    if (st->failed.load() || st->mutant == EP_MUTANT_NO_BACKWARD_A2A) { return; }
    const ggml_tensor * g = dst->src[0];
    GGML_ASSERT(f32c(g) && g->ne[0] == s->D);
    const float * gd = (const float *) g->data;
    std::vector<uint8_t> recv;
    std::vector<int64_t> rb;
    if (!ep_send_to_owner(s, [&](int64_t p) { return gd + (size_t) p * s->D; }, nullptr, false, recv, rb, nullptr)) { return; }
    const int N = st->layout.n_ranks;
    int64_t n = 0;
    for (int r = 0; r < N; ++r) {
        if (rb[r] != s->recv_cnt[r] * s->D * (int64_t) sizeof(float)) {
            st->fail("all-to-all backward: the received row count does not match the forward plan (desynchronised group)");
            return;
        }
        n += s->recv_cnt[r];
    }
    if ((size_t) n * s->D * sizeof(float) > recv.size() || (size_t) n * s->D * sizeof(float) > ggml_nbytes(dst)) {
        st->fail("all-to-all backward: received buffer smaller than the forward plan");
        return;
    }
    if (st->block_rows > 0) {
        GGML_ASSERT(n == s->n_recv && (size_t) s->n_pad * s->D * sizeof(float) <= ggml_nbytes(dst));
        float * out = (float *) dst->data;
        const float * in = (const float *) recv.data();
        for (int64_t j = 0; j < n; ++j) {
            memcpy(out + (size_t) s->recv_slot[(size_t) j] * s->D, in + (size_t) j * s->D, (size_t) s->D * sizeof(float));
        }
        return;
    }
    memcpy(dst->data, recv.data(), (size_t) n * s->D * sizeof(float));
}

// gather mode: all-gather by all-reduce of a zero padded block (the adds are x + 0: exact), reduce-scatter = all-reduce + own slice
static bool ep_allreduce(ep_state * st, float * d, size_t n) {
    if (!st->comm->wire_f32()) {
        st->fail("expert parallel needs the F32 wire (the group runs F16)");
        return false;
    }
    const int64_t t0 = now_us();
    const bool ok = st->comm->allreduce_sum_f16(d, n);
    st->us_comm += now_us() - t0;
    st->n_a2a++;
    if (!ok) {
        st->fail("all-reduce failed: " + st->comm->last_error());
    }
    return ok;
}

// the dimension along which the gathered tensor is N times the source (the last non-trivial one)
static int ep_cat_dim(const ggml_tensor * dst, const ggml_tensor * src, int N) {
    for (int i = GGML_MAX_DIMS - 1; i >= 0; --i) {
        if (dst->ne[i] != src->ne[i]) {
            GGML_ASSERT(dst->ne[i] == N * src->ne[i]);
            for (int j = i + 1; j < GGML_MAX_DIMS; ++j) { GGML_ASSERT(src->ne[j] == 1); }
            return i;
        }
    }
    GGML_ABORT("ep_gather: shapes equal");
}

static void ep_gather_cb(ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) { return; }
    ep_site * s = (ep_site *) ud;
    ep_state * st = s->st;
    const ggml_tensor * x = dst->src[0];
    const int N = st->layout.n_ranks, me = st->layout.rank;
    ep_cat_dim(dst, x, N);
    const size_t n = (size_t) ggml_nelements(x);
    std::vector<float> buf((size_t) ggml_nelements(dst), 0.0f);
    if (x->type == GGML_TYPE_I32) {
        const int32_t * xi = (const int32_t *) x->data;
        for (size_t i = 0; i < n; ++i) { buf[(size_t) me * n + i] = (float) xi[i]; }
    } else {
        GGML_ASSERT(f32c(x));
        memcpy(&buf[(size_t) me * n], x->data, n * sizeof(float));
    }
    if (st->failed.load() || !ep_allreduce(st, buf.data(), buf.size())) {
        memset(dst->data, 0, ggml_nbytes(dst));
        return;
    }
    if (dst->type == GGML_TYPE_I32) {
        int32_t * o = (int32_t *) dst->data;
        for (size_t i = 0; i < buf.size(); ++i) { o[i] = (int32_t) buf[i]; }
    } else {
        memcpy(dst->data, buf.data(), buf.size() * sizeof(float));
    }
}

// all-reduce (sum) of an [.., N*T] tensor, then this rank's [.., T] slice
static void ep_slice_sum_cb(ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) { return; }
    ep_site * s = (ep_site *) ud;
    ep_state * st = s->st;
    const ggml_tensor * y = dst->src[0];
    GGML_ASSERT(f32c(y));
    const int N = st->layout.n_ranks, me = st->layout.rank;
    ep_cat_dim(y, dst, N);
    const size_t n = (size_t) ggml_nelements(dst);
    std::vector<float> buf((const float *) y->data, (const float *) y->data + (size_t) ggml_nelements(y));
    // mutant: the backward of the gather skips the reduction (the dispatch gradients of the other ranks never arrive); the same callback is the forward reduce-scatter,
    // which the mutant must NOT touch (it only has a backward role when it is the gather's gradient). The node name tells which.
    const bool is_bwd = strstr(dst->name, "bwd") != nullptr;
    if (st->failed.load() || (!(is_bwd && st->mutant == EP_MUTANT_NO_BACKWARD_A2A) && !ep_allreduce(st, buf.data(), buf.size()))) {
        memset(dst->data, 0, ggml_nbytes(dst));
        return;
    }
    memcpy(dst->data, &buf[(size_t) me * n], n * sizeof(float));
}

// gather mode: global ids -> this rank's local ids (non-owned: 0) and the owned mask
static void ep_local_ids_cb(ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) { return; }
    ep_state * st = ((ep_site *) ud)->st;
    const ggml_tensor * ids = dst->src[0];
    const int32_t * id = (const int32_t *) ids->data;
    int32_t * o = (int32_t *) dst->data;
    const int64_t nl = st->layout.n_local();
    for (int64_t i = 0; i < ggml_nelements(ids); ++i) {
        if (id[i] >= 0 && id[i] < st->layout.n_expert && st->layout.owner(id[i]) == st->layout.rank) {
            int64_t l = st->layout.local(id[i]);
            if (st->mutant == EP_MUTANT_WRONG_REMAP) { l = (l + 1) % nl; }
            o[i] = (int32_t) l;
        } else {
            o[i] = 0;
        }
    }
}

static void ep_owned_mask_cb(ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) { return; }
    ep_state * st = ((ep_site *) ud)->st;
    const ggml_tensor * ids = dst->src[0];
    const int32_t * id = (const int32_t *) ids->data;
    float * o = (float *) dst->data;
    for (int64_t i = 0; i < ggml_nelements(ids); ++i) {
        o[i] = (id[i] >= 0 && id[i] < st->layout.n_expert && st->layout.owner(id[i]) == st->layout.rank) ? 1.0f : 0.0f;
    }
}

// ---- builders and backwards ---------------------------------------------------------------------------------------------------

static ggml_tensor * ep_node(ggml_context * ctx, enum ggml_type type, const int64_t * ne, std::initializer_list<ggml_tensor *> srcs, ggml_custom_op_t fn, ep_site * s, const char * name) {
    std::vector<ggml_tensor *> args(srcs);
    ggml_tensor * r = ggml_custom_4d(ctx, type, ne[0], ne[1], ne[2], ne[3], args.data(), (int) args.size(), fn, 1, s);
    ggml_set_name(r, name);
    return r;
}

static ggml_tensor * ep_dispatch_backward(ggml_context * ctx, ggml_tensor * node, ggml_tensor * grad, int src_idx, void * ud) {
    if (src_idx != 0) { return nullptr; }
    ep_site * s = (ep_site *) ud;
    grad = ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
    const int64_t ne[4] = { node->src[0]->ne[0], node->src[0]->ne[1], 1, 1 };
    return ep_node(ctx, GGML_TYPE_F32, ne, { grad }, ep_dispatch_bwd_cb, s, "ep_dispatch_bwd");
}

static ggml_tensor * ep_combine_backward(ggml_context * ctx, ggml_tensor * node, ggml_tensor * grad, int src_idx, void * ud) {
    if (src_idx != 0) { return nullptr; }
    ep_site * s = (ep_site *) ud;
    grad = ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
    const int64_t ne[4] = { node->src[0]->ne[0], node->src[0]->ne[1], 1, 1 };
    return ep_node(ctx, GGML_TYPE_F32, ne, { grad }, ep_combine_bwd_cb, s, "ep_combine_bwd");
}

// gather <-> reduce-scatter are each other's backward
static ggml_tensor * ep_gather_backward(ggml_context * ctx, ggml_tensor * node, ggml_tensor * grad, int src_idx, void * ud) {
    if (src_idx != 0) { return nullptr; }
    ep_site * s = (ep_site *) ud;
    grad = ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
    return ep_node(ctx, GGML_TYPE_F32, node->src[0]->ne, { grad }, ep_slice_sum_cb, s, "ep_slice_sum_bwd");
}

static ggml_tensor * ep_slice_sum_backward(ggml_context * ctx, ggml_tensor * node, ggml_tensor * grad, int src_idx, void * ud) {
    if (src_idx != 0) { return nullptr; }
    ep_site * s = (ep_site *) ud;
    grad = ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
    return ep_node(ctx, GGML_TYPE_F32, node->src[0]->ne, { grad }, ep_gather_cb, s, "ep_gather_bwd");
}

static void ep_register_backwards() {
    static std::once_flag once;
    std::call_once(once, [] {
        ggml_custom_op_register_backward(ep_dispatch_cb, ep_dispatch_backward);
        ggml_custom_op_register_backward(ep_combine_cb, ep_combine_backward);
        ggml_custom_op_register_backward(ep_gather_cb, ep_gather_backward);
        ggml_custom_op_register_backward(ep_slice_sum_cb, ep_slice_sum_backward);
    });
}

ggml_tensor * ep_dispatch(ggml_context * ctx, ep_state * st, ggml_tensor * x, ggml_tensor * ids, int layer) {
    GGML_ASSERT(st && st->active() && x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    ep_register_backwards();
    x   = ggml_is_contiguous(x) ? x : ggml_cont(ctx, x);
    ids = ggml_is_contiguous(ids) ? ids : ggml_cont(ctx, ids);
    const int64_t ne[4] = { x->ne[0], ep_cap_rows(st, x->ne[1], ids->ne[0]), 1, 1 };
    return ep_node(ctx, GGML_TYPE_F32, ne, { x, ids }, ep_dispatch_cb, st->site(layer), "ep_dispatch");
}

ggml_tensor * ep_dispatch_ids(ggml_context * ctx, ep_state * st, ggml_tensor * rows, int layer) {
    const int64_t ne[4] = { 1, rows->ne[1], 1, 1 };
    return ep_node(ctx, GGML_TYPE_I32, ne, { rows }, ep_dispatch_ids_cb, st->site(layer), "ep_dispatch_ids");
}

ggml_tensor * ep_combine(ggml_context * ctx, ep_state * st, ggml_tensor * y, int64_t K, int64_t T, int layer) {
    GGML_ASSERT(st && st->active() && y->type == GGML_TYPE_F32);
    ep_register_backwards();
    y = ggml_is_contiguous(y) ? y : ggml_cont(ctx, y);
    const int64_t ne[4] = { y->ne[0], K, T, 1 };
    return ep_node(ctx, GGML_TYPE_F32, ne, { y }, ep_combine_cb, st->site(layer), "ep_combine");
}

// dim: the dimension that grows N times (-1: the last non-trivial one; a one-token graph needs it explicit, its token dimension has extent 1)
static ggml_tensor * ep_gather_after(ggml_context * ctx, ep_state * st, ggml_tensor * x, ggml_tensor * after, int layer, int dim = -1) {
    GGML_ASSERT(st && st->active());
    ep_register_backwards();
    x = ggml_is_contiguous(x) ? x : ggml_cont(ctx, x);
    int64_t ne[4] = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
    int d = GGML_MAX_DIMS - 1;
    while (d > 0 && ne[d] == 1) { --d; }
    if (dim >= 0) { d = dim; }
    ne[d] *= st->layout.n_ranks;
    const enum ggml_type ty = x->type;
    GGML_ASSERT(ty == GGML_TYPE_F32 || ty == GGML_TYPE_I32);
    if (after) {
        return ep_node(ctx, ty, ne, { x, after }, ep_gather_cb, st->site(layer), "ep_gather");
    }
    return ep_node(ctx, ty, ne, { x }, ep_gather_cb, st->site(layer), "ep_gather");
}

ggml_tensor * ep_gather(ggml_context * ctx, ep_state * st, ggml_tensor * x, int layer) { return ep_gather_after(ctx, st, x, nullptr, layer); }

ggml_tensor * ep_reduce_scatter(ggml_context * ctx, ep_state * st, ggml_tensor * y_all, int layer) {
    GGML_ASSERT(st && st->active() && y_all->type == GGML_TYPE_F32);
    ep_register_backwards();
    y_all = ggml_is_contiguous(y_all) ? y_all : ggml_cont(ctx, y_all);
    int64_t ne[4] = { y_all->ne[0], y_all->ne[1], y_all->ne[2], y_all->ne[3] };
    int d = GGML_MAX_DIMS - 1;
    while (d > 0 && ne[d] == 1) { --d; }
    GGML_ASSERT(ne[d] % st->layout.n_ranks == 0);
    ne[d] /= st->layout.n_ranks;
    return ep_node(ctx, GGML_TYPE_F32, ne, { y_all }, ep_slice_sum_cb, st->site(layer), "ep_reduce_scatter");
}

// sum over the K slots of [D, K, T] (ascending slot), as the single process does
static ggml_tensor * sum_slots(ggml_context * ctx, ggml_tensor * e, int64_t D, int64_t K, int64_t T) {
    ggml_tensor * r = nullptr;
    for (int64_t k = 0; k < K; ++k) {
        ggml_tensor * v = ggml_view_2d(ctx, e, D, T, e->nb[2], (size_t) k * e->nb[1]);
        r = r ? ggml_add(ctx, r, v) : v;
    }
    return K == 1 ? ggml_cont(ctx, r) : r;
}

ggml_tensor * ep_moe_ffn(ggml_context * ctx, ep_state * st, const ep_moe_args & a) {
    const int64_t D = a.u->ne[0], T = a.u->ne[1], K = a.ids->ne[0];
    GGML_ASSERT(a.u->type == GGML_TYPE_F32 && a.ids->type == GGML_TYPE_I32 && a.ids->ne[1] == T && a.weights->ne[1] == K && a.weights->ne[2] == T);
    auto mm  = a.mm_id ? a.mm_id : [ctx](ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids) { return ggml_mul_mat_id(ctx, w, x, ids); };
    auto act = a.act ? a.act : [ctx](ggml_tensor * g, ggml_tensor * u) { return ggml_mul(ctx, ggml_silu(ctx, g), u); };
    ggml_tensor * u       = ggml_is_contiguous(a.u) ? a.u : ggml_cont(ctx, a.u);
    ggml_tensor * ids     = ggml_is_contiguous(a.ids) ? a.ids : ggml_cont(ctx, a.ids);
    ggml_tensor * weights = a.weights;

    if (!st || !st->active()) {
        ggml_tensor * cur  = ggml_reshape_3d(ctx, u, D, 1, T);
        ggml_tensor * up   = mm(a.up, cur, ids);
        ggml_tensor * gate = mm(a.gate, cur, ids);
        ggml_tensor * down = mm(a.down, act(gate, up), ids);                       // [D, K, T]
        return sum_slots(ctx, ggml_mul(ctx, down, weights), D, K, T);
    }
    GGML_ASSERT(a.up->ne[2] == st->layout.n_local() && a.gate->ne[2] == st->layout.n_local() && a.down->ne[2] == st->layout.n_local() &&
                "expert parallel: the expert tensors are not this rank's shard");
    if (st->mode == EP_MODE_A2A) {
        // the tail slots (past the last block) are skipped by MUL_MAT_ID (id -1) only where the kernel is known to: the CPU one, i.e. host expert weights; a GPU or an unplaced tensor keeps the
        // tail as padding rows of expert 0 (correct, not faster). LLAMA_EP_PAD_SKIP=0 forces that everywhere.
        st->site(a.layer)->skip_tail = st->pad_skip && st->block_rows > 0 && a.up->buffer && ggml_backend_buffer_is_host(a.up->buffer) && a.gate->buffer && ggml_backend_buffer_is_host(a.gate->buffer) &&
                                       a.down->buffer && ggml_backend_buffer_is_host(a.down->buffer);
        ggml_tensor * rows = ep_dispatch(ctx, st, u, ids, a.layer);                // [D, cap]
        ggml_tensor * idl  = ep_dispatch_ids(ctx, st, rows, a.layer);              // [1, cap] I32
        const int64_t cap  = rows->ne[1];
        ggml_tensor * cur  = ggml_reshape_3d(ctx, rows, D, 1, cap);
        ggml_tensor * up   = mm(a.up, cur, idl);
        ggml_tensor * gate = mm(a.gate, cur, idl);
        ggml_tensor * down = mm(a.down, act(gate, up), idl);                       // [D, 1, cap]
        ggml_tensor * exp  = ep_combine(ctx, st, ggml_reshape_2d(ctx, down, D, cap), K, T, a.layer);   // [D, K, T]
        if (st->mutant == EP_MUTANT_WRONG_WEIGHTS) { weights = ggml_scale(ctx, weights, 0.5f); }
        return sum_slots(ctx, ggml_mul(ctx, exp, weights), D, K, T);
    }
    // gather: every rank sees every token, computes its own experts, the partial outputs are summed
    ggml_tensor * xa   = ep_gather_after(ctx, st, u, nullptr, a.layer, 1);        // [D, N*T]
    ggml_tensor * idsa = ep_gather_after(ctx, st, ids, xa, a.layer, 1);             // [K, N*T] I32 (chained after xa: the collectives keep one order on every rank)
    ggml_tensor * wc   = ggml_is_contiguous(weights) ? weights : ggml_cont(ctx, weights);
    ggml_tensor * wa   = ep_gather_after(ctx, st, wc, idsa, a.layer, 2);            // [1, K, N*T]
    ep_site * s = st->site(a.layer);
    const int64_t NT = xa->ne[1];
    const int64_t ne_i[4] = { K, NT, 1, 1 }, ne_m[4] = { 1, K, NT, 1 };
    ggml_tensor * loc  = ep_node(ctx, GGML_TYPE_I32, ne_i, { idsa }, ep_local_ids_cb, s, "ep_local_ids");
    ggml_tensor * mask = ep_node(ctx, GGML_TYPE_F32, ne_m, { idsa }, ep_owned_mask_cb, s, "ep_owned_mask");
    ggml_tensor * cur  = ggml_reshape_3d(ctx, xa, D, 1, NT);
    ggml_tensor * up   = mm(a.up, cur, loc);
    ggml_tensor * gate = mm(a.gate, cur, loc);
    ggml_tensor * down = mm(a.down, act(gate, up), loc);                           // [D, K, NT]
    if (st->mutant == EP_MUTANT_WRONG_WEIGHTS) { wa = ggml_scale(ctx, wa, 0.5f); }
    ggml_tensor * part = sum_slots(ctx, ggml_mul(ctx, ggml_mul(ctx, down, wa), mask), D, K, NT);   // [D, NT]
    return ep_reduce_scatter(ctx, st, ggml_cont(ctx, part), a.layer);
}

// ---- optimizer hooks ----------------------------------------------------------------------------------------------------------

uint32_t ep_tensor_crc(const ggml_tensor * t) {
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    return tp_crc32c(0, buf.data(), buf.size());
}

static bool ep_reduce_bucket(ep_state * st, std::vector<float> & buf, bool replicated) {
    auto sum = [&](tp_comm * c) {
        if (!c->wire_f32()) {
            st->fail("expert parallel needs the F32 wire (the group runs F16)");
            return false;
        }
        if (!c->allreduce_sum_f16(buf.data(), buf.size())) {
            st->fail("gradient all-reduce failed: " + c->last_error());
            return false;
        }
        return true;
    };
    if (replicated && st->mutant != EP_MUTANT_NO_GRAD_REDUCE && st->active() && !sum(st->comm)) { return false; }
    if (st->dp_world > 1 && st->dp_comm && !(replicated && st->mutant == EP_MUTANT_NO_GRAD_REDUCE) && !sum(st->dp_comm)) { return false; }
    if (!(replicated ? false : st->mutant == EP_MUTANT_NO_GRAD_SCALE)) {
        const float inv = 1.0f / (float) st->world();
        for (float & v : buf) { v *= inv; }
    }
    return true;
}

bool ep_reduce_grads(struct ggml_tensor * const * grads, int n, void * ud) {
    ep_state * st = (ep_state *) ud;
    if (!st) { return false; }
    if (st->failed.load()) {
        fprintf(stderr, "[ep rank %d] refusing the optimizer step: the group failed: %s\n", st->layout.rank, st->error().c_str());
        return false;
    }
    std::vector<const ggml_tensor *> local;
    for (ggml_tensor * p : st->local_params) {
        ggml_tensor * g = st->opt ? ggml_opt_grad_acc(st->opt, p) : nullptr;
        if (!g) {
            st->fail("expert parallel: a local parameter has no gradient accumulator");
            return false;
        }
        local.push_back(g);
    }
    std::vector<int> repl_idx, local_idx;
    for (int i = 0; i < n; ++i) {
        (std::find(local.begin(), local.end(), grads[i]) != local.end() ? local_idx : repl_idx).push_back(i);
    }
    const size_t bucket = (size_t) 16 << 20;
    double repl_sq = 0.0, local_sq = 0.0;   // the squared norm of the reduced replicated gradient / of this rank's expert-local gradient
    for (int pass = 0; pass < 2; ++pass) {
        const bool replicated = pass == 0;
        const std::vector<int> & idx = replicated ? repl_idx : local_idx;
        size_t i = 0;
        while (i < idx.size()) {
            size_t total = 0;
            std::vector<int> b;
            while (i < idx.size() && (b.empty() || total + (size_t) ggml_nelements(grads[idx[i]]) <= bucket)) {
                GGML_ASSERT(grads[idx[i]]->type == GGML_TYPE_F32);
                total += (size_t) ggml_nelements(grads[idx[i]]);
                b.push_back(idx[i++]);
            }
            std::vector<float> buf(total);
            size_t off = 0;
            for (int k : b) {
                ggml_backend_tensor_get(grads[k], buf.data() + off, 0, ggml_nbytes(grads[k]));
                off += (size_t) ggml_nelements(grads[k]);
            }
            if (!ep_reduce_bucket(st, buf, replicated)) { return false; }
            { double q = 0.0; for (float v : buf) { q += (double) v * (double) v; } (replicated ? repl_sq : local_sq) += q; }
            off = 0;
            for (int k : b) {
                ggml_backend_tensor_set(grads[k], buf.data() + off, 0, ggml_nbytes(grads[k]));
                off += (size_t) ggml_nelements(grads[k]);
            }
        }
    }
    // The global gradient norm for --grad-clip: the optimizer step graph would take it over THIS rank's gradients, which differ in the expert-local part, so every rank would clip by a
    // different coefficient and the replicated parameters would drift apart. The clip uses the norm of the whole model instead: the replicated part (identical on every rank) plus the
    // expert-local squares of ALL ranks, summed in rank order so that every rank computes the same bits.
    if (st->opt) {
        double total = repl_sq;
        if (st->active()) {
            const int nr = st->comm->n_ranks();
            std::vector<float> slots((size_t) nr, 0.0f);
            slots[(size_t) st->comm->rank()] = (float) local_sq;
            if (!st->comm->allreduce_sum_f16(slots.data(), slots.size())) {
                st->fail("gradient norm all-reduce failed: " + st->comm->last_error());
                return false;
            }
            for (int r = 0; r < nr; ++r) { total += (double) slots[(size_t) r]; }
        } else {
            total += local_sq;
        }
        ggml_opt_dp_set_norm_sq(st->opt, (float) total);
    }
    return true;
}

// the replicated parameters (everything but the local ones) must be bit-identical on every rank of the EP group and of the DP group
bool ep_post_step(struct ggml_tensor * const * params, int n, void * ud) {
    ep_state * st = (ep_state *) ud;
    if (!st || st->failed.load()) { return false; }
    uint32_t crc = 0;
    for (int i = 0; i < n; ++i) {
        if (std::find(st->local_params.begin(), st->local_params.end(), params[i]) != st->local_params.end()) { continue; }
        std::vector<uint8_t> buf(ggml_nbytes(params[i]));
        ggml_backend_tensor_get(params[i], buf.data(), 0, buf.size());
        crc = tp_crc32c(crc, buf.data(), buf.size());
    }
    for (tp_comm * c : { st->active() ? st->comm : nullptr, st->dp_world > 1 ? st->dp_comm : nullptr }) {
        if (!c) { continue; }
        std::vector<float> slots((size_t) 2 * c->n_ranks(), 0.0f);
        slots[(size_t) 2 * c->rank()]     = (float) (crc & 0xffffu);
        slots[(size_t) 2 * c->rank() + 1] = (float) (crc >> 16);
        if (!c->allreduce_sum_f16(slots.data(), slots.size())) {
            st->fail("replicated parameter check failed: " + c->last_error());
            return false;
        }
        for (int r = 1; r < c->n_ranks(); ++r) {
            if (slots[(size_t) 2 * r] != slots[0] || slots[(size_t) 2 * r + 1] != slots[1]) {
                st->fail("replicated parameters differ across the expert-parallel ranks (rank " + std::to_string(r) + " vs rank 0)");
                return false;
            }
        }
    }
    return true;
}

void ep_attach_optimizer(ep_state * st, ggml_opt_context_t opt) { st->opt = opt; }

void ep_install_optimizer_hooks(ep_state * st, ggml_opt_context_t opt, bool verify_params) {
    st->opt = opt;
    ggml_opt_set_dp_global_norm(opt, true);
    ggml_opt_set_data_parallel(opt, ep_reduce_grads, verify_params ? ep_post_step : nullptr, st);
}
