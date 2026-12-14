// TCP providers of the collective interface: chunked ring (reduce-scatter, all-gather, all-reduce) and binary tree (reduce, broadcast), plus the star for
// the operations the policy leaves there. One socket per rank pair (a full mesh of links: at most world*(world-1)/2, small for the 2-8 rank groups here),
// opened during create() from addresses exchanged over the star communicator.

#include "llama-collective-internal.h"

#include "llama-tp.h"

#ifdef _WIN32
std::unique_ptr<collective_group> coll_tcp_create(tp_comm *, const coll_config &, const coll_caps &, std::string * why) {
    if (why) *why = "TCP collective transport is not supported on Windows";
    return nullptr;
}
#else

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif


namespace {

// TEST ONLY: LLAMA_COLL_TEST_MUTANT breaks one step of one algorithm so the tests can prove they would catch it
const char * mutant() {
    static const char * m = getenv("LLAMA_COLL_TEST_MUTANT");
    return m ? m : "";
}

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// 40-byte message header in front of every segment. All fields are checked on receive: a rank that is in another operation, sequence, generation or
// shape fails the receiver at once (and, because a failing rank shuts its sockets down, every other rank within the operation timeout).
struct wire_hdr {
    uint32_t magic;       // 'CHDR'
    uint32_t gen;
    uint64_t seq;
    uint32_t op;
    uint32_t step;        // algorithm step (phase * 64 + ring step) so a misordered message is caught
    uint64_t count;       // total elements of the operation (n; broadcast: bytes)
    uint32_t len;         // payload bytes that follow
    uint32_t seg;         // segment index within the step
};
static_assert(sizeof(wire_hdr) == 40, "wire header size");
constexpr uint32_t HDR_MAGIC = 0x52444843u;

struct link {
    int fd = -1;
};

class coll_tcp final : public coll_engine {
public:
    coll_tcp(tp_comm * star, const coll_config & cfg, const coll_caps & caps) : coll_engine(cfg, caps), star_group_(coll_star_create(star, cfg, [&] { coll_caps c = caps; c.ring = c.tree = false; return c; }())) {
        links_.resize((size_t) cfg.world);
        recvbuf_.resize(cfg.segment_floats ? cfg.segment_floats : (1u << 20));
    }

    ~coll_tcp() override {
        shutdown();   // the progress thread must be gone before the sockets are closed
        star_group_.reset();
        for (auto & l : links_) if (l.fd >= 0) { ::close(l.fd); l.fd = -1; }
    }

    // Opens the mesh of links. Rank r listens; every pair (a < b): b connects to a (a accepts); identification by an 8-byte hello.
    bool connect_all(tp_comm * star, std::string * why) {
        const int w = cfg_.world, rank = cfg_.rank;
        uint16_t port = 0;
        int lfd = tp_listen_host(cfg_.listen_host, 0, &port);
        if (lfd < 0) { *why = "cannot listen for collective links"; return false; }
        // address table over the star: every rank sends "host\0port" to the hub, the hub returns the table
        struct addr_rec { char host[64]; uint32_t port; uint32_t pad; char peer[8][32]; };   // peer[p]: the host rank p uses to reach this rank (point-to-point links: one address per neighbour)
        std::vector<addr_rec> tab((size_t) w);
        addr_rec me = {};
        snprintf(me.host, sizeof me.host, "%s", cfg_.advertise_host.c_str());
        me.port = port;
        for (size_t p = 0; p < cfg_.advertise_by_rank.size() && p < 8; ++p) snprintf(me.peer[p], sizeof me.peer[p], "%s", cfg_.advertise_by_rank[p].c_str());
        if (rank == 0) {
            tab[0] = me;
            for (int r = 1; r < w; ++r) {
                if (!star->recv_from(r, &tab[(size_t) r], sizeof(addr_rec))) { ::close(lfd); *why = "address exchange failed: " + star->last_error(); return false; }
            }
            for (int r = 1; r < w; ++r) {
                if (!star->send_to(r, tab.data(), tab.size() * sizeof(addr_rec))) { ::close(lfd); *why = "address exchange failed: " + star->last_error(); return false; }
            }
        } else {
            if (!star->send_to(0, &me, sizeof me) || !star->recv_from(0, tab.data(), tab.size() * sizeof(addr_rec))) { ::close(lfd); *why = "address exchange failed: " + star->last_error(); return false; }
        }
        const int64_t deadline = now_ms() + cfg_.connect_timeout_ms;
        // connect to every lower rank
        for (int a = 0; a < rank; ++a) {
            int fd = -1;
            // this rank (the connecting side, rank > a) reaches rank a at the address rank a advertised FOR THIS RANK: tab[a].peer[rank], not peer[a]
            const char * host_a = (rank < 8 && tab[(size_t) a].peer[rank][0]) ? tab[(size_t) a].peer[rank] : tab[(size_t) a].host;
            while (now_ms() < deadline) {
                fd = ::socket(AF_INET, SOCK_STREAM, 0);
                sockaddr_in sa = {};
                sa.sin_family = AF_INET;
                sa.sin_port = htons((uint16_t) tab[(size_t) a].port);
                if (inet_pton(AF_INET, host_a, &sa.sin_addr) != 1) {
                    hostent * he = gethostbyname(host_a);
                    if (!he) { ::close(fd); ::close(lfd); *why = std::string("cannot resolve ") + host_a; return false; }
                    memcpy(&sa.sin_addr, he->h_addr_list[0], sizeof sa.sin_addr);
                }
                if (::connect(fd, (sockaddr *) &sa, sizeof sa) == 0) break;
                ::close(fd); fd = -1;
                usleep(20000);
            }
            if (fd < 0) { ::close(lfd); *why = "cannot reach collective link of rank " + std::to_string(a); return false; }
            uint32_t id[2] = { 0x4b4e4c43u, (uint32_t) rank };
            if (::send(fd, id, sizeof id, MSG_NOSIGNAL) != (ssize_t) sizeof id) { ::close(fd); ::close(lfd); *why = "link hello failed"; return false; }
            tune(fd);
            links_[(size_t) a].fd = fd;
        }
        // accept from every higher rank
        for (int k = rank + 1; k < w; ++k) {
            pollfd pf{lfd, POLLIN, 0};
            const int64_t left = deadline - now_ms();
            if (left <= 0 || poll(&pf, 1, (int) left) <= 0) { ::close(lfd); *why = "timed out waiting for collective links"; return false; }
            int fd = ::accept(lfd, nullptr, nullptr);
            if (fd < 0) { ::close(lfd); *why = "accept failed on the collective link"; return false; }
            uint32_t id[2] = {0, 0};
            size_t got = 0;
            while (got < sizeof id) {
                pollfd p2{fd, POLLIN, 0};
                if (poll(&p2, 1, 5000) <= 0) break;
                ssize_t m = ::recv(fd, (char *) id + got, sizeof id - got, 0);
                if (m <= 0) break;
                got += (size_t) m;
            }
            if (got != sizeof id || id[0] != 0x4b4e4c43u || (int) id[1] <= rank || (int) id[1] >= w || links_[(size_t) id[1]].fd >= 0) {
                ::close(fd); ::close(lfd); *why = "bad collective link hello"; return false;
            }
            tune(fd);
            links_[(size_t) id[1]].fd = fd;
        }
        ::close(lfd);
        return true;
    }

    void begin() { start(); }

protected:
    void break_links(const char * reason) override {
        for (auto & l : links_) if (l.fd >= 0) ::shutdown(l.fd, SHUT_RDWR);
        if (star_group_) star_group_->abort(reason);
    }

    bool execute(coll_request & r, std::string * why) override {
        if (r.topo == coll_topology::star || r.topo == coll_topology::mesh) {
            // delegate to the star provider; its own progress thread runs it, and this thread waits (the star's request must see the same order on every rank)
            coll_request_ptr q;
            switch (r.op) {
                case coll_op::all_reduce:     q = star_group_->enqueue_all_reduce(r.buf, r.n, r.topo); break;
                case coll_op::reduce_scatter: q = star_group_->enqueue_reduce_scatter(r.in, r.n, r.bounds.data(), r.out, r.topo); break;
                case coll_op::all_gather:     q = star_group_->enqueue_all_gather(r.buf, r.n, r.bounds.data(), r.topo); break;
                case coll_op::broadcast:      q = star_group_->enqueue_broadcast(r.buf, r.n, r.root, r.topo); break;
                case coll_op::all_to_all_v:   *why = "all_to_all_v is an NCCL-provider operation"; return false;
            }
            const coll_status s = star_group_->wait(q, cfg_.op_timeout_ms);
            if (s != coll_status::done) {
                if (s == coll_status::timeout) star_group_->abort("star operation timed out");
                *why = "star " + std::string(coll_op_name(r.op)) + " failed: " + (s == coll_status::timeout ? std::string("timeout") : star_group_->error(q));
                return false;
            }
            return true;
        }
        deadline_ms_ = now_ms() + cfg_.op_timeout_ms;
        cur_ = &r;
        err_op_.clear();
        bool ok = false;
        const bool ring = r.topo == coll_topology::ring;
        if (cfg_.world == 1) {
            ok = true;
            if (r.op == coll_op::reduce_scatter) memcpy(r.out, r.in, (size_t) r.bounds[1] * sizeof(float));
        } else switch (r.op) {
            case coll_op::all_reduce:     ok = ring ? ring_all_reduce(r) : tree_all_reduce(r); break;
            case coll_op::reduce_scatter: ok = ring ? ring_reduce_scatter(r) : tree_reduce_scatter(r); break;
            case coll_op::all_gather:     ok = ring ? ring_all_gather(r) : tree_all_gather(r); break;
            case coll_op::broadcast:      ok = tree_broadcast(r.buf, r.n, r.root, r); break;
            case coll_op::all_to_all_v:   err_op_ = "all_to_all_v is an NCCL-provider operation"; ok = false; break;
        }
        if (!ok) *why = std::string(coll_topology_name(r.topo)) + " " + coll_op_name(r.op) + " failed (rank " + std::to_string(cfg_.rank) + ", seq " + std::to_string(r.seq) + "): " + err_op_;
        return ok;
    }

private:
    static void tune(int fd) {
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
#ifdef SO_NOSIGPIPE
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
        int idle = 5, intvl = 2, cnt = 3;
#if defined(TCP_KEEPIDLE)
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof idle);
#elif defined(TCP_KEEPALIVE)
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof idle);
#else
        (void) idle;
#endif
#if defined(TCP_KEEPINTVL)
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof intvl);
#else
        (void) intvl;
#endif
#if defined(TCP_KEEPCNT)
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof cnt);
#else
        (void) cnt;
#endif
#if defined(TCP_USER_TIMEOUT)
        int uto = 15000;
        setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &uto, sizeof uto);
#endif
        fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
    }

    bool fail(const std::string & m) { if (err_op_.empty()) err_op_ = m; return false; }

    wire_hdr make_hdr(const coll_request & r, uint32_t step, uint32_t len, uint32_t seg) const {
        wire_hdr h = {};
        h.magic = HDR_MAGIC; h.gen = cfg_.generation; h.seq = r.seq; h.op = (uint32_t) r.op; h.step = step; h.count = r.n; h.len = len; h.seg = seg;
        return h;
    }

    bool check_hdr(const wire_hdr & h, const coll_request & r, uint32_t step, uint32_t len, uint32_t seg, int from) {
        char m[240];
        if (h.magic != HDR_MAGIC) { snprintf(m, sizeof m, "bad message from rank %d", from); return fail(m); }
        if (h.gen != cfg_.generation) { snprintf(m, sizeof m, "generation mismatch from rank %d (peer %u, here %u)", from, h.gen, cfg_.generation); return fail(m); }
        if (h.seq != r.seq) { snprintf(m, sizeof m, "sequence mismatch from rank %d (peer %llu, here %llu)", from, (unsigned long long) h.seq, (unsigned long long) r.seq); return fail(m); }
        if (h.op != (uint32_t) r.op) { snprintf(m, sizeof m, "operation mismatch from rank %d (peer %s, here %s)", from, coll_op_name((coll_op) h.op), coll_op_name(r.op)); return fail(m); }
        if (h.count != r.n) { snprintf(m, sizeof m, "shape mismatch from rank %d (peer count %llu, here %llu)", from, (unsigned long long) h.count, (unsigned long long) r.n); return fail(m); }
        if (h.step != step || h.seg != seg) { snprintf(m, sizeof m, "step mismatch from rank %d (peer %u/%u, here %u/%u)", from, h.step, h.seg, step, seg); return fail(m); }
        if (h.len != len) { snprintf(m, sizeof m, "length mismatch from rank %d (peer %u, here %u bytes)", from, h.len, len); return fail(m); }
        return true;
    }

    // One framed exchange: send {hdr, sbuf[slen]} on sfd and/or receive {hdr, rbuf[rlen]} on rfd, concurrently in one poll loop (no deadlock whatever the
    // socket buffers hold). sfd/rfd < 0 skips that side. A receive validates the header before it touches rbuf.
    bool exchange(int sfd, const wire_hdr * shdr, const void * sbuf, size_t slen, int rfd, int rpeer, const wire_hdr & expect_tmpl, void * rbuf, size_t rlen, const coll_request & r) {
        size_t soff = 0;                       // over hdr (40) then payload
        const size_t stot = sizeof(wire_hdr) + slen;
        wire_hdr rh = {};
        size_t roff = 0;
        const size_t rtot = sizeof(wire_hdr) + rlen;
        bool rhdr_ok = false;
        uint64_t sent = 0, got = 0;
        if (sfd < 0) soff = stot;
        if (rfd < 0) roff = rtot;
        while (soff < stot || roff < rtot) {
            if (broken_.load()) return fail("group aborted");
            const int64_t left = deadline_ms_ - now_ms();
            if (left <= 0) return fail("operation timed out");
            pollfd pf[2];
            int np = 0, si = -1, ri = -1;
            if (soff < stot) { pf[np] = { sfd, (short) POLLOUT, 0 }; si = np++; }
            if (roff < rtot) { pf[np] = { rfd, (short) POLLIN, 0 }; ri = np++; }
            if (sfd == rfd && si >= 0 && ri >= 0) { pf[0].events = POLLOUT | POLLIN; np = 1; si = ri = 0; }
            int pr = poll(pf, (nfds_t) np, (int) std::min<int64_t>(left, 200));
            if (pr < 0) { if (errno == EINTR) continue; return fail(std::string("poll: ") + strerror(errno)); }
            if (pr == 0) continue;
            if (si >= 0 && (pf[si].revents & (POLLOUT | POLLERR | POLLHUP))) {
                for (;;) {
                    if (soff >= stot) break;
                    const char * src; size_t n;
                    if (soff < sizeof(wire_hdr)) { src = (const char *) shdr + soff; n = sizeof(wire_hdr) - soff; }
                    else { src = (const char *) sbuf + (soff - sizeof(wire_hdr)); n = stot - soff; }
                    ssize_t m = ::send(sfd, src, n, MSG_NOSIGNAL);
                    if (m < 0) { if (errno == EAGAIN || errno == EWOULDBLOCK) break; if (errno == EINTR) continue; return fail(std::string("send: ") + strerror(errno)); }
                    soff += (size_t) m; sent += (uint64_t) m;
                }
            }
            if (ri >= 0 && (pf[ri].revents & (POLLIN | POLLERR | POLLHUP))) {
                for (;;) {
                    if (roff >= rtot) break;
                    char * dst; size_t n;
                    if (roff < sizeof(wire_hdr)) { dst = (char *) &rh + roff; n = sizeof(wire_hdr) - roff; }
                    else { dst = (char *) rbuf + (roff - sizeof(wire_hdr)); n = rtot - roff; }
                    ssize_t m = ::recv(rfd, dst, n, 0);
                    if (m == 0) return fail("peer closed the link (rank " + std::to_string(rpeer) + ")");
                    if (m < 0) { if (errno == EAGAIN || errno == EWOULDBLOCK) break; if (errno == EINTR) continue; return fail(std::string("recv: ") + strerror(errno)); }
                    roff += (size_t) m; got += (uint64_t) m;
                    if (!rhdr_ok && roff >= sizeof(wire_hdr)) {
                        if (!check_hdr(rh, r, expect_tmpl.step, (uint32_t) rlen, expect_tmpl.seg, rpeer)) return false;
                        rhdr_ok = true;
                    }
                }
            }
        }
        count_bytes(sent, got);
        return true;
    }

    int next_rank() const { return (cfg_.rank + 1) % cfg_.world; }
    int prev_rank() const { return (cfg_.rank + cfg_.world - 1) % cfg_.world; }

    // ring step: send chunk [sa,sb) of `sbase` to the next rank while receiving [ra,rb) from the previous rank; accumulate adds into `racc`, else the bytes land in `rdst`.
    bool ring_step(const coll_request & r, uint32_t step, const float * sbase, int64_t sa, int64_t sb, float * rdst, int64_t ra, int64_t rb, bool accumulate) {
        const size_t seg = recvbuf_.size();
        const size_t sn = (size_t) (sb - sa), rn = (size_t) (rb - ra);
        // the sender emits exactly ceil(sn/seg) segments (at least one, so an empty chunk still carries its header) and the receiver expects exactly
        // ceil(rn/seg) of the previous rank's: the two counts differ when the chunks do, so the loop pairs them up while both have one left
        const size_t nss = std::max<size_t>(1, (sn + seg - 1) / seg), nsr = std::max<size_t>(1, (rn + seg - 1) / seg);
        for (size_t k = 0; k < std::max(nss, nsr); ++k) {
            const bool do_s = k < nss, do_r = k < nsr;
            const size_t so = std::min(sn, k * seg), se = std::min(sn, (k + 1) * seg);
            const size_t ro = std::min(rn, k * seg), re = std::min(rn, (k + 1) * seg);
            const wire_hdr sh = make_hdr(r, step, (uint32_t) ((se - so) * sizeof(float)), (uint32_t) k);
            wire_hdr tmpl = sh; tmpl.step = step; tmpl.seg = (uint32_t) k;
            float * rbuf = accumulate ? recvbuf_.data() : rdst + ra + ro;
            if (!exchange(do_s ? links_[(size_t) next_rank()].fd : -1, &sh, sbase + sa + so, (se - so) * sizeof(float),
                          do_r ? links_[(size_t) prev_rank()].fd : -1, prev_rank(), tmpl, rbuf, (re - ro) * sizeof(float), r)) return false;
            if (!do_r) continue;
            if (accumulate) {
                float * d = rdst + ra + ro;
                if (strcmp(mutant(), "ring_no_add") != 0) {
                    for (size_t i = 0; i < re - ro; ++i) d[i] += recvbuf_[i];   // received partial + local, in the ring's fixed order
                }
            }
        }
        return true;
    }

    // chunk c = [bounds[c], bounds[c+1]); reduce-scatter on a working copy `acc` (n floats) so the input stays intact; chunk `rank` ends fully reduced in acc
    bool ring_rs_phase(const coll_request & r, float * acc, const std::vector<int64_t> & b) {
        const int w = cfg_.world, rank = cfg_.rank;
        for (int s = 0; s < w - 1; ++s) {
            const int sc = ((rank - s - 1) % w + w) % w;
            const int rc = ((rank - s - 2) % w + w) % w;
            if (!ring_step(r, (uint32_t) s, acc, b[(size_t) sc], b[(size_t) sc + 1], acc, b[(size_t) rc], b[(size_t) rc + 1], true)) return false;
        }
        return true;
    }

    bool ring_ag_phase(const coll_request & r, float * buf, const std::vector<int64_t> & b, uint32_t step_base) {
        const int w = cfg_.world, rank = cfg_.rank;
        for (int s = 0; s < w - 1; ++s) {
            const int sc = ((rank - s) % w + w) % w;
            const int rc = ((rank - s - 1) % w + w) % w;
            if (strcmp(mutant(), "ring_ag_skip_last") == 0 && s == w - 2 && w > 2) continue;   // TEST ONLY: the last gather step is dropped
            if (!ring_step(r, step_base + (uint32_t) s, buf, b[(size_t) sc], b[(size_t) sc + 1], buf, b[(size_t) rc], b[(size_t) rc + 1], false)) return false;
        }
        return true;
    }

    // balanced chunk bounds for an all-reduce: n split into world chunks, the first n % world chunks one element longer (zero-length chunks when n < world)
    std::vector<int64_t> even_bounds(size_t n) const {
        const int w = cfg_.world;
        std::vector<int64_t> b((size_t) w + 1);
        const size_t q = n / (size_t) w, rem = n % (size_t) w;
        b[0] = 0;
        for (int i = 0; i < w; ++i) b[(size_t) i + 1] = b[(size_t) i] + (int64_t) (q + ((size_t) i < rem ? 1 : 0));
        return b;
    }

    bool ring_all_reduce(coll_request & r) {
        const auto b = even_bounds(r.n);
        if (!ring_rs_phase(r, r.buf, b)) return false;
        return ring_ag_phase(r, r.buf, b, 64);
    }

    bool ring_reduce_scatter(coll_request & r) {
        std::vector<float> acc(r.in, r.in + r.n);
        if (!ring_rs_phase(r, acc.data(), r.bounds)) return false;
        const int64_t a = r.bounds[(size_t) cfg_.rank], z = r.bounds[(size_t) cfg_.rank + 1];
        if (z > a) memcpy(r.out, acc.data() + a, (size_t) (z - a) * sizeof(float));
        return true;
    }

    bool ring_all_gather(coll_request & r) { return ring_ag_phase(r, r.buf, r.bounds, 0); }

    // ---- tree: virtual rank vr = (rank - root) mod world; parent (vr-1)/2, children 2vr+1, 2vr+2 -----------------------------
    int vr_of(int rank, int root) const { return ((rank - root) % cfg_.world + cfg_.world) % cfg_.world; }
    int rk_of(int vr, int root) const { return (vr + root) % cfg_.world; }

    // send/recv one framed segment sequence on a single link
    bool send_seq(int peer, const coll_request & r, uint32_t step, const char * data, size_t bytes) {
        const size_t seg = recvbuf_.size() * sizeof(float);
        const size_t nseg = std::max<size_t>(1, (bytes + seg - 1) / seg);
        for (size_t k = 0; k < nseg; ++k) {
            const size_t o = std::min(bytes, k * seg), e = std::min(bytes, (k + 1) * seg);
            const wire_hdr h = make_hdr(r, step, (uint32_t) (e - o), (uint32_t) k);
            if (!exchange(links_[(size_t) peer].fd, &h, data + o, e - o, -1, -1, h, nullptr, 0, r)) return false;
        }
        return true;
    }

    // receives `bytes` into dst (or, with accumulate, adds floats into dst)
    bool recv_seq(int peer, const coll_request & r, uint32_t step, char * dst, size_t bytes, bool accumulate) {
        const size_t seg = recvbuf_.size() * sizeof(float);
        const size_t nseg = std::max<size_t>(1, (bytes + seg - 1) / seg);
        for (size_t k = 0; k < nseg; ++k) {
            const size_t o = std::min(bytes, k * seg), e = std::min(bytes, (k + 1) * seg);
            wire_hdr tmpl = {}; tmpl.step = step; tmpl.seg = (uint32_t) k;
            char * into = accumulate ? (char *) recvbuf_.data() : dst + o;
            if (!exchange(-1, nullptr, nullptr, 0, links_[(size_t) peer].fd, peer, tmpl, into, e - o, r)) return false;
            if (accumulate) { float * d = (float *) (dst + o); for (size_t i = 0; i < (e - o) / sizeof(float); ++i) d[i] += recvbuf_[i]; }
        }
        return true;
    }

    bool tree_reduce_up(coll_request & r, float * buf, size_t n) {
        const int w = cfg_.world, vr = vr_of(cfg_.rank, 0);
        // fixed order: own + left child + right child (children's subtree sums arrive already summed)
        for (int c = 2 * vr + 1; c <= 2 * vr + 2 && c < w; ++c) {
            if (strcmp(mutant(), "tree_drop_right_child") == 0 && c == 2 * vr + 2) { std::vector<float> sink(n); if (!recv_seq(rk_of(c, 0), r, 0, (char *) sink.data(), n * sizeof(float), false)) return false; continue; }
            if (!recv_seq(rk_of(c, 0), r, 0, (char *) buf, n * sizeof(float), true)) return false;
        }
        if (vr > 0) return send_seq(rk_of((vr - 1) / 2, 0), r, 0, (const char *) buf, n * sizeof(float));
        return true;
    }

    bool tree_broadcast(void * data, size_t bytes, int root, coll_request & r) {
        const int w = cfg_.world, vr = vr_of(cfg_.rank, root);
        const uint32_t step = 128 + (uint32_t) root;
        if (vr > 0 && !recv_seq(rk_of((vr - 1) / 2, root), r, step, (char *) data, bytes, false)) return false;
        for (int c = 2 * vr + 1; c <= 2 * vr + 2 && c < w; ++c) {
            if (!send_seq(rk_of(c, root), r, step, (const char *) data, bytes)) return false;
        }
        return true;
    }

    bool tree_all_reduce(coll_request & r) {
        if (!tree_reduce_up(r, r.buf, r.n)) return false;
        coll_request br = r;   // same header identity (op, seq, count) for the downward phase
        return tree_broadcast(r.buf, r.n * sizeof(float), 0, br);
    }

    bool tree_reduce_scatter(coll_request & r) {
        std::vector<float> acc(r.in, r.in + r.n);
        if (!tree_reduce_up(r, acc.data(), r.n)) return false;
        coll_request br = r;
        if (!tree_broadcast(acc.data(), r.n * sizeof(float), 0, br)) return false;
        const int64_t a = r.bounds[(size_t) cfg_.rank], z = r.bounds[(size_t) cfg_.rank + 1];
        if (z > a) memcpy(r.out, acc.data() + a, (size_t) (z - a) * sizeof(float));
        return true;
    }

    // all-gather by one tree broadcast per rank's slice (pure copies, exact); small payloads only by policy
    bool tree_all_gather(coll_request & r) {
        for (int k = 0; k < cfg_.world; ++k) {
            const int64_t a = r.bounds[(size_t) k], z = r.bounds[(size_t) k + 1];
            // every rank takes part even for an empty slice: the headers keep the ranks in lockstep
            coll_request br = r;
            br.n = r.n;
            if (!tree_broadcast((char *) r.buf + (size_t) a * sizeof(float), (size_t) (z - a) * sizeof(float), k, br)) return false;
        }
        return true;
    }

    std::unique_ptr<collective_group> star_group_;
    std::vector<link>   links_;
    std::vector<float>  recvbuf_;
    int64_t             deadline_ms_ = 0;
    coll_request *      cur_ = nullptr;
    std::string         err_op_;

};

} // namespace

std::unique_ptr<collective_group> coll_tcp_create(tp_comm * star, const coll_config & cfg, const coll_caps & agreed, std::string * why) {
    std::string w;
    auto g = std::make_unique<coll_tcp>(star, cfg, agreed);
    if (!g->connect_all(star, &w)) { if (why) *why = "collective link setup failed: " + w; return nullptr; }
    // all ranks must have their links before the first operation: a barrier on the star
    char ok = 1;
    if (cfg.world > 1) {
        if (cfg.rank == 0) {
            for (int r = 1; r < cfg.world; ++r) if (!star->recv_from(r, &ok, 1)) { if (why) *why = "link barrier failed: " + star->last_error(); return nullptr; }
            for (int r = 1; r < cfg.world; ++r) if (!star->send_to(r, &ok, 1)) { if (why) *why = "link barrier failed: " + star->last_error(); return nullptr; }
        } else {
            if (!star->send_to(0, &ok, 1) || !star->recv_from(0, &ok, 1)) { if (why) *why = "link barrier failed: " + star->last_error(); return nullptr; }
        }
    }
    g->begin();
    return g;
}

#endif // _WIN32
