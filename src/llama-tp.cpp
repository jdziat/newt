#include "llama-tp.h"

#include "llama-tp-rdma.h"
#include "llama-tp-reduce.h"

#include "ggml.h"

#ifdef _WIN32
#include <cstdio>

struct tp_comm::impl {};

bool tp_mesh_apply_env(struct tp_config &, std::string * why) {
    if (why) *why = "TP mesh is not supported on Windows";
    return false;
}
bool tp_p2p_apply_env(struct tp_config &, std::string * why) {
    if (why) *why = "TP P2P is not supported on Windows";
    return false;
}
int tp_listen(uint16_t, uint16_t *) { return -1; }
int tp_listen_host(const std::string &, uint16_t, uint16_t *) { return -1; }
uint32_t tp_crc32c_reference(uint32_t crc, const void * data, size_t n) {
    uint32_t c = ~crc;
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0x82F63B78u & (uint32_t)(-(int32_t)(c & 1u)));
    }
    return ~c;
}
uint32_t tp_crc32c(uint32_t crc, const void * data, size_t n) { return tp_crc32c_reference(crc, data, n); }

std::unique_ptr<tp_comm> tp_comm::create(const tp_config &) {
    fprintf(stderr, "tp_comm: TCP tensor parallelism is not supported on Windows\n");
    return nullptr;
}
tp_comm::~tp_comm() = default;
int tp_comm::rank() const { return 0; }
int tp_comm::n_ranks() const { return 1; }
bool tp_comm::allreduce_sum_f16(float *, size_t) { return false; }
bool tp_comm::allreduce_sum_bulk(float *, size_t) { return false; }
bool tp_comm::allgather_f16(const float *, size_t, float *) { return false; }
bool tp_comm::allgather_f16(const float *, size_t, float *, size_t, size_t *) { return false; }
bool tp_comm::broadcast(void *, size_t) { return false; }
bool tp_comm::send_to(int, const void *, size_t) { return false; }
bool tp_comm::recv_from(int, void *, size_t) { return false; }
bool tp_comm::recv_from(int, void *, size_t, int) { return false; }
bool tp_comm::stream_tensor(int, const std::string &, const void *, size_t) { return false; }
bool tp_comm::stream_tensor(int, const std::string &, size_t, const tp_producer_fn &) { return false; }
bool tp_comm::stream_end(int) { return false; }
bool tp_comm::recv_tensor(std::string *, size_t *, const std::function<void *(const std::string &, size_t)> &, int, int) { return false; }
void tp_comm::inject_stream_corruption_for_test(uint64_t) {}
bool tp_comm::wire_f32() const { return true; }
bool tp_comm::wire_q8() const { return false; }
bool tp_comm::mesh() const { return false; }
bool tp_comm::p2p_mesh() const { return false; }
void tp_comm::abort(const char *) {}
bool tp_comm::poll_readable(int, int) { return false; }
bool tp_comm::socket_options_for_test(int, int *, int *, int *, int *, int *) const { return false; }
void tp_comm::set_timeout_ms(int) {}
void tp_comm::set_spin_us(int) {}
void tp_comm::set_nonfinite_passthrough(bool) {}
bool tp_comm::nonfinite_passthrough() const { return false; }
tp_stats tp_comm::stats() const { return {}; }
const std::string & tp_comm::last_error() const { static const std::string s = "unsupported on Windows"; return s; }
void tp_comm::reset_links_for_test() {}
const std::string & tp_comm::last_failure_context() const { static const std::string s; return s; }
bool tp_comm::ok() const { return false; }
bool tp_comm::overflow_failed() const { return false; }
void tp_comm::clear_overflow() {}
const std::vector<double> & tp_comm::shares() const { static const std::vector<double> v; return v; }

#else

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <ctime>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <atomic>
#include <mutex>
#include <thread>
#if defined(__x86_64__) || defined(__i386__)
#include <nmmintrin.h>
#endif

namespace {

constexpr uint32_t TP_MAGIC = 0x31504d54u; // "TMP1"

enum tp_op : uint32_t {
    OP_HELLO     = 1,
    OP_ACK       = 2,
    OP_ALLREDUCE = 3,
    OP_ALLGATHER = 4,
    OP_BROADCAST = 5,
    OP_P2P       = 6,
    OP_ERROR     = 7, // payload = UTF-8 reason; aborts the collective on every rank
    OP_TENSOR      = 8, // bulk stream header: u32 name_len | name | u64 total_bytes (name_len 0 = end of stream)
    OP_TENSOR_DATA = 9, // one chunk of the tensor body (<= TENSOR_CHUNK bytes)
    OP_TENSOR_CRC  = 10, // trailer: CRC32C (u32) of the whole tensor body
};

const char * op_name(uint32_t op) {
    switch (op) {
        case OP_HELLO:     return "HELLO";
        case OP_ACK:       return "ACK";
        case OP_ALLREDUCE: return "ALLREDUCE";
        case OP_ALLGATHER: return "ALLGATHER";
        case OP_BROADCAST: return "BROADCAST";
        case OP_P2P:       return "P2P";
        case OP_TENSOR:      return "TENSOR";
        case OP_TENSOR_DATA: return "TENSOR_DATA";
        case OP_TENSOR_CRC:  return "TENSOR_CRC";
        case OP_ERROR:     return "ERROR";
    }
    return "?";
}

struct frame_hdr {
    uint32_t magic;
    uint32_t op;
    uint32_t seq;
    uint32_t len;
};
static_assert(sizeof(frame_hdr) == 16, "frame header must be 16 bytes");

using clk = std::chrono::steady_clock;

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(clk::now().time_since_epoch()).count();
}

struct sock_tune {
    int idle_s = 5, intvl_s = 2, cnt = 3, user_timeout_ms = 15000;
};

void set_nodelay_nonblock(int fd, const sock_tune & t = sock_tune()) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    // liveness: a dead peer (cable pulled, host off) must not leave a rank waiting for a TCP default of hours
    if (t.idle_s > 0) {
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#ifdef __linux__
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &t.idle_s, sizeof(t.idle_s));
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &t.intvl_s, sizeof(t.intvl_s));
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &t.cnt, sizeof(t.cnt));
#endif
    }
#ifdef __linux__
    if (t.user_timeout_ms > 0) {
        setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &t.user_timeout_ms, sizeof(t.user_timeout_ms));
    }
#endif
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
}

} // namespace

int tp_listen(uint16_t port, uint16_t * bound_port) { return tp_listen_host("", port, bound_port); }

int tp_listen_host(const std::string & host, uint16_t port, uint16_t * bound_port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family      = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    if (!host.empty() && inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1) {
        close(fd);
        return -1; // a name here would silently bind to everything; the mesh address must be an IPv4 literal
    }
    a.sin_port        = htons(port);
    if (bind(fd, (sockaddr *) &a, sizeof(a)) != 0 || listen(fd, 16) != 0) {
        close(fd);
        return -1;
    }
    socklen_t l = sizeof(a);
    if (getsockname(fd, (sockaddr *) &a, &l) != 0) {
        close(fd);
        return -1;
    }
    if (bound_port) {
        *bound_port = ntohs(a.sin_port);
    }
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
    return fd;
}

struct tp_comm::impl {
    struct link {
        int      fd     = -1;
        uint32_t tx_seq = 0;
        uint32_t rx_seq = 0;
    };

    int                 rank = 0;
    int                 n    = 1;
    std::vector<link>   links; // hub: index by rank (0 unused); leaf: links[0] = hub
    std::vector<double> shares;
    int                 timeout_ms = 5000;
    // LLAMA_TP_SPIN_US overrides the default (read once per comm). A rank waiting for a peer's partial sleeps in poll(2)
    // once this elapses with no progress; if the peers' GPU work between two collectives is longer, every wait ends in a wakeup.
    int                 spin_us    = [] { const char * v = getenv("LLAMA_TP_SPIN_US"); return v ? std::max(0, atoi(v)) : 1000; }();
    bool                broken     = false; // owner thread only
    bool                overflow_failed = false; // owner thread only: the last collective failed on a non-finite value; the links are intact (overflow_fail)
    bool                soft       = false; // setup only: fail() records but does not tear down
    std::string         err;            // owner thread only
    std::string         fail_ctx;       // owner thread only: failure_context() of the first failure (P7d)
    int64_t             created_s = (int64_t) time(nullptr);
    // abort() may come from ANY thread while the owner sits in recv/poll. It never closes an fd (the number could be reused
    // while the owner polls it): it only shutdown()s the sockets, which wakes the owner with EOF/EPIPE, and the owner closes.
    // fd_mu serialises fd state (links[].fd) between that shutdown and the owner's close_all.
    std::mutex          fd_mu;
    std::atomic<bool>   aborted{false};
    std::string         abort_msg;      // written once, before aborted is set
    tp_stats            st;
    sock_tune           tune;
    uint64_t            corrupt_at = UINT64_MAX; // test hook: flip a byte of the next streamed tensor

    std::vector<uint16_t> half_buf; // scratch, reused: no allocation on the hot path
    std::vector<uint16_t> half_in;
    std::vector<float>    f32_buf;
    std::vector<uint8_t>  q8_in, q8_out; // q8 wire scratch: the hub's receive chunk, a leaf's outgoing partial
    tp_rdma_mesh          rdma;          // optional USB4/RoCE ibverbs mesh (LLAMA_TP_RDMA=1)
    // host-side sum / convert helpers for large payloads (task 17): created on first use, owned by this communicator
    std::unique_ptr<tp_reduce::pool> rpool_;
    tp_reduce::pool & rpool() {
        if (!rpool_) { rpool_ = std::make_unique<tp_reduce::pool>(); }
        return *rpool_;
    }
    // frames of one chunk are summed as they arrive; 128K elements = 256 KB on an F16 wire
    static constexpr size_t AR_CHUNK = 128 * 1024;
    // F32 hub: reduces longer than this many elements are streamed back to the leaves chunk by chunk, each chunk as soon as it is
    // summed (task 18A). LLAMA_TP_PIPE_EL overrides (hub only; the leaves are unchanged, the frame is the same bytes).
    // F32 all-reduce frames above this many elements are sent from a thread on the leaves (see allreduce32); the serving frames (a few MB) keep the plain path.
    size_t conc_el = [] { const char * v = getenv("LLAMA_TP_CONC_EL"); return v ? (size_t) std::max(1, atoi(v)) : (size_t) (1u << 20); }();
    size_t pipe_el = [] { const char * v = getenv("LLAMA_TP_PIPE_EL"); return v ? (size_t) std::max(256, atoi(v)) : (size_t) 8192; }();
    static_assert(AR_CHUNK % tp_reduce::Q8_BLOCK == 0, "q8 chunks must be whole blocks");

    ~impl() { close_all(); }

    void close_all() {
        std::lock_guard<std::mutex> lk(fd_mu);
        for (auto & l : links) {
            if (l.fd >= 0) {
                shutdown(l.fd, SHUT_RDWR);
                close(l.fd);
                l.fd = -1;
            }
        }
    }

    // Plan P7d: why a communicator broke, in one line that a rank on the other side of the link can be matched against. The reason
    // class (the first words of the failure: reset by peer, peer closed, deadline, sequence or magic mismatch, local abort), the
    // number of the collective that was running, and for every link the frame sequence it had sent and received and what the kernel
    // knows about the socket (SO_ERROR, TCP state, retransmits, time since the last data) read BEFORE the sockets are closed.
    // `inc` is the creation time of this communicator (seconds, wall clock), so two logs of the same start carry the same value
    // within a second. Diagnostic only: the failure text `err` is unchanged.
    static const char * reason_class(const std::string & why, bool was_aborted) {
        if (was_aborted)                                  return "local_abort";
        if (why.find("Connection reset") != std::string::npos) return "peer_reset";
        if (why.find("peer closed") != std::string::npos)      return "peer_closed";
        if (why.find("Broken pipe") != std::string::npos)      return "peer_closed";
        if (why.find("timed out") != std::string::npos || why.find("deadline") != std::string::npos) return "deadline";
        if (why.find("sequence mismatch") != std::string::npos) return "sequence_mismatch";
        if (why.find("bad frame magic") != std::string::npos)   return "stream_desync";
        return "other";
    }

    std::string failure_context(const std::string & why, bool was_aborted) {
        std::string out = std::string("reason=") + reason_class(why, was_aborted) + " coll=" + std::to_string(st.allreduce_count) +
                          " mesh_coll=" + std::to_string(st.mesh_allreduces) + " inc=" + std::to_string(created_s) + " links:";
        std::lock_guard<std::mutex> lk(fd_mu);
        for (size_t i = 0; i < links.size(); i++) {
            const link & l = links[i];
            if (l.fd < 0) {
                continue;
            }
            int       so_err = 0;
            socklen_t sl     = sizeof(so_err);
            if (getsockopt(l.fd, SOL_SOCKET, SO_ERROR, &so_err, &sl) != 0) {
                so_err = -1;
            }
            char      buf[192];
#if defined(TCP_INFO) && defined(__linux__)
            tcp_info  ti{};
            socklen_t tl = sizeof(ti);
            if (getsockopt(l.fd, IPPROTO_TCP, TCP_INFO, &ti, &tl) == 0) {
                snprintf(buf, sizeof(buf), " [%zu tx_seq=%u rx_seq=%u so_error=%d tcp_state=%u retrans=%u total_retrans=%u last_data_recv_ms=%u]", i,
                         l.tx_seq, l.rx_seq, so_err, (unsigned) ti.tcpi_state, (unsigned) ti.tcpi_retransmits, (unsigned) ti.tcpi_total_retrans,
                         (unsigned) ti.tcpi_last_data_recv);
            } else {
                snprintf(buf, sizeof(buf), " [%zu tx_seq=%u rx_seq=%u so_error=%d tcp_info=unavailable]", i, l.tx_seq, l.rx_seq, so_err);
            }
#elif defined(TCP_CONNECTION_INFO) && defined(__APPLE__)
            tcp_connection_info ti{};
            socklen_t tl = sizeof(ti);
            if (getsockopt(l.fd, IPPROTO_TCP, TCP_CONNECTION_INFO, &ti, &tl) == 0) {
                snprintf(buf, sizeof(buf), " [%zu tx_seq=%u rx_seq=%u so_error=%d tcp_state=%u total_retrans=%u]", i,
                         l.tx_seq, l.rx_seq, so_err, (unsigned) ti.tcpi_state, (unsigned) ti.tcpi_txretransmitpackets);
            } else {
                snprintf(buf, sizeof(buf), " [%zu tx_seq=%u rx_seq=%u so_error=%d tcp_info=unavailable]", i, l.tx_seq, l.rx_seq, so_err);
            }
#else
            snprintf(buf, sizeof(buf), " [%zu tx_seq=%u rx_seq=%u so_error=%d tcp_info=unsupported]", i, l.tx_seq, l.rx_seq, so_err);
#endif
            out += buf;
        }
        return out;
    }

    bool fail(const std::string & why) {
        if (soft) {
            err = why;
            return false;
        }
        if (!broken) {
            const bool was_aborted = aborted.load();
            err                    = was_aborted ? "aborted locally: " + abort_msg : why;
            fail_ctx               = failure_context(why, was_aborted);
            broken                 = true;
            fprintf(stderr, "[tp rank %d] FAILED: %s | %s\n", rank, err.c_str(), fail_ctx.c_str());
        }
        close_all();
        return false;
    }

    // Task 24: a non-finite / out-of-range value found by the reduce check fails THIS collective on every rank (the hub's verdict reaches the
    // leaves as an ERROR frame, so all ranks return false for the same collective and every link stays in step) but leaves the links
    // open and the communicator usable: the group survives, the caller fails the request. Every other failure (I/O, desync, deadline) still
    // goes through fail() and breaks the group.
    bool overflow_fail(const std::string & why) {
        if (soft) {
            err = why;
            return false;
        }
        err               = why;
        overflow_failed   = true;
        st.overflow_fails++;
        fprintf(stderr, "[tp rank %d] non-finite all-reduce (the group stays up, the request fails): %s\n", rank, why.c_str());
        return false;
    }

    // A leaf received an ERROR frame from the hub. The hub only ever sends one for a non-finite / out-of-range value (overflow_msg); anything else
    // is a real failure and breaks the group as before.
    bool hub_abort_fail(const std::string & remote) {
        if (remote.rfind("F16 overflow/non-finite in allreduce", 0) == 0) {
            return overflow_fail("allreduce aborted by hub: " + remote);
        }
        return fail("allreduce aborted by hub: " + remote);
    }

    // Thread-safe: callable while the owner thread is blocked in recv/poll/send on these sockets.
    void abort_async(const std::string & reason) {
        std::lock_guard<std::mutex> lk(fd_mu);
        if (!aborted.load()) {
            abort_msg = reason;
            aborted.store(true);
        }
        for (auto & l : links) {
            if (l.fd >= 0) {
                shutdown(l.fd, SHUT_RDWR); // wakes a blocked recv/poll with EOF; the fd stays open until the owner closes it
            }
        }
    }

    // Link to the peer for `peer_rank`; nullptr when not directly connected. With the 3-rank mesh (tp_config::mesh) the two leaves have a direct link too (links[1] on a leaf): point to point
    // traffic between them (the expert-parallel all-to-all) uses it instead of a relay through the hub.
    link * link_for(int peer_rank) {
        if (rank == 0) {
            return (peer_rank >= 1 && peer_rank < n) ? &links[peer_rank] : nullptr;
        }
        if (peer_rank == 0) {
            return &links[0];
        }
        if (p2p_on) {   // links is indexed by rank on every rank of a p2p mesh
            return (peer_rank < n && peer_rank != rank && (size_t) peer_rank < links.size() && links[peer_rank].fd >= 0) ? &links[peer_rank] : nullptr;
        }
        if (mesh_on && n == 3 && peer_rank >= 1 && peer_rank < n && peer_rank != rank && links.size() > 1 && links[1].fd >= 0) {
            return &links[1];
        }
        return nullptr;
    }

    // ---- raw I/O ---------------------------------------------------------

    bool send_iov(int fd, iovec * iov, int cnt, int64_t deadline) {
        size_t total = 0;
        for (int i = 0; i < cnt; i++) {
            total += iov[i].iov_len;
        }
        while (total > 0) {
            msghdr m{};
            m.msg_iov    = iov;
            m.msg_iovlen = cnt;
            ssize_t r    = sendmsg(fd, &m, MSG_NOSIGNAL);
            if (r > 0) {
                total -= (size_t) r;
                size_t left = (size_t) r;
                while (cnt > 0 && left >= iov->iov_len) {
                    left -= iov->iov_len;
                    iov++;
                    cnt--;
                }
                if (cnt > 0 && left > 0) {
                    iov->iov_base = (char *) iov->iov_base + left;
                    iov->iov_len -= left;
                }
                continue;
            }
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                int64_t rem = deadline - now_us();
                if (rem <= 0) {
                    return fail("send timeout");
                }
                pollfd p{fd, POLLOUT, 0};
                poll(&p, 1, (int) std::min<int64_t>((rem + 999) / 1000, 100));
                continue;
            }
            return fail(std::string("send failed: ") + strerror(r < 0 ? errno : EPIPE));
        }
        return true;
    }

    // Receive exactly `len` bytes. Tight spin for spin_us after the last progress,
    // then poll(2) sleeps (wake on data) until the deadline.
    bool recv_exact(int fd, void * buf, size_t len, int64_t deadline) {
        char *  p        = (char *) buf;
        int64_t spin_end = now_us() + spin_us;
        while (len > 0) {
            ssize_t r = recv(fd, p, len, 0);
            if (r > 0) {
                p += r;
                len -= (size_t) r;
                st.bytes_received += (uint64_t) r;
                spin_end = now_us() + spin_us;
                continue;
            }
            if (r == 0) {
                return fail("peer closed connection");
            }
            if (errno == EINTR) {
                continue;
            }
            if (errno != EAGAIN && errno != EWOULDBLOCK) {
                return fail(std::string("recv failed: ") + strerror(errno));
            }
            int64_t t = now_us();
            if (t >= deadline) {
                return fail("receive timeout");
            }
            if (t < spin_end) {
                continue; // hot path: pure busy poll
            }
            pollfd pf{fd, POLLIN, 0};
            poll(&pf, 1, (int) std::min<int64_t>((deadline - t + 999) / 1000, 100));
        }
        return true;
    }

    bool send_frame(link & l, uint32_t op, const void * payload, size_t len, int64_t deadline) {
        if (l.fd < 0) {
            return fail("send on closed link");
        }
        if (len > 0xffffffffu) {
            return fail("payload too large");
        }
        frame_hdr h{TP_MAGIC, op, l.tx_seq++, (uint32_t) len};
        iovec     iov[2] = {{&h, sizeof(h)}, {const_cast<void *>(payload), len}};
        st.bytes_sent += sizeof(h) + len;
        return send_iov(l.fd, iov, len ? 2 : 1, deadline);
    }

    // Receives a header and validates magic/op/seq. Payload length returned in *len.
    bool recv_hdr(link & l, uint32_t op, uint32_t * len, int64_t deadline) {
        if (l.fd < 0) {
            return fail("receive on closed link");
        }
        frame_hdr h;
        const int64_t tw0 = now_us();
        const bool    got_hdr = recv_exact(l.fd, &h, sizeof(h), deadline);
        st.wait_us_total += (uint64_t) (now_us() - tw0);
        if (!got_hdr) {
            return false;
        }
        if (h.magic != TP_MAGIC) {
            return fail("bad frame magic (stream desync)");
        }
        if (h.op != op) {
            return fail(std::string("wrong op: expected ") + op_name(op) + ", got " + op_name(h.op));
        }
        if (h.seq != l.rx_seq) {
            return fail("sequence mismatch: expected " + std::to_string(l.rx_seq) + ", got " + std::to_string(h.seq));
        }
        l.rx_seq++;
        *len = h.len;
        return true;
    }

    // Receives a frame whose payload length must be exactly `len`.
    bool recv_frame_exact(link & l, uint32_t op, void * buf, size_t len, int64_t deadline) {
        uint32_t got = 0;
        if (!recv_hdr(l, op, &got, deadline)) {
            return false;
        }
        if (got != len) {
            return fail(std::string("length mismatch on ") + op_name(op) + ": expected " + std::to_string(len) +
                        " bytes, got " + std::to_string(got));
        }
        return len == 0 || recv_exact(l.fd, buf, len, deadline);
    }

    int64_t deadline() const { return now_us() + (int64_t) timeout_ms * 1000; }

    // ---- handshake -------------------------------------------------------

    static void put_u32(std::string & s, uint32_t v) { s.append((const char *) &v, 4); }

    // HELLO wire word: bit 0 = F32 base wire, bit 1 = 8-bit prefill wire, bit 2 = full-mesh all-reduce (Task 30), bit 3 = point-to-point mesh (W13 M6)
    static uint32_t wire_word(bool f32, bool q8, bool mesh = false, bool p2p = false) { return (f32 ? 1u : 0u) | (q8 ? 2u : 0u) | (mesh ? 4u : 0u) | (p2p ? 8u : 0u); }
    static std::string wire_name(uint32_t w) {
        return std::string((w & 1u) ? "f32" : "f16") + ((w & 2u) ? "+q8 prefill" : "") + ((w & 4u) ? " + mesh all-reduce" : "") + ((w & 8u) ? " + p2p mesh" : "");
    }

    static std::string hello_payload(const tp_config & c) {
        std::string s;
        put_u32(s, c.proto_version);
        put_u32(s, (uint32_t) c.rank);
        put_u32(s, (uint32_t) c.n_ranks);
        put_u32(s, wire_word(c.wire_f32, c.wire_q8, c.mesh, c.p2p_mesh)); // frame sizes and the collective's shape depend on it: ranks must agree
        put_u32(s, (uint32_t) c.build_hash.size());
        s += c.build_hash;
        return s;
    }

    struct hello {
        uint32_t    proto = 0, rank = 0, n = 0, wire32 = 0;
        std::string hash;
    };

    static bool parse_hello(const std::string & s, hello & h) {
        if (s.size() < 20) {
            return false;
        }
        uint32_t hl;
        memcpy(&h.proto, s.data(), 4);
        memcpy(&h.rank, s.data() + 4, 4);
        memcpy(&h.n, s.data() + 8, 4);
        memcpy(&h.wire32, s.data() + 12, 4);
        memcpy(&hl, s.data() + 16, 4);
        if (s.size() != 20 + (size_t) hl) {
            return false;
        }
        h.hash.assign(s.data() + 20, hl);
        return true;
    }

    // Receives a variable-length HELLO/ACK payload (capped) from a fresh link.
    bool recv_var(link & l, uint32_t op, std::string & out, int64_t deadline) {
        uint32_t len = 0;
        if (!recv_hdr(l, op, &len, deadline)) {
            return false;
        }
        if (len > 4096) {
            return fail("handshake payload too large");
        }
        out.resize(len);
        return len == 0 || recv_exact(l.fd, &out[0], len, deadline);
    }

    bool ack(link & l, uint32_t status, const std::string & msg, int64_t deadline) {
        std::string s;
        put_u32(s, status);
        s += msg;
        return send_frame(l, OP_ACK, s.data(), s.size(), deadline);
    }

    bool hub_setup(const tp_config & c, int lfd) {
        int64_t dl = now_us() + (int64_t) c.connect_timeout_ms * 1000;
        int     accepted = 0;
        links.assign((size_t) n, link{});
        while (accepted < n - 1) {
            int64_t t = now_us();
            if (t >= dl) {
                return fail("timeout waiting for leaves to connect (" + std::to_string(accepted) + "/" +
                            std::to_string(n - 1) + ")");
            }
            pollfd pf{lfd, POLLIN, 0};
            poll(&pf, 1, (int) std::min<int64_t>((dl - t + 999) / 1000, 100));
            int fd = accept(lfd, nullptr, nullptr);
            if (fd < 0) {
                continue;
            }
            set_nodelay_nonblock(fd, tune);
            link tmp;
            tmp.fd = fd;
            std::string payload;
            hello       h;
            // A stray or malformed connection (port scan, health check) is dropped, not fatal;
            // it gets a short HELLO deadline so a silent one cannot stall the real leaves.
            soft = true;
            bool good = recv_var(tmp, OP_HELLO, payload, std::min(dl, now_us() + 1000000)) && parse_hello(payload, h);
            soft = false;
            if (!good) {
                fprintf(stderr, "[tp rank %d] dropped a bad/silent connection during setup (%s)\n", rank,
                        err.empty() ? "malformed HELLO" : err.c_str());
                err.clear();
                close(fd);
                continue;
            }
            std::string bad;
            if (h.proto != c.proto_version) {
                bad = "protocol version mismatch: hub " + std::to_string(c.proto_version) + ", leaf " + std::to_string(h.proto);
            } else if (h.hash != c.build_hash) {
                bad = "build hash mismatch: hub '" + c.build_hash + "', leaf '" + h.hash + "'";
            } else if (h.n != (uint32_t) n) {
                bad = "n_ranks mismatch: hub " + std::to_string(n) + ", leaf " + std::to_string(h.n);
            } else if (h.wire32 != wire_word(c.wire_f32, c.wire_q8, c.mesh, c.p2p_mesh)) {
                bad = "wire mode mismatch: hub " + wire_name(wire_word(c.wire_f32, c.wire_q8, c.mesh, c.p2p_mesh)) + ", leaf rank " + std::to_string(h.rank) + " " +
                      wire_name(h.wire32) + " (every rank must use the same --tp-wire and the same LLAMA_TP_MESH)";
            } else if (h.rank < 1 || h.rank >= (uint32_t) n) {
                bad = "invalid leaf rank " + std::to_string(h.rank);
            } else if (links[h.rank].fd >= 0) {
                bad = "duplicate leaf rank " + std::to_string(h.rank);
            }
            tmp.tx_seq = 0; // HELLO consumed leaf seq 0; hub's first frame to leaf is the ACK (seq 0)
            tmp.rx_seq = 1;
            if (!bad.empty()) {
                ack(tmp, 1, bad, now_us() + 500000);
                close(fd);
                return fail("handshake rejected: " + bad);
            }
            soft = true;
            bool acked = ack(tmp, 0, "", dl);
            soft = false;
            if (!acked) {
                err.clear();
                close(fd);
                continue;
            }
            links[h.rank] = tmp;
            accepted++;
        }
        return true;
    }

    static bool split_host_port(const std::string & s, std::string & host, std::string & port) {
        size_t c = s.rfind(':');
        if (c == std::string::npos || c == 0 || c + 1 >= s.size()) {
            return false;
        }
        host = s.substr(0, c);
        port = s.substr(c + 1);
        return true;
    }

    int connect_once(const std::string & host, const std::string & port, int64_t dl) {
        addrinfo hints{}, *res = nullptr;
        hints.ai_family   = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
            return -1;
        }
        int fd = socket(res->ai_family, res->ai_socktype, 0);
        if (fd < 0) {
            freeaddrinfo(res);
            return -1;
        }
        fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
        int r = connect(fd, res->ai_addr, res->ai_addrlen);
        freeaddrinfo(res);
        if (r != 0 && errno == EINPROGRESS) {
            int64_t rem = std::min<int64_t>(dl - now_us(), 1000000);
            pollfd  pf{fd, POLLOUT, 0};
            if (rem > 0 && poll(&pf, 1, (int) ((rem + 999) / 1000)) > 0) {
                int       e = 0;
                socklen_t l = sizeof(e);
                getsockopt(fd, SOL_SOCKET, SO_ERROR, &e, &l);
                r = e == 0 ? 0 : -1;
            } else {
                r = -1;
            }
        }
        if (r != 0) {
            close(fd);
            return -1;
        }
        set_nodelay_nonblock(fd, tune);
        return fd;
    }

    bool leaf_setup(const tp_config & c) {
        if (c.peers.empty()) {
            return fail("leaf needs peers[0] = hub host:port");
        }
        std::string host, port;
        if (!split_host_port(c.peers[0], host, port)) {
            return fail("bad hub address '" + c.peers[0] + "' (want host:port)");
        }
        int64_t dl = now_us() + (int64_t) c.connect_timeout_ms * 1000;
        int     fd = -1;
        while (fd < 0) {
            fd = connect_once(host, port, dl);
            if (fd >= 0) {
                break;
            }
            if (now_us() >= dl) {
                return fail("could not connect to hub " + c.peers[0] + " within " +
                            std::to_string(c.connect_timeout_ms) + " ms");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        links.assign(1, link{});
        links[0].fd = fd;
        std::string h = hello_payload(c);
        if (!send_frame(links[0], OP_HELLO, h.data(), h.size(), dl)) {
            return false;
        }
        std::string a;
        if (!recv_var(links[0], OP_ACK, a, dl)) {
            return false;
        }
        uint32_t status = 0;
        if (a.size() < 4) {
            return fail("malformed ACK");
        }
        memcpy(&status, a.data(), 4);
        if (status != 0) {
            return fail("handshake rejected by hub: " + a.substr(4));
        }
        return true;
    }

    // ---- full-mesh link (Task 30) ----------------------------------------

    // Leaf<->leaf link of a 3-rank mesh, stored as links[1] on the leaves (links[0] = the hub). The lower leaf (rank 1) accepts, the higher
    // (rank 2) connects to mesh_addrs[1]; both send / validate a HELLO (protocol, build, n_ranks, wire word incl. the mesh bit) like the hub link.
    // The hub sends nothing between its ACK and the leaves' mesh-ready reports, so a readable hub link here means the hub closed it (it rejected
    // another rank, or died): give up at once instead of waiting connect_timeout_ms (the TP timeout, up to an hour) for a leaf that never comes.
    bool hub_gone() {
        if (links.empty() || links[0].fd < 0) {
            return true;
        }
        pollfd pf{links[0].fd, POLLIN, 0};
        return poll(&pf, 1, 0) > 0;
    }

    bool mesh_link_setup(const tp_config & c, int lfd) {
        const int64_t dl = now_us() + (int64_t) c.connect_timeout_ms * 1000;
        links.resize(2);
        if (rank == 1) {
            if (lfd < 0) {
                return fail("mesh: rank 1 has no listening socket for the leaf link (mesh_addrs[1] unusable?)");
            }
            for (;;) {
                const int64_t t = now_us();
                if (t >= dl) {
                    return fail("mesh: rank 2 did not connect to the leaf link within " + std::to_string(c.connect_timeout_ms) + " ms");
                }
                if (hub_gone()) {
                    return fail("mesh: the hub closed the group while rank 1 waited for rank 2 on the leaf link (see the hub's log: a rank mismatch?)");
                }
                pollfd pf{lfd, POLLIN, 0};
                poll(&pf, 1, (int) std::min<int64_t>((dl - t + 999) / 1000, 100));
                const int fd = accept(lfd, nullptr, nullptr);
                if (fd < 0) {
                    continue;
                }
                set_nodelay_nonblock(fd, tune);
                link        tmp;
                tmp.fd = fd;
                std::string payload;
                hello       h;
                const bool was_soft = soft;
                soft      = true;
                const bool good = recv_var(tmp, OP_HELLO, payload, std::min(dl, now_us() + 1000000)) && parse_hello(payload, h);
                soft      = was_soft;
                if (!good) {
                    err.clear();
                    close(fd);
                    continue;
                }
                std::string bad;
                if (h.proto != c.proto_version) {
                    bad = "protocol version mismatch on the leaf link";
                } else if (h.hash != c.build_hash) {
                    bad = "build hash mismatch on the leaf link: rank 1 '" + c.build_hash + "', rank " + std::to_string(h.rank) + " '" + h.hash + "'";
                } else if (h.n != (uint32_t) n) {
                    bad = "n_ranks mismatch on the leaf link";
                } else if (h.wire32 != wire_word(c.wire_f32, c.wire_q8, c.mesh, c.p2p_mesh)) {
                    bad = "wire mode mismatch on the leaf link: rank 1 " + wire_name(wire_word(c.wire_f32, c.wire_q8, c.mesh, c.p2p_mesh)) + ", rank " +
                          std::to_string(h.rank) + " " + wire_name(h.wire32);
                } else if (h.rank != 2) {
                    bad = "unexpected rank " + std::to_string(h.rank) + " on the leaf link (want 2)";
                }
                tmp.tx_seq = 0;
                tmp.rx_seq = 1;
                if (!bad.empty()) {
                    ack(tmp, 1, bad, now_us() + 500000);
                    close(fd);
                    return fail("mesh handshake rejected: " + bad);
                }
                const bool was_soft2 = soft;
                soft = true;
                const bool acked = ack(tmp, 0, "", dl);
                soft = was_soft2;
                if (!acked) {
                    err.clear();
                    close(fd);
                    continue;
                }
                links[1] = tmp;
                return true;
            }
        }
        // rank 2: connect to rank 1
        if (c.mesh_addrs.size() < 2 || c.mesh_addrs[1].empty()) {
            return fail("mesh: mesh_addrs[1] (the address rank 1 accepts the leaf link on) is required on rank 2");
        }
        std::string host, port;
        if (!split_host_port(c.mesh_addrs[1], host, port)) {
            return fail("mesh: bad leaf link address '" + c.mesh_addrs[1] + "' (want host:port)");
        }
        int fd = -1;
        while (fd < 0) {
            fd = connect_once(host, port, dl);
            if (fd >= 0) {
                break;
            }
            if (now_us() >= dl) {
                return fail("mesh: could not connect to the leaf link " + c.mesh_addrs[1] + " within " + std::to_string(c.connect_timeout_ms) + " ms");
            }
            if (hub_gone()) {
                return fail("mesh: the hub closed the group while rank 2 tried the leaf link " + c.mesh_addrs[1] + " (see the hub's log: a rank mismatch?)");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        links[1].fd = fd;
        const std::string h = hello_payload(c);
        if (!send_frame(links[1], OP_HELLO, h.data(), h.size(), dl)) {
            return false;
        }
        std::string a;
        for (;;) { // rank 1's ACK; keep an eye on the hub meanwhile
            pollfd pf{links[1].fd, POLLIN, 0};
            if (poll(&pf, 1, 100) > 0) {
                break;
            }
            if (hub_gone()) {
                return fail("mesh: the hub closed the group while rank 2 waited for rank 1's answer on the leaf link");
            }
            if (now_us() >= dl) {
                return fail("mesh: rank 1 did not answer on the leaf link within " + std::to_string(c.connect_timeout_ms) + " ms");
            }
        }
        if (!recv_var(links[1], OP_ACK, a, dl)) {
            return false;
        }
        uint32_t status = 0;
        if (a.size() < 4) {
            return fail("malformed ACK on the leaf link");
        }
        memcpy(&status, a.data(), 4);
        if (status != 0) {
            return fail("mesh handshake rejected by rank 1: " + a.substr(4));
        }
        return true;
    }


    // ---- point-to-point mesh (W13 M6) ----------------------------------
    // Leaf r (1 <= r < n) listens for the leaves above it and connects to every leaf below it, so the links form the complete graph without a cycle in the wait order (rank 1 only
    // accepts, rank 2 connects to 1 then accepts, ...). links is indexed by rank. Both ends send / validate a HELLO like the hub link.
    bool p2p_link_setup(const tp_config & c, int lfd) {
        const int64_t dl = now_us() + (int64_t) c.connect_timeout_ms * 1000;
        links.resize((size_t) n);
        for (int s = 1; s < rank; ++s) {
            if ((size_t) s >= c.p2p_addrs.size() || c.p2p_addrs[s].empty()) {
                return fail("p2p mesh: p2p_addrs[" + std::to_string(s) + "] is required on rank " + std::to_string(rank));
            }
            std::string host, port;
            if (!split_host_port(c.p2p_addrs[s], host, port)) {
                return fail("p2p mesh: bad address '" + c.p2p_addrs[s] + "' (want host:port)");
            }
            int fd = -1;
            while (fd < 0) {
                fd = connect_once(host, port, dl);
                if (fd >= 0) {
                    break;
                }
                if (now_us() >= dl) {
                    return fail("p2p mesh: could not connect to rank " + std::to_string(s) + " at " + c.p2p_addrs[s] + " within " + std::to_string(c.connect_timeout_ms) + " ms");
                }
                if (hub_gone()) {
                    return fail("p2p mesh: the hub closed the group while rank " + std::to_string(rank) + " connected to rank " + std::to_string(s));
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            link & l = links[(size_t) s];
            l.fd = fd;
            set_nodelay_nonblock(fd, tune);
            const std::string h = hello_payload(c);
            if (!send_frame(l, OP_HELLO, h.data(), h.size(), dl)) {
                return false;
            }
            std::string a;
            for (;;) {
                pollfd pf{l.fd, POLLIN, 0};
                if (poll(&pf, 1, 100) > 0) {
                    break;
                }
                if (hub_gone()) {
                    return fail("p2p mesh: the hub closed the group while rank " + std::to_string(rank) + " waited for rank " + std::to_string(s));
                }
                if (now_us() >= dl) {
                    return fail("p2p mesh: rank " + std::to_string(s) + " did not answer within " + std::to_string(c.connect_timeout_ms) + " ms");
                }
            }
            if (!recv_var(l, OP_ACK, a, dl)) {
                return false;
            }
            uint32_t status = 0;
            if (a.size() < 4) {
                return fail("p2p mesh: malformed ACK");
            }
            memcpy(&status, a.data(), 4);
            if (status != 0) {
                return fail("p2p mesh handshake rejected by rank " + std::to_string(s) + ": " + a.substr(4));
            }
        }
        int want = n - 1 - rank;   // leaves above this one connect here
        while (want > 0) {
            if (lfd < 0) {
                return fail("p2p mesh: rank " + std::to_string(rank) + " has no listening socket for the leaves above it (p2p_addrs unusable?)");
            }
            const int64_t t = now_us();
            if (t >= dl) {
                return fail("p2p mesh: " + std::to_string(want) + " higher rank(s) did not connect within " + std::to_string(c.connect_timeout_ms) + " ms");
            }
            if (hub_gone()) {
                return fail("p2p mesh: the hub closed the group while rank " + std::to_string(rank) + " waited for the leaves above it");
            }
            pollfd pf{lfd, POLLIN, 0};
            poll(&pf, 1, (int) std::min<int64_t>((dl - t + 999) / 1000, 100));
            const int fd = accept(lfd, nullptr, nullptr);
            if (fd < 0) {
                continue;
            }
            set_nodelay_nonblock(fd, tune);
            link        tmp;
            tmp.fd = fd;
            std::string payload;
            hello       h;
            const bool was_soft = soft;
            soft      = true;
            const bool good = recv_var(tmp, OP_HELLO, payload, std::min(dl, now_us() + 1000000)) && parse_hello(payload, h);
            soft      = was_soft;
            if (!good) {
                err.clear();
                close(fd);
                continue;
            }
            std::string bad;
            if (h.proto != c.proto_version) {
                bad = "protocol version mismatch on the p2p link";
            } else if (h.hash != c.build_hash) {
                bad = "build hash mismatch on the p2p link";
            } else if (h.n != (uint32_t) n) {
                bad = "n_ranks mismatch on the p2p link";
            } else if (h.wire32 != wire_word(c.wire_f32, c.wire_q8, c.mesh, c.p2p_mesh)) {
                bad = "wire mode mismatch on the p2p link: rank " + std::to_string(rank) + " " + wire_name(wire_word(c.wire_f32, c.wire_q8, c.mesh, c.p2p_mesh)) + ", rank " +
                      std::to_string(h.rank) + " " + wire_name(h.wire32);
            } else if ((int) h.rank <= rank || (int) h.rank >= n) {
                bad = "unexpected rank " + std::to_string(h.rank) + " on the p2p link of rank " + std::to_string(rank);
            } else if (links[h.rank].fd >= 0) {
                bad = "rank " + std::to_string(h.rank) + " connected twice on the p2p link";
            }
            tmp.tx_seq = 0;
            tmp.rx_seq = 1;
            if (!bad.empty()) {
                ack(tmp, 1, bad, now_us() + 500000);
                close(fd);
                return fail("p2p mesh handshake rejected: " + bad);
            }
            const bool was_soft2 = soft;
            soft = true;
            const bool acked = ack(tmp, 0, "", dl);
            soft = was_soft2;
            if (!acked) {
                err.clear();
                close(fd);
                continue;
            }
            links[h.rank] = tmp;
            --want;
        }
        return true;
    }

    // Leaf: tell the hub whether the mesh is up (status 0) or why not (status 1 + text), so the hub's create() fails at startup with the reason
    // instead of the group hanging on the first collective.
    bool mesh_report_ready(bool up, const std::string & why, int64_t dl) {
        bool prev = soft;
        soft      = true;
        const bool ok = ack(links[0], up ? 0 : 1, why, dl);
        soft      = prev;
        return ok;
    }

    // Hub: wait for every leaf's mesh-ready frame (after hub_setup).
    bool hub_wait_mesh_ready(const tp_config & c) {
        const int64_t dl = now_us() + (int64_t) c.connect_timeout_ms * 1000;
        for (int r = 1; r < n; r++) {
            std::string a;
            if (!recv_var(links[r], OP_ACK, a, dl)) {
                return fail("mesh: rank " + std::to_string(r) + " did not report the leaf link ready (" + err + ")");
            }
            uint32_t status = 1;
            if (a.size() >= 4) {
                memcpy(&status, a.data(), 4);
            }
            if (status != 0) {
                return fail("mesh: rank " + std::to_string(r) + " could not bring the leaf link up: " + (a.size() > 4 ? a.substr(4) : std::string("?")));
            }
        }
        return true;
    }

    // ---- collectives -----------------------------------------------------

    static int64_t first_nonfinite_half(const uint16_t * h, size_t n) { return tp_reduce::first_nonfinite_half(h, n); }
    static int64_t first_unrepresentable_f32(const float * d, size_t n) { return tp_reduce::first_unrepresentable_f32(d, n); }

    std::string overflow_msg(const char * what, int r, int64_t idx, float v) const {
        return "F16 overflow/non-finite in allreduce: rank " + std::to_string(r) + " element " + std::to_string(idx) +
               " value " + std::to_string(v) + " (" + what + ")";
    }

    // Receives the header of an allreduce frame (or a whole ERROR frame). Returns 1: ok, `nb` payload bytes follow on the link;
    // 0: remote error (text in remote); -1: failure (fail() already called).
    int recv_allreduce_hdr(link & l, size_t nb, int64_t dl, std::string & remote) {
        if (l.fd < 0) {
            fail("receive on closed link");
            return -1;
        }
        frame_hdr h;
        const int64_t tw0 = now_us();
        const bool    got_hdr = recv_exact(l.fd, &h, sizeof(h), dl);
        st.wait_us_total += (uint64_t) (now_us() - tw0);
        if (!got_hdr) {
            return -1;
        }
        if (h.magic != TP_MAGIC) {
            fail("bad frame magic (stream desync)");
            return -1;
        }
        if (h.seq != l.rx_seq) {
            fail("sequence mismatch: expected " + std::to_string(l.rx_seq) + ", got " + std::to_string(h.seq));
            return -1;
        }
        l.rx_seq++;
        if (h.op == OP_ERROR) {
            if (h.len > 4096) {
                fail("oversize ERROR frame");
                return -1;
            }
            remote.resize(h.len);
            if (h.len && !recv_exact(l.fd, &remote[0], h.len, dl)) {
                return -1;
            }
            return 0;
        }
        if (h.op != OP_ALLREDUCE) {
            fail(std::string("wrong op: expected ALLREDUCE, got ") + op_name(h.op));
            return -1;
        }
        if (h.len != nb) {
            fail("length mismatch on ALLREDUCE: expected " + std::to_string(nb) + " bytes, got " + std::to_string(h.len));
            return -1;
        }
        return 1;
    }

    // Receives an allreduce payload or an ERROR frame. Returns 1 ok, 0 remote error (text in
    // remote), -1 failure (fail() already called).
    int recv_allreduce(link & l, void * buf, size_t nb, int64_t dl, std::string & remote) {
        const int rc = recv_allreduce_hdr(l, nb, dl, remote);
        if (rc != 1) {
            return rc;
        }
        return recv_exact(l.fd, buf, nb, dl) ? 1 : -1;
    }

    // Sends one frame (op, payload) to every leaf at once: the links are served round-robin so that all of them stream
    // concurrently (a blocking send to leaf 1 would keep leaf 2 idle for the whole payload).
    bool send_frame_all_leaves(uint32_t op, const void * payload, size_t len, int64_t dl) {
        struct tx {
            int       fd;
            frame_hdr h;
            iovec     iov[2];
            int       cnt;
            size_t    total;
            iovec *   cur;
        };
        std::vector<tx> txs((size_t) n - 1);
        for (int r = 1; r < n; r++) {
            if (links[r].fd < 0) {
                return fail("send on closed link");
            }
            tx & t = txs[(size_t) r - 1];
            t.fd = links[r].fd;
            t.h  = frame_hdr{TP_MAGIC, op, links[r].tx_seq++, (uint32_t) len};
            t.iov[0] = {&t.h, sizeof(t.h)};
            t.iov[1] = {const_cast<void *>(payload), len};
            t.cnt    = len ? 2 : 1;
            t.cur    = t.iov;
            t.total  = sizeof(t.h) + len;
            st.bytes_sent += sizeof(t.h) + len;
        }
        std::vector<pollfd> pfs;
        for (;;) {
            bool any = false, progress = false;
            pfs.clear();
            for (auto & t : txs) {
                if (t.total == 0) {
                    continue;
                }
                any = true;
                msghdr m{};
                m.msg_iov    = t.cur;
                m.msg_iovlen = t.cnt;
                ssize_t r    = sendmsg(t.fd, &m, MSG_NOSIGNAL);
                if (r > 0) {
                    progress = true;
                    t.total -= (size_t) r;
                    size_t left = (size_t) r;
                    while (t.cnt > 0 && left >= t.cur->iov_len) {
                        left -= t.cur->iov_len;
                        t.cur++;
                        t.cnt--;
                    }
                    if (t.cnt > 0 && left > 0) {
                        t.cur->iov_base = (char *) t.cur->iov_base + left;
                        t.cur->iov_len -= left;
                    }
                    continue;
                }
                if (r < 0 && errno == EINTR) {
                    progress = true;
                    continue;
                }
                if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                    pfs.push_back(pollfd{t.fd, POLLOUT, 0});
                    continue;
                }
                return fail(std::string("send failed: ") + strerror(r < 0 ? errno : EPIPE));
            }
            if (!any) {
                return true;
            }
            if (!progress) {
                const int64_t rem = dl - now_us();
                if (rem <= 0) {
                    return fail("send timeout");
                }
                poll(pfs.data(), (nfds_t) pfs.size(), (int) std::min<int64_t>((rem + 999) / 1000, 100));
            }
        }
    }

    // F32 wire mode (tests / numerical debugging): the same protocol with 4-byte elements and no rounding. A
    // non-finite value is the only failure (there is no F16 overflow to hit).
    bool wire32 = true; // set from tp_config::wire_f32 in create()
    bool wireq8 = false; // tp_config::wire_q8
    bool nonfinite_ok = false; // tp_comm::set_nonfinite_passthrough (F32 wire only)
    bool p2p_on = false;  // tp_config::p2p_mesh: links[r] is the direct link to rank r
    bool mesh_on = false; // tp_config::mesh: the all-reduce is a full mesh (Task 30)

    // -1 when every value is finite, or when non-finite values pass this F32 collective (nonfinite_ok)
    int64_t first_nonfinite_f32(tp_reduce::pool & p, const float * d, size_t n) { return nonfinite_ok ? -1 : tp_reduce::first_nonfinite_f32(p, d, n); }
    int64_t first_unrepresentable_f32(tp_reduce::pool & p, const float * d, size_t n) { return tp_reduce::first_unrepresentable_f32(p, d, n); }

    bool send_error(link & l, const std::string & msg, int64_t dl) {
        // best effort: the peer may already be gone
        bool prev = soft;
        soft      = true;
        bool ok   = send_frame(l, OP_ERROR, msg.data(), msg.size(), dl);
        soft      = prev;
        return ok;
    }

    // Hub side of both wires, shared: receives every leaf's partial (headers first, then the payloads in chunks that are
    // summed on arrival, leaf by leaf in rank order: acc = own + leaf1 + leaf2 element by element, whatever the chunking).
    // `wire_bytes(k)` = bytes of k consecutive elements on the wire (chunks start at multiples of AR_CHUNK, a multiple of the
    // q8 block, so every chunk is a whole run of blocks); `accum(acc, chunk_bytes, len)` adds one received chunk into acc[0, len).
    // Header phase of the hub side: one frame header per leaf (payload not read). pend[r] = 1: leaf r's payload follows.
    // false = I/O failure (fail() already called); a leaf's abort text lands in abort_msg / bad_leaf.
    bool hub_collect_headers(size_t nb, std::vector<char> & pend, std::string & abort_msg, int & bad_leaf, int64_t dl) {
        pend.assign((size_t) n, 0);
        for (int r = 1; r < n; r++) {
            std::string remote;
            bool        was_soft = soft;
            if (!abort_msg.empty()) {
                soft = true; // best-effort drain
            }
            int rc = recv_allreduce_hdr(links[r], nb, dl, remote);
            soft   = was_soft;
            if (rc < 0) {
                if (abort_msg.empty()) {
                    return false; // I/O failure: fail() already tore everything down
                }
                err.clear();
                bad_leaf = bad_leaf < 0 ? r : bad_leaf;
                continue;
            }
            if (rc == 0) {
                if (abort_msg.empty()) {
                    abort_msg = remote;
                }
                bad_leaf = r;
                continue;
            }
            pend[(size_t) r] = 1;
        }
        return true;
    }

    template <typename Acc, typename Bytes>
    bool hub_collect(float * data, size_t n_el, Bytes wire_bytes, uint8_t * chunk_buf, std::string & abort_msg, int & bad_leaf,
                     int64_t dl, Acc accum, std::vector<char> * pend_in = nullptr) {
        const size_t        nb = wire_bytes(n_el);
        std::vector<char>   pend_local;
        if (!pend_in && !hub_collect_headers(nb, pend_local, abort_msg, bad_leaf, dl)) {
            return false;
        }
        std::vector<char> & pend = pend_in ? *pend_in : pend_local;
        // After a problem the remaining leaves' partials are still drained so closing does not RST the error frame away.
        for (size_t off = 0; off < n_el; off += AR_CHUNK) {
            const size_t len = std::min(AR_CHUNK, n_el - off);
            for (int r = 1; r < n; r++) {
                if (!pend[(size_t) r]) {
                    continue;
                }
                bool was_soft = soft;
                if (!abort_msg.empty()) {
                    soft = true;
                }
                const bool ok = recv_exact(links[r].fd, chunk_buf, wire_bytes(len), dl);
                soft          = was_soft;
                if (!ok) {
                    if (abort_msg.empty()) {
                        return false;
                    }
                    err.clear();
                    bad_leaf         = bad_leaf < 0 ? r : bad_leaf;
                    pend[(size_t) r] = 0;
                    continue;
                }
                if (abort_msg.empty()) {
                    accum(data + off, chunk_buf, len);
                }
            }
        }
        return true;
    }

    // Hub side of a long F32 all-reduce once every leaf header is in: for each chunk, receive leaf 1's then leaf 2's piece, add them to
    // the hub's own (acc = own + leaf1 + leaf2, element by element: bit-identical to the unchunked sum), check the chunk for
    // non-finite values and send it to every leaf at once, then go on to the next chunk while the leaves are still reading this one.
    // The frame is the ordinary ALLREDUCE frame (header first, payload after): the leaves cannot tell. Because the header is out
    // before the sum is known, a non-finite sum found in a later chunk cannot be reported as an ERROR frame: the remaining chunks are
    // sent as they are and the hub returns false (overflow_fail) after the last one; the leaves return true with a non-finite sum.
    bool hub_stream32(float * data, size_t n_el, const std::vector<char> & pend, int64_t dl) {
        const size_t nb = n_el * sizeof(float);
        std::vector<frame_hdr> hdrs((size_t) n);
        for (int r = 1; r < n; r++) {
            if (links[r].fd < 0) {
                return fail("send on closed link");
            }
            hdrs[(size_t) r] = frame_hdr{TP_MAGIC, OP_ALLREDUCE, links[r].tx_seq++, (uint32_t) nb};
            st.bytes_sent += sizeof(frame_hdr) + nb;
        }
        f32_buf.resize(std::min(n_el, pipe_el));
        std::string late_msg;
        for (size_t off = 0; off < n_el; off += pipe_el) {
            const size_t len = std::min(pipe_el, n_el - off);
            for (int r = 1; r < n; r++) {
                if (!pend[(size_t) r]) {
                    return fail("internal: streaming all-reduce with a leaf that sent no payload"); // callers enter only with no abort
                }
                if (!recv_exact(links[r].fd, f32_buf.data(), len * sizeof(float), dl)) {
                    return false;
                }
                tp_reduce::f32_acc(data + off, f32_buf.data(), len);
            }
            const int64_t bad = first_nonfinite_f32(rpool(), data + off, len);
            if (bad >= 0 && late_msg.empty()) {
                // Task 24: the header is already out, so the leaves cannot be told with an ERROR frame. The rest of the reduce is sent as it is (the leaves
                // read a full frame either way, every link stays in step) and the hub alone reports the failure after the last chunk; the caller fails
                // the request and clears the sequence on every rank
                late_msg = overflow_msg("sum over all ranks", 0, (int64_t) off + bad, data[off + bad]);
            }
            for (int r = 1; r < n; r++) {
                iovec iov[2] = {{&hdrs[(size_t) r], sizeof(frame_hdr)}, {data + off, len * sizeof(float)}};
                if (off == 0) {
                    if (!send_iov(links[r].fd, iov, 2, dl)) {
                        return false;
                    }
                } else if (!send_iov(links[r].fd, iov + 1, 1, dl)) {
                    return false;
                }
            }
            if (off + len < n_el) {
                st.pipelined_chunks++;
            }
        }
        return late_msg.empty() ? true : overflow_fail(late_msg);
    }

    bool allreduce32(float * data, size_t n_el) {
        if (n == 1 || n_el == 0) {
            return true;
        }
        int64_t t0 = now_us();
        int64_t dl = deadline();
        size_t  nb = n_el * sizeof(float);
        if (rank == 0) {
            f32_buf.resize(std::min(n_el, AR_CHUNK));
            std::string abort_msg;
            int64_t     own_bad = first_nonfinite_f32(rpool(), data, n_el);
            if (own_bad >= 0) {
                abort_msg = overflow_msg("hub partial", 0, own_bad, data[own_bad]);
            }
            int bad_leaf = -1;
            std::vector<char> pend;
            if (!hub_collect_headers(nb, pend, abort_msg, bad_leaf, dl)) {
                return false;
            }
            if (abort_msg.empty() && n_el > pipe_el) {
                // headers are in and nobody aborted: sum and broadcast chunk by chunk (same sums in the same order)
                if (!hub_stream32(data, n_el, pend, dl)) {
                    return false;
                }
                st.allreduce_count++;
                st.allreduce_us_total += (uint64_t) (now_us() - t0);
                return true;
            }
            if (!hub_collect(data, n_el, [](size_t k) { return k * sizeof(float); }, (uint8_t *) f32_buf.data(), abort_msg, bad_leaf, dl,
                             [&](float * acc, const uint8_t * c, size_t len) { tp_reduce::f32_acc(acc, (const float *) c, len); }, &pend)) {
                return false;
            }
            if (abort_msg.empty()) {
                int64_t sb = first_nonfinite_f32(rpool(), data, n_el);
                if (sb >= 0) {
                    abort_msg = overflow_msg("sum over all ranks", 0, sb, data[sb]);
                }
            }
            if (!abort_msg.empty()) {
                for (int r = 1; r < n; r++) {
                    if (r != bad_leaf) {
                        send_error(links[r], abort_msg, dl);
                    }
                }
                return overflow_fail(abort_msg);
            }
            if (!send_frame_all_leaves(OP_ALLREDUCE, data, nb, dl)) {
                return false;
            }
        } else {
            int64_t bi = first_nonfinite_f32(rpool(), data, n_el);
            if (bi >= 0) {
                std::string m = overflow_msg("leaf partial", rank, bi, data[bi]);
                send_error(links[0], m, dl);
                return overflow_fail(m);
            }
            if (n_el > conc_el) {
                // A frame larger than the socket buffers cannot be sent whole before the first byte is read: the hub streams its sums back chunk by chunk while this leaf is
                // still sending, so both ends end up blocked in send() with full buffers (found on the real ring: the 132 MB logits gather of a training step timed out; the
                // serving frames are a few MB). Send from a thread, receive into a second buffer (the partial in `data` is still being read by the sender), adopt the sum.
                std::vector<float> sum(n_el);
                bool               sent = false;
                std::thread        tx([&] { sent = send_frame(links[0], OP_ALLREDUCE, data, nb, dl); });
                std::string        remote;
                const int          rc = recv_allreduce(links[0], sum.data(), nb, dl, remote);
                if (rc < 0 && links[0].fd >= 0) {
                    shutdown(links[0].fd, SHUT_RDWR);   // a failed receive must not leave the sender blocked in send() until the deadline
                }
                tx.join();
                if (rc < 0 || !sent) {
                    return false;
                }
                if (rc == 0) {
                    return hub_abort_fail(remote);
                }
                memcpy(data, sum.data(), nb);
            } else {
                if (!send_frame(links[0], OP_ALLREDUCE, data, nb, dl)) {
                    return false;
                }
                std::string remote;
                int         rc = recv_allreduce(links[0], data, nb, dl, remote);
                if (rc < 0) {
                    return false;
                }
                if (rc == 0) {
                    return hub_abort_fail(remote);
                }
            }
        }
        st.allreduce_count++;
        st.allreduce_us_total += (uint64_t) (now_us() - t0);
        return true;
    }

    // ---- full-mesh all-reduce (Task 30) ----------------------------------
    //
    // Every rank sends its partial to every other rank at the same time and receives theirs; every rank then sums locally in the SAME order,
    // (r0 + r1) + r2, element by element, on identical bytes, so all ranks hold bit-identical results and (F32 wire) the same bits as the hub
    // path. One network transit instead of gather + broadcast. The frame is the ordinary ALLREDUCE frame (header + payload) on each rank pair's
    // link; hub links carry one frame per direction per reduce, so the sequence numbers stay aligned with the star collectives.
    //
    // One thread per rank drives both links: non-blocking sendmsg / recv on both sockets in one loop (spin, then poll), and a chunk is summed as soon as
    // every peer's bytes for it have arrived (mesh_el elements), so the sum of chunk k overlaps the transit of chunk k+1.
    //
    // Non-finite / out-of-range partial on any rank: that rank sends an ERROR frame instead of its payload to every peer (the peers read it
    // in place of the ALLREDUCE frame) and every rank still drains every frame, so every rank fails THIS collective, no link falls out of step
    // and the group survives (same surface as the hub path). A non-finite SUM is detected identically on every rank (same bytes, same order).
    enum class mx_kind { F32, F16, Q8 };

    struct mx_peer {
        int       rank = 0;
        link *    l    = nullptr;
        // tx: header + payload, or header + error text
        frame_hdr txh{};
        iovec     iov[2]{};
        iovec *   cur     = nullptr;
        int       cnt     = 0;
        size_t    tx_left = 0;
        // rx
        frame_hdr rxh{};
        size_t    hdr_got  = 0;
        bool      hdr_ok   = false;
        uint8_t * dst      = nullptr;
        size_t    rx_total = 0;
        size_t    rx_got   = 0;
        size_t    rx_nb    = 0; // expected ALLREDUCE payload from this peer
        bool      rx_err   = false;
        std::string remote;
        bool      rx_done  = false;
    };

    // Payloads above this many elements take the hub path even in a mesh group (every rank sees the same count, so every rank picks the same path;
    // the leaf links exist either way). Measured on the real links (f32): the mesh wins up to 16 rows (65536 floats: 327 -> ~265 us) and loses above
    // about 20 rows (128 rows: 1.76 ms hub, 2.05 ms mesh) because one thread then copies both links' bytes. 0 = no limit.
    size_t mesh_max_el = [] { const char * v = getenv("LLAMA_TP_MESH_MAX_EL"); return v ? (size_t) std::max(0, atoi(v)) : (size_t) 65536; }();
    bool   use_mesh(size_t n_el) const { return mesh_on && n > 1 && ((rdma.active && !wire32 && !wireq8) || mesh_max_el == 0 || n_el <= mesh_max_el); }
    // chunk (elements) summed per step; a whole number of q8 blocks so a chunk never starts inside a block
    size_t mesh_el = [] {
        const char * v = getenv("LLAMA_TP_MESH_EL");
        const size_t e = v ? (size_t) std::max(256, atoi(v)) : (size_t) 8192;
        return e / tp_reduce::Q8_BLOCK * tp_reduce::Q8_BLOCK;
    }();
    std::vector<float>    mesh_res;                 // the sum, until every send has left (the own partial is still being read)
    std::vector<uint8_t>  mesh_stage[3];            // each peer's partial, indexed by rank
    std::vector<uint16_t> mesh_half;                // own wire image (F16) / rounding scratch

    link * peer_link(int r) {
        if (rank == 0) {
            return (r >= 1 && r < n) ? &links[r] : nullptr;
        }
        if (r == 0) {
            return &links[0];
        }
        return links.size() > 1 ? &links[1] : nullptr; // the leaf<->leaf link (3 ranks)
    }

    // Drives every peer's tx and rx until all are complete. `on_progress` runs after each pass that moved bytes (it sums the chunks that are
    // complete on every peer). false = I/O failure or desync (fail() already called).
    template <typename F>
    bool mesh_pump(mx_peer * ps, int np, int64_t dl, F && on_progress) {
        int64_t spin_end  = now_us() + spin_us;
        int64_t idle_from = 0;
        for (;;) {
            bool progress = false, all_done = true;
            pollfd pfs[3];
            int    npf = 0;
            for (int i = 0; i < np; i++) {
                mx_peer & p = ps[i];
                if (p.tx_left > 0) {
                    msghdr m{};
                    m.msg_iov    = p.cur;
                    m.msg_iovlen = p.cnt;
                    const ssize_t r = sendmsg(p.l->fd, &m, MSG_NOSIGNAL);
                    if (r > 0) {
                        progress = true;
                        p.tx_left -= (size_t) r;
                        size_t left = (size_t) r;
                        while (p.cnt > 0 && left >= p.cur->iov_len) {
                            left -= p.cur->iov_len;
                            p.cur++;
                            p.cnt--;
                        }
                        if (p.cnt > 0 && left > 0) {
                            p.cur->iov_base = (char *) p.cur->iov_base + left;
                            p.cur->iov_len -= left;
                        }
                    } else if (r < 0 && errno == EINTR) {
                        progress = true;
                    } else if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                        // wait for POLLOUT below
                    } else {
                        return fail(std::string("mesh send to rank ") + std::to_string(p.rank) + " failed: " + strerror(r < 0 ? errno : EPIPE));
                    }
                }
                if (!p.rx_done) {
                    for (;;) { // read as much as is there on this link
                        void * into;
                        size_t want;
                        if (!p.hdr_ok) {
                            into = (char *) &p.rxh + p.hdr_got;
                            want = sizeof(frame_hdr) - p.hdr_got;
                        } else {
                            into = p.dst + p.rx_got;
                            want = p.rx_total - p.rx_got;
                        }
                        if (want == 0) {
                            break;
                        }
                        const ssize_t r = recv(p.l->fd, into, want, 0);
                        if (r > 0) {
                            progress = true;
                            st.bytes_received += (uint64_t) r;
                            if (!p.hdr_ok) {
                                p.hdr_got += (size_t) r;
                                if (p.hdr_got < sizeof(frame_hdr)) {
                                    continue;
                                }
                                if (p.rxh.magic != TP_MAGIC) {
                                    return fail("bad frame magic (stream desync) from rank " + std::to_string(p.rank));
                                }
                                if (p.rxh.seq != p.l->rx_seq) {
                                    return fail("sequence mismatch from rank " + std::to_string(p.rank) + ": expected " + std::to_string(p.l->rx_seq) +
                                                ", got " + std::to_string(p.rxh.seq));
                                }
                                p.l->rx_seq++;
                                if (p.rxh.op == OP_ERROR) {
                                    if (p.rxh.len > 4096) {
                                        return fail("oversize ERROR frame");
                                    }
                                    p.rx_err   = true;
                                    p.remote.assign(p.rxh.len, '\0');
                                    p.dst      = (uint8_t *) &p.remote[0];
                                    p.rx_total = p.rxh.len;
                                } else if (p.rxh.op != OP_ALLREDUCE) {
                                    return fail(std::string("wrong op from rank ") + std::to_string(p.rank) + ": expected ALLREDUCE, got " + op_name(p.rxh.op));
                                } else if (p.rxh.len != p.rx_nb) {
                                    return fail("length mismatch on ALLREDUCE from rank " + std::to_string(p.rank) + ": expected " + std::to_string(p.rx_nb) +
                                                " bytes, got " + std::to_string(p.rxh.len));
                                } else {
                                    p.rx_total = p.rx_nb;
                                }
                                p.hdr_ok = true;
                            } else {
                                p.rx_got += (size_t) r;
                            }
                            continue;
                        }
                        if (r == 0) {
                            return fail("peer closed connection (rank " + std::to_string(p.rank) + ")");
                        }
                        if (errno == EINTR) {
                            continue;
                        }
                        if (errno != EAGAIN && errno != EWOULDBLOCK) {
                            return fail(std::string("mesh recv from rank ") + std::to_string(p.rank) + " failed: " + strerror(errno));
                        }
                        break;
                    }
                    if (p.hdr_ok && p.rx_got == p.rx_total) {
                        p.rx_done = true;
                    }
                }
                if (p.tx_left > 0 || !p.rx_done) {
                    all_done = false;
                    pfs[npf++] = pollfd{p.l->fd, (short) ((p.rx_done ? 0 : POLLIN) | (p.tx_left > 0 ? POLLOUT : 0)), 0};
                }
            }
            if (progress) {
                on_progress();
            }
            if (all_done) {
                return true;
            }
            const int64_t t = now_us();
            if (progress) {
                if (idle_from) {
                    st.wait_us_total += (uint64_t) (t - idle_from);
                    idle_from = 0;
                }
                spin_end = t + spin_us;
                continue;
            }
            if (!idle_from) {
                idle_from = t;
            }
            if (t >= dl) {
                return fail("receive timeout (mesh all-reduce)");
            }
            if (t < spin_end) {
                continue;
            }
            poll(pfs, (nfds_t) npf, (int) std::min<int64_t>((dl - t + 999) / 1000, 100));
        }
    }

    bool mesh_allreduce(float * data, size_t n_el, mx_kind kind) {
        if (broken) {
            return false;
        }
        if (n_el == 0) {
            return true; // callers dispatch here only with n > 1 (a single rank has nothing to exchange)
        }
        const int64_t t0 = now_us();
        const int64_t dl = deadline();
        const int     np = n - 1;
        const size_t  nb_w = kind == mx_kind::Q8 ? tp_reduce::q8_bytes(n_el) : n_el * (kind == mx_kind::F32 ? sizeof(float) : sizeof(uint16_t));
        const size_t  nb_0 = n_el * sizeof(float);
        // payload bytes rank r puts on the wire: rank 0 always sends F32 (the hub path adds the hub's own partial unrounded, and the mesh must give
        // the same bits); the leaves send their wire format (F32 / F16 / q8)
        auto bytes_of = [&](int r) { return r == 0 ? nb_0 : nb_w; };
        // elements of rank r's payload that are complete after `got` bytes
        auto el_of = [&](int r, size_t got) -> size_t {
            if (r == 0 || kind == mx_kind::F32) {
                return got / sizeof(float);
            }
            if (kind == mx_kind::F16) {
                return got / sizeof(uint16_t);
            }
            return got >= nb_w ? n_el : got / tp_reduce::Q8_BLOCK_BYTES * tp_reduce::Q8_BLOCK;
        };

        // own wire image + the finite / representable check BEFORE anything is sent (the same checks, per role, as the hub path)
        const uint8_t * own = (const uint8_t *) data;
        std::string     own_err;
        if (kind == mx_kind::F32) {
            const int64_t bad = first_nonfinite_f32(rpool(), data, n_el);
            if (bad >= 0) {
                own_err = overflow_msg(rank == 0 ? "hub partial" : "leaf partial", rank, bad, data[bad]);
            }
        } else if (rank == 0) {
            const int64_t bad = first_unrepresentable_f32(rpool(), data, n_el);
            if (bad >= 0) {
                own_err = overflow_msg("hub partial", 0, bad, data[bad]);
            }
        } else if (kind == mx_kind::F16) {
            mesh_half.resize(n_el);
            tp_reduce::f32_to_f16(rpool(), data, mesh_half.data(), n_el);
            const int64_t bad = tp_reduce::first_nonfinite_half(rpool(), mesh_half.data(), n_el);
            if (bad >= 0) {
                own_err = overflow_msg("leaf partial", rank, bad, data[bad]);
            }
            own = (const uint8_t *) mesh_half.data();
        } else {
            q8_out.resize(nb_w);
            if (!tp_reduce::q8_quantize(rpool(), data, q8_out.data(), n_el)) {
                int64_t bi = tp_reduce::first_nonfinite_f32(rpool(), data, n_el);
                if (bi < 0) {
                    bi = tp_reduce::first_unrepresentable_f32(rpool(), data, n_el);
                }
                own_err = overflow_msg("leaf partial", rank, bi >= 0 ? bi : 0, bi >= 0 ? data[bi] : 0.0f);
            }
            own = q8_out.data();
        }

        if (rdma.active && kind == mx_kind::F16 && n <= 3) {
            if (rank == 0) {
                mesh_half.resize(n_el);
                tp_reduce::f32_to_f16(rpool(), data, mesh_half.data(), n_el);
            }
            half_buf.resize(n_el);
            const size_t chunk_el = tp_rdma_mesh::kChunkBytes / sizeof(uint16_t);
            for (size_t off = 0; off < n_el; off += chunk_el) {
                const size_t cnt = std::min(chunk_el, n_el - off);
                const uint16_t * ptrs[3] = { nullptr, nullptr, nullptr };
                if (!rdma.exchange_f16(mesh_half.data() + off, cnt * sizeof(uint16_t), ptrs, (int64_t) timeout_ms * 1000)) {
                    return fail("RDMA mesh_allreduce failed: " + rdma.err);
                }
                const bool sum_ok = (n == 2)
                    ? tp_reduce::f16_sum2_to_f16(ptrs[0], ptrs[1], half_buf.data() + off, cnt)
                    : tp_reduce::f16_sum3_to_f16(ptrs[0], ptrs[1], ptrs[2], half_buf.data() + off, cnt);
                if (!sum_ok) {
                    if (!own_err.empty()) {
                        return overflow_fail(own_err);
                    }
                    return overflow_fail(overflow_msg("sum over all ranks (RDMA)", 0, 0, INFINITY));
                }
            }
            if (!own_err.empty()) {
                return overflow_fail(own_err);
            }
            tp_reduce::f16_to_f32(rpool(), half_buf.data(), data, n_el);
            st.allreduce_count++;
            st.mesh_allreduces++;
            st.allreduce_us_total += (uint64_t) (now_us() - t0);
            st.bytes_sent += nb_w * (size_t) (n - 1);
            return true;
        }

        mx_peer ps[2];
        int     k = 0;
        for (int r = 0; r < n; r++) {
            if (r == rank) {
                continue;
            }
            mx_peer & p = ps[k++];
            p.rank      = r;
            p.l         = peer_link(r);
            if (!p.l || p.l->fd < 0) {
                return fail("mesh send on closed link (rank " + std::to_string(r) + ")");
            }
            const uint8_t * pay    = own_err.empty() ? own : (const uint8_t *) own_err.data();
            const size_t    pay_nb = own_err.empty() ? bytes_of(rank) : own_err.size();
            p.txh     = frame_hdr{TP_MAGIC, own_err.empty() ? (uint32_t) OP_ALLREDUCE : (uint32_t) OP_ERROR, p.l->tx_seq++, (uint32_t) pay_nb};
            p.iov[0]  = {&p.txh, sizeof(frame_hdr)};
            p.iov[1]  = {const_cast<uint8_t *>(pay), pay_nb};
            p.cur     = p.iov;
            p.cnt     = pay_nb ? 2 : 1;
            p.tx_left = sizeof(frame_hdr) + pay_nb;
            st.bytes_sent += p.tx_left;
            p.rx_nb = bytes_of(r);
            mesh_stage[r].resize(p.rx_nb);
            p.dst = mesh_stage[r].data();
        }
        mesh_res.resize(n_el);

        // contributions by rank: the own wire image or the peer's staged bytes
        auto contrib = [&](int r) -> const uint8_t * { return r == rank ? own : mesh_stage[r].data(); };
        // chunks are summed as every peer's bytes for them are in. A peer's ERROR (or an own error) disables summing: the exchange is only drained.
        size_t      summed = 0;
        std::string sum_err;
        auto        sum_ready = [&]() {
            if (!own_err.empty() || !sum_err.empty()) {
                return;
            }
            size_t avail_el = n_el;
            for (int i = 0; i < np; i++) {
                if (ps[i].rx_err) {
                    return;
                }
                if (!ps[i].hdr_ok) {
                    return;
                }
                avail_el = std::min(avail_el, el_of(ps[i].rank, ps[i].rx_got));
            }
            while (summed < n_el) {
                const size_t len = std::min(mesh_el, n_el - summed);
                if (summed + len > avail_el) {
                    break;
                }
                const size_t off = summed;
                float *      R   = mesh_res.data() + off;
                if (kind == mx_kind::F32) {
                    memcpy(R, (const float *) contrib(0) + off, len * sizeof(float));
                    for (int r = 1; r < n; r++) {
                        tp_reduce::f32_acc(R, (const float *) contrib(r) + off, len);
                    }
                    const int64_t bad = first_nonfinite_f32(rpool(), R, len);
                    if (bad >= 0) {
                        sum_err = overflow_msg("sum over all ranks", 0, (int64_t) off + bad, R[bad]);
                    }
                } else {
                    // the hub path: acc = own F32 partial (rank 0) + leaf 1 + leaf 2, decoded, in rank order
                    memcpy(R, (const float *) contrib(0) + off, len * sizeof(float));
                    for (int r = 1; r < n; r++) {
                        if (kind == mx_kind::F16) {
                            tp_reduce::f16_acc(R, (const uint16_t *) contrib(r) + off, len);
                        } else {
                            tp_reduce::q8_acc(R, contrib(r) + off / tp_reduce::Q8_BLOCK * tp_reduce::Q8_BLOCK_BYTES, len);
                        }
                    }
                }
                summed += len;
            }
        };

        if (!mesh_pump(ps, np, dl, sum_ready)) {
            return false;
        }
        // a remote error frame: the peer's partial was non-finite. Everything is drained, every link is in step.
        for (int i = 0; i < np; i++) {
            if (ps[i].rx_err) {
                const std::string from = "allreduce aborted by rank " + std::to_string(ps[i].rank) + ": " + ps[i].remote;
                return ps[i].remote.rfind("F16 overflow/non-finite in allreduce", 0) == 0 ? overflow_fail(from) : fail(from);
            }
        }
        if (!own_err.empty()) {
            return overflow_fail(own_err);
        }
        sum_ready(); // the last bytes may have arrived in the final pass
        if (summed < n_el) {
            return fail("internal: mesh all-reduce finished with unsummed chunks");
        }
        if (!sum_err.empty()) {
            return overflow_fail(sum_err);
        }
        if (kind == mx_kind::F32) {
            memcpy(data, mesh_res.data(), n_el * sizeof(float));
        } else {
            mesh_half.resize(n_el);
            tp_reduce::f32_to_f16(rpool(), mesh_res.data(), mesh_half.data(), n_el);
            const int64_t sb = tp_reduce::first_nonfinite_half(rpool(), mesh_half.data(), n_el);
            if (sb >= 0) {
                return overflow_fail(overflow_msg("sum over all ranks", 0, sb, mesh_res[sb]));
            }
            tp_reduce::f16_to_f32(rpool(), mesh_half.data(), data, n_el);
        }
        st.allreduce_count++;
        st.mesh_allreduces++;
        st.allreduce_us_total += (uint64_t) (now_us() - t0);
        return true;
    }

    // Symmetric F16-in -> F16-out all-reduce (GPU F16 staging fast path).
    // Every rank sends n*2 bytes of IEEE F16; reduction happens in canonical rank order (r0 + r1) [+ r2]
    // in F32 with a single fused AVX2+F16C pass straight into `out` (write-only for WC GTT memory).
    bool allreduce_f16_raw(const uint16_t * in, uint16_t * out, size_t n_el) {
        if (broken) {
            return false;
        }
        if (n_el == 0) {
            return true;
        }
        const int64_t t0 = now_us();
        const int64_t dl = deadline();
        const size_t  nb = n_el * sizeof(uint16_t);
        if (n == 1) {
            const int64_t bad_in = tp_reduce::first_nonfinite_half(rpool(), in, n_el);
            if (bad_in >= 0) {
                return overflow_fail(overflow_msg("partial", rank, bad_in, ggml_fp16_to_fp32((ggml_fp16_t) in[bad_in])));
            }
            memcpy(out, in, nb);
            return true;
        }
        if (rdma.active && n <= 3) {
            const size_t chunk_el = tp_rdma_mesh::kChunkBytes / sizeof(uint16_t);
            for (size_t off = 0; off < n_el; off += chunk_el) {
                const size_t cnt = std::min(chunk_el, n_el - off);
                const uint16_t * ptrs[3] = { nullptr, nullptr, nullptr };
                if (!rdma.exchange_f16(in + off, cnt * sizeof(uint16_t), ptrs, (int64_t) timeout_ms * 1000)) {
                    return fail("RDMA allreduce failed: " + rdma.err);
                }
                const bool sum_ok = (n == 2)
                    ? tp_reduce::f16_sum2_to_f16(ptrs[0], ptrs[1], out + off, cnt)
                    : tp_reduce::f16_sum3_to_f16(ptrs[0], ptrs[1], ptrs[2], out + off, cnt);
                if (!sum_ok) {
                    const int64_t bad_in = tp_reduce::first_nonfinite_half(rpool(), in, n_el);
                    if (bad_in >= 0) {
                        return overflow_fail(overflow_msg("partial", rank, bad_in, ggml_fp16_to_fp32((ggml_fp16_t) in[bad_in])));
                    }
                    return overflow_fail(overflow_msg("sum over all ranks (RDMA)", 0, 0, INFINITY));
                }
            }
            st.allreduce_count++;
            st.mesh_allreduces++;
            st.allreduce_us_total += (uint64_t) (now_us() - t0);
            st.bytes_sent += nb * (size_t) (n - 1);
            return true;
        }
        const int64_t bad_in = tp_reduce::first_nonfinite_half(rpool(), in, n_el);
        std::string   own_err;
        if (bad_in >= 0) {
            own_err = overflow_msg("partial", rank, bad_in, ggml_fp16_to_fp32((ggml_fp16_t) in[bad_in]));
        }
        if (use_mesh(n_el) && n <= 3) {
            const int np = n - 1;
            mx_peer ps[2];
            int k = 0;
            for (int r = 0; r < n; ++r) {
                if (r == rank) {
                    continue;
                }
                mx_peer & p = ps[k++];
                p.rank      = r;
                p.l         = peer_link(r);
                if (!p.l || p.l->fd < 0) {
                    return fail("mesh send on closed link (rank " + std::to_string(r) + ")");
                }
                const uint8_t * pay    = own_err.empty() ? (const uint8_t *) in : (const uint8_t *) own_err.data();
                const size_t    pay_nb = own_err.empty() ? nb : own_err.size();
                p.txh     = frame_hdr{TP_MAGIC, own_err.empty() ? (uint32_t) OP_ALLREDUCE : (uint32_t) OP_ERROR, p.l->tx_seq++, (uint32_t) pay_nb};
                p.iov[0]  = {&p.txh, sizeof(frame_hdr)};
                p.iov[1]  = {const_cast<uint8_t *>(pay), pay_nb};
                p.cur     = p.iov;
                p.cnt     = pay_nb ? 2 : 1;
                p.tx_left = sizeof(frame_hdr) + pay_nb;
                st.bytes_sent += p.tx_left;
                p.rx_nb = nb;
                mesh_stage[r].resize(nb);
                p.dst = mesh_stage[r].data();
            }
            auto contrib16 = [&](int r) -> const uint16_t * {
                return r == rank ? in : (const uint16_t *) mesh_stage[r].data();
            };
            size_t summed = 0;
            bool   sum_finite = true;
            auto   sum_ready = [&]() {
                if (!own_err.empty() || !sum_finite) {
                    return;
                }
                size_t avail_el = n_el;
                for (int i = 0; i < np; ++i) {
                    if (ps[i].rx_err || !ps[i].hdr_ok) {
                        return;
                    }
                    avail_el = std::min(avail_el, ps[i].rx_got / sizeof(uint16_t));
                }
                while (summed < n_el) {
                    const size_t len = std::min(mesh_el, n_el - summed);
                    if (summed + len > avail_el) {
                        break;
                    }
                    const size_t off = summed;
                    const bool ok = (n == 2)
                        ? tp_reduce::f16_sum2_to_f16(contrib16(0) + off, contrib16(1) + off, out + off, len)
                        : tp_reduce::f16_sum3_to_f16(contrib16(0) + off, contrib16(1) + off, contrib16(2) + off, out + off, len);
                    if (!ok) {
                        sum_finite = false;
                        return;
                    }
                    summed += len;
                }
            };
            if (!mesh_pump(ps, np, dl, sum_ready)) {
                return false;
            }
            for (int i = 0; i < np; ++i) {
                if (ps[i].rx_err) {
                    const std::string from = "allreduce aborted by rank " + std::to_string(ps[i].rank) + ": " + ps[i].remote;
                    return ps[i].remote.rfind("F16 overflow/non-finite in allreduce", 0) == 0 ? overflow_fail(from) : fail(from);
                }
            }
            if (!own_err.empty()) {
                return overflow_fail(own_err);
            }
            sum_ready();
            if (!sum_finite) {
                return overflow_fail(overflow_msg("sum over all ranks", 0, (int64_t) summed, INFINITY));
            }
            if (summed < n_el) {
                return fail("internal: raw F16 mesh all-reduce finished with unsummed chunks");
            }
            st.allreduce_count++;
            st.mesh_allreduces++;
            st.allreduce_us_total += (uint64_t) (now_us() - t0);
            return true;
        }
        // Hub-spoke raw F16 path (n == 2..N when mesh is off or n_el > mesh_max_el)
        if (rank != 0) {
            if (!own_err.empty()) {
                if (!send_frame(links[0], OP_ERROR, own_err.data(), own_err.size(), dl)) {
                    return false;
                }
                std::string hub_msg;
                int rc = recv_allreduce_hdr(links[0], nb, dl, hub_msg);
                if (rc < 0) return false;
                if (rc > 0) return fail("hub returned a sum after leaf sent ERROR");
                return overflow_fail(own_err);
            }
            if (!send_frame(links[0], OP_ALLREDUCE, in, nb, dl)) {
                return false;
            }
            std::string hub_msg;
            int rc = recv_allreduce_hdr(links[0], nb, dl, hub_msg);
            if (rc < 0) return false;
            if (rc == 0) {
                const std::string from = "allreduce aborted by hub: " + hub_msg;
                return hub_msg.rfind("F16 overflow/non-finite in allreduce", 0) == 0 ? overflow_fail(from) : fail(from);
            }
            if (!recv_exact(links[0].fd, out, nb, dl)) {
                return false;
            }
            st.allreduce_count++;
            st.allreduce_us_total += (uint64_t) (now_us() - t0);
            return true;
        }
        // Hub (rank 0): collect leaves, sum into RAM buffer `mesh_half`, send to leaves, write to `out`.
        std::vector<char> pend;
        std::string       abort_msg = own_err;
        int               bad_leaf  = -1;
        if (!hub_collect_headers(nb, pend, abort_msg, bad_leaf, dl)) {
            return false;
        }
        std::vector<std::vector<uint8_t>> leaf_bufs((size_t) n);
        for (int r = 1; r < n; ++r) {
            if (!pend[(size_t) r]) continue;
            uint8_t * dst_r = nullptr;
            if (r < 3) {
                mesh_stage[r].resize(nb);
                dst_r = mesh_stage[r].data();
            } else {
                leaf_bufs[(size_t) r].resize(nb);
                dst_r = leaf_bufs[(size_t) r].data();
            }
            if (!recv_exact(links[r].fd, dst_r, nb, dl)) {
                return false;
            }
        }
        bool sum_ok = abort_msg.empty();
        if (sum_ok) {
            mesh_half.resize(n_el);
            if (n == 2) {
                sum_ok = tp_reduce::f16_sum2_to_f16(in, (const uint16_t *) mesh_stage[1].data(), mesh_half.data(), n_el);
            } else if (n == 3) {
                sum_ok = tp_reduce::f16_sum3_to_f16(in, (const uint16_t *) mesh_stage[1].data(), (const uint16_t *) mesh_stage[2].data(), mesh_half.data(), n_el);
            } else {
                mesh_res.resize(n_el);
                tp_reduce::f16_to_f32(rpool(), in, mesh_res.data(), n_el);
                for (int r = 1; r < n; ++r) {
                    const uint16_t * pr = (const uint16_t *) (r < 3 ? mesh_stage[r].data() : leaf_bufs[(size_t) r].data());
                    tp_reduce::f16_acc(mesh_res.data(), pr, n_el);
                }
                tp_reduce::f32_to_f16(rpool(), mesh_res.data(), mesh_half.data(), n_el);
                sum_ok = tp_reduce::first_nonfinite_half(rpool(), mesh_half.data(), n_el) < 0;
            }
            if (!sum_ok) {
                abort_msg = overflow_msg("sum over all ranks", 0, 0, INFINITY);
            }
        }
        if (!abort_msg.empty()) {
            for (int r = 1; r < n; ++r) {
                if (!send_frame(links[r], OP_ERROR, abort_msg.data(), abort_msg.size(), dl)) {
                    return false;
                }
            }
            const std::string why = bad_leaf >= 0 ? "allreduce aborted by rank " + std::to_string(bad_leaf) + ": " + abort_msg : abort_msg;
            return abort_msg.rfind("F16 overflow/non-finite in allreduce", 0) == 0 ? overflow_fail(why) : fail(why);
        }
        for (int r = 1; r < n; ++r) {
            if (!send_frame(links[r], OP_ALLREDUCE, mesh_half.data(), nb, dl)) {
                return false;
            }
        }
        memcpy(out, mesh_half.data(), nb);
        st.allreduce_count++;
        st.allreduce_us_total += (uint64_t) (now_us() - t0);
        return true;
    }

    bool allgather32(const float * local, size_t n_local, float * out, size_t cap, size_t * n_total) {
        int64_t dl = deadline();
        if (rank != 0) {
            return send_frame(links[0], OP_ALLGATHER, local, n_local * 4, dl);
        }
        size_t off = 0;
        if (n_local > cap) {
            return fail("allgather output too small");
        }
        memcpy(out, local, n_local * 4);
        off = n_local;
        for (int r = 1; r < n; r++) {
            uint32_t len = 0;
            if (!recv_hdr(links[r], OP_ALLGATHER, &len, dl)) {
                return false;
            }
            if (len % 4) {
                return fail("allgather payload not a float multiple");
            }
            size_t ne = len / 4;
            if (off + ne > cap) {
                return fail("allgather output too small");
            }
            if (ne && !recv_exact(links[r].fd, out + off, len, dl)) {
                return false;
            }
            off += ne;
        }
        if (n_total) {
            *n_total = off;
        }
        return true;
    }

    bool allreduce(float * data, size_t n_el) {
        if (broken) {
            return false;
        }
        if (use_mesh(n_el)) {
            return mesh_allreduce(data, n_el, wire32 ? mx_kind::F32 : mx_kind::F16);
        }
        if (wire32) {
            return allreduce32(data, n_el);
        }
        if (n_el == 0 || n == 1) {
            if (n == 1 && n_el) {
                // single rank: still apply the half rounding for consistency
                half_buf.resize(n_el);
                tp_reduce::f32_to_f16(rpool(), data, half_buf.data(), n_el);
                int64_t bi = tp_reduce::first_nonfinite_half(rpool(), half_buf.data(), n_el);
                if (bi >= 0) {
                    return overflow_fail(overflow_msg("local partial", rank, bi, data[bi]));
                }
                tp_reduce::f16_to_f32(rpool(), half_buf.data(), data, n_el);
            }
            return true;
        }
        int64_t t0 = now_us();
        int64_t dl = deadline();
        size_t  nb = n_el * sizeof(uint16_t);
        half_buf.resize(n_el);
        if (rank == 0) {
            half_in.resize(std::min(n_el, AR_CHUNK));
            std::string abort_msg;
            int64_t     own_bad = first_unrepresentable_f32(rpool(), data, n_el);
            if (own_bad >= 0) {
                abort_msg = overflow_msg("hub partial", 0, own_bad, data[own_bad]);
            }
            int bad_leaf = -1;
            // acc (in `data`) = own F32 + each leaf's half-decoded partial, fixed rank order
            if (!hub_collect(data, n_el, [](size_t k) { return k * sizeof(uint16_t); }, (uint8_t *) half_in.data(), abort_msg, bad_leaf, dl,
                             [&](float * acc, const uint8_t * c, size_t len) { tp_reduce::f16_acc(acc, (const uint16_t *) c, len); })) {
                return false;
            }
            if (abort_msg.empty()) {
                tp_reduce::f32_to_f16(rpool(), data, half_buf.data(), n_el);
                int64_t sb = tp_reduce::first_nonfinite_half(rpool(), half_buf.data(), n_el);
                if (sb >= 0) {
                    abort_msg = overflow_msg("sum over all ranks", 0, sb, data[sb]);
                }
            }
            if (!abort_msg.empty()) {
                for (int r = 1; r < n; r++) {
                    if (r != bad_leaf) {
                        send_error(links[r], abort_msg, dl);
                    }
                }
                return overflow_fail(abort_msg);
            }
            if (!send_frame_all_leaves(OP_ALLREDUCE, half_buf.data(), nb, dl)) {
                return false;
            }
            // rank 0 adopts exactly what the leaves will decode
            tp_reduce::f16_to_f32(rpool(), half_buf.data(), data, n_el);
        } else {
            tp_reduce::f32_to_f16(rpool(), data, half_buf.data(), n_el);
            int64_t bi = tp_reduce::first_nonfinite_half(rpool(), half_buf.data(), n_el);
            if (bi >= 0) {
                std::string m = overflow_msg("leaf partial", rank, bi, data[bi]);
                send_error(links[0], m, dl);
                return overflow_fail(m);
            }
            if (!send_frame(links[0], OP_ALLREDUCE, half_buf.data(), nb, dl)) {
                return false;
            }
            half_in.resize(n_el);
            std::string remote;
            int         rc = recv_allreduce(links[0], half_in.data(), nb, dl, remote);
            if (rc < 0) {
                return false;
            }
            if (rc == 0) {
                return hub_abort_fail(remote);
            }
            tp_reduce::f16_to_f32(rpool(), half_in.data(), data, n_el);
        }
        st.allreduce_count++;
        st.allreduce_us_total += (uint64_t) (now_us() - t0);
        return true;
    }

    // 8-bit prefill wire (leaf -> hub only): each leaf sends its partial as int8 values + one F16 scale per 32 elements; the hub
    // accumulates own (F32, exact) + leaf1 + leaf2 (dequantised) in F32 in that fixed order, rounds the sum to F16 and sends the F16
    // sum back, which every rank (the hub included) adopts. The quantisation error is the only difference to the F16 wire.
    bool allreduce_q8(float * data, size_t n_el) {
        if (broken) {
            return false;
        }
        if (n_el == 0 || n == 1) {
            return allreduce(data, n_el); // nothing to put on a wire
        }
        if (use_mesh(n_el)) {
            return mesh_allreduce(data, n_el, mx_kind::Q8);
        }
        int64_t t0 = now_us();
        int64_t dl = deadline();
        const size_t nb_q  = tp_reduce::q8_bytes(n_el);
        const size_t nb_h  = n_el * sizeof(uint16_t);
        auto q8_bytes_of = [](size_t k) { return tp_reduce::q8_bytes(k); };
        if (rank == 0) {
            half_buf.resize(n_el);
            q8_in.resize(tp_reduce::q8_bytes(std::min(n_el, AR_CHUNK)));
            std::string abort_msg;
            int64_t     own_bad = first_unrepresentable_f32(rpool(), data, n_el);
            if (own_bad >= 0) {
                abort_msg = overflow_msg("hub partial", 0, own_bad, data[own_bad]);
            }
            int bad_leaf = -1;
            if (!hub_collect(data, n_el, q8_bytes_of, q8_in.data(), abort_msg, bad_leaf, dl,
                             [&](float * acc, const uint8_t * c, size_t len) { tp_reduce::q8_acc(acc, c, len); })) {
                return false;
            }
            if (abort_msg.empty()) {
                tp_reduce::f32_to_f16(rpool(), data, half_buf.data(), n_el);
                int64_t sb = tp_reduce::first_nonfinite_half(rpool(), half_buf.data(), n_el);
                if (sb >= 0) {
                    abort_msg = overflow_msg("sum over all ranks", 0, sb, data[sb]);
                }
            }
            if (!abort_msg.empty()) {
                for (int r = 1; r < n; r++) {
                    if (r != bad_leaf) {
                        send_error(links[r], abort_msg, dl);
                    }
                }
                return overflow_fail(abort_msg);
            }
            if (!send_frame_all_leaves(OP_ALLREDUCE, half_buf.data(), nb_h, dl)) {
                return false;
            }
            tp_reduce::f16_to_f32(rpool(), half_buf.data(), data, n_el);
        } else {
            q8_out.resize(nb_q);
            const bool ok = tp_reduce::q8_quantize(rpool(), data, q8_out.data(), n_el);
            if (!ok) {
                // a non-finite value, or a block whose largest value / 127 does not fit an F16 scale
                // q8_quantize fails only for those two causes. The first non-finite element is named if there is one; otherwise some block's
                // |x| / 127 overflows the F16 scale (|x| >= ~8.3e6), and the first element outside the F16 range (|x| >= 65520, the same
                // test the F16 wire reports) is named: always a real out-of-range value, at or before the one that overflowed the scale
                int64_t bi = tp_reduce::first_nonfinite_f32(rpool(), data, n_el);
                if (bi < 0) {
                    bi = tp_reduce::first_unrepresentable_f32(rpool(), data, n_el);
                }
                std::string m = overflow_msg("leaf partial", rank, bi >= 0 ? bi : 0, bi >= 0 ? data[bi] : 0.0f);
                send_error(links[0], m, dl);
                return overflow_fail(m);
            }
            if (!send_frame(links[0], OP_ALLREDUCE, q8_out.data(), nb_q, dl)) {
                return false;
            }
            half_in.resize(n_el);
            std::string remote;
            // the hub's reply is the F16 sum: its length differs from the q8 request, so receive it as an F16 frame
            const int rc = recv_allreduce_hdr(links[0], nb_h, dl, remote);
            if (rc < 0) {
                return false;
            }
            if (rc == 0) {
                return hub_abort_fail(remote);
            }
            if (!recv_exact(links[0].fd, half_in.data(), nb_h, dl)) {
                return false;
            }
            tp_reduce::f16_to_f32(rpool(), half_in.data(), data, n_el);
        }
        st.allreduce_count++;
        st.allreduce_us_total += (uint64_t) (now_us() - t0);
        return true;
    }

    bool allgather(const float * local, size_t n_local, float * out, size_t cap, size_t * n_total) {
        if (broken) {
            return false;
        }
        if (wire32) {
            return allgather32(local, n_local, out, cap, n_total);
        }
        int64_t dl = deadline();
        half_buf.resize(n_local);
        tp_reduce::f32_to_f16(rpool(), local, half_buf.data(), n_local);
        if (rank != 0) {
            return send_frame(links[0], OP_ALLGATHER, half_buf.data(), n_local * 2, dl);
        }
        size_t off = 0;
        auto   put_own = [&]() {
            if (off + n_local > cap) {
                return fail("allgather output too small");
            }
            tp_reduce::f16_to_f32(rpool(), half_buf.data(), out + off, n_local);
            off += n_local;
            return true;
        };
        if (!put_own()) {
            return false;
        }
        for (int r = 1; r < n; r++) {
            uint32_t len = 0;
            if (!recv_hdr(links[r], OP_ALLGATHER, &len, dl)) {
                return false;
            }
            if (len % 2) {
                return fail("allgather payload not a half multiple");
            }
            size_t ne = len / 2;
            if (off + ne > cap) {
                return fail("allgather output too small");
            }
            half_in.resize(ne);
            if (ne && !recv_exact(links[r].fd, half_in.data(), len, dl)) {
                return false;
            }
            tp_reduce::f16_to_f32(rpool(), half_in.data(), out + off, ne);
            off += ne;
        }
        if (n_total) {
            *n_total = off;
        }
        return true;
    }

    bool bcast(void * buf, size_t bytes) {
        if (broken) {
            return false;
        }
        int64_t dl = deadline();
        if (rdma.ctrl_active) {
            if (!rdma.bcast_from_0(buf, bytes, dl, &aborted)) {
                return fail("RDMA broadcast failed: " + rdma.err);
            }
            if (rank == 0) {
                st.bytes_sent += bytes * (size_t) (n - 1);
            }
            return true;
        }
        if (rank == 0) {
            for (int r = 1; r < n; r++) {
                if (!send_frame(links[r], OP_BROADCAST, buf, bytes, dl)) {
                    return false;
                }
            }
            return true;
        }
        return recv_frame_exact(links[0], OP_BROADCAST, buf, bytes, dl);
    }
};

std::unique_ptr<tp_comm> tp_comm::create(const tp_config & cfg) {
    std::unique_ptr<tp_comm> c(new tp_comm());
    c->p.reset(new impl());
    impl & p = *c->p;
    p.rank   = cfg.rank;
    p.n      = cfg.n_ranks;
    p.shares = cfg.shares;
    p.wire32 = cfg.wire_f32;
    p.wireq8 = cfg.wire_q8;
    p.mesh_on = cfg.mesh;
    p.p2p_on  = cfg.p2p_mesh && cfg.n_ranks > 2;
    p.tune   = { cfg.keepalive_idle_s, cfg.keepalive_intvl_s, cfg.keepalive_cnt, cfg.user_timeout_ms };
    int lfd  = cfg.rank == 0 ? cfg.listen_fd : -1;
    auto bail = [&](const char * why) {
        fprintf(stderr, "[tp rank %d] create failed: %s\n", cfg.rank, why);
        if (lfd >= 0) {
            close(lfd);
        }
        return std::unique_ptr<tp_comm>();
    };
    if (cfg.n_ranks < 1 || cfg.rank < 0 || cfg.rank >= cfg.n_ranks) {
        return bail("invalid rank/n_ranks");
    }
    if (!cfg.shares.empty() && cfg.shares.size() != (size_t) cfg.n_ranks) {
        return bail("shares.size() != n_ranks");
    }
    int mfd = cfg.rank == 1 ? cfg.mesh_listen_fd : -1; // rank 1's pre-bound leaf-link socket; owned here
    if (cfg.mesh && cfg.n_ranks > 3) {
        if (mfd >= 0) {
            close(mfd);
        }
        return bail("mesh all-reduce supports 2 or 3 ranks");
    }
    // a 3-rank mesh needs the leaf<->leaf link; with 2 ranks the hub link carries both directions
    const bool mesh_link = cfg.mesh && cfg.n_ranks == 3;
    const bool p2p_link  = p.p2p_on;
    int        pfd       = (cfg.rank >= 1 && cfg.rank < cfg.n_ranks - 1) ? cfg.p2p_listen_fd : -1;   // a leaf with leaves above it
    if (cfg.p2p_mesh && cfg.n_ranks > 8) {
        if (pfd >= 0) {
            close(pfd);
        }
        return bail("p2p mesh supports 2 to 8 ranks");
    }
    if (p2p_link && cfg.rank >= 1 && cfg.rank < cfg.n_ranks - 1 && pfd < 0) {
        std::string host, port;
        if ((size_t) cfg.rank >= cfg.p2p_addrs.size() || !impl::split_host_port(cfg.p2p_addrs[cfg.rank], host, port)) {
            return bail("p2p mesh: p2p_addrs[rank] (the address this leaf accepts on) is required and must be host:port");
        }
        char *     end = nullptr;
        const long pn  = strtol(port.c_str(), &end, 10);
        if (!end || *end || pn < 1 || pn > 65535) {
            return bail("p2p mesh: bad port in the leaf address");
        }
        pfd = tp_listen_host(host, (uint16_t) pn, nullptr);
        if (pfd < 0) {
            return bail("p2p mesh: cannot listen on the leaf address (is it this host's address?)");
        }
    }
    if (mesh_link && cfg.rank == 1 && mfd < 0) {
        if (cfg.mesh_addrs.size() < 2 || cfg.mesh_addrs[1].empty()) {
            return bail("mesh: mesh_addrs[1] (the address rank 1 accepts the leaf link on) is required");
        }
        std::string host, port;
        if (!impl::split_host_port(cfg.mesh_addrs[1], host, port)) {
            return bail("mesh: bad leaf link address (want host:port)");
        }
        char *     end = nullptr;
        const long pn  = strtol(port.c_str(), &end, 10);
        if (!end || *end || pn < 1 || pn > 65535) {
            return bail("mesh: bad port in the leaf link address (want host:port, port 1..65535)");
        }
        mfd = tp_listen_host(host, (uint16_t) pn, nullptr);
        if (mfd < 0) {
            return bail("mesh: cannot listen on the leaf link address (is it this host's address?)");
        }
    }
    bool ok;
    if (cfg.n_ranks == 1) {
        ok = true;
        p.links.assign(1, impl::link{});
    } else if (cfg.rank == 0) {
        if (lfd < 0) {
            lfd = tp_listen(cfg.listen_port, nullptr);
            if (lfd < 0) {
                return bail("cannot listen on requested port");
            }
        }
        ok = p.hub_setup(cfg, lfd);
        if (ok && (mesh_link || p2p_link)) {
            ok = p.hub_wait_mesh_ready(cfg);
        }
    } else {
        ok = p.leaf_setup(cfg);
        if (ok && (mesh_link || p2p_link)) {
            // soft: a failure here must reach the hub as a reason before the hub link is torn down
            p.soft = true;
            const bool up = p2p_link ? p.p2p_link_setup(cfg, pfd) : p.mesh_link_setup(cfg, mfd);
            p.soft = false;
            const std::string why = up ? std::string() : p.err;
            p.mesh_report_ready(up, why, now_us() + 2000000);
            if (!up) {
                fprintf(stderr, "[tp rank %d] FAILED: %s\n", cfg.rank, why.c_str());
                p.close_all();
            }
            ok = up;
        }
    }
    if (lfd >= 0) {
        close(lfd);
    }
    if (mfd >= 0) {
        close(mfd);
    }
    if (pfd >= 0) {
        close(pfd);
    }
    if (!ok) {
        return nullptr;
    }
    // Optional USB4 / RoCE RDMA mesh setup (LLAMA_TP_RDMA=1) using the live TCP mesh for QP metadata exchange
    if (p.mesh_on && p.n >= 2 && p.n <= 3 && getenv("LLAMA_TP_RDMA") && getenv("LLAMA_TP_RDMA")[0] == '1') {
        auto exchange_wire = [&](int pr, const void * tx, void * rx, size_t nbytes) -> bool {
            impl::link * l = p.peer_link(pr);
            if (!l || l->fd < 0) return false;
            const int64_t dl = now_us() + 10000000;
            auto do_send = [&]() { return p.send_frame(*l, OP_P2P, tx, nbytes, dl); };
            auto do_recv = [&]() {
                std::string got;
                if (!p.recv_var(*l, OP_P2P, got, dl) || got.size() != nbytes) return false;
                memcpy(rx, got.data(), nbytes);
                return true;
            };
            return (p.rank < pr) ? (do_send() && do_recv()) : (do_recv() && do_send());
        };
        if (!p.rdma.init(p.rank, p.n, exchange_wire)) {
            fprintf(stderr, "[tp rank %d] LLAMA_TP_RDMA=1 fallback to TCP mesh: %s\n",
                    p.rank, p.rdma.err.c_str());
        }
    }
    return c;
}

tp_comm::~tp_comm() = default;

int tp_comm::rank() const { return p->rank; }
int tp_comm::n_ranks() const { return p->n; }

bool tp_comm::allreduce_sum_f16(float * data, size_t n) { return p->allreduce(data, n); }
bool tp_comm::allreduce_sum_f16_raw(const uint16_t * in, uint16_t * out, size_t n) { return p->allreduce_f16_raw(in, out, n); }
uint16_t * tp_comm::rdma_tx_buf(size_t n) const { return p->rdma.next_tx_buf(n * sizeof(uint16_t)); }
// "bulk" is the wire the group agreed on in the handshake (every rank has the same wireq8): with --tp-wire q8 / q8f32 the leaves send int8
// blocks (error <= amax/254 per element, hub sum in F32), otherwise it is the F16 wire exactly like allreduce_sum_f16. Callers that need
// the F16 numerics unconditionally (decode-sized payloads) use allreduce_sum_f16.
bool tp_comm::allreduce_sum_bulk(float * data, size_t n) { return p->wireq8 ? p->allreduce_q8(data, n) : p->allreduce(data, n); }

bool tp_comm::allgather_f16(const float * local, size_t n_local, float * out_full) {
    size_t cap = p->rank == 0 ? n_local * (size_t) p->n : 0;
    size_t total = 0;
    if (!p->allgather(local, n_local, out_full, cap, &total)) {
        return false;
    }
    if (p->rank == 0 && total != cap) {
        return p->fail("allgather slices have unequal sizes (use the variable-size overload)");
    }
    return true;
}

bool tp_comm::allgather_f16(const float * local, size_t n_local, float * out_full, size_t out_capacity,
                            size_t * n_total) {
    return p->allgather(local, n_local, out_full, out_capacity, n_total);
}

bool tp_comm::broadcast(void * buf, size_t bytes) { return p->bcast(buf, bytes); }

void tp_comm::abort(const char * reason) {
    // idempotent and thread-safe: shuts every socket down so peers see EOF at once (instead of waiting for the comm timeout)
    // and a local thread blocked in recv wakes with an error. The fds are closed by the owner thread (or the destructor).
    p->abort_async(reason ? reason : "unspecified");
}
bool tp_comm::wire_f32() const { return p->wire32; }
bool tp_comm::wire_q8() const { return p->wireq8; }
bool tp_comm::mesh() const { return p->mesh_on; }
bool tp_comm::p2p_mesh() const { return p->p2p_on; }

bool tp_comm::send_to(int r, const void * buf, size_t bytes) {
    if (p->broken || p->aborted.load()) {
        return false;
    }
    if (p->rdma.ctrl_active && (p->rank == 0 || r == 0)) {
        if (!p->rdma.ctrl_send(r, buf, bytes, p->deadline(), &p->aborted)) {
            return p->fail("RDMA send_to failed: " + p->rdma.err);
        }
        p->st.bytes_sent += bytes;
        return true;
    }
    impl::link * l = p->link_for(r);
    if (!l) {
        return p->fail("send_to: rank " + std::to_string(r) + " is not directly connected (star topology)");
    }
    return p->send_frame(*l, OP_P2P, buf, bytes, p->deadline());
}

bool tp_comm::recv_from(int r, void * buf, size_t bytes) {
    return recv_from(r, buf, bytes, 0);
}

bool tp_comm::recv_from(int r, void * buf, size_t bytes, int timeout_ms) {
    if (p->broken || p->aborted.load()) {
        return false;
    }
    const int64_t dl = timeout_ms > 0 ? now_us() + (int64_t) timeout_ms * 1000 : p->deadline();
    if (p->rdma.ctrl_active && (p->rank == 0 || r == 0)) {
        if (!p->rdma.ctrl_recv(r, buf, bytes, dl, &p->aborted)) {
            return p->fail("RDMA recv_from failed: " + p->rdma.err);
        }
        return true;
    }
    impl::link * l = p->link_for(r);
    if (!l) {
        return p->fail("recv_from: rank " + std::to_string(r) + " is not directly connected (star topology)");
    }
    return p->recv_frame_exact(*l, OP_P2P, buf, bytes, dl);
}

bool tp_comm::socket_options_for_test(int peer_rank, int * keepalive, int * idle, int * intvl, int * cnt, int * uto) const {
    const impl::link * l = p->link_for(peer_rank);
    if (!l || l->fd < 0) {
        return false;
    }
#ifdef __linux__
    socklen_t n = sizeof(int);
    return getsockopt(l->fd, SOL_SOCKET, SO_KEEPALIVE, keepalive, &n) == 0 && getsockopt(l->fd, IPPROTO_TCP, TCP_KEEPIDLE, idle, &n) == 0 &&
           getsockopt(l->fd, IPPROTO_TCP, TCP_KEEPINTVL, intvl, &n) == 0 && getsockopt(l->fd, IPPROTO_TCP, TCP_KEEPCNT, cnt, &n) == 0 &&
           getsockopt(l->fd, IPPROTO_TCP, TCP_USER_TIMEOUT, uto, &n) == 0;
#else
    (void) keepalive; (void) idle; (void) intvl; (void) cnt; (void) uto;
    return false;
#endif
}

bool tp_comm::poll_readable(int peer_rank, int timeout_ms) {
    if (p->broken || p->aborted.load()) {
        return true; // let the caller's next receive report the failure
    }
    if (p->rdma.ctrl_active && (p->rank == 0 || peer_rank == 0)) {
        return p->rdma.ctrl_poll_readable(peer_rank, timeout_ms, &p->aborted);
    }
    impl::link * l = p->link_for(peer_rank);
    if (!l || l->fd < 0) {
        return false;
    }
    pollfd pf{l->fd, POLLIN, 0};
    return poll(&pf, 1, timeout_ms) > 0 && (pf.revents & (POLLIN | POLLHUP | POLLERR)) != 0;
}

void tp_comm::set_timeout_ms(int ms) { p->timeout_ms = ms; }
void tp_comm::set_spin_us(int us) { p->spin_us = us; }
void tp_comm::set_nonfinite_passthrough(bool on) { p->nonfinite_ok = on; }
bool tp_comm::nonfinite_passthrough() const { return p->nonfinite_ok; }
tp_stats tp_comm::stats() const { return p->st; }
void tp_comm::reset_links_for_test() {
    std::lock_guard<std::mutex> lk(p->fd_mu);
    for (auto & l : p->links) {
        if (l.fd >= 0) {
            linger lg{1, 0};
            setsockopt(l.fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
        }
    }
    p->broken = true;
    for (auto & l : p->links) {
        if (l.fd >= 0) {
            close(l.fd);
            l.fd = -1;
        }
    }
}

const std::string & tp_comm::last_failure_context() const {
    return p->fail_ctx;
}

const std::string & tp_comm::last_error() const {
    static const std::string none;
    if (!p->err.empty()) {
        return p->err;
    }
    return p->aborted.load() ? p->abort_msg : none; // abort_msg is written once, before aborted is set
}
bool tp_comm::ok() const { return !p->broken && !p->aborted.load(); }
bool tp_comm::overflow_failed() const { return p->overflow_failed && !p->broken && !p->aborted.load(); }
void tp_comm::clear_overflow() {
    if (!p->broken && !p->aborted.load()) {
        p->overflow_failed = false;
        p->err.clear();
    }
}
const std::vector<double> & tp_comm::shares() const { return p->shares; }

// ---- bulk tensor streaming ---------------------------------------------------------------------------------
// A tensor travels as one OP_TENSOR header frame (name + total size) followed by OP_TENSOR_DATA chunks of at
// most TENSOR_CHUNK bytes. Every chunk gets its own deadline, so a multi-GB tensor never trips the per-message
// timeout as long as the link keeps moving. The receiver reads each chunk straight into the caller's buffer.

namespace {
constexpr size_t TENSOR_CHUNK    = 8u << 20;
constexpr size_t TENSOR_NAME_MAX = 4096;

// CRC32C (Castagnoli), incremental: crc = crc32c(crc, data, n) starting from 0. SSE4.2 when present (checked at
// run time), table fallback otherwise.
uint32_t crc32c_sw(uint32_t crc, const uint8_t * p, size_t n) {
    static uint32_t tab[256];
    static bool     init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) {
                c = (c & 1) ? (c >> 1) ^ 0x82F63B78u : c >> 1;
            }
            tab[i] = c;
        }
        init = true;
    }
    crc = ~crc;
    while (n--) {
        crc = tab[(crc ^ *p++) & 0xff] ^ (crc >> 8);
    }
    return ~crc;
}

#if defined(__x86_64__)
// ---- 3-way interleaved hardware CRC32C (the method of Mark Adler's crc32c.c) ----------------------------------
// The crc32 instruction has 3-cycle latency and 1/cycle throughput, so one serial stream wastes 2/3 of it. Three
// independent streams over three equal blocks are merged with "shift by N zero bytes" operators (GF(2) matrices
// expanded to byte tables). N must be a power of two here (8192 and 256 bytes).
constexpr uint32_t CRC_POLY  = 0x82F63B78u;
constexpr size_t   CRC_LONG  = 8192;
constexpr size_t   CRC_SHORT = 256;

uint32_t gf2_times(const uint32_t * mat, uint32_t vec) {
    uint32_t sum = 0;
    while (vec) {
        if (vec & 1) {
            sum ^= *mat;
        }
        vec >>= 1;
        mat++;
    }
    return sum;
}

void gf2_square(uint32_t * sq, const uint32_t * mat) {
    for (int n = 0; n < 32; n++) {
        sq[n] = gf2_times(mat, mat[n]);
    }
}

// even = operator that advances a raw crc register past `len` zero bytes (len a power of two)
void crc_zeros_op(uint32_t * even, size_t len) {
    uint32_t odd[32];
    odd[0]       = CRC_POLY;
    uint32_t row = 1;
    for (int n = 1; n < 32; n++) {
        odd[n] = row;
        row <<= 1;
    }
    gf2_square(even, odd); // 2 zero bits
    gf2_square(odd, even); // 4 zero bits
    do {
        gf2_square(even, odd); // 1 byte, then doubled each pass
        len >>= 1;
        if (len == 0) {
            return;
        }
        gf2_square(odd, even);
        len >>= 1;
    } while (len);
    for (int n = 0; n < 32; n++) {
        even[n] = odd[n];
    }
}

struct crc_shift_tables {
    uint32_t lng[4][256];
    uint32_t sht[4][256];
    crc_shift_tables() {
        uint32_t op[32];
        crc_zeros_op(op, CRC_LONG);
        for (int n = 0; n < 256; n++) {
            for (int k = 0; k < 4; k++) {
                lng[k][n] = gf2_times(op, (uint32_t) n << (8 * k));
            }
        }
        crc_zeros_op(op, CRC_SHORT);
        for (int n = 0; n < 256; n++) {
            for (int k = 0; k < 4; k++) {
                sht[k][n] = gf2_times(op, (uint32_t) n << (8 * k));
            }
        }
    }
};

inline uint32_t crc_shift(const uint32_t t[4][256], uint32_t crc) {
    return t[0][crc & 0xff] ^ t[1][(crc >> 8) & 0xff] ^ t[2][(crc >> 16) & 0xff] ^ t[3][crc >> 24];
}

__attribute__((target("sse4.2"))) uint32_t crc32c_hw(uint32_t crc, const uint8_t * p, size_t n) {
    static const crc_shift_tables T;
    uint64_t c = (uint32_t) ~crc;
    while (n >= 3 * CRC_LONG) {
        uint64_t c1 = 0, c2 = 0;
        for (const uint8_t * end = p + CRC_LONG; p < end; p += 8) {
            uint64_t a, b, d;
            memcpy(&a, p, 8);
            memcpy(&b, p + CRC_LONG, 8);
            memcpy(&d, p + 2 * CRC_LONG, 8);
            c  = _mm_crc32_u64(c, a);
            c1 = _mm_crc32_u64(c1, b);
            c2 = _mm_crc32_u64(c2, d);
        }
        c = crc_shift(T.lng, (uint32_t) c) ^ (uint32_t) c1;
        c = crc_shift(T.lng, (uint32_t) c) ^ (uint32_t) c2;
        p += 2 * CRC_LONG;
        n -= 3 * CRC_LONG;
    }
    while (n >= 3 * CRC_SHORT) {
        uint64_t c1 = 0, c2 = 0;
        for (const uint8_t * end = p + CRC_SHORT; p < end; p += 8) {
            uint64_t a, b, d;
            memcpy(&a, p, 8);
            memcpy(&b, p + CRC_SHORT, 8);
            memcpy(&d, p + 2 * CRC_SHORT, 8);
            c  = _mm_crc32_u64(c, a);
            c1 = _mm_crc32_u64(c1, b);
            c2 = _mm_crc32_u64(c2, d);
        }
        c = crc_shift(T.sht, (uint32_t) c) ^ (uint32_t) c1;
        c = crc_shift(T.sht, (uint32_t) c) ^ (uint32_t) c2;
        p += 2 * CRC_SHORT;
        n -= 3 * CRC_SHORT;
    }
    while (n >= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        c = _mm_crc32_u64(c, v);
        p += 8;
        n -= 8;
    }
    uint32_t c32 = (uint32_t) c;
    while (n--) {
        c32 = _mm_crc32_u8(c32, *p++);
    }
    return ~c32;
}
#endif

bool have_crc_hw() {
#if defined(__x86_64__)
    static const bool hw = __builtin_cpu_supports("sse4.2");
    return hw;
#else
    return false;
#endif
}

uint32_t crc32c(uint32_t crc, const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
#if defined(__x86_64__)
    if (have_crc_hw()) {
        return crc32c_hw(crc, p, n);
    }
#endif
    return crc32c_sw(crc, p, n);
}
} // namespace

bool tp_comm::stream_tensor(int r, const std::string & name, size_t bytes, const tp_producer_fn & produce) {
    if (p->broken) {
        return false;
    }
    impl::link * l = p->link_for(r);
    if (!l) {
        return p->fail("stream_tensor: rank " + std::to_string(r) + " is not directly connected (star topology)");
    }
    if (name.empty() || name.size() > TENSOR_NAME_MAX) {
        return p->fail("stream_tensor: bad tensor name length " + std::to_string(name.size()));
    }
    std::string hdr;
    impl::put_u32(hdr, (uint32_t) name.size());
    hdr += name;
    const uint64_t total = bytes;
    hdr.append((const char *) &total, 8);
    if (!p->send_frame(*l, OP_TENSOR, hdr.data(), hdr.size(), p->deadline())) {
        return false;
    }
    size_t   sent = 0;
    uint32_t crc  = 0;
    uint64_t flip = p->corrupt_at; // test hook, one tensor only
    p->corrupt_at = UINT64_MAX;
    std::vector<uint8_t> bad;
    tp_emit_fn emit = [&](const void * data, size_t n) -> bool {
        const char * q = (const char *) data;
        while (n > 0) {
            size_t c = std::min(n, TENSOR_CHUNK);
            if (sent + c > bytes) {
                return p->fail("stream_tensor '" + name + "': producer emitted more than the declared " + std::to_string(bytes) + " bytes");
            }
            crc = crc32c(crc, q, c); // over the original bytes
            const char * wire = q;
            if (flip != UINT64_MAX && flip >= sent && flip < sent + c) {
                bad.assign((const uint8_t *) q, (const uint8_t *) q + c);
                bad[flip - sent] ^= 0x01;
                wire = (const char *) bad.data();
            }
            if (!p->send_frame(*l, OP_TENSOR_DATA, wire, c, p->deadline())) {
                return false;
            }
            q += c;
            n -= c;
            sent += c;
        }
        return true;
    };
    if (bytes > 0) {
        if (!produce(emit)) {
            return p->fail("stream_tensor '" + name + "': producer failed after " + std::to_string(sent) + " of " + std::to_string(bytes) + " bytes");
        }
        if (p->broken) {
            return false;
        }
    }
    if (sent != bytes) {
        return p->fail("stream_tensor '" + name + "': producer emitted " + std::to_string(sent) + " of " + std::to_string(bytes) + " bytes");
    }
    return p->send_frame(*l, OP_TENSOR_CRC, &crc, sizeof(crc), p->deadline());
}

void tp_comm::inject_stream_corruption_for_test(uint64_t offset) { p->corrupt_at = offset; }

bool tp_comm::stream_tensor(int r, const std::string & name, const void * data, size_t bytes) {
    return stream_tensor(r, name, bytes, [&](const tp_emit_fn & emit) { return emit(data, bytes); });
}

bool tp_comm::stream_end(int r) {
    if (p->broken) {
        return false;
    }
    impl::link * l = p->link_for(r);
    if (!l) {
        return p->fail("stream_end: rank " + std::to_string(r) + " is not directly connected (star topology)");
    }
    std::string hdr;
    impl::put_u32(hdr, 0);
    const uint64_t zero = 0;
    hdr.append((const char *) &zero, 8);
    return p->send_frame(*l, OP_TENSOR, hdr.data(), hdr.size(), p->deadline());
}

bool tp_comm::recv_tensor(std::string * name, size_t * bytes, const std::function<void *(const std::string &, size_t)> & alloc,
                          int src_rank, int idle_timeout_ms) {
    if (p->broken) {
        return false;
    }
    impl::link * l = p->link_for(src_rank);
    if (!l) {
        return p->fail("recv_tensor: rank " + std::to_string(src_rank) + " is not directly connected (star topology)");
    }
    uint32_t len = 0;
    // the next tensor may be far off (the sender reads shards from a cold disk): generous idle deadline
    if (!p->recv_hdr(*l, OP_TENSOR, &len, now_us() + (int64_t) idle_timeout_ms * 1000)) {
        return false;
    }
    if (len < 12 || len > 12 + TENSOR_NAME_MAX) {
        return p->fail("recv_tensor: bad header length " + std::to_string(len));
    }
    std::string h(len, '\0');
    if (!p->recv_exact(l->fd, &h[0], len, p->deadline())) {
        return false;
    }
    uint32_t nl = 0;
    uint64_t total = 0;
    memcpy(&nl, h.data(), 4);
    if ((size_t) nl + 12 != len) {
        return p->fail("recv_tensor: malformed header");
    }
    memcpy(&total, h.data() + 4 + nl, 8);
    name->assign(h.data() + 4, nl);
    *bytes = (size_t) total;
    if (nl == 0) {
        return true; // end of stream
    }
    void * dst = alloc(*name, (size_t) total);
    if (!dst && total > 0) {
        return p->fail("recv_tensor: no destination buffer for '" + *name + "' (" + std::to_string(total) + " bytes)");
    }
    // from here on the sender is mid-tensor: every chunk has the tight per-chunk deadline (set_timeout_ms)
    size_t   got = 0;
    uint32_t crc = 0;
    auto broken_at = [&]() {
        p->err = "recv_tensor '" + *name + "': stream broke after " + std::to_string(got) + " of " + std::to_string(total) +
                 " bytes: " + p->err;
        return false;
    };
    while (got < total) {
        uint32_t cl = 0;
        if (!p->recv_hdr(*l, OP_TENSOR_DATA, &cl, p->deadline())) {
            return broken_at();
        }
        if (cl == 0 || cl > TENSOR_CHUNK || cl > total - got) {
            p->fail("bad chunk length " + std::to_string(cl));
            return broken_at();
        }
        if (!p->recv_exact(l->fd, (char *) dst + got, cl, p->deadline())) {
            return broken_at();
        }
        crc = crc32c(crc, (const char *) dst + got, cl);
        got += cl;
    }
    uint32_t want = 0;
    if (!p->recv_frame_exact(*l, OP_TENSOR_CRC, &want, sizeof(want), p->deadline())) {
        return broken_at();
    }
    if (want != crc) {
        char b[160];
        snprintf(b, sizeof(b), "checksum mismatch (computed %08x, sender %08x); the bytes were corrupted in transit", crc, want);
        p->fail(b);
        return broken_at();
    }
    return true;
}

uint32_t tp_crc32c(uint32_t crc, const void * data, size_t n) { return crc32c(crc, data, n); }
uint32_t tp_crc32c_reference(uint32_t crc, const void * data, size_t n) { return crc32c_sw(crc, (const uint8_t *) data, n); }

bool tp_mesh_apply_env(tp_config & cfg, std::string * why) {
    const char * m = getenv("LLAMA_TP_MESH");
    if (!m || !*m || std::string(m) == "0") {
        return true;
    }
    auto bad = [&](const std::string & m_) {
        if (why) {
            *why = m_;
        }
        return false;
    };
    if (std::string(m) != "1") {
        return bad(std::string("LLAMA_TP_MESH must be 0 or 1 (got '") + m + "')");
    }
    cfg.mesh = true;
    cfg.mesh_addrs.assign((size_t) std::max(cfg.n_ranks, 1), std::string());
    const char * peers = getenv("LLAMA_TP_MESH_PEERS");
    if (peers && *peers) {
        std::string       all(peers);
        size_t            pos = 0;
        while (pos <= all.size()) {
            size_t comma = all.find(',', pos);
            if (comma == std::string::npos) {
                comma = all.size();
            }
            const std::string item = all.substr(pos, comma - pos);
            pos                    = comma + 1;
            if (item.empty()) {
                continue;
            }
            const size_t eq = item.find('=');
            if (eq == std::string::npos || eq == 0) {
                return bad("LLAMA_TP_MESH_PEERS entry '" + item + "' is not RANK=HOST:PORT");
            }
            const int r = atoi(item.substr(0, eq).c_str());
            if (r < 0 || r >= cfg.n_ranks) {
                return bad("LLAMA_TP_MESH_PEERS: rank " + std::to_string(r) + " is outside 0.." + std::to_string(cfg.n_ranks - 1));
            }
            const std::string addr  = item.substr(eq + 1);
            const size_t      colon = addr.rfind(':');
            char *            pend  = nullptr;
            const long        pn    = colon == std::string::npos || colon + 1 >= addr.size() ? -1 : strtol(addr.c_str() + colon + 1, &pend, 10);
            if (colon == std::string::npos || colon == 0 || pn < 1 || pn > 65535 || !pend || *pend) {
                return bad("LLAMA_TP_MESH_PEERS entry '" + item + "': the address must be HOST:PORT with a port of 1..65535");
            }
            cfg.mesh_addrs[(size_t) r] = addr;
        }
    }
    if (cfg.n_ranks == 3 && cfg.mesh_addrs[1].empty()) {
        return bad("LLAMA_TP_MESH=1 with 3 ranks needs LLAMA_TP_MESH_PEERS=1=HOST:PORT (the address rank 1 accepts the leaf link on)");
    }
    return true;
}

bool tp_p2p_apply_env(tp_config & cfg, std::string * why) {
    const char * m = getenv("LLAMA_TP_P2P");
    if (!m || !*m || std::string(m) == "0") {
        return true;
    }
    auto bad = [&](const std::string & m_) {
        if (why) {
            *why = m_;
        }
        return false;
    };
    if (std::string(m) != "1") {
        return bad(std::string("LLAMA_TP_P2P must be 0 or 1 (got '") + m + "')");
    }
    if (cfg.n_ranks > 8) {
        return bad("LLAMA_TP_P2P supports 2 to 8 ranks");
    }
    std::vector<std::string> addrs((size_t) std::max(cfg.n_ranks, 1), std::string());
    const char * peers = getenv("LLAMA_TP_P2P_PEERS");
    if (peers && *peers) {
        const std::string all(peers);
        size_t            pos = 0;
        while (pos <= all.size()) {
            size_t comma = all.find(',', pos);
            if (comma == std::string::npos) {
                comma = all.size();
            }
            const std::string item = all.substr(pos, comma - pos);
            pos                    = comma + 1;
            if (item.empty()) {
                continue;
            }
            const size_t eq = item.find('=');
            if (eq == std::string::npos || eq == 0) {
                return bad("LLAMA_TP_P2P_PEERS entry '" + item + "' is not RANK=HOST:PORT");
            }
            const int r = atoi(item.substr(0, eq).c_str());
            if (r < 1 || r >= cfg.n_ranks) {
                return bad("LLAMA_TP_P2P_PEERS: rank " + std::to_string(r) + " is outside 1.." + std::to_string(cfg.n_ranks - 1));
            }
            const std::string addr  = item.substr(eq + 1);
            const size_t      colon = addr.rfind(':');
            char *            pend  = nullptr;
            const long        pn    = colon == std::string::npos || colon + 1 >= addr.size() ? -1 : strtol(addr.c_str() + colon + 1, &pend, 10);
            if (colon == std::string::npos || colon == 0 || pn < 1 || pn > 65535 || !pend || *pend) {
                return bad("LLAMA_TP_P2P_PEERS entry '" + item + "': the address must be HOST:PORT with a port of 1..65535");
            }
            addrs[(size_t) r] = addr;
        }
    }
    for (int r = 1; r < cfg.n_ranks - 1; ++r) {
        if (addrs[(size_t) r].empty()) {
            return bad("LLAMA_TP_P2P=1 needs LLAMA_TP_P2P_PEERS to name an address for rank " + std::to_string(r));
        }
    }
    cfg.p2p_mesh  = cfg.n_ranks > 2;
    cfg.p2p_addrs = addrs;
    return true;
}

#endif // _WIN32
