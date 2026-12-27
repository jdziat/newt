#pragma once

// Tensor-parallel communicator: star topology, rank 0 is the hub.
//
// Wire format: every message is a 16-byte header {magic, op, seq, len} (u32 each,
// little endian) followed by `len` payload bytes. Float collectives carry IEEE
// binary16 (round-to-nearest-even) on the wire; the hub accumulates in F32 and
// returns half-rounded sums, and rank 0 overwrites its own buffer with the same
// half-rounded result, so every rank ends with a bit-identical vector.
//
// Threading: a tp_comm must be used by ONE thread per rank at a time (no
// internal locking). Different ranks' comms are independent and may live in
// different threads of one process (the tests do this). There are no globals and
// no exceptions cross this API.
//
// Failure model: every blocking call has a deadline (set_timeout_ms, default
// 5000) and returns false on timeout, peer close, header mismatch (bad magic /
// wrong op / wrong sequence / wrong length) or I/O error. After the first
// failure the comm is "broken": all sockets are closed (so peers see EOF at
// once) and every later call returns false. last_error() says why.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct tp_config {
    int                      rank        = 0;
    int                      n_ranks     = 1;
    // Leaves: peers[0] is the hub address "host:port". Rank 0 ignores peers.
    std::vector<std::string> peers;
    // Rank 0: TCP port to listen on (0 = ephemeral, only useful with listen_fd).
    uint16_t                 listen_port = 0;
    // Per-rank work shares (carried for the sharding layer, validated only for size).
    std::vector<double>      shares;
    // F32 (true) or F16 (false) payloads in allreduce / allgather. Part of the handshake: all ranks must agree.
    bool                     wire_f32      = true;
    // 8-bit prefill wire (--tp-wire q8): allreduce_sum_bulk sends each leaf's partial as int8 + one F16 scale per 32 elements
    // (34 bytes per 32 values) and the hub returns the F16 sum; every other collective, and allreduce_sum_f16, keep wire_f32.
    // Part of the handshake: all ranks must agree.
    bool                     wire_q8       = false;
    // 2: HELLO carries the wire mode (Task 2); lockstep command layer and bring-up messages (Task 3)
    uint32_t                 proto_version = 2;
    std::string              build_hash;
    // Rank 0: already-bound listening socket (see tp_listen); ownership passes to
    // create(). -1 = bind listen_port here.
    int                      listen_fd = -1;
    // Leaves retry connect for this long; the hub waits this long for all leaves.
    int                      connect_timeout_ms = 30000;
    // Kernel liveness on every link (hub and leaf): SO_KEEPALIVE with these probes, and TCP_USER_TIMEOUT (unacked data for this long
    // kills the connection). A powered-off or unplugged peer is noticed within ~keepalive_idle_s + keepalive_intvl_s * keepalive_cnt
    // (11 s) while idle, and within user_timeout_ms while sending. A peer whose kernel is alive but whose process is stuck is not
    // visible to the kernel: that is the application heartbeat's job (llama-tp-cmd.h).
    int                      keepalive_idle_s   = 5;
    int                      keepalive_intvl_s  = 2;
    int                      keepalive_cnt      = 3;
    int                      user_timeout_ms    = 15000;
    // Task 30: full-mesh all-reduce. Every rank sends its partial to every other rank at once and every rank sums locally in the fixed order
    // (r0 + r1) + r2, so one network transit replaces hub-gather + hub-broadcast. Needs a link between the two leaves: mesh_addrs[r] is the
    // "host:port" rank r accepts the leaf<->leaf connection on (n_ranks == 3: only entry 1 is used: rank 1 listens, rank 2 connects; n_ranks == 2
    // needs no extra link). Part of the handshake: every rank must agree on `mesh`, a mismatch fails create() on the hub and the leaf.
    // The other collectives (allgather, broadcast, point to point, tensor streaming) stay on the star.
    bool                     mesh = false;
    std::vector<std::string> mesh_addrs;
    // Rank 1 in a 3-rank mesh: already-bound listening socket for the leaf<->leaf link (see tp_listen_host); ownership passes to create().
    int                      mesh_listen_fd = -1;
    // W13 M6: point-to-point mesh for N = 2..8 ranks (the expert-parallel all-to-all). Every pair of ranks gets its own link, so no payload is relayed through rank 0.
    // p2p_addrs[r] is the "host:port" leaf r (r >= 1) accepts connections on from the leaves ABOVE it (rank r connects to every leaf s with 1 <= s < r), so the last rank needs
    // none; the hub link carries the traffic with rank 0. Independent of `mesh` (the all-reduce stays on the star or the 3-rank mesh). Part of the handshake. A leaf may pass a
    // pre-bound listening socket in p2p_listen_fd (ownership passes to create()) instead of an address (tests use ephemeral ports).
    bool                     p2p_mesh = false;
    std::vector<std::string> p2p_addrs;
    int                      p2p_listen_fd = -1;
};

// Fills cfg.mesh / cfg.mesh_addrs from LLAMA_TP_MESH ("1" = on) and LLAMA_TP_MESH_PEERS ("1=198.51.100.3:39711": rank = the address that
// rank accepts the leaf<->leaf link on). Identical on every rank. Returns false with *why set on a malformed value or a mesh without the
// address it needs; leaves cfg untouched when LLAMA_TP_MESH is unset or "0".
bool tp_mesh_apply_env(struct tp_config & cfg, std::string * why);

// W13 M6: fills cfg.p2p_mesh / cfg.p2p_addrs from LLAMA_TP_P2P ("1" = on) and LLAMA_TP_P2P_PEERS ("1=10.0.0.2:39711,2=10.0.0.3:39711": rank = the address that leaf
// accepts the links of the leaves above it on; every leaf that has a leaf above it needs one, the last rank none). Identical on every rank. False with *why set on a malformed
// value, a world above 8, or a missing address; cfg untouched when LLAMA_TP_P2P is unset or "0".
bool tp_p2p_apply_env(struct tp_config & cfg, std::string * why);

struct tp_stats {
    uint64_t allreduce_count    = 0;
    uint64_t allreduce_us_total = 0;
    uint64_t bytes_sent         = 0;
    uint64_t bytes_received     = 0;
    // Profiling (always counted, two clock reads per frame header): time blocked waiting for a peer's frame header to arrive.
    uint64_t wait_us_total      = 0;
    // F32 all-reduce, hub only: reduced chunks sent to the leaves while later chunks were still being received (0 for a one-chunk reduce)
    uint64_t pipelined_chunks   = 0;
    // collectives that failed on a non-finite value without breaking the group (Task 24)
    uint64_t overflow_fails     = 0;
    // all-reduces done by the full-mesh path (0 in hub mode)
    uint64_t mesh_allreduces    = 0;
};

// Binds + listens on 0.0.0.0:port (0 = ephemeral). Returns the fd (or -1) and the
// actual port. Lets callers learn an ephemeral port before create() blocks.
int tp_listen(uint16_t port, uint16_t * bound_port);
// Same, bound to one IPv4 address ("" or "0.0.0.0" = any).
int tp_listen_host(const std::string & host, uint16_t port, uint16_t * bound_port);

// CRC32C (Castagnoli), incremental from crc = 0. tp_crc32c uses SSE4.2 when available; the reference is a
// plain table implementation (tests compare the two).
uint32_t tp_crc32c(uint32_t crc, const void * data, size_t n);
uint32_t tp_crc32c_reference(uint32_t crc, const void * data, size_t n);

class tp_comm {
public:
    // Performs connect/accept + HELLO handshake (protocol version, build hash,
    // rank, n_ranks). Returns nullptr on any failure or mismatch (reason on stderr).
    static std::unique_ptr<tp_comm> create(const tp_config & cfg);
    ~tp_comm();
    tp_comm(const tp_comm &) = delete;
    tp_comm & operator=(const tp_comm &) = delete;

    int rank() const;
    int n_ranks() const;

    // In-place sum over all ranks. All ranks must pass the same n. On success every
    // rank holds the identical half-rounded sum.
    bool allreduce_sum_f16(float * data, size_t n);
    // Symmetric pre-converted F16 all-reduce (wire_f32 == false only): reads `n` IEEE binary16 values from `in`
    // and writes the identical F16-rounded sum directly into `out` (which may be write-combined GPU staging memory).
    // In mesh mode, all ranks (including rank 0) send F16 symmetrically over full-duplex links and reduce in 1 SIMD pass.
    bool allreduce_sum_f16_raw(const uint16_t * in, uint16_t * out, size_t n);
    // Optional zero-copy RDMA TX staging buffer for the next allreduce_sum_f16_raw(n) call; nullptr if unavailable.
    uint16_t * rdma_tx_buf(size_t n) const;
    // Same, for the large prefill reductions (the caller decides from the token count, so every rank makes the same choice):
    // with tp_config::wire_q8 the leaves send the 8-bit payload and the hub returns the F16 sum (every rank adopts the
    // F16-rounded sum); without it this is allreduce_sum_f16.
    bool allreduce_sum_bulk(float * data, size_t n);

    // Gather to rank 0 only: out_full = concat(rank0 slice, rank1 slice, ...), each
    // slice half-rounded. 3-argument form: every rank has n_local floats and
    // out_full holds n_local * n_ranks. out_full is ignored (may be null) on leaves.
    bool allgather_f16(const float * local, size_t n_local, float * out_full);
    // Variable-size form: slices may differ per rank; rank 0 fails (without
    // overflowing) if the total exceeds out_capacity and reports the total in *n_total.
    bool allgather_f16(const float * local, size_t n_local, float * out_full,
                       size_t out_capacity, size_t * n_total);

    // Rank 0 sends `bytes` raw bytes to all leaves; leaves must pass the same size.
    bool broadcast(void * buf, size_t bytes);

    // Point to point, star only: rank 0 <-> any leaf. The receiver must pass the
    // exact byte count the sender sent.
    bool send_to(int rank, const void * buf, size_t bytes);
    bool recv_from(int rank, void * buf, size_t bytes);
    // Same with an explicit deadline for THIS receive (a worker waiting for its next command may idle for hours). <= 0: the comm timeout.
    bool recv_from(int rank, void * buf, size_t bytes, int timeout_ms);

    // Bulk tensor streaming, star only: rank 0 -> one leaf (never a collective). A tensor is a name plus
    // `bytes` raw bytes, sent in chunks of at most 8 MiB, each with its own deadline (set_timeout_ms), so
    // multi-GB shards work with the normal short timeout. The pointer form sends `data`; the producer form
    // calls produce(emit) and every emit(ptr, n) is framed as it arrives (no staging copy of the whole
    // tensor); the emitted total must equal `bytes`. stream_end() marks the end of the stream.
    using tp_emit_fn     = std::function<bool(const void *, size_t)>;
    using tp_producer_fn = std::function<bool(const tp_emit_fn &)>;
    bool stream_tensor(int dst_rank, const std::string & name, const void * data, size_t bytes);
    bool stream_tensor(int dst_rank, const std::string & name, size_t bytes, const tp_producer_fn & produce);
    bool stream_end(int dst_rank);
    // Receives one tensor (or the end marker: *name empty, returns true). `alloc(name, bytes)` returns the
    // destination for the body, which is received straight into it. A null return fails the stream.
    // `idle_timeout_ms` bounds the wait for the next tensor header (the sender may be reading from a cold disk);
    // once a tensor has started every chunk must arrive within set_timeout_ms, so a stalled or dead sender
    // mid-tensor fails fast. Every tensor is followed by a CRC32C trailer that the receiver verifies.
    bool recv_tensor(std::string * name, size_t * bytes, const std::function<void *(const std::string &, size_t)> & alloc,
                     int src_rank = 0, int idle_timeout_ms = 120000);
    // TEST ONLY: flip one bit of byte `offset` of the next streamed tensor on the wire (the CRC is computed over
    // the original bytes, so the receiver must reject it). Disarms itself after one tensor.
    void inject_stream_corruption_for_test(uint64_t offset);

    // Wire format of allreduce_sum_f16 / allgather_f16 (the names are historical): tp_config::wire_f32, default TRUE
    // (ruling R9: no half rounding, logits match the single process at F32 noise; F16 halves the bytes but costs ~1e-3
    // logit error). Fixed at create(): the HELLO carries it and the hub rejects a leaf with a different mode.
    bool wire_f32() const;
    bool wire_q8() const;
    // true when the all-reduce runs the full mesh (tp_config::mesh)
    bool mesh() const;
    // true when every pair of ranks has a direct link (tp_config::p2p_mesh)
    bool p2p_mesh() const;

    // Thread-safe and idempotent: may be called from any thread while another thread sits in a collective / recv on this comm
    // (the thread wakes with an error; there is no close-under-poll race: the sockets are shut down, the owner closes them).
    // Marks the comm broken and shuts every socket down NOW. Call when this rank fails outside a collective (user
    // abort, allocation failure, a compute error): peers blocked in a collective see EOF and fail within milliseconds
    // instead of waiting for the comm timeout. After this the TP group is unusable: every rank must shut down.
    void abort(const char * reason);

    // Waits up to timeout_ms for the link to `peer_rank` to become readable (data, EOF or error) WITHOUT consuming anything and without
    // breaking the comm on a timeout. Used to wait for several peers at once. False = nothing yet (or a bad rank).
    bool poll_readable(int peer_rank, int timeout_ms);
    // TEST ONLY: socket options of the link to `peer_rank` (SO_KEEPALIVE, TCP_KEEPIDLE/INTVL/CNT, TCP_USER_TIMEOUT)
    bool socket_options_for_test(int peer_rank, int * keepalive, int * idle, int * intvl, int * cnt, int * user_timeout_ms) const;

    void set_timeout_ms(int ms);
    // Time to busy-poll an empty socket before falling back to poll(2) sleeps.
    void set_spin_us(int us);
    // Task 25B: true = the F32-wire all-reduce sums non-finite values like any other (every rank still gets the identical, element-wise sum) instead of failing the
    // collective. A multi-sequence context sets it on every rank: a NaN / inf in one sequence's rows stays in those rows (the graph is row-wise outside each
    // sequence's own attention), the caller aborts that sequence and the others continue. The F16 / Q8 wires cannot carry such values and still fail.
    void set_nonfinite_passthrough(bool on);
    bool nonfinite_passthrough() const;

    tp_stats           stats() const;
    const std::string & last_error() const;
    // test hook: close every link with SO_LINGER 0, so the peers see an RST (a killed process with unread data) instead of an EOF
    void reset_links_for_test();
    // P7d: one line about the first failure: reason class, collective index, per-link frame sequence and socket state (empty while ok)
    const std::string & last_failure_context() const;
    bool               ok() const;
    // Task 24: true when the last failed collective was a non-finite / out-of-range value (the F16 / F32 reduce check). Every rank returned false for that
    // collective, the links are intact and the communicator is still usable (ok() stays true): the caller fails the request, not the group.
    // clear_overflow() forgets the failure (the next decode starts clean). Any other failure still breaks the group.
    bool               overflow_failed() const;
    void               clear_overflow();
    const std::vector<double> & shares() const;

private:
    tp_comm() = default;
    struct impl;
    std::unique_ptr<impl> p;
};
