#pragma once

// Collective interface (plan P2a): all-reduce (sum), reduce-scatter (sum), all-gather and broadcast over F32 buffers, behind one capability-driven
// group object, with a request lifecycle (enqueue, wait with a deadline, abort, generation, sequence).
//
// Providers (selected per group, see coll_topology):
//   star  - the existing tp_comm star through rank 0 (llama-tp.h). Behaviour is the one the data-parallel and ZeRO code have always had: the hub
//           sums in rank order, so every rank gets the bit-identical sum. It stays the NUMERICAL REFERENCE for every other provider.
//   mesh  - the existing 3-rank full-mesh all-reduce of tp_comm (tp_config::mesh); the other operations are star operations.
//   ring  - chunked TCP ring: reduce-scatter + all-gather (all-reduce = both), all-gather, reduce-scatter. Built on its own sockets
//           (llama-collective-tcp.cpp); rank addresses and the capability mask are exchanged over the star during create().
//   tree  - binary tree reduce + broadcast for small payloads; same sockets.
//   nccl  - P2c (llama-collective-nccl.h; real backend only with -DLLAMA_NCCL=ON), runtime option, default off: device buffers, one communicator per
//           rank. Selecting it when NCCL cannot initialise on any rank is an error on every rank unless TCP fallback is requested explicitly.
//
// Numerics. Every provider hands every rank the SAME bits (a result is reduced once and then copied). Providers differ from the star only in the ORDER of the
// float additions (ring: chunk c is summed in the order c+1, c+2, ..., c; tree: own, left child, right child), so a sum differs from the star by rounding;
// for data that sums exactly (small integers) all providers are bit-identical to the star. All-gather and broadcast are pure copies: bit-identical always.
//
// Threading. A group owns ONE progress thread that executes the requests in enqueue order (the plan's "dedicated progress owner"); the group is the only user
// of the tp_comm it was built on while requests are in flight. enqueue/wait/abort are safe to call from any thread. Every rank must enqueue the same
// operations in the same order; a rank that does not (different operation, count, bounds, sequence or generation) makes the operation fail on ALL ranks
// within the operation timeout, never a hang.
//
// Failure. The first failure breaks the group (every socket is shut down so peers see it at once); every later request fails. A bounded abort: abort() from
// any thread wakes the progress thread and fails the in-flight and queued requests.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class tp_comm;
struct ggml_tensor;

enum class coll_op : uint32_t {
    all_reduce     = 1,   // in place: buf[0..n) = sum over ranks
    reduce_scatter = 2,   // in: n floats on every rank; out: this rank's slice of the sum (slice r = [bounds[r], bounds[r+1]) )
    all_gather     = 3,   // buf[0..n): every rank holds its own slice [bounds[r], bounds[r+1]) valid; afterwards every rank holds all n
    broadcast      = 4,   // buf (bytes) from `root` to every rank
    all_to_all_v   = 5,   // W13 M6, NCCL provider only: rank s sends send_bytes[d] bytes to each d (packed by destination) and receives recv_bytes[s] from each s (packed by source)
};

enum class coll_topology : uint32_t {
    automatic = 0,        // choose per operation from the measured policy table (coll_policy_choose)
    star      = 1,
    mesh      = 2,
    ring      = 3,
    tree      = 4,
    nccl      = 5,        // stub: P2c
};

const char * coll_topology_name(coll_topology t);
bool         coll_topology_parse(const std::string & s, coll_topology * out);   // "auto|star|mesh|ring|tree|nccl"
const char * coll_op_name(coll_op op);

enum class coll_status : int {
    pending  = 0,
    done     = 1,
    failed   = 2,
    aborted  = 3,
    timeout  = 4,         // wait() deadline passed; the request is still in flight (call abort() to fail it)
};

// What a group can do; fixed at create() and identical on every rank (negotiated in the handshake).
struct coll_caps {
    bool     star         = true;
    bool     mesh         = false;
    bool     ring         = false;
    bool     tree         = false;
    bool     nccl         = false;
    bool     async        = true;     // enqueue returns before the operation ran (the progress thread executes it)
    bool     device_buffers = false;  // buffers may be device pointers (NCCL only); TCP providers take host pointers
    bool     abort        = true;
    int      max_world    = 64;
};

struct coll_config {
    int                  rank      = 0;
    int                  world     = 1;
    coll_topology        topology  = coll_topology::automatic;   // forced topology, or automatic
    uint32_t             generation = 0;                          // fences stale ranks: a rank with another generation is refused at create() and on every message
    int                  op_timeout_ms = 600000;                  // bound on one operation (the progress thread never waits longer)
    int                  connect_timeout_ms = 30000;
    size_t               segment_floats = 1u << 20;               // ring/tree move data in segments of at most this many floats (bounds the receive buffer)
    std::string          advertise_host = "127.0.0.1";            // address other ranks use to reach this rank's collective socket
    std::vector<std::string> advertise_by_rank;                   // optional: [p] = the address rank p uses to reach this rank (point-to-point links such as the Strix USB4 ring); empty entry = advertise_host. At most 8 ranks
    std::string          listen_host;                             // "" = any
    bool                 allow_tcp_fallback = false;              // topology nccl: fall back to TCP when NCCL cannot initialise (explicit request only; must be equal on every rank)
    int                  cuda_device = -1;                        // topology nccl: this rank's device; < 0 = the calling thread's current device
};

// Opaque request handle (shared; keep it as long as you wait on it).
struct coll_request;
using coll_request_ptr = std::shared_ptr<coll_request>;

class collective_group {
public:
    virtual ~collective_group() = default;

    virtual int                rank() const = 0;
    virtual int                world() const = 0;
    virtual const coll_caps &  caps() const = 0;
    virtual uint32_t           generation() const = 0;
    virtual uint64_t           sequence() const = 0;                 // number of requests enqueued so far (the next request gets this sequence number)
    virtual const std::string & last_error() const = 0;
    virtual bool               ok() const = 0;

    // ---- request lifecycle -------------------------------------------------------------------------------------------------
    // Buffers must stay valid until the request is done/failed/aborted. `bounds` has world+1 non-decreasing offsets with bounds[0] == 0 and
    // bounds[world] == n (a zero-length slice is legal); it is copied. topology: coll_topology::automatic = policy choice.
    virtual coll_request_ptr enqueue_all_reduce(float * buf, size_t n, coll_topology topo = coll_topology::automatic) = 0;
    virtual coll_request_ptr enqueue_reduce_scatter(const float * in, size_t n, const int64_t * bounds, float * out, coll_topology topo = coll_topology::automatic) = 0;
    virtual coll_request_ptr enqueue_all_gather(float * buf, size_t n, const int64_t * bounds, coll_topology topo = coll_topology::automatic) = 0;
    virtual coll_request_ptr enqueue_broadcast(void * buf, size_t bytes, int root, coll_topology topo = coll_topology::automatic) = 0;
    // All-to-all with a byte count per peer (the expert-parallel dispatch / combine). `send` holds the payloads packed by destination rank (send_bytes[d] for d = 0..world-1), `recv` receives them
    // packed by SOURCE rank (recv_bytes[s]); both arrays have `world` entries (copied). Rank a's send_bytes[b] must equal rank b's recv_bytes[a] (the caller exchanged the byte matrix first, see
    // ep_all_to_all_v_group in llama-ep.h); a mismatch fails the group within the operation timeout. NCCL provider only (ncclSend / ncclRecv in one group); the TCP providers refuse it
    // (on TCP the expert-parallel code uses ep_all_to_all_v over tp_comm).
    virtual coll_request_ptr enqueue_all_to_all_v(const void * send, const int64_t * send_bytes, void * recv, const int64_t * recv_bytes, coll_topology topo = coll_topology::automatic) = 0;

    // Waits until the request left `pending` or timeout_ms passed (< 0: no limit, 0: poll). On a timeout returns coll_status::timeout and the
    // request stays in flight. The reason of a failure is in error(req).
    virtual coll_status wait(const coll_request_ptr & req, int timeout_ms) = 0;
    virtual coll_status status(const coll_request_ptr & req) const = 0;
    virtual std::string error(const coll_request_ptr & req) const = 0;
    virtual coll_topology used_topology(const coll_request_ptr & req) const = 0;   // what the policy chose for this request

    // Fails every queued and in-flight request, shuts the links down; thread-safe and idempotent. The group is unusable afterwards.
    virtual void abort(const char * reason) = 0;

    // ---- synchronous convenience (enqueue + wait with the operation timeout) ---------------------------------------------------
    bool all_reduce(float * buf, size_t n, coll_topology topo = coll_topology::automatic);
    bool reduce_scatter(const float * in, size_t n, const int64_t * bounds, float * out, coll_topology topo = coll_topology::automatic);
    bool all_gather(float * buf, size_t n, const int64_t * bounds, coll_topology topo = coll_topology::automatic);
    bool broadcast(void * buf, size_t bytes, int root, coll_topology topo = coll_topology::automatic);
    bool all_to_all_v(const void * send, const int64_t * send_bytes, void * recv, const int64_t * recv_bytes, coll_topology topo = coll_topology::automatic);

    // counters (host copies of payload, bytes on the wire) for the acceptance checks
    struct counters {
        uint64_t requests = 0, bytes_sent = 0, bytes_received = 0, host_copies = 0;
        uint64_t by_topology[8] = {0};
    };
    virtual counters stats() const = 0;
};

// Creates a group on top of an established star communicator (rank 0 = hub). `star` must outlive the group and must not be used by anyone else while
// requests are in flight. Topologies ring/tree need `world >= 2` and open their own sockets: addresses are exchanged over the star and every rank's
// capability mask and policy are compared (a mismatch fails create() on every rank). Returns nullptr and fills *why on failure.
std::unique_ptr<collective_group> collective_create(tp_comm * star, const coll_config & cfg, std::string * why);

// ---- policy ---------------------------------------------------------------------------------------------------------------------
// The default topology per operation, world and payload. Derived from the measurement matrix (docs/multi-gpu-training.md, "Collective topology policy"):
// topology {star, mesh, ring, tree} x world {2, 3, 4} x payload {4 KB, 1 MB, 64 MB, 512 MB} x link. The table is data (coll_policy_table), not a heuristic in
// code: `LLAMA_COLL_POLICY` (a file of "op world min_bytes topology" lines) replaces it for an experiment, LLAMA_COLL_TOPOLOGY forces one topology.
struct coll_policy_row { coll_op op; int world; uint64_t min_bytes; coll_topology topo; };
coll_topology coll_policy_choose(coll_op op, int world, uint64_t bytes, const coll_caps & caps);
// Replaces the table (tests, experiments). Rows are matched by op and world; for a payload the row with the largest min_bytes <= bytes wins.
void coll_policy_set(const std::vector<coll_policy_row> & rows);
void coll_policy_reset();
std::vector<coll_policy_row> coll_policy_get();

// ---- NCCL provider interface (P2c stub) ---------------------------------------------------------------------------------------------
// The NCCL provider is a runtime option, default OFF. Only the interface exists here: selecting topology nccl without a provider built in is an error
// ("NCCL requested but not available") unless allow_tcp_fallback was requested explicitly, in which case the group falls back to the TCP policy and says so
// in last_error() as a note. P2c (src/llama-collective-nccl.cpp) registers a factory through coll_nccl_register().
struct coll_nccl_factory {
    const char * name;
    // true when the library and a device are usable (no side effects)
    bool (*available)(std::string * why);
    // Builds the provider for this group; `star` is for the unique-id exchange (broadcast of ncclUniqueId over the existing star).
    std::unique_ptr<collective_group> (*create)(tp_comm * star, const coll_config & cfg, std::string * why);
};
void coll_nccl_register(const coll_nccl_factory * f);   // nullptr unregisters (tests)
bool coll_nccl_available(std::string * why);

// ---- adapters for the ZeRO / DP transports (signatures of ggml_opt_zero_comm and ggml_opt_dp_fn; ud = collective_group *) -----------------------------
// These let src/llama-dp.cpp (owned by the checkpoint work package until it merges) switch transport with a one-line hook instead of edits.
bool coll_zero_reduce_scatter(const float * in, int64_t g0, int64_t n, const int64_t * bounds, float * out, void * ud);   // MEAN over the ranks
bool coll_zero_all_gather(float * buf, int64_t g0, int64_t n, const int64_t * bounds, void * ud);
bool coll_zero_all_sum(double * v, int n, void * ud);
// ggml_opt_dp_fn (plain data parallelism): MEAN of the F32 gradients over the ranks, in place, in buckets of at most 16M floats. ud = collective_group *.
// The post-step hook (parameter sync) is NOT here: it stays llama_dp_post_step, which needs the llama_dp, so a caller that needs both wraps
// one of them (ggml_opt_zero_comm and ggml_opt_set_data_parallel carry a single ud).
bool coll_dp_reduce_grads(struct ggml_tensor * const * grads, int n, void * ud);
