#pragma once

// Expert-parallel (EP) training of MoE layers, native ggml-opt path. Design: docs/expert-parallel-training.md.
//
// Every EP rank owns a slice of the routed experts of every MoE layer and trains on its own tokens (data parallel for the dense part). A token's
// (token, slot) pairs are sent to the rank that owns the selected expert (mode A2A: all-to-all, mode GATHER: all-gather + all-reduce), run there on the
// local expert shard and come back. All collectives are GGML_OP_CUSTOM nodes that run on the CPU backend and use the tensor-parallel communicator
// (llama-tp.h) READ-ONLY through its public point to point / broadcast / all-reduce calls.
//
// Threading and errors follow llama-tp-ops.h: the CPU backend calls a custom op from every compute thread, only thread 0 works. A failed collective
// aborts the communicator (peers see EOF at once), sets ep_state::failed and leaves zeros; the optimizer hook refuses the step afterwards.

#include "ggml.h"
#include "ggml-opt.h"
#include "llama-collective.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

class tp_comm;
struct tp_tensor_shape;
struct tp_shard;

// ---- partition ---------------------------------------------------------------------------------------------------

struct ep_layout {
    int64_t n_expert    = 0;
    int     n_ranks     = 1;
    int     rank        = 0;
    bool    interleaved = false; // false: contiguous ranges, the first (E mod N) ranks hold one more

    // "" when usable, else why not (E < N, a rank with no expert, bad rank)
    std::string validate() const;
    int64_t     count(int r) const;            // experts owned by rank r
    int64_t     n_local() const { return count(rank); }
    int         owner(int64_t e) const;        // global expert -> rank
    int64_t     local(int64_t e) const;        // global expert -> index inside its owner's shard
    int64_t     global(int r, int64_t i) const; // (rank, local index) -> global expert
};

// Cuts the experts of `r` out of a full expert tensor stored as `n_expert` consecutive blobs of `bytes_per_expert` bytes (ggml [k, m, E]: the expert is the slowest dim).
// `full` -> the bytes of rank r's shard, local order (ascending global id).
std::vector<uint8_t> ep_shard_bytes(const void * full, size_t bytes_per_expert, const ep_layout & lay, int r);
// Inverse: every rank's shard in rank order -> the full tensor bytes.
std::vector<uint8_t> ep_unshard_bytes(const std::vector<std::vector<uint8_t>> & shards, size_t bytes_per_expert, const ep_layout & lay);

// What a caller passes to the model loader (llama_model_params::ep points at one). The loader cuts the routed expert stacks of this rank and replicates every other tensor.
struct ep_model_config {
    int  rank        = 0;
    int  n_ranks     = 1;
    bool interleaved = false;
    bool map_ple     = true;   // qwen4exp: map the frozen PLE table from the file instead of reading it (see tp_shard_context::map_frozen)
};

// The shard plan of the loader under EP: `blk.N.ffn_{gate,up,down}_exps.weight` -> this rank's experts on dim 2, everything else NONE.
tp_shard ep_plan_shard(const std::string & name, const tp_tensor_shape & full, int rank, int n_ranks, bool interleaved);

// ---- the all-to-all primitive ----------------------------------------------------------------------------------------

// All-to-all with a different byte count per destination. `send` holds the payloads concatenated by destination rank (`send_bytes[d]` bytes for d = 0..N-1). On
// success `recv` holds the payloads concatenated by SOURCE rank and `recv_bytes[s]` the size of each. `matrix` (optional) receives the N x N byte matrix (row = source).
// The order inside every inbox depends only on (source rank, the sender's order): deterministic. All ranks must call it together. False on any transport failure (the
// comm is then broken, see tp_comm).
bool ep_all_to_all_v(tp_comm & c, const void * send, const std::vector<int64_t> & send_bytes, std::vector<uint8_t> & recv, std::vector<int64_t> & recv_bytes,
                     std::vector<int64_t> * matrix = nullptr);

// The same exchange over the NCCL provider (W13 M6): the byte matrix is exchanged on the star `c` (N x N int64, tiny), then `g.all_to_all_v` moves the payloads between the ranks' DEVICE buffers with
// ncclSend / ncclRecv. `send` holds the payloads packed by destination, `recv` (capacity recv_capacity bytes) receives them packed by source; `recv_bytes[s]` is filled. False when the inbox does not
// fit, on a star failure or an operation failure (the group is then broken). The star must not be in use by the group while this runs (it is not: the group only uses it at create()).
bool ep_all_to_all_v_group(tp_comm & c, collective_group & g, const void * send, const std::vector<int64_t> & send_bytes, void * recv, size_t recv_capacity, std::vector<int64_t> & recv_bytes,
                           std::vector<int64_t> * matrix = nullptr);

// How many all-to-all exchanges ran over direct links (2 ranks, or 3 ranks with the leaf<->leaf mesh link) and how many were relayed through rank 0 (process-wide counters, for tests and stats).
void ep_a2a_path_counts(int64_t * direct, int64_t * relayed);
// Total wall time (microseconds, summed over every rank of this process, every exchange of either primitive) spent inside the all-to-all: divide by the ranks and the step time for the communication share.
int64_t ep_a2a_time_us();

// Rank 0 collects the shards of an expert-local tensor in global order. Every rank passes its shard; rank 0 gets the full tensor bytes, the others an empty vector.
bool ep_gather_shards(tp_comm & c, const ep_layout & lay, const void * shard, size_t bytes_per_expert, std::vector<uint8_t> * full_on_rank0);

// ---- state ---------------------------------------------------------------------------------------------------------------

enum ep_mode : int { EP_MODE_A2A = 0, EP_MODE_GATHER = 1 };

// test hooks: a mutant breaks one step on purpose (the tests must then fail, see tests/test-ep-moe.cpp). 0 = off, the production value.
enum ep_mutant : int {
    EP_MUTANT_NONE            = 0,
    EP_MUTANT_WRONG_REMAP     = 1, // local expert index off by one
    EP_MUTANT_NO_BACKWARD_A2A = 2, // the backward exchanges are skipped (zero gradient comes back)
    EP_MUTANT_NO_GRAD_REDUCE  = 3, // replicated gradients are not all-reduced
    EP_MUTANT_WRONG_WEIGHTS   = 4, // the routing weights multiplied into the combined rows are scaled by 1/2
    EP_MUTANT_NO_GRAD_SCALE   = 5, // expert-local gradients are not divided by the world size
    EP_MUTANT_WRONG_SORT_INV  = 6, // compact dispatch: the inverse of the expert sort is wrong on the way back (the rows of two neighbouring slots swap)
    EP_MUTANT_BLOCK_OFF_BY_ONE = 7, // compact dispatch: the padded extent of an expert is computed with (B - 1) instead of B, so a full block spills into the next expert's rows
};

struct ep_site {
    struct ep_state * st    = nullptr;
    int               layer = 0;
    // plan of the last dispatch (a2a); the backward ops of the same step reuse it
    int64_t              D = 0, T = 0, K = 0, cap = 0;
    std::vector<int32_t> send_pair;             // pair index (t*K + k) in send order: by destination rank, then pair index
    std::vector<int64_t> send_cnt, recv_cnt;    // rows per destination / per source
    std::vector<int32_t> recv_gid;              // global expert id of every received row
    int64_t              n_recv = 0;
    uint64_t             calls  = 0;
    // sort-and-compact dispatch (ep_state::block_rows > 0): received row j sits at recv_slot[j] of the [D, cap] buffer; the rows of one local expert are contiguous and every expert's extent is a
    // multiple of the block size; n_pad = rows the expert kernels process (live + block padding), the rest of the buffer is skipped
    std::vector<int32_t> recv_slot;
    std::vector<int32_t> slot_expert;           // local expert id of every slot < n_pad (padding slots carry their block's expert)
    int64_t              n_pad = 0;
    bool                 skip_tail = false;     // the expert weights are host tensors: slots >= n_pad carry id -1 and the CPU MUL_MAT_ID skips them (see ep_moe_ffn)
};

struct ep_state {
    ep_layout  layout;
    ep_mode    mode = EP_MODE_A2A;
    tp_comm *  comm = nullptr;      // the EP group: rank == layout.rank, n_ranks == layout.n_ranks (null only for 1 rank)
    tp_comm *  dp_comm = nullptr;   // the DP replicas of this shard (same ep index); null when there is no data parallelism
    int        dp_world = 1;        // replicas
    int64_t    cap_rows = 0;        // a2a receive capacity in rows per rank; 0 = the worst case N*T*K (nothing can overflow)
    // a2a expert dispatch layout. block_rows > 0 (default 8, env LLAMA_EP_BLOCK_ROWS): sort-and-compact, the received rows are sorted by local expert and every expert's rows are padded
    // to a multiple of block_rows only; 0 = the legacy layout (arrival order, the whole [D, cap] buffer is processed). The buffer keeps its worst-case SHAPE (the graph is static), what
    // shrinks is the rows the expert kernels process (CPU: slots past the last block are skipped). Design doc section 12.5.
    int        block_rows = 8;
    bool       pad_skip   = true;   // env LLAMA_EP_PAD_SKIP=0 turns the skip of the tail slots off (they then run as padding rows of expert 0)
    int        mutant   = EP_MUTANT_NONE;

    std::atomic<bool> failed{false};

    ep_state(const ep_layout & lay, tp_comm * comm_, ep_mode m = EP_MODE_A2A);
    ~ep_state();

    bool active() const { return layout.n_ranks > 1 && comm != nullptr; }
    int  world() const  { return layout.n_ranks * dp_world; }
    ep_site * site(int layer);

    void        fail(const std::string & why);   // first error wins; aborts every communicator so peers fail at once
    std::string error() const;

    // parameters whose gradient is expert-LOCAL (see the design doc, section 5); everything else is treated as replicated
    void add_local_param(ggml_tensor * p) { local_params.push_back(p); }
    std::vector<ggml_tensor *> local_params;
    ggml_opt_context_t         opt = nullptr; // set with ep_attach_optimizer

    // load balance: rows received by every EP rank, summed over the MoE layers, since the last take. Every rank knows every rank's count (the dispatch exchanges them).
    std::vector<int64_t> take_rows_per_rank();
    void                 note_rows(const std::vector<int64_t> & per_rank);
    // statistics
    std::atomic<int64_t> n_a2a{0}, us_comm{0};
    // rows the local expert kernels processed vs rows that carried a real (token, slot) pair, summed over the MoE layers since the last take (this rank only)
    std::atomic<int64_t> rows_live{0}, rows_processed{0};
    void take_pad_stats(int64_t * live, int64_t * processed) { *live = rows_live.exchange(0); *processed = rows_processed.exchange(0); }

private:
    std::map<int, std::unique_ptr<ep_site>> sites;
    std::vector<int64_t> rows_acc;
    mutable std::mutex   mu;
    std::string          err;
};

// ---- graph builders ----------------------------------------------------------------------------------------------------------

struct ep_moe_args {
    ggml_tensor * u       = nullptr; // [D, T] F32 expert input (normalised hidden state)
    ggml_tensor * ids     = nullptr; // [K, T] I32 global expert ids
    ggml_tensor * weights = nullptr; // [1, K, T] F32 routing weights (already normalised / scaled)
    // routed experts: with EP these are THIS rank's shards [D, FF, E_local] / [FF, D, E_local]; without EP the full tensors
    ggml_tensor * gate = nullptr, * up = nullptr, * down = nullptr;
    int           layer = 0;
    // optional: the projection (default ggml_mul_mat_id), e.g. build_lora_mm_id; the activation (default silu(gate) * up)
    std::function<ggml_tensor *(ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids)> mm_id;
    std::function<ggml_tensor *(ggml_tensor * gate, ggml_tensor * up)>               act;
};

// The routed-expert block: [D, T] = sum over the K slots of weights * expert(u). With `st` null (or inactive) the plain single-process graph. Every rank of the group
// must build the same graph.
ggml_tensor * ep_moe_ffn(ggml_context * ctx, ep_state * st, const ep_moe_args & a);

// the collectives, exposed for the op level tests. `x` [D, T] F32, `ids` [K, T] I32.
ggml_tensor * ep_dispatch(ggml_context * ctx, ep_state * st, ggml_tensor * x, ggml_tensor * ids, int layer);        // -> [D, cap] received rows
ggml_tensor * ep_dispatch_ids(ggml_context * ctx, ep_state * st, ggml_tensor * rows, int layer);                     // -> [1, cap] I32 local expert ids
ggml_tensor * ep_combine(ggml_context * ctx, ep_state * st, ggml_tensor * y, int64_t K, int64_t T, int layer);        // [D, cap] -> [D, K, T]
ggml_tensor * ep_gather(ggml_context * ctx, ep_state * st, ggml_tensor * x, int layer);                              // [.., T] -> [.., N*T]
ggml_tensor * ep_reduce_scatter(ggml_context * ctx, ep_state * st, ggml_tensor * y_all, int layer);                  // [.., N*T] -> [.., T]
int64_t       ep_cap_rows(const ep_state * st, int64_t T, int64_t K);

// ---- optimizer hooks (ggml_opt_dp_fn) -----------------------------------------------------------------------------------------

// Binds the optimizer so local parameters can be mapped to their gradient accumulators.
void ep_attach_optimizer(ep_state * st, ggml_opt_context_t opt);
// Installs both hooks with ggml_opt_set_data_parallel (before the first ggml_opt_alloc; non-static graphs).
void ep_install_optimizer_hooks(ep_state * st, ggml_opt_context_t opt, bool verify_params);
bool ep_reduce_grads(struct ggml_tensor * const * grads, int n, void * ud);   // see the design doc, section 5
bool ep_post_step(struct ggml_tensor * const * params, int n, void * ud);     // replicated parameters must be bit-identical on every rank
// CRC32C of a tensor's bytes
uint32_t ep_tensor_crc(const ggml_tensor * t);
