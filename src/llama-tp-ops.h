#pragma once

// Tensor-parallel graph ops for glm-dsa: GGML_OP_CUSTOM nodes that run a tp_comm collective on the CPU backend.
//
// The graph of every rank is IDENTICAL: the same nodes in the same order, only the weights differ (each rank holds a
// shard, see llama-tp-shard.h). The collectives sit at fixed sites:
//   embed      rank 0 looks the tokens up, the [n_embd, n_tokens] block is broadcast (workers hold no token_embd)
//   attn       all-reduce of the attention output projection partial (row-parallel o_proj), once per layer
//   ffn        all-reduce of the MLP / MoE partial (down projections, routed + shared summed first), once per layer
//   logits     vocab-sliced logits all-gathered to rank 0 (workers' result is zeros, never read)
// The router, indexer, mHC and low-rank projections are replicated and run identically everywhere.
//
// Userdata lifetime: graphs are cached and REUSED across tokens, so a callback's userdata must outlive every graph. It
// points at a tp_site, a slot inside the tp_graph_state, which is owned by the model (one per rank/process) and
// never moves. Nothing per-token is captured: n_tokens is read from dst->ne when the op runs.
//
// Threading: the CPU backend calls a custom op from EVERY compute thread (n_tasks only limits how many threads the graph
// uses, not who runs the callback). Each callback therefore returns at once unless ith == 0, and the other threads wait
// at the per-node barrier of the thread pool.
//
// A failed decode on ANY rank makes the TP group unusable: llama_decode marks the rank's comm broken and closes its
// sockets (tp_comm::abort) so the peers' pending collective fails at once; every rank must then shut down (Task 3 turns this
// into a process exit). There is no reset path.
//
// Errors: a custom op cannot return a status. A failed collective (peer drop, deadline, F16 overflow, desync) sets
// tp_graph_state::failed and the node leaves zeros / a copy of its input. The context installs an abort callback that
// polls the flag after every node, so graph compute returns GGML_STATUS_ABORTED and llama_decode returns 2 (the
// same path as a user abort); the failed comm is broken, so every later collective fails immediately: nothing hangs.

#include "ggml.h"
#include "llama-tp.h"
#include "llama-tp-shard.h" // tp_q4x_geom
#include "ggml-vulkan.h" // ggml_vk_tp_site_hdr (header only: the Vulkan backend is reached through its proc addresses)

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

enum tp_site_kind : int {
    TP_SITE_EMBED         = 0,
    TP_SITE_ATTN          = 1, // all-reduce after the attention output projection
    TP_SITE_FFN           = 2, // all-reduce after the dense MLP / MoE block
    TP_SITE_LOGITS        = 3, // all-gather of the vocab slices
    TP_SITE_CHECK_HIDDEN  = 4, // LLAMA_TP_CHECK: hash of the layer's output stream
    TP_SITE_CHECK_ROUTER  = 5, // ... router top-k ids
    TP_SITE_CHECK_INDEXER = 6, // ... indexer top-k ids
    TP_SITE_ATTN_H2       = 7, // split-ubatch prefill: the second half-batch's attention reduction (staging slot 1)
    TP_SITE_FFN_H2        = 8, // ... and its FFN reduction
    // training (tensor-parallel backward, see "training" below); these are never claimed by the GPU all-reduce bridge
    TP_SITE_TRAIN_ENTER   = 9,  // tp_enter: identity forward, all-reduce of the gradient backward (layer = the call site index)
    TP_SITE_TRAIN_LOGITS  = 10, // tp_logits_all: the full logits on every rank
    TP_SITE_TRAIN_GRAD    = 11, // tp_grad_sum / tp_scalar_sum: optimizer-graph reductions
    TP_SITE_ENGRAM        = 12, // deepseek4 v41: all-reduce of row-sharded Engram embedding lookup
    TP_SITE_KINDS         = 13,
};
static constexpr int TP_MAX_LAYERS = 512;
// Reductions over more tokens than this are prefill ones: they may use the 8-bit wire (--tp-wire q8) and, in the graph builders,
// the split-ubatch overlap. Decode and speculative verify (<= 16 tokens) keep the base wire. The choice comes from the token count
// alone, so every rank makes it identically.
static constexpr int64_t TP_DECODE_MAX_TOKENS = 16;

struct tp_graph_state;
class tp_async_reducer;

// Split-ubatch prefill (LLAMA_TP_SPLIT_UBATCH=1 on rank 0, carried to the workers in the bring-up): a ubatch of at least this
// many tokens is built as two half-batches whose all-reduces overlap the other half's compute (glm-dsa.cpp). The split point
// depends on n_tokens alone: H1 = the first tp_split_point(n_tokens) tokens, a multiple of 64 (the KDA chunk, which also keeps it a
// multiple of the 4-token pool), H2 = the rest (>= H1). 0 = not split.
static constexpr int64_t TP_SPLIT_MIN_TOKENS = 128;
inline int64_t tp_split_point(int64_t n_tokens) {
    return n_tokens >= TP_SPLIT_MIN_TOKENS ? (n_tokens / 2) / 64 * 64 : 0;
}

// One call site (kind, layer). The userdata of its custom op.
struct tp_site {
    ggml_vk_tp_site_hdr gpu = { nullptr, 0, 0 }; // MUST stay first: the Vulkan backend reads userdata as this header (GPU all-reduce)
    tp_graph_state * st    = nullptr;
    int              kind  = 0;
    int              layer = 0;
    int64_t          aux0  = 0; // tp_logits_all: first vocab row of this rank's slice
    int64_t          aux1  = 0; // tp_logits_all: rows in this rank's slice
    uint64_t         calls = 0; // executions on this rank (only the compute thread 0 touches it)
    int64_t          us    = 0; // time inside the collective
};

// What a caller passes to the model loader (llama_model_params::tp points at one of these; it only has to live
// until the model is loaded: the model copies what it needs, except `comm`, which must outlive the model).
struct tp_model_config {
    tp_comm *           comm    = nullptr; // null only for n_ranks == 1 (identity config)
    int                 rank    = 0;
    int                 n_ranks = 1;
    std::vector<double> shares;            // empty = equal
    // Rank 0: stream every other rank's shards to the workers while loading (the worker side runs llama-tp-cmd's bring-up).
    // Without it each rank loads its own shards from the file (tests, single-host runs).
    bool                stream_to_workers = false;
    // Workers (R7): the GGUF header [0, data_offset) sent by rank 0. When set, the model is built from this blob and never opens a
    // file: the path given to llama_model_load_from_file is only used in messages, tensor data is received from rank 0
    // through `comm` (by tensor name, validated against the shard plan).
    const void *        meta_blob = nullptr;
    size_t              meta_size = 0;
};

struct tp_cmd_layer;
class tp_gpu_bridge;

// decode result of a rank whose decode saw a non-finite all-reduce (Task 24): negative = a compute error for the server (it fails the request and clears the slot),
// survivable for the group
static constexpr int32_t TP_DECODE_NONFINITE = -5;

struct tp_graph_state {
    tp_comm *           comm = nullptr;
    int                 rank = 0;
    int                 n_ranks = 1;
    std::vector<double> shares;            // effective: one entry per rank
    int                 n_head = 0;        // full attention head count
    int                 n_group = 0;       // deepseek4: o-groups (heads are cut in whole groups, tp_head_counts needs it); 0 = glm-dsa
    bool                has_q4x = false;   // qwen4exp: the shard plan runs on `q4x`, the checkpoint "heads" are attention heads per kv group
    tp_q4x_geom         q4x;
    int                 check_every = 0;   // LLAMA_TP_CHECK=N: hash-compare replicated choices every N executions
    // deepseek4 (Task 16F): LLAMA_TP_CHECK_LAYERS=all hashes every layer's residual; the default hashes the LAST layer's only. The check is a CPU node,
    // so every one splits the device graph: 43 of them cost 3.2 ms per decode step on the cluster (19.3 -> 20.55 t/s without them). A divergence in any
    // layer reaches the last layer's residual bit for bit, so the default still detects it; "all" localises it. Must be the same on every rank.
    bool                check_all_layers = false;

    std::atomic<bool>   failed{false};

    // negotiated at bring-up (rank 0's value, see llama_context_params::tp_split_ubatch): build prefill ubatches as two
    // overlapped half-batches. Never read from the environment at run time.
    bool                split_ubatch = false;
    // host-side asynchronous all-reduce of the CPU callback path (publish / wait nodes); created on first use
    std::unique_ptr<tp_async_reducer> async;

    // statistics (compute thread only, read after decode)
    std::atomic<int64_t> n_allreduce{0};
    std::atomic<int64_t> us_allreduce{0};

    // LLAMA_TP_PROF=N: every N decodes print one `TP_PROF rank=R ...` line (0 = off, one branch per hook). Counters are
    // per window; all times in microseconds. Hooks: tp_prof_* below.
    int                  prof_every = 0;
    struct prof_window {
        int64_t decodes = 0, tokens = 0, wall_us = 0;          // llama_decode_local
        int64_t ar_calls = 0, ar_us = 0, ar_wait_us = 0;       // attn/ffn all-reduces: total, of which blocked on a peer
        int64_t br_calls = 0, br_read_us = 0, br_comm_us = 0, br_write_us = 0; // GPU bridge helper: copy-out of the stage / network reduce / copy-in of the result
        int64_t ag_calls = 0, ag_us = 0, ag_wait_us = 0;       // logits all-gather
        int64_t em_calls = 0, em_us = 0, em_wait_us = 0;       // embedding broadcast
        int64_t ck_calls = 0, ck_us = 0;                       // LLAMA_TP_CHECK hashing
        int64_t splits = 0, ubatches = 0, reused = 0;          // scheduler splits / graph reuse
        int64_t build_us = 0;                                  // graph build + sched alloc (0 on reuse)
        int64_t inputs_us = 0;                                 // set_inputs
        int64_t compute_us = 0;                                // graph_compute incl. TP callbacks (+ final sync when prof)
    } win;
    int64_t prof_decodes_total = 0;

    // TEST HOOKS (all default off)
    std::atomic<int64_t> test_overflow_call{-1};   // multiply element 0 of the Nth all-reduce partial by 1e9 ...
    std::atomic<int>     test_overflow_rank{-1};   // ... on this rank
    std::atomic<float>   test_overflow_value{1e9f}; // the value written there (NaN for the Task 24 non-finite tests: a finite 1e9 is only out of F16 range)
    std::atomic<int>     test_corrupt_hash_rank{-1}; // flip a bit of every hash this rank sends (proves the check detects)
    std::atomic<int64_t> test_n_allreduce_seen{0};
    std::atomic<int>     test_local_fail_rank{-1}; // this rank aborts its graph right after the embed broadcast (local failure,
    std::atomic<bool>    test_local_abort{false};  // like a user abort): the comm is NOT broken by the hook itself

    // lockstep command layer (llama-tp-cmd.h); created with the state, inactive until tp_cmd_enable (rank 0)
    std::shared_ptr<tp_cmd_layer> cmd;

    // GPU-resident all-reduce (R12, LLAMA_TP_GPU_AR=0 disables): null = the CPU callback path. When set, the attn/ffn
    // all-reduce nodes are claimed by the Vulkan backend (no scheduler splits) and this rank's helper thread runs the network
    // all-reduce. The wire protocol is identical to the CPU path, so ranks need not agree on the mode.
    std::unique_ptr<tp_gpu_bridge> gpu;
    // true (and the group failed) when the GPU side reported a timeout / helper failure
    bool poll_gpu_error();

    std::vector<tp_site> sites;                // TP_SITE_KINDS * TP_MAX_LAYERS, never resized after construction
    std::vector<float>   scratch;              // all-gather staging (rank 0, compute thread only)

    tp_graph_state(tp_comm * comm_, int rank_, int n_ranks_, std::vector<double> shares_, int n_head_);
    ~tp_graph_state(); // out of line: tp_gpu_bridge is incomplete here

    bool active() const { return n_ranks > 1 && comm != nullptr; }
    tp_site * site(int kind, int layer);

    void        fail(const std::string & why); // first error wins; logs once
    std::string error() const;
    // Task 24: a collective failed on a NON-FINITE value (comm->overflow_failed()): every rank saw the same failed collective and the links are intact, so the
    // graph runs on (the failed node's result is zeros) and the decode, not the group, fails: llama_decode_local returns TP_DECODE_NONFINITE and the caller
    // fails the request. note_nonfinite() is called from the compute / bridge thread; take_nonfinite() by the decode (it resets the flag).
    void note_nonfinite(const std::string & why);
    bool take_nonfinite(std::string * why);
    std::atomic<bool> nonfinite{false};

private:
    std::string nonfinite_msg; // under mu
    mutable std::mutex mu;
    std::string        err;
};

// ---- GPU all-reduce bridge (Vulkan) ------------------------------------------------------------------------------

// Tries to enable the GPU all-reduce for `st` on backend device `dev` (a Vulkan device). `max_tokens` x `n_embd` floats is
// the largest reduction the GPU path takes; larger ones (prefill) use the CPU callback. Returns whether it is now on.
// Off when LLAMA_TP_GPU_AR=0, for non-Vulkan devices, or when the device lacks the host-visible device-coherent memory.
bool tp_gpu_enable(tp_graph_state * st, ggml_backend_dev_t dev, int64_t n_embd, int max_tokens = (int) TP_DECODE_MAX_TOKENS);
// Test entry: same with an explicit Vulkan device index, ignoring the env switch.
bool tp_gpu_enable_index(tp_graph_state * st, int vk_device, int64_t n_embd, int max_tokens = (int) TP_DECODE_MAX_TOKENS);

// ---- graph builders ---------------------------------------------------------------------------------------------

// Sum of `partial` ([n_embd, n_tokens] F32, contiguous) over all ranks; every rank gets the identical result.
ggml_tensor * tp_allreduce(ggml_context * ctx, ggml_tensor * partial, tp_graph_state * st, int layer, int kind = TP_SITE_ATTN);

// Rank 0: `embd` = the token-embedding lookup [n_embd, n_tokens]; it is copied and broadcast. Workers pass nullptr and
// receive into the result. Same shape and result on every rank.
// `site` selects the call site (0 = the token embedding; qwen4exp also broadcasts its n-gram rows at site = the PLE layer).
// `after` (optional) is a small tensor produced by the previous collective's consumer (e.g. a one-element copy of the residual after the last
// all-reduce): the broadcast gets it as an extra source it never reads. A collective with no data dependency on its predecessors is free to run
// in front of them: with the GPU all-reduce bridge the all-reduces are served by a helper thread while the CPU backend runs the next independent
// split, so the wire order of the two kinds of frames is then a race (and the ranks lose lockstep: "expected ALLREDUCE, got BROADCAST").
// Any broadcast that is not the first node of the graph must pass `after`.
ggml_tensor * tp_embed_broadcast(ggml_context * ctx, ggml_tensor * embd, int64_t n_embd, int64_t n_tokens, tp_graph_state * st, int site = 0,
                                 ggml_tensor * after = nullptr);

// `partial` = this rank's logits slice [n_vocab_local, n_out]. Rank 0's result is the full [n_vocab, n_out] in vocab order
// (= rank order); workers' result has the same shape and is zero. The slice widths per rank are the ones the loader used
// for output.weight (tp_plan_shard), so they cannot disagree.
ggml_tensor * tp_allgather_logits(ggml_context * ctx, ggml_tensor * partial, int64_t n_vocab, tp_graph_state * st);
// Fast distributed top-K logits gather: each rank computes GPU top-K (ids [K, n_out] I32, vals [K, n_out] F32)
// over its local vocab slice, sends only 8*K*n_out bytes to rank 0, and rank 0 scatters exact global top-K logits.
ggml_tensor * tp_allgather_topk_logits(ggml_context * ctx, ggml_tensor * top_ids, ggml_tensor * top_vals, int64_t n_vocab, tp_graph_state * st);

// ---- training (tensor-parallel backward) --------------------------------------------------------------------------------------------
//
// Every rank runs the SAME graph on the SAME tokens, so the loss is replicated. Let a tensor be REPLICATED when every rank holds the same values (the
// residual stream, the router, the low-rank q/kv projections) and SHARDED when a rank holds a slice (heads, the ff slice of the experts, the vocab slice).
// The invariant the backward keeps: the gradient of a REPLICATED activation is, on every rank, the TRUE full gradient of the single-process model.
//   * tp_allreduce (y = sum_r x_r, rank r contributes x_r):   dL/dx_r = dL/dy.   Identity, no communication (the "g" operator).
//   * tp_enter     (a replicated activation x enters sharded compute; forward = identity): each rank's dL/dx only holds the part that flows through ITS
//                  slice, the true gradient is the sum over the ranks: backward = all-reduce (the "f" operator). Put it on EVERY replicated tensor that
//                  feeds sharded compute, exactly once per tensor, and NOT on the replicated consumers of the same tensor (their part is already whole).
//   * tp_logits_all (every rank gets the full logits from the vocab slices): backward = this rank's rows of the gradient, no communication.
// A trainable parameter then needs one more rule (grad_sync of llama_context, built from tp_grad_sum): a replicated parameter whose gradient flows through
// a replicated activation already has the whole gradient on every rank; a replicated parameter consumed INSIDE a sharded region (A of a LoRA on a
// column-parallel weight, B of one on a row-parallel weight) holds only this rank's part and its gradient is all-reduced; a sharded parameter keeps its
// own slice. All reductions are F32 on the wire (the group must run --tp-wire f32): an F16 / Q8 wire would round the gradients.
//
// tp_enter / tp_logits_all / tp_allreduce register their backward with ggml_custom_op_register_backward the first time one is built.
ggml_tensor * tp_enter(ggml_context * ctx, ggml_tensor * x, tp_graph_state * st, int site_index);
ggml_tensor * tp_logits_all(ggml_context * ctx, ggml_tensor * partial, int64_t n_vocab, tp_graph_state * st);
// sum over the ranks of an F32 tensor (any shape, contiguous); not differentiable. `index` only selects the call site (statistics).
ggml_tensor * tp_grad_sum(ggml_context * ctx, ggml_tensor * x, tp_graph_state * st, int index);
// the group must be able to train: F32 wire, no 8-bit wire. "" when it can, else why not.
std::string   tp_training_refusal(const tp_graph_state * st);

// Debug (LLAMA_TP_CHECK): hashes `t` and compares the hash across ranks every `check_every` executions; a mismatch
// fails the state. Returns a [1] F32 node that must be added to the graph with ggml_build_forward_expand.
ggml_tensor * tp_hash_check(ggml_context * ctx, ggml_tensor * t, tp_graph_state * st, int kind, int layer);

// Split form of tp_allreduce (overlapped prefill): PUBLISH starts the reduction of `partial` and returns a ticket without waiting;
// WAIT returns the sum (every rank the identical one). `site_kind` is TP_SITE_ATTN / TP_SITE_FFN for the first half-batch and
// TP_SITE_ATTN_H2 / TP_SITE_FFN_H2 for the second (which also selects staging slot 1). At most one reduction per slot is in flight, and
// every rank must publish in the same order: `prev_ticket` (the ticket of the previous publish of the graph, or null for the first) is a
// data dependency that fixes it whatever a backend's scheduler does with independent nodes. `anchor` (optional) is a tensor of the OTHER half-batch that
// the wait is ordered after, so a scheduler cannot hoist the wait in front of the compute it is meant to overlap.
ggml_tensor * tp_publish(ggml_context * ctx, ggml_tensor * partial, ggml_tensor * prev_ticket, tp_graph_state * st, int layer, int site_kind);
ggml_tensor * tp_wait(ggml_context * ctx, ggml_tensor * partial, ggml_tensor * ticket, ggml_tensor * anchor, tp_graph_state * st, int layer, int site_kind);

// Callbacks, exposed so tests can recognise TP nodes by their function pointer.
void tp_publish_cb(ggml_tensor * dst, int ith, int nth, void * userdata);
void tp_wait_cb(ggml_tensor * dst, int ith, int nth, void * userdata);
void tp_allreduce_cb(ggml_tensor * dst, int ith, int nth, void * userdata);
void tp_embed_cb(ggml_tensor * dst, int ith, int nth, void * userdata);
void tp_allgather_cb(ggml_tensor * dst, int ith, int nth, void * userdata);
void tp_hash_check_cb(ggml_tensor * dst, int ith, int nth, void * userdata);
void tp_enter_cb(ggml_tensor * dst, int ith, int nth, void * userdata);
void tp_reduce_cb(ggml_tensor * dst, int ith, int nth, void * userdata);
void tp_logits_all_cb(ggml_tensor * dst, int ith, int nth, void * userdata);

// TP site kind of a node (TP_SITE_*), or -1 when the node is not a TP custom op.
int tp_node_kind(const ggml_tensor * node);

// Profiling hooks (no-ops unless LLAMA_TP_PROF=N). Called from llama_context; `st` may be null.
void tp_prof_ubatch(tp_graph_state * st, int n_splits, bool reused, int64_t build_us, int64_t inputs_us, int64_t compute_us);
// Call around one llama_decode_local: tp_prof_decode_begin returns a timestamp (0 when off), _end prints the window line when due.
int64_t tp_prof_decode_begin(tp_graph_state * st);
void    tp_prof_decode_end(tp_graph_state * st, int64_t t0, int n_tokens);

struct llama_model;
// the model's TP state, or nullptr when the model was loaded without TP
tp_graph_state * llama_model_tp_state(const llama_model * model);
