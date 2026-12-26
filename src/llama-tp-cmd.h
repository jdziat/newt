#pragma once

// Tensor-parallel lockstep command layer and worker bring-up.
//
// All three ranks must run the same decode / memory calls in the same order on identical state. Rank 0 owns the user-facing
// API (llama_decode, llama_memory_*); when the command layer is enabled it sends every state-changing call to both
// workers FIRST (so all ranks enter the same graph's collectives), executes it itself, then compares the integer results.
//
// Command stream (rank 0 -> each worker over tp_comm::send_to, then the worker's reply over recv_from):
//   header  16 bytes, u32 LE x4: {magic 'TPC1', op, cmd_seq, payload_len}   (cmd_seq counts from 0 per group; both sides check it)
//   payload payload_len bytes (absent when 0)
//   reply   16 bytes, u32 LE x4: {magic 'TPR1', cmd_seq, (u32)result, flags}  (flags bit0 = worker leaves its loop afterwards)
//   op          payload                                                    result
//   PING        -                                                          0
//   DECODE      serialized batch (see tp_batch_serialize)                   llama_decode's return code
//   MEM_CLEAR   u8 data                                                    0
//   MEM_SEQ_RM  i32 seq, i32 p0, i32 p1                                    1 = true, 0 = false
//   MEM_SEQ_RM_ATTN  i32 seq, i32 p0, i32 p1                              1 = true, 0 = false (attention cells only; the recurrent part is untouched)
//   MEM_SEQ_RM_MULTI u32 n (<= 32), n x {i32 seq, i32 p0, i32 p1}          31-bit digest of every entry's verdict and of the position range [pos_min, pos_max] the entry's
//                                                                          sequence ends up with (Task 25B: the per-step rollbacks of a batch of sequences in ONE command;
//                                                                          a rank whose state diverged is named even when its verdicts agree)
//   MEM_SEQ_CP_PREFIX i32 src, i32 dst, i32 p                              31-bit digest, bit 0 = verdict (1 = copied, 0 = refused: nothing changed), bits 1.. = hash of the
//                                                                          verdict and of dst's position range after the call (Task 28, the shared-prefix pool: every rank copies
//                                                                          its OWN replicated state locally; nothing crosses the network, a rank whose state diverged is named)
//   SHUTDOWN    -                                                          0 (the worker exits its loop and returns success)
//   STATE_GATHER  i32 seq, u32 state_seq_flags                              1 = shard saved, 0 = failed; after the reply a worker with
//                                                                          result 1 sends u64 shard_bytes + the shard on the same connection
//   STATE_SCATTER i32 seq, u32 state_seq_flags, then THIS rank's shard      1 = restored (shard fully consumed), 0 = failed
//                 (the payload differs per rank)
//
// Result comparison (rank 0): every rank must return the same integer. Any difference is FATAL: the group is aborted and the
// call returns TP_ERR_GROUP with a message naming the ranks and codes. Equal codes are returned as they are. Of the equal
// non-zero decode codes only the symmetric, pre-collective ones are survivable and leave the group usable (R10):
//   -1 invalid batch / usage, +1 no memory slot (KV full).  -2, +2, -3 and any tp_graph_state::fail abort the group (they happen
//   inside or around a collective, so the ranks may be out of step); llama_decode_local does the aborting.
//
// Threading: ONE thread issues commands (the server's slot loop). A mutex covers "send to workers + local execute + gather replies"
// so rank 0's own execution order equals the sent order even if two threads call by mistake. Workers are single threaded.
//
// Prefix reuse (Task 19): the recurrent (KDA) state is sharded by head, so a context checkpoint
// (llama_state_seq_get/set_data_ext with LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, nothing else) is a collective: GATHER pulls every rank's
// shard to rank 0, which returns one blob {header, shard 0 .. shard n-1}; SCATTER splits a blob back out. The header carries the rank count,
// the head split and every shard's byte size, and rank 0 validates it BEFORE any worker is told (a restore is all-or-nothing: workers that
// disagreed about a result would kill the group). Workers keep no state. LLAMA_TP_CKPT=0 turns the feature off (those calls are
// refused again, and the server keeps its old guards).
//
// Unsupported under TP (the call logs "<name> is not supported under tensor parallelism" and returns its failure value; void
// calls become no-ops): seq_cp, seq_keep, seq_add, seq_div, memory checkpoints, seq_rm_attn_only and per-sequence state get / set
// with flags other than PARTIAL_ONLY (both are served, as the Task 19 collectives, unless LLAMA_TP_CKPT=0), every other state save / load
// (whole state, files), LoRA / control vector changes, set_embeddings(true), set_causal_attn, set_warmup(true),
// set_input_hidden. They would change rank-0-only state (or return shard-partial state) and silently desync the group.

#include "llama.h"
#include "llama-tp.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct llama_model;
struct llama_context;
struct tp_graph_state;

enum tp_cmd_op : uint32_t {
    TP_CMD_PING       = 1,
    TP_CMD_DECODE     = 2,
    TP_CMD_MEM_CLEAR  = 3,
    TP_CMD_MEM_SEQ_RM = 4,
    TP_CMD_SHUTDOWN   = 5,
    // header only, no payload, no reply, no cmd_seq: rank 0 sends it to workers that are READY while it waits for slower ones, so their
    // bring-up deadline keeps being renewed (they have not received a real command yet)
    TP_CMD_KEEPALIVE  = 6,
    TP_CMD_STATE_GATHER  = 7,
    TP_CMD_STATE_SCATTER = 8,
    TP_CMD_MEM_SEQ_RM_ATTN = 9, // like MEM_SEQ_RM but on the attention cache only (hybrid memory), used after a checkpoint restore
    TP_CMD_MEM_SEQ_RM_MULTI = 10, // up to 32 tail removals of different sequences in one command (Task 25B)
    TP_CMD_MEM_SEQ_CP_PREFIX = 11, // restore a prefix of one sequence into an empty one, locally on every rank (Task 28)
    // A whole training run (src/llama-tp-train.h): every worker enters tp_train_run SPMD with rank 0 (which runs it as its local share) and stays in it until the
    // job ends. The command carries no payload (the job travels in tp_train_run's own broadcasts); the reply is the run's tp_train_status, which every rank must agree on.
    // The command layer is locked for the whole run: no decode, no heartbeat, no other command interleaves with it.
    TP_CMD_TRAIN = 12,
    TP_CMD_SET_SPEC_TREE = 13,
    TP_CMD_COMMIT_SPEC_TREE = 14,
    TP_CMD_DECODE_BATCH = 15, // piggybacks deferred spec-tree / rollback ops onto DECODE in one TCP RTT
};
const char * tp_cmd_name(uint32_t op);

// Returned by llama_decode on rank 0 when the group failed (ranks disagreed, or a worker was lost) and the local decode did
// not already fail on its own.
static constexpr int32_t TP_ERR_GROUP = -4;

// ---- batch serialization -----------------------------------------------------------------------------------------------
// Little endian: u32 magic 'TPB1', i32 n_tokens, u32 flags (1 token, 2 pos, 4 n_seq_id, 8 seq_id, 16 logits), then token[n] (i32),
// pos[n] (i32), n_seq_id[n] (i32), seq ids (for every token n_seq_id[i] ids, or 1 when n_seq_id is absent), logits[n] (i8); only the
// arrays whose flag is set. A null array stays null on the worker (llama's batch allocator treats null pos / seq_id / logits
// specially, so nullness is part of the batch). Embeddings are not supported (error).
bool tp_batch_serialize(const llama_batch & b, std::vector<uint8_t> & out, std::string * err);

struct tp_batch_owned {
    std::vector<llama_token>    tok;
    std::vector<llama_pos>      pos;
    std::vector<int32_t>             n_seq;
    std::vector<llama_seq_id>   seq;
    std::vector<llama_seq_id *> seq_ptr;
    std::vector<int8_t>              logits;
    llama_batch                 b{};
    // false (and *err set) on any malformed input; never reads out of bounds
    bool parse(const uint8_t * data, size_t n, std::string * err);
};

// ---- context parameters carried in the bring-up ----------------------------------------------------------------------------
// The graph and the memory layout of a rank depend on these, so rank 0's values are authoritative: the worker applies them over
// its own flags (and logs what it ignored). Fixed layout, 32-bit fields only (all ranks are the same build: the handshake
// checks the build hash).
struct tp_ctx_wire {
    uint32_t n_ctx, n_batch, n_ubatch, n_seq_max;
    int32_t  rope_scaling_type, pooling_type, attention_type, flash_attn_type;
    float    rope_freq_base, rope_freq_scale, yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    int32_t  type_k, type_v;
    int32_t  attn_topk_global;
    float    attn_topk_ratio;
    uint32_t flags; // 1 embeddings, 2 offload_kqv, 4 no_perf, 8 op_offload, 16 swa_full, 32 kv_unified, 64 tp_split_ubatch
    uint32_t n_spec_rollback;
    uint32_t dsv4_test_skip_ar; // deepseek4 TEST ONLY: rank 0's resolved LLAMA_DSV4_TEST_SKIP_AR (0 / 1 / 2), DSV4_ACT_SIM_INVALID_WIRE when refused
    uint32_t dsv4_act_sim;  // deepseek4: the RESOLVED LLAMA_DSV4_ACT_SIM mask of rank 0 (DSV4_ACT_SIM_*), DSV4_ACT_SIM_INVALID_WIRE when its value is not parseable
    uint32_t dsv4_ms_unrolled; // deepseek4 (Task 25B): rank 0's LLAMA_DSV4_MS_UNROLLED (1 = the unrolled multi-sequence core); the graphs differ, so every rank must agree
};
constexpr uint32_t DSV4_ACT_SIM_INVALID_WIRE = 0xFFFFFFFFu;
tp_ctx_wire tp_ctx_wire_from(const llama_context_params & p);
// copies the graph-relevant fields into p (n_threads, callbacks and samplers stay as they are); returns a human readable list of
// the fields whose value differed from what p held (empty when nothing changed)
std::string tp_ctx_wire_apply(const tp_ctx_wire & w, llama_context_params & p);
// deepseek4: empty when this rank's V4 memory (R, window) and activation-simulation mode (resolved from this rank's environment) match rank 0's wire, else the message a worker aborts its bring-up with (non-deepseek4: empty)
std::string tp_check_dsv4_geometry(const tp_ctx_wire & w, llama_context * ctx);

// ---- the lockstep layer ----------------------------------------------------------------------------------------------------
// Liveness (rank 0 <-> workers). Kernel keepalive and TCP_USER_TIMEOUT are on every socket (tp_config); on top of that the hub's
// command layer runs a background heartbeat: when no command went out for `interval` ms it sends a PING (the worker's normal reply is
// the PONG) under the same lock as every other command, so it never interleaves with a decode. The PING reply is due within
// `timeout` ms; a missing reply declares the group dead. Each worker waits for the next command at most `idle_timeout_ms` (default
// 15 s) -- any frame, PING included, restarts the wait; when it expires the worker aborts the group and tp_worker_loop returns false
// (the worker binary exits with code 1). Group failure (any abort, lost peer, disagreement, heartbeat miss) calls
// `on_group_failure(reason)` exactly once; the server installs a callback that terminates the process so a supervisor restarts it.
struct tp_cmd_layer {
    tp_cmd_layer() = default;
    ~tp_cmd_layer();
    tp_cmd_layer(const tp_cmd_layer &) = delete;
    tp_cmd_layer & operator=(const tp_cmd_layer &) = delete;

    tp_comm *         comm    = nullptr;
    int               rank    = 0;
    int               n_ranks = 1;
    std::mutex        mu;                 // command + local execution + replies (rank 0)
    std::atomic<bool> enabled{false};     // rank 0 routes the API through the workers only when true
    bool              dead = false;       // the group failed: every later command fails at once (guarded by mu)
    uint32_t          seq  = 0;           // next cmd_seq (guarded by mu)
    int               reply_timeout_ms = 120000; // how long rank 0 waits for a worker's reply after finishing its own execution
    std::string       error;              // why the group died (guarded by mu)
    std::atomic<int>  n_unsupported{0};   // calls refused as unsupported under TP (tests read it)
    std::atomic<int64_t> n_cmds{0};

    // Called once, from whichever thread detects the failure, with `mu` held: it must not call back into this layer. Not called for an
    // orderly SHUTDOWN. Set before enabling the layer.
    std::function<void(const std::string &)> on_group_failure;
    bool                                     failure_notified = false; // guarded by mu
    bool                                     shutting_down    = false; // guarded by mu

    // Starts (or restarts) the heartbeat thread; interval_ms <= 0 stops it. tp_cmd_enable starts it with 3000 / 15000.
    void set_heartbeat(int interval_ms, int timeout_ms);
    bool heartbeat_configured = false;
    int  configured_interval() const { return hb_interval_ms; }
    int  configured_timeout() const { return hb_timeout_ms; }
    std::atomic<int64_t> last_cmd_us{0};  // steady-clock microseconds of the last command sent (or reply received)

    // the blob the last state_seq_get_size gathered, handed out by the state_seq_get_data that follows it (guarded by mu); stale as soon
    // as any other command went out (seq moved)
    std::vector<uint8_t> gather_blob;
    int32_t              gather_seq_id = -1;
    uint32_t             gather_flags  = 0;
    uint32_t             gather_at_cmd = 0;
    bool                 gather_valid  = false;

    // Deferred speculative ops already executed locally on rank 0, piggybacked onto the next DECODE
    // as TP_CMD_DECODE_BATCH (or flushed individually before any non-decode command). Guarded by mu.
    struct tp_deferred_op {
        uint32_t             op = 0;
        int32_t              expected_result = 0;
        std::vector<uint8_t> payload;
    };
    std::vector<tp_deferred_op> deferred;

private:
    std::thread       hb_thread;
    std::atomic<bool> hb_stop{false};
    std::mutex        hb_mu; // serialises set_heartbeat calls
    int               hb_interval_ms = 0, hb_timeout_ms = 0;
    void              hb_loop();
    void              hb_join();
};

// Library-level entry points for tests and tools that hold a layer without a model: one PING round, and an orderly SHUTDOWN.
int32_t tp_hub_ping_layer(tp_cmd_layer * layer);
void    tp_hub_shutdown_layer(tp_cmd_layer * layer);
// Installs the group-failure callback on a TP model's layer (rank 0). Call before or after bring-up.
void tp_cmd_set_failure_callback(llama_model * model, std::function<void(const std::string &)> cb);

// Rank 0 only: after the workers have created their contexts (tp_hub_finish_bringup does this) the model's API calls go through
// the workers. False when the model was not loaded with TP, is not rank 0, or has no communicator.
bool tp_cmd_enable(llama_model * model, std::string * err);
bool tp_cmd_enabled(const llama_model * model);
// SHUTDOWN to every worker (idempotent); the layer is dead afterwards. Safe to call when the group already failed.
void tp_cmd_shutdown(llama_model * model);
// the layer of a TP model, or nullptr
tp_cmd_layer * tp_cmd_layer_of(const llama_model * model);

// llama_decode as seen by one rank without the command layer: the old llama_decode body plus the abort rule above.
// Workers call this; rank 0 calls it for its own share of a lockstep decode.
int32_t llama_decode_local(llama_context * ctx, llama_batch batch);

// Rank 0 under TP with the layer enabled: DECODE / MEM_* as described above. The caller already checked enabled.
int32_t tp_hub_decode(llama_context * ctx, const llama_batch & batch);
void    tp_hub_memory_clear(tp_cmd_layer * layer, llama_memory_t mem, bool data);
bool    tp_hub_memory_seq_rm(tp_cmd_layer * layer, llama_memory_t mem, int32_t seq, int32_t p0, int32_t p1);
// llama_memory_seq_cp_prefix under the layer: true when every rank copied (a refusal is the same verdict on every rank: false, nothing changed)
bool    tp_hub_memory_seq_cp_prefix(tp_cmd_layer * layer, llama_memory_t mem, int32_t src, int32_t dst, int32_t p);
bool    tp_hub_memory_seq_rm_attn_only(tp_cmd_layer * layer, llama_memory_t mem, int32_t seq, int32_t p0, int32_t p1);
void    tp_hub_set_spec_tree(tp_cmd_layer * layer, llama_context * ctx, const int32_t * parents, int32_t n_nodes);
bool    tp_hub_commit_spec_tree(tp_cmd_layer * layer, llama_context * ctx, int32_t seq, const int32_t * path_nodes, int32_t n_path, int32_t pos_start);
// llama_memory_seq_rm_multi under the layer: the verdict bit mask (0 when the group failed)
uint32_t tp_hub_memory_seq_rm_multi(tp_cmd_layer * layer, llama_memory_t mem, const int32_t * seq, const int32_t * p0, const int32_t * p1, uint32_t n);
// Checkpoint collectives (rank 0, layer enabled, flags must be exactly LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY; the caller checked).
// get_size gathers and returns the blob size (0 on failure); get_data returns the same blob (re-gathering if another command intervened);
// set_data validates the blob header, scatters it and returns `size` on success, 0 on failure with every rank's state unchanged or all
// ranks equally failed.
// per-rank head counts of a TP checkpoint header (tests): the group-aligned ones for deepseek4
std::vector<int64_t> tp_ckpt_heads(const tp_graph_state & st);
size_t tp_hub_state_get_size(tp_cmd_layer * layer, llama_context * ctx, int32_t seq, uint32_t flags);
size_t tp_hub_state_get_data(tp_cmd_layer * layer, llama_context * ctx, uint8_t * dst, size_t size, int32_t seq, uint32_t flags);
size_t tp_hub_state_set_data(tp_cmd_layer * layer, llama_context * ctx, const uint8_t * src, size_t size, int32_t seq, uint32_t flags);
// false when LLAMA_TP_CKPT=0 (read on every call)
bool tp_ckpt_enabled();
// the checkpoint blob header, exposed for tests: {magic, version, n_ranks, flags, n_head, pad} + i64 heads[n_ranks] + u64 bytes[n_ranks]
static constexpr uint32_t TP_CKPT_MAGIC   = 0x314B5054u; // "TPK1"
static constexpr uint32_t TP_CKPT_VERSION = 1;
// Rank 0, layer enabled: run a LoRA training job on every rank (see llama-tp-train.h). Returns the tp_train_status (also in out->status); TP_TRAIN_FAILED (or
// TP_ERR_GROUP) means the group is dead. Blocks until the job ends; hooks run on the calling thread.
struct tp_train_job; struct tp_train_hooks; struct tp_train_result;
int32_t tp_hub_train(llama_context * ctx, const tp_train_job & job, const tp_train_hooks * hooks, tp_train_result * out);
// PING every worker (used by tests and the server's startup check). 0 = all answered 0.
int32_t tp_hub_ping(llama_model * model);

// memory object -> TP state, so the context-less memory API (llama_memory_clear(mem, ...)) can find its command layer.
// Registered by the context constructor for TP models, removed by its destructor.
void           tp_cmd_register_memory(llama_memory_t mem, tp_graph_state * st);
void           tp_cmd_unregister_memory(llama_memory_t mem);
tp_cmd_layer * tp_cmd_layer_for_memory(llama_memory_t mem); // non-null only when the layer is enabled (rank 0)
tp_cmd_layer * tp_cmd_layer_for_context(const llama_context * ctx); // same, for context-level calls

// Logs "<what> is not supported under tensor parallelism" at ERROR level (bumps layer->n_unsupported). Always returns false so
// callers can write `return tp_unsupported(layer, "x") ? ... `.
bool tp_unsupported(tp_cmd_layer * layer, const char * what);

// ---- worker side ------------------------------------------------------------------------------------------------------------
struct tp_worker_hooks {
    // TEST ONLY: rewrite the result a worker reports for a command (simulates a rank-local divergence)
    std::function<int32_t(uint32_t op, uint32_t cmd_seq, int32_t result)> reply_hook;
    // TEST ONLY: called after a command was received, before the worker executes it
    std::function<void(uint32_t op, uint32_t cmd_seq)> before_exec;
};

// Executes commands from rank 0 on `ctx` until SHUTDOWN (true) or a fatal error / lost hub (false, *err set; the comm is aborted so
// the other ranks stop as well).
// `idle_timeout_ms`: how long the worker waits for ANY frame from rank 0 (the hub pings every 3 s when idle).
// Until the first real command (the GO PING rank 0 sends after the last READY) the worker waits `first_frame_timeout_ms` (the bring-up
// timeout; <= 0 = idle_timeout_ms) per frame, KEEPALIVE frames included; afterwards `idle_timeout_ms`.
bool tp_worker_loop(tp_comm & comm, llama_context * ctx, const tp_worker_hooks * hooks, std::string * err, int idle_timeout_ms = 15000,
                    int first_frame_timeout_ms = 0);

struct tp_worker_config {
    llama_model_params mparams{};            // device selection etc. (devices, n_gpu_layers, main_gpu, split_mode, ...); .tp is set here
    int                     n_threads       = 0;  // 0 = the context default
    int                     n_threads_batch = 0;
    int                     bringup_timeout_ms = 3600000; // waiting for rank 0 to read the GGUF header / stream shards, and for its first command after READY
    int                     idle_timeout_ms    = 15000;   // running: the longest wait for any frame (rank 0 pings every 3 s when idle)
    int                     test_ready_delay_ms = 0;      // TEST ONLY: sleep before sending READY (staggered bring-up)
    std::string             name_for_log    = "tp-worker";
};

struct tp_worker_session {
    llama_model *   model = nullptr;
    llama_context * ctx   = nullptr;
    ~tp_worker_session();
};

// Worker bring-up (R7). The worker never opens the GGUF:
//   1. receives the context parameters and the GGUF metadata blob (header: KV + tensor infos, no tensor data) from rank 0,
//   2. loads the model through the normal loader with the blob as the "file" and tp_comm as the data source (shards arrive as
//      rank 0 reads them, by tensor name, validated against the shard plan),
//   3. creates the context with rank 0's parameters, 4. sends READY (or the error) to rank 0.
bool tp_worker_bringup(tp_comm & comm, const tp_worker_config & cfg, tp_worker_session & out, std::string * err);
// bring-up + loop + cleanup. Returns true when rank 0 sent SHUTDOWN.
bool tp_worker_run(tp_comm & comm, const tp_worker_config & cfg, const tp_worker_hooks * hooks, std::string * err);

// ---- hub (rank 0) side of the bring-up -------------------------------------------------------------------------------------
// Reads the GGUF header [0, data_offset) of `gguf_path`, sends cparams + header to every worker. Call BEFORE the hub's model load
// (the model load streams the shards right behind this message). Refuses split GGUFs.
bool tp_hub_send_bringup(tp_comm & comm, const std::string & gguf_path, const llama_context_params & cparams, std::string * err);
// Waits for every worker's READY, then enables the command layer of `model`. Call after the hub's own model and context exist.
// While waiting it sends KEEPALIVE to workers that are already READY every `keepalive_ms`; after the last READY it enables the layer and
// sends the GO (a PING round) so every worker leaves its bring-up wait.
bool tp_hub_finish_bringup(tp_comm & comm, llama_model * model, int timeout_ms, std::string * err, int keepalive_ms = 3000);

// The GGUF header bytes [0, data_offset) of a file (shared with tests). Empty + *err on failure.
bool tp_read_gguf_meta_blob(const std::string & path, std::vector<uint8_t> & out, std::string * err);
