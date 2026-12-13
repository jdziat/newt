#pragma once

// Data-parallel training across processes (native ggml-opt path). N ranks hold the same model, train on different batches and, at the end of every
// accumulation period, replace their gradient accumulators by the MEAN over the ranks before the optimizer step (ggml_opt_set_data_parallel). Transport:
// the tensor-parallel communicator (llama-tp.h, star topology, rank 0 is the hub, F32 wire, the hub sums in the fixed order rank 0 + rank 1 + ...
// so every rank receives the bit-identical sum). Reused read-only: this file only calls tp_comm::create / allreduce_sum_f16 / broadcast.
//
// Equivalence: with equal-sized batches (the same number of scored tokens per rank) the mean of the per-rank mean gradients is the gradient of the
// combined batch, so N ranks x batch B == one process x batch N*B. Adapters (and, for a full fine-tune, weights) stay bit-identical across ranks when
// every rank applies the optimizer step with the same code on the same hardware; ranks on different backends (CUDA vs CPU) can differ by ulps in the
// step, which is what the parameter sync mode is for.

#include "ggml.h"
#include "ggml-opt.h"
#include "llama-ckpt.h"
#include "llama-collective.h"

#include <cstdint>
#include <functional>
#include <map>
#include <vector>
#include <memory>
#include <string>

struct llama_context;
class  tp_comm;
class  train_progress;

enum llama_dp_param_sync {
    LLAMA_DP_SYNC_NONE      = 0, // trust the ranks to stay identical
    LLAMA_DP_SYNC_VERIFY    = 1, // after each step compare a checksum of every trainable parameter across the ranks, fail the step on a mismatch
    LLAMA_DP_SYNC_BROADCAST = 2, // after each step overwrite every rank's parameters with rank 0's (mixed hardware)
};

struct llama_dp_config {
    int         rank            = 0;
    int         world           = 1;
    std::string hub;                    // rank > 0: "host:port" of rank 0
    uint16_t    listen_port     = 0;    // rank 0: TCP port to accept the other ranks on
    int         listen_fd       = -1;   // rank 0: already bound socket (tests); ownership passes
    int         timeout_ms      = 600000; // every blocking collective (a rank may be minutes behind: a step on a slower host)
    int         connect_timeout_ms = 120000;
    int         param_sync      = LLAMA_DP_SYNC_VERIFY;
    uint64_t    generation      = 0;    // the training generation (P3c-lib): part of the handshake, so a stale rank of an older generation cannot join this group
    size_t      bucket_floats   = 16u << 20; // gradients are reduced in buckets of at most this many floats (bounds the host staging buffer)
};

struct llama_dp {
    llama_dp_config      cfg;
    std::unique_ptr<tp_comm>  comm;
    std::string               last_error;
    uint64_t                  n_reduces = 0;
    uint64_t                  n_syncs   = 0;
    train_progress *          progress  = nullptr;   // optional (P3c-lib): told which collective this rank is inside, for the rank progress reports
    // ZeRO collectives over the NCCL provider (llama_dp_zero_use_nccl): the window is staged through device memory of this rank's GPU and the all-gather / reduce-scatter run
    // as NCCL collectives between the devices instead of through the TCP star. Null = the star (the default, and the numerical reference).
    std::unique_ptr<collective_group> zero_nccl;
    struct zero_nccl_stage;
    std::shared_ptr<zero_nccl_stage>  zero_stage;
};

// Marks the collective this rank is in for the duration of the scope (a no-op without a progress reporter).
struct llama_dp_scope {
    llama_dp_scope(llama_dp * dp, const char * name);
    ~llama_dp_scope();
    llama_dp * dp_;
};

// Group abort: unblocks every collective of this rank at once (thread safe; called from the progress reporter thread when the supervisor aborts the generation).
void llama_dp_abort(llama_dp * dp, const char * reason);

// Connects the group (blocks until every rank is up). nullptr on failure (reason on stderr).
llama_dp * llama_dp_create(const llama_dp_config & cfg);
void            llama_dp_destroy(llama_dp * dp);

// ggml_opt_dp_fn implementations (userdata = llama_dp *)
bool llama_dp_reduce_grads(struct ggml_tensor * const * grads,  int n, void * ud);   // mean over the ranks, in place
bool llama_dp_post_step   (struct ggml_tensor * const * params, int n, void * ud);   // param sync mode

// Checks that every rank holds identical bytes for `tensors` (all ranks must call it). True when identical.
bool llama_dp_params_identical(llama_dp * dp, struct ggml_tensor * const * tensors, int n, std::string * why);

// ZeRO (ggml_opt_set_zero): installs the sharded optimizer on `opt` with this group as the transport. stage 1 or 2. window_floats 0 = default.
// The collectives are star collectives through rank 0 (reduce-scatter: leaves send the window, the hub sums in rank order and returns each leaf its own
// slice; all-gather: leaves send their slice, the hub assembles and broadcasts the window). The param-sync mode of the group still applies after the gather.
bool llama_dp_zero_install(ggml_opt_context_t opt, llama_dp * dp, int stage, int64_t window_floats, std::string * why);

// Routes the ZeRO all-gather and reduce-scatter (stage 3 base-weight gathers, stages 1 and 2) through the NCCL collective provider (P2c) on this rank's GPU: `device` is the index
// among the GPU devices ggml sees (after CUDA_VISIBLE_DEVICES), < 0 = the first. A window of a collective is copied to a device staging buffer, runs as an NCCL collective and is
// copied back (the in-graph gather node still runs on the CPU backend, see ggml_opt_zero_param, so the full parameter still ends in host memory before the scheduler copies it to
// the device). NCCL sums in its own order: the reduce-scatter differs from the star's by rounding, so a run through NCCL is within the documented tolerance of the star, not bit-equal.
// Collective: every rank must call it, with the same allow_tcp_fallback. Returns false with a reason when NCCL cannot initialise on some rank (and no fallback was asked for).
bool llama_dp_zero_use_nccl(llama_dp * dp, int device, bool allow_tcp_fallback, std::string * why);
// what the last ZeRO collectives did: windows staged through the device, bytes copied each way
struct llama_dp_zero_nccl_stats { uint64_t windows = 0, h2d_bytes = 0, d2h_bytes = 0; bool active = false; };
llama_dp_zero_nccl_stats llama_dp_zero_nccl_get_stats(const llama_dp * dp);

// the three collectives of the installed ZeRO transport (ud = the group), exported so that tests can wrap them
bool llama_dp_zero_reduce_scatter(const float * in, int64_t g0, int64_t n, const int64_t * bounds, float * out, void * ud);
bool llama_dp_zero_all_gather(float * buf, int64_t g0, int64_t n, const int64_t * bounds, void * ud);
bool llama_dp_zero_all_sum(double * v, int n, void * ud);

// Optimizer-state checkpoints of a ZeRO optimizer (collective: every rank calls). FULL: one file holding the whole m / v (gathered through rank 0, written
// by rank 0; any world size can load it). SHARDED: every rank writes <path>.rank<R>of<W> with its own range (loads only into the same world size and layout).
bool llama_dp_zero_save(ggml_opt_context_t opt, llama_dp * dp, const std::string & path, bool sharded, std::string * why);
// Reads either kind (a FULL file at `path`, or the SHARDED files next to it), reshards a FULL state to this world size, refuses a SHARDED state of another world size.
bool llama_dp_zero_load(ggml_opt_context_t opt, llama_dp * dp, const std::string & path, std::string * why);

// DURABLE DISTRIBUTED CHECKPOINTS of a ZeRO run (stage 1, 2 or 3), P3a/P3b. Collective: every rank calls it at the same step. Every rank writes its own state file
// (its slices of every optimizer state tensor, the step counter and the generator of its optimizer); rank 0 also writes the parameters (stage 3: gathered through
// ggml_opt_zero_param_get, which is collective too). The coordinator publishes the checkpoint with the manifest last (src/llama-ckpt-dist.h); --ckpt-dir must be
// shared by the ranks. The identity's layout should name the stage ("zero1" ...); a resume needs the same world size and layout (the standalone full state of
// llama_dp_zero_save is what reshards).
struct llama_dp_ckpt_args {
    std::string root;
    int         keep_last = 0;
    std::function<bool(const std::string &)> is_pinned;
    int64_t     step = 0;
    sckp_identity id;
    std::map<std::string, std::string> meta;
    std::vector<ggml_tensor *> params;      // the trainable tensors (unique names)
    bool        zero3 = false;              // stage 3: the parameters are shards, read them through ggml_opt_zero_param_get
    bool        zero3_base = false;         // base-weight stage 3: every rank writes its OWN shard of every parameter (pshard.*); nothing is gathered, rank 0 holds no full copy
    bool        verify_hash = true;
    std::function<bool(int rank, const char * phase)> hook;   // TEST ONLY, see sckp_dist_save_args
};
bool llama_dp_ckpt_save(ggml_opt_context_t opt, llama_dp * dp, const llama_dp_ckpt_args & a, std::string * out_dir, std::string * why);
// Verifies the checkpoint (every file), checks its identity, writes the parameters into `params` and stages this rank's optimizer slices, iteration counter and
// generator. Call it after ggml_opt_set_zero / llama_dp_zero_install and BEFORE the first optimizer step (and, with stage 3, before the graph that reads the
// parameters through ggml_opt_zero_param is built, which copies the owned shards).
bool llama_dp_ckpt_load(ggml_opt_context_t opt, llama_dp * dp, const std::string & dir, const sckp_identity & want, const std::vector<ggml_tensor *> & params,
                             sckp_manifest * manifest, std::string * why);

// CRC32C of the bytes of a tensor (device or host), for diagnostics and tests
uint32_t llama_dp_tensor_crc(const struct ggml_tensor * t);
