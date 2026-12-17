#pragma once

// ============================================================================
// Overlapped Multi-Node MoE Tensor-Parallelism Scheduler
//
// Targets 3x 128 GB Strix Halo cluster (3 x 256 = 768 GB/s aggregate LPDDR5X
// bandwidth) and generic 2..N-node TP clusters over RDMA / TCP / USB4v2.
//
// Execution model:
//   Partitions MoE Down projection output `[d_out]` into `C` chunks (C = 2..8,
//   e.g. 4 x 512 floats for d_out = 2048), executing `compute_chunk(c)` on the
//   compute thread concurrently with `allreduce_chunk(c - 1)` on a dedicated
//   async comm thread using double-buffered Ring-AllReduce (ReduceScatter +
//   AllGather) or direct sum-reduce transport callbacks.
//
// Includes:
//   - Clean C ABI + C++ implementation (`llama_tp_overlap_ctx`)
//   - Built-in in-process multi-rank loopback transport (for deterministic
//     multi-threaded testing of 2, 3, and 4 ranks)
//   - Pluggable RDMA/TCP/USB4v2 transport callbacks (`send_fn`, `recv_fn`,
//     optional `allreduce_fn`)
//   - Per-call and cumulative overlap telemetry (`compute_ms`, `comm_ms`,
//     `wall_ms`, `overlapped_ms`, `effective_bw_gbps`)
// ============================================================================

#ifndef LLAMA_TP_OVERLAP_STANDALONE
#    include "llama.h"
#else
#    include <stdbool.h>
#    include <stddef.h>
#    include <stdint.h>
#    ifndef LLAMA_API
#        define LLAMA_API
#    endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LLAMA_TP_OVERLAP_MIN_CHUNKS 2
#define LLAMA_TP_OVERLAP_MAX_CHUNKS 8

typedef struct llama_tp_overlap_ctx   llama_tp_overlap_ctx;
typedef struct llama_tp_loopback_mesh llama_tp_loopback_mesh;

typedef enum llama_tp_reduce_mode {
    // Double-buffered Ring-AllReduce (ReduceScatter + AllGather) via send_fn/recv_fn.
    LLAMA_TP_REDUCE_RING   = 0,
    // Direct collective sum-reduce via allreduce_fn (falls back to pairwise send_fn/recv_fn if NULL).
    LLAMA_TP_REDUCE_DIRECT = 1,
} llama_tp_reduce_mode;

// Pluggable point-to-point transport send callback (RDMA / TCP / USB4v2 / loopback).
// Returns 0 on success, non-zero on error.
typedef int (*llama_tp_send_fn)(
        void       * transport_ctx,
        int          dst_rank,
        uint32_t     tag,
        const void * buf,
        size_t       nbytes);

// Pluggable point-to-point transport recv callback (RDMA / TCP / USB4v2 / loopback).
// Returns 0 on success, non-zero on error.
typedef int (*llama_tp_recv_fn)(
        void     * transport_ctx,
        int        src_rank,
        uint32_t   tag,
        void     * buf,
        size_t     nbytes);

// Optional direct collective sum-reduce callback (e.g. hardware collective / RCCL / NCCL).
// Sums `in_buf[0..count)` across all ranks into `out_buf[0..count)`.
// Returns 0 on success, non-zero on error.
typedef int (*llama_tp_allreduce_fn)(
        void        * transport_ctx,
        uint32_t      tag,
        const float * in_buf,
        float       * out_buf,
        size_t        count);

// Optional transport abort callback invoked on compute or transport failure to unblock
// any in-flight peer sends/recvs without hanging.
typedef void (*llama_tp_abort_fn)(void * transport_ctx);

// Compute callback for one output slice `[offset, offset + count)` of MoE Down projection.
// Writes local rank's partial sum into `out_chunk[0..count)`.
// Returns 0 on success, non-zero on error.
typedef int (*llama_tp_compute_chunk_fn)(
        void   * user_ctx,
        int      chunk_idx,
        size_t   offset,
        size_t   count,
        float  * out_chunk);

typedef struct llama_tp_overlap_config {
    int                         rank;            // 0 .. world_size - 1
    int                         world_size;      // >= 1 (e.g. 2, 3, 4)
    int                         n_chunks;        // 2..8 (default 4)
    size_t                      max_d_out;       // max output floats per layer (e.g. 2048)
    llama_tp_reduce_mode   reduce_mode;     // RING (default) or DIRECT
    llama_tp_send_fn       send_fn;         // point-to-point send callback
    llama_tp_recv_fn       recv_fn;         // point-to-point recv callback
    llama_tp_allreduce_fn  allreduce_fn;    // optional direct allreduce callback
    llama_tp_abort_fn      abort_fn;        // optional transport abort callback (wired by loopback_bind)
    void                      * transport_ctx;   // opaque transport state passed to callbacks
    bool                        disable_overlap; // true => serial compute then comm (for A/B telemetry)
} llama_tp_overlap_config;

typedef struct llama_tp_overlap_stats {
    uint64_t n_calls;            // number of layer executions completed
    uint64_t n_chunks_total;     // total chunks computed & reduced
    uint64_t bytes_communicated; // cumulative ring/collective algorithm payload bytes
    double   compute_ms;         // cumulative compute callback time (ms)
    double   comm_ms;            // cumulative comm thread allreduce time (ms)
    double   wall_ms;            // cumulative end-to-end wall time (ms)
    double   overlapped_ms;      // cumulative hidden comm time = max(0, compute_ms + comm_ms - wall_ms)
    double   effective_bw_gbps;  // effective fabric bandwidth = bytes_communicated / (comm_ms * 1e6)
} llama_tp_overlap_stats;

// Returns sensible defaults (`n_chunks = 4`, `reduce_mode = RING`, `disable_overlap = false`).
LLAMA_API llama_tp_overlap_config llama_tp_overlap_default_config(
        int    rank,
        int    world_size,
        size_t max_d_out);

// Creates an overlapped TP scheduler context and spawns its dedicated async comm thread.
// Returns NULL on invalid configuration.
LLAMA_API llama_tp_overlap_ctx * llama_tp_overlap_create(
        const llama_tp_overlap_config * cfg);

// Joins the async comm thread and frees all staging buffers. Safe to pass NULL.
LLAMA_API void llama_tp_overlap_destroy(
        llama_tp_overlap_ctx * ctx);

// Executes one MoE Down projection layer over `d_out` elements partitioned into `C` chunks,
// overlapping `compute_fn(c)` with `allreduce(c - 1)` into `dst_out[0..d_out)`.
// `layer_tag` must match across all ranks for the same layer call.
// Returns 0 on success, non-zero on error.
LLAMA_API int llama_tp_overlap_execute(
        llama_tp_overlap_ctx      * ctx,
        size_t                           d_out,
        uint32_t                         layer_tag,
        llama_tp_compute_chunk_fn   compute_fn,
        void                           * user_ctx,
        float                          * dst_out);

// Copies cumulative telemetry into `out_stats`.
LLAMA_API void llama_tp_overlap_get_stats(
        const llama_tp_overlap_ctx * ctx,
        llama_tp_overlap_stats     * out_stats);

// Resets cumulative telemetry counters to zero.
LLAMA_API void llama_tp_overlap_reset_stats(
        llama_tp_overlap_ctx * ctx);

// ============================================================================
// Built-In In-Process Multi-Rank Loopback Transport (2, 3, 4+ ranks)
// ============================================================================

// Creates a thread-safe in-process loopback mesh for `world_size` ranks.
// `simulated_link_delay_us` optionally injects per-hop fabric latency (microseconds)
// to emulate USB4v2 / 100GbE / RDMA links in deterministic overlap tests (0 = none).
LLAMA_API llama_tp_loopback_mesh * llama_tp_loopback_create(
        int      world_size,
        uint64_t simulated_link_delay_us);

// Destroys a loopback mesh after all bound `llama_tp_overlap_ctx` instances are destroyed.
LLAMA_API void llama_tp_loopback_destroy(
        llama_tp_loopback_mesh * mesh);

// Binds `cfg->send_fn`, `cfg->recv_fn`, `cfg->abort_fn`, and `cfg->transport_ctx` for `rank` onto `mesh`.
// Returns 0 on success, non-zero on invalid rank or NULL arguments.
LLAMA_API int llama_tp_loopback_bind(
        llama_tp_loopback_mesh  * mesh,
        int                            rank,
        llama_tp_overlap_config * cfg);

// Marks `mesh` aborted and wakes all blocked send/recv waiters so they return an error immediately.
LLAMA_API void llama_tp_loopback_mesh_abort(
        struct llama_tp_loopback_mesh * mesh);

// Clears the abort flag and discards any stale buffered messages on `mesh` so it can be reused.
LLAMA_API void llama_tp_loopback_mesh_reset_abort(
        struct llama_tp_loopback_mesh * mesh);

#ifdef __cplusplus
} // extern "C"
#endif
