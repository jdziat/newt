#include "llama-tp-overlap.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using SteadyClock = std::chrono::steady_clock;

inline double elapsed_ms(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct LoopbackChannel {
    std::mutex                                      mtx;
    std::condition_variable                         cv;
    std::unordered_map<uint32_t, std::vector<uint8_t>> msgs;
};

struct LoopbackEndpoint {
    llama_tp_loopback_mesh * mesh = nullptr;
    int                           rank = 0;
};

struct ChunkJob {
    int      slot     = 0;
    size_t   count    = 0;
    uint32_t base_tag = 0;
    float  * dst_ptr  = nullptr;
};

} // namespace

struct llama_tp_loopback_mesh {
    int                                          world_size = 0;
    uint64_t                                     link_delay_us = 0;
    std::atomic<bool>                            aborted{ false };
    std::vector<std::unique_ptr<LoopbackChannel>> channels; // [src * world_size + dst]
    std::vector<LoopbackEndpoint>                endpoints;
};

namespace {

int loopback_send_cb(
        void       * transport_ctx,
        int          dst_rank,
        uint32_t     tag,
        const void * buf,
        size_t       nbytes) {
    auto * ep = static_cast<LoopbackEndpoint *>(transport_ctx);
    if (!ep || !ep->mesh || dst_rank < 0 || dst_rank >= ep->mesh->world_size) {
        return -1;
    }
    if (ep->mesh->aborted.load(std::memory_order_acquire)) {
        return -1;
    }
    if (nbytes > 0 && !buf) {
        return -2;
    }
    const size_t ch_idx = static_cast<size_t>(ep->rank) * static_cast<size_t>(ep->mesh->world_size) +
                          static_cast<size_t>(dst_rank);
    LoopbackChannel & ch = *ep->mesh->channels[ch_idx];
    std::vector<uint8_t> payload(nbytes);
    if (nbytes > 0) {
        std::memcpy(payload.data(), buf, nbytes);
    }
    {
        std::lock_guard<std::mutex> lock(ch.mtx);
        if (ep->mesh->aborted.load(std::memory_order_acquire)) {
            return -1;
        }
        ch.msgs[tag] = std::move(payload);
    }
    ch.cv.notify_all();
    return 0;
}

int loopback_recv_cb(
        void     * transport_ctx,
        int        src_rank,
        uint32_t   tag,
        void     * buf,
        size_t     nbytes) {
    auto * ep = static_cast<LoopbackEndpoint *>(transport_ctx);
    if (!ep || !ep->mesh || src_rank < 0 || src_rank >= ep->mesh->world_size) {
        return -1;
    }
    if (ep->mesh->aborted.load(std::memory_order_acquire)) {
        return -1;
    }
    if (nbytes > 0 && !buf) {
        return -2;
    }
    if (ep->mesh->link_delay_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(ep->mesh->link_delay_us));
        if (ep->mesh->aborted.load(std::memory_order_acquire)) {
            return -1;
        }
    }
    const size_t ch_idx = static_cast<size_t>(src_rank) * static_cast<size_t>(ep->mesh->world_size) +
                          static_cast<size_t>(ep->rank);
    LoopbackChannel & ch = *ep->mesh->channels[ch_idx];
    std::vector<uint8_t> payload;
    {
        std::unique_lock<std::mutex> lock(ch.mtx);
        ch.cv.wait(lock, [&]() {
            return ep->mesh->aborted.load(std::memory_order_acquire) ||
                   ch.msgs.find(tag) != ch.msgs.end();
        });
        if (ep->mesh->aborted.load(std::memory_order_acquire)) {
            return -1;
        }
        auto it = ch.msgs.find(tag);
        payload = std::move(it->second);
        ch.msgs.erase(it);
    }
    if (payload.size() != nbytes) {
        return -3;
    }
    if (nbytes > 0) {
        std::memcpy(buf, payload.data(), nbytes);
    }
    return 0;
}

void loopback_abort_cb(void * transport_ctx) {
    auto * ep = static_cast<LoopbackEndpoint *>(transport_ctx);
    if (ep && ep->mesh) {
        llama_tp_loopback_mesh_abort(ep->mesh);
    }
}

// Deadlock-free bidirectional step exchange between `next_rank` and `prev_rank` for any P >= 2.
// Even ranks send first then receive; odd ranks receive first then send (proven deadlock-free
// for both even and odd world sizes, including P = 2, 3, 4 on synchronous or buffered transports).
int exchange_ring_step(
        const llama_tp_overlap_config & cfg,
        int                                  next_rank,
        int                                  prev_rank,
        uint32_t                             tag,
        const float                        * send_ptr,
        size_t                               send_count,
        float                              * recv_ptr,
        size_t                               recv_count) {
    const size_t send_bytes = send_count * sizeof(float);
    const size_t recv_bytes = recv_count * sizeof(float);
    if ((cfg.rank & 1) == 0) {
        int rc = cfg.send_fn(cfg.transport_ctx, next_rank, tag, send_ptr, send_bytes);
        if (rc != 0) {
            return rc;
        }
        return cfg.recv_fn(cfg.transport_ctx, prev_rank, tag, recv_ptr, recv_bytes);
    }
    int rc = cfg.recv_fn(cfg.transport_ctx, prev_rank, tag, recv_ptr, recv_bytes);
    if (rc != 0) {
        return rc;
    }
    return cfg.send_fn(cfg.transport_ctx, next_rank, tag, send_ptr, send_bytes);
}

// Direct pairwise sum-reduce fallback (used for DIRECT mode without `allreduce_fn`, or tiny chunks < P).
int direct_pairwise_allreduce(
        const llama_tp_overlap_config & cfg,
        uint32_t                             base_tag,
        const float                        * in_buf,
        float                              * out_buf,
        std::vector<float>                 & tmp_recv,
        size_t                               count,
        uint64_t                           & bytes_out) {
    const int P = cfg.world_size;
    std::memcpy(out_buf, in_buf, count * sizeof(float));
    if (P <= 1 || count == 0) {
        return 0;
    }
    if (tmp_recv.size() < count) {
        tmp_recv.resize(count);
    }
    const size_t nbytes = count * sizeof(float);
    // Deadlock-free circle-method (Berger) round-robin pairwise tournament schedule for all P >= 2
    // (both even and odd). Pads odd P with dummy bye rank P so N is even, then runs N - 1 rounds
    // where every active pair (u, v) satisfies partner(partner(u, r), r) == u and strictly one
    // side (rank < peer) sends first while the other (rank > peer) receives first.
    const int N = (P % 2 == 0) ? P : (P + 1);
    const int M = N - 1;
    for (int r = 0; r < M; ++r) {
        int peer = -1;
        if (cfg.rank == M) {
            peer = r;
        } else if (cfg.rank == r) {
            peer = M;
        } else {
            peer = (2 * r + M - cfg.rank) % M;
        }
        if (peer < 0 || peer >= P) {
            continue; // bye round for odd P
        }
        const uint32_t tag = base_tag + static_cast<uint32_t>(r);
        int rc = 0;
        if (cfg.rank < peer) {
            rc = cfg.send_fn(cfg.transport_ctx, peer, tag, in_buf, nbytes);
            if (rc == 0) {
                rc = cfg.recv_fn(cfg.transport_ctx, peer, tag, tmp_recv.data(), nbytes);
            }
        } else {
            rc = cfg.recv_fn(cfg.transport_ctx, peer, tag, tmp_recv.data(), nbytes);
            if (rc == 0) {
                rc = cfg.send_fn(cfg.transport_ctx, peer, tag, in_buf, nbytes);
            }
        }
        if (rc != 0) {
            return rc;
        }
        for (size_t i = 0; i < count; ++i) {
            out_buf[i] += tmp_recv[i];
        }
        bytes_out += static_cast<uint64_t>(nbytes);
    }
    return 0;
}

// Bandwidth-optimal Ring-AllReduce (ReduceScatter + AllGather) across P ranks.
// Traffic per rank: 2 * (P - 1) / P * count * sizeof(float) bytes.
int ring_allreduce(
        const llama_tp_overlap_config & cfg,
        uint32_t                             base_tag,
        float                              * data,
        std::vector<float>                 & recv_scratch,
        size_t                               count,
        uint64_t                           & bytes_out) {
    const int P = cfg.world_size;
    if (P <= 1 || count == 0) {
        return 0;
    }
    if (count < static_cast<size_t>(P)) {
        std::vector<float> local_copy(data, data + count);
        return direct_pairwise_allreduce(cfg, base_tag, local_copy.data(), data, recv_scratch, count, bytes_out);
    }

    const int next_rank = (cfg.rank + 1) % P;
    const int prev_rank = (cfg.rank - 1 + P) % P;

    auto slice_off = [P, count](int s) -> size_t {
        return (static_cast<size_t>(s) * count) / static_cast<size_t>(P);
    };
    auto slice_len = [&](int s) -> size_t {
        return slice_off(s + 1) - slice_off(s);
    };

    const size_t max_slice = (count + static_cast<size_t>(P) - 1) / static_cast<size_t>(P);
    if (recv_scratch.size() < max_slice) {
        recv_scratch.resize(max_slice);
    }

    // Phase 1: ReduceScatter (P - 1 ring steps).
    for (int step = 0; step < P - 1; ++step) {
        const int    send_s   = (cfg.rank - step + P) % P;
        const int    recv_s   = (cfg.rank - step - 1 + P) % P;
        const size_t s_off    = slice_off(send_s);
        const size_t s_len    = slice_len(send_s);
        const size_t r_off    = slice_off(recv_s);
        const size_t r_len    = slice_len(recv_s);
        const uint32_t tag    = base_tag + static_cast<uint32_t>(step);

        const int rc = exchange_ring_step(
            cfg, next_rank, prev_rank, tag,
            data + s_off, s_len,
            recv_scratch.data(), r_len);
        if (rc != 0) {
            return rc;
        }
        for (size_t i = 0; i < r_len; ++i) {
            data[r_off + i] += recv_scratch[i];
        }
        bytes_out += static_cast<uint64_t>(s_len * sizeof(float));
    }

    // Phase 2: AllGather (P - 1 ring steps).
    for (int step = 0; step < P - 1; ++step) {
        const int    send_s   = (cfg.rank - step + 1 + P) % P;
        const int    recv_s   = (cfg.rank - step + P) % P;
        const size_t s_off    = slice_off(send_s);
        const size_t s_len    = slice_len(send_s);
        const size_t r_off    = slice_off(recv_s);
        const size_t r_len    = slice_len(recv_s);
        const uint32_t tag    = base_tag + static_cast<uint32_t>(P + step);

        const int rc = exchange_ring_step(
            cfg, next_rank, prev_rank, tag,
            data + s_off, s_len,
            data + r_off, r_len);
        if (rc != 0) {
            return rc;
        }
        bytes_out += static_cast<uint64_t>(s_len * sizeof(float));
    }

    return 0;
}

} // namespace

struct llama_tp_overlap_ctx {
    llama_tp_overlap_config cfg{};
    size_t                       max_chunk_elems = 0;

    // Double-buffered staging memory (2 slots: compute writes slot `c&1`, comm reduces `(c-1)&1`).
    std::vector<float>           stage_buf[2];
    std::vector<float>           comm_scratch;

    // Async comm thread state.
    std::thread                  comm_thread;
    std::mutex                   mtx;
    std::condition_variable      cv_comm;
    std::condition_variable      cv_main;
    std::deque<ChunkJob>         job_queue;
    bool                         slot_busy[2]    = { false, false };
    int                          pending_jobs    = 0;
    int                          last_comm_err   = 0;
    double                       call_comm_ms    = 0.0;
    uint64_t                     call_comm_bytes = 0;
    bool                         stop_worker     = false;
    std::atomic<bool>            abort_flag{ false };

    // Cumulative telemetry (protected by caller serialization / stats_mtx).
    mutable std::mutex           stats_mtx;
    llama_tp_overlap_stats  stats{};

    void trigger_abort_unlocked() {
        abort_flag.store(true, std::memory_order_release);
        if (cfg.abort_fn != nullptr) {
            cfg.abort_fn(cfg.transport_ctx);
        }
        cv_comm.notify_all();
        cv_main.notify_all();
    }

    int run_chunk_allreduce(int slot, size_t count, uint32_t base_tag, float * dst_ptr, uint64_t & bytes_out) {
        if (count == 0) {
            return 0;
        }
        float * src_buf = stage_buf[slot].data();
        if (cfg.world_size <= 1) {
            std::memcpy(dst_ptr, src_buf, count * sizeof(float));
            return 0;
        }
        if (cfg.reduce_mode == LLAMA_TP_REDUCE_DIRECT) {
            if (cfg.allreduce_fn != nullptr) {
                const int rc = cfg.allreduce_fn(cfg.transport_ctx, base_tag, src_buf, dst_ptr, count);
                if (rc == 0) {
                    const double factor = 2.0 * static_cast<double>(cfg.world_size - 1) / static_cast<double>(cfg.world_size);
                    bytes_out += static_cast<uint64_t>(factor * static_cast<double>(count * sizeof(float)));
                }
                return rc;
            }
            return direct_pairwise_allreduce(cfg, base_tag, src_buf, dst_ptr, comm_scratch, count, bytes_out);
        }

        // Default: Ring-AllReduce in-place on staging slot, then copy finalized global sum to dst_ptr.
        const int rc = ring_allreduce(cfg, base_tag, src_buf, comm_scratch, count, bytes_out);
        if (rc == 0) {
            std::memcpy(dst_ptr, src_buf, count * sizeof(float));
        }
        return rc;
    }

    void comm_worker_loop() {
        for (;;) {
            ChunkJob job{};
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv_comm.wait(lock, [&]() { return stop_worker || !job_queue.empty(); });
                if (stop_worker && job_queue.empty()) {
                    return;
                }
                job = job_queue.front();
                job_queue.pop_front();
            }

            uint64_t chunk_bytes = 0;
            double   dt_ms       = 0.0;
            int      rc          = 0;
            if (abort_flag.load(std::memory_order_acquire)) {
                rc = -1;
            } else {
                const auto t0 = SteadyClock::now();
                rc = run_chunk_allreduce(job.slot, job.count, job.base_tag, job.dst_ptr, chunk_bytes);
                const auto t1 = SteadyClock::now();
                dt_ms = elapsed_ms(t0, t1);
            }

            if (rc != 0) {
                {
                    std::lock_guard<std::mutex> lock(mtx);
                    if (last_comm_err == 0) {
                        last_comm_err = rc;
                    }
                }
                // Signal abort BEFORE decrementing pending_jobs so llama_tp_overlap_execute
                // cannot return and start a subsequent call while this abort is still firing.
                trigger_abort_unlocked();
            }
            {
                std::lock_guard<std::mutex> lock(mtx);
                if (rc != 0) {
                    while (!job_queue.empty()) {
                        const ChunkJob dropped = job_queue.front();
                        job_queue.pop_front();
                        slot_busy[dropped.slot] = false;
                        pending_jobs -= 1;
                    }
                }
                call_comm_ms    += dt_ms;
                call_comm_bytes += chunk_bytes;
                slot_busy[job.slot] = false;
                pending_jobs -= 1;
            }
            cv_main.notify_all();
        }
    }
};

extern "C" {

llama_tp_overlap_config llama_tp_overlap_default_config(
        int    rank,
        int    world_size,
        size_t max_d_out) {
    llama_tp_overlap_config cfg{};
    cfg.rank            = rank;
    cfg.world_size      = world_size;
    cfg.n_chunks        = 4;
    cfg.max_d_out       = max_d_out;
    cfg.reduce_mode     = LLAMA_TP_REDUCE_RING;
    cfg.send_fn         = nullptr;
    cfg.recv_fn         = nullptr;
    cfg.allreduce_fn    = nullptr;
    cfg.abort_fn        = nullptr;
    cfg.transport_ctx   = nullptr;
    cfg.disable_overlap = false;
    return cfg;
}

llama_tp_overlap_ctx * llama_tp_overlap_create(
        const llama_tp_overlap_config * cfg) {
    if (!cfg) {
        return nullptr;
    }
    if (cfg->world_size < 1 || cfg->rank < 0 || cfg->rank >= cfg->world_size) {
        return nullptr;
    }
    if (cfg->max_d_out == 0) {
        return nullptr;
    }
    if (cfg->n_chunks < LLAMA_TP_OVERLAP_MIN_CHUNKS ||
        cfg->n_chunks > LLAMA_TP_OVERLAP_MAX_CHUNKS) {
        return nullptr;
    }
    if (cfg->world_size > 1) {
        const bool has_p2p    = (cfg->send_fn != nullptr && cfg->recv_fn != nullptr);
        const bool has_direct = (cfg->reduce_mode == LLAMA_TP_REDUCE_DIRECT && cfg->allreduce_fn != nullptr);
        if (!has_p2p && !has_direct) {
            return nullptr;
        }
    }

    auto * ctx = new llama_tp_overlap_ctx();
    ctx->cfg = *cfg;
    ctx->max_chunk_elems = (cfg->max_d_out + static_cast<size_t>(cfg->n_chunks) - 1) /
                           static_cast<size_t>(cfg->n_chunks);
    ctx->stage_buf[0].resize(ctx->max_chunk_elems, 0.0f);
    ctx->stage_buf[1].resize(ctx->max_chunk_elems, 0.0f);
    ctx->comm_scratch.resize(ctx->max_chunk_elems, 0.0f);

    if (cfg->world_size > 1 && !cfg->disable_overlap) {
        ctx->comm_thread = std::thread(&llama_tp_overlap_ctx::comm_worker_loop, ctx);
    }
    return ctx;
}

void llama_tp_overlap_destroy(llama_tp_overlap_ctx * ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->comm_thread.joinable()) {
        bool need_abort = false;
        {
            std::lock_guard<std::mutex> lock(ctx->mtx);
            ctx->stop_worker = true;
            while (!ctx->job_queue.empty()) {
                const ChunkJob dropped = ctx->job_queue.front();
                ctx->job_queue.pop_front();
                ctx->slot_busy[dropped.slot] = false;
                ctx->pending_jobs -= 1;
            }
            need_abort = (ctx->pending_jobs > 0) ||
                         ctx->abort_flag.load(std::memory_order_acquire) ||
                         (ctx->last_comm_err != 0);
        }
        if (need_abort) {
            ctx->trigger_abort_unlocked();
        } else {
            ctx->cv_comm.notify_all();
        }
        ctx->comm_thread.join();
    }
    delete ctx;
}

int llama_tp_overlap_execute(
        llama_tp_overlap_ctx      * ctx,
        size_t                           d_out,
        uint32_t                         layer_tag,
        llama_tp_compute_chunk_fn   compute_fn,
        void                           * user_ctx,
        float                          * dst_out) {
    if (!ctx || !compute_fn || !dst_out || d_out == 0 || d_out > ctx->cfg.max_d_out) {
        return -1;
    }

    const int n_chunks = ctx->cfg.n_chunks;
    const size_t base_chunk = d_out / static_cast<size_t>(n_chunks);
    const size_t rem_chunk  = d_out % static_cast<size_t>(n_chunks);
    const bool use_async    = (ctx->cfg.world_size > 1) && !ctx->cfg.disable_overlap && ctx->comm_thread.joinable();

    const uint32_t tag_stride = static_cast<uint32_t>(std::max(32, ctx->cfg.world_size * 4));
    const uint32_t layer_base = layer_tag * static_cast<uint32_t>(n_chunks) * tag_stride;

    double   call_compute_ms = 0.0;
    double   call_comm_ms    = 0.0;
    uint64_t call_bytes      = 0;
    int      err             = 0;

    ctx->abort_flag.store(false, std::memory_order_release);
    if (use_async) {
        std::lock_guard<std::mutex> lock(ctx->mtx);
        ctx->last_comm_err   = 0;
        ctx->call_comm_ms    = 0.0;
        ctx->call_comm_bytes = 0;
    }

    const auto t_wall0 = SteadyClock::now();

    size_t offset = 0;
    uint64_t executed_chunks = 0;
    for (int c = 0; c < n_chunks; ++c) {
        const size_t count = base_chunk + (static_cast<size_t>(c) < rem_chunk ? 1u : 0u);
        if (count == 0) {
            continue;
        }
        ++executed_chunks;
        const int      slot      = c & 1;
        const uint32_t chunk_tag = layer_base + static_cast<uint32_t>(c) * tag_stride;

        if (use_async) {
            // Wait until staging buffer `slot` has been drained by the async comm thread.
            std::unique_lock<std::mutex> lock(ctx->mtx);
            ctx->cv_main.wait(lock, [&]() {
                return !ctx->slot_busy[slot] || ctx->abort_flag.load(std::memory_order_acquire);
            });
            if (ctx->last_comm_err != 0 || ctx->abort_flag.load(std::memory_order_acquire)) {
                err = (ctx->last_comm_err != 0) ? ctx->last_comm_err : -1;
                break;
            }
            ctx->slot_busy[slot] = true;
        }

        // Execute local MoE Down compute for chunk `c` concurrently with comm(c - 1).
        const auto tc0 = SteadyClock::now();
        const int comp_rc = compute_fn(user_ctx, c, offset, count, ctx->stage_buf[slot].data());
        const auto tc1 = SteadyClock::now();
        call_compute_ms += elapsed_ms(tc0, tc1);

        if (comp_rc != 0) {
            err = comp_rc;
            if (use_async) {
                std::lock_guard<std::mutex> lock(ctx->mtx);
                ctx->slot_busy[slot] = false;
                while (!ctx->job_queue.empty()) {
                    const ChunkJob dropped = ctx->job_queue.front();
                    ctx->job_queue.pop_front();
                    ctx->slot_busy[dropped.slot] = false;
                    ctx->pending_jobs -= 1;
                }
            }
            ctx->trigger_abort_unlocked();
            break;
        }

        if (use_async) {
            bool already_aborted = false;
            {
                std::lock_guard<std::mutex> lock(ctx->mtx);
                if (ctx->last_comm_err != 0 || ctx->abort_flag.load(std::memory_order_acquire)) {
                    ctx->slot_busy[slot] = false;
                    err = (ctx->last_comm_err != 0) ? ctx->last_comm_err : -1;
                    already_aborted = true;
                } else {
                    ctx->pending_jobs += 1;
                    ctx->job_queue.push_back(ChunkJob{ slot, count, chunk_tag, dst_out + offset });
                }
            }
            if (already_aborted) {
                break;
            }
            ctx->cv_comm.notify_one();
        } else {
            uint64_t cbytes = 0;
            const auto tm0 = SteadyClock::now();
            const int comm_rc = ctx->run_chunk_allreduce(slot, count, chunk_tag, dst_out + offset, cbytes);
            const auto tm1 = SteadyClock::now();
            call_comm_ms += elapsed_ms(tm0, tm1);
            call_bytes   += cbytes;
            if (comm_rc != 0) {
                err = comm_rc;
                ctx->trigger_abort_unlocked();
                break;
            }
        }

        offset += count;
    }

    if (use_async) {
        std::unique_lock<std::mutex> lock(ctx->mtx);
        ctx->cv_main.wait(lock, [&]() { return ctx->pending_jobs == 0; });
        call_comm_ms = ctx->call_comm_ms;
        call_bytes   = ctx->call_comm_bytes;
        if (err == 0 && ctx->last_comm_err != 0) {
            err = ctx->last_comm_err;
        }
    }

    const auto t_wall1 = SteadyClock::now();
    const double call_wall_ms = elapsed_ms(t_wall0, t_wall1);

    if (err == 0) {
        std::lock_guard<std::mutex> lock(ctx->stats_mtx);
        ctx->stats.n_calls            += 1;
        ctx->stats.n_chunks_total     += executed_chunks;
        ctx->stats.bytes_communicated += call_bytes;
        ctx->stats.compute_ms         += call_compute_ms;
        ctx->stats.comm_ms            += call_comm_ms;
        ctx->stats.wall_ms            += call_wall_ms;
        const double total_overlap = (ctx->stats.compute_ms + ctx->stats.comm_ms) - ctx->stats.wall_ms;
        ctx->stats.overlapped_ms      = total_overlap > 0.0 ? total_overlap : 0.0;
        ctx->stats.effective_bw_gbps  = (ctx->stats.comm_ms > 0.0)
            ? (static_cast<double>(ctx->stats.bytes_communicated) / (ctx->stats.comm_ms * 1e6))
            : 0.0;
    }

    return err;
}

void llama_tp_overlap_get_stats(
        const llama_tp_overlap_ctx * ctx,
        llama_tp_overlap_stats     * out_stats) {
    if (!ctx || !out_stats) {
        return;
    }
    std::lock_guard<std::mutex> lock(ctx->stats_mtx);
    *out_stats = ctx->stats;
}

void llama_tp_overlap_reset_stats(llama_tp_overlap_ctx * ctx) {
    if (!ctx) {
        return;
    }
    std::lock_guard<std::mutex> lock(ctx->stats_mtx);
    ctx->stats = llama_tp_overlap_stats{};
}

llama_tp_loopback_mesh * llama_tp_loopback_create(
        int      world_size,
        uint64_t simulated_link_delay_us) {
    if (world_size < 1) {
        return nullptr;
    }
    auto * mesh = new llama_tp_loopback_mesh();
    mesh->world_size    = world_size;
    mesh->link_delay_us = simulated_link_delay_us;
    const size_t n_ch = static_cast<size_t>(world_size) * static_cast<size_t>(world_size);
    mesh->channels.reserve(n_ch);
    for (size_t i = 0; i < n_ch; ++i) {
        mesh->channels.emplace_back(std::make_unique<LoopbackChannel>());
    }
    mesh->endpoints.resize(static_cast<size_t>(world_size));
    for (int r = 0; r < world_size; ++r) {
        mesh->endpoints[static_cast<size_t>(r)] = LoopbackEndpoint{ mesh, r };
    }
    return mesh;
}

void llama_tp_loopback_destroy(llama_tp_loopback_mesh * mesh) {
    delete mesh;
}

int llama_tp_loopback_bind(
        llama_tp_loopback_mesh  * mesh,
        int                            rank,
        llama_tp_overlap_config * cfg) {
    if (!mesh || !cfg || rank < 0 || rank >= mesh->world_size) {
        return -1;
    }
    cfg->rank          = rank;
    cfg->world_size    = mesh->world_size;
    cfg->send_fn       = &loopback_send_cb;
    cfg->recv_fn       = &loopback_recv_cb;
    cfg->abort_fn      = &loopback_abort_cb;
    cfg->transport_ctx = &mesh->endpoints[static_cast<size_t>(rank)];
    return 0;
}

void llama_tp_loopback_mesh_abort(struct llama_tp_loopback_mesh * mesh) {
    if (!mesh) {
        return;
    }
    mesh->aborted.store(true, std::memory_order_release);
    for (auto & ch_ptr : mesh->channels) {
        if (ch_ptr) {
            std::lock_guard<std::mutex> lock(ch_ptr->mtx);
            ch_ptr->cv.notify_all();
        }
    }
}

void llama_tp_loopback_mesh_reset_abort(struct llama_tp_loopback_mesh * mesh) {
    if (!mesh) {
        return;
    }
    for (auto & ch_ptr : mesh->channels) {
        if (ch_ptr) {
            std::lock_guard<std::mutex> lock(ch_ptr->mtx);
            ch_ptr->msgs.clear();
        }
    }
    mesh->aborted.store(false, std::memory_order_release);
}

} // extern "C"
