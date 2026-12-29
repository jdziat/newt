// Cooperative AMD Strix Halo XDNA2 NPU + KILN0 iGPU Hybrid Engine
//
// Zero-copy DMA-BUF handle bridge (/dev/kfd <-> /dev/accel/accel0 via kiln_hetero),
// LPDDR5X bandwidth-aware arbiter, bounded async draft step queue, prefill projection
// offload, SLKP 3-layer lookahead + DC-Box Super-Box dot scoring, and honest telemetry.

#include "llama-npu-coop.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(LLAMA_HAVE_KILN_NPU) && LLAMA_HAVE_KILN_NPU
#include <kiln/gpu.h>
#include <kiln/hetero.h>
#include <kiln/npu.h>
#endif

namespace {

constexpr size_t   COOP_DEFAULT_SRAM_BUDGET_BYTES = 4ULL * 1024ULL * 1024ULL; // 4 MiB AIE2P L2 SRAM
constexpr uint32_t COOP_DEFAULT_MAX_QUEUE_DEPTH   = 16u;
constexpr uint32_t COOP_HARD_MAX_QUEUE_DEPTH      = 256u;
constexpr size_t   COOP_DEFAULT_MAX_DMABUF_BYTES  = 512ULL * 1024ULL * 1024ULL;
constexpr int32_t  COOP_MAX_SLKP_LOOKAHEAD        = 8;

static inline bool safe_mul_sz(size_t a, size_t b, size_t * out) {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static inline bool safe_add_sz(size_t a, size_t b, size_t * out) {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return false;
    }
    *out = a + b;
    return true;
}

static bool compute_weight_bytes(
        int64_t N, int64_t K, enum ggml_npu_kiln_weight_dtype dtype, size_t * out_bytes) {
    if (N <= 0 || K <= 0) {
        return false;
    }
    const size_t n = static_cast<size_t>(N);
    const size_t k = static_cast<size_t>(K);
    size_t elems = 0u;
    size_t bytes = 0u;
    switch (dtype) {
        case GGML_NPU_KILN_W_FP32:
            if (!safe_mul_sz(n, k, &elems) || !safe_mul_sz(elems, sizeof(float), &bytes)) return false;
            *out_bytes = bytes;
            return true;
        case GGML_NPU_KILN_W_BF16:
            if (!safe_mul_sz(n, k, &elems) || !safe_mul_sz(elems, sizeof(uint16_t), &bytes)) return false;
            *out_bytes = bytes;
            return true;
        case GGML_NPU_KILN_W_INT8: {
            size_t scale_bytes = 0u;
            if (!safe_mul_sz(n, k, &bytes) || !safe_mul_sz(n, sizeof(float), &scale_bytes) ||
                !safe_add_sz(bytes, scale_bytes, out_bytes)) {
                return false;
            }
            return true;
        }
        case GGML_NPU_KILN_W_INT4: {
            const size_t row_bytes = (k + 1u) / 2u;
            size_t scale_bytes = 0u;
            if (!safe_mul_sz(n, row_bytes, &bytes) || !safe_mul_sz(n, sizeof(float), &scale_bytes) ||
                !safe_add_sz(bytes, scale_bytes, out_bytes)) {
                return false;
            }
            return true;
        }
    }
    return false;
}

static bool compute_act_bytes(
        int64_t M, int64_t K, enum ggml_npu_kiln_act_dtype dtype, size_t * out_bytes) {
    if (M <= 0 || K <= 0) {
        return false;
    }
    size_t elems = 0u;
    const size_t elem_sz = (dtype == GGML_NPU_KILN_ACT_BF16) ? sizeof(uint16_t) : sizeof(float);
    if (!safe_mul_sz(static_cast<size_t>(M), static_cast<size_t>(K), &elems) ||
        !safe_mul_sz(elems, elem_sz, out_bytes)) {
        return false;
    }
    return true;
}

static inline float act_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float act_gelu(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}

static const char * workload_name(enum llama_npu_workload_kind kind) {
    switch (kind) {
        case LLAMA_NPU_WORKLOAD_DRAFT_STEP:   return "draft_step";
        case LLAMA_NPU_WORKLOAD_PREFILL_PROJ: return "prefill_proj";
        case LLAMA_NPU_WORKLOAD_SLKP_DCBOX:   return "slkp_dcbox";
        case LLAMA_NPU_WORKLOAD_IDLE:
        default:                                   return "idle";
    }
}

enum dmabuf_backing_kind {
    DMABUF_BACKING_HOST_PINNED = 0,
    DMABUF_BACKING_HETERO      = 1,
    DMABUF_BACKING_NPU_IMPORT  = 2,
};

struct dmabuf_backing {
    enum dmabuf_backing_kind kind   = DMABUF_BACKING_HOST_PINNED;
    void *                   host   = nullptr;
    size_t                   alloc_bytes = 0u;
    bool                     mlocked     = false;
#if defined(LLAMA_HAVE_KILN_NPU) && LLAMA_HAVE_KILN_NPU
    kiln_hetero_buffer *     hetero_buf  = nullptr;
    kiln_npu_buffer *        npu_buf     = nullptr;
#endif
};

struct coop_future_state {
    std::mutex              mu;
    std::condition_variable cv;
    bool                    ready   = false;
    int                     status  = LLAMA_NPU_COOP_OK;
    bool                    used_hw = false;
};

struct draft_job {
    struct llama_npu_draft_step_params params = {};
    std::shared_ptr<coop_future_state>      state;
};

struct active_workload_guard {
    std::atomic<int> & slot;
    explicit active_workload_guard(std::atomic<int> & s, enum llama_npu_workload_kind w) : slot(s) {
        slot.store(static_cast<int>(w), std::memory_order_relaxed);
    }
    ~active_workload_guard() {
        slot.store(static_cast<int>(LLAMA_NPU_WORKLOAD_IDLE), std::memory_order_relaxed);
    }
};

} // namespace

struct llama_npu_coop_future {
    std::shared_ptr<coop_future_state> state;
};

struct llama_npu_coop_engine {
    ggml_backend_t npu_backend = nullptr;
    struct ggml_npu_kiln_device_info dev_info = {};

#if defined(LLAMA_HAVE_KILN_NPU) && LLAMA_HAVE_KILN_NPU
    kiln_hetero * hetero = nullptr;
#endif
    bool dmabuf_bridge_ready = false;

    size_t   sram_budget_bytes = COOP_DEFAULT_SRAM_BUDGET_BYTES;
    uint32_t max_queue_depth   = COOP_DEFAULT_MAX_QUEUE_DEPTH;
    size_t   max_dmabuf_bytes  = COOP_DEFAULT_MAX_DMABUF_BYTES;

    std::atomic<int>      igpu_phase{static_cast<int>(LLAMA_IGPU_PHASE_COMPUTE_OR_IDLE)};
    std::atomic<int>      active_workload{static_cast<int>(LLAMA_NPU_WORKLOAD_IDLE)};
    std::atomic<uint64_t> arbiter_deferrals{0u};

    std::chrono::steady_clock::time_point created_at = std::chrono::steady_clock::now();

    // Bounded async draft worker queue
    std::mutex              queue_mu;
    std::condition_variable queue_cv;
    std::deque<draft_job>   queue;
    bool                    shutting_down = false;
    std::thread             worker_thread;

    // Serializes DMABUF alloc/free on hetero handle
    std::mutex hetero_mu;
};

static int execute_draft_step_sync(
        llama_npu_coop_engine * engine,
        const struct llama_npu_draft_step_params & p,
        bool * out_used_hw) {
    active_workload_guard guard(engine->active_workload, LLAMA_NPU_WORKLOAD_DRAFT_STEP);

    const float * act_ptr = p.x_in;
    std::vector<float> normed;
    bool any_hw = false;

    if (p.norm_weight != nullptr) {
        size_t mk = 0u;
        if (!safe_mul_sz(static_cast<size_t>(p.M), static_cast<size_t>(p.K), &mk)) {
            return -EOVERFLOW;
        }
        normed.resize(mk);
        const float eps = (p.rms_eps > 0.0f) ? p.rms_eps : 1e-5f;
        bool norm_hw = false;
        const int rc = ggml_backend_npu_kiln_rmsnorm(
                engine->npu_backend, p.M, p.K, p.x_in, p.norm_weight, eps, normed.data(), &norm_hw);
        if (rc != 0) {
            return rc;
        }
        any_hw = any_hw || norm_hw;
        act_ptr = normed.data();
    }

    bool gemm_hw = false;
    const int rc = ggml_backend_npu_kiln_gemm(
            engine->npu_backend, p.M, p.N, p.K,
            act_ptr, GGML_NPU_KILN_ACT_FP32,
            p.w_data, p.w_dtype, p.w_scales, p.bias,
            p.y_out, &gemm_hw);
    if (rc != 0) {
        return rc;
    }
    any_hw = any_hw || gemm_hw;

    if (p.activation != LLAMA_NPU_ACT_NONE) {
        const size_t total = static_cast<size_t>(p.M) * static_cast<size_t>(p.N);
        if (p.activation == LLAMA_NPU_ACT_SILU) {
            for (size_t i = 0u; i < total; ++i) {
                p.y_out[i] = act_silu(p.y_out[i]);
            }
        } else if (p.activation == LLAMA_NPU_ACT_GELU) {
            for (size_t i = 0u; i < total; ++i) {
                p.y_out[i] = act_gelu(p.y_out[i]);
            }
        }
    }

    if (out_used_hw) {
        *out_used_hw = any_hw;
    }
    return LLAMA_NPU_COOP_OK;
}

static void worker_loop(llama_npu_coop_engine * engine) {
    for (;;) {
        draft_job job;
        {
            std::unique_lock<std::mutex> lock(engine->queue_mu);
            engine->queue_cv.wait(lock, [engine]() {
                return engine->shutting_down || !engine->queue.empty();
            });
            if (engine->shutting_down && engine->queue.empty()) {
                return;
            }
            if (engine->queue.empty()) {
                continue;
            }
            job = std::move(engine->queue.front());
            engine->queue.pop_front();
        }

        bool used_hw = false;
        const int rc = execute_draft_step_sync(engine, job.params, &used_hw);

        {
            std::lock_guard<std::mutex> lock(job.state->mu);
            job.state->status  = rc;
            job.state->used_hw = used_hw;
            job.state->ready   = true;
        }
        job.state->cv.notify_all();
    }
}

// ============================================================================
// Public C API
// ============================================================================

struct llama_npu_coop_config llama_npu_coop_default_config(void) {
    struct llama_npu_coop_config cfg = {};
    cfg.gpu_device_path   = nullptr;
    cfg.npu_device_path   = nullptr;
    cfg.sram_budget_bytes = 0u; // auto
    cfg.max_queue_depth   = COOP_DEFAULT_MAX_QUEUE_DEPTH;
    cfg.max_dmabuf_bytes  = COOP_DEFAULT_MAX_DMABUF_BYTES;
    cfg.enable_dmabuf     = true;
    return cfg;
}

struct llama_npu_coop_engine * llama_npu_coop_create(
        const struct llama_npu_coop_config * config) {
    const struct llama_npu_coop_config cfg = config ? *config : llama_npu_coop_default_config();

    auto * engine = new (std::nothrow) llama_npu_coop_engine();
    if (!engine) {
        return nullptr;
    }

    engine->npu_backend = ggml_backend_npu_kiln_init(cfg.npu_device_path);
    if (!engine->npu_backend) {
        delete engine;
        return nullptr;
    }

    (void) ggml_backend_npu_kiln_get_info(engine->npu_backend, &engine->dev_info);

    // Determine AIE2P SRAM budget for LPDDR5X bandwidth arbiter.
    if (cfg.sram_budget_bytes > 0u) {
        engine->sram_budget_bytes = cfg.sram_budget_bytes;
    } else if (engine->dev_info.npu_online && engine->dev_info.sram_total_bytes > 0u) {
        engine->sram_budget_bytes = static_cast<size_t>(engine->dev_info.sram_total_bytes);
    } else {
        engine->sram_budget_bytes = COOP_DEFAULT_SRAM_BUDGET_BYTES;
    }

    engine->max_queue_depth = cfg.max_queue_depth > 0u
                            ? std::min<uint32_t>(cfg.max_queue_depth, COOP_HARD_MAX_QUEUE_DEPTH)
                            : COOP_DEFAULT_MAX_QUEUE_DEPTH;

    engine->max_dmabuf_bytes = cfg.max_dmabuf_bytes > 0u
                             ? cfg.max_dmabuf_bytes
                             : COOP_DEFAULT_MAX_DMABUF_BYTES;

#if defined(LLAMA_HAVE_KILN_NPU) && LLAMA_HAVE_KILN_NPU
    if (cfg.enable_dmabuf && engine->dev_info.npu_online) {
        const char * gnode = (cfg.gpu_device_path && cfg.gpu_device_path[0]) ? cfg.gpu_device_path : nullptr;
        const char * nnode = (cfg.npu_device_path && cfg.npu_device_path[0]) ? cfg.npu_device_path : nullptr;
        if (kiln_hetero_open(&engine->hetero, gnode, nnode, KILN_HETERO_REQUIRE_BOTH) == 0 &&
            engine->hetero != nullptr) {
            // Probe a single 4 KiB shared buffer to verify kernel DMA-BUF export/import actually works.
            kiln_hetero_buffer * probe_buf = nullptr;
            if (kiln_hetero_buffer_alloc(engine->hetero, 4096u, KILN_HETERO_BUF_SHARED, &probe_buf) == 0 &&
                probe_buf != nullptr) {
                const uint64_t gva = kiln_hetero_buffer_gpu_address(probe_buf);
                const uint64_t nva = kiln_hetero_buffer_npu_address(probe_buf);
                engine->dmabuf_bridge_ready = (gva != 0u && nva != 0u);
                kiln_hetero_buffer_free(probe_buf);
            }
        }
    }
#endif

    engine->worker_thread = std::thread(worker_loop, engine);
    return engine;
}

void llama_npu_coop_destroy(struct llama_npu_coop_engine * engine) {
    if (!engine) {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(engine->queue_mu);
        engine->shutting_down = true;
        while (!engine->queue.empty()) {
            draft_job cancelled = std::move(engine->queue.front());
            engine->queue.pop_front();
            {
                std::lock_guard<std::mutex> fl(cancelled.state->mu);
                cancelled.state->status  = LLAMA_NPU_COOP_CANCELLED;
                cancelled.state->used_hw = false;
                cancelled.state->ready   = true;
            }
            cancelled.state->cv.notify_all();
        }
    }
    engine->queue_cv.notify_all();

    if (engine->worker_thread.joinable()) {
        engine->worker_thread.join();
    }

#if defined(LLAMA_HAVE_KILN_NPU) && LLAMA_HAVE_KILN_NPU
    {
        std::lock_guard<std::mutex> lock(engine->hetero_mu);
        if (engine->hetero) {
            kiln_hetero_close(engine->hetero);
            engine->hetero = nullptr;
        }
    }
#endif

    if (engine->npu_backend) {
        ggml_backend_free(engine->npu_backend);
        engine->npu_backend = nullptr;
    }

    delete engine;
}

int llama_npu_coop_dmabuf_alloc(
        struct llama_npu_coop_engine * engine,
        size_t                              size_bytes,
        struct llama_dmabuf_view *     out_view) {
    if (!out_view) {
        return -EINVAL;
    }
    std::memset(out_view, 0, sizeof(*out_view));
    out_view->dmabuf_fd = -1;

    if (!engine || size_bytes == 0u) {
        return -EINVAL;
    }
    if (size_bytes > engine->max_dmabuf_bytes || size_bytes > std::numeric_limits<size_t>::max() - 4096u) {
        return -EOVERFLOW;
    }

    auto * backing = new (std::nothrow) dmabuf_backing();
    if (!backing) {
        return -ENOMEM;
    }

#if defined(LLAMA_HAVE_KILN_NPU) && LLAMA_HAVE_KILN_NPU
    {
        std::lock_guard<std::mutex> lock(engine->hetero_mu);
        if (engine->hetero && engine->dmabuf_bridge_ready) {
            kiln_hetero_buffer * hbuf = nullptr;
            if (kiln_hetero_buffer_alloc(engine->hetero, size_bytes, KILN_HETERO_BUF_SHARED, &hbuf) == 0 &&
                hbuf != nullptr) {
                const uint64_t gva = kiln_hetero_buffer_gpu_address(hbuf);
                const uint64_t nva = kiln_hetero_buffer_npu_address(hbuf);
                void * host = kiln_hetero_buffer_host(hbuf);
                if (host != nullptr && gva != 0u && nva != 0u) {
                    int exported_fd = -1;
                    kiln_gpu_buffer * gbo = kiln_hetero_buffer_gpu(hbuf);
                    if (gbo) {
                        (void) kiln_gpu_buffer_export_dmabuf(gbo, &exported_fd);
                    }
                    backing->kind        = DMABUF_BACKING_HETERO;
                    backing->hetero_buf  = hbuf;
                    backing->host        = host;
                    backing->alloc_bytes = size_bytes;

                    out_view->host_ptr         = host;
                    out_view->size_bytes       = size_bytes;
                    out_view->dmabuf_fd        = exported_fd;
                    out_view->gpu_va           = gva;
                    out_view->npu_va           = nva;
                    out_view->zero_copy_active = true;
                    out_view->owns_allocation  = true;
                    out_view->internal_handle  = backing;
                    return LLAMA_NPU_COOP_OK;
                }
                kiln_hetero_buffer_free(hbuf);
            }
        }
    }
#endif

    // Clean pinned-host fallback (zero_copy_active = false, reported honestly!).
    const size_t aligned_bytes = (size_bytes + 63u) & ~static_cast<size_t>(63u);
    void * ptr = nullptr;
    if (posix_memalign(&ptr, 64u, aligned_bytes) != 0 || !ptr) {
        delete backing;
        return -ENOMEM;
    }
    std::memset(ptr, 0, aligned_bytes);

    bool locked = false;
#if defined(__linux__)
    if (mlock(ptr, aligned_bytes) == 0) {
        locked = true;
    }
#endif

    backing->kind        = DMABUF_BACKING_HOST_PINNED;
    backing->host        = ptr;
    backing->alloc_bytes = aligned_bytes;
    backing->mlocked     = locked;

    out_view->host_ptr         = ptr;
    out_view->size_bytes       = size_bytes;
    out_view->dmabuf_fd        = -1;
    out_view->gpu_va           = 0u;
    out_view->npu_va           = 0u;
    out_view->zero_copy_active = false;
    out_view->owns_allocation  = true;
    out_view->internal_handle  = backing;
    return LLAMA_NPU_COOP_OK;
}

int llama_npu_coop_dmabuf_import_fd(
        struct llama_npu_coop_engine * engine,
        int                                 dmabuf_fd,
        size_t                              size_bytes,
        struct llama_dmabuf_view *     out_view) {
    if (!out_view) {
        return -EINVAL;
    }
    std::memset(out_view, 0, sizeof(*out_view));
    out_view->dmabuf_fd = -1;

    if (!engine || dmabuf_fd < 0 || size_bytes == 0u || size_bytes > engine->max_dmabuf_bytes) {
        return -EINVAL;
    }

#if defined(LLAMA_HAVE_KILN_NPU) && LLAMA_HAVE_KILN_NPU
    std::lock_guard<std::mutex> lock(engine->hetero_mu);
    kiln_npu * npu = engine->hetero ? kiln_hetero_npu(engine->hetero) : nullptr;
    if (!npu) {
        return -ENODEV;
    }

    kiln_npu_buffer * imported = nullptr;
    const int rc = kiln_npu_buffer_import_fd(npu, dmabuf_fd, &imported);
    if (rc != 0 || !imported) {
        return rc != 0 ? rc : -EIO;
    }

    auto * backing = new (std::nothrow) dmabuf_backing();
    if (!backing) {
        kiln_npu_buffer_destroy(imported);
        return -ENOMEM;
    }

    int dup_fd = -1;
#if defined(__linux__)
    dup_fd = fcntl(dmabuf_fd, F_DUPFD_CLOEXEC, 0);
#endif

    backing->kind        = DMABUF_BACKING_NPU_IMPORT;
    backing->npu_buf     = imported;
    backing->host        = kiln_npu_buffer_map(imported);
    backing->alloc_bytes = kiln_npu_buffer_size(imported);

    out_view->host_ptr         = backing->host;
    out_view->size_bytes       = size_bytes;
    out_view->dmabuf_fd        = dup_fd;
    out_view->gpu_va           = 0u;
    out_view->npu_va           = kiln_npu_buffer_device_address(imported);
    out_view->zero_copy_active = (out_view->npu_va != 0u);
    out_view->owns_allocation  = false;
    out_view->internal_handle  = backing;
    return LLAMA_NPU_COOP_OK;
#else
    return -ENODEV;
#endif
}

void llama_npu_coop_dmabuf_free(
        struct llama_npu_coop_engine * engine,
        struct llama_dmabuf_view *     view) {
    if (!view) {
        return;
    }

#if defined(__linux__)
    if (view->dmabuf_fd >= 0) {
        close(view->dmabuf_fd);
    }
#endif

    auto * backing = static_cast<dmabuf_backing *>(view->internal_handle);
    if (backing) {
        switch (backing->kind) {
            case DMABUF_BACKING_HOST_PINNED:
                if (backing->host) {
#if defined(__linux__)
                    if (backing->mlocked) {
                        (void) munlock(backing->host, backing->alloc_bytes);
                    }
#endif
                    std::free(backing->host);
                }
                break;
            case DMABUF_BACKING_HETERO:
#if defined(LLAMA_HAVE_KILN_NPU) && LLAMA_HAVE_KILN_NPU
                if (backing->hetero_buf) {
                    if (engine) {
                        std::lock_guard<std::mutex> lock(engine->hetero_mu);
                        kiln_hetero_buffer_free(backing->hetero_buf);
                    } else {
                        kiln_hetero_buffer_free(backing->hetero_buf);
                    }
                }
#else
                (void) engine;
#endif
                break;
            case DMABUF_BACKING_NPU_IMPORT:
#if defined(LLAMA_HAVE_KILN_NPU) && LLAMA_HAVE_KILN_NPU
                if (backing->npu_buf) {
                    if (engine) {
                        std::lock_guard<std::mutex> lock(engine->hetero_mu);
                        kiln_npu_buffer_destroy(backing->npu_buf);
                    } else {
                        kiln_npu_buffer_destroy(backing->npu_buf);
                    }
                }
#else
                (void) engine;
#endif
                break;
        }
        delete backing;
    }

    std::memset(view, 0, sizeof(*view));
    view->dmabuf_fd = -1;
}

void llama_npu_coop_set_igpu_phase(
        struct llama_npu_coop_engine * engine,
        enum llama_igpu_bw_phase       phase) {
    if (!engine) {
        return;
    }
    engine->igpu_phase.store(static_cast<int>(phase), std::memory_order_release);
}

enum llama_igpu_bw_phase llama_npu_coop_get_igpu_phase(
        const struct llama_npu_coop_engine * engine) {
    if (!engine) {
        return LLAMA_IGPU_PHASE_COMPUTE_OR_IDLE;
    }
    return static_cast<enum llama_igpu_bw_phase>(
            engine->igpu_phase.load(std::memory_order_acquire));
}

size_t llama_npu_coop_get_sram_budget(const struct llama_npu_coop_engine * engine) {
    return engine ? engine->sram_budget_bytes : COOP_DEFAULT_SRAM_BUDGET_BYTES;
}

enum llama_npu_arbiter_decision llama_npu_coop_arbiter_check(
        const struct llama_npu_coop_engine * engine,
        size_t                                    working_set_bytes,
        enum llama_npu_workload_kind         workload,
        bool *                                    out_fits_sram) {
    (void) workload;
    const size_t budget = engine ? engine->sram_budget_bytes : COOP_DEFAULT_SRAM_BUDGET_BYTES;
    const bool fits_sram = (working_set_bytes <= budget);
    if (out_fits_sram) {
        *out_fits_sram = fits_sram;
    }
    if (fits_sram) {
        // Weights and activations reside inside AIE2P tile/L2 SRAM -> zero LPDDR5X contention.
        return LLAMA_NPU_ARBITER_ALLOW_SRAM;
    }
    const enum llama_igpu_bw_phase phase = llama_npu_coop_get_igpu_phase(engine);
    if (phase == LLAMA_IGPU_PHASE_COMPUTE_OR_IDLE) {
        return LLAMA_NPU_ARBITER_ALLOW_DRAM;
    }
    return LLAMA_NPU_ARBITER_DEFER;
}

int llama_npu_coop_draft_step(
        struct llama_npu_coop_engine *             engine,
        const struct llama_npu_draft_step_params * params,
        struct llama_npu_coop_future **            out_future) {
    if (out_future) {
        *out_future = nullptr;
    }
    if (!engine || !params || !out_future || !params->x_in || !params->w_data || !params->y_out) {
        return -EINVAL;
    }
    if (params->M <= 0 || params->K <= 0 || params->N <= 0) {
        return -EINVAL;
    }

    size_t w_bytes = 0u, a_bytes = 0u, ws_bytes = 0u;
    if (!compute_weight_bytes(params->N, params->K, params->w_dtype, &w_bytes) ||
        !compute_act_bytes(params->M, params->K, GGML_NPU_KILN_ACT_FP32, &a_bytes) ||
        !safe_add_sz(w_bytes, a_bytes, &ws_bytes)) {
        return -EOVERFLOW;
    }

    const enum llama_npu_arbiter_decision dec = llama_npu_coop_arbiter_check(
            engine, ws_bytes, LLAMA_NPU_WORKLOAD_DRAFT_STEP, nullptr);
    if (dec == LLAMA_NPU_ARBITER_DEFER) {
        engine->arbiter_deferrals.fetch_add(1u, std::memory_order_relaxed);
        return LLAMA_NPU_COOP_DEFERRED;
    }

    auto state = std::make_shared<coop_future_state>();
    auto * future = new (std::nothrow) llama_npu_coop_future{state};
    if (!future) {
        return -ENOMEM;
    }

    {
        std::lock_guard<std::mutex> lock(engine->queue_mu);
        if (engine->shutting_down) {
            delete future;
            return LLAMA_NPU_COOP_CANCELLED;
        }
        if (engine->queue.size() >= static_cast<size_t>(engine->max_queue_depth)) {
            delete future;
            return LLAMA_NPU_COOP_QUEUE_FULL;
        }
        draft_job job;
        job.params = *params;
        job.state  = state;
        engine->queue.push_back(std::move(job));
    }

    engine->queue_cv.notify_one();
    *out_future = future;
    return LLAMA_NPU_COOP_OK;
}

int llama_npu_coop_future_wait(
        struct llama_npu_coop_future * future,
        uint32_t                            timeout_ms,
        bool *                              out_used_hw) {
    if (out_used_hw) {
        *out_used_hw = false;
    }
    if (!future || !future->state) {
        return -EINVAL;
    }

    std::unique_lock<std::mutex> lock(future->state->mu);
    if (!future->state->ready) {
        if (timeout_ms == std::numeric_limits<uint32_t>::max()) {
            future->state->cv.wait(lock, [&]() { return future->state->ready; });
        } else {
            const bool done = future->state->cv.wait_for(
                    lock, std::chrono::milliseconds(timeout_ms),
                    [&]() { return future->state->ready; });
            if (!done) {
                return LLAMA_NPU_COOP_TIMEOUT;
            }
        }
    }

    if (out_used_hw) {
        *out_used_hw = future->state->used_hw;
    }
    return future->state->status;
}

bool llama_npu_coop_future_is_ready(const struct llama_npu_coop_future * future) {
    if (!future || !future->state) {
        return false;
    }
    std::lock_guard<std::mutex> lock(future->state->mu);
    return future->state->ready;
}

void llama_npu_coop_future_free(struct llama_npu_coop_future * future) {
    delete future;
}

int llama_npu_coop_prefill_proj(
        struct llama_npu_coop_engine *               engine,
        const struct llama_npu_prefill_proj_params * params,
        bool *                                            out_used_hw) {
    if (out_used_hw) {
        *out_used_hw = false;
    }
    if (!engine || !params || !params->x_in || !params->w_data || !params->y_out) {
        return -EINVAL;
    }
    if (params->M <= 0 || params->K <= 0 || params->N <= 0) {
        return -EINVAL;
    }

    size_t w_bytes = 0u, a_bytes = 0u, ws_bytes = 0u;
    if (!compute_weight_bytes(params->N, params->K, params->w_dtype, &w_bytes) ||
        !compute_act_bytes(params->M, params->K, params->x_dtype, &a_bytes) ||
        !safe_add_sz(w_bytes, a_bytes, &ws_bytes)) {
        return -EOVERFLOW;
    }

    const enum llama_npu_arbiter_decision dec = llama_npu_coop_arbiter_check(
            engine, ws_bytes, LLAMA_NPU_WORKLOAD_PREFILL_PROJ, nullptr);
    if (dec == LLAMA_NPU_ARBITER_DEFER) {
        engine->arbiter_deferrals.fetch_add(1u, std::memory_order_relaxed);
        return LLAMA_NPU_COOP_DEFERRED;
    }

    active_workload_guard guard(engine->active_workload, LLAMA_NPU_WORKLOAD_PREFILL_PROJ);
    return ggml_backend_npu_kiln_gemm(
            engine->npu_backend,
            params->M, params->N, params->K,
            params->x_in, params->x_dtype,
            params->w_data, params->w_dtype,
            params->w_scales, params->bias,
            params->y_out, out_used_hw);
}

int llama_npu_coop_slkp_dcbox(
        struct llama_npu_coop_engine *             engine,
        const struct llama_npu_slkp_dcbox_params * params,
        bool *                                          out_used_hw) {
    if (out_used_hw) {
        *out_used_hw = false;
    }
    if (!engine || !params || !params->hidden_in || !params->w_q_layers ||
        !params->k_min || !params->k_max || !params->scores_out) {
        return -EINVAL;
    }
    if (params->n_lookahead <= 0 || params->n_lookahead > COOP_MAX_SLKP_LOOKAHEAD ||
        params->K <= 0 || params->D <= 0 || params->n_boxes <= 0) {
        return -EINVAL;
    }
    if (params->top_k < 0 || params->top_k > params->n_boxes) {
        return -EINVAL;
    }
    if (params->top_k > 0 && !params->topk_indices) {
        return -EINVAL;
    }

    size_t per_layer_w = 0u, all_w = 0u, box_elems = 0u, box_bytes = 0u, ws_bytes = 0u;
    if (!compute_weight_bytes(params->D, params->K, params->w_dtype, &per_layer_w) ||
        !safe_mul_sz(per_layer_w, static_cast<size_t>(params->n_lookahead), &all_w) ||
        !safe_mul_sz(static_cast<size_t>(params->n_boxes), static_cast<size_t>(params->D), &box_elems) ||
        !safe_mul_sz(box_elems, 2u * sizeof(float), &box_bytes) ||
        !safe_add_sz(all_w, box_bytes, &ws_bytes)) {
        return -EOVERFLOW;
    }

    const enum llama_npu_arbiter_decision dec = llama_npu_coop_arbiter_check(
            engine, ws_bytes, LLAMA_NPU_WORKLOAD_SLKP_DCBOX, nullptr);
    if (dec == LLAMA_NPU_ARBITER_DEFER) {
        engine->arbiter_deferrals.fetch_add(1u, std::memory_order_relaxed);
        return LLAMA_NPU_COOP_DEFERRED;
    }

    active_workload_guard guard(engine->active_workload, LLAMA_NPU_WORKLOAD_SLKP_DCBOX);

    std::vector<float> normed_h(static_cast<size_t>(params->K));
    std::vector<float> q_buf(static_cast<size_t>(params->D));
    std::vector<int32_t> order;
    if (params->top_k > 0) {
        order.resize(static_cast<size_t>(params->n_boxes));
    }

    const float eps = (params->rms_eps > 0.0f) ? params->rms_eps : 1e-5f;
    bool all_hw = true;
    bool any_hw = false;

    for (int32_t l = 0; l < params->n_lookahead; ++l) {
        if (!params->w_q_layers[l]) {
            return -EINVAL;
        }

        const float * h_src = params->hidden_in;
        if (params->norm_weights && params->norm_weights[l]) {
            bool norm_hw = false;
            const int rc = ggml_backend_npu_kiln_rmsnorm(
                    engine->npu_backend, 1, params->K,
                    params->hidden_in, params->norm_weights[l], eps,
                    normed_h.data(), &norm_hw);
            if (rc != 0) {
                return rc;
            }
            any_hw = any_hw || norm_hw;
            all_hw = all_hw && norm_hw;
            h_src = normed_h.data();
        }

        float * q_dst = params->q_out ? (params->q_out + static_cast<size_t>(l) * static_cast<size_t>(params->D))
                                      : q_buf.data();
        const float * scales_l = (params->w_q_scales && params->w_q_scales[l]) ? params->w_q_scales[l] : nullptr;

        bool q_hw = false;
        int rc = ggml_backend_npu_kiln_gemm(
                engine->npu_backend, 1, params->D, params->K,
                h_src, GGML_NPU_KILN_ACT_FP32,
                params->w_q_layers[l], params->w_dtype, scales_l, nullptr,
                q_dst, &q_hw);
        if (rc != 0) {
            return rc;
        }
        any_hw = any_hw || q_hw;
        all_hw = all_hw && q_hw;

        float * scores_l = params->scores_out + static_cast<size_t>(l) * static_cast<size_t>(params->n_boxes);
        bool score_hw = false;
        rc = ggml_backend_npu_kiln_dcbox_score(
                engine->npu_backend, params->n_boxes, params->D,
                q_dst, params->k_min, params->k_max, scores_l, &score_hw);
        if (rc != 0) {
            return rc;
        }
        any_hw = any_hw || score_hw;
        all_hw = all_hw && score_hw;

        if (params->top_k > 0) {
            std::iota(order.begin(), order.end(), 0);
            const size_t k_sel = static_cast<size_t>(params->top_k);
            std::partial_sort(
                    order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k_sel), order.end(),
                    [scores_l](int32_t a, int32_t b) {
                        if (scores_l[a] != scores_l[b]) {
                            return scores_l[a] > scores_l[b];
                        }
                        return a < b;
                    });
            int32_t * topk_l = params->topk_indices + static_cast<size_t>(l) * k_sel;
            std::memcpy(topk_l, order.data(), k_sel * sizeof(int32_t));
        }
    }

    if (out_used_hw) {
        *out_used_hw = any_hw && all_hw;
    }
    return LLAMA_NPU_COOP_OK;
}

void llama_npu_coop_get_telemetry(
        const struct llama_npu_coop_engine * engine,
        struct llama_npu_telemetry *         out_telemetry) {
    if (!out_telemetry) {
        return;
    }
    std::memset(out_telemetry, 0, sizeof(*out_telemetry));

    if (!engine) {
        // Stateless hardware probe when no engine handle is supplied.
        struct ggml_npu_kiln_device_info info = {};
        (void) ggml_backend_npu_kiln_probe(nullptr, &info);
        out_telemetry->npu_present = info.npu_present;
        out_telemetry->npu_online  = info.npu_online;
        std::snprintf(out_telemetry->device_path, sizeof(out_telemetry->device_path), "%s", info.device_path);
        out_telemetry->array_cols  = info.array_cols;
        out_telemetry->array_rows  = info.array_rows;
        out_telemetry->peak_tops   = static_cast<double>(info.peak_tops);
        out_telemetry->zero_copy_dmabuf = false;
        std::snprintf(out_telemetry->active_workload, sizeof(out_telemetry->active_workload), "%s", "idle");
        out_telemetry->utilization_pct = 0.0;
        return;
    }

    struct ggml_npu_kiln_device_info info  = {};
    struct ggml_npu_kiln_stats       stats = {};
    (void) ggml_backend_npu_kiln_get_info(engine->npu_backend, &info);
    (void) ggml_backend_npu_kiln_get_stats(engine->npu_backend, &stats);

    out_telemetry->npu_present = info.npu_present;
    out_telemetry->npu_online  = info.npu_online;
    std::snprintf(out_telemetry->device_path, sizeof(out_telemetry->device_path), "%s", info.device_path);
    out_telemetry->array_cols  = info.array_cols;
    out_telemetry->array_rows  = info.array_rows;
    out_telemetry->peak_tops   = static_cast<double>(info.peak_tops);
    out_telemetry->zero_copy_dmabuf = engine->dmabuf_bridge_ready;

    const auto wl = static_cast<enum llama_npu_workload_kind>(
            engine->active_workload.load(std::memory_order_relaxed));
    std::snprintf(out_telemetry->active_workload, sizeof(out_telemetry->active_workload), "%s", workload_name(wl));

    out_telemetry->npu_hw_dispatches       = stats.npu_hw_dispatches;
    out_telemetry->cpu_fallback_dispatches = stats.cpu_fallback_dispatches;
    out_telemetry->arbiter_deferrals       = engine->arbiter_deferrals.load(std::memory_order_relaxed);

    if (info.npu_online && stats.npu_hw_dispatches > 0u && stats.total_hw_exec_ns > 0u) {
        const auto now = std::chrono::steady_clock::now();
        const double wall_ns = static_cast<double>(
                std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::nanoseconds>(
                        now - engine->created_at).count()));
        const double util = 100.0 * static_cast<double>(stats.total_hw_exec_ns) / wall_ns;
        out_telemetry->utilization_pct = std::min(100.0, std::max(0.0, util));
    } else {
        out_telemetry->utilization_pct = 0.0;
    }
}
