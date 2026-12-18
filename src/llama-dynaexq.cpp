#include "llama-dynaexq.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#    include <malloc.h>
#endif

#if defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#    define LLAMA_DYNAEXQ_CUDA 1
#    include <cuda_runtime.h>
#elif defined(GGML_USE_HIP)
#    define LLAMA_DYNAEXQ_CUDA 1
#    include <hip/hip_runtime.h>
#    define cudaError_t                    hipError_t
#    define cudaSuccess                    hipSuccess
#    define cudaErrorNotReady              hipErrorNotReady
#    define cudaStream_t                   hipStream_t
#    define cudaEvent_t                    hipEvent_t
#    define cudaStreamNonBlocking          hipStreamNonBlocking
#    define cudaEventDisableTiming         hipEventDisableTiming
#    define cudaHostAllocDefault           hipHostMallocDefault
#    define cudaMemcpyHostToDevice         hipMemcpyHostToDevice
#    define cudaMemcpyDeviceToHost         hipMemcpyDeviceToHost
#    define cudaGetDeviceCount             hipGetDeviceCount
#    define cudaSetDevice                  hipSetDevice
#    define cudaMalloc                     hipMalloc
#    define cudaFree                       hipFree
#    define cudaHostAlloc                  hipHostMalloc
#    define cudaFreeHost                   hipHostFree
#    define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#    define cudaStreamCreateWithPriority   hipStreamCreateWithPriority
#    define cudaStreamCreateWithFlags      hipStreamCreateWithFlags
#    define cudaStreamSynchronize          hipStreamSynchronize
#    define cudaStreamDestroy              hipStreamDestroy
#    define cudaEventCreateWithFlags       hipEventCreateWithFlags
#    define cudaEventDestroy               hipEventDestroy
#    define cudaEventQuery                 hipEventQuery
#    define cudaEventRecord                hipEventRecord
#    define cudaMemcpyAsync                hipMemcpyAsync
#    define cudaMemcpy                     hipMemcpy
#else
#    define LLAMA_DYNAEXQ_CUDA 0
#endif

namespace {

// =================================================================================================
// Alignment & Bit-Casting Helpers
// =================================================================================================

constexpr size_t DYNAEXQ_HOST_ALIGN = 64;
constexpr size_t DYNAEXQ_VRAM_ALIGN = 256;

size_t align_up(size_t value, size_t alignment) {
    if (alignment == 0) {
        return value;
    }
    return (value + alignment - 1) & ~(alignment - 1);
}

void * aligned_alloc_bytes(size_t alignment, size_t size) {
    if (size == 0) {
        return nullptr;
    }
    if (alignment < sizeof(void *)) {
        alignment = sizeof(void *);
    }
#if defined(_WIN32)
    return _aligned_malloc(size, alignment);
#else
    void * ptr = nullptr;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

void aligned_free_bytes(void * ptr) {
    if (!ptr) {
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

uint32_t float_to_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

float bits_to_float(uint32_t bits) {
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

// =================================================================================================
// Thread-Safe OCP FP8 E4M3FN Encode / Decode
// (1 sign, 4 exponent bias 7, 3 mantissa; 0x7F/0xFF = NaN, no Inf; max magnitude = 448.0f)
// =================================================================================================

constexpr float FP8_E4M3_MAX = 448.0f;

struct fp8_e4m3_tables {
    float decode[256];
    float mag[127];

    fp8_e4m3_tables() {
        for (int c = 0; c < 256; ++c) {
            const uint8_t code = (uint8_t) c;
            const uint8_t sign = (code >> 7) & 1u;
            const uint8_t exp  = (code >> 3) & 0x0Fu;
            const uint8_t mant = code & 0x07u;
            if (exp == 0x0Fu && mant == 0x07u) {
                decode[c] = std::numeric_limits<float>::quiet_NaN();
            } else {
                const float m = (exp == 0u)
                    ? std::ldexp((float) mant, -9)
                    : std::ldexp(1.0f + (float) mant * 0.125f, (int) exp - 7);
                decode[c] = sign ? -m : m;
            }
        }
        for (int c = 0; c < 127; ++c) {
            mag[c] = decode[c];
        }
    }
};

const fp8_e4m3_tables & get_fp8_tables() {
    static const fp8_e4m3_tables tables;
    return tables;
}

inline uint8_t f32_to_fp8_e4m3(float x) {
    if (std::isnan(x)) {
        return 0x7Fu;
    }
    if (x == 0.0f) {
        return 0x00u;
    }
    const uint8_t sign_bit = (x < 0.0f) ? 0x80u : 0x00u;
    const float ax = std::fabs(x);
    if (ax >= FP8_E4M3_MAX) {
        return (uint8_t) (sign_bit | 0x7Eu);
    }

    const float * lut = get_fp8_tables().mag;
    int lo = 0;
    int hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (lut[mid] < ax) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int best = hi;
    if (hi > 0) {
        const float d_hi = lut[hi] - ax;
        const float d_lo = ax - lut[hi - 1];
        if (d_lo < d_hi || (d_lo == d_hi && ((hi - 1) & 1) == 0)) {
            best = hi - 1;
        }
    }
    if (best == 0) {
        return 0x00u;
    }
    return (uint8_t) (sign_bit | (uint8_t) best);
}

// =================================================================================================
// CPU Matvec Kernels for Blended Routed Evaluation
// =================================================================================================

void matvec_accum_fp8_e4m3(
        const void  * payload,
        const float * x,
        float       * y,
        int32_t       d_out,
        int32_t       d_in,
        float         weight) {
    const float   * scales = (const float *) payload;
    const uint8_t * codes  = (const uint8_t *) (scales + d_out);
    const float   * dec    = get_fp8_tables().decode;

    for (int32_t o = 0; o < d_out; ++o) {
        const uint8_t * row = codes + (size_t) o * (size_t) d_in;
        float acc = 0.0f;
        for (int32_t i = 0; i < d_in; ++i) {
            acc += dec[row[i]] * x[i];
        }
        y[o] += weight * scales[o] * acc;
    }
}

void matvec_accum_f16(
        const void  * payload,
        const float * x,
        float       * y,
        int32_t       d_out,
        int32_t       d_in,
        float         weight) {
    const ggml_fp16_t * w = (const ggml_fp16_t *) payload;
    for (int32_t o = 0; o < d_out; ++o) {
        const ggml_fp16_t * row = w + (size_t) o * (size_t) d_in;
        float acc = 0.0f;
        for (int32_t i = 0; i < d_in; ++i) {
            acc += ggml_fp16_to_fp32(row[i]) * x[i];
        }
        y[o] += weight * acc;
    }
}

void matvec_accum_floor_1bit(
        const void  * payload,
        const float * x,
        float       * y,
        int32_t       d_out,
        int32_t       d_in,
        float         weight) {
    const float   * scales    = (const float *) payload;
    const uint8_t * packed    = (const uint8_t *) (scales + d_out);
    const size_t    row_bytes = (size_t) ((d_in + 7) / 8);

    for (int32_t o = 0; o < d_out; ++o) {
        const uint8_t * row = packed + (size_t) o * row_bytes;
        float acc = 0.0f;
        int32_t i = 0;
        for (; i + 8 <= d_in; i += 8) {
            const uint8_t b = row[i >> 3];
            acc += ((b & 0x01u) ? x[i + 0] : -x[i + 0]);
            acc += ((b & 0x02u) ? x[i + 1] : -x[i + 1]);
            acc += ((b & 0x04u) ? x[i + 2] : -x[i + 2]);
            acc += ((b & 0x08u) ? x[i + 3] : -x[i + 3]);
            acc += ((b & 0x10u) ? x[i + 4] : -x[i + 4]);
            acc += ((b & 0x20u) ? x[i + 5] : -x[i + 5]);
            acc += ((b & 0x40u) ? x[i + 6] : -x[i + 6]);
            acc += ((b & 0x80u) ? x[i + 7] : -x[i + 7]);
        }
        if (i < d_in) {
            const uint8_t b = row[i >> 3];
            for (int32_t bit = 0; i < d_in; ++i, ++bit) {
                acc += ((b & (uint8_t) (1u << bit)) ? x[i] : -x[i]);
            }
        }
        y[o] += weight * scales[o] * acc;
    }
}

// =================================================================================================
// Slot & Queue State Types
// =================================================================================================

enum slot_state : uint32_t {
    SLOT_FREE      = 0,
    SLOT_IN_FLIGHT = 1,
    SLOT_RESIDENT  = 2,
    SLOT_EVICTING  = 3,
};

enum promo_req_kind : uint8_t {
    REQ_PROMOTE   = 0,
    REQ_PIN       = 1,
    REQ_UNPIN     = 2,
    REQ_LOOKAHEAD = 3,
};

constexpr size_t DYNAEXQ_LOOKAHEAD_RING_CAP  = 256;
constexpr size_t DYNAEXQ_LOOKAHEAD_RING_MASK = DYNAEXQ_LOOKAHEAD_RING_CAP - 1;

struct lookahead_ring_slot {
    std::atomic<uint64_t> seq{0};
    int32_t               layer  = -1;
    int32_t               expert = -1;
};

struct dynaexq_lookahead_cookie {
    struct llama_dynaexq_manager * mgr   = nullptr;
    int32_t                             layer = -1;
};

struct promo_req {
    int32_t        layer  = -1;
    int32_t        expert = -1;
    promo_req_kind kind   = REQ_PROMOTE;
};

struct slot_entry {
    std::atomic<uint32_t> state{SLOT_FREE};
    std::atomic<uint32_t> active_readers{0};
    std::atomic<uint64_t> last_access_tick{0};

    // Worker-owned fields:
    int32_t layer          = -1;
    int32_t expert         = -1;
    bool    pinned         = false;
    bool    from_lookahead = false;
    void  * device_ptr     = nullptr;
    std::chrono::steady_clock::time_point ready_time{};
#if LLAMA_DYNAEXQ_CUDA
    cudaEvent_t copy_event = nullptr;
#endif
};

struct expert_entry {
    std::atomic<int32_t>      resident_slot{-1};
    std::atomic<bool>         is_super_expert{false};
    std::atomic<bool>         host_ready{false};
    std::atomic<const void *> floor_ptr{nullptr};
    // Packed atomically as ((uint64_t) step32 << 32) | (uint64_t) ewma_bits so concurrent
    // record_routing() updates neither lose EWMA increments nor regress last_routing_step.
    std::atomic<uint64_t>     ewma_state{0};
    std::atomic<bool>         enqueued{false};
    std::atomic<bool>         lookahead_enqueued{false};

    // Worker-owned field:
    int32_t inflight_slot = -1;
};

struct host_layer_slab {
    std::atomic<uint8_t *> ptr{nullptr};
    bool                   cuda_pinned = false;
};

// =================================================================================================
// ST-MoE Compact Sparse Cross-Layer Transition Predictor (Top-8 per (layer, expert))
// =================================================================================================

constexpr int32_t DYNAEXQ_STMOE_TOP_K      = 8;
constexpr int32_t DYNAEXQ_STMOE_MAX_ACTIVE = 32;
constexpr float   DYNAEXQ_STMOE_DECAY      = 0.92f;
constexpr float   DYNAEXQ_STMOE_ALPHA      = 0.08f;

struct stmoe_transition_entry {
    int32_t next_expert = -1;
    float   weight      = 0.0f;
};

struct stmoe_transition_row {
    stmoe_transition_entry entries[DYNAEXQ_STMOE_TOP_K];
};

struct stmoe_layer_state {
    int32_t active[DYNAEXQ_STMOE_MAX_ACTIVE];
    int32_t n_active = 0;
};

struct scored_expert_cand {
    int32_t expert = -1;
    float   score  = 0.0f;
};

void stmoe_sort_row(stmoe_transition_row & row) {
    for (int32_t i = 1; i < DYNAEXQ_STMOE_TOP_K; ++i) {
        const stmoe_transition_entry key = row.entries[i];
        int32_t j = i - 1;
        while (j >= 0) {
            const stmoe_transition_entry & cur = row.entries[j];
            const bool cur_valid = (cur.next_expert >= 0 && cur.weight > 0.0f);
            const bool key_valid = (key.next_expert >= 0 && key.weight > 0.0f);
            bool key_before_cur = false;
            if (key_valid && !cur_valid) {
                key_before_cur = true;
            } else if (key_valid && cur_valid) {
                if (key.weight > cur.weight + 1e-7f) {
                    key_before_cur = true;
                } else if (std::fabs(key.weight - cur.weight) <= 1e-7f && key.next_expert < cur.next_expert) {
                    key_before_cur = true;
                }
            }
            if (!key_before_cur) {
                break;
            }
            row.entries[j + 1] = cur;
            --j;
        }
        row.entries[j + 1] = key;
    }
}

void stmoe_update_row(stmoe_transition_row & row, const int32_t * dst_ids, int32_t n_dst) {
    // 1. Apply bounded EWMA decay to existing transition entries.
    for (int32_t k = 0; k < DYNAEXQ_STMOE_TOP_K; ++k) {
        if (row.entries[k].next_expert >= 0) {
            row.entries[k].weight *= DYNAEXQ_STMOE_DECAY;
            if (row.entries[k].weight < 1e-6f) {
                row.entries[k].next_expert = -1;
                row.entries[k].weight      = 0.0f;
            }
        }
    }

    // 2. Bump observed transitions from `dst_ids`, evicting lowest-weight stale slot when full.
    for (int32_t i = 0; i < n_dst; ++i) {
        const int32_t dst_e = dst_ids[i];
        int32_t match_slot = -1;
        int32_t free_slot  = -1;
        int32_t min_slot   = 0;
        float   min_weight = std::numeric_limits<float>::infinity();

        for (int32_t k = 0; k < DYNAEXQ_STMOE_TOP_K; ++k) {
            const auto & ent = row.entries[k];
            if (ent.next_expert == dst_e) {
                match_slot = k;
                break;
            }
            if (ent.next_expert < 0) {
                if (free_slot < 0) {
                    free_slot = k;
                }
            } else if (ent.weight < min_weight) {
                min_weight = ent.weight;
                min_slot   = k;
            }
        }

        if (match_slot >= 0) {
            row.entries[match_slot].weight = std::min(1.0f, row.entries[match_slot].weight + DYNAEXQ_STMOE_ALPHA);
        } else if (free_slot >= 0) {
            row.entries[free_slot].next_expert = dst_e;
            row.entries[free_slot].weight      = DYNAEXQ_STMOE_ALPHA;
        } else if (min_weight < DYNAEXQ_STMOE_ALPHA) {
            row.entries[min_slot].next_expert = dst_e;
            row.entries[min_slot].weight      = DYNAEXQ_STMOE_ALPHA;
        }
    }

    // 3. Keep the 8-entry row sorted descending by weight.
    stmoe_sort_row(row);
}

} // namespace

// =================================================================================================
// DynaExq Runtime Manager Implementation
// =================================================================================================

struct llama_dynaexq_manager::impl {
    llama_dynaexq_params params{};
    bool                      use_cuda     = false;
    int32_t                   n_slots      = 0;
    size_t                    slot_stride  = 0;
    size_t                    host_stride  = 0;
    float                     ewma_lambda  = 0.0f;

    void * vram_pool_base = nullptr;
#if LLAMA_DYNAEXQ_CUDA
    cudaStream_t copy_stream = nullptr;
#endif

    std::unique_ptr<slot_entry[]>                 slots;
    std::unique_ptr<expert_entry[]>               experts;
    std::unique_ptr<std::atomic<uint64_t>[]>      layer_steps;
    std::unique_ptr<host_layer_slab[]>            host_slabs;
    std::unique_ptr<dynaexq_lookahead_cookie[]>   lookahead_cookies;
    std::mutex                                    host_slab_mtx;

    // SPICE Router-Lookahead lock-free bounded MPSC prefetch ring (drained ahead of normal_queue).
    lookahead_ring_slot   lookahead_ring[DYNAEXQ_LOOKAHEAD_RING_CAP];
    std::atomic<uint64_t> lookahead_tail{0};
    uint64_t              lookahead_head = 0; // worker-only
    std::atomic<uint64_t> lookahead_pending{0};
    std::atomic<uint64_t> lookahead_enqueued_total{0};
    std::atomic<uint64_t> lookahead_promotions_total{0};
    std::atomic<bool>     worker_sleeping{false};

    // ST-MoE compact sparse cross-layer transition predictor & MoE-SpeQ speculative telemetry:
    mutable std::unique_ptr<std::mutex[]>    stmoe_layer_mtx;
    std::unique_ptr<stmoe_layer_state[]>     stmoe_last_active;
    std::unique_ptr<stmoe_transition_row[]>  stmoe_transitions; // (n_layer - 1) * n_expert rows
    std::atomic<uint64_t>                    stmoe_predictions_total{0};
    std::atomic<uint64_t>                    spec_prefetch_total{0};

    // Telemetry counters:
    std::atomic<uint64_t> access_clock{0};
    std::atomic<uint64_t> total_lookups{0};
    std::atomic<uint64_t> hot_hits{0};
    std::atomic<uint64_t> floor_fallbacks{0};
    std::atomic<uint64_t> promotions_completed{0};
    std::atomic<uint64_t> evictions{0};
    std::atomic<uint64_t> pinned_super_experts{0};
    std::atomic<uint64_t> occupied_slots{0};

    // Background worker synchronization:
    std::mutex              queue_mtx;
    std::condition_variable worker_cv;
    std::condition_variable drain_cv;
    std::deque<promo_req>   pin_queue;
    std::deque<promo_req>   normal_queue;
    bool                    stop              = false;
    bool                    worker_processing = false;
    std::atomic<uint32_t>   inflight_count{0};
    std::thread             worker_thread;

    // Worker-only state:
    std::vector<int32_t> inflight_slots;
    std::vector<int32_t> evicting_slots;
    int32_t              worker_pinned_slots = 0;

    bool init(llama_dynaexq_manager * owner, const llama_dynaexq_params & cfg) {
        if (cfg.n_layer <= 0 || cfg.n_expert <= 0 || cfg.expert_bytes == 0) {
            return false;
        }
        for (size_t i = 0; i < DYNAEXQ_LOOKAHEAD_RING_CAP; ++i) {
            lookahead_ring[i].seq.store((uint64_t) i, std::memory_order_relaxed);
            lookahead_ring[i].layer  = -1;
            lookahead_ring[i].expert = -1;
        }
        lookahead_tail.store(0, std::memory_order_relaxed);
        lookahead_head = 0;
        lookahead_pending.store(0, std::memory_order_relaxed);
        params = cfg;
        if (params.ewma_alpha <= 0.0f || params.ewma_alpha >= 1.0f) {
            params.ewma_alpha = 0.05f;
        }
        if (params.super_expert_bonus < 0.0f) {
            params.super_expert_bonus = 1000.0f;
        }
        if (params.admission_hysteresis < 1.0f) {
            params.admission_hysteresis = 1.0f;
        }
        ewma_lambda = -std::log(1.0f - params.ewma_alpha);

        const size_t raw_slots = params.vram_budget_bytes / params.expert_bytes;
        if (raw_slots > (size_t) std::numeric_limits<int32_t>::max()) {
            return false;
        }
        n_slots     = (int32_t) raw_slots;
        slot_stride = (params.expert_bytes % DYNAEXQ_VRAM_ALIGN == 0)
            ? params.expert_bytes
            : align_up(params.expert_bytes, DYNAEXQ_HOST_ALIGN);
        host_stride = align_up(params.expert_bytes, DYNAEXQ_HOST_ALIGN);

        // Detect live CUDA device if requested and compiled in.
        use_cuda = false;
#if LLAMA_DYNAEXQ_CUDA
        if (params.device_id >= 0) {
            int dev_count = 0;
            if (cudaGetDeviceCount(&dev_count) == cudaSuccess && params.device_id < dev_count) {
                if (cudaSetDevice(params.device_id) == cudaSuccess) {
                    use_cuda = true;
                }
            }
        }
#endif

        const size_t total_experts = (size_t) params.n_layer * (size_t) params.n_expert;
        experts           = std::unique_ptr<expert_entry[]>(new (std::nothrow) expert_entry[total_experts]);
        layer_steps       = std::unique_ptr<std::atomic<uint64_t>[]>(new (std::nothrow) std::atomic<uint64_t>[params.n_layer]);
        host_slabs        = std::unique_ptr<host_layer_slab[]>(new (std::nothrow) host_layer_slab[params.n_layer]);
        lookahead_cookies = std::unique_ptr<dynaexq_lookahead_cookie[]>(new (std::nothrow) dynaexq_lookahead_cookie[params.n_layer]);
        stmoe_layer_mtx   = std::unique_ptr<std::mutex[]>(new (std::nothrow) std::mutex[params.n_layer]);
        stmoe_last_active = std::unique_ptr<stmoe_layer_state[]>(new (std::nothrow) stmoe_layer_state[params.n_layer]);
        if (!experts || !layer_steps || !host_slabs || !lookahead_cookies || !stmoe_layer_mtx || !stmoe_last_active) {
            return false;
        }
        if (params.n_layer > 1) {
            const size_t n_trans_rows = (size_t) (params.n_layer - 1) * (size_t) params.n_expert;
            stmoe_transitions = std::unique_ptr<stmoe_transition_row[]>(new (std::nothrow) stmoe_transition_row[n_trans_rows]);
            if (!stmoe_transitions) {
                return false;
            }
        }
        for (int32_t l = 0; l < params.n_layer; ++l) {
            layer_steps[l].store(0, std::memory_order_relaxed);
            lookahead_cookies[l].mgr   = owner;
            lookahead_cookies[l].layer = l;
            stmoe_last_active[l].n_active = 0;
        }

        if (n_slots > 0) {
            slots = std::unique_ptr<slot_entry[]>(new (std::nothrow) slot_entry[n_slots]);
            if (!slots) {
                return false;
            }
            const size_t pool_bytes = (size_t) n_slots * slot_stride;
#if LLAMA_DYNAEXQ_CUDA
            if (use_cuda) {
                if (cudaMalloc(&vram_pool_base, pool_bytes) != cudaSuccess) {
                    vram_pool_base = nullptr;
                    return false;
                }
                int least_prio = 0;
                int greatest_prio = 0;
                cudaError_t s_err = cudaSuccess;
                if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess &&
                    least_prio != greatest_prio) {
                    s_err = cudaStreamCreateWithPriority(&copy_stream, cudaStreamNonBlocking, least_prio);
                } else {
                    s_err = cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking);
                }
                if (s_err != cudaSuccess) {
                    copy_stream = nullptr;
                    return false;
                }
                for (int32_t s = 0; s < n_slots; ++s) {
                    if (cudaEventCreateWithFlags(&slots[s].copy_event, cudaEventDisableTiming) != cudaSuccess) {
                        slots[s].copy_event = nullptr;
                        return false;
                    }
                    slots[s].device_ptr = (uint8_t *) vram_pool_base + (size_t) s * slot_stride;
                }
            } else
#endif
            {
                vram_pool_base = aligned_alloc_bytes(DYNAEXQ_HOST_ALIGN, pool_bytes);
                if (!vram_pool_base) {
                    return false;
                }
                std::memset(vram_pool_base, 0, pool_bytes);
                for (int32_t s = 0; s < n_slots; ++s) {
                    slots[s].device_ptr = (uint8_t *) vram_pool_base + (size_t) s * slot_stride;
                }
            }
        }

        worker_thread = std::thread(&impl::worker_loop, this);
        return true;
    }

    ~impl() {
        if (worker_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(queue_mtx);
                stop = true;
            }
            worker_cv.notify_all();
            worker_thread.join();
        }

#if LLAMA_DYNAEXQ_CUDA
        if (use_cuda) {
            cudaSetDevice(params.device_id);
            if (copy_stream) {
                cudaStreamSynchronize(copy_stream);
            }
            if (slots) {
                for (int32_t s = 0; s < n_slots; ++s) {
                    if (slots[s].copy_event) {
                        cudaEventDestroy(slots[s].copy_event);
                        slots[s].copy_event = nullptr;
                    }
                }
            }
            if (copy_stream) {
                cudaStreamDestroy(copy_stream);
                copy_stream = nullptr;
            }
            if (vram_pool_base) {
                cudaFree(vram_pool_base);
                vram_pool_base = nullptr;
            }
        } else
#endif
        {
            if (vram_pool_base) {
                aligned_free_bytes(vram_pool_base);
                vram_pool_base = nullptr;
            }
        }

        if (host_slabs) {
            for (int32_t l = 0; l < params.n_layer; ++l) {
                uint8_t * slab = host_slabs[l].ptr.load(std::memory_order_relaxed);
                if (!slab) {
                    continue;
                }
#if LLAMA_DYNAEXQ_CUDA
                if (host_slabs[l].cuda_pinned) {
                    cudaFreeHost(slab);
                } else
#endif
                {
                    aligned_free_bytes(slab);
                }
                host_slabs[l].ptr.store(nullptr, std::memory_order_relaxed);
            }
        }
    }

    inline bool valid_coords(int32_t layer, int32_t expert) const {
        return layer >= 0 && layer < params.n_layer && expert >= 0 && expert < params.n_expert;
    }

    inline int64_t expert_index(int32_t layer, int32_t expert) const {
        return (int64_t) layer * (int64_t) params.n_expert + (int64_t) expert;
    }

    // Caller must hold `stmoe_layer_mtx[layer]`.
    int32_t predict_next_layer_locked(
            int32_t         layer,
            const int32_t * src_experts,
            int32_t         n_src,
            int32_t       * out_next_experts,
            int32_t         max_out) const {
        if (!stmoe_transitions || layer < 0 || layer + 1 >= params.n_layer || n_src <= 0 || max_out <= 0) {
            return 0;
        }

        scored_expert_cand stack_cands[DYNAEXQ_STMOE_MAX_ACTIVE * DYNAEXQ_STMOE_TOP_K];
        std::vector<scored_expert_cand> heap_cands;
        const size_t max_cands = (size_t) n_src * (size_t) DYNAEXQ_STMOE_TOP_K;
        scored_expert_cand * cands = stack_cands;
        if (max_cands > (size_t) (DYNAEXQ_STMOE_MAX_ACTIVE * DYNAEXQ_STMOE_TOP_K)) {
            heap_cands.resize(max_cands);
            cands = heap_cands.data();
        }
        int32_t n_cands = 0;

        for (int32_t i = 0; i < n_src; ++i) {
            const int32_t src_e = src_experts[i];
            if (src_e < 0 || src_e >= params.n_expert) {
                continue;
            }
            const stmoe_transition_row & row = stmoe_transitions[(size_t) layer * (size_t) params.n_expert + (size_t) src_e];
            for (int32_t k = 0; k < DYNAEXQ_STMOE_TOP_K; ++k) {
                const auto & ent = row.entries[k];
                if (ent.next_expert < 0 || ent.weight <= 0.0f) {
                    break; // row is kept sorted descending
                }
                bool merged = false;
                for (int32_t c = 0; c < n_cands; ++c) {
                    if (cands[c].expert == ent.next_expert) {
                        cands[c].score += ent.weight;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    cands[n_cands++] = scored_expert_cand{ent.next_expert, ent.weight};
                }
            }
        }

        if (n_cands == 0) {
            return 0;
        }

        const int32_t count = std::min(n_cands, max_out);
        auto cmp = [](const scored_expert_cand & a, const scored_expert_cand & b) {
            if (a.score != b.score) {
                return a.score > b.score;
            }
            return a.expert < b.expert;
        };
        if (count < n_cands) {
            std::partial_sort(cands, cands + count, cands + n_cands, cmp);
        } else {
            std::sort(cands, cands + n_cands, cmp);
        }

        for (int32_t i = 0; i < count; ++i) {
            out_next_experts[i] = cands[i].expert;
        }
        return count;
    }

    uint8_t * ensure_host_layer_slab(int32_t layer) {
        if (layer < 0 || layer >= params.n_layer) {
            return nullptr;
        }
        uint8_t * slab = host_slabs[layer].ptr.load(std::memory_order_acquire);
        if (slab) {
            return slab;
        }
        std::lock_guard<std::mutex> lk(host_slab_mtx);
        slab = host_slabs[layer].ptr.load(std::memory_order_relaxed);
        if (slab) {
            return slab;
        }
        const size_t slab_bytes = (size_t) params.n_expert * host_stride;
        bool pinned = false;
#if LLAMA_DYNAEXQ_CUDA
        if (use_cuda) {
            void * raw = nullptr;
            if (cudaHostAlloc(&raw, slab_bytes, cudaHostAllocDefault) == cudaSuccess && raw != nullptr) {
                slab   = (uint8_t *) raw;
                pinned = true;
            }
        }
#endif
        if (!slab) {
            slab = (uint8_t *) aligned_alloc_bytes(DYNAEXQ_HOST_ALIGN, slab_bytes);
            pinned = false;
        }
        if (!slab) {
            return nullptr;
        }
        std::memset(slab, 0, slab_bytes);
        host_slabs[layer].cuda_pinned = pinned;
        host_slabs[layer].ptr.store(slab, std::memory_order_release);
        return slab;
    }

    uint8_t * get_host_ptr(int32_t layer, int32_t expert) {
        if (!valid_coords(layer, expert)) {
            return nullptr;
        }
        uint8_t * slab = ensure_host_layer_slab(layer);
        if (!slab) {
            return nullptr;
        }
        return slab + (size_t) expert * host_stride;
    }

    const uint8_t * get_host_ptr_existing(int32_t layer, int32_t expert) const {
        if (!valid_coords(layer, expert)) {
            return nullptr;
        }
        const uint8_t * slab = host_slabs[layer].ptr.load(std::memory_order_acquire);
        if (!slab) {
            return nullptr;
        }
        return slab + (size_t) expert * host_stride;
    }

    float compute_effective_ewma(int32_t layer, int32_t expert, uint64_t cur_step) const {
        const expert_entry & e = experts[expert_index(layer, expert)];
        const uint64_t packed = e.ewma_state.load(std::memory_order_relaxed);
        const uint32_t last32 = (uint32_t) (packed >> 32);
        const float    val    = bits_to_float((uint32_t) (packed & 0xFFFFFFFFu));
        const uint32_t cur32  = (uint32_t) std::min<uint64_t>(cur_step, 0xFFFFFFFFu);
        if (val <= 0.0f || cur32 <= last32) {
            return val;
        }
        const uint32_t dt = cur32 - last32;
        const float decay_arg = ewma_lambda * (float) dt;
        if (decay_arg > 30.0f) {
            return 0.0f;
        }
        return val * std::exp(-decay_arg);
    }

    float compute_priority_score(int32_t layer, int32_t expert) const {
        const uint64_t cur_step = layer_steps[layer].load(std::memory_order_relaxed);
        const float ewma = compute_effective_ewma(layer, expert, cur_step);
        const bool is_se = experts[expert_index(layer, expert)].is_super_expert.load(std::memory_order_relaxed);
        return ewma + (is_se ? params.super_expert_bonus : 0.0f);
    }

    // Worker-only: reclaim completed EVICTING slots and advance completed IN_FLIGHT slots -> RESIDENT.
    void poll_inflight_and_evicting() {
        // 1. Reclaim any EVICTING slots whose readers have all exited.
        for (size_t i = 0; i < evicting_slots.size(); ) {
            const int32_t s = evicting_slots[i];
            if (slots[s].active_readers.load(std::memory_order_seq_cst) == 0) {
                slots[s].layer  = -1;
                slots[s].expert = -1;
                slots[s].pinned = false;
                slots[s].state.store(SLOT_FREE, std::memory_order_release);
                occupied_slots.fetch_sub(1, std::memory_order_relaxed);
                evicting_slots[i] = evicting_slots.back();
                evicting_slots.pop_back();
            } else {
                ++i;
            }
        }

        // 2. Poll IN_FLIGHT async copies for completion.
        const auto now = std::chrono::steady_clock::now();
        for (size_t i = 0; i < inflight_slots.size(); ) {
            const int32_t s = inflight_slots[i];
            bool done  = true;
            bool error = false;

#if LLAMA_DYNAEXQ_CUDA
            if (use_cuda) {
                const cudaError_t q = cudaEventQuery(slots[s].copy_event);
                if (q == cudaErrorNotReady) {
                    done = false;
                } else if (q != cudaSuccess) {
                    error = true;
                }
            }
#endif
            if (done && !error && params.simulated_copy_delay_us > 0) {
                if (now < slots[s].ready_time) {
                    done = false;
                }
            }

            if (!done) {
                ++i;
                continue;
            }

            const int64_t idx = expert_index(slots[s].layer, slots[s].expert);
            experts[idx].inflight_slot = -1;

            if (error) {
                if (slots[s].pinned) {
                    slots[s].pinned = false;
                    worker_pinned_slots--;
                    pinned_super_experts.store((uint64_t) worker_pinned_slots, std::memory_order_relaxed);
                }
                slots[s].layer  = -1;
                slots[s].expert = -1;
                slots[s].state.store(SLOT_FREE, std::memory_order_release);
                occupied_slots.fetch_sub(1, std::memory_order_relaxed);
            } else {
                const uint64_t tick = access_clock.fetch_add(1, std::memory_order_relaxed) + 1;
                slots[s].last_access_tick.store(tick, std::memory_order_relaxed);
                slots[s].state.store(SLOT_RESIDENT, std::memory_order_release);
                experts[idx].resident_slot.store(s, std::memory_order_seq_cst);
                promotions_completed.fetch_add(1, std::memory_order_relaxed);
                if (slots[s].from_lookahead) {
                    lookahead_promotions_total.fetch_add(1, std::memory_order_relaxed);
                }
            }

            inflight_slots[i] = inflight_slots.back();
            inflight_slots.pop_back();
        }

        inflight_count.store((uint32_t) inflight_slots.size(), std::memory_order_release);
    }

    // Lock-free MPSC push onto the SPICE router-lookahead prefetch ring.
    bool try_push_lookahead(int32_t layer, int32_t expert) {
        uint64_t pos = lookahead_tail.load(std::memory_order_relaxed);
        for (;;) {
            lookahead_ring_slot & cell = lookahead_ring[pos & DYNAEXQ_LOOKAHEAD_RING_MASK];
            const uint64_t seq = cell.seq.load(std::memory_order_acquire);
            const int64_t diff = (int64_t) seq - (int64_t) pos;
            if (diff == 0) {
                if (lookahead_tail.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    cell.layer  = layer;
                    cell.expert = expert;
                    cell.seq.store(pos + 1, std::memory_order_release);
                    lookahead_pending.fetch_add(1, std::memory_order_seq_cst);
                    return true;
                }
            } else if (diff < 0) {
                // Ring full: drop cleanly without blocking inference thread.
                return false;
            } else {
                pos = lookahead_tail.load(std::memory_order_relaxed);
            }
        }
    }

    // Worker-only single-consumer pop from the SPICE router-lookahead prefetch ring.
    bool try_pop_lookahead(promo_req & out) {
        lookahead_ring_slot & cell = lookahead_ring[lookahead_head & DYNAEXQ_LOOKAHEAD_RING_MASK];
        const uint64_t seq = cell.seq.load(std::memory_order_acquire);
        if (seq != lookahead_head + 1) {
            return false;
        }
        out.layer  = cell.layer;
        out.expert = cell.expert;
        out.kind   = REQ_LOOKAHEAD;
        cell.seq.store(lookahead_head + DYNAEXQ_LOOKAHEAD_RING_CAP, std::memory_order_release);
        lookahead_head++;
        lookahead_pending.fetch_sub(1, std::memory_order_seq_cst);
        return true;
    }

    // Worker-only: find a FREE slot, reclaim an idle EVICTING slot, or evict the lowest-priority
    // unpinned RESIDENT slot (respecting admission hysteresis for non-pin/non-lookahead promotions).
    // Sets `out_deferred = true` if a high-priority pin must wait briefly for an unpinned
    // IN_FLIGHT / EVICTING slot to settle.
    int32_t acquire_slot_for_promotion(int32_t cand_layer, int32_t cand_expert, bool cand_is_pin, bool cand_is_lookahead, bool & out_deferred) {
        out_deferred = false;
        if (n_slots <= 0) {
            return -1;
        }

        // 1. Prefer any FREE slot.
        for (int32_t s = 0; s < n_slots; ++s) {
            if (slots[s].state.load(std::memory_order_relaxed) == SLOT_FREE) {
                occupied_slots.fetch_add(1, std::memory_order_relaxed);
                return s;
            }
        }

        // 2. Reclaim any EVICTING slot whose readers have finished (occupied_slots unchanged).
        for (size_t i = 0; i < evicting_slots.size(); ++i) {
            const int32_t s = evicting_slots[i];
            if (slots[s].active_readers.load(std::memory_order_seq_cst) == 0) {
                evicting_slots[i] = evicting_slots.back();
                evicting_slots.pop_back();
                slots[s].layer  = -1;
                slots[s].expert = -1;
                slots[s].pinned = false;
                return s;
            }
        }

        // If all slots are already pinned, no eviction is possible.
        if (worker_pinned_slots >= n_slots) {
            return -1;
        }

        // 3. Find the coldest unpinned RESIDENT victim (lowest EWMA+SE score, ties broken by LRU tick).
        // Lookahead candidates bypass the admission-hysteresis threshold below, so no artificial bonus is needed here.
        const float cand_score = compute_priority_score(cand_layer, cand_expert)
            + (cand_is_pin ? params.super_expert_bonus : 0.0f);

        int32_t  best_slot  = -1;
        float    best_score = std::numeric_limits<float>::infinity();
        uint64_t best_tick  = std::numeric_limits<uint64_t>::max();
        bool     best_idle  = false;

        for (int32_t s = 0; s < n_slots; ++s) {
            if (slots[s].pinned) {
                continue;
            }
            if (slots[s].state.load(std::memory_order_relaxed) != SLOT_RESIDENT) {
                continue;
            }
            const float    v_score = compute_priority_score(slots[s].layer, slots[s].expert);
            const uint64_t v_tick  = slots[s].last_access_tick.load(std::memory_order_relaxed);
            const bool     v_idle  = (slots[s].active_readers.load(std::memory_order_relaxed) == 0);

            bool better = false;
            if (best_slot < 0) {
                better = true;
            } else if (v_score + 1e-6f < best_score) {
                better = true;
            } else if (std::fabs(v_score - best_score) <= 1e-6f) {
                if (v_idle != best_idle) {
                    better = v_idle;
                } else if (v_tick < best_tick) {
                    better = true;
                }
            }
            if (better) {
                best_slot  = s;
                best_score = v_score;
                best_tick  = v_tick;
                best_idle  = v_idle;
            }
        }

        if (best_slot < 0) {
            // All unpinned slots are currently IN_FLIGHT or EVICTING with active readers.
            if (cand_is_pin) {
                out_deferred = true;
            }
            return -1;
        }

        // Admission control for non-pin/non-lookahead promotions: do not evict a hotter expert for a colder one.
        if (!cand_is_pin && !cand_is_lookahead) {
            const float threshold = best_score * params.admission_hysteresis;
            if (cand_score <= threshold) {
                return -1;
            }
        }

        // Evict `best_slot` using Dekker seq_cst unlink + active_readers check.
        const int64_t old_idx = expert_index(slots[best_slot].layer, slots[best_slot].expert);
        experts[old_idx].resident_slot.store(-1, std::memory_order_seq_cst);
        slots[best_slot].state.store(SLOT_EVICTING, std::memory_order_seq_cst);
        evictions.fetch_add(1, std::memory_order_relaxed);

        if (slots[best_slot].active_readers.load(std::memory_order_seq_cst) == 0) {
            // Exclusively owned by worker; safe to reuse immediately (occupied_slots unchanged).
            slots[best_slot].layer  = -1;
            slots[best_slot].expert = -1;
            slots[best_slot].pinned = false;
            return best_slot;
        }

        // A reader is currently inside `best_slot`. Defer reclamation until active_readers == 0.
        evicting_slots.push_back(best_slot);
        if (cand_is_pin) {
            out_deferred = true;
        }
        return -1;
    }

    void process_request(const promo_req & req, bool & out_requeue_pin) {
        out_requeue_pin = false;
        if (!valid_coords(req.layer, req.expert) || n_slots <= 0) {
            return;
        }

        const int64_t idx = expert_index(req.layer, req.expert);
        expert_entry & entry = experts[idx];

        if (req.kind == REQ_UNPIN) {
            entry.is_super_expert.store(false, std::memory_order_release);
            const int32_t rs = entry.resident_slot.load(std::memory_order_acquire);
            if (rs >= 0 && slots[rs].pinned) {
                slots[rs].pinned = false;
                worker_pinned_slots--;
                pinned_super_experts.store((uint64_t) worker_pinned_slots, std::memory_order_relaxed);
            }
            if (entry.inflight_slot >= 0 && slots[entry.inflight_slot].pinned) {
                slots[entry.inflight_slot].pinned = false;
                worker_pinned_slots--;
                pinned_super_experts.store((uint64_t) worker_pinned_slots, std::memory_order_relaxed);
            }
            return;
        }

        const bool want_pin = (req.kind == REQ_PIN) || entry.is_super_expert.load(std::memory_order_acquire);

        // Already RESIDENT?
        const int32_t rs = entry.resident_slot.load(std::memory_order_acquire);
        if (rs >= 0) {
            if (want_pin && !slots[rs].pinned && worker_pinned_slots < n_slots) {
                slots[rs].pinned = true;
                worker_pinned_slots++;
                pinned_super_experts.store((uint64_t) worker_pinned_slots, std::memory_order_relaxed);
            }
            return;
        }

        // Already IN_FLIGHT?
        if (entry.inflight_slot >= 0) {
            if (want_pin && !slots[entry.inflight_slot].pinned && worker_pinned_slots < n_slots) {
                slots[entry.inflight_slot].pinned = true;
                worker_pinned_slots++;
                pinned_super_experts.store((uint64_t) worker_pinned_slots, std::memory_order_relaxed);
            }
            return;
        }

        // Must have registered high-precision host weights.
        if (!entry.host_ready.load(std::memory_order_acquire)) {
            return;
        }
        const uint8_t * host_ptr = get_host_ptr_existing(req.layer, req.expert);
        if (!host_ptr) {
            return;
        }

        if (want_pin && worker_pinned_slots >= n_slots) {
            // Cannot pin more than n_slots experts; drop cleanly.
            return;
        }

        const bool is_lookahead = (req.kind == REQ_LOOKAHEAD);
        bool deferred = false;
        const int32_t s = acquire_slot_for_promotion(req.layer, req.expert, want_pin, is_lookahead, deferred);
        if (s < 0) {
            if (deferred && want_pin) {
                out_requeue_pin = true;
            }
            return;
        }

        slots[s].layer          = req.layer;
        slots[s].expert         = req.expert;
        slots[s].pinned         = want_pin;
        slots[s].from_lookahead = is_lookahead;
        if (want_pin) {
            worker_pinned_slots++;
            pinned_super_experts.store((uint64_t) worker_pinned_slots, std::memory_order_relaxed);
        }
        slots[s].state.store(SLOT_IN_FLIGHT, std::memory_order_release);
        entry.inflight_slot = s;

        bool copy_ok = true;
#if LLAMA_DYNAEXQ_CUDA
        if (use_cuda) {
            cudaError_t err = cudaMemcpyAsync(
                slots[s].device_ptr,
                host_ptr,
                params.expert_bytes,
                cudaMemcpyHostToDevice,
                copy_stream);
            if (err == cudaSuccess) {
                err = cudaEventRecord(slots[s].copy_event, copy_stream);
            }
            copy_ok = (err == cudaSuccess);
        } else
#endif
        {
            std::memcpy(slots[s].device_ptr, host_ptr, params.expert_bytes);
        }

        if (!copy_ok) {
            entry.inflight_slot = -1;
            if (slots[s].pinned) {
                slots[s].pinned = false;
                worker_pinned_slots--;
                pinned_super_experts.store((uint64_t) worker_pinned_slots, std::memory_order_relaxed);
            }
            slots[s].layer  = -1;
            slots[s].expert = -1;
            slots[s].state.store(SLOT_FREE, std::memory_order_release);
            occupied_slots.fetch_sub(1, std::memory_order_relaxed);
            return;
        }

        if (params.simulated_copy_delay_us > 0) {
            slots[s].ready_time = std::chrono::steady_clock::now()
                + std::chrono::microseconds(params.simulated_copy_delay_us);
        } else {
            slots[s].ready_time = std::chrono::steady_clock::time_point{};
        }

        inflight_slots.push_back(s);
        inflight_count.store((uint32_t) inflight_slots.size(), std::memory_order_release);

        // On synchronous CPU with zero simulated delay, complete immediately without waiting another tick.
        if (!use_cuda && params.simulated_copy_delay_us == 0) {
            poll_inflight_and_evicting();
        }
    }

    void worker_loop() {
#if LLAMA_DYNAEXQ_CUDA
        if (use_cuda) {
            cudaSetDevice(params.device_id);
        }
#endif
        while (true) {
            promo_req req{};
            bool has_req = false;
            bool short_wait = false;

            // Fast-path drain of high-priority SPICE lookahead ring without taking queue_mtx
            // unless we need to check pin_queue or go to sleep.
            {
                std::unique_lock<std::mutex> lk(queue_mtx);
                while (!stop && pin_queue.empty() &&
                       lookahead_pending.load(std::memory_order_seq_cst) == 0 &&
                       normal_queue.empty()) {
                    worker_processing = false;
                    worker_sleeping.store(true, std::memory_order_seq_cst);
                    // Dekker re-check after advertising worker_sleeping so lock-free lookahead
                    // producers can never miss a wakeup.
                    if (lookahead_pending.load(std::memory_order_seq_cst) > 0) {
                        worker_sleeping.store(false, std::memory_order_relaxed);
                        break;
                    }
                    if (inflight_slots.empty() && evicting_slots.empty()) {
                        drain_cv.notify_all();
                        worker_cv.wait(lk);
                    } else {
                        // Poll in-flight CUDA events or draining EVICTING readers without blocking inference.
                        if (inflight_slots.empty()) {
                            // Only evicting_slots waiting for readers; drain_promotions may proceed once
                            // no promotion work remains in queues/inflight.
                            drain_cv.notify_all();
                        }
                        worker_cv.wait_for(lk, std::chrono::microseconds(50));
                        worker_sleeping.store(false, std::memory_order_relaxed);
                        break;
                    }
                    worker_sleeping.store(false, std::memory_order_relaxed);
                }
                if (stop && pin_queue.empty() &&
                    lookahead_pending.load(std::memory_order_seq_cst) == 0 &&
                    normal_queue.empty()) {
                    worker_processing = false;
                    drain_cv.notify_all();
                    break;
                }
                if (!pin_queue.empty()) {
                    req = pin_queue.front();
                    pin_queue.pop_front();
                    has_req = true;
                    worker_processing = true;
                } else if (try_pop_lookahead(req)) {
                    has_req = true;
                    worker_processing = true;
                    if (valid_coords(req.layer, req.expert)) {
                        experts[expert_index(req.layer, req.expert)].lookahead_enqueued.store(false, std::memory_order_release);
                    }
                } else if (!normal_queue.empty()) {
                    req = normal_queue.front();
                    normal_queue.pop_front();
                    has_req = true;
                    worker_processing = true;
                    if (valid_coords(req.layer, req.expert)) {
                        experts[expert_index(req.layer, req.expert)].enqueued.store(false, std::memory_order_release);
                    }
                }
            }

            poll_inflight_and_evicting();

            if (has_req) {
                bool requeue_pin = false;
                process_request(req, requeue_pin);
                if (requeue_pin) {
                    std::lock_guard<std::mutex> lk(queue_mtx);
                    if (!stop) {
                        pin_queue.push_back(req);
                        short_wait = true;
                    }
                }
                poll_inflight_and_evicting();
            }

            if (short_wait) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }
};

// =================================================================================================
// Public C API Implementation
// =================================================================================================

struct llama_dynaexq_params llama_dynaexq_default_params(void) {
    struct llama_dynaexq_params p;
    p.n_layer                 = 1;
    p.n_expert                = 64;
    p.expert_bytes            = 4096;
    p.vram_budget_bytes       = 0;
    p.hp_dtype                = LLAMA_DYNAEXQ_DTYPE_FP8_E4M3;
    p.device_id               = 0;
    p.ewma_alpha              = 0.05f;
    p.super_expert_bonus      = 1000.0f;
    p.admission_hysteresis    = 1.05f;
    p.promote_top_k           = 0;
    p.simulated_copy_delay_us = 0;
    return p;
}

struct llama_dynaexq_manager * llama_dynaexq_create(
        const struct llama_dynaexq_params * params) {
    if (!params) {
        return nullptr;
    }
    auto * mgr = new (std::nothrow) llama_dynaexq_manager();
    if (!mgr) {
        return nullptr;
    }
    mgr->pimpl = new (std::nothrow) llama_dynaexq_manager::impl();
    if (!mgr->pimpl) {
        delete mgr;
        return nullptr;
    }
    if (!mgr->pimpl->init(mgr, *params)) {
        delete mgr->pimpl;
        delete mgr;
        return nullptr;
    }
    return mgr;
}

void llama_dynaexq_free(struct llama_dynaexq_manager * mgr) {
    if (!mgr) {
        return;
    }
    delete mgr->pimpl;
    mgr->pimpl = nullptr;
    delete mgr;
}

bool llama_dynaexq_is_cuda(const struct llama_dynaexq_manager * mgr) {
    return mgr && mgr->pimpl && mgr->pimpl->use_cuda;
}

int32_t llama_dynaexq_slot_capacity(const struct llama_dynaexq_manager * mgr) {
    return (mgr && mgr->pimpl) ? mgr->pimpl->n_slots : 0;
}

enum llama_dynaexq_hp_dtype llama_dynaexq_get_hp_dtype(
        const struct llama_dynaexq_manager * mgr) {
    return (mgr && mgr->pimpl) ? mgr->pimpl->params.hp_dtype : LLAMA_DYNAEXQ_DTYPE_FP8_E4M3;
}

size_t llama_dynaexq_get_expert_bytes(const struct llama_dynaexq_manager * mgr) {
    return (mgr && mgr->pimpl) ? mgr->pimpl->params.expert_bytes : 0;
}

int32_t llama_dynaexq_get_n_layer(const struct llama_dynaexq_manager * mgr) {
    return (mgr && mgr->pimpl) ? mgr->pimpl->params.n_layer : 0;
}

int32_t llama_dynaexq_get_n_expert(const struct llama_dynaexq_manager * mgr) {
    return (mgr && mgr->pimpl) ? mgr->pimpl->params.n_expert : 0;
}

int32_t llama_dynaexq_get_device_id(const struct llama_dynaexq_manager * mgr) {
    return (mgr && mgr->pimpl) ? mgr->pimpl->params.device_id : -1;
}

bool llama_dynaexq_register_floor_expert(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer,
        int32_t                             expert,
        const void                        * floor_ptr) {
    if (!mgr || !mgr->pimpl || !mgr->pimpl->valid_coords(layer, expert)) {
        return false;
    }
    mgr->pimpl->experts[mgr->pimpl->expert_index(layer, expert)].floor_ptr.store(floor_ptr, std::memory_order_release);
    return true;
}

const void * llama_dynaexq_get_floor_expert(
        const struct llama_dynaexq_manager * mgr,
        int32_t                                   layer,
        int32_t                                   expert) {
    if (!mgr || !mgr->pimpl || !mgr->pimpl->valid_coords(layer, expert)) {
        return nullptr;
    }
    return mgr->pimpl->experts[mgr->pimpl->expert_index(layer, expert)].floor_ptr.load(std::memory_order_acquire);
}

void * llama_dynaexq_get_host_expert_ptr(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer,
        int32_t                             expert) {
    if (!mgr || !mgr->pimpl) {
        return nullptr;
    }
    return mgr->pimpl->get_host_ptr(layer, expert);
}

bool llama_dynaexq_mark_host_expert_ready(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer,
        int32_t                             expert) {
    if (!mgr || !mgr->pimpl || !mgr->pimpl->valid_coords(layer, expert)) {
        return false;
    }
    auto * p = mgr->pimpl;
    if (!p->get_host_ptr_existing(layer, expert)) {
        return false;
    }
    expert_entry & entry = p->experts[p->expert_index(layer, expert)];
    entry.host_ready.store(true, std::memory_order_release);

    if (entry.is_super_expert.load(std::memory_order_acquire) && p->n_slots > 0) {
        {
            std::lock_guard<std::mutex> lk(p->queue_mtx);
            p->pin_queue.push_back(promo_req{layer, expert, REQ_PIN});
        }
        p->worker_cv.notify_one();
    }
    return true;
}

bool llama_dynaexq_register_host_expert(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer,
        int32_t                             expert,
        const void                        * src_data,
        size_t                              n_bytes) {
    if (!mgr || !mgr->pimpl || !src_data || n_bytes == 0) {
        return false;
    }
    auto * p = mgr->pimpl;
    if (!p->valid_coords(layer, expert) || n_bytes > p->params.expert_bytes) {
        return false;
    }
    uint8_t * dst = p->get_host_ptr(layer, expert);
    if (!dst) {
        return false;
    }
    std::memcpy(dst, src_data, n_bytes);
    if (n_bytes < p->params.expert_bytes) {
        std::memset(dst + n_bytes, 0, p->params.expert_bytes - n_bytes);
    }
    return llama_dynaexq_mark_host_expert_ready(mgr, layer, expert);
}

int32_t llama_dynaexq_pin_super_experts(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer,
        const int32_t                     * se_ids,
        int32_t                             n_se_ids) {
    if (!mgr || !mgr->pimpl || !se_ids || n_se_ids <= 0 || layer < 0 || layer >= mgr->pimpl->params.n_layer) {
        return 0;
    }
    auto * p = mgr->pimpl;
    if (p->n_slots <= 0) {
        return 0;
    }

    int32_t accepted = 0;
    std::vector<int32_t> to_enqueue;
    to_enqueue.reserve((size_t) n_se_ids);

    for (int32_t i = 0; i < n_se_ids; ++i) {
        const int32_t e = se_ids[i];
        if (e < 0 || e >= p->params.n_expert) {
            continue;
        }
        expert_entry & entry = p->experts[p->expert_index(layer, e)];
        entry.is_super_expert.store(true, std::memory_order_release);
        to_enqueue.push_back(e);
        accepted++;
    }

    if (!to_enqueue.empty()) {
        {
            std::lock_guard<std::mutex> lk(p->queue_mtx);
            for (int32_t e : to_enqueue) {
                p->pin_queue.push_back(promo_req{layer, e, REQ_PIN});
            }
        }
        p->worker_cv.notify_one();
    }
    return accepted;
}

int32_t llama_dynaexq_unpin_super_experts(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer,
        const int32_t                     * se_ids,
        int32_t                             n_se_ids) {
    if (!mgr || !mgr->pimpl || !se_ids || n_se_ids <= 0 || layer < 0 || layer >= mgr->pimpl->params.n_layer) {
        return 0;
    }
    auto * p = mgr->pimpl;
    int32_t count = 0;
    std::vector<int32_t> to_enqueue;
    to_enqueue.reserve((size_t) n_se_ids);

    for (int32_t i = 0; i < n_se_ids; ++i) {
        const int32_t e = se_ids[i];
        if (e < 0 || e >= p->params.n_expert) {
            continue;
        }
        p->experts[p->expert_index(layer, e)].is_super_expert.store(false, std::memory_order_release);
        to_enqueue.push_back(e);
        count++;
    }

    if (!to_enqueue.empty()) {
        {
            std::lock_guard<std::mutex> lk(p->queue_mtx);
            for (int32_t e : to_enqueue) {
                p->pin_queue.push_back(promo_req{layer, e, REQ_UNPIN});
            }
        }
        p->worker_cv.notify_one();
    }
    return count;
}

void llama_dynaexq_record_routing(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer,
        const int32_t                     * expert_ids,
        int32_t                             n_ids) {
    if (!mgr || !mgr->pimpl || !expert_ids || n_ids <= 0 || layer < 0 || layer >= mgr->pimpl->params.n_layer) {
        return;
    }
    auto * p = mgr->pimpl;
    const uint64_t step = p->layer_steps[layer].fetch_add(1, std::memory_order_relaxed) + 1;

    struct cand_item {
        int32_t expert;
        float   score;
    };
    cand_item stack_cands[32];
    std::vector<cand_item> heap_cands;
    cand_item * cands = stack_cands;
    if (n_ids > 32) {
        heap_cands.resize((size_t) n_ids);
        cands = heap_cands.data();
    }
    int32_t n_cands = 0;

    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t e = expert_ids[i];
        if (e < 0 || e >= p->params.n_expert) {
            continue;
        }
        expert_entry & entry = p->experts[p->expert_index(layer, e)];

        const uint32_t step32 = (uint32_t) std::min<uint64_t>(step, 0xFFFFFFFFu);
        uint64_t cur_packed = entry.ewma_state.load(std::memory_order_relaxed);
        float new_ewma = 0.0f;
        for (;;) {
            const uint32_t prev_step = (uint32_t) (cur_packed >> 32);
            const float    prev_ewma = bits_to_float((uint32_t) (cur_packed & 0xFFFFFFFFu));
            float decayed = prev_ewma;
            if (step32 > prev_step && prev_ewma > 0.0f) {
                const float arg = p->ewma_lambda * (float) (step32 - prev_step);
                decayed = (arg > 30.0f) ? 0.0f : (prev_ewma * std::exp(-arg));
            }
            new_ewma = std::min(1.0f, decayed + p->params.ewma_alpha);
            const uint32_t next_step = std::max(prev_step, step32);
            const uint64_t next_packed = ((uint64_t) next_step << 32) | (uint64_t) float_to_bits(new_ewma);
            if (entry.ewma_state.compare_exchange_weak(
                    cur_packed, next_packed, std::memory_order_relaxed, std::memory_order_relaxed)) {
                break;
            }
        }

        // Only enqueue uncached experts that have high-precision weights in host RAM.
        if (p->n_slots > 0 &&
            entry.resident_slot.load(std::memory_order_acquire) < 0 &&
            entry.host_ready.load(std::memory_order_acquire)) {
            const float score = new_ewma
                + (entry.is_super_expert.load(std::memory_order_relaxed) ? p->params.super_expert_bonus : 0.0f);
            cands[n_cands++] = cand_item{e, score};
        }
    }

    if (n_cands == 0) {
        return;
    }

    int32_t limit = n_cands;
    if (p->params.promote_top_k > 0 && p->params.promote_top_k < n_cands) {
        limit = p->params.promote_top_k;
        std::partial_sort(
            cands,
            cands + limit,
            cands + n_cands,
            [](const cand_item & a, const cand_item & b) { return a.score > b.score; });
    }

    int32_t stack_push[32];
    std::vector<int32_t> heap_push;
    int32_t * to_push = stack_push;
    if (limit > 32) {
        heap_push.resize((size_t) limit);
        to_push = heap_push.data();
    }
    int32_t n_push = 0;

    for (int32_t i = 0; i < limit; ++i) {
        const int32_t e = cands[i].expert;
        expert_entry & entry = p->experts[p->expert_index(layer, e)];
        if (!entry.enqueued.exchange(true, std::memory_order_acq_rel)) {
            to_push[n_push++] = e;
        }
    }

    if (n_push > 0) {
        {
            std::lock_guard<std::mutex> lk(p->queue_mtx);
            for (int32_t i = 0; i < n_push; ++i) {
                p->normal_queue.push_back(promo_req{layer, to_push[i], REQ_PROMOTE});
            }
        }
        p->worker_cv.notify_one();
    }
}

int32_t llama_dynaexq_prefetch_lookahead(
        struct llama_dynaexq_manager * mgr,
        int32_t                             next_layer,
        const int32_t                     * expert_ids,
        int32_t                             n_ids) {
    if (!mgr || !mgr->pimpl || !expert_ids || n_ids <= 0 ||
        next_layer < 0 || next_layer >= mgr->pimpl->params.n_layer) {
        return 0;
    }
    auto * p = mgr->pimpl;
    if (p->n_slots <= 0) {
        return 0;
    }

    int32_t pushed = 0;
    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t e = expert_ids[i];
        if (e < 0 || e >= p->params.n_expert) {
            continue;
        }
        expert_entry & entry = p->experts[p->expert_index(next_layer, e)];
        if (entry.resident_slot.load(std::memory_order_acquire) >= 0) {
            continue;
        }
        if (!entry.host_ready.load(std::memory_order_acquire)) {
            continue;
        }
        if (entry.lookahead_enqueued.exchange(true, std::memory_order_acq_rel)) {
            continue;
        }
        if (p->try_push_lookahead(next_layer, e)) {
            p->lookahead_enqueued_total.fetch_add(1, std::memory_order_relaxed);
            pushed++;
        } else {
            entry.lookahead_enqueued.store(false, std::memory_order_release);
            break;
        }
    }

    if (pushed > 0 && p->worker_sleeping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(p->queue_mtx);
        p->worker_cv.notify_one();
    }
    return pushed;
}

uint64_t llama_dynaexq_lookahead_enqueued_count(
        const struct llama_dynaexq_manager * mgr) {
    return (mgr && mgr->pimpl) ? mgr->pimpl->lookahead_enqueued_total.load(std::memory_order_relaxed) : 0;
}

uint64_t llama_dynaexq_lookahead_promotions_count(
        const struct llama_dynaexq_manager * mgr) {
    return (mgr && mgr->pimpl) ? mgr->pimpl->lookahead_promotions_total.load(std::memory_order_relaxed) : 0;
}

int32_t llama_dynaexq_record_layer_routing(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer,
        const int32_t                     * expert_ids,
        int32_t                             n_ids) {
    if (!mgr || !mgr->pimpl || !expert_ids || n_ids <= 0 ||
        layer < 0 || layer >= mgr->pimpl->params.n_layer) {
        return 0;
    }
    auto * p = mgr->pimpl;

    // Filter and deduplicate active expert IDs for this layer (stack fast-path up to 32, heap fallback beyond).
    int32_t stack_cur[DYNAEXQ_STMOE_MAX_ACTIVE];
    std::vector<int32_t> heap_cur;
    int32_t * cur_ids = stack_cur;
    if (n_ids > DYNAEXQ_STMOE_MAX_ACTIVE) {
        heap_cur.resize((size_t) n_ids);
        cur_ids = heap_cur.data();
    }
    int32_t n_cur = 0;
    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t e = expert_ids[i];
        if (e < 0 || e >= p->params.n_expert) {
            continue;
        }
        bool dup = false;
        for (int32_t j = 0; j < n_cur; ++j) {
            if (cur_ids[j] == e) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            cur_ids[n_cur++] = e;
        }
    }
    if (n_cur == 0) {
        return 0;
    }

    // Lock invariant: `stmoe_layer_mtx[k]` guards both `stmoe_last_active[k]` and
    // transition rows `stmoe_transitions[k * n_expert .. (k + 1) * n_expert - 1]`
    // (outgoing transitions from layer `k` to layer `k + 1`).
    // 1. Update sparse EWMA transitions from `(layer - 1)`'s active experts to `layer`'s active experts.
    if (layer > 0 && p->stmoe_transitions) {
        const int32_t prev_layer = layer - 1;
        std::lock_guard<std::mutex> lk(p->stmoe_layer_mtx[prev_layer]);
        const stmoe_layer_state & prev = p->stmoe_last_active[prev_layer];
        for (int32_t i = 0; i < prev.n_active; ++i) {
            const int32_t src_e = prev.active[i];
            if (src_e >= 0 && src_e < p->params.n_expert) {
                stmoe_transition_row & row = p->stmoe_transitions[(size_t) prev_layer * (size_t) p->params.n_expert + (size_t) src_e];
                stmoe_update_row(row, cur_ids, n_cur);
            }
        }
    }

    // 2. Store `layer`'s active experts and predict top-k_prefetch experts for `layer + 1`.
    int32_t pred_ids[DYNAEXQ_STMOE_TOP_K];
    int32_t n_pred = 0;
    const int32_t k_prefetch = (p->params.promote_top_k > 0)
        ? std::min(p->params.promote_top_k, DYNAEXQ_STMOE_TOP_K)
        : DYNAEXQ_STMOE_TOP_K;
    {
        std::lock_guard<std::mutex> lk(p->stmoe_layer_mtx[layer]);
        stmoe_layer_state & st = p->stmoe_last_active[layer];
        const int32_t n_store = std::min(n_cur, DYNAEXQ_STMOE_MAX_ACTIVE);
        st.n_active = n_store;
        for (int32_t i = 0; i < n_store; ++i) {
            st.active[i] = cur_ids[i];
        }
        if (layer + 1 < p->params.n_layer) {
            n_pred = p->predict_next_layer_locked(layer, cur_ids, n_cur, pred_ids, k_prefetch);
        }
    }

    if (n_pred <= 0) {
        return 0;
    }
    p->stmoe_predictions_total.fetch_add((uint64_t) n_pred, std::memory_order_relaxed);
    return llama_dynaexq_prefetch_lookahead(mgr, layer + 1, pred_ids, n_pred);
}

int32_t llama_dynaexq_predict_next_layer(
        const struct llama_dynaexq_manager * mgr,
        int32_t                                   layer,
        const int32_t                           * expert_ids,
        int32_t                                   n_ids,
        int32_t                                 * out_next_experts,
        int32_t                                   max_out) {
    if (!mgr || !mgr->pimpl || !expert_ids || !out_next_experts ||
        n_ids <= 0 || max_out <= 0 ||
        layer < 0 || layer + 1 >= mgr->pimpl->params.n_layer) {
        return 0;
    }
    const auto * p = mgr->pimpl;

    // Deduplicate input experts so duplicate IDs do not skew transition scores.
    int32_t stack_src[DYNAEXQ_STMOE_MAX_ACTIVE];
    std::vector<int32_t> heap_src;
    int32_t * src = stack_src;
    if (n_ids > DYNAEXQ_STMOE_MAX_ACTIVE) {
        heap_src.resize((size_t) n_ids);
        src = heap_src.data();
    }
    int32_t n_src = 0;
    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t e = expert_ids[i];
        if (e < 0 || e >= p->params.n_expert) {
            continue;
        }
        bool dup = false;
        for (int32_t j = 0; j < n_src; ++j) {
            if (src[j] == e) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            src[n_src++] = e;
        }
    }
    if (n_src == 0) {
        return 0;
    }

    std::lock_guard<std::mutex> lk(p->stmoe_layer_mtx[layer]);
    return p->predict_next_layer_locked(layer, src, n_src, out_next_experts, max_out);
}

int32_t llama_dynaexq_prefetch_speculative(
        struct llama_dynaexq_manager * mgr,
        int32_t                             start_layer,
        int32_t                             n_layers,
        const int32_t                     * draft_expert_ids,
        int32_t                             n_experts_per_layer,
        int32_t                             n_draft_tokens) {
    if (!mgr || !mgr->pimpl || !draft_expert_ids ||
        start_layer < 0 || n_layers <= 0 || n_experts_per_layer <= 0 || n_draft_tokens <= 0) {
        return 0;
    }
    auto * p = mgr->pimpl;
    if (p->n_slots <= 0 || start_layer >= p->params.n_layer) {
        return 0;
    }

    const int32_t end_layer = std::min(p->params.n_layer,
        (start_layer <= p->params.n_layer - n_layers) ? (start_layer + n_layers) : p->params.n_layer);
    const int32_t active_layers = end_layer - start_layer;
    if (active_layers <= 0) {
        return 0;
    }

    int32_t total_pushed = 0;
    std::vector<scored_expert_cand> cands;
    std::vector<int32_t> sorted_ids;

    // Enqueue earlier layers first so target verification hits prefetched experts in execution order.
    for (int32_t l_off = 0; l_off < active_layers; ++l_off) {
        cands.clear();
        float token_conf = 1.0f; // geometric draft acceptance decay across speculative positions

        for (int32_t t = 0; t < n_draft_tokens; ++t) {
            const size_t base = ((size_t) t * (size_t) n_layers + (size_t) l_off) * (size_t) n_experts_per_layer;
            for (int32_t k = 0; k < n_experts_per_layer; ++k) {
                const int32_t e = draft_expert_ids[base + (size_t) k];
                if (e < 0 || e >= p->params.n_expert) {
                    continue;
                }
                // Slight position bonus for top-ranked router picks within the same draft token.
                const float pick_score = token_conf * (1.0f - 0.01f * (float) std::min<int32_t>(k, 32));
                bool found = false;
                for (auto & c : cands) {
                    if (c.expert == e) {
                        c.score += pick_score;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    cands.push_back(scored_expert_cand{e, pick_score});
                }
            }
            token_conf *= 0.85f;
        }

        if (cands.empty()) {
            continue;
        }

        std::sort(cands.begin(), cands.end(), [](const scored_expert_cand & a, const scored_expert_cand & b) {
            if (a.score != b.score) {
                return a.score > b.score;
            }
            return a.expert < b.expert;
        });

        sorted_ids.resize(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            sorted_ids[i] = cands[i].expert;
        }

        const int32_t pushed = llama_dynaexq_prefetch_lookahead(
            mgr, start_layer + l_off, sorted_ids.data(), (int32_t) sorted_ids.size());
        total_pushed += pushed;
    }

    if (total_pushed > 0) {
        p->spec_prefetch_total.fetch_add((uint64_t) total_pushed, std::memory_order_relaxed);
    }
    return total_pushed;
}

uint64_t llama_dynaexq_stmoe_predictions_count(
        const struct llama_dynaexq_manager * mgr) {
    return (mgr && mgr->pimpl) ? mgr->pimpl->stmoe_predictions_total.load(std::memory_order_relaxed) : 0;
}

uint64_t llama_dynaexq_spec_prefetch_count(
        const struct llama_dynaexq_manager * mgr) {
    return (mgr && mgr->pimpl) ? mgr->pimpl->spec_prefetch_total.load(std::memory_order_relaxed) : 0;
}

void * llama_dynaexq_get_lookahead_cookie(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer) {
    if (!mgr || !mgr->pimpl || layer < 0 || layer >= mgr->pimpl->params.n_layer) {
        return nullptr;
    }
    return (void *) &mgr->pimpl->lookahead_cookies[layer];
}

void llama_dynaexq_lookahead_ggml_custom_cb(
        struct ggml_tensor       * dst,
        const struct ggml_tensor * a,
        int                        ith,
        int                        nth,
        void                     * userdata) {
    (void) dst;
    (void) nth;
    if (ith != 0 || !a || !a->data || !userdata || a->type != GGML_TYPE_I32) {
        return;
    }
    const auto * cookie = (const dynaexq_lookahead_cookie *) userdata;
    if (!cookie->mgr || cookie->layer < 0) {
        return;
    }
    const int64_t n_elems = ggml_nelements(a);
    if (n_elems <= 0) {
        return;
    }
    const int32_t n_ids = (int32_t) std::min<int64_t>(n_elems, 1024);
    if (a->buffer && !ggml_backend_buffer_is_host(a->buffer)) {
        // Custom ops execute on CPU; reading a non-host device tensor via ggml_backend_tensor_get
        // without owning the producing GPU stream would race async compute and stall inference.
        return;
    }
    llama_dynaexq_prefetch_lookahead(cookie->mgr, cookie->layer, (const int32_t *) a->data, n_ids);
}

int32_t llama_dynaexq_probe_resident_slots(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer,
        const int32_t                     * expert_ids,
        int32_t                             n_ids,
        uint8_t                           * out_is_resident) {
    if (!mgr || !mgr->pimpl || !expert_ids || n_ids <= 0 ||
        layer < 0 || layer >= mgr->pimpl->params.n_layer) {
        return 0;
    }
    auto * p = mgr->pimpl;
    int32_t hits = 0;

    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t e = expert_ids[i];
        if (out_is_resident) {
            out_is_resident[i] = 0;
        }
        if (e < 0 || e >= p->params.n_expert || p->n_slots <= 0) {
            continue;
        }
        const int64_t idx = p->expert_index(layer, e);
        const int32_t s = p->experts[idx].resident_slot.load(std::memory_order_acquire);
        if (s >= 0 && p->slots[s].state.load(std::memory_order_acquire) == SLOT_RESIDENT) {
            const uint64_t tick = p->access_clock.fetch_add(1, std::memory_order_relaxed) + 1;
            p->slots[s].last_access_tick.store(tick, std::memory_order_relaxed);
            if (out_is_resident) {
                out_is_resident[i] = 1;
            }
            hits++;
        }
    }

    p->total_lookups.fetch_add((uint64_t) n_ids, std::memory_order_relaxed);
    p->hot_hits.fetch_add((uint64_t) hits, std::memory_order_relaxed);
    p->floor_fallbacks.fetch_add((uint64_t) (n_ids - hits), std::memory_order_relaxed);
    return hits;
}

int32_t llama_dynaexq_acquire_resident_slots(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer,
        const int32_t                     * expert_ids,
        int32_t                             n_ids,
        void                             ** out_slot_ptrs,
        int32_t                           * out_slot_handles) {
    if (!mgr || !mgr->pimpl || !expert_ids || !out_slot_ptrs || !out_slot_handles || n_ids <= 0 ||
        layer < 0 || layer >= mgr->pimpl->params.n_layer) {
        return 0;
    }
    auto * p = mgr->pimpl;
    int32_t hits = 0;

    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t e = expert_ids[i];
        out_slot_ptrs[i]    = nullptr;
        out_slot_handles[i] = -1;
        if (e < 0 || e >= p->params.n_expert || p->n_slots <= 0) {
            continue;
        }
        const int64_t idx = p->expert_index(layer, e);
        const int32_t s   = p->experts[idx].resident_slot.load(std::memory_order_acquire);
        if (s < 0) {
            continue;
        }

        // Lock-free Dekker handshake preventing worker eviction from reusing slot `s`
        // while this reader holds an active handle.
        p->slots[s].active_readers.fetch_add(1, std::memory_order_seq_cst);
        if (p->slots[s].state.load(std::memory_order_seq_cst) == SLOT_RESIDENT &&
            p->experts[idx].resident_slot.load(std::memory_order_seq_cst) == s) {
            const uint64_t tick = p->access_clock.fetch_add(1, std::memory_order_relaxed) + 1;
            p->slots[s].last_access_tick.store(tick, std::memory_order_relaxed);
            out_slot_ptrs[i]    = p->slots[s].device_ptr;
            out_slot_handles[i] = s;
            hits++;
        } else {
            p->slots[s].active_readers.fetch_sub(1, std::memory_order_release);
        }
    }

    p->total_lookups.fetch_add((uint64_t) n_ids, std::memory_order_relaxed);
    p->hot_hits.fetch_add((uint64_t) hits, std::memory_order_relaxed);
    p->floor_fallbacks.fetch_add((uint64_t) (n_ids - hits), std::memory_order_relaxed);
    return hits;
}

void llama_dynaexq_release_slots(
        struct llama_dynaexq_manager * mgr,
        const int32_t                     * slot_handles,
        int32_t                             n_ids) {
    if (!mgr || !mgr->pimpl || !slot_handles || n_ids <= 0) {
        return;
    }
    auto * p = mgr->pimpl;
    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t s = slot_handles[i];
        if (s >= 0 && s < p->n_slots) {
            p->slots[s].active_readers.fetch_sub(1, std::memory_order_release);
        }
    }
}

bool llama_dynaexq_copy_slot_to_host(
        const struct llama_dynaexq_manager * mgr,
        const void                              * slot_ptr,
        void                                    * dst_host,
        size_t                                    n_bytes) {
    if (!mgr || !mgr->pimpl || !slot_ptr || !dst_host || n_bytes == 0) {
        return false;
    }
    const auto * p = mgr->pimpl;
    if (n_bytes > p->params.expert_bytes) {
        return false;
    }
#if LLAMA_DYNAEXQ_CUDA
    if (p->use_cuda) {
        cudaSetDevice(p->params.device_id);
        return cudaMemcpy(dst_host, slot_ptr, n_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
#endif
    std::memcpy(dst_host, slot_ptr, n_bytes);
    return true;
}

void llama_dynaexq_drain_promotions(struct llama_dynaexq_manager * mgr) {
    if (!mgr || !mgr->pimpl) {
        return;
    }
    auto * p = mgr->pimpl;
    std::unique_lock<std::mutex> lk(p->queue_mtx);
    p->worker_cv.notify_one();
    p->drain_cv.wait(lk, [p]() {
        return p->stop ||
               (p->pin_queue.empty() &&
                p->lookahead_pending.load(std::memory_order_acquire) == 0 &&
                p->normal_queue.empty() &&
                !p->worker_processing &&
                p->inflight_count.load(std::memory_order_acquire) == 0);
    });
}

struct llama_dynaexq_stats llama_dynaexq_stats_get(
        const struct llama_dynaexq_manager * mgr) {
    struct llama_dynaexq_stats st{};
    if (!mgr || !mgr->pimpl) {
        return st;
    }
    const auto * p = mgr->pimpl;
    st.total_lookups        = p->total_lookups.load(std::memory_order_relaxed);
    st.hot_hits             = p->hot_hits.load(std::memory_order_relaxed);
    st.floor_fallbacks      = p->floor_fallbacks.load(std::memory_order_relaxed);
    st.promotions_completed = p->promotions_completed.load(std::memory_order_relaxed);
    st.evictions            = p->evictions.load(std::memory_order_relaxed);
    st.pinned_super_experts = p->pinned_super_experts.load(std::memory_order_relaxed);
    st.bytes_used           = (size_t) p->occupied_slots.load(std::memory_order_relaxed) * p->params.expert_bytes;
    st.bytes_budget         = p->params.vram_budget_bytes;
    st.hit_rate             = (st.total_lookups > 0)
        ? ((double) st.hot_hits / (double) st.total_lookups)
        : 0.0;
    return st;
}

void llama_dynaexq_reset_stats(struct llama_dynaexq_manager * mgr) {
    if (!mgr || !mgr->pimpl) {
        return;
    }
    auto * p = mgr->pimpl;
    p->total_lookups.store(0, std::memory_order_relaxed);
    p->hot_hits.store(0, std::memory_order_relaxed);
    p->floor_fallbacks.store(0, std::memory_order_relaxed);
}

// =================================================================================================
// Packing & Routed Evaluation Helpers
// =================================================================================================

size_t llama_dynaexq_fp8_expert_bytes(int32_t d_out, int32_t d_in) {
    if (d_out <= 0 || d_in <= 0) {
        return 0;
    }
    return (size_t) d_out * sizeof(float) + (size_t) d_out * (size_t) d_in * sizeof(uint8_t);
}

size_t llama_dynaexq_f16_expert_bytes(int32_t d_out, int32_t d_in) {
    if (d_out <= 0 || d_in <= 0) {
        return 0;
    }
    return (size_t) d_out * (size_t) d_in * sizeof(ggml_fp16_t);
}

size_t llama_dynaexq_floor_1bit_bytes(int32_t d_out, int32_t d_in) {
    if (d_out <= 0 || d_in <= 0) {
        return 0;
    }
    const size_t row_bytes = (size_t) ((d_in + 7) / 8);
    return (size_t) d_out * sizeof(float) + (size_t) d_out * row_bytes;
}

size_t llama_dynaexq_pack_fp8_e4m3(
        const float * src_f32,
        int32_t       d_out,
        int32_t       d_in,
        void        * dst,
        size_t        dst_bytes) {
    const size_t req = llama_dynaexq_fp8_expert_bytes(d_out, d_in);
    if (!src_f32 || !dst || req == 0 || dst_bytes < req) {
        return 0;
    }
    float   * scales = (float *) dst;
    uint8_t * codes  = (uint8_t *) (scales + d_out);

    for (int32_t o = 0; o < d_out; ++o) {
        const float * row = src_f32 + (size_t) o * (size_t) d_in;
        float max_abs = 0.0f;
        for (int32_t i = 0; i < d_in; ++i) {
            const float a = std::fabs(row[i]);
            if (a > max_abs) {
                max_abs = a;
            }
        }
        // Guard against near-zero subnormal max_abs where FP8_E4M3_MAX / max_abs would overflow to +inf
        // and produce 0.0f * inf = NaN (0x7F) on zero weights.
        const bool    nonzero   = (max_abs > 1e-30f) && std::isfinite(max_abs);
        const float   scale     = nonzero ? (max_abs / FP8_E4M3_MAX) : 1.0f;
        const float   inv_scale = nonzero ? (FP8_E4M3_MAX / max_abs) : 0.0f;
        scales[o] = scale;

        uint8_t * out_row = codes + (size_t) o * (size_t) d_in;
        for (int32_t i = 0; i < d_in; ++i) {
            out_row[i] = f32_to_fp8_e4m3(row[i] * inv_scale);
        }
    }
    return req;
}

size_t llama_dynaexq_pack_f16(
        const float * src_f32,
        int32_t       d_out,
        int32_t       d_in,
        void        * dst,
        size_t        dst_bytes) {
    const size_t req = llama_dynaexq_f16_expert_bytes(d_out, d_in);
    if (!src_f32 || !dst || req == 0 || dst_bytes < req) {
        return 0;
    }
    ggml_fp32_to_fp16_row(src_f32, (ggml_fp16_t *) dst, (int64_t) d_out * (int64_t) d_in);
    return req;
}

size_t llama_dynaexq_pack_floor_1bit(
        const float * src_f32,
        int32_t       d_out,
        int32_t       d_in,
        void        * dst,
        size_t        dst_bytes) {
    const size_t req = llama_dynaexq_floor_1bit_bytes(d_out, d_in);
    if (!src_f32 || !dst || req == 0 || dst_bytes < req) {
        return 0;
    }
    float   * scales    = (float *) dst;
    uint8_t * packed    = (uint8_t *) (scales + d_out);
    const size_t row_bytes = (size_t) ((d_in + 7) / 8);
    std::memset(packed, 0, (size_t) d_out * row_bytes);

    for (int32_t o = 0; o < d_out; ++o) {
        const float * row = src_f32 + (size_t) o * (size_t) d_in;
        double sum_abs = 0.0;
        uint8_t * out_row = packed + (size_t) o * row_bytes;
        for (int32_t i = 0; i < d_in; ++i) {
            sum_abs += (double) std::fabs(row[i]);
            if (row[i] >= 0.0f) {
                out_row[i >> 3] |= (uint8_t) (1u << (i & 7));
            }
        }
        scales[o] = (float) (sum_abs / (double) d_in);
    }
    return req;
}

bool llama_dynaexq_matvec_hp_cpu(
        const void                       * payload,
        enum llama_dynaexq_hp_dtype   hp_dtype,
        const float                      * x_in,
        float                            * y_dst,
        int32_t                            d_out,
        int32_t                            d_in) {
    if (!payload || !x_in || !y_dst || d_out <= 0 || d_in <= 0) {
        return false;
    }
    if (hp_dtype == LLAMA_DYNAEXQ_DTYPE_FP8_E4M3) {
        const float   * scales = (const float *) payload;
        const uint8_t * codes  = (const uint8_t *) (scales + d_out);
        const float   * dec    = get_fp8_tables().decode;
        for (int32_t o = 0; o < d_out; ++o) {
            const uint8_t * row = codes + (size_t) o * (size_t) d_in;
            float acc = 0.0f;
            for (int32_t i = 0; i < d_in; ++i) {
                acc += dec[row[i]] * x_in[i];
            }
            y_dst[o] = scales[o] * acc;
        }
        return true;
    }
    if (hp_dtype == LLAMA_DYNAEXQ_DTYPE_F16) {
        const ggml_fp16_t * w = (const ggml_fp16_t *) payload;
        for (int32_t o = 0; o < d_out; ++o) {
            const ggml_fp16_t * row = w + (size_t) o * (size_t) d_in;
            float acc = 0.0f;
            for (int32_t i = 0; i < d_in; ++i) {
                acc += ggml_fp16_to_fp32(row[i]) * x_in[i];
            }
            y_dst[o] = acc;
        }
        return true;
    }
    return false;
}

int32_t llama_dynaexq_eval_routed(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer,
        const int32_t                     * expert_ids,
        const float                       * routing_weights,
        int32_t                             n_ids,
        const float                       * x_in,
        float                             * y_out,
        int32_t                             d_out,
        int32_t                             d_in,
        bool                                record_routing) {
    if (!mgr || !mgr->pimpl || !expert_ids || !routing_weights || !x_in || !y_out ||
        n_ids < 0 || d_out <= 0 || d_in <= 0 || layer < 0 || layer >= mgr->pimpl->params.n_layer) {
        return -1;
    }
    auto * p = mgr->pimpl;
    const enum llama_dynaexq_hp_dtype dtype = p->params.hp_dtype;
    if (dtype != LLAMA_DYNAEXQ_DTYPE_FP8_E4M3 && dtype != LLAMA_DYNAEXQ_DTYPE_F16) {
        return -1;
    }
    const size_t expected_hp_bytes = (dtype == LLAMA_DYNAEXQ_DTYPE_FP8_E4M3)
        ? llama_dynaexq_fp8_expert_bytes(d_out, d_in)
        : llama_dynaexq_f16_expert_bytes(d_out, d_in);
    if (expected_hp_bytes == 0 || expected_hp_bytes > p->params.expert_bytes) {
        return -1;
    }

    std::memset(y_out, 0, (size_t) d_out * sizeof(float));
    if (n_ids == 0) {
        return 0;
    }

    void  * stack_ptrs[32];
    int32_t stack_handles[32];
    std::vector<void *>  heap_ptrs;
    std::vector<int32_t> heap_handles;
    void    ** slot_ptrs    = stack_ptrs;
    int32_t  * slot_handles = stack_handles;
    if (n_ids > 32) {
        heap_ptrs.resize((size_t) n_ids);
        heap_handles.resize((size_t) n_ids);
        slot_ptrs    = heap_ptrs.data();
        slot_handles = heap_handles.data();
    }

    const int32_t hot_count = llama_dynaexq_acquire_resident_slots(
        mgr, layer, expert_ids, n_ids, slot_ptrs, slot_handles);

    if (record_routing) {
        llama_dynaexq_record_routing(mgr, layer, expert_ids, n_ids);
    }

    std::vector<uint8_t> cuda_scratch;
    if (p->use_cuda && hot_count > 0) {
        cuda_scratch.resize(expected_hp_bytes);
    }

    int32_t used_hot = 0;
    for (int32_t k = 0; k < n_ids; ++k) {
        const int32_t e = expert_ids[k];
        const float   w = routing_weights[k];
        if (w == 0.0f || e < 0 || e >= p->params.n_expert) {
            continue;
        }

        const void * hp_ptr = slot_ptrs[k];
        if (hp_ptr != nullptr) {
            if (p->use_cuda) {
                if (llama_dynaexq_copy_slot_to_host(mgr, hp_ptr, cuda_scratch.data(), expected_hp_bytes)) {
                    hp_ptr = cuda_scratch.data();
                } else {
                    hp_ptr = nullptr;
                }
            }
        }

        if (hp_ptr != nullptr) {
            if (dtype == LLAMA_DYNAEXQ_DTYPE_FP8_E4M3) {
                matvec_accum_fp8_e4m3(hp_ptr, x_in, y_out, d_out, d_in, w);
            } else {
                matvec_accum_f16(hp_ptr, x_in, y_out, d_out, d_in, w);
            }
            used_hot++;
        } else {
            const void * floor_ptr = llama_dynaexq_get_floor_expert(mgr, layer, e);
            if (floor_ptr != nullptr) {
                matvec_accum_floor_1bit(floor_ptr, x_in, y_out, d_out, d_in, w);
            }
        }
    }

    llama_dynaexq_release_slots(mgr, slot_handles, n_ids);
    return used_hot;
}
