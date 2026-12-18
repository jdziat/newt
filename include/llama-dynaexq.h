#pragma once

// DynaExq (arXiv:2511.15015):
// Always-resident 1-bit VRAM floor (LittleBit) + asynchronous pinned Host-RAM high-precision
// (FP8 E4M3 / Q8_0 / Q4_K / F16) hot-expert promotion with zero PCIe stalls.
//
// Runtime architecture:
//   - Every routed expert e in [0, n_expert) across sparse layers l in [0, n_layer) has an
//     always-resident 1-bit VRAM floor representation (never evicted, zero stalls).
//   - Full high-precision expert weights live in pinned Host-RAM (`cudaHostAlloc` when CUDA is
//     active, 64-byte aligned host memory otherwise).
//   - A fixed-budget VRAM cache pool (`vram_budget_bytes`) holds hot promoted experts in
//     fixed-size slots managed by EWMA routing-frequency + LRU eviction with explicit
//     Super-Expert pinning (`pin_super_experts`).
//   - A background worker thread issues asynchronous Host->Device copies on a dedicated
//     low-priority non-blocking CUDA stream (`cudaStreamNonBlocking`) fenced with per-slot
//     `cudaEvent_t` completion queries (`cudaEventQuery`). A slot becomes visible (`RESIDENT`)
//     to inference threads only once its copy event completes.
//   - Inference lookups (`probe_resident_slots` / `acquire_resident_slots`) are O(1),
//     lock-free, and never block on PCIe: uncached or in-flight experts return `nullptr` for
//     instant 1-bit VRAM floor fallback.

#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <vector>
extern "C" {
#endif

// High-precision weight format stored in pinned Host-RAM and promoted into the hot VRAM pool.
enum llama_dynaexq_hp_dtype {
    LLAMA_DYNAEXQ_DTYPE_FP8_E4M3 = 0, // OCP FP8 E4M3FN + per-row F32 scales
    LLAMA_DYNAEXQ_DTYPE_Q8_0     = 1, // ggml Q8_0 expert payload
    LLAMA_DYNAEXQ_DTYPE_Q4_K     = 2, // ggml Q4_K expert payload
    LLAMA_DYNAEXQ_DTYPE_F16      = 3, // IEEE 754 binary16 (ggml_fp16_t)
};

typedef enum llama_dynaexq_hp_dtype llama_dynaexq_dtype;

// Runtime configuration for the DynaExq manager.
struct llama_dynaexq_params {
    int32_t  n_layer;                  // Number of sparse MoE layers
    int32_t  n_expert;                 // Number of routed experts per layer
    size_t   expert_bytes;             // Payload size in bytes per high-precision expert
    size_t   vram_budget_bytes;        // Fixed VRAM budget for hot-expert cache pool
    enum llama_dynaexq_hp_dtype hp_dtype; // High-precision weight format

    int32_t  device_id;                // CUDA device id (>= 0 to enable CUDA if available, -1 for CPU mode)
    float    ewma_alpha;               // Per-routing-step EWMA update/decay rate (default: 0.05f)
    float    super_expert_bonus;       // Priority score bonus added to pinned Super Experts (default: 1000.0f)
    float    admission_hysteresis;     // Minimum candidate_score / victim_score ratio to evict (default: 1.05f)
    int32_t  promote_top_k;            // Max uncached experts enqueued per record_routing (0 = all uncached)
    uint32_t simulated_copy_delay_us;  // Optional artificial async copy latency in microseconds (0 = disabled)
};

// Runtime telemetry snapshot returned by `llama_dynaexq_stats`.
struct llama_dynaexq_stats {
    uint64_t total_lookups;
    uint64_t hot_hits;
    uint64_t floor_fallbacks;
    uint64_t promotions_completed;
    uint64_t evictions;
    uint64_t pinned_super_experts;
    size_t   bytes_used;
    size_t   bytes_budget;
    double   hit_rate;
};

struct llama_dynaexq_manager;

// -------------------------------------------------------------------------------------------------
// Lifecycle & Configuration
// -------------------------------------------------------------------------------------------------

LLAMA_API struct llama_dynaexq_params llama_dynaexq_default_params(void);

LLAMA_API struct llama_dynaexq_manager * llama_dynaexq_create(
    const struct llama_dynaexq_params * params);

LLAMA_API void llama_dynaexq_free(struct llama_dynaexq_manager * mgr);

// Returns true if the manager is backed by a live CUDA device (pinned host RAM + VRAM pool + async stream).
LLAMA_API bool llama_dynaexq_is_cuda(const struct llama_dynaexq_manager * mgr);

// Returns total fixed-size VRAM cache slots available (`vram_budget_bytes / expert_bytes`).
LLAMA_API int32_t llama_dynaexq_slot_capacity(const struct llama_dynaexq_manager * mgr);

// Configuration accessors for runtime registries and execution ops.
LLAMA_API enum llama_dynaexq_hp_dtype llama_dynaexq_get_hp_dtype(
    const struct llama_dynaexq_manager * mgr);
LLAMA_API size_t  llama_dynaexq_get_expert_bytes(const struct llama_dynaexq_manager * mgr);
LLAMA_API int32_t llama_dynaexq_get_n_layer(const struct llama_dynaexq_manager * mgr);
LLAMA_API int32_t llama_dynaexq_get_n_expert(const struct llama_dynaexq_manager * mgr);
LLAMA_API int32_t llama_dynaexq_get_device_id(const struct llama_dynaexq_manager * mgr);

// -------------------------------------------------------------------------------------------------
// Always-Resident 1-Bit Floor & Pinned Host-RAM High-Precision Registration
// -------------------------------------------------------------------------------------------------

// Register the always-resident 1-bit VRAM floor pointer for `(layer, expert)`.
// The manager stores this non-owning pointer for O(1) fallback lookup and `eval_routed`.
LLAMA_API bool llama_dynaexq_register_floor_expert(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer,
    int32_t                             expert,
    const void                        * floor_ptr);

LLAMA_API const void * llama_dynaexq_get_floor_expert(
    const struct llama_dynaexq_manager * mgr,
    int32_t                                   layer,
    int32_t                                   expert);

// Copy high-precision weights (`n_bytes <= expert_bytes`) into the manager's pinned Host-RAM
// store for `(layer, expert)` and mark the expert eligible for async promotion.
// If `(layer, expert)` was already marked as a pinned Super Expert, immediately enqueues promotion.
LLAMA_API bool llama_dynaexq_register_host_expert(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer,
    int32_t                             expert,
    const void                        * src_data,
    size_t                              n_bytes);

// Return mutable pointer to the pinned Host-RAM buffer for `(layer, expert)` (allocating the
// layer's pinned slab lazily on first access), or nullptr on invalid coordinates/OOM.
LLAMA_API void * llama_dynaexq_get_host_expert_ptr(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer,
    int32_t                             expert);

// Mark a host expert slot filled directly via `llama_dynaexq_get_host_expert_ptr` as ready.
LLAMA_API bool llama_dynaexq_mark_host_expert_ready(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer,
    int32_t                             expert);

// -------------------------------------------------------------------------------------------------
// Super-Expert Pinning, Routing Telemetry, & Lock-Free Hot-Cache Lookup
// -------------------------------------------------------------------------------------------------

// Explicitly pin Super Experts in `layer`: they receive `super_expert_bonus`, are pre-promoted
// into VRAM slots with highest priority, and are never evicted.
// Returns the number of valid Super Experts registered for pinning (capped by slot capacity).
LLAMA_API int32_t llama_dynaexq_pin_super_experts(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer,
    const int32_t                     * se_ids,
    int32_t                             n_se_ids);

// Unpin previously pinned Super Experts in `layer` so their VRAM slots may be evicted normally.
LLAMA_API int32_t llama_dynaexq_unpin_super_experts(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer,
    const int32_t                     * se_ids,
    int32_t                             n_se_ids);

// Update lightweight EWMA routing statistics for `expert_ids[0..n_ids-1]` in `layer` and
// enqueue top uncached hot experts onto the asynchronous background promotion queue.
// Never blocks on PCIe transfers.
LLAMA_API void llama_dynaexq_record_routing(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer,
    const int32_t                     * expert_ids,
    int32_t                             n_ids);

// SPICE Router-Lookahead high-priority lock-free prefetch:
// Enqueues predicted experts for `next_layer` (1-2 layers ahead) onto a bounded lock-free
// high-priority prefetch ring drained ahead of reactive EWMA promotions on `copy_stream`.
// Never blocks inference threads. Returns number of experts enqueued onto the lookahead ring.
LLAMA_API int32_t llama_dynaexq_prefetch_lookahead(
    struct llama_dynaexq_manager * mgr,
    int32_t                             next_layer,
    const int32_t                     * expert_ids,
    int32_t                             n_ids);

// Lookahead prefetch telemetry counters (separate from `llama_dynaexq_stats` to preserve C ABI).
LLAMA_API uint64_t llama_dynaexq_lookahead_enqueued_count(
    const struct llama_dynaexq_manager * mgr);
LLAMA_API uint64_t llama_dynaexq_lookahead_promotions_count(
    const struct llama_dynaexq_manager * mgr);

// ST-MoE Cross-Layer Spatio-Temporal Transition Predictor:
// Updates sparse EWMA transition statistics from `layer - 1`'s active experts to `layer`'s active
// experts (`expert_ids[0..n_ids-1]`), then immediately predicts and enqueues the top most likely
// experts for `layer + 1` onto the lock-free high-priority lookahead ring.
// Returns the number of predicted `layer + 1` experts enqueued onto the lookahead ring.
LLAMA_API int32_t llama_dynaexq_record_layer_routing(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer,
    const int32_t                     * expert_ids,
    int32_t                             n_ids);

// Predict up to `max_out` most likely `layer + 1` experts given active `expert_ids[0..n_ids-1]`
// at `layer`, sorted descending by combined ST-MoE transition score.
// Returns the number of predicted expert IDs written into `out_next_experts`.
LLAMA_API int32_t llama_dynaexq_predict_next_layer(
    const struct llama_dynaexq_manager * mgr,
    int32_t                                   layer,
    const int32_t                           * expert_ids,
    int32_t                                   n_ids,
    int32_t                                 * out_next_experts,
    int32_t                                   max_out);

// MoE-SpeQ / SPICE Speculative Draft Lookahead:
// Accepts drafted expert IDs across `n_draft_tokens` speculative tokens and `n_layers` starting
// at `start_layer` in contiguous row-major layout `[n_draft_tokens, n_layers, n_experts_per_layer]`.
// Deduplicates per layer, scores by frequency & draft-position confidence, and enqueues onto the
// lock-free high-priority lookahead ring ahead of target verification.
// Returns total experts enqueued onto the lookahead ring.
LLAMA_API int32_t llama_dynaexq_prefetch_speculative(
    struct llama_dynaexq_manager * mgr,
    int32_t                             start_layer,
    int32_t                             n_layers,
    const int32_t                     * draft_expert_ids,
    int32_t                             n_experts_per_layer,
    int32_t                             n_draft_tokens);

// ST-MoE and speculative draft prefetch telemetry counters (separate from `llama_dynaexq_stats`
// to preserve C ABI).
LLAMA_API uint64_t llama_dynaexq_stmoe_predictions_count(
    const struct llama_dynaexq_manager * mgr);
LLAMA_API uint64_t llama_dynaexq_spec_prefetch_count(
    const struct llama_dynaexq_manager * mgr);

// Returns an opaque lifetime-tied `(mgr, layer)` cookie owned by `mgr` for zero-allocation GGML
// lookahead graph callbacks (`ggml_map_custom1`), or nullptr if coordinates are invalid.
LLAMA_API void * llama_dynaexq_get_lookahead_cookie(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer);

// `ggml_custom1_op_t`-compatible callback that reads predicted I32 expert IDs from host tensor `a`
// on `ith == 0` and forwards them to `llama_dynaexq_prefetch_lookahead` via the cookie in `userdata`.
// Non-host device tensors are ignored to avoid racing async GPU streams.
LLAMA_API void llama_dynaexq_lookahead_ggml_custom_cb(
    struct ggml_tensor       * dst,
    const struct ggml_tensor * a,
    int                        ith,
    int                        nth,
    void                     * userdata);

// O(1) lock-free residency probe for `expert_ids[0..n_ids-1]` (safe under concurrent eviction:
// does not hand out un-refcounted pointers). Writes 1 to `out_is_resident[i]` if RESIDENT,
// 0 if uncached / still in-flight (`out_is_resident` may be nullptr to query count only).
// Returns number of hot hits in [0, n_ids]. To dereference slot payloads, callers MUST use
// `llama_dynaexq_acquire_resident_slots` + `llama_dynaexq_release_slots`.
LLAMA_API int32_t llama_dynaexq_probe_resident_slots(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer,
    const int32_t                     * expert_ids,
    int32_t                             n_ids,
    uint8_t                           * out_is_resident);

// Lock-free refcounted borrow of promoted high-precision VRAM pointers for concurrent readers:
// Pins each returned RESIDENT slot's `active_readers` counter so the background worker cannot
// overwrite the slot until the caller invokes `llama_dynaexq_release_slots`.
// `out_slot_handles[i]` receives the slot index (>= 0) on hit, or -1 on miss.
LLAMA_API int32_t llama_dynaexq_acquire_resident_slots(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer,
    const int32_t                     * expert_ids,
    int32_t                             n_ids,
    void                             ** out_slot_ptrs,
    int32_t                           * out_slot_handles);

// Release refcounts acquired by `llama_dynaexq_acquire_resident_slots`.
LLAMA_API void llama_dynaexq_release_slots(
    struct llama_dynaexq_manager * mgr,
    const int32_t                     * slot_handles,
    int32_t                             n_ids);

// Copy `n_bytes` from a hot-cache slot pointer (device memory on CUDA, host memory on CPU)
// into `dst_host`. Caller should hold an active slot handle or ensure no concurrent eviction.
LLAMA_API bool llama_dynaexq_copy_slot_to_host(
    const struct llama_dynaexq_manager * mgr,
    const void                              * slot_ptr,
    void                                    * dst_host,
    size_t                                    n_bytes);

// Wait until all queued promotion requests and in-flight asynchronous copies have settled.
LLAMA_API void llama_dynaexq_drain_promotions(struct llama_dynaexq_manager * mgr);

// Snapshot current manager statistics.
LLAMA_API struct llama_dynaexq_stats llama_dynaexq_stats_get(
    const struct llama_dynaexq_manager * mgr);

// Reset lookup/hit/fallback counters (does not clear cached slots or pinned Super Experts).
LLAMA_API void llama_dynaexq_reset_stats(struct llama_dynaexq_manager * mgr);

// -------------------------------------------------------------------------------------------------
// Portable FP8 E4M3FN / F16 / 1-Bit Floor Packing & Routed Matvec Execution Helper
// -------------------------------------------------------------------------------------------------

// Payload byte sizes for `[d_out, d_in]` row-major linear projections.
LLAMA_API size_t llama_dynaexq_fp8_expert_bytes(int32_t d_out, int32_t d_in);
LLAMA_API size_t llama_dynaexq_f16_expert_bytes(int32_t d_out, int32_t d_in);
LLAMA_API size_t llama_dynaexq_floor_1bit_bytes(int32_t d_out, int32_t d_in);

// Pack an F32 `[d_out, d_in]` weight matrix into OCP FP8 E4M3FN (+ per-row F32 scales).
// Returns bytes written on success, or 0 on invalid arguments / insufficient buffer.
LLAMA_API size_t llama_dynaexq_pack_fp8_e4m3(
    const float * src_f32,
    int32_t       d_out,
    int32_t       d_in,
    void        * dst,
    size_t        dst_bytes);

// Pack an F32 `[d_out, d_in]` weight matrix into IEEE binary16 (`ggml_fp16_t`).
LLAMA_API size_t llama_dynaexq_pack_f16(
    const float * src_f32,
    int32_t       d_out,
    int32_t       d_in,
    void        * dst,
    size_t        dst_bytes);

// Pack an F32 `[d_out, d_in]` weight matrix into an L2-optimal 1-bit sign + per-row scale floor.
LLAMA_API size_t llama_dynaexq_pack_floor_1bit(
    const float * src_f32,
    int32_t       d_out,
    int32_t       d_in,
    void        * dst,
    size_t        dst_bytes);

// Evaluate a single host-resident high-precision expert matvec:
//   y_dst[o] = (W_hp[o, :] dot x_in[:]) for o in [0, d_out)
// Overwrites `y_dst[0..d_out-1]`. Supports `LLAMA_DYNAEXQ_DTYPE_FP8_E4M3` and
// `LLAMA_DYNAEXQ_DTYPE_F16`. Returns true on success.
LLAMA_API bool llama_dynaexq_matvec_hp_cpu(
    const void                       * payload,
    enum llama_dynaexq_hp_dtype   hp_dtype,
    const float                      * x_in,
    float                            * y_dst,
    int32_t                            d_out,
    int32_t                            d_in);

// Evaluate `y_out[d_out] = sum_{k=0}^{n_ids-1} routing_weights[k] * (W_{expert_ids[k]} * x_in[d_in])`,
// blending promoted high-precision (FP8 E4M3 / F16) hot experts from the VRAM pool with
// always-resident 1-bit floor weights for uncached/in-flight experts (zero PCIe stalls).
// When `record_routing` is true, also updates EWMA routing counts and triggers async promotion.
// Returns number of experts served from hot high-precision slots in [0, n_ids], or -1 on error.
LLAMA_API int32_t llama_dynaexq_eval_routed(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer,
    const int32_t                     * expert_ids,
    const float                       * routing_weights,
    int32_t                             n_ids,
    const float                       * x_in,
    float                             * y_out,
    int32_t                             d_out,
    int32_t                             d_in,
    bool                                record_routing);

#ifdef __cplusplus
} // extern "C"

// C++ convenience methods directly on `struct llama_dynaexq_manager`.
// All methods inline-forward to the C `LLAMA_API` entry points (ABI-safe across shared libs).
struct llama_dynaexq_manager {
    struct impl;
    impl * pimpl = nullptr;

    llama_dynaexq_manager() = default;
    llama_dynaexq_manager(const llama_dynaexq_manager &) = delete;
    llama_dynaexq_manager & operator=(const llama_dynaexq_manager &) = delete;

    bool is_cuda() const {
        return llama_dynaexq_is_cuda(this);
    }

    int32_t slot_capacity() const {
        return llama_dynaexq_slot_capacity(this);
    }

    llama_dynaexq_dtype hp_dtype() const {
        return llama_dynaexq_get_hp_dtype(this);
    }

    size_t expert_bytes() const {
        return llama_dynaexq_get_expert_bytes(this);
    }

    int32_t n_layer() const {
        return llama_dynaexq_get_n_layer(this);
    }

    int32_t n_expert() const {
        return llama_dynaexq_get_n_expert(this);
    }

    int32_t device_id() const {
        return llama_dynaexq_get_device_id(this);
    }

    bool register_floor_expert(int32_t layer, int32_t expert, const void * floor_ptr) {
        return llama_dynaexq_register_floor_expert(this, layer, expert, floor_ptr);
    }

    const void * get_floor_expert(int32_t layer, int32_t expert) const {
        return llama_dynaexq_get_floor_expert(this, layer, expert);
    }

    bool register_host_expert(int32_t layer, int32_t expert, const void * src_data, size_t n_bytes) {
        return llama_dynaexq_register_host_expert(this, layer, expert, src_data, n_bytes);
    }

    void * get_host_expert_ptr(int32_t layer, int32_t expert) {
        return llama_dynaexq_get_host_expert_ptr(this, layer, expert);
    }

    bool mark_host_expert_ready(int32_t layer, int32_t expert) {
        return llama_dynaexq_mark_host_expert_ready(this, layer, expert);
    }

    int32_t pin_super_experts(int32_t layer, const int32_t * se_ids, int32_t n_se_ids) {
        return llama_dynaexq_pin_super_experts(this, layer, se_ids, n_se_ids);
    }

    int32_t pin_super_experts(int32_t layer, const std::vector<int32_t> & se_ids) {
        return llama_dynaexq_pin_super_experts(this, layer, se_ids.data(), (int32_t) se_ids.size());
    }

    int32_t unpin_super_experts(int32_t layer, const int32_t * se_ids, int32_t n_se_ids) {
        return llama_dynaexq_unpin_super_experts(this, layer, se_ids, n_se_ids);
    }

    int32_t unpin_super_experts(int32_t layer, const std::vector<int32_t> & se_ids) {
        return llama_dynaexq_unpin_super_experts(this, layer, se_ids.data(), (int32_t) se_ids.size());
    }

    void record_routing(int32_t layer, const int32_t * expert_ids, int32_t n_ids) {
        llama_dynaexq_record_routing(this, layer, expert_ids, n_ids);
    }

    int32_t prefetch_lookahead(int32_t next_layer, const int32_t * expert_ids, int32_t n_ids) {
        return llama_dynaexq_prefetch_lookahead(this, next_layer, expert_ids, n_ids);
    }

    uint64_t lookahead_enqueued_count() const {
        return llama_dynaexq_lookahead_enqueued_count(this);
    }

    uint64_t lookahead_promotions_count() const {
        return llama_dynaexq_lookahead_promotions_count(this);
    }

    int32_t record_layer_routing(int32_t layer, const int32_t * expert_ids, int32_t n_ids) {
        return llama_dynaexq_record_layer_routing(this, layer, expert_ids, n_ids);
    }

    int32_t predict_next_layer(
            int32_t layer,
            const int32_t * expert_ids,
            int32_t n_ids,
            int32_t * out_next_experts,
            int32_t max_out) const {
        return llama_dynaexq_predict_next_layer(this, layer, expert_ids, n_ids, out_next_experts, max_out);
    }

    int32_t prefetch_speculative(
            int32_t start_layer,
            int32_t n_layers,
            const int32_t * draft_expert_ids,
            int32_t n_experts_per_layer,
            int32_t n_draft_tokens) {
        return llama_dynaexq_prefetch_speculative(
            this, start_layer, n_layers, draft_expert_ids, n_experts_per_layer, n_draft_tokens);
    }

    uint64_t stmoe_predictions_count() const {
        return llama_dynaexq_stmoe_predictions_count(this);
    }

    uint64_t spec_prefetch_count() const {
        return llama_dynaexq_spec_prefetch_count(this);
    }

    int32_t probe_resident_slots(int32_t layer, const int32_t * expert_ids, int32_t n_ids, uint8_t * out_is_resident = nullptr) {
        return llama_dynaexq_probe_resident_slots(this, layer, expert_ids, n_ids, out_is_resident);
    }

    int32_t acquire_resident_slots(
            int32_t layer,
            const int32_t * expert_ids,
            int32_t n_ids,
            void ** out_slot_ptrs,
            int32_t * out_slot_handles) {
        return llama_dynaexq_acquire_resident_slots(this, layer, expert_ids, n_ids, out_slot_ptrs, out_slot_handles);
    }

    void release_slots(const int32_t * slot_handles, int32_t n_ids) {
        llama_dynaexq_release_slots(this, slot_handles, n_ids);
    }

    bool copy_slot_to_host(const void * slot_ptr, void * dst_host, size_t n_bytes) const {
        return llama_dynaexq_copy_slot_to_host(this, slot_ptr, dst_host, n_bytes);
    }

    void drain_promotions() {
        llama_dynaexq_drain_promotions(this);
    }

    llama_dynaexq_stats stats() const {
        return llama_dynaexq_stats_get(this);
    }

    void reset_stats() {
        llama_dynaexq_reset_stats(this);
    }
};
#endif
