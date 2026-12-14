#pragma once

// DynaExq Model-Level Registry, Donor GGUF High-Precision Expert Loader,
// CPU Hot-Expert Override Op, and GGML Op Parameter Packing.
//
// Bridges `llama_dynaexq_manager` (VRAM hot-cache + pinned Host-RAM + async H2D worker)
// with loaded `llama_model` MoE expert projections (`ffn_gate_exps`, `ffn_up_exps`,
// `ffn_down_exps`) and GGML graph execution (`GGML_OP_DYNAEXQ_OVERRIDE_ID` on CUDA & CPU).

#include "llama-dynaexq.h"
#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <memory>
#include <string>
#include <vector>
extern "C" {
#endif

// =================================================================================================
// ABI-Stable Hook Vtable & GGML op_params Payload
// (Must match `ggml_dynaexq_op_hooks` and `ggml_dynaexq_override_params` in
//  `ggml/src/ggml-cuda/dynaexq.cuh` bit-for-bit so `ggml-cuda` stays decoupled from `llama`.)
// =================================================================================================

typedef int32_t (*llama_dynaexq_acquire_fn)(
    void          * mgr,
    int32_t         layer,
    const int32_t * expert_ids,
    int32_t         n_ids,
    void         ** out_slot_ptrs,
    int32_t       * out_slot_handles);

typedef void (*llama_dynaexq_release_fn)(
    void          * mgr,
    const int32_t * slot_handles,
    int32_t         n_ids);

typedef void (*llama_dynaexq_record_routing_fn)(
    void          * mgr,
    int32_t         layer,
    const int32_t * expert_ids,
    int32_t         n_ids);

struct llama_dynaexq_op_hooks {
    llama_dynaexq_acquire_fn        acquire_slots;
    llama_dynaexq_release_fn        release_slots;
    llama_dynaexq_record_routing_fn record_routing;
};

struct llama_dynaexq_override_params {
    void                                     * mgr;            // opaque llama_dynaexq_manager *
    const struct llama_dynaexq_op_hooks * hooks;          // static hook vtable
    int32_t                                    layer;          // manager-local layer index
    int32_t                                    hp_dtype;       // enum llama_dynaexq_hp_dtype
    int32_t                                    record_routing; // non-zero => call record_routing
    int32_t                                    reserved;       // reserved (must be 0)
};

// Returns a process-static vtable wired to `llama_dynaexq_{acquire_resident_slots,
// release_slots, record_routing}` (safe across shared libraries & dynamic ggml backends).
LLAMA_API const struct llama_dynaexq_op_hooks * llama_dynaexq_get_default_op_hooks(void);

// Pack `llama_dynaexq_override_params` into a `ggml_tensor::op_params` buffer.
LLAMA_API bool llama_dynaexq_pack_override_params(
    struct llama_dynaexq_manager * mgr,
    int32_t                             local_layer,
    enum llama_dynaexq_hp_dtype    hp_dtype,
    bool                                record_routing,
    void                              * op_params_out,
    size_t                              op_params_bytes);

// =================================================================================================
// Post-Floor Hot-Expert Override (CPU Reference & GGML CPU Backend Entry Points)
// =================================================================================================

// Post-floor hot-expert override on CPU (in-place over `y_dst` which already holds `y_floor`):
//   - Acquires lock-free refcounted hot VRAM/host slots for `ids[n_used, n_tok]`.
//   - Optionally calls `llama_dynaexq_record_routing` per token to drive async promotions.
//   - For every `(tok, slot)` where a hot high-precision slot is RESIDENT, replaces
//     `y_dst[:, slot, tok]` with `W_hp[slot_ptr] @ x[:, slot % n_x, tok]`.
//   - Leaves cold/in-flight `(tok, slot)` entries untouched (bit-exact `y_floor`).
//   - Releases all acquired refcounted slot handles before returning.
// Returns the number of hot `(tok, slot)` outputs replaced (>= 0), or -1 on error.
LLAMA_API int32_t llama_dynaexq_apply_override_cpu(
    struct llama_dynaexq_manager * mgr,
    int32_t                             layer,
    const float                       * x,
    const int32_t                     * ids,
    float                             * y_dst,
    int64_t                             d_out,
    int64_t                             d_in,
    int64_t                             n_used,
    int64_t                             n_tok,
    int64_t                             n_x,
    bool                                record_routing);

// GGML tensor-level CPU override executor (supports general tensor strides and both
// in-place `dst->data == y_floor->data` and out-of-place `dst->data != y_floor->data`).
// Reads `llama_dynaexq_override_params` from `dst->op_params`.
// Returns number of hot `(tok, slot)` outputs replaced (>= 0), or -1 on error.
LLAMA_API int32_t llama_dynaexq_override_ggml_cpu(
    struct ggml_tensor       * dst,
    const struct ggml_tensor * y_floor,
    const struct ggml_tensor * x,
    const struct ggml_tensor * ids);

// `ggml_custom3_op_t`-compatible callback wrapper around `llama_dynaexq_override_ggml_cpu`
// (for `ggml_map_custom3` / `ggml_map_custom3_inplace` CPU graphs; runs on `ith == 0`).
LLAMA_API void llama_dynaexq_override_ggml_custom_cb(
    struct ggml_tensor       * dst,
    const struct ggml_tensor * a,
    const struct ggml_tensor * b,
    const struct ggml_tensor * c,
    int                        ith,
    int                        nth,
    void                     * userdata);

// =================================================================================================
// C Opaque Handle API for Model-Level DynaExq Registry (`llama_dynaexq_model_runtime`)
// =================================================================================================

struct llama_dynaexq_model_c_config {
    double                           vram_budget_gb;
    enum llama_dynaexq_hp_dtype hp_dtype;
    const char                     * hp_gguf_path;
    int32_t                          promote_top_k;
    float                            ewma_alpha;
    int32_t                          device_id;
    float                            super_expert_bonus;
    float                            admission_hysteresis;
};

struct llama_dynaexq_projection_binding {
    struct llama_dynaexq_manager * mgr;
    int32_t                             local_layer;
    int32_t                             model_layer;
    int32_t                             d_out;
    int32_t                             d_in;
    int32_t                             n_expert;
    enum llama_dynaexq_hp_dtype    hp_dtype;
};

struct llama_dynaexq_model_runtime;

LLAMA_API struct llama_dynaexq_model_c_config llama_dynaexq_model_c_config_default(void);

LLAMA_API struct llama_dynaexq_model_runtime * llama_dynaexq_model_runtime_create(
    const struct llama_dynaexq_model_c_config * cfg);

LLAMA_API void llama_dynaexq_model_runtime_free(
    struct llama_dynaexq_model_runtime * rt);

LLAMA_API bool llama_dynaexq_model_runtime_attach_projection(
    struct llama_dynaexq_model_runtime * rt,
    int32_t                                   layer,
    const char                              * proj_name,
    int32_t                                   d_out,
    int32_t                                   d_in,
    int32_t                                   n_expert,
    const int32_t                           * se_ids,
    int32_t                                   n_se);

LLAMA_API bool llama_dynaexq_model_runtime_bind_tensor(
    struct llama_dynaexq_model_runtime * rt,
    int32_t                                   layer,
    const char                              * proj_name,
    const struct ggml_tensor                * weight_tensor);

LLAMA_API bool llama_dynaexq_model_runtime_finalize(
    struct llama_dynaexq_model_runtime * rt);

LLAMA_API bool llama_dynaexq_model_runtime_load_hp_gguf(
    struct llama_dynaexq_model_runtime * rt,
    const char                              * hp_gguf_path);

LLAMA_API bool llama_dynaexq_model_runtime_register_f32_stack(
    struct llama_dynaexq_model_runtime * rt,
    int32_t                                   layer,
    const char                              * proj_name,
    const float                             * w_f32,
    int32_t                                   n_expert,
    int32_t                                   d_out,
    int32_t                                   d_in);

LLAMA_API bool llama_dynaexq_model_runtime_get_binding(
    const struct llama_dynaexq_model_runtime * rt,
    int32_t                                         layer,
    const char                                    * proj_name,
    struct llama_dynaexq_projection_binding  * out);

LLAMA_API bool llama_dynaexq_model_runtime_get_binding_by_tensor(
    const struct llama_dynaexq_model_runtime * rt,
    const struct ggml_tensor                      * weight_tensor,
    struct llama_dynaexq_projection_binding  * out);

LLAMA_API void llama_dynaexq_model_runtime_drain(
    struct llama_dynaexq_model_runtime * rt);

LLAMA_API struct llama_dynaexq_stats llama_dynaexq_model_runtime_stats(
    const struct llama_dynaexq_model_runtime * rt);

LLAMA_API void llama_dynaexq_model_runtime_reset_stats(
    struct llama_dynaexq_model_runtime * rt);

#ifdef __cplusplus
} // extern "C"

// =================================================================================================
// C++ Model-Level DynaExq Registry (`llama_dynaexq_model_runtime`)
// =================================================================================================

struct llama_dynaexq_model_config {
    double                   vram_budget_gb       = 4.0;
    llama_dynaexq_dtype hp_dtype             = LLAMA_DYNAEXQ_DTYPE_FP8_E4M3;
    std::string              hp_gguf_path;
    int32_t                  promote_top_k        = 0;
    float                    ewma_alpha           = 0.05f;
    int32_t                  device_id            = 0;
    float                    super_expert_bonus   = 1000.0f;
    float                    admission_hysteresis = 1.05f;
};

struct LLAMA_API llama_dynaexq_model_runtime {
    struct impl;
    std::unique_ptr<impl> pimpl;

    explicit llama_dynaexq_model_runtime(const llama_dynaexq_model_config & cfg = {});
    ~llama_dynaexq_model_runtime();

    llama_dynaexq_model_runtime(const llama_dynaexq_model_runtime &) = delete;
    llama_dynaexq_model_runtime & operator=(const llama_dynaexq_model_runtime &) = delete;
    llama_dynaexq_model_runtime(llama_dynaexq_model_runtime &&) noexcept;
    llama_dynaexq_model_runtime & operator=(llama_dynaexq_model_runtime &&) noexcept;

    // Register a MoE projection (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, or
    // shorthand `"gate"`, `"up"`, `"down"`) at model `layer` with optional Super Expert IDs
    // to pin automatically once pools are materialized.
    bool attach_projection(
        int32_t         layer,
        const char    * proj_name,
        int32_t         d_out,
        int32_t         d_in,
        int32_t         n_expert,
        const int32_t * se_ids = nullptr,
        int32_t         n_se   = 0);

    // Associate a model's GGML weight tensor pointer (e.g. `layer.ffn_down_exps`) with an
    // attached `(layer, proj_name)` entry for O(1) lookup inside `llama-graph.cpp`.
    bool bind_weight_tensor(
        int32_t                    layer,
        const char               * proj_name,
        const struct ggml_tensor * weight_tensor);

    // Materialize shared per-projection `llama_dynaexq_manager` pools partitioned fairly
    // across `vram_budget_gb` and pin all registered Super Experts. Safe to call repeatedly;
    // also invoked automatically by `load_hp_gguf`, `register_f32_expert_stack`, etc.
    bool finalize();

    // Stream high-precision expert tensors (`blk.<L>.ffn_{gate,up,down}_exps.weight`) from a
    // donor GGUF file (F32, F16, BF16, Q8_0, Q4_K, or any GGML type with `to_float`),
    // pack each expert on-the-fly into `hp_dtype`, and register into pinned Host-RAM.
    // If `hp_gguf_path` is empty, uses `config().hp_gguf_path`.
    // If no projections were attached beforehand, auto-discovers matching MoE expert tensors.
    bool load_hp_gguf(const std::string & hp_gguf_path = "");

    // Direct programmatic registration of an F32 `[n_expert, d_out, d_in]` expert stack
    // without requiring a donor GGUF file on disk.
    bool register_f32_expert_stack(
        int32_t       layer,
        const char  * proj_name,
        const float * w_f32,
        int32_t       n_expert,
        int32_t       d_out,
        int32_t       d_in);

    // Direct programmatic registration of a single F32 `[d_out, d_in]` expert matrix.
    bool register_f32_expert(
        int32_t       layer,
        const char  * proj_name,
        int32_t       expert_id,
        const float * w_f32,
        int32_t       d_out,
        int32_t       d_in);

    // Lookup manager & manager-local layer index for graph op wiring.
    bool get_binding(
        int32_t                                layer,
        const char                           * proj_name,
        llama_dynaexq_projection_binding * out) const;

    bool get_binding_by_tensor(
        const struct ggml_tensor             * weight_tensor,
        llama_dynaexq_projection_binding * out) const;

    // Pack `llama_dynaexq_override_params` for a GGML graph node.
    bool fill_op_params(
        const llama_dynaexq_projection_binding & binding,
        bool                                          record_routing,
        void                                        * op_params_out,
        size_t                                        op_params_bytes) const;

    // Drain all in-flight asynchronous H2D promotions across every pool.
    void drain_promotions();

    // Combined telemetry across all managed projection pools.
    llama_dynaexq_stats aggregate_stats() const;

    // Reset lookup/hit/fallback counters across all pools.
    void reset_stats();

    size_t  n_pools() const;
    size_t  n_projections() const;
    int64_t n_loaded_experts() const;
    bool    is_cuda() const;
    const llama_dynaexq_model_config & config() const;
};
#endif
