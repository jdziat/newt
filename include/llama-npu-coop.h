#pragma once

// Cooperative AMD Strix Halo XDNA2 NPU + KILN0 iGPU Hybrid Engine
//
// Provides:
//   1. Zero-copy DMA-BUF handle bridge (llama_dmabuf_view) sharing unified
//      GTT/SHMEM buffers between /dev/kfd (KILN0) and /dev/accel/accel0 (amdxdna)
//      via vendor/kiln's kiln_hetero / kiln_npu, with honest pinned-host fallback.
//   2. LPDDR5X bandwidth-aware arbiter permitting concurrent NPU execution ONLY
//      when (a) working set fits in AIE2P tile/L2 SRAM (zero LPDDR5X contention)
//      OR (b) the iGPU is idle / compute-bound (prefill / text-encoder offload).
//   3. Three cooperative workload APIs:
//        - llama_npu_coop_draft_step   (non-blocking bounded async draft queue)
//        - llama_npu_coop_prefill_proj (compute-bound dense / Gemma-4 prefill)
//        - llama_npu_coop_slkp_dcbox   (SLKP lookahead Q-proj + DC-Box scoring)
//   4. Honest hardware telemetry (llama_npu_telemetry) separating real
//      /dev/accel/accel* kiln_npu ioctl dispatches from CPU fallback executions.

#include "ggml-npu.h"
#include "llama.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Status codes (0 = OK, >0 = cooperative scheduler state, <0 = negative errno)
#define LLAMA_NPU_COOP_OK          0
#define LLAMA_NPU_COOP_DEFERRED    1  // Deferred by LPDDR5X bandwidth arbiter
#define LLAMA_NPU_COOP_QUEUE_FULL  2  // Bounded async draft queue is full
#define LLAMA_NPU_COOP_TIMEOUT     3  // Wait timed out before completion
#define LLAMA_NPU_COOP_CANCELLED   4  // Cancelled during engine shutdown

enum llama_igpu_bw_phase {
    LLAMA_IGPU_PHASE_COMPUTE_OR_IDLE = 0, // iGPU idle or compute-bound (prefill / text encoder)
    LLAMA_IGPU_PHASE_DECODE_BW_BOUND = 1, // iGPU memory-bandwidth-bound (token decode)
};

enum llama_npu_arbiter_decision {
    LLAMA_NPU_ARBITER_ALLOW_SRAM = 0, // Working set fits in AIE2P SRAM/L2 -> zero LPDDR5X contention
    LLAMA_NPU_ARBITER_ALLOW_DRAM = 1, // DRAM-streaming allowed because iGPU is idle/compute-bound
    LLAMA_NPU_ARBITER_DEFER      = 2, // DRAM-streaming deferred during iGPU decode bandwidth spike
};

enum llama_npu_workload_kind {
    LLAMA_NPU_WORKLOAD_IDLE         = 0,
    LLAMA_NPU_WORKLOAD_DRAFT_STEP   = 1,
    LLAMA_NPU_WORKLOAD_PREFILL_PROJ = 2,
    LLAMA_NPU_WORKLOAD_SLKP_DCBOX   = 3,
};

enum llama_npu_activation {
    LLAMA_NPU_ACT_NONE = 0,
    LLAMA_NPU_ACT_SILU = 1,
    LLAMA_NPU_ACT_GELU = 2,
};

// Engine configuration
struct llama_npu_coop_config {
    const char * gpu_device_path;   // optional /dev/dri/renderD* (NULL = auto)
    const char * npu_device_path;   // optional /dev/accel/accel* (NULL = auto)
    size_t       sram_budget_bytes; // 0 = auto from hardware SRAM (or 4 MiB default L2 budget)
    uint32_t     max_queue_depth;   // bounded async draft queue depth (0 -> 16, capped at 256)
    size_t       max_dmabuf_bytes;  // per-buffer allocation cap (0 -> 512 MiB)
    bool         enable_dmabuf;     // attempt /dev/kfd <-> /dev/accel DMA-BUF zero-copy bridge
};

// Zero-copy DMA-BUF unified buffer view shared by CPU, KILN0 iGPU, and XDNA2 NPU
struct llama_dmabuf_view {
    void *   host_ptr;          // CPU virtual mapping
    size_t   size_bytes;        // requested logical byte size
    int      dmabuf_fd;         // exported/imported dma_buf fd (-1 when host fallback)
    uint64_t gpu_va;            // KILN0 iGPU virtual address (0 when host fallback)
    uint64_t npu_va;            // XDNA2 NPU PASID device address (0 when host fallback)
    bool     zero_copy_active;  // true ONLY when real DMA-BUF GPU<->NPU zero-copy is active
    bool     owns_allocation;   // true if allocated by llama_npu_coop_dmabuf_alloc
    void *   internal_handle;   // opaque backing handle (released by dmabuf_free)
};

// Honest telemetry snapshot exported for /v1/fleet/describe & /cluster/v1/status
struct llama_npu_telemetry {
    bool     npu_present;
    bool     npu_online;
    char     device_path[128];
    uint32_t array_cols;
    uint32_t array_rows;
    double   peak_tops;
    bool     zero_copy_dmabuf;
    char     active_workload[32];
    uint64_t npu_hw_dispatches;       // ONLY real /dev/accel/accel* kiln_npu ioctl completions
    uint64_t cpu_fallback_dispatches; // CPU reference fallback executions
    uint64_t arbiter_deferrals;
    double   utilization_pct;         // 0.0 when offline or no real HW executions
};

// Async draft forward pass parameters (Saguaro / DSpark / JetSpec++ small draft step)
struct llama_npu_draft_step_params {
    int64_t                         M;               // batch / draft tokens (e.g. 1..16)
    int64_t                         K;               // hidden input dim
    int64_t                         N;               // projected output dim
    const float *                   x_in;            // [M, K] input activations (FP32)
    const float *                   norm_weight;     // optional [K] RMSNorm weight (NULL = skip norm)
    float                           rms_eps;         // RMSNorm epsilon (default 1e-5f if <= 0)
    const void *                    w_data;          // [N, K] projection weights
    enum ggml_npu_kiln_weight_dtype w_dtype;         // FP32 / BF16 / INT8 / INT4
    const float *                   w_scales;        // optional [N] per-row scales for INT8/INT4
    const float *                   bias;            // optional [N] bias vector
    enum llama_npu_activation  activation;      // optional post-projection activation
    float *                         y_out;           // [M, N] caller output buffer
};

// Compute-bound dense / Gemma-4 prefill projection parameters
struct llama_npu_prefill_proj_params {
    int64_t                         M;               // prompt tokens (e.g. 64..4096)
    int64_t                         K;               // input hidden dim
    int64_t                         N;               // output dim
    const void *                    x_in;            // [M, K] activations
    enum ggml_npu_kiln_act_dtype    x_dtype;         // FP32 or BF16
    const void *                    w_data;          // [N, K] weights
    enum ggml_npu_kiln_weight_dtype w_dtype;         // FP32 / BF16 / INT8 / INT4
    const float *                   w_scales;        // optional [N] per-row scales
    const float *                   bias;            // optional [N] bias
    float *                         y_out;           // [M, N] FP32 output
};

// SLKP 3-layer lookahead query projection + DC-Box Super-Box upper-bound dot scoring
struct llama_npu_slkp_dcbox_params {
    int32_t                         n_lookahead;     // number of lookahead layers (e.g. 1..3, max 8)
    int64_t                         K;               // hidden state dimension
    int64_t                         D;               // query / key head dimension
    int64_t                         n_boxes;         // number of Level-2 DC-Box Super-Boxes
    const float *                   hidden_in;       // [K] current hidden state
    const float * const *           norm_weights;    // optional [n_lookahead] array of [K] RMSNorm weights
    float                           rms_eps;         // RMSNorm epsilon
    const void * const *            w_q_layers;      // [n_lookahead] array of [D, K] query projection weights
    enum ggml_npu_kiln_weight_dtype w_dtype;         // FP32 / BF16 / INT8 / INT4
    const float * const *           w_q_scales;      // optional [n_lookahead] array of [D] scales
    const float *                   k_min;           // [n_boxes, D] DC-Box lower bounds
    const float *                   k_max;           // [n_boxes, D] DC-Box upper bounds
    float *                         q_out;           // optional [n_lookahead, D] projected lookahead queries
    float *                         scores_out;      // [n_lookahead, n_boxes] DC-Box upper-bound scores
    int32_t                         top_k;           // optional top-k box count (0 = skip sorting)
    int32_t *                       topk_indices;    // optional [n_lookahead, top_k] descending box indices
};

struct llama_npu_coop_engine;
struct llama_npu_coop_future;

// Lifecycle
LLAMA_API struct llama_npu_coop_config llama_npu_coop_default_config(void);

LLAMA_API struct llama_npu_coop_engine * llama_npu_coop_create(
        const struct llama_npu_coop_config * config);

LLAMA_API void llama_npu_coop_destroy(struct llama_npu_coop_engine * engine);

// Zero-copy DMA-BUF bridge
LLAMA_API int llama_npu_coop_dmabuf_alloc(
        struct llama_npu_coop_engine * engine,
        size_t                              size_bytes,
        struct llama_dmabuf_view *     out_view);

LLAMA_API int llama_npu_coop_dmabuf_import_fd(
        struct llama_npu_coop_engine * engine,
        int                                 dmabuf_fd,
        size_t                              size_bytes,
        struct llama_dmabuf_view *     out_view);

LLAMA_API void llama_npu_coop_dmabuf_free(
        struct llama_npu_coop_engine * engine,
        struct llama_dmabuf_view *     view);

// LPDDR5X bandwidth-aware arbiter
LLAMA_API void llama_npu_coop_set_igpu_phase(
        struct llama_npu_coop_engine * engine,
        enum llama_igpu_bw_phase       phase);

LLAMA_API enum llama_igpu_bw_phase llama_npu_coop_get_igpu_phase(
        const struct llama_npu_coop_engine * engine);

LLAMA_API size_t llama_npu_coop_get_sram_budget(
        const struct llama_npu_coop_engine * engine);

LLAMA_API enum llama_npu_arbiter_decision llama_npu_coop_arbiter_check(
        const struct llama_npu_coop_engine * engine,
        size_t                                    working_set_bytes,
        enum llama_npu_workload_kind         workload,
        bool *                                    out_fits_sram);

// Cooperative Workload 1: Non-blocking async draft step (bounded queue)
LLAMA_API int llama_npu_coop_draft_step(
        struct llama_npu_coop_engine *             engine,
        const struct llama_npu_draft_step_params * params,
        struct llama_npu_coop_future **            out_future);

LLAMA_API int llama_npu_coop_future_wait(
        struct llama_npu_coop_future * future,
        uint32_t                            timeout_ms,
        bool *                              out_used_hw);

LLAMA_API bool llama_npu_coop_future_is_ready(
        const struct llama_npu_coop_future * future);

LLAMA_API void llama_npu_coop_future_free(
        struct llama_npu_coop_future * future);

// Cooperative Workload 2: Compute-bound dense / Gemma-4 prefill projection offload
LLAMA_API int llama_npu_coop_prefill_proj(
        struct llama_npu_coop_engine *               engine,
        const struct llama_npu_prefill_proj_params * params,
        bool *                                            out_used_hw);

// Cooperative Workload 3: SLKP 3-layer lookahead query proj + DC-Box Super-Box scoring
LLAMA_API int llama_npu_coop_slkp_dcbox(
        struct llama_npu_coop_engine *             engine,
        const struct llama_npu_slkp_dcbox_params * params,
        bool *                                          out_used_hw);

// Telemetry export (pass engine == NULL for stateless hardware probe)
LLAMA_API void llama_npu_coop_get_telemetry(
        const struct llama_npu_coop_engine * engine,
        struct llama_npu_telemetry *         out_telemetry);

#ifdef __cplusplus
}
#endif
