#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef  __cplusplus
extern "C" {
#endif

// Standard GGML NPU backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_npu_init(void);

GGML_BACKEND_API bool ggml_backend_is_npu(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_npu_reg(void);

// ============================================================================
// Bare-metal kiln_npu (AMDXDNA / XDNA2 AIE2P) direct backend API (zero XRT)
// ============================================================================

enum ggml_npu_kiln_weight_dtype {
    GGML_NPU_KILN_W_FP32 = 0, // row-major float32 [N, K]
    GGML_NPU_KILN_W_BF16 = 1, // row-major bfloat16 (uint16_t) [N, K]
    GGML_NPU_KILN_W_INT8 = 2, // row-major int8_t [N, K] + per-row float32 scale [N]
    GGML_NPU_KILN_W_INT4 = 3, // packed signed int4 (2 nibbles/byte, low=even, high=odd) [N, (K+1)/2] + per-row scale [N]
};

enum ggml_npu_kiln_act_dtype {
    GGML_NPU_KILN_ACT_FP32 = 0,
    GGML_NPU_KILN_ACT_BF16 = 1,
};

struct ggml_npu_kiln_device_info {
    bool     npu_present;      // true if /dev/accel/accel* amdxdna device exists and opened
    bool     npu_online;       // true if kiln_npu_info() succeeded and array geometry > 0
    char     device_path[128]; // e.g. "/dev/accel/accel0" (empty when absent)
    char     pci_slot[32];
    uint16_t pci_device;
    uint16_t array_cols;       // e.g. 8 on Strix Halo 8x6, 4 on 4x8
    uint16_t array_rows;       // e.g. 6 on Strix Halo 8x6, 8 on 4x8
    uint32_t aie_major;
    uint32_t aie_minor;
    uint64_t clock_max_mhz;
    uint64_t peak_tops;        // reported hardware peak TOPS (0 when offline)
    uint64_t sram_tile_bytes;  // per compute-tile local DM bytes (64 KiB on AIE2P)
    uint64_t sram_total_bytes; // total on-chip L1+L2 SRAM across active array
};

struct ggml_npu_kiln_stats {
    uint64_t npu_hw_dispatches;       // ONLY real /dev/accel/accel* kiln_npu_submit + COMPLETE executions
    uint64_t cpu_fallback_dispatches; // CPU reference fallback executions
    uint64_t hw_gemm_dispatches;
    uint64_t hw_rmsnorm_dispatches;
    uint64_t hw_dcbox_dispatches;
    uint64_t pdi_compilations;
    uint64_t pdi_cache_hits;
    uint64_t hw_errors;
    uint64_t total_hw_exec_ns;        // cumulative real NPU hardware execution time
};

// Stateless probe of bare-metal AMDXDNA hardware via kiln_npu_open/kiln_npu_info.
// Pass device_path == NULL to auto-discover /dev/accel/accelN.
// Returns true iff a real AMDXDNA NPU device is present and online.
GGML_BACKEND_API bool ggml_backend_npu_kiln_probe(
        const char * device_path,
        struct ggml_npu_kiln_device_info * out_info);

// Initialize a bare-metal kiln_npu GGML backend instance.
// Always returns a valid backend handle (gracefully falling back to CPU reference
// when /dev/accel/accel0 is absent, while reporting npu_online=false honestly).
GGML_BACKEND_API ggml_backend_t ggml_backend_npu_kiln_init(const char * device_path);

GGML_BACKEND_API bool ggml_backend_npu_kiln_is_kiln(ggml_backend_t backend);

GGML_BACKEND_API bool ggml_backend_npu_kiln_get_info(
        ggml_backend_t backend,
        struct ggml_npu_kiln_device_info * out_info);

GGML_BACKEND_API bool ggml_backend_npu_kiln_get_stats(
        ggml_backend_t backend,
        struct ggml_npu_kiln_stats * out_stats);

// Compile an AIE2P BF16 matvec PDI + instruction stream in-process via kiln_ir
// (zero XRT, zero hardware required) to verify the bare-metal toolchain.
// Supports arbitrary multiple-of-32 (rows, cols) LLM shapes across 1/2/4/8
// AIE2P columns by automatically selecting valid per-bank K-tiles (<= 256,
// fitting inside each 16 KiB compute-tile SRAM bank) and FIFO depth (1 or 2).
// Validates the resulting Bootgen PDI and CDO v2 payload before returning.
// Returns 0 on success or negative errno.
GGML_BACKEND_API int ggml_backend_npu_kiln_compile_matvec_pdi(
        uint32_t rows,
        uint32_t cols,
        uint32_t npu_cols,
        size_t * out_pdi_bytes,
        size_t * out_insts_bytes);

// Tiled INT8 / INT4 / BF16 / FP32 x BF16 / FP32 GEMM:
//   Y[m, n] = sum_{k=0}^{K-1} X[m, k] * W[n, k] + (bias ? bias[n] : 0)
// Executes on bare-metal AIE2P hardware when available, otherwise falls back
// cleanly to tiled CPU reference. *out_used_hw (optional) reports honestly
// whether real /dev/accel/accel* hardware executed the op.
// Returns 0 on success or negative errno.
GGML_BACKEND_API int ggml_backend_npu_kiln_gemm(
        ggml_backend_t                  backend,
        int64_t                         M,
        int64_t                         N,
        int64_t                         K,
        const void *                    x_data,
        enum ggml_npu_kiln_act_dtype    x_dtype,
        const void *                    w_data,
        enum ggml_npu_kiln_weight_dtype w_dtype,
        const float *                   w_scales,
        const float *                   bias,
        float *                         y_out,
        bool *                          out_used_hw);

// RMSNorm:
//   Y[m, d] = (X[m, d] / sqrt(mean(X[m]^2) + eps)) * (weight ? weight[d] : 1.0f)
// Returns 0 on success or negative errno.
GGML_BACKEND_API int ggml_backend_npu_kiln_rmsnorm(
        ggml_backend_t backend,
        int64_t        M,
        int64_t        D,
        const float *  x_in,
        const float *  weight,
        float          eps,
        float *        y_out,
        bool *         out_used_hw);

// DC-Box Super-Box upper-bound dot-scoring:
//   scores[b] = sum_{d=0}^{D-1} max(q[d] * k_min[b, d], q[d] * k_max[b, d])
//   for b in [0, n_boxes).
// Maps identically to [K_max, K_min] @ [max(q,0); min(q,0)] on AIE2P hardware
// with exact CPU fallback when offline.
// Returns 0 on success or negative errno.
GGML_BACKEND_API int ggml_backend_npu_kiln_dcbox_score(
        ggml_backend_t backend,
        int64_t        n_boxes,
        int64_t        D,
        const float *  query,
        const float *  k_min,
        const float *  k_max,
        float *        scores_out,
        bool *         out_used_hw);

#ifdef  __cplusplus
}
#endif
