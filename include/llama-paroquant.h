#pragma once

// ============================================================================
// Newt Frontier Quantization & QAT Library:
//   1. ParoQuant   - Independent Pairwise Givens Rotations + Channel Scales
//                    with exact forward/inverse fold & CRC32 binary sidecar (.slpq)
//   2. Qronos      - Cholesky Sequential Cross-Layer PTQ (adaptive damping,
//                    cross-layer covariance G = X_fp^T X_q error correction,
//                    blocked sequential error diffusion for INT4/INT3/INT2/NVFP4)
//   3. Quartet-II  - MS-EDEN Micro-Scaled Unbiased NVFP4 (B=16, UE4M3) &
//                    MXFP4 (B=32, E8M0) with Philox-4x32-10 RNG & plugin-safe
//                    CUDA dispatch via ggml_backend_reg_get_proc_address
// ============================================================================

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <cstring>
#include <vector>

// ============================================================================
// 1. ParoQuant: Independent Pairwise Givens Rotations + Channel Scales
// ============================================================================

static constexpr uint32_t LLAMA_PAROQUANT_MAGIC        = 0x51504C53u; // "SLPQ"
static constexpr uint32_t LLAMA_PAROQUANT_VERSION      = 1u;
static constexpr uint32_t LLAMA_PAROQUANT_BUNDLE_MAGIC = 0x4D504C53u; // "SLPM"

struct llama_paroquant_rotation {
    uint32_t group_idx = 0; // Block index along in_features [0 .. n_groups - 1]
    uint16_t stage_idx = 0; // Rotation stage [0 .. n_stages - 1]
    uint16_t p         = 0; // Local channel index p within group (p < q < blk_len)
    uint16_t q         = 0; // Local channel index q within group
    float    theta     = 0.0f; // Rotation angle in radians
};

struct llama_paroquant_config {
    uint32_t group_size       = 128;    // Power of 2 in [16, 256]
    uint32_t n_stages         = 2;      // Disjoint Givens stages in [1, 8]
    uint32_t n_iters          = 3;      // Alternating (scale, angle) outer iterations [1, 16]
    uint32_t bits             = 4;      // Target symmetric bitwidth in {2, 3, 4}
    uint32_t angle_grid_steps = 16;     // Coarse grid evaluations over [-pi/2, pi/2)
    float    scale_min        = 0.125f; // Lower clamp for per-channel scale s_i
    float    scale_max        = 8.0f;   // Upper clamp for per-channel scale s_i
};

struct llama_paroquant_transform {
    uint32_t in_features  = 0;
    uint32_t out_features = 0;
    uint32_t group_size   = 128;
    uint32_t n_stages     = 2;
    uint32_t n_groups     = 0;
    uint32_t bits         = 4;

    // Per-input-channel positive scale vector s[in_features]
    std::vector<float> channel_scales;

    // Disjoint pairwise Givens rotations ordered by (stage_idx, group_idx)
    std::vector<llama_paroquant_rotation> rotations;

    // Fit telemetry
    double mse_before = 0.0;
    double mse_after  = 0.0;
};

struct llama_paroquant_bundle_entry {
    std::string                   name;
    llama_paroquant_transform transform;
};

// Standard IEEE 802.3 CRC32 helper.
LLAMA_API uint32_t llama_paroquant_crc32(const uint8_t * data, size_t nbytes);

// Fit ParoQuant channel scales s[in_features] and pairwise Givens rotations R on weight matrix
// W[out_features, in_features] (row-major). act_rms_opt is optional [in_features] activation RMS.
// Returns true on success, false on invalid arguments / overflow / OOM.
LLAMA_API bool llama_paroquant_fit(
        const float *                         W,
        uint32_t                              out_features,
        uint32_t                              in_features,
        const float *                         act_rms_opt,
        const llama_paroquant_config &   cfg,
        llama_paroquant_transform &      out_transform);

// Exact forward weight fold: W_rot = W * diag(s) * R.
// W_in and W_out may alias (in-place supported). Shape: [n_rows, in_features].
LLAMA_API bool llama_paroquant_transform_weights(
        const llama_paroquant_transform & tf,
        const float *                          W_in,
        uint32_t                               n_rows,
        float *                                W_out);

// Exact inverse activation transform: X_rot = X * diag(1/s) * R.
// Guarantees (W_rot)(X_rot)^T == W X^T to FP32 precision.
// X_in and X_out may alias (in-place supported). Shape: [n_rows, in_features].
LLAMA_API bool llama_paroquant_transform_activations(
        const llama_paroquant_transform & tf,
        const float *                          X_in,
        uint32_t                               n_rows,
        float *                                X_out);

// Materialize the dense [blk_len, blk_len] orthogonal rotation matrix R_g for group `group_idx`
// (such that v_rot = v * R_g). Useful for orthogonality verification ||R^T R - I||.
LLAMA_API bool llama_paroquant_materialize_group_matrix(
        const llama_paroquant_transform & tf,
        uint32_t                               group_idx,
        std::vector<float> &                   out_R,
        uint32_t &                             out_blk_len);

// Binary serialization ("SLPQ" v1 + CRC32) with strict OOM/wraparound/bounds checks.
LLAMA_API bool llama_paroquant_serialize(
        const llama_paroquant_transform & tf,
        std::vector<uint8_t> &                 out_blob);

LLAMA_API bool llama_paroquant_deserialize(
        const uint8_t *                  data,
        size_t                           nbytes,
        llama_paroquant_transform & out_tf);

// Multi-layer .slpq bundle serialization ("SLPM" v1 wrapping named SLPQ blobs + CRC32).
LLAMA_API bool llama_paroquant_save_bundle(
        const std::string &                                  path,
        const std::vector<llama_paroquant_bundle_entry> & entries);

LLAMA_API bool llama_paroquant_load_bundle(
        const std::string &                              path,
        std::vector<llama_paroquant_bundle_entry> & out_entries);

// ============================================================================
// 2. Qronos: Cholesky Sequential Cross-Layer PTQ
// ============================================================================

enum llama_qronos_qtype : uint32_t {
    LLAMA_QRONOS_INT4  = 0, // Symmetric per-group 4-bit [-7..+7]
    LLAMA_QRONOS_INT3  = 1, // Symmetric per-group 3-bit [-3..+3]
    LLAMA_QRONOS_INT2  = 2, // Symmetric per-group 2-bit {-3, -1, +1, +3}/3
    LLAMA_QRONOS_NVFP4 = 3, // E2M1 FP4 + UE4M3 micro-scale (block=16)
};

struct llama_qronos_config {
    llama_qronos_qtype qtype              = LLAMA_QRONOS_INT4;
    uint32_t                group_size         = 128;   // 32 or 128 (16 for NVFP4)
    uint32_t                block_size         = 128;   // Sequential update block size
    uint32_t                max_cholesky_block = 512;   // Tiled Cholesky cap for large K
    float                   damp_min           = 1e-4f; // Minimum relative Cholesky damping
    float                   damp_max           = 1e-1f; // Maximum relative Cholesky damping
};

struct llama_qronos_result {
    std::vector<float> w_quant;             // [M, K] quantized-dequantized weights
    double             mse_before       = 0.0; // Output MSE of RTN baseline under H (and G)
    double             mse_after        = 0.0; // Output MSE after Qronos under H (and G)
    double             sqnr_before_db   = 0.0;
    double             sqnr_after_db    = 0.0;
    float              damp_used        = 0.0f;
    bool               used_cross_layer = false;
    bool               used_gpu         = false;
};

// Run Qronos Cholesky sequential cross-layer PTQ on weight matrix W[M, K] (row-major).
//   H: [K, K] quantized-input Hessian X_q^T X_q (required, row-major).
//   G_opt: optional [K, K] cross-layer covariance X_fp^T X_q (defaults to H when nullptr).
// Adaptive Cholesky damping guarantees finite outputs even on zero or rank-deficient Hessians.
LLAMA_API bool llama_qronos_quantize_matrix(
        const float *                   W,
        uint32_t                        M,
        uint32_t                        K,
        const float *                   H,
        const float *                   G_opt,
        const llama_qronos_config & cfg,
        llama_qronos_result &      out_res);

// ============================================================================
// 3. Quartet-II MS-EDEN: Micro-Scaled Unbiased NVFP4 / MXFP4 Quantizer
// ============================================================================

enum llama_quartet2_format : uint32_t {
    LLAMA_QUARTET2_NVFP4 = 0, // Block=16, E2M1 + UE4M3 micro-scales (0x00..0x7E, never 0x7F NaN)
    LLAMA_QUARTET2_MXFP4 = 1, // Block=32, E2M1 + E8M0 power-of-two micro-scales
};

struct llama_quartet2_config {
    llama_quartet2_format format       = LLAMA_QUARTET2_NVFP4;
    bool                       use_hadamard = true;
    uint32_t                   seed         = 42u;
    bool                       prefer_gpu   = true;
};

struct llama_quartet2_telemetry {
    bool                       used_gpu         = false;
    bool                       used_eden_corr   = false;
    llama_quartet2_format format           = LLAMA_QUARTET2_NVFP4;
    uint64_t                   blocks_processed = 0;
    double                     mean_corr_factor = 1.0;
};

// Host entry point for Quartet-II MS-EDEN micro-scaled unbiased FP4 quantization.
// Automatically dispatches to CUDA via ggml_backend_reg_get_proc_address when prefer_gpu=true
// and the CUDA backend exports `ggml_cuda_quartet2_mseden_quantize_host`; otherwise executes
// the bit-exact Philox-4x32-10 host implementation.
//   x_in          : [n_elems] input FP32 values (required)
//   out_dequant   : [n_elems] dequantized FP32 values (optional if nullptr)
//   out_scales    : [n_blocks] encoded micro-scale bytes UE4M3 or E8M0 (optional if nullptr)
//   out_packed    : [n_blocks * (B/2)] packed E2M1 nibbles (optional if nullptr)
//   out_telemetry : honest execution telemetry (optional if nullptr)
LLAMA_API bool llama_quartet2_mseden_quantize_host(
        const float *                      x_in,
        uint64_t                           n_elems,
        const llama_quartet2_config & cfg,
        float *                            out_dequant,
        uint8_t *                          out_scales,
        uint8_t *                          out_packed,
        llama_quartet2_telemetry *    out_telemetry);


// Structural tensor exclusion predicate for Quartet-II QAT (rejects norms, embeddings, routers, sidecars, and 1D/tiny tensors).
static inline bool llama_is_quartet2_eligible_linear_weight_meta(
        const char * name,
        int          n_dims,
        int64_t      ne0,
        int64_t      ne1) {
    if (!name || name[0] == '\0') return false;
    if (n_dims < 2 || ne0 < 16 || ne1 < 16) return false;
    if (std::strcmp(name, "output.weight") == 0 || std::strcmp(name, "token_embd.weight") == 0) {
        return false;
    }
    static constexpr const char * kExcludedSubstrings[] = {
        "norm",
        ".scales",
        ".bias",
        ".sparse_val",
        ".svdq.",
        ".flute.",
        ".qtip.",
        ".lb.",
        "gate_inp",
        "exp_probs_b",
        "hc_",
        "token_embd",
        "output_norm",
        "ssm_a",
        "ssm_d",
        "ssm_dt",
        "ssm_conv1d",
        "conv1d",
        "rope_freqs",
    };
    for (const char * bad : kExcludedSubstrings) {
        if (std::strstr(name, bad) != nullptr) {
            return false;
        }
    }
    return true;
}
