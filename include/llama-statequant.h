#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

//
// Llama StateQuant: Quantized Recurrent State Compression for Gated DeltaNet
//
// Two algorithms tailored to Gated DeltaNet recurrent states S_t in R^{H x K x V}:
//   1. DAMP INT8 (LLAMA_STATEQUANT_DAMP_INT8, default near-lossless):
//      Decay-Aware Mixed Precision. Tracks per-head decay alpha_h = exp(g_h) and
//      per-channel outlier energy. Automatically promotes slow-decay or high-outlier
//      heads to exact FP16, keeps top-k outlier key channels per INT8 head in FP16,
//      and packs remaining rows as symmetric per-row INT8 (int8_t + FP16 row scales).
//      Includes a runtime drift guard that auto-promotes heads to FP16 whenever
//      per-head relative L2 / cosine drift exceeds tight accuracy tolerances.
//
//   2. LeapQuant INT4 (LLAMA_STATEQUANT_LEAP_INT4, high-density):
//      Windowed boundary quantization (exact FP32 accumulation over window W=32/64,
//      packed to signed 4-bit nibbles + group-32 FP16 scales at window boundaries)
//      plus c FP16 outlier compensator slots per head that exclude extreme spikes
//      from group scale ranges and restore their exact FP16 residuals.
//
// Environment variables:
//   LLAMA_STATEQUANT=off|damp_int8|leap_int4
//   LLAMA_STATEQUANT_OUTLIER_K=<uint>                  (default: 4)
//   LLAMA_STATEQUANT_PROMOTE_DECAY_THRESH=<float>      (default: 0.992)
//   LLAMA_STATEQUANT_LEAP_WINDOW=<uint>                (default: 32; 32 or 64)
//   LLAMA_STATEQUANT_COMPENSATOR_SLOTS=<uint>          (default: 8)
//   LLAMA_STATEQUANT_DRIFT_L2=<float>                  (default: 0.015)
//

enum llama_statequant_mode : uint32_t {
    LLAMA_STATEQUANT_OFF       = 0,
    LLAMA_STATEQUANT_DAMP_INT8 = 1,
    LLAMA_STATEQUANT_LEAP_INT4 = 2,
};

struct llama_statequant_config {
    llama_statequant_mode mode                       = LLAMA_STATEQUANT_OFF;
    uint32_t                   damp_outlier_k             = 4;       // top-k outlier key rows per INT8 head in FP16
    float                      damp_promote_decay_thresh  = 0.992f;  // alpha_h >= thresh promotes head to full FP16
    float                      damp_outlier_energy_thresh = 16.0f;   // residual peak/mean row energy ratio -> promote FP16
    float                      drift_guard_rel_l2_thresh  = 0.015f;  // runtime drift guard max rel L2 before FP16 promote
    float                      drift_guard_min_cosine     = 0.9995f; // runtime drift guard min cosine before FP16 promote
    uint32_t                   leap_window_size           = 32;      // LeapQuant boundary quantization window W (32 or 64)
    uint32_t                   leap_compensator_slots     = 8;       // FP16 outlier compensator slots per head
    bool                       enable_drift_guard         = true;
};

struct llama_statequant_compensator {
    uint16_t row       = 0;
    uint16_t col       = 0;
    uint16_t delta_f16 = 0; // FP16 residual added to dequantized INT4 entry
    uint16_t flags     = 0; // bit0 = active
};

struct llama_statequant_head_damp {
    // When head is promoted to full FP16, fp16_full holds K * V uint16_t entries.
    std::vector<uint16_t> fp16_full;

    // When head is DAMP INT8:
    //   - outlier_rows holds sorted/selected top-k key row indices kept in exact FP16
    //   - outlier_fp16 holds outlier_rows.size() * V FP16 entries
    //   - row_slot_map[r] >= 0: INT8 row idx; < 0: -(outlier_idx + 1)
    //   - int8_data holds (K - k) * V int8_t entries
    //   - row_scales holds (K - k) FP16 scales
    std::vector<uint16_t> outlier_rows;
    std::vector<uint16_t> outlier_fp16;
    std::vector<int8_t>   int8_data;
    std::vector<uint16_t> row_scales;
    std::vector<int32_t>  row_slot_map; // >=0: INT8 row idx; <0: -(outlier_idx + 1)
};

struct llama_statequant_head_leap {
    // When head is promoted to full FP16:
    std::vector<uint16_t> fp16_full;

    // When head is LeapQuant INT4:
    //   - nibbles holds K * ((V + 1) / 2) bytes (offset-8 signed 4-bit nibbles, [-7..+7])
    //   - group_scales holds K * ((V + 31) / 32) FP16 scales (group size 32)
    //   - compensators holds up to c active FP16 residual slots
    std::vector<uint8_t>                           nibbles;
    std::vector<uint16_t>                          group_scales;
    std::vector<llama_statequant_compensator> compensators;
};

struct llama_statequant_stats {
    llama_statequant_mode mode                    = LLAMA_STATEQUANT_OFF;
    size_t                     raw_fp32_bytes          = 0;
    size_t                     compressed_bytes        = 0;
    double                     compression_ratio       = 1.0;
    uint32_t                   total_heads             = 0;
    uint32_t                   promoted_fp16_heads     = 0;
    uint32_t                   quantized_heads         = 0;
    uint32_t                   auto_promotions_decay   = 0;
    uint32_t                   auto_promotions_outlier = 0;
    uint32_t                   auto_promotions_drift   = 0;
    uint64_t                   window_flushes          = 0;
    uint64_t                   steps_processed         = 0;
    float                      max_rel_l2              = 0.0f;
    float                      min_cosine              = 1.0f;
};

struct llama_statequant_state {
    uint32_t                     H = 0;
    uint32_t                     K = 0;
    uint32_t                     V = 0;
    llama_statequant_config cfg;

    // Per-head metadata & runtime telemetry
    std::vector<uint8_t> head_is_fp16;       // 0 = quantized, 1 = promoted FP16
    std::vector<float>   head_decay_ema;     // tracked alpha_h = exp(g_h)
    std::vector<float>   head_outlier_ratio; // peak/mean row energy ratio
    std::vector<float>   head_last_rel_l2;   // last observed quantization rel L2
    std::vector<float>   head_last_cosine;   // last observed quantization cosine

    // Mode-specific compressed storage
    std::vector<llama_statequant_head_damp> damp_heads;
    std::vector<llama_statequant_head_leap> leap_heads;

    // LeapQuant INT4 in-window exact accumulator (flushed & freed at window boundaries)
    bool               window_dirty = false;
    uint32_t           window_step  = 0;
    std::vector<float> window_fp32;

    // Cumulative telemetry counters
    uint32_t auto_promotions_decay   = 0;
    uint32_t auto_promotions_outlier = 0;
    uint32_t auto_promotions_drift   = 0;
    uint64_t window_flushes          = 0;
    uint64_t steps_processed         = 0;
};

// Binary magic for serialized StateQuant payloads ("SLSQ")
static constexpr uint32_t LLAMA_STATEQUANT_MAGIC   = 0x51534C53u;
static constexpr uint32_t LLAMA_STATEQUANT_VERSION = 1u;

// Config / env helpers
llama_statequant_mode   llama_statequant_parse_mode(const char * s);
const char *                 llama_statequant_mode_name(llama_statequant_mode mode);
llama_statequant_config llama_statequant_config_from_env();

// IEEE-754 binary16 conversion & CRC32 helpers
uint16_t llama_statequant_f32_to_f16(float x);
float    llama_statequant_f16_to_f32(uint16_t h);
uint32_t llama_statequant_crc32(const uint8_t * data, size_t nbytes);

// Encode FP32 Gated DeltaNet state [H, K, V] into StateQuant representation.
// head_decays_opt: optional [H] array of per-head decay values alpha_h = exp(g_h) in (0, 1].
bool llama_statequant_encode(
        const float *                        state_f32,
        uint32_t                             H,
        uint32_t                             K,
        uint32_t                             V,
        const float *                        head_decays_opt,
        const llama_statequant_config & cfg,
        llama_statequant_state &        out);

// Decode StateQuant state back to contiguous FP32 [H, K, V].
bool llama_statequant_decode(
        const llama_statequant_state & st,
        float *                             out_f32);

// Fused quantized Gated DeltaNet single-token recurrence step:
//   alpha_h = exp(g_log[h])
//   kv_c    = sum_r (alpha_h * S[h, r, c]) * k[h, r]
//   delta_c = (v[h, c] - kv_c) * beta[h]
//   S[h, r, c] <- alpha_h * S[h, r, c] + k[h, r] * delta_c
//   out_y[h, c] = scale * sum_r S[h, r, c] * q[h, r]
// Updates compressed state in place (with decay-aware FP16 promotion & drift guard for DAMP,
// and windowed boundary quantization for LeapQuant).
bool llama_statequant_step(
        llama_statequant_state & st,
        const float *                 q,     // [H, K]
        const float *                 k,     // [H, K]
        const float *                 v,     // [H, V]
        const float *                 g_log, // [H] log-decay (negative or <= 0)
        const float *                 beta,  // [H] write gate in (0, 1)
        float                         scale, // typically 1 / sqrt(K)
        float *                       out_y);// [H, V]

// Force boundary quantization of any active LeapQuant INT4 window buffer.
bool llama_statequant_flush_window(llama_statequant_state & st);

// Exact FP32 reference Gated DeltaNet single-token recurrence step (for parity verification).
void llama_deltanet_step_f32_ref(
        float *       state_f32, // [H, K, V] in-place
        uint32_t      H,
        uint32_t      K,
        uint32_t      V,
        const float * q,         // [H, K]
        const float * k,         // [H, K]
        const float * v,         // [H, V]
        const float * g_log,     // [H]
        const float * beta,      // [H]
        float         scale,
        float *       out_y);    // [H, V]

// Telemetry / compression stats (reports compressed footprint excluding transient window staging).
llama_statequant_stats llama_statequant_get_stats(const llama_statequant_state & st);

// Self-describing binary serialization ("SLSQ" v1 + CRC32) for hot_state.bin v2 & hybrid memory state_write/read.
bool llama_statequant_is_blob(const uint8_t * data, size_t nbytes);
bool llama_statequant_serialize(const llama_statequant_state & st, std::vector<uint8_t> & out_blob);
bool llama_statequant_deserialize(const uint8_t * data, size_t nbytes, llama_statequant_state & out);
