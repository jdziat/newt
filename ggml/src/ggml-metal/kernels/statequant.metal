// SPDX-License-Identifier: MIT
// Llama StateQuant: SIP-Safe Metal 4 / Apple Silicon Fused Gated DeltaNet Kernels
// Targets: Apple M1-M5 Pro (SIMD-group 32-lane reductions, zero private SPIs, 100% SIP-safe)

#include <metal_stdlib>

using namespace metal;

#ifndef FOR_UNROLL
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
#endif

struct statequant_damp_int8_kargs {
    uint32_t H;
    uint32_t K;
    uint32_t V;
    uint32_t outlier_k;
    float    scale;
    uint32_t has_head_mask;
    uint32_t has_outliers;
    uint32_t pad;
};

struct statequant_leap_int4_kargs {
    uint32_t H;
    uint32_t K;
    uint32_t V;
    uint32_t n_comp;
    float    scale;
    uint32_t write_window_f32;
    uint32_t pad0;
    uint32_t pad1;
};

struct statequant_metal_comp_slot {
    uint16_t row;
    uint16_t col;
    uint16_t delta_f16;
    uint16_t flags;
};

// =============================================================================
// 1. Fused DAMP INT8 + Decay-Aware Promoted FP16 Gated DeltaNet Step
//    Threadgroup: (32, nsg_cols, 1) where each 32-lane simdgroup owns 1 col in [0, V)
//    Grid:        ((V + nsg_cols - 1) / nsg_cols, H, 1)
// =============================================================================
template<short NSG>
kernel void kernel_statequant_damp_int8_gdn_step_impl(
        constant statequant_damp_int8_kargs & args          [[buffer(0)]],
        device const float                  * q             [[buffer(1)]],
        device const float                  * k             [[buffer(2)]],
        device const float                  * v             [[buffer(3)]],
        device const float                  * g_log         [[buffer(4)]],
        device const float                  * beta          [[buffer(5)]],
        device const uint8_t                * head_is_fp16  [[buffer(6)]],
        device       int8_t                 * s_q8          [[buffer(7)]],
        device       half                   * s_scale       [[buffer(8)]],
        device       half                   * s_fp16        [[buffer(9)]],
        device const uint16_t               * outlier_idx   [[buffer(10)]],
        device       half                   * outlier_fp16  [[buffer(11)]],
        device       float                  * dst_y         [[buffer(12)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]],
        uint3 ntg   [[threads_per_threadgroup]]) {
    const uint lane = tpitg.x;
    const uint col  = tgpig.x * ntg.y + tpitg.y;
    const uint h    = tgpig.y;

    if (h >= args.H || col >= args.V) {
        return;
    }

    const uint S_v = (uint)NSG * 32u;
    if (args.K != S_v) {
        return;
    }
    device const float * q_h = q + (ulong)h * S_v;
    device const float * k_h = k + (ulong)h * S_v;

    const float v_c   = v[(ulong)h * args.V + col];
    const float alpha = exp(g_log[h]);
    const float bval  = beta[h];

    const bool is_fp16_head = (args.has_head_mask != 0u) && (head_is_fp16[h] != 0u);
    const ulong col_base    = ((ulong)h * args.V + col) * S_v;

    float q_reg[NSG];
    float k_reg[NSG];
    float s_reg[NSG];

    FOR_UNROLL (short r = 0; r < NSG; r++) {
        const uint i = (uint)r * 32u + lane;
        q_reg[r] = q_h[i];
        k_reg[r] = k_h[i];
    }

    if (is_fp16_head) {
        device half * s_ptr = s_fp16 + col_base;
        float kv_part = 0.0f;

        FOR_UNROLL (short r = 0; r < NSG; r++) {
            const uint i = (uint)r * 32u + lane;
            s_reg[r] = alpha * float(s_ptr[i]);
            kv_part += s_reg[r] * k_reg[r];
        }

        const float kv_col    = simd_sum(kv_part);
        const float delta_col = (v_c - kv_col) * bval;

        float y_part = 0.0f;
        FOR_UNROLL (short r = 0; r < NSG; r++) {
            const uint i = (uint)r * 32u + lane;
            s_reg[r] = fma(k_reg[r], delta_col, s_reg[r]);
            y_part   = fma(s_reg[r], q_reg[r], y_part);
            s_ptr[i] = half(clamp(s_reg[r], -65504.0f, 65504.0f));
        }

        const float y_col = simd_sum(y_part);
        if (lane == 0u) {
            dst_y[(ulong)h * args.V + col] = y_col * args.scale;
        }
        return;
    }

    // DAMP INT8 + optional top-k FP16 outlier key rows
    device int8_t * s_ptr = s_q8 + col_base;
    const float sc_in = float(s_scale[(ulong)h * args.V + col]);
    const float a_sc  = alpha * sc_in;

    FOR_UNROLL (short r = 0; r < NSG; r++) {
        const uint i = (uint)r * 32u + lane;
        s_reg[r] = a_sc * float(s_ptr[i]);
    }

    const uint eff_k = (args.has_outliers != 0u) ? min(args.outlier_k, 16u) : 0u;
    for (uint j = 0u; j < eff_k; ++j) {
        const uint oi = (uint)outlier_idx[(ulong)h * args.outlier_k + j];
        if (oi < S_v && (oi & 31u) == lane) {
            const uint r = oi >> 5;
            s_reg[r] = alpha * float(outlier_fp16[((ulong)h * args.outlier_k + j) * args.V + col]);
        }
    }

    float kv_part = 0.0f;
    FOR_UNROLL (short r = 0; r < NSG; r++) {
        kv_part += s_reg[r] * k_reg[r];
    }
    const float kv_col    = simd_sum(kv_part);
    const float delta_col = (v_c - kv_col) * bval;

    float y_part    = 0.0f;
    float amax_part = 0.0f;
    FOR_UNROLL (short r = 0; r < NSG; r++) {
        s_reg[r]  = fma(k_reg[r], delta_col, s_reg[r]);
        y_part    = fma(s_reg[r], q_reg[r], y_part);
        amax_part = max(amax_part, abs(s_reg[r]));
    }

    const float y_col    = simd_sum(y_part);
    const float amax_col = simd_max(amax_part);
    const half  new_sc_h = half(amax_col * (1.0f / 127.0f));
    const float new_sc   = float(new_sc_h);
    const float inv_sc   = (new_sc > 0.0f) ? (1.0f / new_sc) : 0.0f;

    if (lane == 0u) {
        dst_y[(ulong)h * args.V + col]   = y_col * args.scale;
        s_scale[(ulong)h * args.V + col] = new_sc_h;
    }

    for (uint j = 0u; j < eff_k; ++j) {
        const uint oi = (uint)outlier_idx[(ulong)h * args.outlier_k + j];
        if (oi < S_v && (oi & 31u) == lane) {
            const uint r = oi >> 5;
            outlier_fp16[((ulong)h * args.outlier_k + j) * args.V + col] =
                    half(clamp(s_reg[r], -65504.0f, 65504.0f));
        }
    }

    FOR_UNROLL (short r = 0; r < NSG; r++) {
        const uint i  = (uint)r * 32u + lane;
        const int  qv = int(rint(clamp(s_reg[r] * inv_sc, -127.0f, 127.0f)));
        s_ptr[i] = int8_t(qv);
    }
}

// =============================================================================
// 2. Fused LeapQuant INT4 + FP16 Compensator Slots Gated DeltaNet Step
//    Threadgroup: (32, nsg_cols, 1)
//    Grid:        ((V + nsg_cols - 1) / nsg_cols, H, 1)
// =============================================================================
template<short NSG>
kernel void kernel_statequant_leap_int4_gdn_step_impl(
        constant statequant_leap_int4_kargs    & args           [[buffer(0)]],
        device const float                     * q              [[buffer(1)]],
        device const float                     * k              [[buffer(2)]],
        device const float                     * v              [[buffer(3)]],
        device const float                     * g_log          [[buffer(4)]],
        device const float                     * beta           [[buffer(5)]],
        device       uint8_t                   * s_q4           [[buffer(6)]],
        device       half                      * s_gscale       [[buffer(7)]],
        device const statequant_metal_comp_slot* comp_slots     [[buffer(8)]],
        device       float                     * window_f32_out [[buffer(9)]],
        device       float                     * dst_y          [[buffer(10)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]],
        uint3 ntg   [[threads_per_threadgroup]]) {
    const uint lane = tpitg.x;
    const uint col  = tgpig.x * ntg.y + tpitg.y;
    const uint h    = tgpig.y;

    threadgroup statequant_metal_comp_slot sh_comp[32];
    const uint eff_comp = min(args.n_comp, 32u);
    const uint flat_tid = tpitg.y * 32u + lane;
    if (h < args.H && flat_tid < eff_comp) {
        sh_comp[flat_tid] = comp_slots[(ulong)h * args.n_comp + flat_tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (h >= args.H || col >= args.V) {
        return;
    }

    const uint S_v = (uint)NSG * 32u;
    if (args.K != S_v) {
        return;
    }
    device const float * q_h = q + (ulong)h * S_v;
    device const float * k_h = k + (ulong)h * S_v;

    const float v_c   = v[(ulong)h * args.V + col];
    const float alpha = exp(g_log[h]);
    const float bval  = beta[h];

    const ulong hv_idx  = (ulong)h * args.V + col;
    device uint8_t * q4_ptr  = s_q4     + hv_idx * (S_v >> 1);
    device half    * gsc_ptr = s_gscale + hv_idx * (uint)NSG;

    float q_reg[NSG];
    float k_reg[NSG];
    float s_reg[NSG];

    FOR_UNROLL (short g = 0; g < NSG; g++) {
        const uint i = (uint)g * 32u + lane;
        q_reg[g] = q_h[i];
        k_reg[g] = k_h[i];

        const float   sc_g = float(gsc_ptr[g]);
        const uint8_t b    = q4_ptr[(uint)g * 16u + (lane >> 1)];
        const int     nib  = (lane & 1u) != 0u ? int((b >> 4) & 0x0Fu) : int(b & 0x0Fu);
        float val          = float(nib - 8) * sc_g;

        for (uint c = 0u; c < eff_comp; ++c) {
            const statequant_metal_comp_slot sl = sh_comp[c];
            if ((sl.flags & 1u) != 0u && uint(sl.col) == col && uint(sl.row) == i) {
                val += float(as_type<half>(sl.delta_f16));
            }
        }
        s_reg[g] = alpha * val;
    }

    float kv_part = 0.0f;
    FOR_UNROLL (short g = 0; g < NSG; g++) {
        kv_part += s_reg[g] * k_reg[g];
    }
    const float kv_col    = simd_sum(kv_part);
    const float delta_col = (v_c - kv_col) * bval;

    float y_part = 0.0f;
    FOR_UNROLL (short g = 0; g < NSG; g++) {
        s_reg[g] = fma(k_reg[g], delta_col, s_reg[g]);
        y_part   = fma(s_reg[g], q_reg[g], y_part);
    }
    const float y_col = simd_sum(y_part);
    if (lane == 0u) {
        dst_y[hv_idx] = y_col * args.scale;
    }

    if (args.write_window_f32 != 0u) {
        device float * win_ptr = window_f32_out + hv_idx * S_v;
        FOR_UNROLL (short g = 0; g < NSG; g++) {
            win_ptr[(uint)g * 32u + lane] = s_reg[g];
        }
        return;
    }

    // Boundary repack: per-group-32 simd_max + simd_shuffle_down nibble pack
    FOR_UNROLL (short g = 0; g < NSG; g++) {
        const float amax_g = simd_max(abs(s_reg[g]));
        const half  sc_h   = half(amax_g * (1.0f / 7.0f));
        const float sc_f   = float(sc_h);
        const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        const int   qi     = int(rint(clamp(s_reg[g] * inv_sc, -7.0f, 7.0f)));
        const uint  u_lo   = uint(qi + 8) & 0x0Fu;
        const uint  u_hi   = simd_shuffle_down(u_lo, 1);
        if ((lane & 1u) == 0u) {
            q4_ptr[(uint)g * 16u + (lane >> 1)] = uint8_t(u_lo | (u_hi << 4));
        }
        if (lane == 0u) {
            gsc_ptr[g] = sc_h;
        }
    }
}

typedef decltype(kernel_statequant_damp_int8_gdn_step_impl<4>) kernel_statequant_damp_int8_t;
typedef decltype(kernel_statequant_leap_int4_gdn_step_impl<4>) kernel_statequant_leap_int4_t;

template [[host_name("kernel_statequant_damp_int8_gdn_step_2")]] kernel kernel_statequant_damp_int8_t kernel_statequant_damp_int8_gdn_step_impl<2>;
template [[host_name("kernel_statequant_damp_int8_gdn_step_4")]] kernel kernel_statequant_damp_int8_t kernel_statequant_damp_int8_gdn_step_impl<4>;

template [[host_name("kernel_statequant_leap_int4_gdn_step_2")]] kernel kernel_statequant_leap_int4_t kernel_statequant_leap_int4_gdn_step_impl<2>;
template [[host_name("kernel_statequant_leap_int4_gdn_step_4")]] kernel kernel_statequant_leap_int4_t kernel_statequant_leap_int4_gdn_step_impl<4>;
