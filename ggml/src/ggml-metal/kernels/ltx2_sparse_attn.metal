// ============================================================================
// Apple M5 Pro Metal 4 SIP-Safe SIMD-Group Light Forcing 3D Block-Sparse
// + INT8 QK Attention Kernel for LTX-2.5 Video DiT
//
// Zero Silent Fallback Guarantee:
//   Handles both 3D spatio-temporal `block_mask` skipping and additive
//   guard-frame / conditioning `attn_mask` natively inside the online-softmax
//   SIMD-group reduction loop. 100% SIP-safe standard Metal Shading Language.
// ============================================================================

#include <metal_stdlib>

using namespace metal;

struct ltx2_metal_sparse_attn_args {
    uint32_t n_heads;
    uint32_t seq_q;
    uint32_t seq_kv;
    uint32_t head_dim;
    uint32_t block_q;
    uint32_t block_kv;
    uint32_t n_kv_blocks;
    uint32_t n_guard_tokens;
    float    scale;
    uint32_t has_attn_mask;
    uint32_t has_block_mask;
    uint32_t pad0;
};

// One SIMD-group (32 threads) cooperatively computes one query row `qi` for head `bh`.
// Each lane handles strided head dimensions d = lane, lane + 32, ...
// Uses symmetric per-token INT8 QK quantization with SIMD-group reductions (`simd_max`, `simd_sum`).
kernel void kernel_ltx2_sparse_attn_int8_f32(
        constant ltx2_metal_sparse_attn_args & args [[buffer(0)]],
        device const float   * Q                    [[buffer(1)]],
        device const float   * K                    [[buffer(2)]],
        device const float   * V                    [[buffer(3)]],
        device const float   * attn_mask            [[buffer(4)]],
        device const uint8_t * block_mask           [[buffer(5)]],
        device       float   * O                    [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    const uint32_t qi = tgpig.x;
    const uint32_t bh = tgpig.y;

    if (qi >= args.seq_q) {
        return;
    }

    const uint32_t D = args.head_dim;
    const uint64_t q_off = (uint64_t(bh) * uint64_t(args.seq_q) + uint64_t(qi)) * uint64_t(D);
    device const float * q_row = Q + q_off;
    device       float * o_row = O + q_off;

    // Max D supported in registers per SIMD lane = 8 * 32 = 256
    float q_local[8];
    float acc[8];
    int8_t q_i8[8];

    float local_qmax = 0.0f;
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t d = uint32_t(lane) + i * 32u;
        const float qv = (d < D) ? q_row[d] : 0.0f;
        q_local[i] = qv;
        acc[i]     = 0.0f;
        local_qmax = max(local_qmax, fabs(qv));
    }
    const float qmax   = simd_max(local_qmax);
    const float qscale = (qmax > 1e-8f) ? (qmax / 127.0f) : 0.0f;
    const float qinv   = (qscale > 0.0f) ? (1.0f / qscale) : 0.0f;

    for (uint32_t i = 0; i < 8; ++i) {
        const float scaled = clamp(rint(q_local[i] * qinv), -127.0f, 127.0f);
        q_i8[i] = int8_t(scaled);
    }

    const uint32_t qb = qi / max(args.block_q, 1u);
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (uint32_t kb = 0; kb < args.n_kv_blocks; ++kb) {
        const uint32_t k_start = kb * args.block_kv;
        const uint32_t k_end   = min(k_start + args.block_kv, args.seq_kv);

        // Guard-frame invariant: leading guard/conditioning tokens are NEVER pruned.
        const bool is_guard = (k_start < args.n_guard_tokens);
        if (!is_guard && args.has_block_mask != 0u) {
            if (block_mask[uint64_t(qb) * uint64_t(args.n_kv_blocks) + uint64_t(kb)] == 0u) {
                continue;
            }
        }

        for (uint32_t ki = k_start; ki < k_end; ++ki) {
            float mv = 0.0f;
            if (args.has_attn_mask != 0u) {
                mv = attn_mask[uint64_t(qi) * uint64_t(args.seq_kv) + uint64_t(ki)];
                if (!isfinite(mv) || mv <= -1.0e8f) {
                    continue;
                }
            }

            const uint64_t k_off = (uint64_t(bh) * uint64_t(args.seq_kv) + uint64_t(ki)) * uint64_t(D);
            device const float * k_row = K + k_off;
            device const float * v_row = V + k_off;

            float k_local[8];
            float local_kmax = 0.0f;
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t d = uint32_t(lane) + i * 32u;
                const float kv = (d < D) ? k_row[d] : 0.0f;
                k_local[i] = kv;
                local_kmax = max(local_kmax, fabs(kv));
            }
            const float kmax   = simd_max(local_kmax);
            const float kscale = (kmax > 1e-8f) ? (kmax / 127.0f) : 0.0f;
            const float kinv   = (kscale > 0.0f) ? (1.0f / kscale) : 0.0f;

            int32_t local_idot = 0;
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t d = uint32_t(lane) + i * 32u;
                if (d < D) {
                    const int32_t ki8 = int32_t(clamp(rint(k_local[i] * kinv), -127.0f, 127.0f));
                    local_idot += int32_t(q_i8[i]) * ki8;
                }
            }
            const float idot = float(simd_sum(local_idot));
            const float s    = idot * (qscale * kscale * args.scale) + mv;

            const float m_new = max(m_i, s);
            const float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
            const float p     = exp(s - m_new);

            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t d = uint32_t(lane) + i * 32u;
                if (d < D) {
                    acc[i] = acc[i] * alpha + p * v_row[d];
                }
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t d = uint32_t(lane) + i * 32u;
        if (d < D) {
            o_row[d] = acc[i] * inv_l;
        }
    }
}

// FP16-storage / FP32-accumulate variant for Apple Silicon unified memory bandwidth efficiency.
kernel void kernel_ltx2_sparse_attn_int8_f16(
        constant ltx2_metal_sparse_attn_args & args [[buffer(0)]],
        device const half    * Q                    [[buffer(1)]],
        device const half    * K                    [[buffer(2)]],
        device const half    * V                    [[buffer(3)]],
        device const float   * attn_mask            [[buffer(4)]],
        device const uint8_t * block_mask           [[buffer(5)]],
        device       half    * O                    [[buffer(6)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort lane  [[thread_index_in_simdgroup]]) {
    const uint32_t qi = tgpig.x;
    const uint32_t bh = tgpig.y;

    if (qi >= args.seq_q) {
        return;
    }

    const uint32_t D = args.head_dim;
    const uint64_t q_off = (uint64_t(bh) * uint64_t(args.seq_q) + uint64_t(qi)) * uint64_t(D);
    device const half * q_row = Q + q_off;
    device       half * o_row = O + q_off;

    float q_local[8];
    float acc[8];
    int8_t q_i8[8];

    float local_qmax = 0.0f;
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t d = uint32_t(lane) + i * 32u;
        const float qv = (d < D) ? float(q_row[d]) : 0.0f;
        q_local[i] = qv;
        acc[i]     = 0.0f;
        local_qmax = max(local_qmax, fabs(qv));
    }
    const float qmax   = simd_max(local_qmax);
    const float qscale = (qmax > 1e-8f) ? (qmax / 127.0f) : 0.0f;
    const float qinv   = (qscale > 0.0f) ? (1.0f / qscale) : 0.0f;

    for (uint32_t i = 0; i < 8; ++i) {
        q_i8[i] = int8_t(clamp(rint(q_local[i] * qinv), -127.0f, 127.0f));
    }

    const uint32_t qb = qi / max(args.block_q, 1u);
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (uint32_t kb = 0; kb < args.n_kv_blocks; ++kb) {
        const uint32_t k_start = kb * args.block_kv;
        const uint32_t k_end   = min(k_start + args.block_kv, args.seq_kv);
        const bool is_guard    = (k_start < args.n_guard_tokens);
        if (!is_guard && args.has_block_mask != 0u) {
            if (block_mask[uint64_t(qb) * uint64_t(args.n_kv_blocks) + uint64_t(kb)] == 0u) {
                continue;
            }
        }

        for (uint32_t ki = k_start; ki < k_end; ++ki) {
            float mv = 0.0f;
            if (args.has_attn_mask != 0u) {
                mv = attn_mask[uint64_t(qi) * uint64_t(args.seq_kv) + uint64_t(ki)];
                if (!isfinite(mv) || mv <= -1.0e8f) {
                    continue;
                }
            }

            const uint64_t k_off = (uint64_t(bh) * uint64_t(args.seq_kv) + uint64_t(ki)) * uint64_t(D);
            device const half * k_row = K + k_off;
            device const half * v_row = V + k_off;

            float k_local[8];
            float local_kmax = 0.0f;
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t d = uint32_t(lane) + i * 32u;
                const float kv = (d < D) ? float(k_row[d]) : 0.0f;
                k_local[i] = kv;
                local_kmax = max(local_kmax, fabs(kv));
            }
            const float kmax   = simd_max(local_kmax);
            const float kscale = (kmax > 1e-8f) ? (kmax / 127.0f) : 0.0f;
            const float kinv   = (kscale > 0.0f) ? (1.0f / kscale) : 0.0f;

            int32_t local_idot = 0;
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t d = uint32_t(lane) + i * 32u;
                if (d < D) {
                    const int32_t ki8 = int32_t(clamp(rint(k_local[i] * kinv), -127.0f, 127.0f));
                    local_idot += int32_t(q_i8[i]) * ki8;
                }
            }
            const float idot = float(simd_sum(local_idot));
            const float s    = idot * (qscale * kscale * args.scale) + mv;

            const float m_new = max(m_i, s);
            const float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
            const float p     = exp(s - m_new);

            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t d = uint32_t(lane) + i * 32u;
                if (d < D) {
                    acc[i] = acc[i] * alpha + p * float(v_row[d]);
                }
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t d = uint32_t(lane) + i * 32u;
        if (d < D) {
            o_row[d] = half(acc[i] * inv_l);
        }
    }
}
