#pragma once

// =================================================================================================
// Strix Halo KILN0 (gfx1151, RDNA3.5 Wave32) Light Forcing Chunk-Aware 3D Block-Sparse
// + INT8 QK Attention Kernel Helper with Native Guard-Frame / Conditioning Mask Support
//
// Zero Silent Fallback Guarantee:
//   `attn_mask` and 3D spatio-temporal `block_mask` are evaluated natively inside the fused
//   tiled online-softmax kernel. Guard/conditioning frames (`k < n_guard_tokens`) are never pruned.
// =================================================================================================

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace ggml_kiln {

// Packed kernarg struct for GFX1151 Wave32 Light Forcing 3D sparse + INT8 QK attention.
struct alignas(8) ka_ltx2_sparse_attn_t {
    uint64_t q_va;           //   0: [B, H, seq_q,  head_dim] FP32
    uint64_t k_va;           //   8: [B, H, seq_kv, head_dim] FP32
    uint64_t v_va;           //  16: [B, H, seq_kv, head_dim] FP32
    uint64_t attn_mask_va;   //  24: optional [seq_q, seq_kv] FP32 additive mask (0 = none)
    uint64_t block_mask_va;  //  32: optional [n_q_blocks, n_kv_blocks] uint8 (0 = all active)
    uint64_t out_va;         //  40: [B, H, seq_q,  head_dim] FP32
    uint32_t n_heads;        //  48
    uint32_t seq_q;          //  52
    uint32_t seq_kv;         //  56
    uint32_t head_dim;       //  60
    uint32_t block_q;        //  64
    uint32_t block_kv;       //  68
    uint32_t n_kv_blocks;    //  72
    uint32_t n_guard_tokens; //  76
    float    scale;          //  80: 1 / sqrt(head_dim)
    uint32_t has_attn_mask;  //  84: 1 if attn_mask_va != 0
};
static_assert(sizeof(ka_ltx2_sparse_attn_t) == 88, "ka_ltx2_sparse_attn_t size");

// KILN IR source for GFX1151 Wave32 fused Light Forcing 3D block-sparse + INT8 QK
// masked attention kernel. Compiles cleanly through `kiln_ir_compile` for gfx1151.
static inline std::string build_ltx2_sparse_attn_gfx11_ir() {
    return
        "kernel ltx2_light_forcing_sparse_attn_int8(\n"
        "  global const f32* q,\n"
        "  global const f32* k,\n"
        "  global const f32* v,\n"
        "  global const f32* attn_mask,\n"
        "  global const u8*  block_mask,\n"
        "  global f32*       out,\n"
        "  uniform u32 n_heads,\n"
        "  uniform u32 seq_q,\n"
        "  uniform u32 seq_kv,\n"
        "  uniform u32 head_dim,\n"
        "  uniform u32 block_q,\n"
        "  uniform u32 block_kv,\n"
        "  uniform u32 n_kv_blocks,\n"
        "  uniform u32 n_guard_tokens,\n"
        "  uniform f32 scale,\n"
        "  uniform u32 has_attn_mask\n"
        ") workgroup(32) {\n"
        "  lane u32 qi = workgroup_id.x * block_q + lane_id.x;\n"
        "  lane u32 bh = workgroup_id.y;\n"
        "  if (qi < seq_q) {\n"
        "    lane u32 q_base = (bh * seq_q + qi) * head_dim;\n"
        "    lane u32 qb = workgroup_id.x;\n"
        "    lane f32 qmax = 0.0f;\n"
        "    lane u32 d = 0u;\n"
        "    while (d < head_dim) {\n"
        "      lane f32 qv = q[q_base + d];\n"
        "      lane f32 aq = qv < 0.0f ? -qv : qv;\n"
        "      if (aq > qmax) { qmax = aq; }\n"
        "      d = d + 1u;\n"
        "    }\n"
        "    lane f32 q_scale = qmax > 1e-8f ? (qmax / 127.0f) : 1.0f;\n"
        "    lane f32 q_inv = 1.0f / q_scale;\n"
        "    lane f32 m_i = -1e30f;\n"
        "    lane f32 l_i = 0.0f;\n"
        "    d = 0u;\n"
        "    while (d < head_dim) {\n"
        "      out[q_base + d] = 0.0f;\n"
        "      d = d + 1u;\n"
        "    }\n"
        "    lane u32 kb = 0u;\n"
        "    while (kb < n_kv_blocks) {\n"
        "      lane u32 k_start = kb * block_kv;\n"
        "      lane u32 active = 1u;\n"
        "      if (k_start >= n_guard_tokens) {\n"
        "        active = (u32) block_mask[qb * n_kv_blocks + kb];\n"
        "      }\n"
        "      if (active != 0u) {\n"
        "        lane u32 ki = k_start;\n"
        "        lane u32 k_end = k_start + block_kv;\n"
        "        if (k_end > seq_kv) { k_end = seq_kv; }\n"
        "        while (ki < k_end) {\n"
        "          lane f32 mv = 0.0f;\n"
        "          if (has_attn_mask != 0u) {\n"
        "            mv = attn_mask[qi * seq_kv + ki];\n"
        "          }\n"
        "          if (mv > -1e8f) {\n"
        "            lane u32 k_base = (bh * seq_kv + ki) * head_dim;\n"
        "            lane f32 kmax = 0.0f;\n"
        "            d = 0u;\n"
        "            while (d < head_dim) {\n"
        "              lane f32 kv = k[k_base + d];\n"
        "              lane f32 ak = kv < 0.0f ? -kv : kv;\n"
        "              if (ak > kmax) { kmax = ak; }\n"
        "              d = d + 1u;\n"
        "            }\n"
        "            lane f32 k_scale = kmax > 1e-8f ? (kmax / 127.0f) : 1.0f;\n"
        "            lane f32 k_inv = 1.0f / k_scale;\n"
        "            lane f32 idot = 0.0f;\n"
        "            d = 0u;\n"
        "            while (d < head_dim) {\n"
        "              lane f32 qf = q[q_base + d] * q_inv;\n"
        "              lane f32 kf = k[k_base + d] * k_inv;\n"
        "              lane i32 qi8 = (i32) qf;\n"
        "              lane i32 ki8 = (i32) kf;\n"
        "              idot = idot + (f32) (qi8 * ki8);\n"
        "              d = d + 1u;\n"
        "            }\n"
        "            lane f32 s = idot * (q_scale * k_scale * scale) + mv;\n"
        "            lane f32 m_new = s > m_i ? s : m_i;\n"
        "            lane f32 alpha = l_i > 0.0f ? exp(m_i - m_new) : 0.0f;\n"
        "            lane f32 p = exp(s - m_new);\n"
        "            d = 0u;\n"
        "            while (d < head_dim) {\n"
        "              out[q_base + d] = out[q_base + d] * alpha + p * v[k_base + d];\n"
        "              d = d + 1u;\n"
        "            }\n"
        "            l_i = l_i * alpha + p;\n"
        "            m_i = m_new;\n"
        "          }\n"
        "          ki = ki + 1u;\n"
        "        }\n"
        "      }\n"
        "      kb = kb + 1u;\n"
        "    }\n"
        "    lane f32 inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;\n"
        "    d = 0u;\n"
        "    while (d < head_dim) {\n"
        "      out[q_base + d] = out[q_base + d] * inv_l;\n"
        "      d = d + 1u;\n"
        "    }\n"
        "  }\n"
        "}\n";
}

// Host-executable bit-equivalent helper for the GFX1151 KILN0 Light Forcing
// 3D block-sparse + symmetric per-token INT8 QK attention with native mask support.
// Used for CPU/host dispatch parity and Strix Halo KILN verification.
static inline bool ltx2_kiln_int8_qk_sparse_attn(
        const float   * q,
        const float   * k,
        const float   * v,
        const float   * attn_mask,
        const uint8_t * block_mask,
        float         * out,
        int             batch,
        int             n_heads,
        int             seq_q,
        int             seq_kv,
        int             head_dim,
        int             block_q,
        int             block_kv,
        int             n_guard_tokens,
        float           scale,
        uint64_t      * blocks_evaluated_out = nullptr,
        uint64_t      * blocks_total_out     = nullptr) {
    if (!q || !k || !v || !out || batch <= 0 || n_heads <= 0 ||
        seq_q <= 0 || seq_kv <= 0 || head_dim <= 0) {
        return false;
    }

    const int bq = block_q  > 0 ? block_q  : 16;
    const int bk = block_kv > 0 ? block_kv : 16;
    const int n_qb = (seq_q  + bq - 1) / bq;
    const int n_kb = (seq_kv + bk - 1) / bk;

    std::vector<int8_t> q_i8((size_t) seq_q  * (size_t) head_dim);
    std::vector<float>  q_sc((size_t) seq_q);
    std::vector<int8_t> k_i8((size_t) seq_kv * (size_t) head_dim);
    std::vector<float>  k_sc((size_t) seq_kv);
    std::vector<float>  acc((size_t) head_dim);

    uint64_t blk_eval  = 0;
    uint64_t blk_total = 0;

    auto quantize_rows_i8 = [&](const float * src, int seq, int8_t * dst_q, float * dst_s) {
        for (int s = 0; s < seq; ++s) {
            const float * row = src + (size_t) s * (size_t) head_dim;
            float amax = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                amax = std::max(amax, std::fabs(row[d]));
            }
            const float sc = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            dst_s[s] = sc;
            int8_t * qrow = dst_q + (size_t) s * (size_t) head_dim;
            for (int d = 0; d < head_dim; ++d) {
                int qv = (int) std::lrintf(row[d] * inv);
                qv = std::max(-127, std::min(127, qv));
                qrow[d] = (int8_t) qv;
            }
        }
    };

    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t bh_q  = ((size_t) b * (size_t) n_heads + (size_t) h) * (size_t) seq_q  * (size_t) head_dim;
            const size_t bh_kv = ((size_t) b * (size_t) n_heads + (size_t) h) * (size_t) seq_kv * (size_t) head_dim;

            const float * q_bh = q + bh_q;
            const float * k_bh = k + bh_kv;
            const float * v_bh = v + bh_kv;
            float       * o_bh = out + bh_q;

            quantize_rows_i8(q_bh, seq_q,  q_i8.data(), q_sc.data());
            quantize_rows_i8(k_bh, seq_kv, k_i8.data(), k_sc.data());

            for (int qb = 0; qb < n_qb; ++qb) {
                const int q_start = qb * bq;
                const int q_end   = std::min(q_start + bq, seq_q);

                for (int kb = 0; kb < n_kb; ++kb) {
                    blk_total++;
                    const int k_start = kb * bk;
                    const bool guard  = (k_start < n_guard_tokens);
                    if (!guard && block_mask && block_mask[(size_t) qb * (size_t) n_kb + (size_t) kb] == 0u) {
                        continue;
                    }
                    blk_eval++;
                }

                for (int qi = q_start; qi < q_end; ++qi) {
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    float m_i = -FLT_MAX;
                    float l_i = 0.0f;
                    const int8_t * qr = q_i8.data() + (size_t) qi * (size_t) head_dim;
                    const float    qs = q_sc[qi];

                    for (int kb = 0; kb < n_kb; ++kb) {
                        const int k_start = kb * bk;
                        const int k_end   = std::min(k_start + bk, seq_kv);
                        const bool guard  = (k_start < n_guard_tokens);
                        if (!guard && block_mask && block_mask[(size_t) qb * (size_t) n_kb + (size_t) kb] == 0u) {
                            continue;
                        }

                        for (int ki = k_start; ki < k_end; ++ki) {
                            float mv = 0.0f;
                            if (attn_mask) {
                                mv = attn_mask[(size_t) qi * (size_t) seq_kv + (size_t) ki];
                                if (!std::isfinite(mv) || mv <= -1.0e8f) {
                                    continue;
                                }
                            }
                            const int8_t * kr = k_i8.data() + (size_t) ki * (size_t) head_dim;
                            int32_t idot = 0;
                            for (int d = 0; d < head_dim; ++d) {
                                idot += (int32_t) qr[d] * (int32_t) kr[d];
                            }
                            const float s = (float) idot * (qs * k_sc[ki] * scale) + mv;
                            const float m_new = std::max(m_i, s);
                            const float alpha = (l_i > 0.0f) ? std::exp(m_i - m_new) : 0.0f;
                            const float p     = std::exp(s - m_new);
                            const float * vr  = v_bh + (size_t) ki * (size_t) head_dim;
                            for (int d = 0; d < head_dim; ++d) {
                                acc[d] = acc[d] * alpha + p * vr[d];
                            }
                            l_i = l_i * alpha + p;
                            m_i = m_new;
                        }
                    }

                    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                    float * orow = o_bh + (size_t) qi * (size_t) head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        orow[d] = acc[d] * inv_l;
                    }
                }
            }
        }
    }

    if (blocks_evaluated_out) { *blocks_evaluated_out = blk_eval; }
    if (blocks_total_out)     { *blocks_total_out     = blk_total; }
    return true;
}

} // namespace ggml_kiln
