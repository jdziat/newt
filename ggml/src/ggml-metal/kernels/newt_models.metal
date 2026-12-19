#include "common.h"
#include "dequantize.h"

kernel void kernel_cpy_f32_f32_flat4(
        constant int64_t & n4,
        device const float4 * src,
        device       float4 * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid);
    if (i < n4) {
        dst[i] = src[i];
    }
}

// Coalesced 32x32 shared-memory tiled F32 transpose for CONT(transpose/permute) when axis 1 or 2 is contiguous in src
// Grid: ((N0 + 31)/32, (NC + 31)/32, NA * NB), threadgroup: (32, 8, 1)
kernel void kernel_cpy_f32_transpose_tile(
        constant ggml_metal_kargs_transpose_tile & args,
        device const float * src,
        device       float * dst,
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tid   [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][33];

    const uint z = tgpig.z;
    const uint a = z % uint(args.NA);
    const uint b = z / uint(args.NA);
    device const float * base_s = src + uint64_t(b) * args.sB + uint64_t(a) * args.sA;
    device       float * base_d = dst + uint64_t(b) * args.dB + uint64_t(a) * args.dA;

    const int tx = int(tid.x);
    const int ty = int(tid.y);
    const int ic_in = int(tgpig.y) * 32 + tx;
    const int i0_in_base = int(tgpig.x) * 32 + ty;
    if (ic_in < args.NC) {
        FOR_UNROLL (int k = 0; k < 32; k += 8) {
            const int i0 = i0_in_base + k;
            if (i0 < args.N0) {
                tile[ty + k][tx] = base_s[uint64_t(i0) * args.s0 + uint64_t(ic_in)];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int i0_out = int(tgpig.x) * 32 + tx;
    const int ic_out_base = int(tgpig.y) * 32 + ty;
    if (i0_out < args.N0) {
        FOR_UNROLL (int k = 0; k < 32; k += 8) {
            const int ic = ic_out_base + k;
            if (ic < args.NC) {
                base_d[uint64_t(ic) * args.dC + uint64_t(i0_out)] = tile[tx][ty + k];
            }
        }
    }
}

// Fused L2Clip: dst = x / clamp(sqrt(sum_rows(x^2)) * scale + bias, cmin, cmax)
// Eliminates 6-op SQR -> SUM_ROWS -> SQRT -> SCALE -> CLAMP -> DIV sequence (720 dispatches/tok on Inkling2!)
// Grid: ((nrows + 3) / 4, 1, 1), threadgroup: (32, 4, 1)
kernel void kernel_l2_clip_f32(
        constant ggml_metal_kargs_l2_clip & args,
        device const float * src,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int row = int(tgpig.x) * 4 + int(sgitg);
    if (row >= args.nrows) {
        return;
    }
    device const float * x = src + uint64_t(row) * uint64_t(args.ne0);
    device       float * y = dst + uint64_t(row) * uint64_t(args.ne0);
    float sum_sq = 0.0f;
    for (int i = int(tiisg); i < args.ne0; i += 32) {
        const float v = x[i];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    const float denom = clamp(sqrt(sum_sq) * args.scale + args.bias, args.cmin, args.cmax);
    for (int i = int(tiisg); i < args.ne0; i += 32) {
        y[i] = x[i] / denom;
    }
}

// Fused Inkling2 MessageGate blend: dst = (h - fg * h) + mg * msg
// Grid: ((n + 255) / 256, 1, 1), threadgroup: (256, 1, 1)
kernel void kernel_msg_gate_blend_f32(
        constant int64_t   & n,
        device const float * h,
        device const float * fg,
        device const float * msg,
        device const float * mg,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid);
    if (i < n) {
        const float hv = h[i];
        dst[i] = (hv - fg[i] * hv) + mg[i] * msg[i];
    }
}

// Fused ADD + SCALE: dst = (a + b) * scale + bias
// Grid: ((n + 255) / 256, 1, 1), threadgroup: (256, 1, 1)
kernel void kernel_add_scale_f32(
        constant ggml_metal_kargs_add_scale & args,
        device const float * a,
        device const float * b,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid);
    if (i < args.n) {
        dst[i] = (a[i] + b[i]) * args.scale + args.bias;
    }
}

//
// GLM-5.3 mHC / DSA & DeepSeek-V4 custom ops
//

kernel void kernel_mhc_pre(
        constant ggml_metal_kargs_mhc_pre & args,
        device const float * x,
        device const char  * z,
        device const float * base,
        device const float * scale,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float zsum[80];
    threadgroup float wsh[80];
    threadgroup float red[8];

    const int64_t t  = int64_t(tgpig.x);
    const int64_t hc = args.hc;
    if (hc <= 0 || hc > 8) {
        return;
    }
    const int64_t M  = (2 + hc) * hc;
    const int64_t K  = hc * args.n_embd;
    device const float * xt = x + t * K;

    if (int64_t(tid) < M) {
        float acc = *(device const float *)(z + uint64_t(t) * args.znb1 + uint64_t(tid) * sizeof(float));
        for (int64_t q = 1; q < args.n_part; ++q) {
            acc += *(device const float *)(z + uint64_t(q) * args.znb2 + uint64_t(t) * args.znb1 + uint64_t(tid) * sizeof(float));
        }
        zsum[tid] = acc;
    }

    float ss = 0.0f;
    for (int64_t i = int64_t(tid); i < K; i += 256) {
        const float v = xt[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (tiisg == 0) {
        red[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) {
            s += red[i];
        }
        const float inv = 1.0f / sqrt(s / float(K) + args.rms_eps);

        threadgroup float * pre  = wsh;
        threadgroup float * post = wsh + hc;
        threadgroup float * C    = wsh + 2 * hc;
        const float s0 = scale[0];
        const float s1 = scale[1];
        const float s2 = scale[2];
        for (int64_t n = 0; n < hc; ++n) {
            pre[n]  = 1.0f / (1.0f + exp(-((zsum[n]      * inv) * s0 + base[n])))      + args.hc_eps;
            post[n] = 2.0f / (1.0f + exp(-((zsum[hc + n] * inv) * s1 + base[hc + n])));
        }
        for (int64_t i = 0; i < hc; ++i) {
            threadgroup float * row = C + i * hc;
            float mx = -INFINITY;
            for (int64_t j = 0; j < hc; ++j) {
                row[j] = (zsum[2 * hc + i * hc + j] * inv) * s2 + base[2 * hc + i * hc + j];
                mx = max(mx, row[j]);
            }
            float sum = 0.0f;
            for (int64_t j = 0; j < hc; ++j) {
                row[j] = exp(row[j] - mx);
                sum += row[j];
            }
            for (int64_t j = 0; j < hc; ++j) {
                row[j] = row[j] / sum + args.hc_eps;
            }
        }
        for (int it = 0; it < args.iters; ++it) {
            if (it > 0) {
                for (int64_t i = 0; i < hc; ++i) {
                    float sum = 0.0f;
                    for (int64_t j = 0; j < hc; ++j) sum += C[i * hc + j];
                    for (int64_t j = 0; j < hc; ++j) C[i * hc + j] /= (sum + args.hc_eps);
                }
            }
            for (int64_t j = 0; j < hc; ++j) {
                float sum = 0.0f;
                for (int64_t i = 0; i < hc; ++i) sum += C[i * hc + j];
                for (int64_t i = 0; i < hc; ++i) C[i * hc + j] /= (sum + args.hc_eps);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * wt = dst + args.n_embd * args.n_tokens + t * M;
    if (int64_t(tid) < M) {
        wt[tid] = wsh[tid];
    }
    device float * ut = dst + t * args.n_embd;
    for (int64_t e = int64_t(tid); e < args.n_embd; e += 256) {
        float acc = 0.0f;
        for (int64_t n = 0; n < hc; ++n) {
            acc += wsh[n] * xt[n * args.n_embd + e];
        }
        ut[e] = acc;
    }
}

kernel void kernel_mhc_post(
        constant ggml_metal_kargs_mhc_post & args,
        device const float * x,
        device const char  * a,
        device const float * w,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const int64_t idx = int64_t(tgpig.x) * 256 + int64_t(tid);
    const int64_t t   = int64_t(tgpig.y);
    const int64_t n_embd = args.n_embd;
    const int64_t hc     = args.hc;
    if (idx >= n_embd * hc || t >= args.n_tokens) {
        return;
    }
    const int64_t e  = idx % n_embd;
    const int64_t j  = idx / n_embd;
    const int64_t M  = (2 + hc) * hc;
    device const float * wt = w + n_embd * args.n_tokens + t * M;
    device const float * C  = wt + 2 * hc;
    device const float * xt = x + t * hc * n_embd;
    device const float * at = (device const float *)(a + uint64_t(t) * args.anb1);
    float acc = wt[hc + j] * at[e];
    for (int64_t i = 0; i < hc; ++i) {
        acc += C[i * hc + j] * xt[i * n_embd + e];
    }
    dst[(t * hc + j) * n_embd + e] = acc;
}

kernel void kernel_dsa_idx_reduce(
        constant ggml_metal_kargs_dsa_idx_reduce & args,
        device const float * s,
        device const float * w,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const uint32_t p = tgpig.x * 256u + uint32_t(tid);
    const uint32_t t = tgpig.y;
    if (p >= args.n_pool || t >= args.n_tok) {
        return;
    }
    float acc = 0.0f;
    const uint64_t w_base = uint64_t(t) * args.n_head;
    const uint64_t s_t    = uint64_t(t) * args.n_head;
    for (uint32_t h = 0; h < args.n_head; ++h) {
        const float x = s[uint64_t(p) + uint64_t(args.n_pool) * (s_t + uint64_t(h))] * args.scale;
        acc += w[w_base + h] * max(x, 0.0f);
    }
    dst[uint64_t(t) * args.n_pool + uint64_t(p)] = acc;
}

kernel void kernel_kda_step_s128(
        constant ggml_metal_kargs_kda_step & args,
        device const char  * st,
        device const char  * qv,
        device const char  * kv,
        device const char  * vv,
        device const char  * gk,
        device const char  * bt,
        device const float * dtb,
        device const float * ah,
        device       float * dst,
        device       float * dst_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]]) {
    constexpr uint S = 128;
    const uint tx  = tpitg.x;
    const uint ty  = tpitg.y;
    const uint tid = ty * 32u + tx;
    const uint h   = tgpig.x >> 2;
    const uint blk = tgpig.x & 3u;
    const uint b   = tgpig.y;
    if (h >= args.n_head || b >= args.n_seq) {
        return;
    }
    const uint row = blk * 32u + tx;
    const uint hk  = h % args.n_head_k;
    const uint c0  = ty * 32u;

    threadgroup float sh_q[S];
    threadgroup float sh_k[S];
    threadgroup float sh_e[S];
    threadgroup float sh_red[4][32];

    // Load initial state tile once into F32 registers across all T tokens (supports F32 and F16 state).
    const uint64_t st_base = (uint64_t(b) * args.n_head + h) * (S * S) + row;
    float s_reg[32];
    if (args.s_is_f16 != 0u) {
        device const half * sp_h = (device const half *) st + st_base;
        for (uint i = 0u; i < 32u; ++i) {
            s_reg[i] = float(sp_h[(c0 + i) * S]);
        }
    } else {
        device const float * sp_f = (device const float *) st + st_base;
        for (uint i = 0u; i < 32u; ++i) {
            s_reg[i] = sp_f[(c0 + i) * S];
        }
    }

    const uint64_t s_base_offset = uint64_t(S) * args.n_head * args.n_tok * args.n_seq;

    for (uint t = 0u; t < args.n_tok; ++t) {
        device const float * qp = (device const float *) (qv + uint64_t(hk) * args.q_nb1  + uint64_t(t) * args.q_nb2  + uint64_t(b) * args.q_nb3);
        device const float * kp = (device const float *) (kv + uint64_t(hk) * args.k_nb1  + uint64_t(t) * args.k_nb2  + uint64_t(b) * args.k_nb3);
        device const float * vp = (device const float *) (vv + uint64_t(h)  * args.v_nb1  + uint64_t(t) * args.v_nb2  + uint64_t(b) * args.v_nb3);
        device const float * gp = (device const float *) (gk + uint64_t(h)  * args.gk_nb1 + uint64_t(t) * args.gk_nb2 + uint64_t(b) * args.gk_nb3);

        const float q_raw = qp[tid];
        const float k_raw = kp[tid];

        float e_scalar = 1.0f;
        if (args.scalar_g != 0u) {
            e_scalar = exp(gp[0]);
        } else {
            const float g = gp[tid];
            sh_e[tid] = args.gated != 0u
                ? exp(args.lower_bound / (1.0f + exp(ah[h] * (g + dtb[uint64_t(h) * S + tid]))))
                : exp(g);
        }

        const float qq_w = simd_sum(q_raw * q_raw);
        const float kk_w = simd_sum(k_raw * k_raw);
        if (tx == 0u) {
            sh_red[ty][0] = qq_w;
            sh_red[ty][1] = kk_w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float qq = sh_red[0][0] + sh_red[1][0] + sh_red[2][0] + sh_red[3][0];
        const float kk = sh_red[0][1] + sh_red[1][1] + sh_red[2][1] + sh_red[3][1];
        const bool  l2_clamp        = (args.l2_clamp & 1u) != 0u;
        const bool  last_state_only = (args.l2_clamp & 2u) != 0u;
        const float q_den = l2_clamp ? max(sqrt(qq), args.eps) : sqrt(qq + args.eps);
        const float k_den = l2_clamp ? max(sqrt(kk), args.eps) : sqrt(kk + args.eps);
        sh_q[tid] = q_raw * (args.scale / q_den);
        sh_k[tid] = k_raw * (1.0f / k_den);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta_raw = *(device const float *) (bt + uint64_t(h) * args.beta_nb0 + uint64_t(t) * args.beta_nb2 + uint64_t(b) * args.beta_nb3);
        const float beta     = 1.0f / (1.0f + exp(-beta_raw));

        float kstate_part = 0.0f;
        if (args.scalar_g != 0u) {
            for (uint i = 0u; i < 32u; ++i) {
                const uint c = c0 + i;
                const float sv = s_reg[i] * e_scalar;
                s_reg[i] = sv;
                kstate_part = fma(sv, sh_k[c], kstate_part);
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) {
                const uint c = c0 + i;
                const float sv = s_reg[i] * sh_e[c];
                s_reg[i] = sv;
                kstate_part = fma(sv, sh_k[c], kstate_part);
            }
        }
        sh_red[ty][tx] = kstate_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kstate = sh_red[0][tx] + sh_red[1][tx] + sh_red[2][tx] + sh_red[3][tx];
        const float coef   = beta * (vp[row] - kstate);

        const uint64_t bth     = (uint64_t(b) * args.n_tok + t) * args.n_head + h;
        const bool     write_s = !last_state_only || (t + 1u == args.n_tok);
        const bool     direct_s = (args.l2_clamp & 4u) != 0u;
        const uint64_t s_slot  = (last_state_only || direct_s) ? (uint64_t(b) * args.n_head + h) : bth;
        device float * o_out   = dst + bth * S;
        device float * s_out   = direct_s
            ? (dst_state + s_slot * (S * S) + row)
            : (dst + s_base_offset + s_slot * (S * S) + row);
        float out_part = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            const uint c = c0 + i;
            const float ns = fma(coef, sh_k[c], s_reg[i]);
            s_reg[i] = ns;
            if (write_s) {
                s_out[c * S] = ns;
            }
            out_part = fma(ns, sh_q[c], out_part);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh_red[ty][tx] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ty == 0u) {
            o_out[row] = sh_red[0][tx] + sh_red[1][tx] + sh_red[2][tx] + sh_red[3][tx];
        }
        if (t + 1u < args.n_tok) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void kernel_kda_step_gen(
        constant ggml_metal_kargs_kda_step & args,
        device const char  * st,
        device const char  * qv,
        device const char  * kv,
        device const char  * vv,
        device const char  * gk,
        device const char  * bt,
        device const float * dtb,
        device const float * ah,
        device       float * dst,
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]]) {
    const uint tid = tpitg.x;
    const uint h   = tgpig.x;
    const uint b   = tgpig.y;
    if (h >= args.n_head || b >= args.n_seq) {
        return;
    }
    const uint hk = h % args.n_head_k;

    threadgroup float sh_q[256];
    threadgroup float sh_k[256];
    threadgroup float sh_e[256];
    threadgroup float sh_red[4][2];

    const uint64_t st_base = (uint64_t(b) * args.n_head + h) * args.S_v * args.S_k;
    device const float * sp_cur_f = (device const float *) st + st_base;
    device const half  * sp_cur_h = (device const half  *) st + st_base;
    bool cur_is_f16 = (args.s_is_f16 != 0u);
    const uint64_t s_base_offset = uint64_t(args.S_v) * args.n_head * args.n_tok * args.n_seq;

    for (uint t = 0u; t < args.n_tok; ++t) {
        device const float * qp = (device const float *) (qv + uint64_t(hk) * args.q_nb1  + uint64_t(t) * args.q_nb2  + uint64_t(b) * args.q_nb3);
        device const float * kp = (device const float *) (kv + uint64_t(hk) * args.k_nb1  + uint64_t(t) * args.k_nb2  + uint64_t(b) * args.k_nb3);
        device const float * vp = (device const float *) (vv + uint64_t(h)  * args.v_nb1  + uint64_t(t) * args.v_nb2  + uint64_t(b) * args.v_nb3);
        device const float * gp = (device const float *) (gk + uint64_t(h)  * args.gk_nb1 + uint64_t(t) * args.gk_nb2 + uint64_t(b) * args.gk_nb3);

        float qq_t = 0.0f, kk_t = 0.0f;
        const float e_scalar = args.scalar_g != 0u ? exp(gp[0]) : 0.0f;
        for (uint i = tid; i < args.S_k; i += 128u) {
            const float qx = qp[i];
            const float kx = kp[i];
            sh_q[i] = qx;
            sh_k[i] = kx;
            qq_t += qx * qx;
            kk_t += kx * kx;
            if (args.scalar_g != 0u) {
                sh_e[i] = e_scalar;
            } else {
                const float g = gp[i];
                sh_e[i] = args.gated != 0u
                    ? exp(args.lower_bound / (1.0f + exp(ah[h] * (g + dtb[uint64_t(h) * args.S_k + i]))))
                    : exp(g);
            }
        }
        qq_t = simd_sum(qq_t);
        kk_t = simd_sum(kk_t);
        if ((tid & 31u) == 0u) {
            sh_red[tid >> 5][0] = qq_t;
            sh_red[tid >> 5][1] = kk_t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qq = sh_red[0][0] + sh_red[1][0] + sh_red[2][0] + sh_red[3][0];
        const float kk = sh_red[0][1] + sh_red[1][1] + sh_red[2][1] + sh_red[3][1];
        const bool  l2_clamp        = (args.l2_clamp & 1u) != 0u;
        const bool  last_state_only = (args.l2_clamp & 2u) != 0u;
        const float qs = args.scale / (l2_clamp ? max(sqrt(qq), args.eps) : sqrt(qq + args.eps));
        const float ks = 1.0f       / (l2_clamp ? max(sqrt(kk), args.eps) : sqrt(kk + args.eps));
        for (uint i = tid; i < args.S_k; i += 128u) {
            sh_q[i] *= qs;
            sh_k[i] *= ks;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta_raw = *(device const float *) (bt + uint64_t(h) * args.beta_nb0 + uint64_t(t) * args.beta_nb2 + uint64_t(b) * args.beta_nb3);
        const float beta     = 1.0f / (1.0f + exp(-beta_raw));
        const uint64_t bth   = (uint64_t(b) * args.n_tok + t) * args.n_head + h;
        const uint64_t s_slot = last_state_only ? (uint64_t(b) * args.n_head + h) : bth;
        device float * o_out = dst + bth * args.S_v;
        device float * s_out = dst + s_base_offset + s_slot * args.S_v * args.S_k;

        for (uint r = tid; r < args.S_v; r += 128u) {
            float kstate = 0.0f;
            if (cur_is_f16) {
                for (uint c = 0u; c < args.S_k; ++c) {
                    kstate = fma(float(sp_cur_h[r + c * args.S_v]) * sh_e[c], sh_k[c], kstate);
                }
            } else {
                for (uint c = 0u; c < args.S_k; ++c) {
                    kstate = fma(sp_cur_f[r + c * args.S_v] * sh_e[c], sh_k[c], kstate);
                }
            }
            const float coef = beta * (vp[r] - kstate);
            float acc = 0.0f;
            if (cur_is_f16) {
                for (uint c = 0u; c < args.S_k; ++c) {
                    const float ns = fma(coef, sh_k[c], float(sp_cur_h[r + c * args.S_v]) * sh_e[c]);
                    s_out[r + c * args.S_v] = ns;
                    acc = fma(ns, sh_q[c], acc);
                }
            } else {
                for (uint c = 0u; c < args.S_k; ++c) {
                    const float ns = fma(coef, sh_k[c], sp_cur_f[r + c * args.S_v] * sh_e[c]);
                    s_out[r + c * args.S_v] = ns;
                    acc = fma(ns, sh_q[c], acc);
                }
            }
            o_out[r] = acc;
        }
        sp_cur_f = s_out;
        cur_is_f16 = false;
        if (t + 1u < args.n_tok) {
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }
}

kernel void kernel_kda_conv(
        constant ggml_metal_kargs_kda_conv & args,
        device const float * st,
        device const float * xq,
        device const float * xk,
        device const float * xv,
        device const float * wq,
        device const float * wk,
        device const float * wv,
        device       float * dst,
        device       float * dst_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]]) {
    const uint item = tgpig.x * 128u + tpitg.x;
    const uint s    = tgpig.y;
    if (item >= args.n_streams * args.d_inner || s >= args.n_seqs) {
        return;
    }
    const uint qkv   = item / args.d_inner;
    const uint ch    = item % args.d_inner;
    const uint n_tok = args.n_t * args.n_seqs;
    const uint hist  = args.d_conv - 1u;
    const uint cs    = hist * args.d_inner;
    const uint n_r   = args.n_streams * cs;

    device const float * x = (qkv == 0u) ? xq : ((qkv == 1u) ? xk : xv);
    device const float * w = ((qkv == 0u) ? wq : ((qkv == 1u) ? wk : wv)) + uint64_t(ch) * args.d_conv;
    device const float * sbase = st + uint64_t(s) * args.st_stride + uint64_t(qkv) * cs + uint64_t(ch) * hist;
    device float * y_base    = dst + uint64_t(qkv) * args.d_inner * n_tok;
    device float * snew_base = (args.direct_s != 0u)
        ? (dst_state + uint64_t(s) * args.s_dst_stride + uint64_t(qkv) * cs + uint64_t(ch) * hist)
        : (dst + uint64_t(args.n_streams) * args.d_inner * n_tok + uint64_t(s) * n_r + uint64_t(qkv) * cs + uint64_t(ch) * hist);
    device float * snap_base = dst + uint64_t(args.n_streams) * args.d_inner * n_tok + uint64_t(n_r) * args.n_seqs + uint64_t(qkv) * cs + uint64_t(ch) * hist;

    if (args.d_conv <= 8u) {
        float wr[8];
        float win[8];
        for (uint i = 0u; i < args.d_conv; ++i) {
            wr[i] = w[i];
        }
        for (uint i = 0u; i < hist; ++i) {
            win[i] = sbase[i];
        }
        for (uint t = 0u; t < args.n_t; ++t) {
            win[hist] = x[ch + (uint64_t(s) * args.n_t + t) * args.d_inner];
            float sum = 0.0f;
            for (uint i = 0u; i < args.d_conv; ++i) {
                sum = fma(wr[i], win[i], sum);
            }
            y_base[ch + (uint64_t(s) * args.n_t + t) * args.d_inner] = sum / (1.0f + exp(-sum));
            for (uint i = 0u; i < hist; ++i) {
                win[i] = win[i + 1u];
            }
            if (t < args.n_snap) {
                for (uint i = 0u; i < hist; ++i) {
                    snap_base[uint64_t(t) * n_r + i] = win[i];
                }
            }
        }
        for (uint i = 0u; i < hist; ++i) {
            snew_base[i] = win[i];
        }
    } else {
        for (uint t = 0u; t < args.n_t; ++t) {
            float sum = 0.0f;
            for (uint i = 0u; i < args.d_conv; ++i) {
                const uint j = t + i;
                const float c = j < hist ? sbase[j] : x[ch + (uint64_t(s) * args.n_t + (j - hist)) * args.d_inner];
                sum = fma(w[i], c, sum);
            }
            y_base[ch + (uint64_t(s) * args.n_t + t) * args.d_inner] = sum / (1.0f + exp(-sum));
        }
        for (uint i = 0u; i < hist; ++i) {
            const uint j = args.n_t + i;
            snew_base[i] = j < hist ? sbase[j] : x[ch + (uint64_t(s) * args.n_t + (j - hist)) * args.d_inner];
        }
        for (uint t = 0u; t < args.n_snap; ++t) {
            for (uint i = 0u; i < hist; ++i) {
                const uint j = t + 1u + i;
                snap_base[uint64_t(t) * n_r + i] = j < hist ? sbase[j] : x[ch + (uint64_t(s) * args.n_t + (j - hist)) * args.d_inner];
            }
        }
    }
}

template <bool IS_F16>
static inline float4 dsa_load_ck(device const char * ckv, uint64_t ck_nb1, uint32_t cell, uint32_t v) {
    if (IS_F16) {
        device const half4 * crow = (device const half4 *)(ckv + uint64_t(cell) * ck_nb1);
        return float4(crow[v]);
    } else {
        device const float4 * crow = (device const float4 *)(ckv + uint64_t(cell) * ck_nb1);
        return crow[v];
    }
}

template <bool IS_F16>
kernel void kernel_dsa_attn(
        constant ggml_metal_kargs_dsa_attn & args,
        device const char * qa,
        device const char * ckv,
        device const char * ix,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    constexpr uint32_t HG      = 4;
    constexpr uint32_t RR      = 2;
    constexpr uint32_t CH      = 32 * RR;
    constexpr uint32_t NV4_MAX = 128;
    constexpr float    NEG_INF = -3.0e38f;
    constexpr float    NEG_LIM = -1.0e38f;

    threadgroup float4 sh_q[HG * NV4_MAX];    // 8192 B
    threadgroup float  sh_part[CH * HG * 8];  // 8192 B
    threadgroup float  sh_sc[CH * HG];        // 1024 B
    threadgroup int    sh_cell[CH];           //  256 B
    threadgroup float  sh_red[HG * 8];        //  128 B
    threadgroup float  sh_alpha[HG];
    threadgroup float  sh_mnew[HG];
    threadgroup uint   sh_any;

    const uint32_t grp = tgpig.x;
    const uint32_t t   = tgpig.y;
    const uint32_t hbase = grp * args.hg;
    if (hbase >= args.n_head || t >= args.n_tok) {
        return;
    }
    const uint32_t hcount = min(args.hg, args.n_head - hbase);
    const uint32_t nv4    = args.lora / 4u;

    for (uint32_t i = uint32_t(tid); i < HG * NV4_MAX; i += 256u) {
        const uint32_t h = i / NV4_MAX;
        const uint32_t v = i % NV4_MAX;
        if (h < hcount && v < nv4) {
            device const float4 * qrow = (device const float4 *)(qa + uint64_t(hbase + h) * args.qa_nb1 + uint64_t(t) * args.qa_nb2);
            sh_q[i] = qrow[v];
        } else {
            sh_q[i] = float4(0.0f);
        }
    }

    const uint32_t j1  = uint32_t(tid) & 7u;
    const uint32_t r1  = uint32_t(tid) >> 3u;
    const uint32_t v3  = uint32_t(tid) % NV4_MAX;
    const uint32_t par = uint32_t(tid) / NV4_MAX;

    float4 acc[HG];
    float  run_m[HG];
    float  lacc[HG];
    for (uint32_t h = 0; h < HG; ++h) {
        acc[h]   = float4(0.0f);
        run_m[h] = NEG_INF;
        lacc[h]  = 0.0f;
    }

    device const int32_t * ix_row = (device const int32_t *)(ix + uint64_t(t) * args.ix_nb1);

    for (uint32_t s0 = 0; s0 < args.width; s0 += CH) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            sh_any = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t s = uint32_t(tid); s < CH; s += 256u) {
            int32_t c = -1;
            if (s0 + s < args.width) {
                c = ix_row[s0 + s];
            }
            if (c < 0 || uint32_t(c) >= args.n_cells) {
                c = -1;
            } else {
                sh_any = 1u;
            }
            sh_cell[s] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_any == 0u) {
            continue;
        }

        // phase 1: scores
        {
            float   pa[RR][HG];
            int32_t cr[RR];
            for (uint32_t r = 0; r < RR; ++r) {
                cr[r] = sh_cell[r1 * RR + r];
                for (uint32_t h = 0; h < HG; ++h) {
                    pa[r][h] = 0.0f;
                }
            }
            for (uint32_t i = 0; i < NV4_MAX / 8u; ++i) {
                const uint32_t v = i * 8u + j1;
                if (v < nv4) {
                    float4 qv[HG];
                    for (uint32_t h = 0; h < HG; ++h) {
                        qv[h] = sh_q[h * NV4_MAX + v];
                    }
                    for (uint32_t r = 0; r < RR; ++r) {
                        if (cr[r] >= 0) {
                            const float4 rw = dsa_load_ck<IS_F16>(ckv, args.ck_nb1, uint32_t(cr[r]), v);
                            for (uint32_t h = 0; h < HG; ++h) {
                                pa[r][h] += dot(rw, qv[h]);
                            }
                        }
                    }
                }
            }
            for (uint32_t r = 0; r < RR; ++r) {
                for (uint32_t h = 0; h < HG; ++h) {
                    sh_part[((r1 * RR + r) * HG + h) * 8u + j1] = pa[r][h];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t e = uint32_t(tid); e < CH * HG; e += 256u) {
            const uint32_t s = e / HG;
            float sc = NEG_INF;
            if (sh_cell[s] >= 0) {
                float a = 0.0f;
                for (uint32_t j = 0; j < 8u; ++j) {
                    a += sh_part[e * 8u + j];
                }
                sc = a * args.scale;
            }
            sh_sc[e] = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // phase 2: online softmax
        if (tid < HG * 8u) {
            const uint32_t h = uint32_t(tid) / 8u;
            const uint32_t l = uint32_t(tid) % 8u;
            float mx = NEG_INF;
            for (uint32_t s = l; s < CH; s += 8u) {
                mx = max(mx, sh_sc[s * HG + h]);
            }
            sh_red[tid] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < HG) {
            float mx = NEG_INF;
            for (uint32_t l = 0; l < 8u; ++l) {
                mx = max(mx, sh_red[uint32_t(tid) * 8u + l]);
            }
            const float mn = max(run_m[tid], mx);
            sh_mnew[tid]  = mn;
            sh_alpha[tid] = (mn < NEG_LIM) ? 1.0f : exp(run_m[tid] - mn);
            run_m[tid]    = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t e = uint32_t(tid); e < CH * HG; e += 256u) {
            const float sc = sh_sc[e];
            sh_sc[e] = (sc < NEG_LIM) ? 0.0f : exp(sc - sh_mnew[e % HG]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // phase 3: weighted value accumulation
        if (v3 < nv4) {
            for (uint32_t h = 0; h < HG; ++h) {
                acc[h]  *= sh_alpha[h];
                lacc[h] *= sh_alpha[h];
            }
            for (uint32_t sb = 0; sb < CH; sb += 8u) {
                float4  rw[4];
                int32_t cs[4];
                for (uint32_t u = 0; u < 4u; ++u) {
                    cs[u] = sh_cell[sb + par + 2u * u];
                    rw[u] = cs[u] >= 0 ? dsa_load_ck<IS_F16>(ckv, args.ck_nb1, uint32_t(cs[u]), v3) : float4(0.0f);
                }
                for (uint32_t u = 0; u < 4u; ++u) {
                    const uint32_t s = sb + par + 2u * u;
                    for (uint32_t h = 0; h < HG; ++h) {
                        const float p = sh_sc[s * HG + h];
                        acc[h] += p * rw[u];
                        if (v3 == 0u) {
                            lacc[h] += p;
                        }
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (par == 1u && v3 < nv4) {
        for (uint32_t h = 0; h < HG; ++h) {
            sh_q[h * NV4_MAX + v3] = acc[h];
        }
    }
    if (v3 == 0u && par == 1u) {
        for (uint32_t h = 0; h < HG; ++h) {
            sh_part[h] = lacc[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v3 == 0u && par == 0u) {
        for (uint32_t h = 0; h < HG; ++h) {
            sh_red[h] = lacc[h] + sh_part[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (par == 0u && v3 < nv4) {
        for (uint32_t h = 0; h < HG; ++h) {
            if (h < hcount) {
                const float  l = sh_red[h];
                const float4 o = l > 0.0f ? (acc[h] + sh_q[h * NV4_MAX + v3]) / l : float4(0.0f);
                device float4 * drow = (device float4 *)(dst + uint64_t(hbase + h) * args.d_nb1 + uint64_t(t) * args.d_nb2);
                drow[v3] = o;
            }
        }
    }
}

template [[host_name("kernel_dsa_attn_f32")]] kernel void kernel_dsa_attn<false>(
        constant ggml_metal_kargs_dsa_attn &, device const char *, device const char *, device const char *, device char *, uint3, ushort);
template [[host_name("kernel_dsa_attn_f16")]] kernel void kernel_dsa_attn<true>(
        constant ggml_metal_kargs_dsa_attn &, device const char *, device const char *, device const char *, device char *, uint3, ushort);

static inline float dsv4_e4m3_round_metal(float a) {
    if (a == 0.0f) {
        return 0.0f;
    }
    const int e  = int((as_type<uint>(a) >> 23) & 0xffu) - 127;
    const int es = max(e - 3, -9);
    const float inv_step = as_type<float>(uint(127 - es) << 23);
    const float step     = as_type<float>(uint(127 + es) << 23);
    return rint(a * inv_step) * step;
}

static inline float dsv4_e2m1_round_metal(float a) {
    const int code = int(a > 0.25f) + int(a >= 0.75f) + int(a > 1.25f) + int(a >= 1.75f) + int(a > 2.5f) + int(a >= 3.5f) + int(a > 5.0f);
    constexpr float val[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    return val[code];
}

static inline uint dsv4_pow2_ceil_bits_metal(uint bits) {
    const int k = int((bits >> 23) & 0xffu) - 127 + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    return uint(k + 127) << 23;
}

kernel void kernel_dsv4_actq(
        constant ggml_metal_kargs_dsv4_actq & args,
        device const char * src,
        device       uint * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  ntg   [[threadgroups_per_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int64_t nblk = args.ne0 / int64_t(args.block);
    const int64_t id   = (int64_t(tgpig.y) * int64_t(ntg.x) + int64_t(tgpig.x)) * 4 + int64_t(sgitg);
    if (id >= args.nrows * nblk) {
        return;
    }
    const int64_t r  = id / nblk;
    const int64_t b0 = (id % nblk) * int64_t(args.block);
    const int64_t i1 = r % args.ne1;
    const int64_t i2 = (r / args.ne1) % args.ne2;
    const int64_t i3 = r / (args.ne1 * args.ne2);
    device const uint * x = (device const uint *)(src + uint64_t(i1) * args.nb1 + uint64_t(i2) * args.nb2 + uint64_t(i3) * args.nb3) + b0;
    device       uint * y = dst + r * args.ne0 + b0;

    uint amax = 0u;
    for (int j = int(tiisg); j < args.block; j += 32) {
        const uint ab = x[j] & 0x7fffffffu;
        if (ab < 0x7f800000u && ab > amax) {
            amax = ab;
        }
    }
    amax = simd_max(amax);
    amax = max(amax, args.floor_bits);

    const uint  prod = as_type<uint>(as_type<float>(amax) * args.inv_max);
    const uint  sb   = args.pow2 ? dsv4_pow2_ceil_bits_metal(prod) : prod;
    const float s    = as_type<float>(sb);
    const int   k    = int((sb >> 23) & 0xffu) - 127;

    for (int j = int(tiisg); j < args.block; j += 32) {
        const uint xb = x[j];
        const uint ab = xb & 0x7fffffffu;
        if (ab >= 0x7f800000u) {
            y[j] = xb;
            continue;
        }
        float c;
        if (args.pow2) {
            if (ab == 0u) {
                c = 0.0f;
            } else {
                const uint e_bits = ab >> 23;
                const uint m_bits = ab & 0x7fffffu;
                int  exp_a;
                uint sig;
                if (e_bits != 0u) {
                    exp_a = int(e_bits) - 127;
                    sig   = m_bits;
                } else {
                    const int lz = int(clz(m_bits)) - 8;
                    exp_a = -126 - lz;
                    sig   = (m_bits << uint(lz)) & 0x7fffffu;
                }
                const int exp_c = exp_a - k;
                if (exp_c < -12) {
                    c = 0.0f;
                } else if (exp_c >= 9) {
                    c = args.max_val;
                } else {
                    c = as_type<float>((uint(exp_c + 127) << 23) | sig);
                }
            }
        } else {
            c = precise::divide(as_type<float>(ab), s);
        }
        c = min(c, args.max_val);
        const float q = args.fp8 ? dsv4_e4m3_round_metal(c) : dsv4_e2m1_round_metal(c);
        uint qb;
        if (args.pow2) {
            if (q == 0.0f) {
                qb = 0u;
            } else {
                const uint q_bits = as_type<uint>(q);
                const int  eq     = int((q_bits >> 23) & 0xffu) - 127;
                const uint mq     = q_bits & 0x7fffffu;
                const int  te     = eq + k;
                if (te >= 128) {
                    qb = 0x7f800000u;
                } else if (te >= -126) {
                    qb = (uint(te + 127) << 23) | mq;
                } else {
                    const int sh = -126 - te;
                    qb = (sh < 24) ? ((0x800000u | mq) >> uint(sh)) : 0u;
                }
            }
        } else {
            qb = as_type<uint>(q * s);
        }
        y[j] = qb | (xb & 0x80000000u);
    }
}

kernel void kernel_dsv4_moe_wsum(
        constant ggml_metal_kargs_dsv4_moe_wsum & args,
        device const float * x,
        device const float * w,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const int64_t e = int64_t(tgpig.x) * 256 + int64_t(tid);
    const int64_t t = int64_t(tgpig.y);
    if (e >= args.ne || t >= args.n_tok) {
        return;
    }
    device const float * xt = x + t * args.ne * args.n_used;
    device const float * wt = w + t * args.n_used;
    float acc = xt[e] * wt[0];
    for (int64_t i = 1; i < args.n_used; ++i) {
        const float m = xt[i * args.ne + e] * wt[i];
        acc = acc + m;
    }
    dst[t * args.ne + e] = acc;
}

kernel void kernel_dsv4_idx_score(
        constant ggml_metal_kargs_dsv4_idx_score & args,
        device const char    * k,
        device const float   * q,
        device const float   * w,
        device const float   * mask,
        device const int32_t * slots,
        device       float   * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    constexpr int TK = 64;
    constexpr int TH = 64;
    constexpr int DC = 16;

    threadgroup float ks[DC][TK];
    threadgroup float qs[DC][TH];
    threadgroup float ws[TH];
    threadgroup float red[16][TK];

    const int64_t t  = int64_t(tgpig.x);
    const int64_t s0 = int64_t(tgpig.y) * TK;
    const int     tx = int(tid) & 15;
    const int     ty = int(tid) >> 4;

    device const char * kb = k;
    if (args.has_slots != 0) {
        kb += uint64_t(slots[t / args.Tq]) * args.knb2;
    }
    device const float * qt = q + t * args.nh * args.dh;
    device const float * wt = w + t * args.nh;

    float total = 0.0f;
    for (int64_t h0 = 0; h0 < args.nh; h0 += TH) {
        float acc[4][4] = { { 0.0f } };
        for (int64_t d0 = 0; d0 < args.dh; d0 += DC) {
            for (int e = int(tid); e < TK * DC; e += 256) {
                const int     r = e / DC;
                const int     d = e % DC;
                const int64_t s = s0 + r;
                const int64_t h = h0 + r;
                ks[d][r] = (s < args.n_vis && d0 + d < args.dh) ? ((device const float *)(kb + uint64_t(s) * args.knb1))[d0 + d] : 0.0f;
                qs[d][r] = (h < args.nh    && d0 + d < args.dh) ? qt[h * args.dh + d0 + d] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int d = 0; d < DC; ++d) {
                float kv[4], qv[4];
                for (int i = 0; i < 4; ++i) {
                    kv[i] = ks[d][tx + 16 * i];
                    qv[i] = qs[d][ty + 16 * i];
                }
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        acc[i][j] += kv[i] * qv[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < TH) {
            ws[tid] = (h0 + int64_t(tid) < args.nh) ? wt[h0 + int64_t(tid)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < 4; ++i) {
            float part = 0.0f;
            for (int j = 0; j < 4; ++j) {
                part += max(acc[i][j], 0.0f) * ws[ty + 16 * j];
            }
            red[ty][tx + 16 * i] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < TK) {
            float sum = 0.0f;
            for (int g = 0; g < 16; ++g) {
                sum += red[g][tid];
            }
            total += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < TK && s0 + int64_t(tid) < args.n_vis) {
        const int64_t o = t * args.n_vis + s0 + int64_t(tid);
        dst[o] = total + mask[o];
    }
}

static inline uint64_t dsv4_topk_key_metal(uint32_t f, int64_t i, int idx_bits) {
    if (f == 0x80000000u) {
        f = 0u;
    }
    const uint32_t asc = (f & 0x80000000u) ? ~f : (f | 0x80000000u);
    return (uint64_t(~asc) << uint(idx_bits)) | uint64_t(i);
}

kernel void kernel_dsv4_topk(
        constant ggml_metal_kargs_dsv4_topk & args,
        device const char    * src,
        device       int32_t * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    constexpr int TOPK_MAX = 2048;
    if (args.k <= 0 || args.k > TOPK_MAX) {
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint64_t    sel[TOPK_MAX];
    threadgroup uint64_t    prefix_sh;
    threadgroup uint        rem_sh;
    threadgroup atomic_uint cnt;

    const int64_t r = int64_t(tgpig.x);
    device const uint32_t * x = (device const uint32_t *)(src + uint64_t(r) * args.nb1);

    const int total_bits = 32 + args.idx_bits;
    uint64_t prefix = 0ull, pmask = 0ull;
    if (tid == 0) {
        rem_sh = uint(args.k);
    }
    for (int shift = ((total_bits + 7) / 8) * 8 - 8; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int64_t i = int64_t(tid); i < args.n; i += 256) {
            const uint64_t key = dsv4_topk_key_metal(x[i], i, args.idx_bits);
            if ((key & pmask) == prefix) {
                atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 0xffu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            const uint rem = rem_sh;
            uint cum = 0u;
            int d = 0;
            for (; d < 255; ++d) {
                const uint h = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (cum + h >= rem) {
                    break;
                }
                cum += h;
            }
            rem_sh    = rem - cum;
            prefix_sh = prefix | (uint64_t(d) << uint(shift));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = prefix_sh;
        pmask |= 0xffull << uint(shift);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint64_t kth = prefix;

    int P = 1;
    while (P < args.k) {
        P <<= 1;
    }
    if (tid == 0) {
        atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
    }
    for (int i = int(tid); i < P; i += 256) {
        sel[i] = ~0ull;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int64_t i = int64_t(tid); i < args.n; i += 256) {
        const uint64_t key = dsv4_topk_key_metal(x[i], i, args.idx_bits);
        if (key <= kth) {
            const uint pos = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
            sel[pos] = key;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int size = 2; size <= P; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = int(tid); i < P; i += 256) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool asc = (i & size) == 0;
                    const uint64_t a = sel[i], b = sel[j];
                    if ((a > b) == asc) {
                        sel[i] = b;
                        sel[j] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint64_t imask = (1ull << uint(args.idx_bits)) - 1ull;
    for (int i = int(tid); i < args.k; i += 256) {
        dst[r * int64_t(args.k) + int64_t(i)] = int32_t(sel[i] & imask);
    }
}

// Fused SCALE(s0) + UNARY(SILU|SIGMOID) + optional SCALE(s1)
kernel void kernel_scale_unary_f32(
        constant ggml_metal_kargs_scale_unary & args,
        device const float * src,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid);
    if (i >= args.n) {
        return;
    }
    const float v   = src[i] * args.s0;
    const float sig = 1.0f / (1.0f + exp(-v));
    dst[i] = args.s1 * (args.kind == 0 ? (v * sig) : sig);
}

// Exact IEEE FP32 matrix-matrix multiply using hardware simdgroup_float8x8 (NR0=64, NR1=32, NK=16).
// Zero FP16 truncation — used for qwen4exp exact/GGML_PREC_F32 F32xF32 GDN chunked GEMMs.
kernel void kernel_mul_mm_f32_exact(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;
    constexpr int NK  = 16;

    threadgroup float * sa = (threadgroup float *)(shmem);
    threadgroup float * sb = (threadgroup float *)(shmem + NR0 * NK * sizeof(float));

    const int im  = int(tgpig.z);
    const int r0  = int(tgpig.y) * NR0;
    const int r1  = int(tgpig.x) * NR1;
    const int i12 = im % args.ne12;
    const int i13 = im / args.ne12;

    const uint64_t off0 = uint64_t(i12 / args.r2) * args.nb02 + uint64_t(i13 / args.r3) * args.nb03;
    const uint64_t off1 = uint64_t(i12) * args.nb12 + uint64_t(i13) * args.nb13;

    simdgroup_float8x8 ma[4];
    simdgroup_float8x8 mb[2];
    simdgroup_float8x8 mc[8];
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    // 128 threads load sa[NK][NR0] (1024 floats = 8/thread) and sb[NR1][NK] (512 floats = 4/thread)
    const int a_row = int(tiitg) >> 1;        // 0..63
    const int a_k0  = (int(tiitg) & 1) << 3;  // 0 or 8
    const int b_row = int(tiitg) >> 2;        // 0..31
    const int b_k0  = (int(tiitg) & 3) << 2;  // 0, 4, 8, 12

    const int gr0 = r0 + a_row;
    const int gr1 = r1 + b_row;
    device const float * a_ptr = (gr0 < args.ne0) ? (device const float *)(src0 + off0 + uint64_t(gr0) * args.nb01) : nullptr;
    device const float * b_ptr = (gr1 < args.ne1) ? (device const float *)(src1 + off1 + uint64_t(gr1) * args.nb11) : nullptr;

    for (int k0 = 0; k0 < args.ne00; k0 += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (int j = 0; j < 8; ++j) {
            const int gk = k0 + a_k0 + j;
            sa[(a_k0 + j) * NR0 + a_row] = (a_ptr != nullptr && gk < args.ne00) ? a_ptr[gk] : 0.0f;
        }
        FOR_UNROLL (int j = 0; j < 4; ++j) {
            const int gk = k0 + b_k0 + j;
            sb[b_row * NK + b_k0 + j] = (b_ptr != nullptr && gk < args.ne00) ? b_ptr[gk] : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sg_r0 = 32 * int(sgitg & 1);
        const int sg_r1 = 16 * int(sgitg >> 1);
        FOR_UNROLL (int ik = 0; ik < NK / 8; ++ik) {
            FOR_UNROLL (int m = 0; m < 4; ++m) {
                simdgroup_load(ma[m], sa + (ik * 8) * NR0 + sg_r0 + m * 8, NR0, 0, false);
            }
            FOR_UNROLL (int n = 0; n < 2; ++n) {
                simdgroup_load(mb[n], sb + (sg_r1 + n * 8) * NK + ik * 8, NK, 0, false);
            }
            FOR_UNROLL (int i = 0; i < 8; ++i) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
        }
    }

    device float * dst_base = (device float *) dst + uint64_t(im) * uint64_t(args.ne1) * uint64_t(args.ne0);
    if (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1) {
        device float * C = dst_base + (r0 + 32 * int(sgitg & 1)) + uint64_t(r1 + 16 * int(sgitg >> 1)) * uint64_t(args.ne0);
        FOR_UNROLL (int i = 0; i < 8; ++i) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + uint64_t(8 * (i / 4)) * uint64_t(args.ne0), args.ne0, 0, false);
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float * sc = (threadgroup float *)(shmem);
        threadgroup float * ts = sc + 32 * int(sgitg & 1) + 16 * int(sgitg >> 1) * NR0;
        FOR_UNROLL (int i = 0; i < 8; ++i) {
            simdgroup_store(mc[i], ts + 8 * (i % 4) + 8 * (i / 4) * NR0, NR0, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int nr0 = min(NR0, args.ne0 - r0);
        const int nr1 = min(NR1, args.ne1 - r1);
        for (int idx = int(tiitg); idx < nr0 * nr1; idx += 128) {
            const int c0 = idx % nr0;
            const int c1 = idx / nr0;
            dst_base[uint64_t(r1 + c1) * uint64_t(args.ne0) + (r0 + c0)] = sc[c1 * NR0 + c0];
        }
    }
}

// Fused Qwen4Exp gated residual write (6 ops):
// dst[e, c, t] = R[e, c, t] + (s2 * sigmoid(s1 * inject[c, t])) * y[e, t]
kernel void kernel_q4x_hc_combine_f32(
        constant ggml_metal_kargs_q4x_hc_combine & args,
        device const float * R,
        device const float * y,
        device const float * inject,
        device       float * dst,
        uint3 gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid.x);
    const int64_t c = int64_t(gid.y);
    const int64_t t = int64_t(gid.z);
    if (i >= args.ne0 || c >= args.hc || t >= args.nt) {
        return;
    }
    const int64_t ct  = t * args.hc + c;
    const float   w   = args.s2_scale / (1.0f + exp(-(inject[ct] * args.s1_scale)));
    const int64_t idx = ct * args.ne0 + i;
    dst[idx] = fma(w, y[t * args.ne0 + i], R[idx]);
}

// Fused ZAYA affine residual blend (4 or 5 ops):
// dst[i, t] = ((has_hb ? h[i,t] + hb[i] : h[i,t]) * hs[i]) + ((r[i,t] + rb[i]) * rs[i])
kernel void kernel_affine_res_blend_f32(
        constant ggml_metal_kargs_affine_res_blend & args,
        device const float * h,
        device const float * hb,
        device const float * hs,
        device const float * r,
        device const float * rb,
        device const float * rs,
        device       float * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid.x);
    const int64_t t = int64_t(gid.y);
    if (i >= args.ne0 || t >= args.n_tok) {
        return;
    }
    const int64_t idx = t * args.ne0 + i;
    float hv = h[idx];
    if (args.has_hb != 0) {
        hv += hb[args.hb_bcast != 0 ? 0 : i];
    }
    const float hsv = hs[args.hs_bcast != 0 ? 0 : i];
    const float rv  = r[idx] + rb[args.rb_bcast != 0 ? 0 : i];
    const float rsv = rs[args.rs_bcast != 0 ? 0 : i];
    dst[idx] = fma(hv, hsv, rv * rsv);
}

// Fused REPEAT(y [ne0, 1, nt] -> [ne0, hc, nt]) + MUL(b, w [1, hc, nt]) + ADD(R [ne0, hc, nt], prod)
kernel void kernel_repeat_mul_add_f32(
        constant ggml_metal_kargs_hc_fused & args,
        device const float * y,
        device const float * w,
        device const float * R,
        device       float * dst,
        uint3 gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid.x);
    const int64_t c = int64_t(gid.y);
    const int64_t t = int64_t(gid.z);
    if (i >= args.ne0 || c >= args.hc || t >= args.nt) {
        return;
    }
    const int64_t idx = (t * args.hc + c) * args.ne0 + i;
    dst[idx] = fma(y[t * args.ne0 + i], w[t * args.hc + c], R[idx]);
}

// Fused SIGMOID(g [ne0*hc, nt]) + MUL(xn [ne0*hc, nt], gate) + DSV4_MOE_WSUM(gated, w [1, hc, nt])
kernel void kernel_sigmoid_mul_wsum_f32(
        constant ggml_metal_kargs_hc_fused & args,
        device const float * g,
        device const float * xn,
        device const float * w,
        device       float * dst,
        uint3 gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid.x);
    const int64_t t = int64_t(gid.y);
    if (i >= args.ne0 || t >= args.nt) {
        return;
    }
    float acc = 0.0f;
    for (int64_t c = 0; c < args.hc; ++c) {
        const int64_t off = (t * args.hc + c) * args.ne0 + i;
        const float gate  = 1.0f / (1.0f + exp(-g[off]));
        acc = fma(xn[off] * gate, w[t * args.hc + c], acc);
    }
    dst[t * args.ne0 + i] = acc;
}

// Fused MoE router: SOFT_MAX + ARGSORT(DESC) + GET_ROWS(top-k) + SUM_ROWS + CLAMP + DIV
// Grid: (n_tok, 1, 1), Threadgroup: (256, 1, 1). Supports any n_exp <= 512, k <= 32.
kernel void kernel_topk_moe_newt_f32(
        constant ggml_metal_kargs_topk_moe_newt & args,
        device const char * logits_buf,
        device       char * ids_buf,
        device       char * w_buf,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int t = int(tgpig);
    if (t >= args.n_tok) {
        return;
    }
    const int n_exp = args.n_exp;
    const int k     = args.k;

    device const float * logits = (device const float *)(logits_buf + uint64_t(t) * args.logits_nb1);
    device     int32_t * ids_o  = (device     int32_t *)(ids_buf    + uint64_t(t) * args.ids_nb1);
    device       float * w_o    = (device       float *)(w_buf      + uint64_t(t) * args.w_nb1);

    threadgroup float   sh_p[512];
    threadgroup float   sh_sg[8];
    threadgroup int32_t sh_sgi[8];
    threadgroup int32_t sh_sel_id[32];
    threadgroup float   sh_sel_w[32];
    threadgroup float   sh_wsum;

    // 1. Softmax max
    float vmax = -INFINITY;
    for (int i = int(tid); i < n_exp; i += 256) {
        vmax = max(vmax, logits[i]);
    }
    vmax = simd_max(vmax);
    if (tiisg == 0) {
        sh_sg[sgitg] = vmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float m = (tiisg < 8) ? sh_sg[tiisg] : -INFINITY;
        m = simd_max(m);
        if (tiisg == 0) {
            sh_sg[0] = m;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = sh_sg[0];

    // 2. Exp + sum
    float vsum = 0.0f;
    for (int i = int(tid); i < n_exp; i += 256) {
        const float e = exp(logits[i] - gmax);
        sh_p[i] = e;
        vsum += e;
    }
    vsum = simd_sum(vsum);
    if (tiisg == 0) {
        sh_sg[sgitg] = vsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float s = (tiisg < 8) ? sh_sg[tiisg] : 0.0f;
        s = simd_sum(s);
        if (tiisg == 0) {
            sh_sg[0] = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = sh_sg[0];
    for (int i = int(tid); i < n_exp; i += 256) {
        sh_p[i] *= inv_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Top-k selection (exact descending order, smaller index wins ties)
    if (tid == 0) {
        sh_wsum = 0.0f;
    }
    for (int sel = 0; sel < k; ++sel) {
        float   bv = -INFINITY;
        int32_t bi = n_exp;
        for (int i = int(tid); i < n_exp; i += 256) {
            const float v = sh_p[i];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        FOR_UNROLL (ushort off = 16; off > 0; off >>= 1) {
            const float   ov = simd_shuffle_xor(bv, off);
            const int32_t oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (tiisg == 0) {
            sh_sg[sgitg]  = bv;
            sh_sgi[sgitg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float   best_v = sh_sg[0];
            int32_t best_i = sh_sgi[0];
            for (int g = 1; g < 8; ++g) {
                if (sh_sg[g] > best_v || (sh_sg[g] == best_v && sh_sgi[g] < best_i)) {
                    best_v = sh_sg[g];
                    best_i = sh_sgi[g];
                }
            }
            sh_sel_id[sel] = best_i;
            sh_sel_w[sel]  = best_v;
            sh_wsum       += best_v;
            if (best_i >= 0 && best_i < n_exp) {
                sh_p[best_i] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Write normalized top-k weights and indices
    if (int(tid) < k) {
        const float denom = clamp(sh_wsum, args.clamp_min, args.clamp_max);
        ids_o[tid] = sh_sel_id[tid];
        w_o[tid]   = sh_sel_w[tid] / denom;
    }
}

// Fused GDN gate: dst[i] = softplus(a[i] + b[i % nb]) * c[i % nc]
kernel void kernel_add_softplus_mul_f32(
        constant ggml_metal_kargs_add_softplus_mul & args,
        device const float * a,
        device const float * b,
        device const float * c,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid);
    if (i >= args.n) {
        return;
    }
    const float x  = a[i] + b[i % args.nb];
    const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
    dst[i] = sp * c[i % args.nc];
}

// Fused MoE + gated shared expert add:
// dst[i, t] = moe[i, t] + shexp[i, t] * sigmoid(sgate_raw[t])
kernel void kernel_moe_shexp_add_f32(
        constant ggml_metal_kargs_moe_shexp_add & args,
        device const float * moe,
        device const float * shexp,
        device const float * sgate_raw,
        device       float * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int64_t i = int64_t(gid.x);
    const int64_t t = int64_t(gid.y);
    if (i >= args.ne0 || t >= args.nt) {
        return;
    }
    const float   g   = 1.0f / (1.0f + exp(-sgate_raw[t]));
    const int64_t idx = t * args.ne0 + i;
    dst[idx] = fma(shexp[idx], g, moe[idx]);
}

// Fused Qwen4Exp HC down + scale + SiLU (+ optional inject projection) for BF16/F16/Q8_0 weights.
// Grid: (n_down + n_inj, 1, 1), Threadgroup: (32, 4, 1) (128 threads = 4 simdgroups).
kernel void kernel_q4x_hc_down_silu_inject(
        constant ggml_metal_kargs_q4x_hc_down & args,
        device const char   * w_down,
        device const char   * w_inj,
        device const float4 * xn4,
        device       float  * lo,
        device       float  * inj,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int row = int(tgpig);
    if (row >= args.n_down + args.n_inj) {
        return;
    }
    const bool is_inj = row >= args.n_down;
    const int  ncols4 = args.ncols4;
    const int  nt     = args.nt;
    const int  w_kind = is_inj ? args.inj_kind : args.down_kind;
    const int  r_idx  = is_inj ? (row - args.n_down) : row;

    float sum[8];
    for (int j = 0; j < nt; ++j) {
        sum[j] = 0.0f;
    }

    if (w_kind == 2) {
        const int n_blk = ncols4 / 8;
        device const block_q8_0 * wb = ((device const block_q8_0 *) (is_inj ? w_inj : w_down)) + uint64_t(r_idx) * uint64_t(n_blk);
        for (int b = int(tid); b < n_blk; b += 128) {
            const float d = float(wb[b].d);
            for (int j = 0; j < nt; ++j) {
                float acc = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    const float4 xv = xn4[uint64_t(j) * uint64_t(ncols4) + uint64_t(b * 8 + i)];
                    const int o = i * 4;
                    acc += float(wb[b].qs[o + 0]) * xv.x
                         + float(wb[b].qs[o + 1]) * xv.y
                         + float(wb[b].qs[o + 2]) * xv.z
                         + float(wb[b].qs[o + 3]) * xv.w;
                }
                sum[j] = fma(d, acc, sum[j]);
            }
        }
    } else {
        device const char * w_row = (is_inj ? w_inj : w_down) + uint64_t(r_idx) * uint64_t(ncols4) * 8u;
        for (int col4 = int(tid); col4 < ncols4; col4 += 128) {
            float4 wf;
            if (w_kind == 1) {
                const ushort4 wb = ((device const ushort4 *) w_row)[col4];
                wf = float4(
                    as_type<float>(uint(wb.x) << 16),
                    as_type<float>(uint(wb.y) << 16),
                    as_type<float>(uint(wb.z) << 16),
                    as_type<float>(uint(wb.w) << 16));
            } else {
                wf = float4(((device const half4 *) w_row)[col4]);
            }
            for (int j = 0; j < nt; ++j) {
                const float4 xv = xn4[uint64_t(j) * uint64_t(ncols4) + uint64_t(col4)];
                sum[j] += dot(wf, xv);
            }
        }
    }

    threadgroup float smem[4][8];
    for (int j = 0; j < nt; ++j) {
        const float s = simd_sum(sum[j]);
        if (tiisg == 0) {
            smem[sgitg][j] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && int(tiisg) < nt) {
        const int j = int(tiisg);
        float v = smem[0][j] + smem[1][j] + smem[2][j] + smem[3][j];
        if (is_inj) {
            inj[uint64_t(j) * uint64_t(args.n_inj) + uint64_t(row - args.n_down)] = v;
        } else {
            v *= args.scale;
            lo[uint64_t(j) * uint64_t(args.n_down) + uint64_t(row)] = v / (1.0f + exp(-v));
        }
    }
}

// Fused Qwen4Exp HC up + sigmoid + mul(xn) + DSV4_MOE_WSUM for BF16/F16/Q8_0 weights.
// Grid: (n_embd, 1, 1), Threadgroup: (32, hc, 1) (1 simdgroup per stream c).
kernel void kernel_q4x_hc_up_gate_mean(
        constant ggml_metal_kargs_q4x_hc_up & args,
        device const char   * w_up,
        device const float4 * lo4,
        device const float  * xn,
        device const float  * w_mean,
        device       float  * dst,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int e    = int(tgpig);
    const int c    = int(sgitg);
    const int lane = int(tiisg);
    if (e >= args.n_embd || c >= args.hc) {
        return;
    }

    const int ncols4  = args.ncols4;
    const int nt      = args.nt;
    const int row_idx = c * args.n_embd + e;

    float acc[8];
    for (int j = 0; j < nt; ++j) {
        acc[j] = 0.0f;
    }

    if (args.up_kind == 2) {
        const int n_blk  = ncols4 / 8;
        const int n_q8_8 = n_blk * 4;
        device const block_q8_0 * wb = ((device const block_q8_0 *) w_up) + uint64_t(row_idx) * uint64_t(n_blk);
        for (int q = lane; q < n_q8_8; q += 32) {
            const int b   = q >> 2;
            const int sub = q & 3;
            const float d = float(wb[b].d);
            const int   o = sub * 8;
            for (int j = 0; j < nt; ++j) {
                const float4 y0 = lo4[uint64_t(j) * uint64_t(ncols4) + uint64_t(b * 8 + sub * 2 + 0)];
                const float4 y1 = lo4[uint64_t(j) * uint64_t(ncols4) + uint64_t(b * 8 + sub * 2 + 1)];
                const float part =
                    float(wb[b].qs[o + 0]) * y0.x + float(wb[b].qs[o + 1]) * y0.y +
                    float(wb[b].qs[o + 2]) * y0.z + float(wb[b].qs[o + 3]) * y0.w +
                    float(wb[b].qs[o + 4]) * y1.x + float(wb[b].qs[o + 5]) * y1.y +
                    float(wb[b].qs[o + 6]) * y1.z + float(wb[b].qs[o + 7]) * y1.w;
                acc[j] = fma(d, part, acc[j]);
            }
        }
    } else {
        device const char * w_row = w_up + uint64_t(row_idx) * uint64_t(ncols4) * 8u;
        for (int col4 = lane; col4 < ncols4; col4 += 32) {
            float4 wf;
            if (args.up_kind == 1) {
                const ushort4 wb = ((device const ushort4 *) w_row)[col4];
                wf = float4(
                    as_type<float>(uint(wb.x) << 16),
                    as_type<float>(uint(wb.y) << 16),
                    as_type<float>(uint(wb.z) << 16),
                    as_type<float>(uint(wb.w) << 16));
            } else {
                wf = float4(((device const half4 *) w_row)[col4]);
            }
            for (int j = 0; j < nt; ++j) {
                const float4 yv = lo4[uint64_t(j) * uint64_t(ncols4) + uint64_t(col4)];
                acc[j] += dot(wf, yv);
            }
        }
    }

    threadgroup float smem[8][8];
    for (int j = 0; j < nt; ++j) {
        const float d = simd_sum(acc[j]);
        if (lane == 0) {
            const float g  = 1.0f / (1.0f + exp(-d));
            const float wc = w_mean[uint64_t(j) * uint64_t(args.hc) + uint64_t(c)];
            const float xv = xn[(uint64_t(j) * uint64_t(args.hc) + uint64_t(c)) * uint64_t(args.n_embd) + uint64_t(e)];
            smem[c][j] = wc * (xv * g);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c == 0 && lane < nt) {
        float out = 0.0f;
        for (int s = 0; s < args.hc; ++s) {
            out += smem[s][lane];
        }
        dst[uint64_t(lane) * uint64_t(args.n_embd) + uint64_t(e)] = out;
    }
}

// ------------------------------------------------------------------------------------------------
// Fused ZAYA1.5 Decode Kernels (Metal 4 / Apple Silicon)
//   1. kernel_zaya_norm_qkv_{q8_0,f16}: RMSNorm + 4x Q/K/V_cur/V_del matvec in 1 kernel
//   2. kernel_zaya_wo_res_{q8_0,f16}:   Wo matvec + 5-op affine residual blend in 1 kernel
//   3. kernel_zaya_router_mlp_topk1_d{128,256,512}: 22-op Router MLP + Softmax + BalBias + TopK1 + Skip-Mask
//   4. kernel_zaya_cca_qk_norm_hd{64,128}: Fused Q/K residual avg + Conv add + RMSNorm + qk_temp
// ------------------------------------------------------------------------------------------------

template <bool IS_F16>
kernel void kernel_zaya_norm_qkv(
        constant ggml_metal_kargs_zaya_norm_qkv & args,
        device const float * x,
        device const float * norm_w,
        device const char  * wq,
        device const char  * wk,
        device const char  * wv_cur,
        device const char  * wv_del,
        device       float * out_q,
        device       float * out_k,
        device       float * out_vc,
        device       float * out_vd,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 256;
    constexpr int N_SG          = 8;

    threadgroup float4 s_x4[1024]; // 16 KiB, 16-byte aligned (up to d_in = 4096)
    threadgroup float  s_red[N_SG];
    threadgroup float * s_x = (threadgroup float *) s_x4;

    const int tok     = int(tgpig.y);
    const int r       = int(tgpig.x) * N_SG + int(sgitg);
    const int total_r = args.n_q + args.n_k + args.n_vc + args.n_vd;
    const int d4      = args.d_in >> 2;

    device const float4 * x4  = (device const float4 *)(x + uint64_t(tok) * uint64_t(args.d_in));
    device const float4 * nw4 = (device const float4 *) norm_w;

    float ss = 0.0f;
    for (int k = int(tiitg); k < d4; k += BLOCK_THREADS) {
        const float4 xv = x4[k];
        ss = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, fma(xv.w, xv.w, ss))));
    }
    ss = simd_sum(ss);
    if (tiisg == 0) {
        s_red[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float sum = (int(tiisg) < N_SG) ? s_red[tiisg] : 0.0f;
        sum = simd_sum(sum);
        if (tiisg == 0) {
            s_red[0] = rsqrt(sum / float(args.d_in) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_red[0];

    for (int k = int(tiitg); k < d4; k += BLOCK_THREADS) {
        s_x4[k] = x4[k] * inv_rms * nw4[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r >= total_r) {
        return;
    }

    device const char * w_ptr = nullptr;
    device       float * dst_p = nullptr;
    if (r < args.n_q) {
        w_ptr = wq + uint64_t(r) * args.wq_nb1;
        dst_p = out_q + uint64_t(tok) * uint64_t(args.n_q) + uint64_t(r);
    } else if (r < args.n_q + args.n_k) {
        const int lr = r - args.n_q;
        w_ptr = wk + uint64_t(lr) * args.wk_nb1;
        dst_p = out_k + uint64_t(tok) * uint64_t(args.n_k) + uint64_t(lr);
    } else if (r < args.n_q + args.n_k + args.n_vc) {
        const int lr = r - args.n_q - args.n_k;
        w_ptr = wv_cur + uint64_t(lr) * args.wvc_nb1;
        dst_p = out_vc + uint64_t(tok) * uint64_t(args.n_vc) + uint64_t(lr);
    } else {
        const int lr = r - args.n_q - args.n_k - args.n_vc;
        w_ptr = wv_del + uint64_t(lr) * args.wvd_nb1;
        dst_p = out_vd + uint64_t(tok) * uint64_t(args.n_vd) + uint64_t(lr);
    }

    float acc = 0.0f;
    if constexpr (IS_F16) {
        device const half4 * w4 = (device const half4 *) w_ptr;
        for (int k = int(tiisg); k < d4; k += 32) {
            const float4 wv = float4(w4[k]);
            const float4 xv = s_x4[k];
            acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
        }
    } else {
        device const block_q8_0 * w_row = (device const block_q8_0 *) w_ptr;
        const int n_blk  = args.d_in / QK8_0;
        const int b_lane = int(tiisg) >> 2;
        const int sub    = int(tiisg) & 3;
        const int q0     = sub * 8;
        for (int b = b_lane; b < n_blk; b += 8) {
            device const block_q8_0 * blk = w_row + b;
            threadgroup const float4 * sx = (threadgroup const float4 *)(s_x + b * 32 + q0);
            const float4 x0 = sx[0];
            const float4 x1 = sx[1];
            device const int8_t * qs = blk->qs + q0;
            float s = fma(float(qs[0]), x0.x, fma(float(qs[1]), x0.y, fma(float(qs[2]), x0.z, float(qs[3]) * x0.w)));
            s = fma(float(qs[4]), x1.x, fma(float(qs[5]), x1.y, fma(float(qs[6]), x1.z, fma(float(qs[7]), x1.w, s))));
            acc = fma(float(blk->d), s, acc);
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0) {
        *dst_p = acc;
    }
}

typedef decltype(kernel_zaya_norm_qkv<false>) kernel_zaya_norm_qkv_t;
template [[host_name("kernel_zaya_norm_qkv_q8_0")]] kernel kernel_zaya_norm_qkv_t kernel_zaya_norm_qkv<false>;
template [[host_name("kernel_zaya_norm_qkv_f16")]]  kernel kernel_zaya_norm_qkv_t kernel_zaya_norm_qkv<true>;

template <bool IS_F16>
kernel void kernel_zaya_wo_res(
        constant ggml_metal_kargs_zaya_wo_res & args,
        device const char  * wo,
        device const float * x,
        device const float * hb,
        device const float * hs,
        device const float * res,
        device const float * rb,
        device const float * rs,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int N_SG          = 4;

    threadgroup float4 s_x4[1024]; // 16 KiB, 16-byte aligned (up to d_in = 4096)
    threadgroup float * s_x = (threadgroup float *) s_x4;

    const int tok = int(tgpig.y);
    const int r0  = (int(tgpig.x) * N_SG + int(sgitg)) * 2;
    const int d4  = args.d_in >> 2;

    device const float4 * x4 = (device const float4 *)(x + uint64_t(tok) * uint64_t(args.d_in));
    for (int k = int(tiitg); k < d4; k += BLOCK_THREADS) {
        s_x4[k] = x4[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r0 >= args.d_out) {
        return;
    }

    const bool has1 = (r0 + 1 < args.d_out);
    device const char * w0_ptr = wo + uint64_t(r0) * args.wo_nb1;
    device const char * w1_ptr = has1 ? (wo + uint64_t(r0 + 1) * args.wo_nb1) : w0_ptr;

    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (IS_F16) {
        device const half4 * w0 = (device const half4 *) w0_ptr;
        device const half4 * w1 = (device const half4 *) w1_ptr;
        for (int k = int(tiisg); k < d4; k += 32) {
            const float4 xv  = s_x4[k];
            const float4 wv0 = float4(w0[k]);
            acc0 = fma(wv0.x, xv.x, fma(wv0.y, xv.y, fma(wv0.z, xv.z, fma(wv0.w, xv.w, acc0))));
            if (has1) {
                const float4 wv1 = float4(w1[k]);
                acc1 = fma(wv1.x, xv.x, fma(wv1.y, xv.y, fma(wv1.z, xv.z, fma(wv1.w, xv.w, acc1))));
            }
        }
    } else {
        device const block_q8_0 * w0 = (device const block_q8_0 *) w0_ptr;
        device const block_q8_0 * w1 = (device const block_q8_0 *) w1_ptr;
        const int n_blk  = args.d_in / QK8_0;
        const int b_lane = int(tiisg) >> 2;
        const int sub    = int(tiisg) & 3;
        const int q0     = sub * 8;
        for (int b = b_lane; b < n_blk; b += 8) {
            threadgroup const float4 * sx = (threadgroup const float4 *)(s_x + b * 32 + q0);
            const float4 x0 = sx[0];
            const float4 x1 = sx[1];
            device const block_q8_0 * b0 = w0 + b;
            device const int8_t * q_0 = b0->qs + q0;
            float s0 = fma(float(q_0[0]), x0.x, fma(float(q_0[1]), x0.y, fma(float(q_0[2]), x0.z, float(q_0[3]) * x0.w)));
            s0 = fma(float(q_0[4]), x1.x, fma(float(q_0[5]), x1.y, fma(float(q_0[6]), x1.z, fma(float(q_0[7]), x1.w, s0))));
            acc0 = fma(float(b0->d), s0, acc0);
            if (has1) {
                device const block_q8_0 * b1 = w1 + b;
                device const int8_t * q_1 = b1->qs + q0;
                float s1 = fma(float(q_1[0]), x0.x, fma(float(q_1[1]), x0.y, fma(float(q_1[2]), x0.z, float(q_1[3]) * x0.w)));
                s1 = fma(float(q_1[4]), x1.x, fma(float(q_1[5]), x1.y, fma(float(q_1[6]), x1.z, fma(float(q_1[7]), x1.w, s1))));
                acc1 = fma(float(b1->d), s1, acc1);
            }
        }
    }
    acc0 = simd_sum(acc0);
    if (has1) {
        acc1 = simd_sum(acc1);
    }
    if (tiisg == 0) {
        const uint64_t idx0 = uint64_t(tok) * uint64_t(args.d_out) + uint64_t(r0);
        const float hb0 = (args.has_hb != 0) ? (args.hb_vec != 0 ? hb[r0] : hb[0]) : 0.0f;
        const float hs0 = (args.hs_vec != 0) ? hs[r0] : hs[0];
        const float rb0 = (args.rb_vec != 0) ? rb[r0] : rb[0];
        const float rs0 = (args.rs_vec != 0) ? rs[r0] : rs[0];
        dst[idx0] = fma(acc0 + hb0, hs0, (res[idx0] + rb0) * rs0);
        if (has1) {
            const int r1 = r0 + 1;
            const uint64_t idx1 = idx0 + 1;
            const float hb1 = (args.has_hb != 0) ? (args.hb_vec != 0 ? hb[r1] : hb[0]) : 0.0f;
            const float hs1 = (args.hs_vec != 0) ? hs[r1] : hs[0];
            const float rb1 = (args.rb_vec != 0) ? rb[r1] : rb[0];
            const float rs1 = (args.rs_vec != 0) ? rs[r1] : rs[0];
            dst[idx1] = fma(acc1 + hb1, hs1, (res[idx1] + rb1) * rs1);
        }
    }
}

typedef decltype(kernel_zaya_wo_res<false>) kernel_zaya_wo_res_t;
template [[host_name("kernel_zaya_wo_res_q8_0")]] kernel kernel_zaya_wo_res_t kernel_zaya_wo_res<false>;
template [[host_name("kernel_zaya_wo_res_f16")]]  kernel kernel_zaya_wo_res_t kernel_zaya_wo_res<true>;

template <int D, int BLOCK_THREADS>
static inline void zaya_router_linear_gelu(
        threadgroup const float4 * s_in4,
        device      const float  * w,
        device      const float  * b,
        threadgroup       float  * s_out,
        int                        tid) {
    constexpr int SUB_WARP = 8;
    constexpr int N_SUB    = BLOCK_THREADS / SUB_WARP;
    constexpr int D4       = D >> 2;
    constexpr int K_ITERS  = D4 / SUB_WARP;
    const int sub_id   = tid / SUB_WARP;
    const int sub_lane = tid & (SUB_WARP - 1);

    float4 h_reg[K_ITERS];
    FOR_UNROLL (int ki = 0; ki < K_ITERS; ++ki) {
        h_reg[ki] = s_in4[ki * SUB_WARP + sub_lane];
    }

    for (int r = sub_id; r < D; r += N_SUB) {
        device const float4 * wr = (device const float4 *)(w + uint64_t(r) * uint64_t(D));
        float acc = 0.0f;
        FOR_UNROLL (int ki = 0; ki < K_ITERS; ++ki) {
            const float4 wv = wr[ki * SUB_WARP + sub_lane];
            const float4 hv = h_reg[ki];
            acc = fma(wv.x, hv.x, fma(wv.y, hv.y, fma(wv.z, hv.z, fma(wv.w, hv.w, acc))));
        }
        acc += simd_shuffle_xor(acc, ushort(4));
        acc += simd_shuffle_xor(acc, ushort(2));
        acc += simd_shuffle_xor(acc, ushort(1));
        if (sub_lane == 0) {
            s_out[r] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < D) {
        const float v = s_out[tid] + b[tid];
        s_out[tid] = 0.5f * v * (1.0f + erf_approx<float>(v * SQRT_2_INV));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <int D, int BLOCK_THREADS>
kernel void kernel_zaya_router_mlp_topk1(
        constant ggml_metal_kargs_zaya_router_mlp_topk1 & args,
        device const float   * x,
        device const float   * norm_w,
        device const float   * fc1,
        device const float   * fc1_b,
        device const float   * fc2,
        device const float   * fc2_b,
        device const float   * out_w,
        device const float   * bal_bias,
        device       float   * out_weights,
        device       int32_t * out_safe_idx,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int N_SG     = BLOCK_THREADS / 32;
    constexpr int SUB_WARP = 8;
    constexpr int N_SUB    = BLOCK_THREADS / SUB_WARP;
    constexpr int D4       = D >> 2;
    constexpr int K_ITERS  = D4 / SUB_WARP;

    threadgroup float4 s_h4[D4];
    threadgroup float4 s_tmp4[D4];
    threadgroup float  s_red[N_SG];
    threadgroup float * s_h   = (threadgroup float *) s_h4;
    threadgroup float * s_tmp = (threadgroup float *) s_tmp4;

    const int tid = int(tiitg);
    const int tok = int(tgpig);

    // 1. RMSNorm + norm_w
    const float xv = (tid < D) ? x[uint64_t(tok) * uint64_t(D) + uint64_t(tid)] : 0.0f;
    float ss = simd_sum(xv * xv);
    if (tiisg == 0) {
        s_red[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float t = (int(tiisg) < N_SG) ? s_red[tiisg] : 0.0f;
        t = simd_sum(t);
        if (tiisg == 0) {
            s_red[0] = rsqrt(t / float(D) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < D) {
        s_h[tid] = xv * s_red[0] * norm_w[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. fc1 + bias + gelu_erf
    zaya_router_linear_gelu<D, BLOCK_THREADS>(s_h4, fc1, fc1_b, s_tmp, tid);

    // 3. fc2 + bias + gelu_erf
    zaya_router_linear_gelu<D, BLOCK_THREADS>(s_tmp4, fc2, fc2_b, s_h, tid);

    // 4. out_w projection -> s_tmp[0..n_out-1]
    {
        const int sub_id   = tid / SUB_WARP;
        const int sub_lane = tid & (SUB_WARP - 1);
        for (int r = sub_id; r < args.n_out; r += N_SUB) {
            device const float4 * wo = (device const float4 *)(out_w + uint64_t(r) * uint64_t(D));
            float acc = 0.0f;
            FOR_UNROLL (int ki = 0; ki < K_ITERS; ++ki) {
                const float4 wv = wo[ki * SUB_WARP + sub_lane];
                const float4 hv = s_h4[ki * SUB_WARP + sub_lane];
                acc = fma(wv.x, hv.x, fma(wv.y, hv.y, fma(wv.z, hv.z, fma(wv.w, hv.w, acc))));
            }
            acc += simd_shuffle_xor(acc, ushort(4));
            acc += simd_shuffle_xor(acc, ushort(2));
            acc += simd_shuffle_xor(acc, ushort(1));
            if (sub_lane == 0) {
                s_tmp[r] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Simdgroup-0 Softmax + BalBias + TopK(k=1) + Trailing Skip-Expert Mask
    if (sgitg == 0) {
        const int lane   = int(tiisg);
        const float logit = (lane < args.n_out) ? s_tmp[lane] : -INFINITY;
        const float max_l = simd_max(logit);
        const float ex    = (lane < args.n_out) ? exp(logit - max_l) : 0.0f;
        const float sum   = simd_sum(ex);
        const float prob  = (lane < args.n_out) ? (ex / sum) : 0.0f;

        float best_v = (lane < args.n_out) ? (prob + bal_bias[lane]) : -INFINITY;
        int   best_i = lane;
        FOR_UNROLL (ushort mask = 16; mask > 0; mask >>= 1) {
            const float ov = simd_shuffle_xor(best_v, mask);
            const int   oi = simd_shuffle_xor(best_i, mask);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        const float win_prob = simd_shuffle(prob, ushort(best_i));
        if (lane == 0) {
            const int32_t n_exp   = args.n_out - 1;
            const bool    is_skip = (best_i >= n_exp);
            out_weights[tok]      = is_skip ? 0.0f : win_prob;
            out_safe_idx[tok]     = is_skip ? (n_exp - 1) : int32_t(best_i);
        }
    }
}

typedef decltype(kernel_zaya_router_mlp_topk1<128, 256>) kernel_zaya_router_mlp_topk1_t;
template [[host_name("kernel_zaya_router_mlp_topk1_d128")]] kernel kernel_zaya_router_mlp_topk1_t kernel_zaya_router_mlp_topk1<128, 256>;
template [[host_name("kernel_zaya_router_mlp_topk1_d256")]] kernel kernel_zaya_router_mlp_topk1_t kernel_zaya_router_mlp_topk1<256, 512>;
template [[host_name("kernel_zaya_router_mlp_topk1_d512")]] kernel kernel_zaya_router_mlp_topk1_t kernel_zaya_router_mlp_topk1<512, 512>;

template <int HD>
kernel void kernel_zaya_cca_qk_norm(
        constant ggml_metal_kargs_zaya_cca_qk_norm & args,
        device const float * q_proj,
        device const float * k_proj,
        device const float * h_grp,
        device const float * qk_temp,
        device       float * out_q,
        device       float * out_k,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int N_SG = HD / 32;
    threadgroup float s_red[N_SG];

    const int d   = int(tiitg);
    const int kv  = int(tgpig.x);
    const int tok = int(tgpig.y);

    const uint64_t n_embd_q = uint64_t(args.n_head_q)  * uint64_t(HD);
    const uint64_t n_embd_k = uint64_t(args.n_head_kv) * uint64_t(HD);
    const uint64_t conv_ch  = n_embd_q + n_embd_k;

    const float kp = k_proj[(uint64_t(tok) * uint64_t(args.n_head_kv) + uint64_t(kv)) * uint64_t(HD) + uint64_t(d)];
    device const float * q_tok  = q_proj + uint64_t(tok) * n_embd_q;
    device const float * h_tok  = h_grp  + uint64_t(tok) * conv_ch;
    device       float * oq_tok = out_q  + uint64_t(tok) * n_embd_q;

    float k_res_sum = 0.0f;
    for (int g = 0; g < args.n_kv_grp; ++g) {
        const uint64_t h = uint64_t(kv * args.n_kv_grp + g);
        const float q_res = 0.5f * (q_tok[h * uint64_t(HD) + uint64_t(d)] + kp);
        k_res_sum += q_res;
        const float q_val = q_res + h_tok[h * uint64_t(HD) + uint64_t(d)];

        float ss = simd_sum(q_val * q_val);
        if (tiisg == 0) {
            s_red[sgitg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            float t = (int(tiisg) < N_SG) ? s_red[tiisg] : 0.0f;
            t = simd_sum(t);
            if (tiisg == 0) {
                s_red[0] = rsqrt(t / float(HD) + args.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float q_inv = s_red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        oq_tok[h * uint64_t(HD) + uint64_t(d)] = q_val * q_inv;
    }

    const float k_res = k_res_sum * (1.0f / float(args.n_kv_grp));
    const float k_val = k_res + h_tok[n_embd_q + uint64_t(kv) * uint64_t(HD) + uint64_t(d)];

    float ss = simd_sum(k_val * k_val);
    if (tiisg == 0) {
        s_red[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float t = (int(tiisg) < N_SG) ? s_red[tiisg] : 0.0f;
        t = simd_sum(t);
        if (tiisg == 0) {
            s_red[0] = rsqrt(t / float(HD) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float k_inv = s_red[0];

    out_k[(uint64_t(tok) * uint64_t(args.n_head_kv) + uint64_t(kv)) * uint64_t(HD) + uint64_t(d)] = k_val * k_inv * qk_temp[kv];
}

typedef decltype(kernel_zaya_cca_qk_norm<128>) kernel_zaya_cca_qk_norm_t;
template [[host_name("kernel_zaya_cca_qk_norm_hd128")]] kernel kernel_zaya_cca_qk_norm_t kernel_zaya_cca_qk_norm<128>;
template [[host_name("kernel_zaya_cca_qk_norm_hd64")]]  kernel kernel_zaya_cca_qk_norm_t kernel_zaya_cca_qk_norm<64>;

// Fused ZAYA CCA Depthwise (d_k = 2, F16) + Grouped (g_k = 2, F16) Temporal Conv1d.
// Replaces 10-13 unfused ops (CPY f16->f32, CONT transpose, 2x MUL, 2x ADD, 2x MUL_MAT, 2x ADD) with 1 kernel!
template <int HD>
kernel void kernel_zaya_cca_conv_dw_grp_f16_k2(
        constant ggml_metal_kargs_zaya_cca_conv_dw_grp & args,
        device const float * pad_in,
        device const half2 * w_dw,
        device const float * dw_bias,
        device const char  * w_grp,
        device const float * grp_bias,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    threadgroup float s_h0[HD];
    threadgroup float s_h1[HD];

    const int     o      = int(tiitg);
    const int64_t g      = int64_t(tgpig.x);
    const int64_t ts     = int64_t(tgpig.y);
    const int64_t seq    = ts / int64_t(args.slice_tok);
    const int64_t t      = ts - seq * int64_t(args.slice_tok);
    const int64_t ch     = int64_t(args.n_grp) * HD;
    const int64_t g_off  = g * HD;
    const int64_t ch_idx = g_off + o;

    const float2 dw  = float2(w_dw[ch_idx]);
    const float  dwb = (args.has_dw_bias != 0) ? dw_bias[ch_idx] : 0.0f;
    device const float * p_base = pad_in + (seq * int64_t(args.pad_len) + t) * ch + ch_idx;
    const float p0 = p_base[0];
    const float p1 = p_base[ch];
    const float p2 = p_base[2 * ch];
    s_h0[o] = fma(dw.y, p1, fma(dw.x, p0, dwb));
    s_h1[o] = fma(dw.y, p2, fma(dw.x, p1, dwb));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const char   * w_base = w_grp + uint64_t(g) * args.w_nb2 + uint64_t(o) * args.w_nb1;
    device const half4  * w0     = (device const half4  *) w_base;
    device const half4  * w1     = (device const half4  *)(w_base + args.w_nb3);
    threadgroup const float4 * x0 = (threadgroup const float4 *) s_h0;
    threadgroup const float4 * x1 = (threadgroup const float4 *) s_h1;

    float4 acc = float4(0.0f);
    FOR_UNROLL (int k = 0; k < (HD >> 2); ++k) {
        acc = fma(float4(w0[k]), x0[k], acc);
        acc = fma(float4(w1[k]), x1[k], acc);
    }
    float out_v = (acc.x + acc.y) + (acc.z + acc.w);
    if (args.has_grp_bias != 0) {
        out_v += grp_bias[ch_idx];
    }
    dst[ts * ch + ch_idx] = out_v;
}

typedef decltype(kernel_zaya_cca_conv_dw_grp_f16_k2<128>) kernel_zaya_cca_conv_dw_grp_f16_k2_t;
template [[host_name("kernel_zaya_cca_conv_dw_grp_f16_k2_hd128")]] kernel kernel_zaya_cca_conv_dw_grp_f16_k2_t kernel_zaya_cca_conv_dw_grp_f16_k2<128>;
template [[host_name("kernel_zaya_cca_conv_dw_grp_f16_k2_hd64")]]  kernel kernel_zaya_cca_conv_dw_grp_f16_k2_t kernel_zaya_cca_conv_dw_grp_f16_k2<64>;

// Fused Sigmoid + optional Bias + Top-K + Normalize + Scale MoE Router (Inkling2 / DeepSeek-V3 style).
// Single-simdgroup register-resident (zero threadgroup memory, zero barriers), supports n_exp <= 256, k <= 16.
// Replaces 7-8 separate dispatches (SIGMOID, [ADD], ARGSORT, GET_ROWS, SUM_ROWS, CLAMP, DIV, [SCALE]) with 1 kernel!
kernel void kernel_topk_moe_sigmoid_bias_f32(
        constant ggml_metal_kargs_topk_moe_sigmoid & args,
        device const char  * logits_buf,
        device const float * bias_buf,
        device       char  * ids_buf,
        device       char  * w_buf,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int tok = int(tgpig);
    if (tok >= args.n_tok) {
        return;
    }

    const int lane  = int(tiisg);
    const int n_exp = args.n_exp;
    const int k     = args.k;

    device const float * logits  = (device const float *)(logits_buf + uint64_t(tok) * args.logits_nb1);
    device     int32_t * out_ids = (device     int32_t *)(ids_buf    + uint64_t(tok) * args.ids_nb1);
    device       float * out_w   = (device       float *)(w_buf      + uint64_t(tok) * args.w_nb1);

    float r_prob[8];
    float r_score[8];
    FOR_UNROLL (int e = 0; e < 8; ++e) {
        const int idx = lane + e * 32;
        if (idx < n_exp) {
            const float p = 1.0f / (1.0f + exp(-logits[idx]));
            r_prob[e]  = p;
            r_score[e] = (args.has_bias != 0) ? (p + bias_buf[idx]) : p;
        } else {
            r_prob[e]  = 0.0f;
            r_score[e] = -INFINITY;
        }
    }

    float sel_probs[16];
    float w_sum = 0.0f;
    for (int j = 0; j < k; ++j) {
        float best_v = -INFINITY;
        int   best_i = n_exp;
        FOR_UNROLL (int e = 0; e < 8; ++e) {
            const int idx = lane + e * 32;
            const float v = r_score[e];
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        FOR_UNROLL (ushort mask = 16; mask > 0; mask >>= 1) {
            const float ov = simd_shuffle_xor(best_v, mask);
            const int   oi = simd_shuffle_xor(best_i, mask);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        const int win_lane = best_i & 31;
        const int win_e    = best_i >> 5;
        float my_p = 0.0f;
        if (lane == win_lane) {
            FOR_UNROLL (int e = 0; e < 8; ++e) {
                if (e == win_e) {
                    my_p       = r_prob[e];
                    r_score[e] = -INFINITY;
                }
            }
        }
        const float win_p = simd_shuffle(my_p, ushort(win_lane));
        if (lane == 0) {
            out_ids[j]   = int32_t(best_i);
            sel_probs[j] = win_p;
            w_sum       += win_p;
        }
    }

    if (lane == 0) {
        const float denom = clamp(w_sum, args.clamp_min, args.clamp_max);
        const float inv   = args.w_scale / denom;
        for (int j = 0; j < k; ++j) {
            out_w[j] = sel_probs[j] * inv;
        }
    }
}

// Fused ZAYA Router Down Projection: MUL_MAT(f32[d_in, d_out], x) + ADD(bias) [+ MUL(prev_h, eda_scale) + ADD].
// Replaces 2-4 dispatches with 1 coalesced SRAM-cached F32 matvec + epilogue!
kernel void kernel_zaya_router_down_f32(
        constant ggml_metal_kargs_zaya_router_down & args,
        device const float * w,
        device const float * x,
        device const float * bias,
        device const float * prev_h,
        device const float * eda_scale,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int N_SG          = 4;
    threadgroup float4 s_x4[1024]; // 16 KiB, supports d_in <= 4096

    const int tok = int(tgpig.y);
    const int r   = int(tgpig.x) * N_SG + int(sgitg);
    const int d4  = args.d_in >> 2;

    device const float4 * x4 = (device const float4 *)(x + uint64_t(tok) * uint64_t(args.d_in));
    for (int k = int(tiitg); k < d4; k += BLOCK_THREADS) {
        s_x4[k] = x4[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r >= args.d_out) {
        return;
    }

    device const float4 * wr = (device const float4 *)(w + uint64_t(r) * uint64_t(args.d_in));
    float4 acc4 = float4(0.0f);
    for (int k = int(tiisg); k < d4; k += 32) {
        acc4 = fma(wr[k], s_x4[k], acc4);
    }
    const float acc = simd_sum((acc4.x + acc4.y) + (acc4.z + acc4.w));
    if (tiisg == 0) {
        const uint64_t out_i = uint64_t(tok) * uint64_t(args.d_out) + uint64_t(r);
        float out_v = acc + bias[r];
        if (args.has_eda != 0) {
            const float eda = (args.eda_vec != 0) ? eda_scale[r] : eda_scale[0];
            out_v = fma(prev_h[out_i], eda, out_v);
        }
        dst[out_i] = out_v;
    }
}

// Fused Inkling2 BlockAttentionResidual: [RMS_NORM(last)] + CONCAT(prev, last, 1) + MUL_MAT(q, stacked) + SCALE + SOFT_MAX + DSV4_MOE_WSUM.
// Register-resident float4 implementation: loads q_w and last ONCE into float4 registers (zero 16 KiB s_last shmem),
// fuses all n_prev+1 dot reductions behind ONE single threadgroup_barrier!
// Grid: (n_tok, 1, 1), threadgroup: (256, 1, 1). Supports n_embd <= 4096 (mult of 4), n_prev <= 31.
kernel void kernel_inkling_block_attn_res_f32(
        constant ggml_metal_kargs_inkling_block_attn_res & args,
        device const char  * prev_buf,
        device const char  * last_buf,
        device const float * q_w,
        device       char  * out_buf,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_THREADS = 256;
    constexpr int N_SG          = 8;
    threadgroup float s_red[32][N_SG]; // 1 KiB
    threadgroup float s_scores[32];    // 128 B

    const int tok = int(tgpig);
    if (tok >= args.n_tok) {
        return;
    }
    const int tid    = int(tiitg);
    const int d4     = args.n_embd >> 2;
    const int n_prev = args.n_prev;
    const int n_blk  = n_prev + 1;

    device const float4 * last4 = (device const float4 *)(last_buf + uint64_t(tok) * args.last_nb1);
    device const float4 * qw4   = (device const float4 *) q_w;

    // 1. Load last & q_w ONCE into registers (at most 4 float4s per thread for n_embd <= 4096)
    float4 l_reg[4];
    float4 q_reg[4];
    float ss_part = 0.0f;
    FOR_UNROLL (int k = 0; k < 4; ++k) {
        const int idx = tid + k * BLOCK_THREADS;
        if (idx < d4) {
            const float4 lv = last4[idx];
            l_reg[k] = lv;
            q_reg[k] = qw4[idx];
            if (args.norm_last != 0) {
                ss_part = fma(lv.x, lv.x, fma(lv.y, lv.y, fma(lv.z, lv.z, fma(lv.w, lv.w, ss_part))));
            }
        }
    }

    if (args.norm_last != 0) {
        const float ss = simd_sum(ss_part);
        if (tiisg == 0) { s_red[0][sgitg] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            float t = (int(tiisg) < N_SG) ? s_red[0][tiisg] : 0.0f;
            t = simd_sum(t);
            if (tiisg == 0) { s_scores[0] = rsqrt(t / float(args.n_embd) + args.eps); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rms_inv = s_scores[0];
        FOR_UNROLL (int k = 0; k < 4; ++k) {
            if (tid + k * BLOCK_THREADS < d4) {
                l_reg[k] *= rms_inv;
            }
        }
    }

    // 2. Compute ALL n_blk dot products in registers with ZERO inner barriers
    {
        float dp = 0.0f;
        FOR_UNROLL (int k = 0; k < 4; ++k) {
            if (tid + k * BLOCK_THREADS < d4) {
                const float4 p = q_reg[k] * l_reg[k];
                dp += (p.x + p.y) + (p.z + p.w);
            }
        }
        const float sd = simd_sum(dp);
        if (tiisg == 0) { s_red[n_prev][sgitg] = sd; }
    }

    device const char * prev_tok = prev_buf + uint64_t(tok) * args.prev_nb2;
    for (int b = 0; b < n_prev; ++b) {
        device const float4 * pb4 = (device const float4 *)(prev_tok + uint64_t(b) * args.prev_nb1);
        float dp = 0.0f;
        FOR_UNROLL (int k = 0; k < 4; ++k) {
            const int idx = tid + k * BLOCK_THREADS;
            if (idx < d4) {
                const float4 p = q_reg[k] * pb4[idx];
                dp += (p.x + p.y) + (p.z + p.w);
            }
        }
        const float sd = simd_sum(dp);
        if (tiisg == 0) { s_red[b][sgitg] = sd; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Simdgroup-0 reduces all n_blk scores + softmax in 1 warp
    if (sgitg == 0) {
        const int lane = int(tiisg);
        float sc = -INFINITY;
        if (lane < n_blk) {
            float sum8 = (s_red[lane][0] + s_red[lane][1]) + (s_red[lane][2] + s_red[lane][3])
                       + (s_red[lane][4] + s_red[lane][5]) + (s_red[lane][6] + s_red[lane][7]);
            sc = sum8 * args.scale;
        }
        const float mx = simd_max(sc);
        const float ex = (lane < n_blk) ? exp(sc - mx) : 0.0f;
        const float sm = simd_sum(ex);
        if (lane < n_blk) {
            s_scores[lane] = ex / sm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Vectorized weighted sum -> out
    device float4 * out4 = (device float4 *)(out_buf + uint64_t(tok) * args.out_nb1);
    const float w_last = s_scores[n_prev];
    FOR_UNROLL (int k = 0; k < 4; ++k) {
        const int idx = tid + k * BLOCK_THREADS;
        if (idx < d4) {
            float4 acc = l_reg[k] * w_last;
            for (int b = 0; b < n_prev; ++b) {
                device const float4 * pb4 = (device const float4 *)(prev_tok + uint64_t(b) * args.prev_nb1);
                acc = fma(pb4[idx], s_scores[b], acc);
            }
            out4[idx] = acc;
        }
    }
}

// Fused Inkling2 Static ShortConv step (d_conv = 3, kernel = 4, n_seq_tokens = 1):
// Replaces CONCAT + CPY(state) + SSM_CONV + ADD + [SCALE] (4-5 dispatches -> 1 kernel across 144 calls/token!).
// Alias-safe: reads p0, p1, p2 into registers BEFORE writing updated dst_state = {p1, p2, x0}.
kernel void kernel_inkling_shortconv_step_f32(
        constant ggml_metal_kargs_inkling_shortconv_step & args,
        device const char   * prev_buf,
        device const char   * x_buf,
        device const float4 * w_buf,
        device       char   * dst_st_buf,
        device       char   * out_buf,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const int c = int(tgpig.x) * 128 + int(tiitg);
    const int s = int(tgpig.y);
    if (c >= args.C || s >= args.n_seqs) {
        return;
    }

    device const float * prev_c = (device const float *)(prev_buf   + uint64_t(s) * args.prev_nb2   + uint64_t(c) * args.prev_nb1);
    device       float * dst_c  = (device       float *)(dst_st_buf + uint64_t(s) * args.dst_st_nb2 + uint64_t(c) * args.dst_st_nb1);
    device const float * x_s    = (device const float *)(x_buf      + uint64_t(s) * args.x_nb1);
    device       float * out_s  = (device       float *)(out_buf    + uint64_t(s) * args.out_nb1);

    const float  p0 = prev_c[0];
    const float  p1 = prev_c[1];
    const float  p2 = prev_c[2];
    const float  x0 = x_s[c];
    const float4 w  = w_buf[c];

    dst_c[0] = p1;
    dst_c[1] = p2;
    dst_c[2] = x0;

    float y = fma(w.w, x0, fma(w.z, p2, fma(w.y, p1, w.x * p0))) + x0;
    if (args.has_scale != 0) {
        y *= args.scale;
    }
    out_s[c] = y;
}

// Fused SIGMOID(g) * x (gated attention output on Inkling2 / Qwen4)
kernel void kernel_sigmoid_mul_f32(
        constant ggml_metal_kargs_sigmoid_mul & args,
        device const float * g,
        device const float * x,
        device       float * dst,
        uint tid [[thread_position_in_grid]]) {
    const int i = int(tid);
    if (i < args.ne) {
        dst[i] = x[i] / (1.0f + exp(-g[i]));
    }
}

// Fused ZAYA post-MLP expert weighting + ZayaResidualScaling:
//   dst[t, d] = (h[t, d] * w[t] + hb[d]) * hs[d] + (r[t, d] + rb[d]) * rs[d]
// Replaces MUL(exps, weight) + 5-op ZayaResidualScaling (6 ops -> 1 kernel across 40 layers!).
kernel void kernel_zaya_wmul_res_scale_f32(
        constant ggml_metal_kargs_zaya_wmul_res_scale & args,
        device const float * h,
        device const float * w,
        device const float * hb,
        device const float * hs,
        device const float * r,
        device const float * rb,
        device const float * rs,
        device       float * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int d   = int(gid.x);
    const int tok = int(gid.y);
    if (d >= args.n_embd || tok >= args.n_tok) {
        return;
    }
    const uint64_t idx = uint64_t(tok) * uint64_t(args.n_embd) + uint64_t(d);
    const float hv  = h[idx] * w[tok];
    const float hbv = (args.hb_vec != 0) ? hb[d] : hb[0];
    const float hsv = (args.hs_vec != 0) ? hs[d] : hs[0];
    const float rbv = (args.rb_vec != 0) ? rb[d] : rb[0];
    const float rsv = (args.rs_vec != 0) ? rs[d] : rs[0];
    dst[idx] = fma(hv + hbv, hsv, (r[idx] + rbv) * rsv);
}

// 3D/4D Tucker direct core contraction (F16, F32, Q8_0) with optional u_e and scale.
kernel void kernel_tucker_core_direct(
        constant ggml_metal_kargs_tucker_contract & args,
        device const char * core,
        device const char * z_in,
        device const char * ids,
        device const char * u_e,
        device const char * scale,
        device       char * dst,
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint2 tpitg [[thread_position_in_threadgroup]]) {
    const int pair = int(tgpig.y);
    const int s    = pair % args.n_used;
    const int t    = pair / args.n_used;
    const int lane = int(tpitg.x);
    const int row  = int(tpitg.y);
    const int o    = int(tgpig.x) * 4 + row;

    const int e = *(device const int *) (ids + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
    device float * dst_p = (device float *) (dst + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);

    if (o >= args.r_out) {
        return;
    }
    if (e < 0 || e >= args.n_expert) {
        if (lane == 0) {
            dst_p[o] = 0.0f;
        }
        return;
    }
    const bool has_ue    = (args.flags & 1) != 0;
    const bool ue_f16    = (args.flags & 2) != 0;
    const bool has_scale = (args.flags & 4) != 0;
    const bool scale_f16 = (args.flags & 8) != 0;

    float sc = 1.0f;
    if (has_scale) {
        sc = scale_f16 ? float(((device const half *) scale)[e]) : ((device const float *) scale)[e];
    }
    if (sc == 0.0f) {
        if (lane == 0) {
            dst_p[o] = 0.0f;
        }
        return;
    }

    const int xs = (args.n_x == 1) ? 0 : s;
    device const float * z_col = (device const float *) (z_in + uint64_t(xs) * args.nb_z1 + uint64_t(t) * args.nb_z2);
    device const char  * ue_e  = has_ue ? (u_e + uint64_t(e) * args.nb_ue1) : nullptr;

    float sum = 0.0f;
    const int k_begin = has_ue ? 0 : e;
    const int k_end   = has_ue ? args.r_e : (e + 1);
    for (int k = k_begin; k < k_end; ++k) {
        float uk = 1.0f;
        if (has_ue) {
            uk = ue_f16 ? float(((device const half *) ue_e)[k]) : ((device const float *) ue_e)[k];
            if (uk == 0.0f) {
                continue;
            }
        }
        device const char * row_p = core + uint64_t(o) * args.nb_c1 + uint64_t(k) * args.nb_c2;
        float acc = 0.0f;
        if (args.core_kind == 0) {
            device const half * w = (device const half *) row_p;
            for (int i = lane; i < args.r_in; i += 32) {
                acc = fma(float(w[i]), z_col[i], acc);
            }
        } else if (args.core_kind == 1) {
            device const float * w = (device const float *) row_p;
            for (int i = lane; i < args.r_in; i += 32) {
                acc = fma(w[i], z_col[i], acc);
            }
        } else {
            device const block_q8_0 * blks = (device const block_q8_0 *) row_p;
            const int nb = args.r_in / QK8_0;
            for (int b = lane; b < nb; b += 32) {
                const float d = float(blks[b].d);
                device const int8_t * qs = blks[b].qs;
                device const float  * zb = z_col + b * QK8_0;
                float bacc = 0.0f;
                for (int j = 0; j < QK8_0; ++j) {
                    bacc = fma(float(qs[j]), zb[j], bacc);
                }
                acc = fma(d, bacc, acc);
            }
        }
        sum = fma(uk, acc, sum);
    }

    sum = simd_sum(sum);
    if (lane == 0) {
        dst_p[o] = sum * sc;
    }
}

// 3D/4D Tucker prefill mode-3/4 reduction (eliminates transpose + cont + tiny-K batched GEMM).
kernel void kernel_tucker_mode3_reduce(
        constant ggml_metal_kargs_tucker_contract & args,
        device const char * all_c,
        device const char * u_e,
        device const char * ids,
        device const char * scale,
        device       char * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int o    = int(gid.x);
    const int pair = int(gid.y);
    if (o >= args.r_out) {
        return;
    }
    const int s = pair % args.n_used;
    const int t = pair / args.n_used;
    const int e = *(device const int *) (ids + uint64_t(s) * args.nb_i0 + uint64_t(t) * args.nb_i1);
    device float * dst_p = (device float *) (dst + uint64_t(s) * args.nb_d1 + uint64_t(t) * args.nb_d2);
    if (e < 0 || e >= args.n_expert) {
        dst_p[o] = 0.0f;
        return;
    }
    const bool ue_f16    = (args.flags & 2) != 0;
    const bool has_scale = (args.flags & 4) != 0;
    const bool scale_f16 = (args.flags & 8) != 0;
    float sc = 1.0f;
    if (has_scale) {
        sc = scale_f16 ? float(((device const half *) scale)[e]) : ((device const float *) scale)[e];
    }
    if (sc == 0.0f) {
        dst_p[o] = 0.0f;
        return;
    }
    const int xs = (args.n_x == 1) ? 0 : s;
    device const float * c_col = (device const float *) (all_c + uint64_t(xs) * args.nb_c1 + uint64_t(t) * args.nb_c2);
    device const char  * ue_e  = u_e + uint64_t(e) * args.nb_ue1;
    float acc = 0.0f;
    for (int k = 0; k < args.r_e; ++k) {
        const float uk = ue_f16 ? float(((device const half *) ue_e)[k]) : ((device const float *) ue_e)[k];
        acc = fma(uk, c_col[o + k * args.r_out], acc);
    }
    dst_p[o] = acc * sc;
}


// ============================================================================
// MonoMoE Fused Decode Kernels (Q4_K / Q8_0 Gate + Up + SwiGLU & Down + WSum)
// ============================================================================

kernel void kernel_monomoe_gate_up_swiglu_q4_K_f32(
        constant ggml_metal_kargs_monomoe_gate_up_swiglu & args,
        device const char * w_gate,
        device const char * w_up,
        device const char * src1,
        device const char * ids,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const int row = int(tgpig.x) * NSG + int(sgitg);
    if (row >= args.ne01) {
        return;
    }

    const int iid1 = int(tgpig.z) / args.nei0;
    const int idx  = int(tgpig.z) % args.nei0;

    const int32_t i02 = ((device const int32_t *) (ids + uint64_t(iid1) * args.nbi1))[idx];
    device float * dst_row = (device float *) (dst + uint64_t(iid1) * args.nb2 + uint64_t(idx) * args.nb1);

    if (i02 < 0 || i02 >= args.ne02) {
        if (tiisg == 0) {
            dst_row[row] = 0.0f;
        }
        return;
    }

    const short ix = tiisg / 8;  // 0...3
    const short it = tiisg % 8;  // 0...7
    const short iq = it / 4;     // 0 or 1
    const short ir = it % 4;     // 0...3

    const int nb  = args.ne00 / QK_K;
    const int i11 = idx % args.ne11;

    device const block_q4_K * xg = (device const block_q4_K *) (w_gate + uint64_t(i02) * args.nb02_g + uint64_t(row) * args.nb01_g);
    device const block_q4_K * xu = (device const block_q4_K *) (w_up   + uint64_t(i02) * args.nb02_u + uint64_t(row) * args.nb01_u);
    device const float      * yy = (device const float      *) (src1   + uint64_t(i11) * args.nb11   + uint64_t(iid1) * args.nb12);
    device const float      * y4 = yy + ix * QK_K + 64 * iq + 8 * ir;

    float yl[16], yh[16];
    float g0 = 0.f, u0 = 0.f;
    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }
        // gate
        {
            device const uint16_t * sc = (device const uint16_t *) xg[ib].scales + iq;
            device const uint16_t * q1 = (device const uint16_t *) xg[ib].qs + 16 * iq + 4 * ir;
            device const half     * dh = &xg[ib].d;
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            device const uint16_t * q2 = q1 + 32;
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }
            g0 += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                           (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                           (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                           (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                  dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
        // up
        {
            device const uint16_t * sc = (device const uint16_t *) xu[ib].scales + iq;
            device const uint16_t * q1 = (device const uint16_t *) xu[ib].qs + 16 * iq + 4 * ir;
            device const half     * dh = &xu[ib].d;
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            device const uint16_t * q2 = q1 + 32;
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }
            u0 += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                           (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                           (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                           (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                  dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
        y4 += 4 * QK_K;
    }

    const float sg0 = simd_sum(g0);
    const float su0 = simd_sum(u0);
    if (tiisg == 0) {
        dst_row[row] = (sg0 / (1.0f + exp(-sg0))) * su0;
    }
}

kernel void kernel_monomoe_gate_up_swiglu_q8_0_f32(
        constant ggml_metal_kargs_monomoe_gate_up_swiglu & args,
        device const char * w_gate,
        device const char * w_up,
        device const char * src1,
        device const char * ids,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;

    const int row = int(tgpig.x) * NSG + int(sgitg);
    if (row >= args.ne01) {
        return;
    }

    const int iid1 = int(tgpig.z) / args.nei0;
    const int idx  = int(tgpig.z) % args.nei0;

    const int32_t i02 = ((device const int32_t *) (ids + uint64_t(iid1) * args.nbi1))[idx];
    device float * dst_row = (device float *) (dst + uint64_t(iid1) * args.nb2 + uint64_t(idx) * args.nb1);

    if (i02 < 0 || i02 >= args.ne02) {
        if (tiisg == 0) {
            dst_row[row] = 0.0f;
        }
        return;
    }

    const short ix = tiisg / 4;  // 0...7 (8 blocks per iteration)
    const short il = tiisg % 4;  // 0...3 (8 elements per lane)
    const int nb   = args.ne00 / QK8_0;
    const int i11  = idx % args.ne11;

    device const block_q8_0 * xg = (device const block_q8_0 *) (w_gate + uint64_t(i02) * args.nb02_g + uint64_t(row) * args.nb01_g);
    device const block_q8_0 * xu = (device const block_q8_0 *) (w_up   + uint64_t(i02) * args.nb02_u + uint64_t(row) * args.nb01_u);
    device const float      * yy = (device const float      *) (src1   + uint64_t(i11) * args.nb11   + uint64_t(iid1) * args.nb12);
    device const float      * yb = yy + ix * QK8_0 + il * 8;

    float yl[8];
    float g0 = 0.f, u0 = 0.f;

    for (int ib = ix; ib < nb; ib += 8) {
        FOR_UNROLL (short k = 0; k < 8; ++k) {
            yl[k] = yb[k];
        }
        {
            device const int8_t * qg = xg[ib].qs + il * 8;
            float sqg = 0.f;
            FOR_UNROLL (short k = 0; k < 8; ++k) {
                sqg += float(qg[k]) * yl[k];
            }
            g0 += sqg * float(xg[ib].d);
        }
        {
            device const int8_t * qu = xu[ib].qs + il * 8;
            float squ = 0.f;
            FOR_UNROLL (short k = 0; k < 8; ++k) {
                squ += float(qu[k]) * yl[k];
            }
            u0 += squ * float(xu[ib].d);
        }
        yb += 8 * QK8_0;
    }

    const float sg0 = simd_sum(g0);
    const float su0 = simd_sum(u0);
    if (tiisg == 0) {
        dst_row[row] = (sg0 / (1.0f + exp(-sg0))) * su0;
    }
}

kernel void kernel_monomoe_down_wsum_q4_K_f32(
        constant ggml_metal_kargs_monomoe_down_wsum & args,
        device const char  * w_down,
        device const char  * src1,
        device const char  * ids,
        device const float * weights,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const int row = int(tgpig.x) * NSG + int(sgitg);
    if (row >= args.ne01) {
        return;
    }

    const int tok = int(tgpig.z);
    device const int32_t * ids_tok = (device const int32_t *) (ids + uint64_t(tok) * args.nbi1);
    device const float   * w_tok   = weights + uint64_t(tok) * uint64_t(args.nei0);

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const int nb   = args.ne00 / QK_K;

    float yl[16], yh[16];
    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    float acc = 0.f;

    for (int u = 0; u < args.nei0; ++u) {
        const int32_t i02 = ids_tok[u];
        const float   wu  = w_tok[u];
        if (i02 < 0 || i02 >= args.ne02 || wu == 0.0f) {
            continue;
        }
        const int i11 = u % args.ne11;
        device const block_q4_K * xd = (device const block_q4_K *) (w_down + uint64_t(i02) * args.nb02 + uint64_t(row) * args.nb01);
        device const float      * yy = (device const float      *) (src1   + uint64_t(i11) * args.nb11 + uint64_t(tok) * args.nb12);
        device const float      * y4 = yy + ix * QK_K + 64 * iq + 8 * ir;

        float du = 0.f;
        for (int ib = ix; ib < nb; ib += 4) {
            float4 sumy = {0.f, 0.f, 0.f, 0.f};
            for (short i = 0; i < 8; ++i) {
                yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
                yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
                yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
                yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
            }
            device const uint16_t * sc = (device const uint16_t *) xd[ib].scales + iq;
            device const uint16_t * q1 = (device const uint16_t *) xd[ib].qs + 16 * iq + 4 * ir;
            device const half     * dh = &xd[ib].d;
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            device const uint16_t * q2 = q1 + 32;
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }
            du += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                           (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                           (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                           (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                  dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
            y4 += 4 * QK_K;
        }
        acc += wu * du;
    }

    const float total = simd_sum(acc);
    if (tiisg == 0) {
        dst[uint64_t(tok) * uint64_t(args.ne01) + uint64_t(row)] = total;
    }
}

kernel void kernel_monomoe_down_wsum_q8_0_f32(
        constant ggml_metal_kargs_monomoe_down_wsum & args,
        device const char  * w_down,
        device const char  * src1,
        device const char  * ids,
        device const float * weights,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;

    const int row = int(tgpig.x) * NSG + int(sgitg);
    if (row >= args.ne01) {
        return;
    }

    const int tok = int(tgpig.z);
    device const int32_t * ids_tok = (device const int32_t *) (ids + uint64_t(tok) * args.nbi1);
    device const float   * w_tok   = weights + uint64_t(tok) * uint64_t(args.nei0);

    const short ix = tiisg / 4;
    const short il = tiisg % 4;
    const int nb   = args.ne00 / QK8_0;

    float acc = 0.f;

    for (int u = 0; u < args.nei0; ++u) {
        const int32_t i02 = ids_tok[u];
        const float   wu  = w_tok[u];
        if (i02 < 0 || i02 >= args.ne02 || wu == 0.0f) {
            continue;
        }
        const int i11 = u % args.ne11;
        device const block_q8_0 * xd = (device const block_q8_0 *) (w_down + uint64_t(i02) * args.nb02 + uint64_t(row) * args.nb01);
        device const float      * yy = (device const float      *) (src1   + uint64_t(i11) * args.nb11 + uint64_t(tok) * args.nb12);
        device const float      * yb = yy + ix * QK8_0 + il * 8;

        float du = 0.f;
        for (int ib = ix; ib < nb; ib += 8) {
            device const int8_t * qd = xd[ib].qs + il * 8;
            float sq = 0.f;
            FOR_UNROLL (short k = 0; k < 8; ++k) {
                sq += float(qd[k]) * yb[k];
            }
            du += sq * float(xd[ib].d);
            yb += 8 * QK8_0;
        }
        acc += wu * du;
    }

    const float total = simd_sum(acc);
    if (tiisg == 0) {
        dst[uint64_t(tok) * uint64_t(args.ne01) + uint64_t(row)] = total;
    }
}

// ============================================================================
// Metal 4 Fused FA-TurboQuant-QJL (2/3-bit Lloyd-Max + 1-bit QJL) + DuoAttention
// ============================================================================

static constant float k_tq_centroids_2[4] = {
    -1.510418f, -0.452780f, 0.452780f, 1.510418f
};

static constant float k_tq_centroids_3[8] = {
    -2.151946f, -1.343909f, -0.756005f, -0.245094f,
     0.245094f,  0.756005f,  1.343909f,  2.151946f
};

static inline uint64_t tq_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t tq_head_seed(
        uint64_t base_seed,
        int32_t  layer,
        int32_t  kv_head,
        bool     is_jl,
        bool     is_value) {
    uint64_t h = tq_splitmix64(base_seed);
    h ^= tq_splitmix64(uint64_t(uint32_t(layer)) * 0x9e3779b97f4a7c15ULL + 0x100000001b3ULL);
    h ^= tq_splitmix64(uint64_t(uint32_t(kv_head)) * 0xbf58476d1ce4e5b9ULL + 0x517cc1b727220a95ULL);
    if (is_jl) {
        h ^= 0xd6e8feb86659fd93ULL;
    }
    if (is_value) {
        h ^= 0xa5a3564e27f8862dULL;
    }
    return tq_splitmix64(h);
}

static inline float tq_coord_sign(int i, uint64_t seed) {
    const uint64_t blk  = uint64_t(i >> 6);
    const uint     bit  = uint(i & 63);
    const uint64_t bits = tq_splitmix64(seed ^ (blk * 0x517cc1b727220a95ULL));
    return ((bits >> bit) & 1ULL) ? 1.0f : -1.0f;
}

static inline float tq_read_f16_le(device const uchar * p) {
    const uint16_t raw = uint16_t(p[0]) | (uint16_t(p[1]) << 8u);
    return float(as_type<half>(raw));
}

static inline float tq_unpack_centroid(device const uchar * idx_src, int i, int bits) {
    if (bits == 2) {
        const uchar p = idx_src[i >> 2];
        const uint q_idx = (uint(p) >> uint((i & 3) * 2)) & 3u;
        return k_tq_centroids_2[q_idx];
    } else {
        const int b0 = (i >> 3) * 3;
        const uint w = uint(idx_src[b0]) | (uint(idx_src[b0 + 1]) << 8u) | (uint(idx_src[b0 + 2]) << 16u);
        const uint q_idx = (w >> uint((i & 7) * 3)) & 7u;
        return k_tq_centroids_3[q_idx];
    }
}

static inline void tq_fwht_butterfly_tg(
        threadgroup float * buf,
        int                 d,
        ushort              tiitg,
        ushort              ntg) {
    const int half_d = d >> 1;
    for (int len = 1; len < d; len <<= 1) {
        const int step = len << 1;
        for (int p = int(tiitg); p < half_d; p += int(ntg)) {
            const int blk  = p / len;
            const int j    = p % len;
            const int idx0 = blk * step + j;
            const int idx1 = idx0 + len;
            const float a = buf[idx0];
            const float b = buf[idx1];
            buf[idx0] = a + b;
            buf[idx1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grid: (n_heads_q, 1, 1), threadgroup: (32, 4, 1) = 128 threads, smem: 12288B
kernel void kernel_fattn_tq_qjl_f32(
        constant ggml_metal_kargs_fattn_tq_qjl & args,
        device const char  * q_buf,
        device const uchar * k_buf,
        device const uchar * v_buf,
        device const uchar * duo_is_retrieval,
        device       char  * dst_buf,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr float kSqrtPiOver2 = 1.2533141373155002512f;
    constexpr float kSqrt2OverPi = 0.79788456080286535588f;
    constexpr int   MAX_D        = 256;
    constexpr int   NSG          = 4;
    constexpr int   NTG          = 128;

    const int q_head = int(tgpig.x);
    if (q_head >= args.n_heads_q) {
        return;
    }
    const int d       = args.head_dim;
    const int gqa_grp = args.n_heads_q / args.n_heads_kv;
    const int kv_head = q_head / gqa_grp;

    device const float * q_head_ptr = (device const float *) (q_buf   + uint64_t(q_head) * args.q_nb1);
    device       float * dst_head   = (device       float *) (dst_buf + uint64_t(q_head) * args.dst_nb1);

    const int j_max = (args.q_pos >= 0 && args.q_pos < args.n_kv) ? args.q_pos : (args.n_kv - 1);
    const int total_causal = j_max + 1;
    if (total_causal <= 0) {
        for (int i = int(tiitg); i < d; i += NTG) {
            dst_head[i] = 0.0f;
        }
        return;
    }

    const bool is_ret = (args.duo_has_mask == 0) || (duo_is_retrieval[kv_head] != 0u);
    int sink_end  = total_causal;
    int win_start = total_causal;
    if (!is_ret) {
        sink_end  = min(max(0, args.duo_n_sink), total_causal);
        win_start = max(sink_end, total_causal - max(0, args.duo_n_window));
    }
    const int n_live = sink_end + (total_causal - win_start);
    if (n_live <= 0) {
        for (int i = int(tiitg); i < d; i += NTG) {
            dst_head[i] = 0.0f;
        }
        return;
    }

    const uint64_t k_rot_seed = (args.use_explicit_seeds != 0)
        ? args.k_rot_seed : tq_head_seed(args.base_seed, args.layer, kv_head, false, false);
    const uint64_t k_jl_seed  = (args.use_explicit_seeds != 0)
        ? args.k_jl_seed  : tq_head_seed(args.base_seed, args.layer, kv_head, true,  false);
    const uint64_t v_rot_seed = (args.use_explicit_seeds != 0)
        ? args.v_rot_seed : tq_head_seed(args.base_seed, args.layer, kv_head, false, true);
    const uint64_t v_jl_seed  = (args.use_explicit_seeds != 0)
        ? args.v_jl_seed  : tq_head_seed(args.base_seed, args.layer, kv_head, true,  true);

    threadgroup float * s_q_rot = (threadgroup float *) shmem;
    threadgroup float * s_q_jl  = s_q_rot + MAX_D;
    threadgroup float * s_acc_u = s_q_jl  + MAX_D;          // 4 * MAX_D
    threadgroup float * s_acc_s = s_acc_u + NSG * MAX_D;    // 4 * MAX_D
    threadgroup float * s_m     = s_acc_s + NSG * MAX_D;    // 4
    threadgroup float * s_l     = s_m     + NSG;            // 4

    const float inv_sqrt_d = rsqrt(float(d));
    const float inv_d      = 1.0f / float(d);

    // 1. Prepare query once: q_rot = FWHT_rotate(q, k_rot_seed), q_jl = JL_project(q_rot, k_jl_seed)
    for (int i = int(tiitg); i < d; i += NTG) {
        s_q_rot[i] = q_head_ptr[i] * tq_coord_sign(i, k_rot_seed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tq_fwht_butterfly_tg(s_q_rot, d, tiitg, NTG);
    for (int i = int(tiitg); i < d; i += NTG) {
        const float qr = s_q_rot[i] * inv_sqrt_d;
        s_q_rot[i] = qr;
        if (args.k_with_qjl != 0) {
            s_q_jl[i] = qr * tq_coord_sign(i, k_jl_seed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (args.k_with_qjl != 0) {
        tq_fwht_butterfly_tg(s_q_jl, d, tiitg, NTG);
    }

    // 2. Parallel online FlashAttention over live tokens (4 simdgroups x 32 lanes)
    threadgroup float * my_acc_u = s_acc_u + int(sgitg) * MAX_D;
    threadgroup float * my_acc_s = s_acc_s + int(sgitg) * MAX_D;
    for (int i = int(tiisg); i < d; i += 32) {
        my_acc_u[i] = 0.0f;
        my_acc_s[i] = 0.0f;
    }

    device const uchar * k_head_base = k_buf + uint64_t(kv_head) * args.k_head_stride;
    device const uchar * v_head_base = v_buf + uint64_t(kv_head) * args.v_head_stride;

    const int k_idx_off   = (args.k_with_qjl != 0) ? 4 : 2;
    const int k_idx_bytes = (args.k_bits == 2) ? (d / 4) : ((d * 3) / 8);
    const int k_qjl_off   = 4 + k_idx_bytes;

    const int v_idx_off   = (args.v_with_qjl != 0) ? 4 : 2;
    const int v_idx_bytes = (args.v_bits == 2) ? (d / 4) : ((d * 3) / 8);
    const int v_qjl_off   = 4 + v_idx_bytes;

    float m_sg = -INFINITY;
    float l_sg = 0.0f;

    for (int live_idx = int(sgitg); live_idx < n_live; live_idx += NSG) {
        const int j = (live_idx < sink_end) ? live_idx : (win_start + (live_idx - sink_end));
        device const uchar * kp = k_head_base + uint64_t(j) * uint64_t(args.k_stride);

        const float norm_k = tq_read_f16_le(kp);
        float k_dot = 0.0f;
        if (norm_k != 0.0f) {
            device const uchar * k_idx_src = kp + k_idx_off;
            float mse_part = 0.0f;
            for (int i = int(tiisg); i < d; i += 32) {
                mse_part += s_q_rot[i] * tq_unpack_centroid(k_idx_src, i, args.k_bits);
            }
            const float mse_dot = simd_sum(mse_part);
            k_dot = norm_k * inv_sqrt_d * mse_dot;

            if (args.k_with_qjl != 0) {
                const float norm_rk = tq_read_f16_le(kp + 2);
                if (norm_rk > 0.0f) {
                    device const uchar * k_qjl_src = kp + k_qjl_off;
                    float qjl_part = 0.0f;
                    for (int i = int(tiisg); i < d; i += 32) {
                        const uchar sb = k_qjl_src[i >> 3];
                        const float sgn = ((sb >> uint(i & 7)) & 1u) ? 1.0f : -1.0f;
                        qjl_part += s_q_jl[i] * sgn;
                    }
                    const float qjl_sum = simd_sum(qjl_part);
                    k_dot += norm_k * norm_rk * (kSqrtPiOver2 * inv_d) * qjl_sum;
                }
            }
        }

        const float score = args.scale * k_dot;
        const float m_new = max(m_sg, score);
        const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
        const float p     = exp(score - m_new);
        l_sg = l_sg * alpha + p;
        m_sg = m_new;

        device const uchar * vp = v_head_base + uint64_t(j) * uint64_t(args.v_stride);
        const float norm_v = tq_read_f16_le(vp);
        const float v_u_scale = p * norm_v * inv_sqrt_d;
        const float norm_rv   = (args.v_with_qjl != 0 && norm_v != 0.0f) ? tq_read_f16_le(vp + 2) : 0.0f;
        const float v_r_scale = (norm_rv > 0.0f) ? (p * norm_v * norm_rv * (kSqrt2OverPi * inv_d)) : 0.0f;

        device const uchar * v_idx_src = vp + v_idx_off;
        device const uchar * v_qjl_src = vp + v_qjl_off;

        for (int i = int(tiisg); i < d; i += 32) {
            float vu = alpha * my_acc_u[i];
            if (norm_v != 0.0f) {
                vu += v_u_scale * tq_unpack_centroid(v_idx_src, i, args.v_bits);
            }
            my_acc_u[i] = vu;

            if (args.v_with_qjl != 0) {
                float vs = alpha * my_acc_s[i];
                if (norm_rv > 0.0f) {
                    const uchar sb = v_qjl_src[i >> 3];
                    const float sgn = ((sb >> uint(i & 7)) & 1u) ? 1.0f : -1.0f;
                    vs += v_r_scale * sgn;
                }
                my_acc_s[i] = vs;
            }
        }
    }

    if (tiisg == 0) {
        s_m[sgitg] = m_sg;
        s_l[sgitg] = l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Log-sum-exp combine across 4 simdgroups into s_acc_u[0..d-1] & s_acc_s[0..d-1]
    const float m_glob = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    const float w0 = (s_l[0] > 0.0f) ? exp(s_m[0] - m_glob) : 0.0f;
    const float w1 = (s_l[1] > 0.0f) ? exp(s_m[1] - m_glob) : 0.0f;
    const float w2 = (s_l[2] > 0.0f) ? exp(s_m[2] - m_glob) : 0.0f;
    const float w3 = (s_l[3] > 0.0f) ? exp(s_m[3] - m_glob) : 0.0f;
    const float l_glob = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    const float inv_l  = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;

    for (int i = int(tiitg); i < d; i += NTG) {
        const float u_comb = (w0 * s_acc_u[0 * MAX_D + i] +
                              w1 * s_acc_u[1 * MAX_D + i] +
                              w2 * s_acc_u[2 * MAX_D + i] +
                              w3 * s_acc_u[3 * MAX_D + i]) * inv_l;
        s_acc_u[i] = u_comb;
        if (args.v_with_qjl != 0) {
            const float s_comb = (w0 * s_acc_s[0 * MAX_D + i] +
                                  w1 * s_acc_s[1 * MAX_D + i] +
                                  w2 * s_acc_s[2 * MAX_D + i] +
                                  w3 * s_acc_s[3 * MAX_D + i]) * inv_l;
            s_acc_s[i] = s_comb;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Single post-accumulation JL adjoint + FWHT unrotate
    if (args.v_with_qjl != 0) {
        tq_fwht_butterfly_tg(s_acc_s, d, tiitg, NTG);
        for (int i = int(tiitg); i < d; i += NTG) {
            s_acc_u[i] += s_acc_s[i] * tq_coord_sign(i, v_jl_seed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tq_fwht_butterfly_tg(s_acc_u, d, tiitg, NTG);
    for (int i = int(tiitg); i < d; i += NTG) {
        dst_head[i] = s_acc_u[i] * tq_coord_sign(i, v_rot_seed) * inv_sqrt_d;
    }
}

// ============================================================================
// Metal 4 Single-Pass MoE-Block Megakernel (n_tok = 1 decode: Q4_K & Q8_0)
// Fuses RMSNorm -> Router -> TopK(+MoE-Skip) -> Gate+Up+SwiGLU -> Down+WSUM + Residual
// ============================================================================

static inline void moe_mega_metal_phase1_and_2(
        constant ggml_metal_kargs_moe_megakernel & args,
        device const float * x,
        device const char  * w_norm,
        device const char  * w_router,
        device const float * router_bias,
        device       int32_t * out_ids,
        device       float   * out_weights,
        threadgroup  float   * s_x_norm,
        threadgroup  float   * s_logits,
        threadgroup  int32_t * s_ids,
        threadgroup  float   * s_w,
        threadgroup  float   * s_red,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    constexpr int NSG = 16;
    constexpr int NTG = 512;

    // Phase 1: RMSNorm into on-chip SRAM s_x_norm[0..d_in-1]
    float inv_rms = 1.0f;
    if (args.apply_rmsnorm != 0) {
        float sq = 0.0f;
        for (int i = int(tiitg); i < args.d_in; i += NTG) {
            const float xi = x[i];
            sq += xi * xi;
        }
        sq = simd_sum(sq);
        if (tiisg == 0) {
            s_red[sgitg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg == 0) {
            float tot = 0.0f;
            for (int s = 0; s < NSG; ++s) {
                tot += s_red[s];
            }
            s_red[0] = rsqrt(tot / float(args.d_in) + args.rms_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms = s_red[0];
    }

    for (int i = int(tiitg); i < args.d_in; i += NTG) {
        float wn = 1.0f;
        if (args.has_norm != 0) {
            wn = (args.norm_is_f16 != 0)
                ? float(((device const half *) w_norm)[i])
                : ((device const float *) w_norm)[i];
        }
        s_x_norm[i] = x[i] * inv_rms * wn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2a: Router GEMV logits[0..n_expert-1]
    for (int e = int(sgitg); e < args.n_expert; e += NSG) {
        device const char * row = w_router + uint64_t(e) * args.nb_r1;
        float acc = 0.0f;
        if (args.router_is_f16 != 0) {
            device const half * rh = (device const half *) row;
            for (int i = int(tiisg); i < args.d_in; i += 32) {
                acc += float(rh[i]) * s_x_norm[i];
            }
        } else {
            device const float * rf = (device const float *) row;
            for (int i = int(tiisg); i < args.d_in; i += 32) {
                acc += rf[i] * s_x_norm[i];
            }
        }
        acc = simd_sum(acc);
        if (tiisg == 0) {
            s_logits[e] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2b: Softmax/Sigmoid + Top-K + MoE-Skip (simdgroup 0)
    if (sgitg == 0) {
        constexpr int MAX_PER_LANE = 16; // 512 / 32
        float wt[MAX_PER_LANE];
        float sel[MAX_PER_LANE];

        for (int i = 0; i < MAX_PER_LANE; ++i) {
            const int e = int(tiisg) + i * 32;
            wt[i] = (e < args.n_expert) ? s_logits[e] : -INFINITY;
        }

        if (args.delayed_softmax == 0) {
            if (args.use_sigmoid != 0) {
                for (int i = 0; i < MAX_PER_LANE; ++i) {
                    const int e = int(tiisg) + i * 32;
                    wt[i] = (e < args.n_expert) ? (1.0f / (1.0f + exp(-wt[i]))) : -INFINITY;
                }
            } else {
                float max_v = -INFINITY;
                for (int i = 0; i < MAX_PER_LANE; ++i) {
                    const int e = int(tiisg) + i * 32;
                    if (e < args.n_expert) {
                        max_v = max(max_v, wt[i]);
                    }
                }
                max_v = simd_max(max_v);
                float sum_v = 0.0f;
                for (int i = 0; i < MAX_PER_LANE; ++i) {
                    const int e = int(tiisg) + i * 32;
                    if (e < args.n_expert) {
                        const float ev = exp(wt[i] - max_v);
                        wt[i] = ev;
                        sum_v += ev;
                    } else {
                        wt[i] = 0.0f;
                    }
                }
                const float inv_s = 1.0f / simd_sum(sum_v);
                for (int i = 0; i < MAX_PER_LANE; ++i) {
                    const int e = int(tiisg) + i * 32;
                    wt[i] = (e < args.n_expert) ? (wt[i] * inv_s) : -INFINITY;
                }
            }
        }

        for (int i = 0; i < MAX_PER_LANE; ++i) {
            const int e = int(tiisg) + i * 32;
            if (e < args.n_expert) {
                sel[i] = (args.has_router_bias != 0) ? (wt[i] + router_bias[e]) : wt[i];
            } else {
                sel[i] = -INFINITY;
            }
        }

        int32_t top_ids[16];
        float   top_w[16];
        for (int k = 0; k < args.n_used; ++k) {
            float best_s = sel[0];
            float best_w = wt[0];
            int   best_e = int(tiisg);
            for (int i = 1; i < MAX_PER_LANE; ++i) {
                const int e = int(tiisg) + i * 32;
                if (e < args.n_expert && sel[i] > best_s) {
                    best_s = sel[i];
                    best_w = wt[i];
                    best_e = e;
                }
            }
            for (ushort mask = 16; mask > 0; mask >>= 1) {
                const float os = simd_shuffle_xor(best_s, mask);
                const float ow = simd_shuffle_xor(best_w, mask);
                const int   oe = simd_shuffle_xor(best_e, mask);
                if (os > best_s || (os == best_s && oe < best_e)) {
                    best_s = os;
                    best_w = ow;
                    best_e = oe;
                }
            }
            if ((best_e & 31) == int(tiisg)) {
                sel[best_e >> 5] = -INFINITY;
            }
            if (tiisg == 0) {
                top_ids[k] = best_e;
                top_w[k]   = best_w;
            }
        }

        if (tiisg == 0) {
            if (args.delayed_softmax != 0) {
                float max_v = -INFINITY;
                for (int u = 0; u < args.n_used; ++u) {
                    max_v = max(max_v, top_w[u]);
                }
                float sum_v = 0.0f;
                for (int u = 0; u < args.n_used; ++u) {
                    top_w[u] = exp(top_w[u] - max_v);
                    sum_v += top_w[u];
                }
                const float inv_s = 1.0f / sum_v;
                for (int u = 0; u < args.n_used; ++u) {
                    top_w[u] *= inv_s;
                }
            }

            const bool do_top_p = (args.skip_top_p > 0.0f && args.skip_top_p < 1.0f);
            const bool do_beta  = (args.skip_beta > 0.0f);
            if (do_top_p || do_beta) {
                const int eff_min_k = min(max(1, args.min_k), args.n_used);

                int order[16];
                for (int u = 0; u < args.n_used; ++u) {
                    order[u] = u;
                }
                for (int i = 1; i < args.n_used; ++i) {
                    const int   key_idx = order[i];
                    const float key_w   = top_w[key_idx];
                    int j = i - 1;
                    while (j >= 0 && (top_w[order[j]] < key_w ||
                                      (top_w[order[j]] == key_w && order[j] > key_idx))) {
                        order[j + 1] = order[j];
                        --j;
                    }
                    order[j + 1] = key_idx;
                }

                const float w0 = top_w[order[0]];
                float topk_sum = 0.0f;
                for (int r = 0; r < args.n_used; ++r) {
                    topk_sum += top_w[order[r]];
                }
                const float top_p_thresh = args.skip_top_p * topk_sum;
                const float beta_thresh  = args.skip_beta * w0;

                float cum = 0.0f;
                for (int r = 0; r < args.n_used; ++r) {
                    const int   idx = order[r];
                    const float w   = top_w[idx];
                    bool drop = false;
                    if (r >= eff_min_k) {
                        const bool skip_p = do_top_p && (topk_sum > 0.0f) && (cum >= top_p_thresh);
                        const bool skip_b = do_beta  && (w0 > 0.0f)       && (w < beta_thresh);
                        drop = skip_p || skip_b;
                    }
                    if (drop) {
                        top_ids[idx] = -1;
                        top_w[idx]   = 0.0f;
                    } else {
                        cum += w;
                    }
                }
            }

            if (args.renormalize != 0) {
                float kept_sum = 0.0f;
                for (int u = 0; u < args.n_used; ++u) {
                    if (top_ids[u] >= 0) {
                        kept_sum += top_w[u];
                    }
                }
                const float inv = 1.0f / max(kept_sum, args.norm_clamp);
                for (int u = 0; u < args.n_used; ++u) {
                    if (top_ids[u] >= 0) {
                        top_w[u] *= inv;
                    }
                }
            }

            for (int u = 0; u < args.n_used; ++u) {
                const float wf = (top_ids[u] >= 0) ? (top_w[u] * args.routed_scaling_factor) : 0.0f;
                s_ids[u] = top_ids[u];
                s_w[u]   = wf;
                if ((args.has_out_route & 1) != 0) {
                    out_ids[u] = top_ids[u];
                }
                if ((args.has_out_route & 2) != 0) {
                    out_weights[u] = wf;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float moe_mega_dot_q4_K_tg(
        device const block_q4_K * xrow,
        threadgroup const float * yy,
        int                       n_elems,
        ushort                    tiisg) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const int   nb = n_elems / QK_K;

    threadgroup const float * y4 = yy + ix * QK_K + 64 * iq + 8 * ir;
    float yl[16], yh[16];
    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    float sumf = 0.0f;
    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }
        device const uint16_t * sc = (device const uint16_t *) xrow[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *) xrow[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &xrow[ib].d;
        sc16[0] = sc[0] & kmask1;
        sc16[1] = sc[2] & kmask1;
        sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
        sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
        device const uint16_t * q2 = q1 + 32;
        float4 acc1 = {0.f, 0.f, 0.f, 0.f};
        float4 acc2 = {0.f, 0.f, 0.f, 0.f};
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
            acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
            acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
            acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
            acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
            acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
            acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
            acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
        }
        sumf += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                         (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                         (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                         (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        y4 += 4 * QK_K;
    }
    return simd_sum(sumf);
}

static inline float moe_mega_dot_q8_0_tg(
        device const block_q8_0 * xrow,
        threadgroup const float * yy,
        int                       n_elems,
        ushort                    tiisg) {
    const short ix = tiisg / 4;
    const short il = tiisg % 4;
    const int   nb = n_elems / QK8_0;
    threadgroup const float * yb = yy + ix * QK8_0 + il * 8;

    float sumf = 0.0f;
    for (int ib = ix; ib < nb; ib += 8) {
        device const int8_t * qs = xrow[ib].qs + il * 8;
        float sq = 0.0f;
        FOR_UNROLL (short k = 0; k < 8; ++k) {
            sq += float(qs[k]) * yb[k];
        }
        sumf += sq * float(xrow[ib].d);
        yb += 8 * QK8_0;
    }
    return simd_sum(sumf);
}

// Grid: (1, 1, 1), threadgroup: (32, 16, 1) = 512 threads, smem: 24576B
kernel void kernel_moe_megakernel_q4_K_f32(
        constant ggml_metal_kargs_moe_megakernel & args,
        device const float   * x,
        device const char    * w_norm,
        device const char    * w_router,
        device const float   * router_bias,
        device const char    * w_gate,
        device const char    * w_up,
        device const char    * w_down,
        device const float   * residual,
        device       float   * dst,
        device       int32_t * out_ids,
        device       float   * out_weights,
        threadgroup  char    * shmem [[threadgroup(0)]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NSG = 16;
    constexpr int NTG = 512;

    threadgroup float   * s_x_norm = (threadgroup float   *) (shmem);
    threadgroup float   * s_h      = (threadgroup float   *) (shmem + 16384);
    threadgroup float   * s_logits = (threadgroup float   *) (shmem + 20480);
    threadgroup int32_t * s_ids    = (threadgroup int32_t *) (shmem + 22528);
    threadgroup float   * s_w      = (threadgroup float   *) (shmem + 22592);
    threadgroup float   * s_red    = (threadgroup float   *) (shmem + 22656);

    moe_mega_metal_phase1_and_2(
        args, x, w_norm, w_router, router_bias, out_ids, out_weights,
        s_x_norm, s_logits, s_ids, s_w, s_red, tiitg, tiisg, sgitg);

    for (int c = int(tiitg); c < args.d_out; c += NTG) {
        dst[c] = (args.has_residual != 0) ? residual[c] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int u = 0; u < args.n_used; ++u) {
        const int32_t exp_id = s_ids[u];
        const float   wu     = s_w[u];
        if (exp_id < 0 || exp_id >= args.n_expert || wu == 0.0f) {
            continue;
        }

        // Phase 3u: Gate + Up + SwiGLU -> on-chip s_h[0..n_ff-1]
        device const char * wg_exp = w_gate + uint64_t(exp_id) * args.nb_g2;
        device const char * wu_exp = w_up   + uint64_t(exp_id) * args.nb_u2;
        for (int r = int(sgitg); r < args.n_ff; r += NSG) {
            device const block_q4_K * xg = (device const block_q4_K *) (wg_exp + uint64_t(r) * args.nb_g1);
            device const block_q4_K * xu = (device const block_q4_K *) (wu_exp + uint64_t(r) * args.nb_u1);
            const float g_val = moe_mega_dot_q4_K_tg(xg, s_x_norm, args.d_in, tiisg);
            const float u_val = moe_mega_dot_q4_K_tg(xu, s_x_norm, args.d_in, tiisg);
            if (tiisg == 0) {
                s_h[r] = (g_val / (1.0f + exp(-g_val))) * u_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 4u: Down + weighted accumulate into dst[0..d_out-1]
        device const char * wd_exp = w_down + uint64_t(exp_id) * args.nb_d2;
        for (int c = int(sgitg); c < args.d_out; c += NSG) {
            device const block_q4_K * xd = (device const block_q4_K *) (wd_exp + uint64_t(c) * args.nb_d1);
            const float d_val = moe_mega_dot_q4_K_tg(xd, s_h, args.n_ff, tiisg);
            if (tiisg == 0) {
                dst[c] += wu * d_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_moe_megakernel_q8_0_f32(
        constant ggml_metal_kargs_moe_megakernel & args,
        device const float   * x,
        device const char    * w_norm,
        device const char    * w_router,
        device const float   * router_bias,
        device const char    * w_gate,
        device const char    * w_up,
        device const char    * w_down,
        device const float   * residual,
        device       float   * dst,
        device       int32_t * out_ids,
        device       float   * out_weights,
        threadgroup  char    * shmem [[threadgroup(0)]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NSG = 16;
    constexpr int NTG = 512;

    threadgroup float   * s_x_norm = (threadgroup float   *) (shmem);
    threadgroup float   * s_h      = (threadgroup float   *) (shmem + 16384);
    threadgroup float   * s_logits = (threadgroup float   *) (shmem + 20480);
    threadgroup int32_t * s_ids    = (threadgroup int32_t *) (shmem + 22528);
    threadgroup float   * s_w      = (threadgroup float   *) (shmem + 22592);
    threadgroup float   * s_red    = (threadgroup float   *) (shmem + 22656);

    moe_mega_metal_phase1_and_2(
        args, x, w_norm, w_router, router_bias, out_ids, out_weights,
        s_x_norm, s_logits, s_ids, s_w, s_red, tiitg, tiisg, sgitg);

    for (int c = int(tiitg); c < args.d_out; c += NTG) {
        dst[c] = (args.has_residual != 0) ? residual[c] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int u = 0; u < args.n_used; ++u) {
        const int32_t exp_id = s_ids[u];
        const float   wu     = s_w[u];
        if (exp_id < 0 || exp_id >= args.n_expert || wu == 0.0f) {
            continue;
        }

        device const char * wg_exp = w_gate + uint64_t(exp_id) * args.nb_g2;
        device const char * wu_exp = w_up   + uint64_t(exp_id) * args.nb_u2;
        for (int r = int(sgitg); r < args.n_ff; r += NSG) {
            device const block_q8_0 * xg = (device const block_q8_0 *) (wg_exp + uint64_t(r) * args.nb_g1);
            device const block_q8_0 * xu = (device const block_q8_0 *) (wu_exp + uint64_t(r) * args.nb_u1);
            const float g_val = moe_mega_dot_q8_0_tg(xg, s_x_norm, args.d_in, tiisg);
            const float u_val = moe_mega_dot_q8_0_tg(xu, s_x_norm, args.d_in, tiisg);
            if (tiisg == 0) {
                s_h[r] = (g_val / (1.0f + exp(-g_val))) * u_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const char * wd_exp = w_down + uint64_t(exp_id) * args.nb_d2;
        for (int c = int(sgitg); c < args.d_out; c += NSG) {
            device const block_q8_0 * xd = (device const block_q8_0 *) (wd_exp + uint64_t(c) * args.nb_d1);
            const float d_val = moe_mega_dot_q8_0_tg(xd, s_h, args.n_ff, tiisg);
            if (tiisg == 0) {
                dst[c] += wu * d_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

