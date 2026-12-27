#pragma once

#include <cstdio>
#include <string>

namespace ggml_kiln {

// ============================================================================
// GFX11 PolarQuant 4-bit (GGML_TYPE_PQ4_1: 66 B / 128 weights = 4.125 bpw)
//
// Mathematical identity (Parseval):
//   block_pq4_1 stores dr (fp16) + qs[64] (lo nibble = q[0..63]+8, hi nibble = q[64..127]+8)
//   where W_blk = dr * H_128 * (nibble - 8), and H_128 = (1/sqrt(128)) * H_2^{\otimes 7} is symmetric orthogonal.
//   Therefore <W_blk, x> = dr * <nibble - 8, H_128 * x> = dr * (<nibble, y> - 8 * sum(y)), y = H_128 * x.
//
// q8_pq128 activation block (144 bytes per 128 floats):
//   [0..127]   int8_t qs[128]   (quantized H_128 * x)
//   [128..131] float  d         (amax / 127.0f)
//   [132..135] float  neg8q     (-2.0f * d * sum(qs[0..127]); 4 lanes/block sum to -8.0f * d * sum)
//   [136..143] pad[2]
// ============================================================================

inline void emit_fwht128_wave32(std::string & s,
                                int r0, int r1, int r2, int r3,
                                int t0, int t1, int t2, int t3, int t4,
                                int lane_reg = 0) {
    static const int kStride[5]    = { 1, 2, 4, 8, 16 };
    static const char * kSw[5]     = { "0x041f", "0x081f", "0x101f", "0x201f", "0x401f" };
    char buf[1024];
    for (int st = 0; st < 5; ++st) {
        std::snprintf(buf, sizeof(buf),
            "  v_and_b32_e32 v%d, %d, v%d\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v%d\n"
            "  ds_swizzle_b32 v%d, v%d offset:%s\n"
            "  ds_swizzle_b32 v%d, v%d offset:%s\n"
            "  ds_swizzle_b32 v%d, v%d offset:%s\n"
            "  ds_swizzle_b32 v%d, v%d offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v%d, v%d, v%d\n"
            "  v_sub_f32_e32 v%d, v%d, v%d\n"
            "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
            "  v_add_f32_e32 v%d, v%d, v%d\n"
            "  v_sub_f32_e32 v%d, v%d, v%d\n"
            "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
            "  v_add_f32_e32 v%d, v%d, v%d\n"
            "  v_sub_f32_e32 v%d, v%d, v%d\n"
            "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
            "  v_add_f32_e32 v%d, v%d, v%d\n"
            "  v_sub_f32_e32 v%d, v%d, v%d\n"
            "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n",
            t4, kStride[st], lane_reg, t4,
            t0, r0, kSw[st], t1, r1, kSw[st], t2, r2, kSw[st], t3, r3, kSw[st],
            t4, r0, t0, r0, t0, r0, r0, r0, t4,
            t4, r1, t1, r1, t1, r1, r1, r1, t4,
            t4, r2, t2, r2, t2, r2, r2, r2, t4,
            t4, r3, t3, r3, t3, r3, r3, r3, t4);
        s += buf;
    }
    // Stages 6 (s=32) and 7 (s=64) + 1/sqrt(128) = 0x3db504f3
    std::snprintf(buf, sizeof(buf),
        "  v_add_f32_e32 v%d, v%d, v%d\n"
        "  v_sub_f32_e32 v%d, v%d, v%d\n"
        "  v_add_f32_e32 v%d, v%d, v%d\n"
        "  v_sub_f32_e32 v%d, v%d, v%d\n"
        "  v_add_f32_e32 v%d, v%d, v%d\n"
        "  v_add_f32_e32 v%d, v%d, v%d\n"
        "  v_sub_f32_e32 v%d, v%d, v%d\n"
        "  v_sub_f32_e32 v%d, v%d, v%d\n"
        "  v_mul_f32_e32 v%d, 0x3db504f3, v%d\n"
        "  v_mul_f32_e32 v%d, 0x3db504f3, v%d\n"
        "  v_mul_f32_e32 v%d, 0x3db504f3, v%d\n"
        "  v_mul_f32_e32 v%d, 0x3db504f3, v%d\n",
        t0, r0, r1, t1, r0, r1, t2, r2, r3, t3, r2, r3,
        r0, t0, t2, r1, t1, t3, r2, t0, t2, r3, t1, t3,
        r0, r0, r1, r1, r2, r2, r3, r3);
    s += buf;
}

// 1-row dot product for 8 PQ4_1 blocks (1024 elements) per wave32 step.
// Inputs: s60 = 0x0f0f0f0f, v[16:19] = x_lo, v[20:23] = x_hi, v24 = x_d, v25 = x_neg8q,
//         v[q0:q0+3] = qs, v[dreg] = fp16 dr. Clobbers v64..v67.
inline void emit_pq4_1_q8_row(std::string & s, int q0, int dreg, int dst_acc) {
    char b[1536];
    std::snprintf(b, sizeof(b),
        "  v_mov_b32_e32 v64, 0\n"
        "  v_and_b32_e32     v66, s60, v%d\n"
        "  v_lshrrev_b32_e32 v67, 4,   v%d\n"
        "  v_and_b32_e32     v67, s60, v67\n"
        "  v_dot4_i32_iu8 v64, v66, v16, v64 neg_lo:[1,1,0]\n"
        "  v_dot4_i32_iu8 v64, v67, v20, v64 neg_lo:[1,1,0]\n"
        "  v_and_b32_e32     v66, s60, v%d\n"
        "  v_lshrrev_b32_e32 v67, 4,   v%d\n"
        "  v_and_b32_e32     v67, s60, v67\n"
        "  v_dot4_i32_iu8 v64, v66, v17, v64 neg_lo:[1,1,0]\n"
        "  v_dot4_i32_iu8 v64, v67, v21, v64 neg_lo:[1,1,0]\n"
        "  v_and_b32_e32     v66, s60, v%d\n"
        "  v_lshrrev_b32_e32 v67, 4,   v%d\n"
        "  v_and_b32_e32     v67, s60, v67\n"
        "  v_dot4_i32_iu8 v64, v66, v18, v64 neg_lo:[1,1,0]\n"
        "  v_dot4_i32_iu8 v64, v67, v22, v64 neg_lo:[1,1,0]\n"
        "  v_and_b32_e32     v66, s60, v%d\n"
        "  v_lshrrev_b32_e32 v67, 4,   v%d\n"
        "  v_and_b32_e32     v67, s60, v67\n"
        "  v_dot4_i32_iu8 v64, v66, v19, v64 neg_lo:[1,1,0]\n"
        "  v_dot4_i32_iu8 v64, v67, v23, v64 neg_lo:[1,1,0]\n"
        "  v_cvt_f32_i32_e32 v64, v64\n"
        "  v_fma_f32         v64, v64, v24, v25\n"
        "  v_cvt_f32_f16_e32 v65, v%d\n"
        "  v_fmac_f32_e32    v%d, v64, v65\n",
        q0, q0, q0 + 1, q0 + 1, q0 + 2, q0 + 2, q0 + 3, q0 + 3,
        dreg, dst_acc);
    s += b;
}

// Helper: quantize FWHT-rotated wave32 values v[r0..r3] -> LDS at v_lds_base (+0,+32,+64,+96,+128).
// Uses s60=0x7fffffff, s61=0x3c010204, s62=0x42fe0000, s63=-127, s64=127, clobbers v[t0..t0+7], s_tmp.
inline void emit_q8_pq128_store_lds(std::string & s, int r0, int r1, int r2, int r3,
                                    int v_lds_base, int t0, int s_tmp) {
    char b[2048];
    std::snprintf(b, sizeof(b),
        "  v_and_b32_e32 v%d, s60, v%d\n"
        "  v_and_b32_e32 v%d, s60, v%d\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  v_and_b32_e32 v%d, s60, v%d\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  v_and_b32_e32 v%d, s60, v%d\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x401f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x201f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x101f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x081f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x041f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  v_mul_f32_e32 v%d, s61, v%d\n"
        "  v_rcp_f32_e32 v%d, v%d\n"
        "  v_mul_f32_e32 v%d, s62, v%d\n"
        "  v_cmp_lt_f32_e32 vcc_lo, 0, v%d\n"
        "  v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo\n",
        t0, r0, t0+1, r1, t0, t0, t0+1, t0+1, r2, t0, t0, t0+1, t0+1, r3, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+2, t0,           // d = amax / 127
        t0+3, t0,           // id = 127 / amax
        t0+3, t0+3,
        t0, t0+3, t0+3);
    s += b;
    const int rr[4] = { r0, r1, r2, r3 };
    for (int k = 0; k < 4; ++k) {
        std::snprintf(b, sizeof(b),
            "  v_mul_f32_e32 v%d, v%d, v%d\n"
            "  v_rndne_f32_e32 v%d, v%d\n"
            "  v_cvt_i32_f32_e32 v%d, v%d\n"
            "  v_min_i32_e32 v%d, s64, v%d\n"
            "  v_max_i32_e32 v%d, s63, v%d\n"
            "  ds_store_b8 v%d, v%d offset:%d\n",
            t0+4+k, rr[k], t0+3, t0+4+k, t0+4+k, t0+4+k, t0+4+k, t0+4+k, t0+4+k, t0+4+k, t0+4+k,
            v_lds_base, t0+4+k, k * 32);
        s += b;
    }
    std::snprintf(b, sizeof(b),
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x401f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x201f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x101f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x081f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x041f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  v_cvt_f32_i32_e32 v%d, v%d\n"
        "  v_mul_f32_e32 v%d, v%d, v%d\n"
        "  v_mul_f32_e32 v%d, 0xc0000000, v%d\n"
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
        "  s_and_saveexec_b32 s%d, vcc_lo\n"
        "  ds_store_b64 v%d, v[%d:%d] offset:128\n"
        "  s_mov_b32 exec_lo, s%d\n",
        t0+4, t0+4, t0+5, t0+6, t0+6, t0+7, t0+4, t0+4, t0+6,
        t0+5, t0+4, t0+4, t0+4, t0+5,
        t0+5, t0+4, t0+4, t0+4, t0+5,
        t0+5, t0+4, t0+4, t0+4, t0+5,
        t0+5, t0+4, t0+4, t0+4, t0+5,
        t0+5, t0+4, t0+4, t0+4, t0+5,
        t0+3, t0+4,
        t0+3, t0+3, t0+2,
        t0+3, t0+3,
        s_tmp, v_lds_base, t0+2, t0+3, s_tmp);
    s += b;
}

// Wave32 in-register FWHT-128 + quantize to q8_pq128 + coalesced global_store_b32 for 4 CONTIGUOUS floats/lane:
//   lane l (0..31) holds r0=x[4l+0], r1=x[4l+1], r2=x[4l+2], r3=x[4l+3].
//   Stores qs[128] at s_base + v_off (v_off = blk_byte_off + l*4) via 1 coalesced global_store_b32,
//   and lane 0 stores (d, neg8q) at s_base + v_off + 128 via global_store_b64.
// Clobbers: r0..r3, v[t0..t0+5] (6 VGPRs), s[sc0..sc0+4] (5 SGPRs).
inline void emit_fwht128_q8_pq_contig(std::string & s,
                                      int r0, int r1, int r2, int r3,
                                      int t0, int v_off, int lane_reg,
                                      int s_base, int sc0) {
    char b[4096];
    // Stage 1 (s=1) & Stage 2 (s=2) in-register!
    std::snprintf(b, sizeof(b),
        "  v_add_f32_e32 v%d, v%d, v%d\n"
        "  v_sub_f32_e32 v%d, v%d, v%d\n"
        "  v_add_f32_e32 v%d, v%d, v%d\n"
        "  v_sub_f32_e32 v%d, v%d, v%d\n"
        "  v_add_f32_e32 v%d, v%d, v%d\n"
        "  v_add_f32_e32 v%d, v%d, v%d\n"
        "  v_sub_f32_e32 v%d, v%d, v%d\n"
        "  v_sub_f32_e32 v%d, v%d, v%d\n",
        t0, r0, r1, t0+1, r0, r1, t0+2, r2, r3, t0+3, r2, r3,
        r0, t0, t0+2, r1, t0+1, t0+3, r2, t0, t0+2, r3, t0+1, t0+3);
    s += b;
    // Stages 3..7 (s=4,8,16,32,64) across wave32 lanes via ds_swizzle
    static const int kStride[5] = { 1, 2, 4, 8, 16 };
    static const char * kSw[5]  = { "0x041f", "0x081f", "0x101f", "0x201f", "0x401f" };
    for (int st = 0; st < 5; ++st) {
        std::snprintf(b, sizeof(b),
            "  v_and_b32_e32 v%d, %d, v%d\n"
            "  v_cmp_eq_u32_e32 vcc_lo, 0, v%d\n"
            "  ds_swizzle_b32 v%d, v%d offset:%s\n"
            "  ds_swizzle_b32 v%d, v%d offset:%s\n"
            "  ds_swizzle_b32 v%d, v%d offset:%s\n"
            "  ds_swizzle_b32 v%d, v%d offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v%d, v%d, v%d\n"
            "  v_sub_f32_e32 v%d, v%d, v%d\n"
            "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
            "  v_add_f32_e32 v%d, v%d, v%d\n"
            "  v_sub_f32_e32 v%d, v%d, v%d\n"
            "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
            "  v_add_f32_e32 v%d, v%d, v%d\n"
            "  v_sub_f32_e32 v%d, v%d, v%d\n"
            "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n"
            "  v_add_f32_e32 v%d, v%d, v%d\n"
            "  v_sub_f32_e32 v%d, v%d, v%d\n"
            "  v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo\n",
            t0+4, kStride[st], lane_reg, t0+4,
            t0, r0, kSw[st], t0+1, r1, kSw[st], t0+2, r2, kSw[st], t0+3, r3, kSw[st],
            t0+4, r0, t0,   r0, t0,   r0, r0, r0, t0+4,
            t0+4, r1, t0+1, r1, t0+1, r1, r1, r1, t0+4,
            t0+4, r2, t0+2, r2, t0+2, r2, r2, r2, t0+4,
            t0+4, r3, t0+3, r3, t0+3, r3, r3, r3, t0+4);
        s += b;
    }
    // Scale by 1/sqrt(128) = 0x3db504f3, find wave32 amax -> d(t0+4), id(t0+1), quantize + pack + store!
    std::snprintf(b, sizeof(b),
        "  v_mul_f32_e32 v%d, 0x3db504f3, v%d\n"
        "  v_mul_f32_e32 v%d, 0x3db504f3, v%d\n"
        "  v_mul_f32_e32 v%d, 0x3db504f3, v%d\n"
        "  v_mul_f32_e32 v%d, 0x3db504f3, v%d\n"
        "  s_mov_b32 s%d, 0x7fffffff\n"
        "  s_mov_b32 s%d, 0x3c010204\n"
        "  s_mov_b32 s%d, 0x42fe0000\n"
        "  s_mov_b32 s%d, -127\n"
        "  s_mov_b32 s%d, 127\n"
        "  v_and_b32_e32 v%d, s%d, v%d\n"
        "  v_and_b32_e32 v%d, s%d, v%d\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  v_and_b32_e32 v%d, s%d, v%d\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  v_and_b32_e32 v%d, s%d, v%d\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x401f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x201f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x101f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x081f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x041f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_max_f32_e32 v%d, v%d, v%d\n"
        "  v_mul_f32_e32 v%d, s%d, v%d\n"
        "  v_rcp_f32_e32 v%d, v%d\n"
        "  v_mul_f32_e32 v%d, s%d, v%d\n"
        "  v_cmp_lt_f32_e32 vcc_lo, 0, v%d\n"
        "  v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo\n",
        r0, r0, r1, r1, r2, r2, r3, r3,
        sc0, sc0+1, sc0+2, sc0+3, sc0+4,
        t0, sc0, r0, t0+1, sc0, r1, t0, t0, t0+1,
        t0+1, sc0, r2, t0, t0, t0+1, t0+1, sc0, r3, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+4, sc0+1, t0,          // d = amax / 127
        t0+1, t0,                 // id = 127 / amax
        t0+1, sc0+2, t0+1,
        t0, t0+1, t0+1);
    s += b;
    const int rr[4] = { r0, r1, r2, r3 };
    for (int k = 0; k < 4; ++k) {
        std::snprintf(b, sizeof(b),
            "  v_mul_f32_e32 v%d, v%d, v%d\n"
            "  v_rndne_f32_e32 v%d, v%d\n"
            "  v_cvt_i32_f32_e32 v%d, v%d\n"
            "  v_min_i32_e32 v%d, s%d, v%d\n"
            "  v_max_i32_e32 v%d, s%d, v%d\n",
            rr[k], rr[k], t0+1, rr[k], rr[k], rr[k], rr[k],
            rr[k], sc0+4, rr[k], rr[k], sc0+3, rr[k]);
        s += b;
    }
    std::snprintf(b, sizeof(b),
        "  v_and_b32_e32 v%d, 0xff, v%d\n"
        "  v_and_b32_e32 v%d, 0xff, v%d\n"
        "  v_lshl_or_b32 v%d, v%d, 8, v%d\n"
        "  v_and_b32_e32 v%d, 0xff, v%d\n"
        "  v_lshl_or_b32 v%d, v%d, 16, v%d\n"
        "  v_and_b32_e32 v%d, 0xff, v%d\n"
        "  v_lshl_or_b32 v%d, v%d, 24, v%d\n"
        "  global_store_b32 v%d, v%d, s[%d:%d]\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x401f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x201f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x101f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x081f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  ds_swizzle_b32 v%d, v%d offset:0x041f\n"
        "  s_waitcnt lgkmcnt(0)\n"
        "  v_add_nc_u32_e32 v%d, v%d, v%d\n"
        "  v_cvt_f32_i32_e32 v%d, v%d\n"
        "  v_mul_f32_e32 v%d, v%d, v%d\n"
        "  v_mul_f32_e32 v%d, 0xc0000000, v%d\n"
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v%d\n"
        "  s_and_saveexec_b32 s%d, vcc_lo\n"
        "  global_store_b64 v%d, v[%d:%d], s[%d:%d] offset:128\n"
        "  s_mov_b32 exec_lo, s%d\n",
        t0, r0, t0+1, r1, t0, t0+1, t0,
        t0+1, r2, t0, t0+1, t0,
        t0+1, r3, t0, t0+1, t0,
        v_off, t0, s_base, s_base+1,
        t0, r0, r1, t0+1, r2, r3, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+1, t0, t0, t0, t0+1,
        t0+5, t0,
        t0+5, t0+5, t0+4,
        t0+5, t0+5,
        lane_reg, sc0,
        v_off, t0+4, t0+5, s_base, s_base+1, sc0);
    s += b;
}

// 1. quantize_f32_to_q8_pq128: ka_quantize_q8_1_fast_t (wg=128, gx=div_ceil(n_blocks,4), gy=n_rows)
inline void append_quantize_f32_to_q8_pq128(std::string & s) {
    s += R"ASM(
.kernel quantize_f32_to_q8_pq128
  .workgroup_id x y
  .vgprs 16
  .sgprs 24
  .lds 0
  .kernarg_size 32
  .max_workgroup_size 128
  .arg by_value 0 32

  s_load_b128 s[4:7],  s[0:1], 0x0        ; x_va(4:5), y_va(6:7)
  s_load_b128 s[8:11], s[0:1], 0x10       ; n_blocks(8), x_stride(9), y_stride(10), n_rows(11)
  v_lshrrev_b32_e32 v14, 5, v0            ; wave_id (0..3)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s12, v14
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s13, s2, 2
  s_add_u32    s13, s13, s12              ; blk = tgid_x*4 + wave
  s_cmp_ge_u32 s13, s8
  s_cbranch_scc1 .Lq8pq_exit

  s_mul_i32    s14, s3, s9
  s_mul_hi_u32 s15, s3, s9
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15
  s_lshl_b32   s14, s13, 9                ; blk * 512 bytes
  s_lshr_b32   s15, s13, 23
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15

  s_mul_i32    s14, s3, s10
  s_mul_hi_u32 s15, s3, s10
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, s15
  s_mul_i32    s14, s13, 144              ; blk * 144 bytes
  s_mul_hi_u32 s15, s13, 144
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, s15

  v_lshlrev_b32_e32 v13, 4, v0            ; lane * 16 (4 contiguous floats)
  v_lshlrev_b32_e32 v12, 2, v0            ; lane * 4  (4 contiguous int8)
  global_load_b128 v[1:4], v13, s[4:5]
  s_waitcnt vmcnt(0)
)ASM";
    emit_fwht128_q8_pq_contig(s, 1, 2, 3, 4, 6, 12, 0, 6, 16);
    s += R"ASM(.Lq8pq_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 2. fwht128_f32_to_f32: ka_quantize_q8_1_fast_t (wg=128, gx=div_ceil(n_blocks,4), gy=n_rows)
inline void append_fwht128_f32_to_f32(std::string & s) {
    s += R"ASM(
.kernel fwht128_f32_to_f32
  .workgroup_id x y
  .vgprs 16
  .sgprs 24
  .lds 0
  .kernarg_size 32
  .max_workgroup_size 128
  .arg by_value 0 32

  s_load_b128 s[4:7],  s[0:1], 0x0        ; x_va(4:5), y_va(6:7)
  s_load_b128 s[8:11], s[0:1], 0x10       ; n_blocks(8), x_stride(9), y_stride(10), n_rows(11)
  v_lshrrev_b32_e32 v10, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s12, v10
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s13, s2, 2
  s_add_u32    s13, s13, s12
  s_cmp_ge_u32 s13, s8
  s_cbranch_scc1 .Lfwhtf_exit

  s_mul_i32    s14, s3, s9
  s_mul_hi_u32 s15, s3, s9
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15
  s_lshl_b32   s14, s13, 9
  s_lshr_b32   s15, s13, 23
  s_add_u32    s4,  s4, s14
  s_addc_u32   s5,  s5, s15

  s_mul_i32    s14, s3, s10
  s_mul_hi_u32 s15, s3, s10
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, s15
  s_lshl_b32   s14, s13, 9
  s_lshr_b32   s15, s13, 23
  s_add_u32    s6,  s6, s14
  s_addc_u32   s7,  s7, s15

  v_lshlrev_b32_e32 v11, 2, v0
  global_load_b32 v1, v11, s[4:5]
  global_load_b32 v2, v11, s[4:5] offset:128
  global_load_b32 v3, v11, s[4:5] offset:256
  global_load_b32 v4, v11, s[4:5] offset:384
  s_waitcnt vmcnt(0)
)ASM";
    emit_fwht128_wave32(s, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0);
    s += R"ASM(
  global_store_b32 v11, v1, s[6:7]
  global_store_b32 v11, v2, s[6:7] offset:128
  global_store_b32 v11, v3, s[6:7] offset:256
  global_store_b32 v11, v4, s[6:7] offset:384
.Lfwhtf_exit:
  s_endpgm
.end_kernel
)ASM";
}

// Shared double-buffered 2-row/wave body for mul_mat_w32_pq4_1_q8_r2, mul_mat_qkv3_pq4_1_q8_r2, mul_mat_glu_pq4_1_q8.
// Expects: s[8:9]=row0 ptr, s[10:11]=row1 ptr, s[34:35]=x_q8_pq ptr, s[30:31]=dst ptr,
//          s16=K_blk (K/128), s17=N, s28=r0, v0=lane(0..31).
inline void emit_pq4_1_q8_r2_body(std::string & s, const std::string & pfx, bool is_glu = false, bool has_scale_silu = false) {
    auto emit_load_x = [&]() {
        s +=
            "  global_load_b128 v[16:19], v9, s[34:35]\n"
            "  global_load_b128 v[20:23], v9, s[34:35] offset:64\n"
            "  global_load_b64  v[24:25], v8, s[34:35] offset:128\n";
    };
    auto emit_load_w = [&](int base) {
        char b[256];
        std::snprintf(b, sizeof(b),
            "  global_load_b128 v[%d:%d], v7, s[8:9]\n"
            "  global_load_u16  v%d,      v6, s[8:9]\n"
            "  global_load_b128 v[%d:%d], v7, s[10:11]\n"
            "  global_load_u16  v%d,      v6, s[10:11]\n",
            base, base + 3, base + 4,
            base + 8, base + 11, base + 12);
        s += b;
    };

    s +=
        "  v_mov_b32_e32 v1, 0\n"
        "  v_mov_b32_e32 v2, 0\n"
        "  v_mov_b32_e32 v10, 0\n"
        "  v_lshrrev_b32_e32 v3, 2, v0\n"         // blk_id (0..7)
        "  v_and_b32_e32     v4, 3, v0\n"         // sub (0..3)
        "  v_mul_lo_u32      v6, v3, 66\n"        // dr_off = blk_id * 66
        "  v_lshlrev_b32_e32 v7, 4, v4\n"         // sub * 16
        "  v_add_nc_u32_e32  v7, 2, v7\n"
        "  v_add_nc_u32_e32  v7, v6, v7\n"        // qs_off = blk_id*66 + 2 + sub*16
        "  v_mul_lo_u32      v8, v3, 144\n"       // x meta off = blk_id * 144
        "  v_lshlrev_b32_e32 v9, 4, v4\n"
        "  v_add_nc_u32_e32  v9, v8, v9\n"        // x_lo off = blk_id*144 + sub*16
        "  s_mov_b32 s60, 0x0f0f0f0f\n"
        "  s_lshr_b32 s56, s16, 3\n"              // n_full = K_blk / 8
        "  s_and_b32  s57, s16, 7\n"              // tail_blks = K_blk & 7
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "tail\n";

    // Prologue
    emit_load_x();
    emit_load_w(32);
    s +=
        "  s_sub_u32 s56, s56, 1\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "last_A\n"
        "  s_add_u32  s8,  s8,  528\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 528\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1152\n"
        "  s_addc_u32 s35, s35, 0\n";
    emit_load_w(48);

    s += pfx + "lp:\n"
        "  s_waitcnt vmcnt(4)\n";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    emit_pq4_1_q8_row(s, 40, 44, 2);
    emit_load_x();
    s +=
        "  s_sub_u32 s56, s56, 1\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "last_B\n"
        "  s_add_u32  s8,  s8,  528\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 528\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1152\n"
        "  s_addc_u32 s35, s35, 0\n";
    emit_load_w(32);
    s += "  s_waitcnt vmcnt(4)\n";
    emit_pq4_1_q8_row(s, 48, 52, 1);
    emit_pq4_1_q8_row(s, 56, 60, 2);
    emit_load_x();
    s +=
        "  s_sub_u32 s56, s56, 1\n"
        "  s_cmp_eq_u32 s56, 0\n"
        "  s_cbranch_scc1 " + pfx + "last_A\n"
        "  s_add_u32  s8,  s8,  528\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 528\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1152\n"
        "  s_addc_u32 s35, s35, 0\n";
    emit_load_w(48);
    s += "  s_branch " + pfx + "lp\n";

    s += pfx + "last_A:\n  s_waitcnt vmcnt(0)\n";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    emit_pq4_1_q8_row(s, 40, 44, 2);
    s +=
        "  s_add_u32  s8,  s8,  528\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 528\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1152\n"
        "  s_addc_u32 s35, s35, 0\n"
        "  s_branch " + pfx + "tail\n";

    s += pfx + "last_B:\n  s_waitcnt vmcnt(0)\n";
    emit_pq4_1_q8_row(s, 48, 52, 1);
    emit_pq4_1_q8_row(s, 56, 60, 2);
    s +=
        "  s_add_u32  s8,  s8,  528\n"
        "  s_addc_u32 s9,  s9,  0\n"
        "  s_add_u32  s10, s10, 528\n"
        "  s_addc_u32 s11, s11, 0\n"
        "  s_add_u32  s34, s34, 1152\n"
        "  s_addc_u32 s35, s35, 0\n";

    s += pfx + "tail:\n"
        "  s_cmp_eq_u32 s57, 0\n"
        "  s_cbranch_scc1 " + pfx + "reduce\n"
        "  s_sub_u32 s58, s57, 1\n"
        "  v_min_u32_e32 v11, s58, v3\n"
        "  v_mul_lo_u32      v6, v11, 66\n"
        "  v_lshlrev_b32_e32 v7, 4, v4\n"
        "  v_add_nc_u32_e32  v7, 2, v7\n"
        "  v_add_nc_u32_e32  v7, v6, v7\n"
        "  v_mul_lo_u32      v8, v11, 144\n"
        "  v_lshlrev_b32_e32 v9, 4, v4\n"
        "  v_add_nc_u32_e32  v9, v8, v9\n";
    emit_load_x();
    emit_load_w(32);
    s +=
        "  s_waitcnt vmcnt(0)\n"
        "  v_mov_b32_e32 v26, 0\n"
        "  v_mov_b32_e32 v27, 0\n";
    emit_pq4_1_q8_row(s, 32, 36, 26);
    emit_pq4_1_q8_row(s, 40, 44, 27);
    s +=
        "  v_cmp_gt_u32_e32 vcc_lo, s57, v3\n"
        "  v_cndmask_b32_e32 v26, 0, v26, vcc_lo\n"
        "  v_cndmask_b32_e32 v27, 0, v27, vcc_lo\n"
        "  v_add_f32_e32 v1, v1, v26\n"
        "  v_add_f32_e32 v2, v2, v27\n";

    s += pfx + "reduce:\n";
    static const char * kSw[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        s += "  ds_swizzle_b32 v64, v1 offset:"; s += kSw[st]; s += "\n";
        s += "  ds_swizzle_b32 v65, v2 offset:"; s += kSw[st]; s += "\n";
        s += "  s_waitcnt lgkmcnt(0)\n";
        s += "  v_add_f32_e32 v1, v1, v64\n";
        s += "  v_add_f32_e32 v2, v2, v65\n";
    }
    s += pfx + "store_out:\n"
        "  v_cmp_eq_u32_e32 vcc_lo, 0, v0\n"
        "  s_and_saveexec_b32 s40, vcc_lo\n"
        "  s_cbranch_execz " + pfx + "exit\n";
    if (is_glu) {
        s +=
            "  v_mul_f32_e32 v64, 0xbfb8aa3b, v1\n"
            "  v_exp_f32_e32 v64, v64\n"
            "  v_add_f32_e32 v64, 1.0, v64\n"
            "  v_rcp_f32_e32 v64, v64\n"
            "  v_mul_f32_e32 v1, v1, v64\n"
            "  v_mul_f32_e32 v1, v1, v2\n"
            "  global_store_b32 v10, v1, s[30:31]\n";
    } else {
        if (has_scale_silu) {
            s +=
                "  s_cmp_eq_u32 s23, 0\n"
                "  s_cbranch_scc1 " + pfx + "nosilu\n"
                "  v_mul_f32_e32 v1, s23, v1\n"
                "  v_mul_f32_e32 v2, s23, v2\n"
                "  v_mul_f32_e32 v64, 0xbfb8aa3b, v1\n"
                "  v_mul_f32_e32 v65, 0xbfb8aa3b, v2\n"
                "  v_exp_f32_e32 v64, v64\n"
                "  v_exp_f32_e32 v65, v65\n"
                "  v_add_f32_e32 v64, 0x3f800000, v64\n"
                "  v_add_f32_e32 v65, 0x3f800000, v65\n"
                "  v_rcp_f32_e32 v64, v64\n"
                "  v_rcp_f32_e32 v65, v65\n"
                "  v_mul_f32_e32 v1, v1, v64\n"
                "  v_mul_f32_e32 v2, v2, v65\n"
                + pfx + "nosilu:\n";
        }
        s +=
            "  s_add_u32 s25, s28, 1\n"
            "  s_cmp_lt_u32 s25, s17\n"
            "  s_cbranch_scc0 " + pfx + "st1\n"
            "  global_store_b64 v10, v[1:2], s[30:31]\n"
            "  s_branch " + pfx + "exit\n"
            + pfx + "st1:\n"
            "  global_store_b32 v10, v1, s[30:31]\n";
    }
    s += pfx + "exit:\n"
        "  s_endpgm\n"
        ".end_kernel\n";
}

// 3. mul_mat_w32_pq4_1_q8_r2: ka_mul_mat_vec4_t (wg=128, gx=div_ceil(N,8), gy=M, gz=B)
inline void append_mul_mat_w32_pq4_1_q8_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_1_q8_r2
  .workgroup_id x y z
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18
  s_load_b128 s[20:23], s[0:1], 0x20
  s_load_b128 s[40:43], s[0:1], 0x30
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmpq4r2_exit

  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM";
    emit_pq4_1_q8_r2_body(s, ".Lmmpq4r2_", false);
}

// 3b. mul_mat_w32_pq4_1_q8_r2_w1: ka_mul_mat_vec4_t (wg=32, gx=div_ceil(N,2), gy=M, gz=B)
//     1-wave/WG (2 rows/WG) for medium-N (N=128..256, e.g. hc_down K=8192 N=256): 128 WGs across 40 CUs,
//     100% active lanes, ZERO s_barrier, ZERO LDS, 2x fewer x reads, full double-buffered K-prefetch!
inline void append_mul_mat_w32_pq4_1_q8_r2_w1(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_1_q8_r2_w1
  .workgroup_id x y z
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 32
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18
  s_load_b128 s[20:23], s[0:1], 0x20
  s_load_b128 s[40:43], s[0:1], 0x30
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  1                ; r0 = tgid_x * 2
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmpq4r2w1_exit

  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM";
    emit_pq4_1_q8_r2_body(s, ".Lmmpq4r2w1_", false, true);
}

// 4. mul_mat_qkv3_pq4_1_q8_r2: ka_mul_mat_qkv3_t (wg=128, gx=g0+g1+g2)
inline void append_mul_mat_qkv3_pq4_1_q8_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_qkv3_pq4_1_q8_r2
  .workgroup_id x
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[4:7],   s[0:1], 0x0
  s_load_b128 s[8:11],  s[0:1], 0x10
  s_load_b128 s[12:15], s[0:1], 0x20
  s_load_b128 s[16:19], s[0:1], 0x30
  s_load_b128 s[20:23], s[0:1], 0x40
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_mov_b64  s[34:35], s[10:11]
  s_add_u32  s24, s19, 7
  s_lshr_b32 s24, s24, 3
  s_add_u32  s25, s20, 7
  s_lshr_b32 s25, s25, 3
  s_add_u32  s25, s24, s25

  s_cmp_lt_u32 s2, s24
  s_cbranch_scc1 .Lmmqkv3pq_sel0
  s_cmp_lt_u32 s2, s25
  s_cbranch_scc1 .Lmmqkv3pq_sel1
  s_mov_b64  s[30:31], s[16:17]
  s_mov_b32  s17,      s21
  s_sub_u32  s28,      s2, s25
  s_branch   .Lmmqkv3pq_go
.Lmmqkv3pq_sel0:
  s_mov_b64  s[8:9],   s[4:5]
  s_mov_b64  s[30:31], s[12:13]
  s_mov_b32  s17,      s19
  s_mov_b32  s28,      s2
  s_branch   .Lmmqkv3pq_go
.Lmmqkv3pq_sel1:
  s_mov_b64  s[8:9],   s[6:7]
  s_mov_b64  s[30:31], s[14:15]
  s_mov_b32  s17,      s20
  s_sub_u32  s28,      s2, s24

.Lmmqkv3pq_go:
  s_mov_b32    s16, s18
  s_mov_b32    s20, s22
  s_lshl_b32   s28, s28, 3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmqkv3pq_exit
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM";
    emit_pq4_1_q8_r2_body(s, ".Lmmqkv3pq_", false);
}

// 5. mul_mat_glu_pq4_1_q8: ka_mul_mat_glu_t (wg=128, gx=div_ceil(N,4), gy=M)
inline void append_mul_mat_glu_pq4_1_q8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_glu_pq4_1_q8
  .workgroup_id x y
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0       ; gate_va(8:9), up_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x10      ; src1_va(12:13), dst_va(14:15)
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(16), N(17), nb_g1(18), nb_u1(19)
  s_load_b64  s[20:21], s[0:1], 0x30      ; nb11(20), nb1(21)
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2
  s_add_u32    s28, s28, s29              ; r0 = tgid_x*4 + wave
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmglupq_exit

  s_mul_i32    s32, s3, s20
  s_mul_hi_u32 s33, s3, s20
  s_add_u32    s34, s12, s32
  s_addc_u32   s35, s13, s33

  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s28, s18
  s_mul_hi_u32 s33, s28, s18
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s28, s19
  s_mul_hi_u32 s33, s28, s19
  s_add_u32    s10, s10, s32
  s_addc_u32   s11, s11, s33
)ASM";
    emit_pq4_1_q8_r2_body(s, ".Lmmglupq_", true);
}

// 6. mul_mat_vec1_pq4_1_q8: ka_mul_mat_vec4_t (wg=128, gx=N, gy=M; s23=optional scale -> scale+silu)
inline void append_mul_mat_vec1_pq4_1_q8(std::string & s) {
    s += R"ASM(
.kernel mul_mat_vec1_pq4_1_q8
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 16
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18
  s_load_b128 s[20:23], s[0:1], 0x20      ; nb01(20), nb11(21), nb1(22), scale(23)
  v_lshrrev_b32_e32 v2, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v2
  s_waitcnt lgkmcnt(0)

  s_cmp_ge_u32 s2, s17
  s_cbranch_scc1 .Lmmv1pq_exit

  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33

  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s2, 2
  s_lshr_b32   s33, s2, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s2, s20
  s_mul_hi_u32 s33, s2, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

  ; Each wave starts at block wave*8, steps by 32 blocks (4096 elems: w+=2112, x+=4608)
  s_lshl_b32   s68, s29, 3                ; b_cur = wave * 8
  s_mul_i32    s32, s68, 66
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  0
  s_mul_i32    s32, s68, 144
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, 0

  v_mov_b32_e32     v1, 0
  v_mov_b32_e32     v10, 0
  v_lshrrev_b32_e32 v3, 2, v0
  v_and_b32_e32     v4, 3, v0
  v_mul_lo_u32      v6, v3, 66
  v_lshlrev_b32_e32 v7, 4, v4
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v8, v3, 144
  v_lshlrev_b32_e32 v9, 4, v4
  v_add_nc_u32_e32  v9, v8, v9
  s_mov_b32 s60, 0x0f0f0f0f

  s_add_u32 s69, s68, 8
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lmmv1pq_tail

  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
  global_load_b128 v[32:35], v7, s[8:9]
  global_load_u16  v36,      v6, s[8:9]
  s_waitcnt vmcnt(0)

.Lmmv1pq_loop:
  s_add_u32 s68, s68, 32
  s_add_u32 s69, s68, 8
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lmmv1pq_epi_A
  s_add_u32  s8,  s8,  2112
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 4608
  s_addc_u32 s35, s35, 0
  global_load_b128 v[48:51], v7, s[8:9]
  global_load_u16  v52,      v6, s[8:9]
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
  s_waitcnt vmcnt(0)

  s_add_u32 s68, s68, 32
  s_add_u32 s69, s68, 8
  s_cmp_gt_u32 s69, s16
  s_cbranch_scc1 .Lmmv1pq_epi_B
  s_add_u32  s8,  s8,  2112
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 4608
  s_addc_u32 s35, s35, 0
  global_load_b128 v[32:35], v7, s[8:9]
  global_load_u16  v36,      v6, s[8:9]
)ASM";
    emit_pq4_1_q8_row(s, 48, 52, 1);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
  s_waitcnt vmcnt(0)
  s_branch .Lmmv1pq_loop

.Lmmv1pq_epi_A:
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    s += R"ASM(  s_add_u32  s8,  s8,  2112
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 4608
  s_addc_u32 s35, s35, 0
  s_branch .Lmmv1pq_tail

.Lmmv1pq_epi_B:
)ASM";
    emit_pq4_1_q8_row(s, 48, 52, 1);
    s += R"ASM(  s_add_u32  s8,  s8,  2112
  s_addc_u32 s9,  s9,  0
  s_add_u32  s34, s34, 4608
  s_addc_u32 s35, s35, 0

.Lmmv1pq_tail:
  s_cmp_lt_u32 s68, s16
  s_cbranch_scc0 .Lmmv1pq_reduce
  s_sub_u32 s69, s16, s68
  s_sub_u32 s70, s69, 1
  v_min_u32_e32 v11, s70, v3
  v_mul_lo_u32      v6, v11, 66
  v_lshlrev_b32_e32 v7, 4, v4
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v8, v11, 144
  v_lshlrev_b32_e32 v9, 4, v4
  v_add_nc_u32_e32  v9, v8, v9
  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
  global_load_b128 v[32:35], v7, s[8:9]
  global_load_u16  v36,      v6, s[8:9]
  s_waitcnt vmcnt(0)
  v_mov_b32_e32 v12, 0
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 12);
    s += R"ASM(  v_cmp_gt_u32_e32 vcc_lo, s69, v3
  v_cndmask_b32_e32 v12, 0, v12, vcc_lo
  v_add_f32_e32 v1, v1, v12

.Lmmv1pq_reduce:
  ds_swizzle_b32 v64, v1 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  ds_swizzle_b32 v64, v1 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  ds_swizzle_b32 v64, v1 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  ds_swizzle_b32 v64, v1 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64
  ds_swizzle_b32 v64, v1 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v64

  v_lshlrev_b32_e32 v2, 2, v2
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s40, vcc_lo
  ds_store_b32 v2, v1
  s_mov_b32 exec_lo, s40
  s_waitcnt lgkmcnt(0)
  s_barrier

  s_cmp_eq_u32 s29, 0
  s_cbranch_scc0 .Lmmv1pq_exit
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s40, vcc_lo
  s_cbranch_execz .Lmmv1pq_exit
  ds_load_b128 v[64:67], v10
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v64, v64, v65
  v_add_f32_e32 v66, v66, v67
  v_add_f32_e32 v64, v64, v66
  s_cmp_eq_u32  s23, 0
  s_cbranch_scc1 .Lmmv1pq_st
  v_mul_f32_e32 v64, s23, v64
  v_mul_f32_e32 v65, 0xbfb8aa3b, v64
  v_exp_f32_e32 v65, v65
  v_add_f32_e32 v65, 0x3f800000, v65
  v_rcp_f32_e32 v65, v65
  v_mul_f32_e32 v64, v64, v65
.Lmmv1pq_st:
  global_store_b32 v10, v64, s[30:31]
.Lmmv1pq_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 7. hc_up_gate_mean_pq4_1_q8: ka_hc_up_gate_mean_t (wg=128, gx=div_ceil(n_embd,16), gy=nt)
//    K=256 (2 PQ4_1 blocks): waves 0..1 run in-register FWHT-128 on lo[256] -> lds[288] overlapped with DRAM weights!
//    4 streams (c=0..3) in parallel per wave32 (8 lanes/stream = 2 blocks * 4 lanes), 4 cols/wave = 16 cols/WG!
inline void append_hc_up_gate_mean_pq4_1_q8(std::string & s) {
    s += R"ASM(
.kernel hc_up_gate_mean_pq4_1_q8
  .workgroup_id x y
  .vgprs 72
  .sgprs 80
  .lds 288
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_up_va(8:9), lo_f32_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va(12:13), w_va(14:15)
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va(30:31)
  s_load_b128 s[16:19], s[0:1], 0x28      ; n_embd(16), nb01(17), lo_nb1(18), xn_nb1(19)
  s_load_b64  s[20:21], s[0:1], 0x38      ; dst_nb1(20), w_nb1(21)
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  ; 1) Waves 0..1 load lo_f32[0..127] and [128..255] into v[3:6]
  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lhcupq_skip_lold
  s_mul_i32    s32, s3, s18
  s_mul_hi_u32 s33, s3, s18
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_lshl_b32   s40, s29, 9                ; wave * 512 bytes
  s_add_u32    s34, s34, s40
  s_addc_u32   s35, s35, 0
  v_lshlrev_b32_e32 v2, 2, v0
  global_load_b32 v3, v2, s[34:35]
  global_load_b32 v4, v2, s[34:35] offset:128
  global_load_b32 v5, v2, s[34:35] offset:256
  global_load_b32 v6, v2, s[34:35] offset:384
.Lhcupq_skip_lold:

  ; 2) Compute j0 = tgid_x*16 + wave*4 and all DRAM addresses
  s_lshl_b32   s28, s2,  4
  s_lshl_b32   s36, s29, 2
  s_add_u32    s28, s28, s36              ; j0
  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32              ; w_vec ptr
  s_addc_u32   s45, s15, s33
  s_mul_i32    s32, s3, s19
  s_mul_hi_u32 s33, s3, s19
  s_add_u32    s22, s12, s32              ; xn ptr
  s_addc_u32   s23, s13, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s22, s22, s32
  s_addc_u32   s23, s23, s33
  s_mul_i32    s32, s3, s20
  s_mul_hi_u32 s33, s3, s20
  s_add_u32    s30, s30, s32              ; dst ptr
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s28, s17
  s_mul_hi_u32 s33, s28, s17
  s_add_u32    s8,  s8,  s32              ; w_up j0
  s_addc_u32   s9,  s9,  s33
  s_add_u32    s10, s8,  s17              ; w_up j1
  s_addc_u32   s11, s9,  0
  s_add_u32    s48, s10, s17              ; w_up j2
  s_addc_u32   s49, s11, 0
  s_add_u32    s50, s48, s17              ; w_up j3
  s_addc_u32   s51, s49, 0

  s_mul_i32         s38, s16, s17         ; n_embd * nb01
  v_lshrrev_b32_e32 v59, 3, v0            ; stream c (0..3)
  v_and_b32_e32     v60, 7, v0            ; q (0..7): q>>2 = blk (0..1), q&3 = sub (0..3)
  v_lshrrev_b32_e32 v61, 2, v60           ; blk (0..1)
  v_and_b32_e32     v62, 3, v60           ; sub (0..3)
  v_mul_lo_u32      v57, v59, s38         ; c * n_embd * nb01
  v_mul_lo_u32      v63, v61, 66          ; blk * 66
  v_add_nc_u32_e32  v57, v57, v63         ; dr_off
  v_lshlrev_b32_e32 v58, 4, v62           ; sub * 16
  v_add_nc_u32_e32  v58, 2, v58
  v_add_nc_u32_e32  v58, v57, v58         ; qs_off
  v_lshlrev_b32_e32 v61, 2, v59           ; c*4 for w_vec
  s_lshl_b32        s39, s16, 2
  v_mul_lo_u32      v62, v59, s39         ; c*n_embd*4 for xn

  ; Wait for lo_f32 (L2 hit!), then issue j0..j3 + xn + w_vec ALL BEFORE FWHT+LDS quantize!
  ; Wait: j0=v[32:36], j1=v[40:44], j2=v[48:52], xn=v[26:29], w_vec=v30, j3 after j0!
  ; Even simpler: j0=v[32:36], j1=v[40:44], j2=v[48:52], xn=v[26:29], w_vec=v30 -> 9 loads in flight!
  s_waitcnt vmcnt(0)
  global_load_b128 v[32:35], v58, s[8:9]
  global_load_u16  v36,      v57, s[8:9]
  global_load_b128 v[40:43], v58, s[10:11]
  global_load_u16  v44,      v57, s[10:11]
  global_load_b128 v[48:51], v58, s[48:49]
  global_load_u16  v52,      v57, s[48:49]
  global_load_b128 v[26:29], v62, s[22:23] ; xn[c, j0..j3]
  global_load_b32  v30,      v61, s[44:45] ; w_vec[c]

  ; 3) Waves 0..1 run in-register FWHT-128 + store q8_pq128 -> lds[wave*144] OVERLAPPED with DRAM fetches!
  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lhcupq_after_q
)ASM";
    emit_fwht128_wave32(s, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0);
    s += R"ASM(
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
  s_mul_i32 s41, s29, 144
  v_add_nc_u32_e32 v7, s41, v0            ; lds_base + lane
)ASM";
    emit_q8_pq128_store_lds(s, 3, 4, 5, 6, 7, 8, 42);
    s += R"ASM(  s_waitcnt lgkmcnt(0)
.Lhcupq_after_q:
  s_barrier

  ; 4) Load lo_q8_pq from LDS into v[16:25]
  v_lshrrev_b32_e32 v8, 2, v60            ; blk (0..1)
  v_and_b32_e32     v9, 3, v60            ; sub (0..3)
  v_mul_lo_u32      v8, v8, 144
  v_lshlrev_b32_e32 v9, 4, v9
  v_add_nc_u32_e32  v9, v8, v9
  ds_load_b128 v[16:19], v9
  ds_load_b128 v[20:23], v9 offset:64
  ds_load_b64  v[24:25], v8 offset:128

  s_mov_b32 s60, 0x0f0f0f0f
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(6)                      ; j0 ready!
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    s += R"ASM(  global_load_b128 v[32:35], v58, s[50:51] ; j3
  global_load_u16  v36,      v57, s[50:51]
  s_waitcnt vmcnt(6)                      ; j1 ready!
)ASM";
    emit_pq4_1_q8_row(s, 40, 44, 2);
    s += "  s_waitcnt vmcnt(4)\n";        // j2 ready!
    emit_pq4_1_q8_row(s, 48, 52, 3);
    s += "  s_waitcnt vmcnt(0)\n";        // xn, w_vec, j3 ready!
    emit_pq4_1_q8_row(s, 32, 36, 4);

    static const char * kSwH1[3] = { "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 3; ++st) {
        char sb[512];
        std::snprintf(sb, sizeof(sb),
            "  ds_swizzle_b32 v32, v1 offset:%s\n"
            "  ds_swizzle_b32 v33, v2 offset:%s\n"
            "  ds_swizzle_b32 v34, v3 offset:%s\n"
            "  ds_swizzle_b32 v35, v4 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v32\n"
            "  v_add_f32_e32 v2, v2, v33\n"
            "  v_add_f32_e32 v3, v3, v34\n"
            "  v_add_f32_e32 v4, v4, v35\n",
            kSwH1[st], kSwH1[st], kSwH1[st], kSwH1[st]);
        s += sb;
    }
    s += R"ASM(  ; sigmoid(v1..v4) * w_vec(v30) * xn(v26..v29)
  v_mul_f32_e32 v1, 0xbfb8aa3b, v1
  v_mul_f32_e32 v2, 0xbfb8aa3b, v2
  v_mul_f32_e32 v3, 0xbfb8aa3b, v3
  v_mul_f32_e32 v4, 0xbfb8aa3b, v4
  v_exp_f32_e32 v1, v1
  v_exp_f32_e32 v2, v2
  v_exp_f32_e32 v3, v3
  v_exp_f32_e32 v4, v4
  v_add_f32_e32 v1, 0x3f800000, v1
  v_add_f32_e32 v2, 0x3f800000, v2
  v_add_f32_e32 v3, 0x3f800000, v3
  v_add_f32_e32 v4, 0x3f800000, v4
  v_rcp_f32_e32 v1, v1
  v_rcp_f32_e32 v2, v2
  v_rcp_f32_e32 v3, v3
  v_rcp_f32_e32 v4, v4
  v_mul_f32_e32 v1, v1, v30
  v_mul_f32_e32 v2, v2, v30
  v_mul_f32_e32 v3, v3, v30
  v_mul_f32_e32 v4, v4, v30
  v_mul_f32_e32 v1, v1, v26
  v_mul_f32_e32 v2, v2, v27
  v_mul_f32_e32 v3, v3, v28
  v_mul_f32_e32 v4, v4, v29

  ds_swizzle_b32 v32, v1 offset:0x401f
  ds_swizzle_b32 v33, v2 offset:0x401f
  ds_swizzle_b32 v34, v3 offset:0x401f
  ds_swizzle_b32 v35, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v33
  v_add_f32_e32 v3, v3, v34
  v_add_f32_e32 v4, v4, v35
  ds_swizzle_b32 v32, v1 offset:0x201f
  ds_swizzle_b32 v33, v2 offset:0x201f
  ds_swizzle_b32 v34, v3 offset:0x201f
  ds_swizzle_b32 v35, v4 offset:0x201f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v33
  v_add_f32_e32 v3, v3, v34
  v_add_f32_e32 v4, v4, v35

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s42, vcc_lo
  s_cbranch_execz .Lhcupq_exit
  v_mov_b32_e32 v32, 0
  global_store_b128 v32, v[1:4], s[30:31]
.Lhcupq_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 7b. hc_up_gate_mean_pq4_1_q8_q8out: ka_hc_up_gate_mean_t (wg=512, gx=div_ceil(n_embd,128), gy=nt)
//     COALESCED 528-byte-burst mapping: each wave32 reads 4 CONTIGUOUS rows (j0..j3 = 528 B!) of ONE stream c at a time!
//     16 waves/WG x 8 cols/wave = 128 cols/WG; Wave 0 writes q8_pq128 & Wave 1 writes q8_1_fast in parallel!
inline void append_hc_up_gate_mean_pq4_1_q8_q8out(std::string & s) {
    auto emit_stream_acc = [&](int q0, int dreg, int s_w, int v_xn, bool first) {
        char sb[1024];
        s += "  v_mov_b32_e32 v2, 0\n";
        emit_pq4_1_q8_row(s, q0, dreg, 2);
        static const char * kSw[3] = { "0x101f", "0x081f", "0x041f" };
        for (int st = 0; st < 3; ++st) {
            std::snprintf(sb, sizeof(sb),
                "  ds_swizzle_b32 v5, v2 offset:%s\n"
                "  s_waitcnt lgkmcnt(0)\n"
                "  v_add_f32_e32 v2, v2, v5\n", kSw[st]);
            s += sb;
        }
        std::snprintf(sb, sizeof(sb),
            "  v_mul_f32_e32 v2, 0xbfb8aa3b, v2\n"
            "  v_exp_f32_e32 v2, v2\n"
            "  v_add_f32_e32 v2, 0x3f800000, v2\n"
            "  v_rcp_f32_e32 v2, v2\n"
            "  v_mul_f32_e32 v2, s%d, v2\n"
            "  %s v1, v2, v%d\n",
            s_w, first ? "v_mul_f32_e32" : "v_fmac_f32_e32", v_xn);
        s += sb;
    };

    s += R"ASM(
.kernel hc_up_gate_mean_pq4_1_q8_q8out
  .workgroup_id x y
  .vgprs 72
  .sgprs 80
  .lds 1024
  .kernarg_size 96
  .max_workgroup_size 512
  .arg by_value 0 96

  s_load_b128 s[8:11],  s[0:1], 0x0       ; w_up_va(8:9), lo_f32_va(10:11)
  s_load_b128 s[12:15], s[0:1], 0x10      ; xn_va(12:13), w_va(14:15)
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va(30:31)
  s_load_b128 s[16:19], s[0:1], 0x28      ; n_embd(16), nb01(17), lo_nb1(18), xn_nb1(19)
  s_load_b64  s[20:21], s[0:1], 0x38      ; dst_nb1(20), w_nb1(21)
  v_lshrrev_b32_e32 v1, 5, v0             ; wave (0..15)
  v_and_b32_e32     v0, 31, v0            ; lane (0..31)
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lhcupqf_skip_lold
  s_mul_i32    s32, s3, s18
  s_mul_hi_u32 s33, s3, s18
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_lshl_b32   s40, s29, 9
  s_add_u32    s34, s34, s40
  s_addc_u32   s35, s35, 0
  v_lshlrev_b32_e32 v2, 2, v0
  global_load_b32 v3, v2, s[34:35]
  global_load_b32 v4, v2, s[34:35] offset:128
  global_load_b32 v5, v2, s[34:35] offset:256
  global_load_b32 v6, v2, s[34:35] offset:384
.Lhcupqf_skip_lold:

  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s44, s14, s32
  s_addc_u32   s45, s15, s33
  s_load_b128  s[56:59], s[44:45], 0x0    ; w_vec[0..3] in SGPRs!

  s_lshl_b32   s28, s2,  7                ; tgid_x * 128
  s_lshl_b32   s36, s29, 3                ; wave * 8
  s_add_u32    s28, s28, s36              ; j0

  s_mul_i32    s32, s3, s19
  s_mul_hi_u32 s33, s3, s19
  s_add_u32    s22, s12, s32
  s_addc_u32   s23, s13, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s22, s22, s32
  s_addc_u32   s23, s23, s33              ; xn stream 0
  s_lshl_b32   s39, s16, 2                ; n_embd * 4
  s_add_u32    s62, s22, s39
  s_addc_u32   s63, s23, 0                ; xn stream 1
  s_add_u32    s64, s62, s39
  s_addc_u32   s65, s63, 0                ; xn stream 2
  s_add_u32    s66, s64, s39
  s_addc_u32   s67, s65, 0                ; xn stream 3

  s_mul_i32    s32, s3, s20
  s_mul_hi_u32 s33, s3, s20
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s28, s17
  s_mul_hi_u32 s33, s28, s17
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33              ; w_up stream 0
  s_mul_i32    s38, s16, s17              ; n_embd * nb01 (stream stride)
  s_add_u32    s10, s8,  s38
  s_addc_u32   s11, s9,  0                ; w_up stream 1
  s_add_u32    s48, s10, s38
  s_addc_u32   s49, s11, 0                ; w_up stream 2
  s_add_u32    s50, s48, s38
  s_addc_u32   s51, s49, 0                ; w_up stream 3

  v_lshrrev_b32_e32 v59, 3, v0            ; rl (0..3)
  v_and_b32_e32     v60, 7, v0            ; q (0..7)
  v_lshrrev_b32_e32 v61, 2, v60           ; blk (0..1)
  v_and_b32_e32     v62, 3, v60           ; sub (0..3)
  v_mul_lo_u32      v57, v59, s17         ; rl * nb01 (132)
  v_mul_lo_u32      v63, v61, 66          ; blk * 66
  v_add_nc_u32_e32  v57, v57, v63         ; dr_off (528 B contiguous!)
  v_lshlrev_b32_e32 v58, 4, v62           ; sub * 16
  v_add_nc_u32_e32  v58, 2, v58
  v_add_nc_u32_e32  v58, v57, v58         ; qs_off (528 B contiguous!)
  v_lshlrev_b32_e32 v62, 2, v59           ; rl * 4

  s_waitcnt vmcnt(0)
  global_load_b32  v26, v62, s[22:23]
  global_load_b32  v27, v62, s[62:63]
  global_load_b32  v28, v62, s[64:65]
  global_load_b32  v29, v62, s[66:67]
  global_load_b128 v[32:35], v58, s[8:9]
  global_load_u16  v36,      v57, s[8:9]
  global_load_b128 v[40:43], v58, s[10:11]
  global_load_u16  v44,      v57, s[10:11]
  global_load_b128 v[48:51], v58, s[48:49]
  global_load_u16  v52,      v57, s[48:49]

  s_cmp_lt_u32 s29, 2
  s_cbranch_scc0 .Lhcupqf_after_q
)ASM";
    emit_fwht128_wave32(s, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0);
    s += R"ASM(
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
  s_mul_i32 s41, s29, 144
  v_add_nc_u32_e32 v7, s41, v0
)ASM";
    emit_q8_pq128_store_lds(s, 3, 4, 5, 6, 7, 8, 42);
    s += R"ASM(  s_waitcnt lgkmcnt(0)
  s_add_u32    s62, s22, s39
  s_addc_u32   s63, s23, 0
  s_add_u32    s64, s62, s39
  s_addc_u32   s65, s63, 0
.Lhcupqf_after_q:
  s_barrier

  v_lshrrev_b32_e32 v8, 2, v60
  v_and_b32_e32     v9, 3, v60
  v_mul_lo_u32      v8, v8, 144
  v_lshlrev_b32_e32 v9, 4, v9
  v_add_nc_u32_e32  v9, v8, v9
  ds_load_b128 v[16:19], v9
  ds_load_b128 v[20:23], v9 offset:64
  ds_load_b64  v[24:25], v8 offset:128

  s_mov_b32 s60, 0x0f0f0f0f
  s_lshl_b32 s46, s17, 2
  s_lshl_b32 s47, s29, 5
  v_mov_b32_e32 v68, s47
  s_waitcnt lgkmcnt(0)

  ; ---- Pass 0: j0..j3 ----
  s_waitcnt vmcnt(4)
)ASM";
    emit_stream_acc(32, 36, 56, 26, true);
    s += R"ASM(  global_load_b128 v[32:35], v58, s[50:51]
  global_load_u16  v36,      v57, s[50:51]
  s_waitcnt vmcnt(4)
)ASM";
    emit_stream_acc(40, 44, 57, 27, false);
    s += R"ASM(  s_add_u32  s8,  s8,  s46
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, s46
  s_addc_u32 s11, s11, 0
  s_add_u32  s48, s48, s46
  s_addc_u32 s49, s49, 0
  s_add_u32  s50, s50, s46
  s_addc_u32 s51, s51, 0
  global_load_b128 v[40:43], v58, s[8:9]
  global_load_u16  v44,      v57, s[8:9]
  s_waitcnt vmcnt(4)
)ASM";
    emit_stream_acc(48, 52, 58, 28, false);
    s += R"ASM(  global_load_b128 v[48:51], v58, s[10:11]
  global_load_u16  v52,      v57, s[10:11]
  s_waitcnt vmcnt(4)
)ASM";
    emit_stream_acc(32, 36, 59, 29, false);
    s += R"ASM(  global_load_b32  v26, v62, s[22:23] offset:16
  global_load_b32  v27, v62, s[62:63] offset:16
  global_load_b32  v28, v62, s[64:65] offset:16
  global_load_b32  v29, v62, s[66:67] offset:16
  global_load_b128 v[32:35], v58, s[48:49]
  global_load_u16  v36,      v57, s[48:49]

  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v62, v1, s[30:31]
  v_add_nc_u32_e32 v3, v68, v62
  ds_store_b32 v3, v1 offset:512
  s_mov_b32 exec_lo, s42

  ; ---- Pass 1: j4..j7 ----
  s_waitcnt vmcnt(2)
)ASM";
    emit_stream_acc(40, 44, 56, 26, true);
    s += R"ASM(  global_load_b128 v[40:43], v58, s[50:51]
  global_load_u16  v44,      v57, s[50:51]
)ASM";
    emit_stream_acc(48, 52, 57, 27, false);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_stream_acc(32, 36, 58, 28, false);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_stream_acc(40, 44, 59, 29, false);

    s += R"ASM(  s_load_b64   s[46:47], s[0:1], 0x40
  s_load_b32   s52,      s[0:1], 0x48
  v_cmp_eq_u32_e32 vcc_lo, 0, v60
  s_and_saveexec_b32 s42, vcc_lo
  global_store_b32 v62, v1, s[30:31] offset:16
  v_add_nc_u32_e32 v3, v68, v62
  ds_store_b32 v3, v1 offset:528
  s_mov_b32 exec_lo, s42
  s_waitcnt lgkmcnt(0)
  s_or_b32     s44, s46, s47
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lhcupqf_exit
  s_barrier
  s_cmp_eq_u32 s29, 0
  s_cbranch_scc1 .Lhcupqf_w0
  s_cmp_eq_u32 s29, 1
  s_cbranch_scc0 .Lhcupqf_exit

  s_load_b64   s[46:47], s[0:1], 0x50
  s_load_b32   s52,      s[0:1], 0x58
  s_waitcnt lgkmcnt(0)
  s_or_b32     s44, s46, s47
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lhcupqf_exit
  s_mul_i32    s44, s3, s52
  s_mul_hi_u32 s45, s3, s52
  s_add_u32    s46, s46, s44
  s_addc_u32   s47, s47, s45
  s_mul_i32    s44, s2, 192
  s_mul_hi_u32 s45, s2, 192
  s_add_u32    s46, s46, s44
  s_addc_u32   s47, s47, s45
  v_lshlrev_b32_e32 v1, 4, v0
  ds_load_b128 v[4:7], v1 offset:512
  v_lshrrev_b32_e32 v18, 3, v0
  v_mul_lo_u32      v18, v18, 48
  v_and_b32_e32     v19, 7, v0
  v_lshl_add_u32    v18, v19, 2, v18
  s_mov_b32 s54, 0x7fffffff
  s_mov_b32 s55, 0x3c010204
  s_mov_b32 s56, 0x42fe0000
  s_mov_b32 s57, -127
  s_mov_b32 s58, 127
  s_waitcnt lgkmcnt(0)
  v_and_b32_e32 v8, s54, v4
  v_and_b32_e32 v9, s54, v5
  v_max_f32_e32 v8, v8, v9
  v_and_b32_e32 v9, s54, v6
  v_max_f32_e32 v8, v8, v9
  v_and_b32_e32 v9, s54, v7
  v_max_f32_e32 v8, v8, v9
  ds_swizzle_b32 v9, v8 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v8, v8, v9
  ds_swizzle_b32 v9, v8 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v8, v8, v9
  ds_swizzle_b32 v9, v8 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_max_f32_e32 v8, v8, v9
  v_mul_f32_e32 v12, s55, v8
  v_rcp_f32_e32 v9, v8
  v_mul_f32_e32 v9, s56, v9
  v_cmp_lt_f32_e32 vcc_lo, 0, v8
  v_cndmask_b32_e32 v9, 0, v9, vcc_lo
  v_mul_f32_e32 v4, v4, v9
  v_mul_f32_e32 v5, v5, v9
  v_mul_f32_e32 v6, v6, v9
  v_mul_f32_e32 v7, v7, v9
  v_rndne_f32_e32 v4, v4
  v_rndne_f32_e32 v5, v5
  v_rndne_f32_e32 v6, v6
  v_rndne_f32_e32 v7, v7
  v_cvt_i32_f32_e32 v4, v4
  v_cvt_i32_f32_e32 v5, v5
  v_cvt_i32_f32_e32 v6, v6
  v_cvt_i32_f32_e32 v7, v7
  v_min_i32_e32 v4, s58, v4
  v_min_i32_e32 v5, s58, v5
  v_min_i32_e32 v6, s58, v6
  v_min_i32_e32 v7, s58, v7
  v_max_i32_e32 v4, s57, v4
  v_max_i32_e32 v5, s57, v5
  v_max_i32_e32 v6, s57, v6
  v_max_i32_e32 v7, s57, v7
  v_and_b32_e32 v13, 0xff, v4
  v_and_b32_e32 v14, 0xff, v5
  v_lshl_or_b32 v13, v14, 8, v13
  v_and_b32_e32 v14, 0xff, v6
  v_lshl_or_b32 v13, v14, 16, v13
  v_and_b32_e32 v14, 0xff, v7
  v_lshl_or_b32 v13, v14, 24, v13
  global_store_b32 v18, v13, s[46:47]
  v_add_nc_u32_e32 v13, v4, v5
  v_add_nc_u32_e32 v14, v6, v7
  v_add_nc_u32_e32 v13, v13, v14
  ds_swizzle_b32 v14, v13 offset:0x081f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v13, v13, v14
  ds_swizzle_b32 v14, v13 offset:0x041f
  s_waitcnt lgkmcnt(0)
  v_add_nc_u32_e32 v13, v13, v14
  v_cvt_f32_i32_e32 v13, v13
  v_mul_f32_e32 v13, v13, v12
  ds_swizzle_b32 v14, v13 offset:0x101f
  s_waitcnt lgkmcnt(0)
  v_add_f32_e32 v15, v13, v14
  v_and_b32_e32 v8, 7, v0
  v_cmp_eq_u32_e32 vcc_lo, 0, v8
  s_and_saveexec_b32 s59, vcc_lo
  global_store_b128 v18, v[12:15], s[46:47] offset:32
  s_mov_b32 exec_lo, s59
  s_branch .Lhcupqf_exit

.Lhcupqf_w0:
  s_mul_i32    s44, s3, s52
  s_mul_hi_u32 s45, s3, s52
  s_add_u32    s46, s46, s44
  s_addc_u32   s47, s47, s45
  s_mul_i32    s44, s2, 144
  s_mul_hi_u32 s45, s2, 144
  s_add_u32    s46, s46, s44
  s_addc_u32   s47, s47, s45
  v_lshlrev_b32_e32 v1,  4, v0
  v_lshlrev_b32_e32 v12, 2, v0
  ds_load_b128 v[4:7], v1 offset:512
  s_waitcnt lgkmcnt(0)
)ASM";
    emit_fwht128_q8_pq_contig(s, 4, 5, 6, 7, 16, 12, 0, 46, 54);
    s += R"ASM(.Lhcupqf_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 8. mul_mat_w32_pq4_1_k512_r4_lds (upgraded to 8 rows/wave = 32 rows/WG, gx=div_ceil(N,32), full 4-pair prefetch at .vgprs 72!)
inline void append_mul_mat_w32_pq4_1_k512_r4_lds(std::string & s) {
    s += R"ASM(
.kernel mul_mat_w32_pq4_1_k512_r4_lds
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 576
  .kernarg_size 64
  .max_workgroup_size 128
  .arg by_value 0 64

  s_load_b128 s[8:11],  s[0:1], 0x0
  s_load_b64  s[14:15], s[0:1], 0x10
  s_load_b64  s[16:17], s[0:1], 0x18
  s_load_b128 s[20:23], s[0:1], 0x20
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_mul_i32    s32, s3, s21
  s_mul_hi_u32 s33, s3, s21
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_lshl_b32   s40, s29, 9
  s_add_u32    s34, s34, s40
  s_addc_u32   s35, s35, 0
  v_lshlrev_b32_e32 v2, 2, v0
  global_load_b32 v40, v2, s[34:35]
  global_load_b32 v41, v2, s[34:35] offset:128
  global_load_b32 v42, v2, s[34:35] offset:256
  global_load_b32 v43, v2, s[34:35] offset:384

  s_lshl_b32   s28, s2,  5
  s_lshl_b32   s32, s29, 3
  s_add_u32    s28, s28, s32
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_lshl_b32   s32, s20, 1
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  0
  s_add_u32    s70, s10, s32
  s_addc_u32   s71, s11, 0
  s_add_u32    s72, s70, s32
  s_addc_u32   s73, s71, 0

  v_lshrrev_b32_e32 v14, 2, v0
  v_and_b32_e32     v13, 3, v0
  v_and_b32_e32     v11, 3, v14
  v_lshrrev_b32_e32 v12, 2, v14
  v_mul_lo_u32      v69, v11, 66
  v_mul_lo_u32      v12, v12, s20
  v_add_nc_u32_e32  v69, v69, v12
  v_lshlrev_b32_e32 v70, 4, v13
  v_add_nc_u32_e32  v70, 2, v70
  v_add_nc_u32_e32  v70, v69, v70

  s_waitcnt vmcnt(0)
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmk5pq_skip_w1
  global_load_b128 v[32:35], v70, s[8:9]
  global_load_u16  v36,      v69, s[8:9]
  global_load_b128 v[48:51], v70, s[10:11]
  global_load_u16  v52,      v69, s[10:11]
  global_load_b128 v[56:59], v70, s[70:71]
  global_load_u16  v60,      v69, s[70:71]
.Lmmk5pq_skip_w1:

)ASM";
    emit_fwht128_wave32(s, 40, 41, 42, 43, 1, 2, 3, 4, 5, 0);
    s += R"ASM(
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
  s_mul_i32 s41, s29, 144
  v_add_nc_u32_e32 v68, s41, v0
)ASM";
    emit_q8_pq128_store_lds(s, 40, 41, 42, 43, 68, 1, 42);
    s += R"ASM(
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmk5pq_skip_w2
  global_load_b128 v[40:43], v70, s[72:73]
  global_load_u16  v44,      v69, s[72:73]
.Lmmk5pq_skip_w2:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmk5pq_exit

  v_mul_lo_u32      v8, v11, 144
  v_lshlrev_b32_e32 v9, 4, v13
  v_add_nc_u32_e32  v9, v8, v9
  ds_load_b128 v[16:19], v9
  ds_load_b128 v[20:23], v9 offset:64
  ds_load_b64  v[24:25], v8 offset:128

  s_mov_b32 s60, 0x0f0f0f0f
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(6)
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    s += "  s_waitcnt vmcnt(4)\n";
    emit_pq4_1_q8_row(s, 48, 52, 2);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_pq4_1_q8_row(s, 56, 60, 3);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_1_q8_row(s, 40, 44, 4);

    static const char * kSwK5[4] = { "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 4; ++st) {
        char sb[512];
        std::snprintf(sb, sizeof(sb),
            "  ds_swizzle_b32 v32, v1 offset:%s\n"
            "  ds_swizzle_b32 v33, v2 offset:%s\n"
            "  ds_swizzle_b32 v34, v3 offset:%s\n"
            "  ds_swizzle_b32 v35, v4 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v32\n"
            "  v_add_f32_e32 v2, v2, v33\n"
            "  v_add_f32_e32 v3, v3, v34\n"
            "  v_add_f32_e32 v4, v4, v35\n",
            kSwK5[st], kSwK5[st], kSwK5[st], kSwK5[st]);
        s += sb;
    }
    s += R"ASM(  ds_swizzle_b32 v8,  v1 offset:0x401f
  ds_swizzle_b32 v9,  v2 offset:0x401f
  ds_swizzle_b32 v10, v3 offset:0x401f
  ds_swizzle_b32 v11, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v32, v1
  v_mov_b32_e32 v33, v8
  v_mov_b32_e32 v34, v2
  v_mov_b32_e32 v35, v9
  v_mov_b32_e32 v36, v3
  v_mov_b32_e32 v37, v10
  v_mov_b32_e32 v38, v4
  v_mov_b32_e32 v39, v11
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmk5pq_exit
  v_mov_b32_e32 v14, 0
  global_store_b128 v14, v[32:35], s[30:31]
  global_store_b128 v14, v[36:39], s[30:31] offset:16
.Lmmk5pq_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 9. mul_mat_id_glu_w32_pq4_1_q8_bias_se_r2: ka_mul_mat_id_glu_q4k_bias_se_t (wg=128, gx=div_ceil(N,4), gy=n_used)
//    1 gate + 1 up = 2 rows/wave (4 outputs/WG), full double-buffered K-prefetch! Supports PQ4_1 base & PQ4_1 SE + F32/F16 bias!
inline void append_mul_mat_id_glu_w32_pq4_1_q8_bias_se_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_glu_w32_pq4_1_q8_bias_se_r2
  .workgroup_id x y
  .vgprs 72
  .sgprs 80
  .lds 0
  .kernarg_size 144
  .max_workgroup_size 128
  .arg by_value 0 144

  s_load_b128 s[8:11],  s[0:1], 0x0       ; gate_va(8:9), up_va(10:11)
  s_load_b64  s[34:35], s[0:1], 0x10      ; src1_q8_pq_va(34:35)
  s_load_b64  s[36:37], s[0:1], 0x18      ; ids_va(36:37)
  s_load_b64  s[30:31], s[0:1], 0x20      ; dst_va(30:31)
  s_load_b64  s[32:33], s[0:1], 0x28      ; gbias_va(32:33)
  s_load_b128 s[48:51], s[0:1], 0x30      ; ubias_va(48:49), seids_va(50:51)
  s_load_b128 s[52:55], s[0:1], 0x40      ; se_gate_va(52:53), se_up_va(54:55)
  s_load_b128 s[16:19], s[0:1], 0x50      ; K_blk(16), N(17), n_expert(18), n_x(19)
  s_load_b128 s[20:23], s[0:1], 0x60      ; nb01(20), nb02(21), nb11(22), ids_nb0(23)
  s_load_b128 s[24:27], s[0:1], 0x70      ; dst_nb1(24), dst_nb2(25), bias_nb1(26), n_se_flags(27)
  s_load_b64  s[40:41], s[0:1], 0x80      ; se_nb1(40), se_nb2(41)
  v_lshrrev_b32_e32 v15, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v15
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2, 2
  s_add_u32    s28, s28, s29              ; r0 = tgid_x*4 + wave
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidglupq_exit

  s_mul_i32    s46, s3, s24
  s_mul_hi_u32 s47, s3, s24
  s_add_u32    s30, s30, s46
  s_addc_u32   s31, s31, s47
  s_lshl_b32   s46, s28, 2
  s_lshr_b32   s47, s28, 30
  s_add_u32    s30, s30, s46
  s_addc_u32   s31, s31, s47

  s_and_b32    s46, s19, 0x7fffffff
  s_cmp_gt_u32 s46, 1
  s_cbranch_scc0 .Lmmidglupq_nox
  s_mul_i32    s46, s3, s22
  s_mul_hi_u32 s47, s3, s22
  s_add_u32    s34, s34, s46
  s_addc_u32   s35, s35, s47
.Lmmidglupq_nox:

  s_mul_i32    s46, s3, s23
  s_load_b32   s39, s[36:37], s46         ; e = ids[slot]
  s_waitcnt    lgkmcnt(0)
  s_cmp_ge_u32 s39, s18
  s_cbranch_scc1 .Lmmidglupq_zero
  s_and_b32    s45, s27, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidglupq_se_gen
  s_load_b128  s[56:59], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s44, 0
  s_cmp_eq_u32 s56, s39
  s_cbranch_scc1 .Lmmidglupq_se_hit
  s_mov_b32    s44, 1
  s_cmp_eq_u32 s57, s39
  s_cbranch_scc1 .Lmmidglupq_se_hit
  s_mov_b32    s44, 2
  s_cmp_eq_u32 s58, s39
  s_cbranch_scc1 .Lmmidglupq_se_hit
  s_mov_b32    s44, 3
  s_cmp_eq_u32 s59, s39
  s_cbranch_scc1 .Lmmidglupq_se_hit
  s_branch .Lmmidglupq_base
.Lmmidglupq_se_gen:
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s44, 0
.Lmmidglupq_se_lp0:
  s_cmp_lt_u32 s44, s45
  s_cbranch_scc0 .Lmmidglupq_base
  s_lshl_b32   s46, s44, 2
  s_load_b32   s56, s[50:51], s46
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s56, s39
  s_cbranch_scc1 .Lmmidglupq_se_hit
  s_add_u32    s44, s44, 1
  s_branch .Lmmidglupq_se_lp0

.Lmmidglupq_se_hit:
  s_mul_i32    s46, s44, s41
  s_mul_hi_u32 s47, s44, s41
  s_add_u32    s8,  s52, s46
  s_addc_u32   s9,  s53, s47
  s_add_u32    s10, s54, s46
  s_addc_u32   s11, s55, s47
  s_mul_i32    s46, s28, s40
  s_mul_hi_u32 s47, s28, s40
  s_add_u32    s8,  s8,  s46
  s_addc_u32   s9,  s9,  s47
  s_add_u32    s10, s10, s46
  s_addc_u32   s11, s11, s47
  s_mov_b32    s44, 0
  s_branch     .Lmmidglupq_body

.Lmmidglupq_base:
  s_or_b32     s44, s32, s33
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lmmidglupq_nobias
  s_mov_b32    s44, 1
  s_mul_i32    s46, s39, s26
  s_mul_hi_u32 s47, s39, s26
  s_add_u32    s32, s32, s46
  s_addc_u32   s33, s33, s47
  s_add_u32    s48, s48, s46
  s_addc_u32   s49, s49, s47
  s_bitcmp1_b32 s27, 16
  s_cbranch_scc1 .Lmmidglupq_f16off
  s_lshl_b32   s46, s28, 2
  s_lshr_b32   s47, s28, 30
  s_branch .Lmmidglupq_boff_done
.Lmmidglupq_f16off:
  s_lshl_b32   s46, s28, 1
  s_lshr_b32   s47, s28, 31
.Lmmidglupq_boff_done:
  s_add_u32    s32, s32, s46
  s_addc_u32   s33, s33, s47
  s_add_u32    s48, s48, s46
  s_addc_u32   s49, s49, s47
.Lmmidglupq_nobias:
  s_mul_i32    s46, s39, s21
  s_mul_hi_u32 s47, s39, s21
  s_add_u32    s8,  s8,  s46
  s_addc_u32   s9,  s9,  s47
  s_add_u32    s10, s10, s46
  s_addc_u32   s11, s11, s47
  s_mul_i32    s46, s28, s20
  s_mul_hi_u32 s47, s28, s20
  s_add_u32    s8,  s8,  s46
  s_addc_u32   s9,  s9,  s47
  s_add_u32    s10, s10, s46
  s_addc_u32   s11, s11, s47

.Lmmidglupq_body:
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_lshrrev_b32_e32 v3, 2, v0
  v_and_b32_e32     v4, 3, v0
  v_mul_lo_u32      v6, v3, 66
  v_lshlrev_b32_e32 v7, 4, v4
  v_add_nc_u32_e32  v7, 2, v7
  v_add_nc_u32_e32  v7, v6, v7
  v_mul_lo_u32      v8, v3, 144
  v_lshlrev_b32_e32 v9, 4, v4
  v_add_nc_u32_e32  v9, v8, v9
  s_mov_b32 s60, 0x0f0f0f0f
  s_lshr_b32 s68, s16, 3                  ; K_blk / 8 (K=2048 -> 2)

  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
  global_load_b128 v[32:35], v7, s[8:9]
  global_load_u16  v36,      v6, s[8:9]
  global_load_b128 v[40:43], v7, s[10:11]
  global_load_u16  v44,      v6, s[10:11]
  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lmmidglupq_last_A
  s_add_u32  s8,  s8,  528
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 528
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0
  global_load_b128 v[48:51], v7, s[8:9]
  global_load_u16  v52,      v6, s[8:9]
  global_load_b128 v[56:59], v7, s[10:11]
  global_load_u16  v60,      v6, s[10:11]

.Lmmidglupq_lp:
  s_waitcnt vmcnt(4)
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    emit_pq4_1_q8_row(s, 40, 44, 2);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lmmidglupq_last_B
  s_add_u32  s8,  s8,  528
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 528
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0
  global_load_b128 v[32:35], v7, s[8:9]
  global_load_u16  v36,      v6, s[8:9]
  global_load_b128 v[40:43], v7, s[10:11]
  global_load_u16  v44,      v6, s[10:11]
  s_waitcnt vmcnt(4)
)ASM";
    emit_pq4_1_q8_row(s, 48, 52, 1);
    emit_pq4_1_q8_row(s, 56, 60, 2);
    s += R"ASM(  global_load_b128 v[16:19], v9, s[34:35]
  global_load_b128 v[20:23], v9, s[34:35] offset:64
  global_load_b64  v[24:25], v8, s[34:35] offset:128
  s_sub_u32 s68, s68, 1
  s_cmp_eq_u32 s68, 0
  s_cbranch_scc1 .Lmmidglupq_last_A
  s_add_u32  s8,  s8,  528
  s_addc_u32 s9,  s9,  0
  s_add_u32  s10, s10, 528
  s_addc_u32 s11, s11, 0
  s_add_u32  s34, s34, 1152
  s_addc_u32 s35, s35, 0
  global_load_b128 v[48:51], v7, s[8:9]
  global_load_u16  v52,      v6, s[8:9]
  global_load_b128 v[56:59], v7, s[10:11]
  global_load_u16  v60,      v6, s[10:11]
  s_branch .Lmmidglupq_lp

.Lmmidglupq_last_A:
  s_waitcnt vmcnt(0)
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    emit_pq4_1_q8_row(s, 40, 44, 2);
    s += "  s_branch .Lmmidglupq_reduce\n\n.Lmmidglupq_last_B:\n  s_waitcnt vmcnt(0)\n";
    emit_pq4_1_q8_row(s, 48, 52, 1);
    emit_pq4_1_q8_row(s, 56, 60, 2);
    s += "\n.Lmmidglupq_reduce:\n";
    static const char * kSwG[5] = { "0x401f", "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 5; ++st) {
        char sb[256];
        std::snprintf(sb, sizeof(sb),
            "  ds_swizzle_b32 v32, v1 offset:%s\n"
            "  ds_swizzle_b32 v34, v2 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v32\n"
            "  v_add_f32_e32 v2, v2, v34\n",
            kSwG[st], kSwG[st]);
        s += sb;
    }
    s += R"ASM(  v_mov_b32_e32 v14, 0
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s70, vcc_lo
  s_cbranch_execz .Lmmidglupq_exit
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lmmidglupq_silu
  s_bitcmp1_b32 s27, 16
  s_cbranch_scc1 .Lmmidglupq_f16b
  global_load_b32 v32, v14, s[32:33]
  global_load_b32 v34, v14, s[48:49]
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v34
  s_branch .Lmmidglupq_silu
.Lmmidglupq_f16b:
  global_load_u16 v32, v14, s[32:33]
  global_load_u16 v34, v14, s[48:49]
  s_waitcnt vmcnt(0)
  v_cvt_f32_f16_e32 v32, v32
  v_cvt_f32_f16_e32 v34, v34
  v_add_f32_e32 v1, v1, v32
  v_add_f32_e32 v2, v2, v34
.Lmmidglupq_silu:
  v_mul_f32_e32 v32, 0xbfb8aa3b, v1
  v_exp_f32_e32 v32, v32
  v_add_f32_e32 v32, 0x3f800000, v32
  v_rcp_f32_e32 v32, v32
  v_mul_f32_e32 v1, v1, v32
  v_mul_f32_e32 v1, v1, v2
  global_store_b32 v14, v1, s[30:31]
  s_branch .Lmmidglupq_exit
.Lmmidglupq_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s70, vcc_lo
  s_cbranch_execz .Lmmidglupq_exit
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v1, 0
  global_store_b32 v14, v1, s[30:31]
.Lmmidglupq_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 10. mul_mat_id_w32_pq4_1_k512_r8_lds: ka_mul_mat_id_q4k_bias_se_t (wg=128, gx=div_ceil(N,32), gy=n_used)
//     K=512 (4 PQ4_1 blocks): ALL 4 pairs prefetched at .vgprs 72 (max 16 waves/SIMD occupancy!)
//     Pairs 0,1,2 issued BEFORE FWHT+LDS quantize, Pair 3 issued right after FWHT before s_barrier!
inline void append_mul_mat_id_w32_pq4_1_k512_r8_lds(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_pq4_1_k512_r8_lds
  .workgroup_id x y z
  .vgprs 72
  .sgprs 80
  .lds 576
  .kernarg_size 128
  .max_workgroup_size 128
  .arg by_value 0 128

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1(f32)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(4), N, n_expert, n_x
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01, nb02, nb11(f32 stride), nb12
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0, ids_nb1, dst_nb1, dst_nb2
  s_load_b128 s[48:51], s[0:1], 0x50      ; bias_va, seids_va
  s_load_b128 s[52:55], s[0:1], 0x60      ; bias_nb1, seslot_nb0, seslot_nb1, n_se_flags
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  ; 1) Issue x_f32[512] loads FIRST (L2 hit from glu!) into v[40:43]
  s_mov_b32    s34, s10
  s_mov_b32    s35, s11
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmmidk5pq_nox
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmidk5pq_nox:
  s_lshl_b32   s40, s29, 9                ; wave * 512 bytes
  s_add_u32    s34, s34, s40
  s_addc_u32   s35, s35, 0
  v_lshlrev_b32_e32 v2, 2, v0
  global_load_b32 v40, v2, s[34:35]
  global_load_b32 v41, v2, s[34:35] offset:128
  global_load_b32 v42, v2, s[34:35] offset:256
  global_load_b32 v43, v2, s[34:35] offset:384
  s_mul_i32       s41, s29, 144
  v_add_nc_u32_e32 v68, s41, v0           ; LDS base + lane

  ; 2) Resolve expert + SE + row pointers for 4 pairs (8 rows/wave)
  s_lshl_b32   s28, s2,  5
  s_lshl_b32   s32, s29, 3
  s_add_u32    s28, s28, s32              ; r0 = wg_x*32 + wave*8
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidk5pq_exit

  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  s_mul_i32    s32, s3, s24
  s_load_b32   s29, s[12:13], s32         ; e = ids[slot]
  s_waitcnt    lgkmcnt(0)
  s_cmp_ge_u32 s29, s18
  s_cbranch_scc1 .Lmmidk5pq_zero
  s_and_b32    s45, s55, 0xffff
  s_cmp_eq_u32 s45, 4
  s_cbranch_scc0 .Lmmidk5pq_se_gen
  s_load_b128  s[36:39], s[50:51], 0x0
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidk5pq_se_hit
  s_mov_b32    s42, 1
  s_cmp_eq_u32 s37, s29
  s_cbranch_scc1 .Lmmidk5pq_se_hit
  s_mov_b32    s42, 2
  s_cmp_eq_u32 s38, s29
  s_cbranch_scc1 .Lmmidk5pq_se_hit
  s_mov_b32    s42, 3
  s_cmp_eq_u32 s39, s29
  s_cbranch_scc1 .Lmmidk5pq_se_hit
  s_branch .Lmmidk5pq_base
.Lmmidk5pq_se_gen:
  s_waitcnt lgkmcnt(0)
  s_mov_b32    s42, 0
.Lmmidk5pq_se_lp0:
  s_cmp_lt_u32 s42, s45
  s_cbranch_scc0 .Lmmidk5pq_base
  s_lshl_b32   s32, s42, 2
  s_load_b32   s36, s[50:51], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_eq_u32 s36, s29
  s_cbranch_scc1 .Lmmidk5pq_se_hit
  s_add_u32    s42, s42, 1
  s_branch .Lmmidk5pq_se_lp0

.Lmmidk5pq_se_hit:
  s_mov_b32    s44, 0
  s_load_b128  s[56:59], s[0:1], 0x70
  s_waitcnt lgkmcnt(0)
  s_mul_i32    s32, s42, s59
  s_mul_hi_u32 s33, s42, s59
  s_add_u32    s8,  s56, s32
  s_addc_u32   s9,  s57, s33
  s_mul_i32    s32, s28, s58
  s_mul_hi_u32 s33, s28, s58
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mov_b32    s20, s58
  s_branch     .Lmmidk5pq_ptrs

.Lmmidk5pq_base:
  s_or_b32     s44, s48, s49
  s_cmp_eq_u32 s44, 0
  s_cbranch_scc1 .Lmmidk5pq_nobias
  s_mov_b32    s44, 1
  s_mul_i32    s32, s29, s52
  s_mul_hi_u32 s33, s29, s52
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidk5pq_f16off
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_branch .Lmmidk5pq_boff_done
.Lmmidk5pq_f16off:
  s_lshl_b32   s32, s28, 1
  s_lshr_b32   s33, s28, 31
.Lmmidk5pq_boff_done:
  s_add_u32    s48, s48, s32
  s_addc_u32   s49, s49, s33
.Lmmidk5pq_nobias:
  s_mul_i32    s32, s29, s21
  s_mul_hi_u32 s33, s29, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33

.Lmmidk5pq_ptrs:
  s_lshl_b32   s32, s20, 1
  s_add_u32    s10, s8,  s32              ; pair 1
  s_addc_u32   s11, s9,  0
  s_add_u32    s70, s10, s32              ; pair 2
  s_addc_u32   s71, s11, 0
  s_add_u32    s72, s70, s32              ; pair 3
  s_addc_u32   s73, s71, 0

  v_lshrrev_b32_e32 v14, 2, v0            ; 0..7
  v_and_b32_e32     v13, 3, v0            ; sub (0..3)
  v_and_b32_e32     v11, 3, v14           ; sub_blk (0..3)
  v_lshrrev_b32_e32 v12, 2, v14           ; row_half (0..1)
  v_mul_lo_u32      v69, v11, 66
  v_mul_lo_u32      v12, v12, s20
  v_add_nc_u32_e32  v69, v69, v12         ; dr_off
  v_lshlrev_b32_e32 v70, 4, v13
  v_add_nc_u32_e32  v70, 2, v70
  v_add_nc_u32_e32  v70, v69, v70         ; qs_off

  s_waitcnt vmcnt(0)                      ; x_f32 ready from L2!
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidk5pq_skip_w1
  global_load_b128 v[32:35], v70, s[8:9]   ; pair 0
  global_load_u16  v36,      v69, s[8:9]
  global_load_b128 v[48:51], v70, s[10:11] ; pair 1
  global_load_u16  v52,      v69, s[10:11]
  global_load_b128 v[56:59], v70, s[70:71] ; pair 2
  global_load_u16  v60,      v69, s[70:71]
.Lmmidk5pq_skip_w1:

  ; 3) All 4 waves run FWHT-128 + store q8_pq128 -> lds[wave*144] OVERLAPPED with pairs 0,1,2!
)ASM";
    emit_fwht128_wave32(s, 40, 41, 42, 43, 1, 2, 3, 4, 5, 0);
    s += R"ASM(
  s_mov_b32 s60, 0x7fffffff
  s_mov_b32 s61, 0x3c010204
  s_mov_b32 s62, 0x42fe0000
  s_mov_b32 s63, -127
  s_mov_b32 s64, 127
)ASM";
    emit_q8_pq128_store_lds(s, 40, 41, 42, 43, 68, 1, 42);
    s += R"ASM(
  ; Launch pair 3 into freed v[40:44] right before s_barrier!
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidk5pq_skip_w2
  global_load_b128 v[40:43], v70, s[72:73]
  global_load_u16  v44,      v69, s[72:73]
.Lmmidk5pq_skip_w2:
  s_waitcnt lgkmcnt(0)
  s_barrier
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidk5pq_exit

  ; 4) Load x_q8_pq from LDS into v[16:25]
  v_mul_lo_u32      v8, v11, 144
  v_lshlrev_b32_e32 v9, 4, v13
  v_add_nc_u32_e32  v9, v8, v9
  ds_load_b128 v[16:19], v9
  ds_load_b128 v[20:23], v9 offset:64
  ds_load_b64  v[24:25], v8 offset:128

  s_mov_b32 s60, 0x0f0f0f0f
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v3, 0
  v_mov_b32_e32 v4, 0
  s_waitcnt lgkmcnt(0)
  s_waitcnt vmcnt(6)
)ASM";
    emit_pq4_1_q8_row(s, 32, 36, 1);
    s += "  s_waitcnt vmcnt(4)\n";
    emit_pq4_1_q8_row(s, 48, 52, 2);
    s += "  s_waitcnt vmcnt(2)\n";
    emit_pq4_1_q8_row(s, 56, 60, 3);
    s += "  s_waitcnt vmcnt(0)\n";
    emit_pq4_1_q8_row(s, 40, 44, 4);

    static const char * kSwK5[4] = { "0x201f", "0x101f", "0x081f", "0x041f" };
    for (int st = 0; st < 4; ++st) {
        char sb[512];
        std::snprintf(sb, sizeof(sb),
            "  ds_swizzle_b32 v32, v1 offset:%s\n"
            "  ds_swizzle_b32 v33, v2 offset:%s\n"
            "  ds_swizzle_b32 v34, v3 offset:%s\n"
            "  ds_swizzle_b32 v35, v4 offset:%s\n"
            "  s_waitcnt lgkmcnt(0)\n"
            "  v_add_f32_e32 v1, v1, v32\n"
            "  v_add_f32_e32 v2, v2, v33\n"
            "  v_add_f32_e32 v3, v3, v34\n"
            "  v_add_f32_e32 v4, v4, v35\n",
            kSwK5[st], kSwK5[st], kSwK5[st], kSwK5[st]);
        s += sb;
    }
    s += R"ASM(  ds_swizzle_b32 v8,  v1 offset:0x401f
  ds_swizzle_b32 v9,  v2 offset:0x401f
  ds_swizzle_b32 v10, v3 offset:0x401f
  ds_swizzle_b32 v11, v4 offset:0x401f
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v32, v1
  v_mov_b32_e32 v33, v8
  v_mov_b32_e32 v34, v2
  v_mov_b32_e32 v35, v9
  v_mov_b32_e32 v36, v3
  v_mov_b32_e32 v37, v10
  v_mov_b32_e32 v38, v4
  v_mov_b32_e32 v39, v11

  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidk5pq_exit
  v_mov_b32_e32 v14, 0
  s_cmp_eq_u32  s44, 0
  s_cbranch_scc1 .Lmmidk5pq_st
  s_bitcmp1_b32 s55, 16
  s_cbranch_scc1 .Lmmidk5pq_f16b
  global_load_b128 v[40:43], v14, s[48:49]
  global_load_b128 v[44:47], v14, s[48:49] offset:16
  s_waitcnt vmcnt(0)
  v_add_f32_e32 v32, v32, v40
  v_add_f32_e32 v33, v33, v41
  v_add_f32_e32 v34, v34, v42
  v_add_f32_e32 v35, v35, v43
  v_add_f32_e32 v36, v36, v44
  v_add_f32_e32 v37, v37, v45
  v_add_f32_e32 v38, v38, v46
  v_add_f32_e32 v39, v39, v47
  s_branch .Lmmidk5pq_st
.Lmmidk5pq_f16b:
  global_load_b128 v[40:43], v14, s[48:49]
  s_waitcnt vmcnt(0)
  v_lshrrev_b32_e32 v44, 16, v40
  v_cvt_f32_f16_e32 v40, v40
  v_cvt_f32_f16_e32 v44, v44
  v_lshrrev_b32_e32 v45, 16, v41
  v_cvt_f32_f16_e32 v41, v41
  v_cvt_f32_f16_e32 v45, v45
  v_lshrrev_b32_e32 v46, 16, v42
  v_cvt_f32_f16_e32 v42, v42
  v_cvt_f32_f16_e32 v46, v46
  v_lshrrev_b32_e32 v47, 16, v43
  v_cvt_f32_f16_e32 v43, v43
  v_cvt_f32_f16_e32 v47, v47
  v_add_f32_e32 v32, v32, v40
  v_add_f32_e32 v33, v33, v44
  v_add_f32_e32 v34, v34, v41
  v_add_f32_e32 v35, v35, v45
  v_add_f32_e32 v36, v36, v42
  v_add_f32_e32 v37, v37, v46
  v_add_f32_e32 v38, v38, v43
  v_add_f32_e32 v39, v39, v47
.Lmmidk5pq_st:
  global_store_b128 v14, v[32:35], s[30:31]
  global_store_b128 v14, v[36:39], s[30:31] offset:16
  s_branch .Lmmidk5pq_exit
.Lmmidk5pq_zero:
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s24, vcc_lo
  s_cbranch_execz .Lmmidk5pq_exit
  v_mov_b32_e32 v14, 0
  v_mov_b32_e32 v32, 0
  v_mov_b32_e32 v33, 0
  v_mov_b32_e32 v34, 0
  v_mov_b32_e32 v35, 0
  v_mov_b32_e32 v36, 0
  v_mov_b32_e32 v37, 0
  v_mov_b32_e32 v38, 0
  v_mov_b32_e32 v39, 0
  s_branch .Lmmidk5pq_st
.Lmmidk5pq_exit:
  s_endpgm
.end_kernel
)ASM";
}

// 11. mul_mat_id_w32_pq4_1_q8_r2: ka_mul_mat_id_t (wg=128, gx=div_ceil(N,8), gy=n_used, gz=n_tok)
//     General PQ4_1 MoE decode kernel (handles any K % 128 == 0 and T >= 1, including small-T prompt eval!)
inline void append_mul_mat_id_w32_pq4_1_q8_r2(std::string & s) {
    s += R"ASM(
.kernel mul_mat_id_w32_pq4_1_q8_r2
  .workgroup_id x y z
  .vgprs 72
  .sgprs 64
  .lds 0
  .kernarg_size 80
  .max_workgroup_size 128
  .arg by_value 0 80

  s_load_b128 s[8:11],  s[0:1], 0x0       ; src0, src1(q8_pq)
  s_load_b128 s[12:15], s[0:1], 0x10      ; ids, dst
  s_load_b128 s[16:19], s[0:1], 0x20      ; K_blk(16), N(17), n_expert(18), n_x(19)
  s_load_b128 s[20:23], s[0:1], 0x30      ; nb01(20), nb02(21), nb11(22), nb12(23)
  s_load_b128 s[24:27], s[0:1], 0x40      ; ids_nb0(24), ids_nb1(25), dst_nb1(26), dst_nb2(27)
  v_lshrrev_b32_e32 v1, 5, v0
  v_and_b32_e32     v0, 31, v0
  v_readfirstlane_b32 s29, v1
  s_waitcnt lgkmcnt(0)

  s_lshl_b32   s28, s2,  3
  s_lshl_b32   s29, s29, 1
  s_add_u32    s28, s28, s29
  s_cmp_ge_u32 s28, s17
  s_cbranch_scc1 .Lmmidpq_exit

  ; dst ptr = dst + tok*dst_nb2 + slot*dst_nb1 + r0*4
  s_mul_i32    s32, s4, s27
  s_mul_hi_u32 s33, s4, s27
  s_add_u32    s30, s14, s32
  s_addc_u32   s31, s15, s33
  s_mul_i32    s32, s3, s26
  s_mul_hi_u32 s33, s3, s26
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33
  s_lshl_b32   s32, s28, 2
  s_lshr_b32   s33, s28, 30
  s_add_u32    s30, s30, s32
  s_addc_u32   s31, s31, s33

  ; ids[slot=s3, tok=s4]
  s_mul_i32    s32, s4, s25
  s_mul_i32    s33, s3, s24
  s_add_u32    s32, s32, s33
  s_load_b32   s39, s[12:13], s32
  s_waitcnt lgkmcnt(0)
  s_cmp_ge_u32 s39, s18
  s_cbranch_scc0 .Lmmidpq_valid
  v_cmp_eq_u32_e32 vcc_lo, 0, v0
  s_and_saveexec_b32 s32, vcc_lo
  s_cbranch_execz .Lmmidpq_exit
  v_mov_b32_e32 v1, 0
  v_mov_b32_e32 v2, 0
  v_mov_b32_e32 v10, 0
  s_add_u32 s25, s28, 1
  s_cmp_lt_u32 s25, s17
  s_cbranch_scc0 .Lmmidpq_st1
  global_store_b64 v10, v[1:2], s[30:31]
  s_branch .Lmmidpq_exit
.Lmmidpq_valid:

  ; src1_q8 ptr = src1 + tok*nb12 + (n_x > 1 ? slot*nb11 : 0)
  s_mul_i32    s32, s4, s23
  s_mul_hi_u32 s33, s4, s23
  s_add_u32    s34, s10, s32
  s_addc_u32   s35, s11, s33
  s_and_b32    s32, s19, 0x7fffffff
  s_cmp_gt_u32 s32, 1
  s_cbranch_scc0 .Lmmidpq_nox
  s_mul_i32    s32, s3, s22
  s_mul_hi_u32 s33, s3, s22
  s_add_u32    s34, s34, s32
  s_addc_u32   s35, s35, s33
.Lmmidpq_nox:

  ; src0 expert + row0/row1 ptrs
  s_mul_i32    s32, s39, s21
  s_mul_hi_u32 s33, s39, s21
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
  s_sub_u32    s24, s17, 1
  s_add_u32    s25, s28, 1
  s_min_u32    s25, s25, s24
  s_mul_i32    s32, s25, s20
  s_mul_hi_u32 s33, s25, s20
  s_add_u32    s10, s8,  s32
  s_addc_u32   s11, s9,  s33
  s_mul_i32    s32, s28, s20
  s_mul_hi_u32 s33, s28, s20
  s_add_u32    s8,  s8,  s32
  s_addc_u32   s9,  s9,  s33
)ASM";
    emit_pq4_1_q8_r2_body(s, ".Lmmidpq_", false);
}

inline void append_pq4_kernels(std::string & s) {
    append_quantize_f32_to_q8_pq128(s);
    append_fwht128_f32_to_f32(s);
    append_mul_mat_w32_pq4_1_q8_r2(s);
    append_mul_mat_w32_pq4_1_q8_r2_w1(s);
    append_mul_mat_qkv3_pq4_1_q8_r2(s);
    append_mul_mat_glu_pq4_1_q8(s);
    append_mul_mat_vec1_pq4_1_q8(s);
    append_hc_up_gate_mean_pq4_1_q8(s);
    append_hc_up_gate_mean_pq4_1_q8_q8out(s);
    append_mul_mat_w32_pq4_1_k512_r4_lds(s);
    append_mul_mat_id_glu_w32_pq4_1_q8_bias_se_r2(s);
    append_mul_mat_id_w32_pq4_1_k512_r8_lds(s);
    append_mul_mat_id_w32_pq4_1_q8_r2(s);
}

} // namespace ggml_kiln
